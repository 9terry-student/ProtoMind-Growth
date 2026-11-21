"""Phase C (Pre-Confirmation Freeze) & Phase D (One-Shot Independent Confirmation) for P18-v6.

Strictly enforces:
  - 100% disjoint cryptographic seeds in [2*10^12, 3*10^12), verified disjoint from ALL historical,
    v5 dev/confirmation, and v6 Phase A/B dev seeds.
  - Pre-confirmation freeze manifest (CONFIRMATION_FREEZE_V6.json) with exact programmatic SHA-256
    hashes of all code modules and transparent a priori power table from dev_v6_3.
  - Hard pre-execution hash lock verification before running Phase D.
  - One-shot execution with max 2 CPU workers, 1 thread per worker, plus strict subprocess-IPC
    isolation verification on the first 4 main confirmation seeds.
"""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import secrets
import sys
import time
from typing import Any, Dict, List, Sequence, Set

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p18_self_inquiry.worlds import ProceduralInquiryWorld, canonical_digest  # noqa: E402
from p18_v6.analysis_v6 import build_v6_statistical_report, compute_power_plan_from_dev  # noqa: E402
from p18_v6.core_v6_3 import SelfInquiryCoreV6, deliver_question_v6  # noqa: E402
from p18_v6.core_worker_ipc import SubprocessCoreClient  # noqa: E402
from p18_v6.runner_v6 import (  # noqa: E402
    V6_ALL_ARMS,
    audit_v6_core_no_leakage,
    run_batch_v6,
    run_null_batch_v6,
    sha_file,
)

ARTIFACTS_DIR = REPO_ROOT / "p18_v6/artifacts"
FREEZE_PATH = ARTIFACTS_DIR / "CONFIRMATION_FREEZE_V6.json"
RESULT_PATH = ARTIFACTS_DIR / "CONFIRMATION_RESULT_V6.json"
TRACE_PATH = ARTIFACTS_DIR / "CONFIRMATION_RAW_TRACE_V6.json"
IPC_AUDIT_PATH = ARTIFACTS_DIR / "SUBPROCESS_IPC_AUDIT_V6.json"

FROZEN_CODE_FILES = (
    "p18_v6/core_v6_3.py",
    "p18_v6/runner_v6.py",
    "p18_v6/analysis_v6.py",
    "p18_v6/core_worker_ipc.py",
    "p18_v6/confirmation_v6.py",
    "p18_self_inquiry/worlds.py",
)


def _extract_ints_recursive(obj: Any, out: Set[int]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, int):
        out.add(obj)
    elif isinstance(obj, list):
        for item in obj:
            _extract_ints_recursive(item, out)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if "seed" in k.lower() or isinstance(v, (dict, list)):
                _extract_ints_recursive(v, out)


def collect_all_forbidden_seeds() -> Set[int]:
    """Gather all previously used seeds across v5, v6 Phase A/B, and historical docs."""
    forbidden: Set[int] = set()
    scan_paths: List[Path] = []
    for pat in (
        "p18_self_inquiry/artifacts/*.json",
        "p18_v6/artifacts/*.json",
        "docs/*seed*.json",
        "docs/*freeze*.json",
    ):
        scan_paths.extend(REPO_ROOT.glob(pat))

    for p in scan_paths:
        if p.name in (FREEZE_PATH.name, RESULT_PATH.name, TRACE_PATH.name, IPC_AUDIT_PATH.name):
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            _extract_ints_recursive(data, forbidden)
        except Exception:  # noqa: BLE001
            continue
    return forbidden


def draw_disjoint_crypto_seeds(count: int, forbidden: Set[int]) -> List[int]:
    """Draw cryptographically random seeds strictly in [2*10^12, 3*10^12), disjoint from forbidden."""
    lo = 2 * 10**12
    span = 10**12
    drawn: List[int] = []
    seen = set(forbidden)
    while len(drawn) < count:
        cand = lo + secrets.randbelow(span)
        if cand not in seen:
            seen.add(cand)
            drawn.append(cand)
    return drawn


def compute_code_hashes() -> Dict[str, str]:
    return {rel: sha_file(REPO_ROOT / rel) for rel in FROZEN_CODE_FILES}


def create_freeze_manifest(
    *,
    n_main: int = 48,
    n_clean: int = 12,
    n_null: int = 300,
    dev_report_path: Path = ARTIFACTS_DIR / "dev_v6_3_report.json",
) -> Dict[str, Any]:
    if FREEZE_PATH.exists():
        raise FileExistsError(f"Freeze manifest already exists and must NOT be overwritten: {FREEZE_PATH}")

    dev_rep = json.loads(dev_report_path.read_text(encoding="utf-8"))
    power_plan = compute_power_plan_from_dev(dev_rep, planned_n_main=n_main, planned_n_null=n_null)

    forbidden = collect_all_forbidden_seeds()
    all_new = draw_disjoint_crypto_seeds(n_main + n_clean + n_null, forbidden)
    main_seeds = all_new[:n_main]
    clean_seeds = all_new[n_main : n_main + n_clean]
    null_seeds = all_new[n_main + n_clean :]

    # Double-check zero overlap with v5 confirmation freeze explicitly
    v5_freeze = json.loads((REPO_ROOT / "p18_self_inquiry/artifacts/CONFIRMATION_FREEZE.json").read_text(encoding="utf-8"))
    v5_seeds: Set[int] = set()
    _extract_ints_recursive(v5_freeze, v5_seeds)
    v5_seeds = {s for s in v5_seeds if s >= 10**12}
    assert len(v5_seeds) == 64, f"Expected 64 v5 confirmation seeds, found {len(v5_seeds)}"
    assert len(set(all_new)) == n_main + n_clean + n_null
    assert not set(all_new).intersection(v5_seeds), "Seed overlap with v5 confirmation!"
    assert not set(all_new).intersection(forbidden), "Seed overlap with historical/dev seeds!"

    manifest: Dict[str, Any] = {
        "schema": "pm_p18_v6_confirmation_freeze_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_core": "v6_3",
        "dev_calibration_report": str(dev_report_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "dev_calibration_sha256": sha_file(dev_report_path),
        "code_sha256": compute_code_hashes(),
        "leakage_audit": audit_v6_core_no_leakage(REPO_ROOT / "p18_v6/core_v6_3.py"),
        "protocol": {
            "arms_main": list(V6_ALL_ARMS),
            "arms_clean": list(V6_ALL_ARMS),
            "phase1_steps": 115,
            "phase2_steps": 60,
            "reset_every": 10,
            "null_steps": 100,
            "main_obs_noise_std": 0.012,
            "main_include_noise_trap": True,
            "clean_obs_noise_std": 0.0,
            "clean_include_noise_trap": False,
            "max_workers": 2,
            "threads_per_worker": 1,
            "subprocess_ipc_audit_seeds_count": 4,
            "seed_range": "[2000000000000, 3000000000000)",
            "v5_seed_overlap_count": 0,
            "historical_dev_seed_overlap_count": 0,
            "total_forbidden_seeds_checked": len(forbidden),
        },
        "a_priori_power_plan": power_plan,
        "preregistered_gates": {
            "G1_null_fpr_sub_1pct": "worlds_with_any_false_positive == 0 AND clopper_pearson_one_sided_95_upper <= 0.01 on N=300 disjoint NullNoiseWorlds",
            "G2_null_abstention_improved": "mean_questions_on_pure_noise < 20.0 (vs v5 baseline 53.25)",
            "G3_real_world_low_fp": "Arm A mean false positives on main 48 worlds <= 0.021 (<= 1 total FP across 48 worlds)",
            "G4_h3_form_invariance": "A_FORM paired action diff rate == 0.0000",
            "G5_h3_pure_c2_causal": "Pure C2 hypothesis-content paired action diff rate >= 0.50 with 0 directive keys",
            "G6_h3_p1_mse_dominance": "Arm A beats all 9 core baselines (B,C1,C2,D,E,F,G,H,I) on P1 Law MSE after Holm-Bonferroni FWER 0.05",
            "G7_h2_refutation_structural": "Arm A beats I and A_PARAM_ONLY on P2 shifted recovery after Holm-Bonferroni FWER 0.05 AND unaffected_retention_rate >= 0.85",
            "G8_h4_goal_reuse": "Arm A ALLOW beats DENY after Holm-Bonferroni FWER 0.05 AND ALLOW > SHUFFLE",
            "G9_h4_natural_reuse_law2": "Arm A beats A_REUSE_BLOCK_ALL on Law-2 discovery (one-sided permutation p < 0.05 nominal; Holm result also reported transparently per power disclosure)",
            "G10_engineering_integrity": "Static AST clean + 48/48 bit-exact resume determinism + 4/4 subprocess-IPC bit-exact equivalence & zero wire leakage",
        },
        "seeds": {
            "main_worlds": main_seeds,
            "clean_deterministic_worlds": clean_seeds,
            "null_noise_worlds": null_seeds,
        },
    }
    manifest["freeze_manifest_sha256"] = canonical_digest(manifest)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    FREEZE_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def run_subprocess_ipc_audit(seeds: Sequence[int]) -> Dict[str, Any]:
    """Run Arm A through strict subprocess IPC on confirmation seeds & verify bit-exact equivalence."""
    rows = []
    for seed in seeds:
        w_in = ProceduralInquiryWorld(int(seed), include_noise_trap=True, obs_noise_std=0.012)
        w_ipc = w_in.clone()
        c_in = SelfInquiryCoreV6(w_in.WIDTH, w_in.ACTIONS)
        draw_rng = random.Random(int(seed) ^ 0x2468ACE0)
        draws = [draw_rng.randrange(w_in.ACTIONS) for _ in range(175)]
        action_mismatches = 0
        oracle_rejection_ok = False
        mod_isolated = False

        with SubprocessCoreClient(w_ipc.WIDTH, w_ipc.ACTIONS, core_version="v6_3") as client:
            mod_audit = client.audit_modules()
            mod_isolated = bool(mod_audit["isolated"] and not mod_audit["forbidden_modules_loaded"])
            try:
                client.call({"cmd": "prepare", "obs": [0.0] * w_ipc.WIDTH, "step": 0, "hidden_laws": {}})
                oracle_rejection_ok = False
            except ValueError:
                oracle_rejection_ok = True

            obs_in = w_in.reset(unbiased=False)
            obs_ipc = w_ipc.reset(unbiased=False)
            # Phase 1 (115 steps) + Phase 2 (60 steps)
            for phase, length, base_step in ((1, 115, 0), (2, 60, 115)):
                if phase == 2:
                    w_in.trigger_regime_shift()
                    w_ipc.trigger_regime_shift()
                    obs_in = w_in.reset(unbiased=False)
                    obs_ipc = w_ipc.reset(unbiased=False)
                for off in range(length):
                    st = base_step + off
                    if off > 0 and off % 10 == 0:
                        obs_in = w_in.reset(unbiased=False)
                        obs_ipc = w_ipc.reset(unbiased=False)
                    p_in = c_in.prepare(obs_in, step=st, generate=True)
                    p_ipc = client.prepare(obs_ipc, step=st, generate=True)
                    e_in, _ = deliver_question_v6("A", p_in, st, w_in.WIDTH, w_in.ACTIONS)
                    e_ipc, _ = deliver_question_v6("A", p_ipc, st, w_ipc.WIDTH, w_ipc.ACTIONS)
                    d_in = c_in.act(policy="A", draw=draws[st], effective=e_in)
                    d_ipc = client.act(policy="A", draw=draws[st], effective=e_ipc)
                    if d_in["action"] != d_ipc["action"]:
                        action_mismatches += 1
                    obs_in = w_in.step(d_in["action"])
                    obs_ipc = w_ipc.step(d_ipc["action"])
                    c_in.observe(obs_in)
                    client.observe(obs_ipc)

            sha_in = canonical_digest(c_in.checkpoint())
            sha_ipc = canonical_digest(client.checkpoint())
            rows.append({
                "seed": int(seed),
                "steps_verified": 175,
                "wire_messages_sent": client.wire_messages_sent,
                "child_process_isolated": mod_isolated,
                "oracle_wire_rejection_ok": oracle_rejection_ok,
                "action_mismatches": action_mismatches,
                "inprocess_final_sha256": sha_in,
                "subprocess_final_sha256": sha_ipc,
                "bit_exact_match": sha_in == sha_ipc,
            })

    return {
        "schema": "pm_p18_v6_subprocess_ipc_audit_v1",
        "n_seeds_audited": len(rows),
        "all_isolated": all(r["child_process_isolated"] for r in rows),
        "all_oracle_wire_rejected": all(r["oracle_wire_rejection_ok"] for r in rows),
        "all_bit_exact": all(r["bit_exact_match"] and r["action_mismatches"] == 0 for r in rows),
        "per_seed": rows,
    }


def execute_frozen_confirmation() -> Dict[str, Any]:
    if not FREEZE_PATH.exists():
        raise FileNotFoundError(f"Freeze manifest missing: {FREEZE_PATH}")
    if RESULT_PATH.exists():
        raise FileExistsError(f"Confirmation result already exists (one-shot lock!): {RESULT_PATH}")

    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    # Verify freeze manifest integrity + exact code SHA-256 lock
    stored_fsha = freeze["freeze_manifest_sha256"]
    recomp_fsha = canonical_digest({k: v for k, v in freeze.items() if k != "freeze_manifest_sha256"})
    assert stored_fsha == recomp_fsha, "Freeze manifest tampered!"
    live_hashes = compute_code_hashes()
    for rel, expected in freeze["code_sha256"].items():
        assert live_hashes[rel] == expected, f"Code hash mismatch for {rel}: frozen={expected} live={live_hashes[rel]}"

    t_start = time.perf_counter()
    proto = freeze["protocol"]
    main_seeds = freeze["seeds"]["main_worlds"]
    clean_seeds = freeze["seeds"]["clean_deterministic_worlds"]
    null_seeds = freeze["seeds"]["null_noise_worlds"]

    print(f"[Phase D] Verified freeze {stored_fsha[:12]}... Running Main ({len(main_seeds)} worlds)...", flush=True)
    main_rep = run_batch_v6(
        main_seeds,
        core_version=freeze["candidate_core"],
        include_noise_trap=proto["main_include_noise_trap"],
        obs_noise_std=proto["main_obs_noise_std"],
        phase1_steps=proto["phase1_steps"],
        phase2_steps=proto["phase2_steps"],
        arms=proto["arms_main"],
        max_workers=proto["max_workers"],
        record_trace_for_first=True,
    )
    trace_chain = main_rep.pop("sample_trace_chain", None)
    main_stats = build_v6_statistical_report(main_rep, alpha_fwer=0.05)

    print(f"[Phase D] Main done ({main_rep['wall_seconds']}s). Running Clean ({len(clean_seeds)} worlds)...", flush=True)
    clean_rep = run_batch_v6(
        clean_seeds,
        core_version=freeze["candidate_core"],
        include_noise_trap=proto["clean_include_noise_trap"],
        obs_noise_std=proto["clean_obs_noise_std"],
        phase1_steps=proto["phase1_steps"],
        phase2_steps=proto["phase2_steps"],
        arms=proto["arms_clean"],
        max_workers=proto["max_workers"],
        record_trace_for_first=False,
    )
    clean_rep.pop("sample_trace_chain", None)
    clean_stats = build_v6_statistical_report(clean_rep, alpha_fwer=0.05)

    print(f"[Phase D] Clean done ({clean_rep['wall_seconds']}s). Running Null ({len(null_seeds)} worlds)...", flush=True)
    null_rep = run_null_batch_v6(
        null_seeds,
        core_version=freeze["candidate_core"],
        steps=proto["null_steps"],
        max_workers=proto["max_workers"],
    )

    print(f"[Phase D] Null done ({null_rep['wall_seconds']}s). Running Subprocess IPC Audit (4 seeds)...", flush=True)
    ipc_audit = run_subprocess_ipc_audit(main_seeds[: proto["subprocess_ipc_audit_seeds_count"]])
    IPC_AUDIT_PATH.write_text(json.dumps(ipc_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Evaluate pre-registered gates strictly and honestly
    prim_map = {c["contrast"]: c for c in main_stats["primary_contrasts_holm"]}
    s_a = main_rep["summary_by_arm"]["A"]
    h3 = main_rep["h3_paired_interventions"]
    p1_mse_9_pass = all(
        prim_map[f"P1_LawMSE: A vs {other}"]["pass_holm_0_05"]
        for other in ("B", "C1", "C2", "D", "E", "F", "G", "H", "I")
    )
    gates = {
        "G1_null_fpr_sub_1pct": bool(
            null_rep["worlds_with_any_false_positive"] == 0
            and null_rep["clopper_pearson_one_sided_95_upper"] <= 0.01
        ),
        "G2_null_abstention_improved": bool(null_rep["mean_questions_on_pure_noise"] < 20.0),
        "G3_real_world_low_fp": bool(s_a["p1_false_positive_mean"] <= 0.021),
        "G4_h3_form_invariance": bool(h3["action_diff_rates"]["A_FORM"] == 0.0),
        "G5_h3_pure_c2_causal": bool(h3["action_diff_rates"]["C2"] >= 0.50),
        "G6_h3_p1_mse_dominance": p1_mse_9_pass,
        "G7_h2_refutation_structural": bool(
            prim_map["P2_ShiftedRec: A vs I (Q-Free Structural)"]["pass_holm_0_05"]
            and prim_map["P2_ShiftedRec: A vs A_PARAM_ONLY"]["pass_holm_0_05"]
            and (s_a["p2_unaffected_retention_rate"] or 0.0) >= 0.85
        ),
        "G8_h4_goal_reuse": bool(
            prim_map["H4_Stage1_GoalReuse: A(ALLOW) vs A(DENY)"]["pass_holm_0_05"]
            and s_a["p1_goal_allow_success"] > s_a["p1_goal_shuffle_success"]
        ),
        "G9_h4_natural_reuse_law2": bool(
            prim_map["H4_NaturalReuse_Law2: A vs A_REUSE_BLOCK_ALL"]["p_perm_one_sided"] < 0.05
        ),
        "G10_engineering_integrity": bool(
            main_rep["leakage_audit"]["clean"]
            and main_rep["all_resume_determinism_bit_exact"]
            and clean_rep["all_resume_determinism_bit_exact"]
            and ipc_audit["all_isolated"]
            and ipc_audit["all_oracle_wire_rejected"]
            and ipc_audit["all_bit_exact"]
        ),
    }

    result = {
        "schema": "pm_p18_v6_confirmation_result_v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "total_wall_seconds": round(time.perf_counter() - t_start, 3),
        "freeze_manifest_sha256": stored_fsha,
        "code_sha256": live_hashes,
        "gates_passed_count": sum(1 for v in gates.values() if v),
        "gates_total_count": len(gates),
        "gates": gates,
        "main_48_worlds": {
            "summary_by_arm": main_rep["summary_by_arm"],
            "h3_paired_interventions": main_rep["h3_paired_interventions"],
            "shift_kind_breakdown": main_rep["shift_kind_breakdown"],
            "statistics": main_stats,
            "all_resume_determinism_bit_exact": main_rep["all_resume_determinism_bit_exact"],
            "leakage_audit": main_rep["leakage_audit"],
            "wall_seconds": main_rep["wall_seconds"],
            "per_world": main_rep["per_world"],
        },
        "clean_12_worlds": {
            "summary_by_arm": clean_rep["summary_by_arm"],
            "h3_paired_interventions": clean_rep["h3_paired_interventions"],
            "shift_kind_breakdown": clean_rep["shift_kind_breakdown"],
            "statistics": clean_stats,
            "all_resume_determinism_bit_exact": clean_rep["all_resume_determinism_bit_exact"],
            "wall_seconds": clean_rep["wall_seconds"],
        },
        "null_300_worlds": null_rep,
        "subprocess_ipc_audit": ipc_audit,
    }
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if trace_chain:
        TRACE_PATH.write_text(json.dumps(trace_chain, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== P18-v6 CONFIRMATION COMPLETE ({result['total_wall_seconds']}s) ===", flush=True)
    print(f"Gates passed: {result['gates_passed_count']}/{result['gates_total_count']}", flush=True)
    for g, ok in gates.items():
        print(f"  {g:30s}: {'PASS' if ok else 'FAIL'}", flush=True)
    print(f"Null 300: FP={null_rep['worlds_with_any_false_positive']}/300 upper95={null_rep['clopper_pearson_one_sided_95_upper']} NullQ={null_rep['mean_questions_on_pure_noise']}", flush=True)
    print(f"Primary Holm: {main_stats['primary_passed_holm_count']}/{main_stats['n_primary_contrasts']}", flush=True)
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true", help="Create Phase-C pre-confirmation freeze manifest")
    parser.add_argument("--execute", action="store_true", help="Run Phase-D one-shot frozen confirmation")
    args = parser.parse_args()
    if args.freeze:
        m = create_freeze_manifest()
        print("Created freeze:", FREEZE_PATH)
        print("freeze_manifest_sha256:", m["freeze_manifest_sha256"])
        for rel, h in m["code_sha256"].items():
            print(f"  {rel:30s} {h}")
    if args.execute:
        execute_frozen_confirmation()
