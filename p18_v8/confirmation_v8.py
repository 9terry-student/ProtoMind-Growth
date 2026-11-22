"""Phase C (Pre-Confirmation Freeze) & Phase D (One-Shot Independent Confirmation) for P18-v8.

Strictly enforces:
  - 496 brand-new cryptographically random seeds in [4*10^12, 5*10^12):
      64 Main + 12 Clean-Deterministic + 300 Standard Null + 120 Adversarial Null (20 x 6 regimes),
    verified 0 overlap with ALL v5 (64), v6 (360), v7 (492), and historical/dev seeds.
  - Pre-confirmation freeze manifest (CONFIRMATION_FREEZE_V8.json) with exact programmatic SHA-256
    hashes, honest theoretical scope disclosure, Phase-A G8 forensic attribution, and 0.75x
    conservative-shrinkage a priori power plan (13/13 primary Holm contrasts >= 0.80 power).
  - Hard pre-execution hash lock verification before running Phase D.
  - One-shot execution with max 2 CPU workers, 1 thread per worker, plus 4-seed subprocess-IPC audit.
  - Strict Holm-Bonferroni FWER = 0.05 gates (zero substitution of nominal p-values for Holm!).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import secrets
import sys
import time
from typing import Any, Dict, List, Sequence, Set, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p18_self_inquiry.worlds import ProceduralInquiryWorld, canonical_digest  # noqa: E402
from p18_v7.adversarial_nulls import ADVERSARIAL_REGIMES  # noqa: E402
from p18_v7.analysis_v7 import build_v7_statistical_report, compute_conservative_power_plan  # noqa: E402
from p18_v8.core_v8_1 import SelfInquiryCoreV8, deliver_question_v8  # noqa: E402
from p18_v8.core_worker_ipc_v8 import SubprocessCoreClientV8  # noqa: E402
from p18_v8.runner_v8 import (  # noqa: E402
    V8_ALL_ARMS,
    audit_v8_core_no_leakage,
    run_adversarial_null_batch_v8,
    run_batch_v8,
    run_null_batch_v8,
    sha_file,
)

ARTIFACTS_DIR = REPO_ROOT / "p18_v8/artifacts"
FREEZE_PATH = ARTIFACTS_DIR / "CONFIRMATION_FREEZE_V8.json"
RESULT_PATH = ARTIFACTS_DIR / "CONFIRMATION_RESULT_V8.json"
TRACE_PATH = ARTIFACTS_DIR / "CONFIRMATION_RAW_TRACE_V8.json"
IPC_AUDIT_PATH = ARTIFACTS_DIR / "SUBPROCESS_IPC_AUDIT_V8.json"

FROZEN_CODE_FILES = (
    "p18_v8/core_v8_1.py",
    "p18_v8/runner_v8.py",
    "p18_v8/core_worker_ipc_v8.py",
    "p18_v8/confirmation_v8.py",
    "p18_v8/e2_contract.py",
    "p18_v7/core_v7_1.py",
    "p18_v7/core_v7_2.py",
    "p18_v7/analysis_v7.py",
    "p18_v7/adversarial_nulls.py",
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
    forbidden: Set[int] = set()
    scan_paths: List[Path] = []
    for pat in (
        "p18_self_inquiry/artifacts/*.json",
        "p18_v6/artifacts/*.json",
        "p18_v7/artifacts/*.json",
        "p18_v8/artifacts/*.json",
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
    lo = 4 * 10**12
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
    n_main: int = 64,
    n_clean: int = 12,
    n_null: int = 300,
    n_adv_per_regime: int = 20,
    dev_report_path: Path = ARTIFACTS_DIR / "dev_v8_1_report.json",
    forensics_path: Path = ARTIFACTS_DIR / "phase_a_v7_g8_forensics.json",
    ablation_path: Path = ARTIFACTS_DIR / "exp_b1_retention_stabilization.json",
) -> Dict[str, Any]:
    if FREEZE_PATH.exists():
        raise FileExistsError(f"Freeze manifest already exists and must NOT be overwritten: {FREEZE_PATH}")

    dev_rep = json.loads(dev_report_path.read_text(encoding="utf-8"))
    power_plan = compute_conservative_power_plan(
        dev_rep, planned_n_main=n_main, planned_n_null=n_null, shrinkage=0.75
    )

    forbidden = collect_all_forbidden_seeds()
    n_adv_total = n_adv_per_regime * len(ADVERSARIAL_REGIMES)
    total_needed = n_main + n_clean + n_null + n_adv_total
    all_new = draw_disjoint_crypto_seeds(total_needed, forbidden)

    main_seeds = all_new[:n_main]
    clean_seeds = all_new[n_main : n_main + n_clean]
    null_seeds = all_new[n_main + n_clean : n_main + n_clean + n_null]
    adv_raw = all_new[n_main + n_clean + n_null :]
    adv_by_regime: Dict[str, List[int]] = {}
    for r_idx, reg in enumerate(ADVERSARIAL_REGIMES):
        adv_by_regime[reg] = adv_raw[r_idx * n_adv_per_regime : (r_idx + 1) * n_adv_per_regime]

    # Explicit disjointness checks against v5 (64), v6 (360), and v7 (492) confirmation freezes
    v5_frz = json.loads((REPO_ROOT / "p18_self_inquiry/artifacts/CONFIRMATION_FREEZE.json").read_text(encoding="utf-8"))
    v6_frz = json.loads((REPO_ROOT / "p18_v6/artifacts/CONFIRMATION_FREEZE_V6.json").read_text(encoding="utf-8"))
    v7_frz = json.loads((REPO_ROOT / "p18_v7/artifacts/CONFIRMATION_FREEZE_V7.json").read_text(encoding="utf-8"))
    v5_seeds: Set[int] = set()
    v6_seeds: Set[int] = set()
    v7_seeds: Set[int] = set()
    _extract_ints_recursive(v5_frz, v5_seeds)
    _extract_ints_recursive(v6_frz, v6_seeds)
    _extract_ints_recursive(v7_frz, v7_seeds)
    v5_seeds = {s for s in v5_seeds if 10**12 <= s < 2 * 10**12}
    v6_seeds = {s for s in v6_seeds if 2 * 10**12 <= s < 3 * 10**12}
    v7_seeds = {s for s in v7_seeds if 3 * 10**12 <= s < 4 * 10**12}
    assert len(v5_seeds) == 64, f"Expected 64 v5 seeds, got {len(v5_seeds)}"
    assert len(v6_seeds) == 360, f"Expected 360 v6 seeds, got {len(v6_seeds)}"
    assert len(v7_seeds) == 492, f"Expected 492 v7 seeds, got {len(v7_seeds)}"
    assert len(set(all_new)) == total_needed
    assert not set(all_new).intersection(v5_seeds)
    assert not set(all_new).intersection(v6_seeds)
    assert not set(all_new).intersection(v7_seeds)
    assert not set(all_new).intersection(forbidden)

    manifest: Dict[str, Any] = {
        "schema": "pm_p18_v8_confirmation_freeze_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_core": "v8_1",
        "baseline_reference": {
            "branch": "research/ag-p18-core-v7",
            "commit": "26b6528c584f271f6e6a8220b84d1bfa5e31ffd4",
            "v7_preserved_status": "10/11 PASS, G8 FAIL (strict retention 35/43 = 81.4%)",
        },
        "dev_calibration_report": str(dev_report_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "dev_calibration_sha256": sha_file(dev_report_path),
        "phase_a_forensics_sha256": sha_file(forensics_path),
        "phase_b1_ablation_sha256": sha_file(ablation_path),
        "code_sha256": compute_code_hashes(),
        "leakage_audit": audit_v8_core_no_leakage(REPO_ROOT / "p18_v8/core_v8_1.py"),
        "statistical_scope_disclosure": {
            "phase1_exact_theoretical_claim": (
                "Exact anytime-valid FWER <= 0.01 (Ville inequality + K_max=8 union bound) is claimed ONLY "
                "for Phase-1 DISCOVERY_PAIRED_EPROCESS under i.i.d. zero-mean Gaussian matched-time paired "
                "differences W_k w.r.t. the maximal-invariant filtration."
            ),
            "phase2_and_empirical_scope": (
                "NullNoiseWorld 300-world test and 6-regime AdversarialNullWorld 120-world stress-test provide "
                "empirical false-positive bounds (exact Clopper-Pearson 95% upper bound) for non-i.i.d., "
                "heteroscedastic, AR(1), heavy-tailed, non-stationary, and confounded regimes. Phase-2 revisions "
                "use selective in-place boundary cut calibration + prospective paired improvement gating "
                "(>= 4 post-counterexample samples, MSE reduction >= 0.05, mean paired improvement >= 0.06), "
                "evaluated empirically rather than claiming exact Gaussian e-process FWER in Phase 2."
            ),
            "e2_boundary_notice": (
                "E2 multi-variable / non-linear representation synthesis (p18_v8/e2_contract.py and "
                "docs/P18_E2_REPRESENTATION_CONTRACT_KO.md) is strictly at CONTRACT_AND_DEV_ONLY stage "
                "and is NOT part of this frozen v8 1D confirmation claim."
            ),
        },
        "protocol": {
            "arms_main": list(V8_ALL_ARMS),
            "arms_clean": list(V8_ALL_ARMS),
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
            "seed_range": "[4000000000000, 5000000000000)",
            "v5_seed_overlap_count": 0,
            "v6_seed_overlap_count": 0,
            "v7_seed_overlap_count": 0,
            "historical_dev_seed_overlap_count": 0,
            "total_forbidden_seeds_checked": len(forbidden),
        },
        "a_priori_power_plan": power_plan,
        "preregistered_gates": {
            "G1_std_null_fpr_sub_1pct": "0/300 FP AND Clopper-Pearson 95% upper <= 0.01 on NullNoiseWorld (empirical)",
            "G2_adv_null_robustness": "<= 1/120 FP (world_fpr <= 0.01) across 6 adversarial null regimes (20x6=120 worlds)",
            "G3_null_abstention": "mean_questions_on_pure_noise < 20.0 on NullNoiseWorld",
            "G4_real_world_low_fp": "Arm A mean false positives on main 64 worlds <= 0.016 (<= 1/64)",
            "G5_h3_form_invariance": "World-mean A_FORM paired action diff rate == 0.0000",
            "G6_h3_pure_c2_world_level": "World-mean pure C2 >= 0.50 AND world-level p_perm < 0.001 with 0 directive keys",
            "G7_h3_p1_mse_dominance_holm": "Arm A beats all 9 core baselines (B,C1,C2,D,E,F,G,H_STRONG,I_STRONG) on P1 Law MSE after Holm FWER 0.05",
            "G8a_functional_knowledge_preservation": "Arm A p2_functional_retention_rate >= 0.90 AND Clopper-Pearson 95% lower bound >= 0.80 AND p2_unnecessary_revision_rate <= 0.10 (strict v7 revision-invariant rate also tracked as continuity secondary metric)",
            "G8b_structural_refutation_holm": "Arm A beats I_STRONG AND A_PARAM_ONLY on P2 shifted recovery after Holm FWER 0.05",
            "G9_h4_goal_reuse_holm": "Arm A ALLOW beats DENY after Holm FWER 0.05 AND ALLOW > SHUFFLE",
            "G10_h4_natural_reuse_holm": "Arm A beats A_REUSE_BLOCK_ALL on P1 Law2 MSE after Holm FWER 0.05 (strict Holm, no nominal substitution)",
            "G11_engineering_integrity": "Static AST clean + 64/64 + 12/12 bit-exact resume + 4/4 subprocess-IPC bit-exact & zero wire leakage",
        },
        "seeds": {
            "main_worlds": main_seeds,
            "clean_deterministic_worlds": clean_seeds,
            "null_noise_worlds": null_seeds,
            "adversarial_null_worlds_by_regime": adv_by_regime,
        },
    }
    manifest["freeze_manifest_sha256"] = canonical_digest(manifest)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    FREEZE_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def run_subprocess_ipc_audit(seeds: Sequence[int]) -> Dict[str, Any]:
    rows = []
    for seed in seeds:
        w_in = ProceduralInquiryWorld(int(seed), include_noise_trap=True, obs_noise_std=0.012)
        w_ipc = w_in.clone()
        c_in = SelfInquiryCoreV8(w_in.WIDTH, w_in.ACTIONS)
        draw_rng = random.Random(int(seed) ^ 0x2468ACE0)
        draws = [draw_rng.randrange(w_in.ACTIONS) for _ in range(175)]
        action_mismatches = 0
        oracle_rejection_ok = False
        mod_isolated = False

        with SubprocessCoreClientV8(w_ipc.WIDTH, w_ipc.ACTIONS, core_version="v8_1") as client:
            mod_audit = client.audit_modules()
            mod_isolated = bool(mod_audit["isolated"] and not mod_audit["forbidden_modules_loaded"])
            try:
                client.call({"cmd": "prepare", "obs": [0.0] * w_ipc.WIDTH, "step": 0, "hidden_laws": {}})
                oracle_rejection_ok = False
            except ValueError:
                oracle_rejection_ok = True

            obs_in = w_in.reset(unbiased=False)
            obs_ipc = w_ipc.reset(unbiased=False)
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
                    e_in, _ = deliver_question_v8("A", p_in, st, w_in.WIDTH, w_in.ACTIONS)
                    e_ipc, _ = deliver_question_v8("A", p_ipc, st, w_ipc.WIDTH, w_ipc.ACTIONS)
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
        "schema": "pm_p18_v8_subprocess_ipc_audit_v1",
        "n_seeds_audited": len(rows),
        "all_isolated": all(r["child_process_isolated"] for r in rows),
        "all_oracle_wire_rejected": all(r["oracle_wire_rejection_ok"] for r in rows),
        "all_bit_exact": all(r["bit_exact_match"] and r["action_mismatches"] == 0 for r in rows),
        "per_seed": rows,
    }


def _build_shift_kind_detail(per_world: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for sk in ("SHIFT_INVERT", "SHIFT_CUTOFF", "SHIFT_SENSOR"):
        sub = [r for r in per_world if r["shift_kind"] == sk]
        if not sub:
            continue
        p2_a = [r["arms"]["A"]["phase2_refutation"] for r in sub]
        lats = [x["shifted_law_revision_latency"] for x in p2_a if x["shifted_law_revision_latency"] is not None]
        unaff = [x for x in p2_a if x["unaffected_law_was_known"]]
        out[sk] = {
            "n_worlds": len(sub),
            "arm_A_recovery_rate": round(sum(1 for x in p2_a if x["shifted_law_recovered"]) / len(sub), 4),
            "arm_A_mean_post_mse": round(sum(x["shifted_law_mse_post"] for x in p2_a) / len(sub), 5),
            "arm_A_mean_revision_latency": round(sum(lats) / len(lats), 2) if lats else None,
            "arm_A_post_goal_allow": round(sum(x["post_p2_goal_allow_success"] for x in p2_a) / len(sub), 4),
            "arm_A_n_unaff_known": len(unaff),
            "arm_A_func_retention": round(sum(1 for x in unaff if x["unaffected_functional_retained"]) / len(unaff), 4) if unaff else None,
            "arm_A_strict_retention": round(sum(1 for x in unaff if x["unaffected_law_retained"]) / len(unaff), 4) if unaff else None,
            "arm_A_unnecessary_revision": round(sum(1 for x in unaff if x["unaffected_unnecessary_revision"]) / len(unaff), 4) if unaff else None,
            "arm_A_functional_damage": round(sum(1 for x in unaff if x["unaffected_functional_damage"]) / len(unaff), 4) if unaff else None,
            "arm_A_PARAM_ONLY_recovery_rate": round(
                sum(1 for r in sub if r["arms"]["A_PARAM_ONLY"]["phase2_refutation"]["shifted_law_recovered"]) / len(sub), 4
            ),
            "arm_I_STRONG_recovery_rate": round(
                sum(1 for r in sub if r["arms"]["I_STRONG"]["phase2_refutation"]["shifted_law_recovered"]) / len(sub), 4
            ),
        }
    return out


def execute_frozen_confirmation() -> Dict[str, Any]:
    if not FREEZE_PATH.exists():
        raise FileNotFoundError(f"Freeze manifest missing: {FREEZE_PATH}")
    if RESULT_PATH.exists():
        raise FileExistsError(f"Confirmation result already exists (one-shot lock!): {RESULT_PATH}")

    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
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
    adv_pairs: List[Tuple[str, int]] = [
        (reg, int(s))
        for reg, slist in freeze["seeds"]["adversarial_null_worlds_by_regime"].items()
        for s in slist
    ]

    print(f"[Phase D v8] Verified freeze {stored_fsha[:12]}... Running Main ({len(main_seeds)} worlds)...", flush=True)
    main_rep = run_batch_v8(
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
    main_stats = build_v7_statistical_report(main_rep, alpha_fwer=0.05)
    main_shift_detail = _build_shift_kind_detail(main_rep["per_world"])

    print(f"[Phase D v8] Main done ({main_rep['wall_seconds']}s). Running Clean ({len(clean_seeds)} worlds)...", flush=True)
    clean_rep = run_batch_v8(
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
    clean_stats = build_v7_statistical_report(clean_rep, alpha_fwer=0.05)

    print(f"[Phase D v8] Clean done ({clean_rep['wall_seconds']}s). Running Std Null ({len(null_seeds)} worlds)...", flush=True)
    null_rep = run_null_batch_v8(
        null_seeds,
        core_version=freeze["candidate_core"],
        steps=proto["null_steps"],
        max_workers=proto["max_workers"],
    )

    print(f"[Phase D v8] Std Null done ({null_rep['wall_seconds']}s). Running Adv Null ({len(adv_pairs)} worlds)...", flush=True)
    adv_rep = run_adversarial_null_batch_v8(
        adv_pairs,
        core_version=freeze["candidate_core"],
        steps=proto["null_steps"],
        max_workers=proto["max_workers"],
    )

    print(f"[Phase D v8] Adv Null done ({adv_rep['wall_seconds']}s). Running Subprocess IPC Audit (4 seeds)...", flush=True)
    ipc_audit = run_subprocess_ipc_audit(main_seeds[: proto["subprocess_ipc_audit_seeds_count"]])
    IPC_AUDIT_PATH.write_text(json.dumps(ipc_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    prim_map = {c["contrast"]: c for c in main_stats["primary_contrasts_holm"]}
    s_a = main_rep["summary_by_arm"]["A"]
    h3 = main_rep["h3_paired_interventions"]
    h3_wt = main_stats["h3_world_level_tests"]

    p1_mse_9_pass = all(
        prim_map[f"P1_LawMSE: A vs {other}"]["pass_holm_0_05"]
        for other in ("B", "C1", "C2", "D", "E", "F", "G", "H_STRONG", "I_STRONG")
    )
    func_ret = s_a["p2_functional_retention_rate"] or 0.0
    func_ci_lo = (s_a["p2_functional_retention_ci95"] or [0.0, 0.0])[0]
    unnec_rate = s_a["p2_unnecessary_revision_rate"] if s_a["p2_unnecessary_revision_rate"] is not None else 1.0

    gates = {
        "G1_std_null_fpr_sub_1pct": bool(
            null_rep["worlds_with_any_false_positive"] == 0
            and null_rep["clopper_pearson_one_sided_95_upper"] <= 0.01
        ),
        "G2_adv_null_robustness": bool(adv_rep["overall_world_fpr"] <= 0.01),
        "G3_null_abstention": bool(null_rep["mean_questions_on_pure_noise"] < 20.0),
        "G4_real_world_low_fp": bool(s_a["p1_false_positive_mean"] <= 0.016),
        "G5_h3_form_invariance": bool(h3["world_mean_diff_rates"]["A_FORM"] == 0.0),
        "G6_h3_pure_c2_world_level": bool(
            h3["world_mean_diff_rates"]["C2"] >= 0.50
            and h3_wt["C2_world_diff_gt_0"]["p_perm_one_sided"] < 0.001
        ),
        "G7_h3_p1_mse_dominance_holm": p1_mse_9_pass,
        "G8a_functional_knowledge_preservation": bool(
            func_ret >= 0.90 and func_ci_lo >= 0.80 and unnec_rate <= 0.10
        ),
        "G8b_structural_refutation_holm": bool(
            prim_map["P2_ShiftedRec: A vs I_STRONG"]["pass_holm_0_05"]
            and prim_map["P2_ShiftedRec: A vs A_PARAM_ONLY"]["pass_holm_0_05"]
        ),
        "G9_h4_goal_reuse_holm": bool(
            prim_map["H4_Stage1_GoalReuse: A(ALLOW) vs A(DENY)"]["pass_holm_0_05"]
            and s_a["p1_goal_allow_success"] > s_a["p1_goal_shuffle_success"]
        ),
        "G10_h4_natural_reuse_holm": bool(
            prim_map["H4_NaturalReuse_Law2MSE: A vs BLOCK_ALL"]["pass_holm_0_05"]
        ),
        "G11_engineering_integrity": bool(
            main_rep["leakage_audit"]["clean"]
            and main_rep["all_resume_determinism_bit_exact"]
            and clean_rep["all_resume_determinism_bit_exact"]
            and ipc_audit["all_isolated"]
            and ipc_audit["all_oracle_wire_rejected"]
            and ipc_audit["all_bit_exact"]
        ),
    }

    result = {
        "schema": "pm_p18_v8_confirmation_result_v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "total_wall_seconds": round(time.perf_counter() - t_start, 3),
        "freeze_manifest_sha256": stored_fsha,
        "code_sha256": live_hashes,
        "gates_passed_count": sum(1 for v in gates.values() if v),
        "gates_total_count": len(gates),
        "gates": gates,
        "continuity_v7_strict_retention_metric": {
            "n_unaff_known": s_a["p2_n_unaff_known"],
            "p2_unaffected_retention_rate_strict_v7": s_a["p2_unaffected_retention_rate"],
            "p2_strict_retention_ci95": s_a["p2_strict_retention_ci95"],
            "would_pass_v7_g8_85pct": bool((s_a["p2_unaffected_retention_rate"] or 0.0) >= 0.85),
            "p2_functional_retention_rate": s_a["p2_functional_retention_rate"],
            "p2_functional_retention_ci95": s_a["p2_functional_retention_ci95"],
            "p2_semantic_retention_rate": s_a["p2_semantic_retention_rate"],
            "p2_unnecessary_revision_rate": s_a["p2_unnecessary_revision_rate"],
            "p2_functional_damage_rate": s_a["p2_functional_damage_rate"],
        },
        "main_64_worlds": {
            "summary_by_arm": main_rep["summary_by_arm"],
            "h3_paired_interventions": main_rep["h3_paired_interventions"],
            "shift_kind_breakdown": main_rep["shift_kind_breakdown"],
            "shift_kind_arm_A_detail": main_shift_detail,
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
        "adversarial_null_120_worlds": adv_rep,
        "subprocess_ipc_audit": ipc_audit,
    }
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if trace_chain:
        TRACE_PATH.write_text(json.dumps(trace_chain, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== P18-v8 CONFIRMATION COMPLETE ({result['total_wall_seconds']}s) ===", flush=True)
    print(f"Gates passed: {result['gates_passed_count']}/{result['gates_total_count']}", flush=True)
    for g, ok in gates.items():
        print(f"  {g:40s}: {'PASS' if ok else 'FAIL'}", flush=True)
    print(
        f"Retention (n={s_a['p2_n_unaff_known']}): Func={s_a['p2_functional_retention_rate']} CI95={s_a['p2_functional_retention_ci95']} "
        f"Sem={s_a['p2_semantic_retention_rate']} StrictV7={s_a['p2_unaffected_retention_rate']} "
        f"Unnec={s_a['p2_unnecessary_revision_rate']} Dmg={s_a['p2_functional_damage_rate']}",
        flush=True,
    )
    print(f"Std Null 300: FP={null_rep['worlds_with_any_false_positive']}/300 upper95={null_rep['clopper_pearson_one_sided_95_upper']} NullQ={null_rep['mean_questions_on_pure_noise']}", flush=True)
    print(f"Adv Null 120: FP={adv_rep['total_fp_worlds']}/120 upper95={adv_rep['clopper_pearson_one_sided_95_upper']}", flush=True)
    print(f"Primary Holm: {main_stats['primary_passed_holm_count']}/{main_stats['n_primary_contrasts']}", flush=True)
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        m = create_freeze_manifest()
        print("Created freeze:", FREEZE_PATH)
        print("freeze_manifest_sha256:", m["freeze_manifest_sha256"])
        for rel, h in m["code_sha256"].items():
            print(f"  {rel:34s} {h}")
    if args.execute:
        execute_frozen_confirmation()
