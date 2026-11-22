"""Phase C (Pre-Confirmation Freeze) & Phase D (One-Shot Independent Confirmation)
for P18-v9 / E2 Autonomous Representation Synthesis.

Strictly enforces:
  - 600 brand-new cryptographically random seeds in [5*10^12, 6*10^12):
      30 AND + 30 XOR + 30 BILINEAR (= 90 Nonlinear) + 30 SIMPLE_1D (= 120 Main)
      + 300 STD_NULL + 180 ADV_NULL (30 x 6 regimes),
    verified 0 overlap with ALL v5 (64), v6 (360), v7 (492), v8 (496), and all dev seeds.
  - Pre-confirmation freeze manifest (CONFIRMATION_FREEZE_V9_E2.json) with exact SHA-256 locks,
    honest human-prior grammar & sample-size-bound disclosure, and 0.75x conservative-shrinkage
    a priori power plan.
  - Hard pre-execution hash lock verification before running Phase D.
  - One-shot execution with max 2 CPU workers, 1 thread per worker, plus 6-seed subprocess IPC audit.
  - Strict Holm-Bonferroni FWER = 0.05 gates (zero nominal-p substitution for Holm!).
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

from p18_v9_e2.analysis_e2 import (  # noqa: E402
    build_e2_statistical_report,
    compute_e2_conservative_power_plan,
)
from p18_v9_e2.core_e2 import (  # noqa: E402
    E2_ARMS,
    HUMAN_PRIOR_GRAMMAR_DISCLOSURE,
    PROVENANCE_CORE_SYNTHESIS,
    E2SynthesisCore,
    deliver_question_e2,
)
from p18_v9_e2.core_worker_ipc_e2 import SubprocessCoreClientE2  # noqa: E402
from p18_v9_e2.e2_world import (  # noqa: E402
    E2_ADVERSARIAL_REGIMES,
    E2_NONLINEAR_KINDS,
    E2World,
    canonical_digest,
)
from p18_v9_e2.runner_e2 import (  # noqa: E402
    audit_e2_core_no_leakage,
    run_e2_batch,
    run_e2_null_batch,
    sha_file,
)

ARTIFACTS_DIR = REPO_ROOT / "p18_v9_e2/artifacts"
FREEZE_PATH = ARTIFACTS_DIR / "CONFIRMATION_FREEZE_V9_E2.json"
RESULT_PATH = ARTIFACTS_DIR / "CONFIRMATION_RESULT_V9_E2.json"
IPC_AUDIT_PATH = ARTIFACTS_DIR / "SUBPROCESS_IPC_AUDIT_V9_E2.json"

FROZEN_CODE_FILES = (
    "p18_v9_e2/e2_world.py",
    "p18_v9_e2/core_e2.py",
    "p18_v9_e2/core_worker_ipc_e2.py",
    "p18_v9_e2/runner_e2.py",
    "p18_v9_e2/analysis_e2.py",
    "p18_v9_e2/confirmation_e2.py",
)

MAIN_KINDS = (
    "E2_CONJUNCTION_AND",
    "E2_XOR_INTERACTION",
    "E2_BILINEAR_PRODUCT",
    "E2_SIMPLE_1D_CONTROL",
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
        "p18_v9_e2/artifacts/*.json",
    ):
        scan_paths.extend(REPO_ROOT.glob(pat))

    for p in scan_paths:
        if p.name in (FREEZE_PATH.name, RESULT_PATH.name, IPC_AUDIT_PATH.name):
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            _extract_ints_recursive(data, forbidden)
        except Exception:  # noqa: BLE001
            continue
    return forbidden


def draw_disjoint_crypto_seeds(count: int, forbidden: Set[int]) -> List[int]:
    lo = 5 * 10**12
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
    n_per_main_kind: int = 40,
    n_std_null: int = 300,
    n_adv_per_regime: int = 30,
    dev_report_path: Path = ARTIFACTS_DIR / "phase_b_dev_v5.json",
    phase_a_path: Path = ARTIFACTS_DIR / "phase_a_contract_audit.json",
) -> Dict[str, Any]:
    if FREEZE_PATH.exists():
        raise FileExistsError(f"Freeze manifest already exists and must NOT be overwritten: {FREEZE_PATH}")

    leak = audit_e2_core_no_leakage(REPO_ROOT / "p18_v9_e2/core_e2.py")
    assert leak["clean"], f"Refusing to freeze: AST leakage audit failed: {leak['violations']}"

    dev_rep = json.loads(dev_report_path.read_text(encoding="utf-8"))
    power_plan = compute_e2_conservative_power_plan(
        dev_rep["statistics_dev"],
        planned_n_nonlinear=3 * n_per_main_kind,
        planned_n_std_null=n_std_null,
        planned_n_adv_per_regime=n_adv_per_regime,
        shrinkage=0.75,
        alpha_fwer=0.05,
    )

    forbidden = collect_all_forbidden_seeds()
    n_main_total = len(MAIN_KINDS) * n_per_main_kind
    n_adv_total = len(E2_ADVERSARIAL_REGIMES) * n_adv_per_regime
    total_needed = n_main_total + n_std_null + n_adv_total
    all_new = draw_disjoint_crypto_seeds(total_needed, forbidden)

    idx = 0
    main_by_kind: Dict[str, List[int]] = {}
    for k in MAIN_KINDS:
        main_by_kind[k] = all_new[idx : idx + n_per_main_kind]
        idx += n_per_main_kind
    std_null_seeds = all_new[idx : idx + n_std_null]
    idx += n_std_null
    adv_by_regime: Dict[str, List[int]] = {}
    for reg in E2_ADVERSARIAL_REGIMES:
        adv_by_regime[reg] = all_new[idx : idx + n_adv_per_regime]
        idx += n_adv_per_regime

    # Explicit overlap checks against ALL v5 (64), v6 (360), v7 (492), v8 (496) freezes!
    prior_checks = [
        ("v5", "p18_self_inquiry/artifacts/CONFIRMATION_FREEZE.json", 10**12, 2 * 10**12, 64),
        ("v6", "p18_v6/artifacts/CONFIRMATION_FREEZE_V6.json", 2 * 10**12, 3 * 10**12, 360),
        ("v7", "p18_v7/artifacts/CONFIRMATION_FREEZE_V7.json", 3 * 10**12, 4 * 10**12, 492),
        ("v8", "p18_v8/artifacts/CONFIRMATION_FREEZE_V8.json", 4 * 10**12, 5 * 10**12, 496),
    ]
    new_set = set(all_new)
    assert len(new_set) == total_needed
    assert not new_set.intersection(forbidden)
    for tag, rel, lo, hi, expected_cnt in prior_checks:
        pdata = json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))
        ps: Set[int] = set()
        _extract_ints_recursive(pdata, ps)
        ps = {s for s in ps if lo <= s < hi}
        assert len(ps) == expected_cnt, f"Expected {expected_cnt} {tag} seeds, got {len(ps)}"
        assert not new_set.intersection(ps), f"Overlap with {tag} confirmation seeds!"

    manifest: Dict[str, Any] = {
        "schema": "pm_p18_v9_e2_confirmation_freeze_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_reference": {
            "branch": "research/ag-p18-core-v8",
            "commit": "60dac056c1ee5c43681c0433990f4f3f85262969",
            "v8_preserved_status": "12/12 PASS, 13/13 Holm, 100% functional retention, 0/300 Null, 0/120 AdvNull",
        },
        "human_prior_grammar_disclosure": HUMAN_PRIOR_GRAMMAR_DISCLOSURE,
        "phase_a_audit_sha256": sha_file(phase_a_path),
        "dev_calibration_report": str(dev_report_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "dev_calibration_sha256": sha_file(dev_report_path),
        "code_sha256": compute_code_hashes(),
        "leakage_audit": leak,
        "scientific_scope_disclosure": {
            "what_is_claimed": (
                "Core autonomously synthesizes composite 2-variable relations (PARTITION_2D or PRODUCT_2D) "
                "bottom-up from unexplained 1D residuals within a disclosed human-provided primitive compositional "
                "grammar, generates discriminating relational questions to actively steer 2 sensors across quadrants, "
                "validates candidates via strictly prospective nested-null e-process, and reuses them in unseen goals."
            ),
            "what_is_NOT_claimed": (
                "We do NOT claim zero-prior concept invention or discovery of human-unknown real-world physical laws. "
                "We do NOT claim <=1% 95% confidence upper bound on Adversarial Nulls from N=30/regime or N=180 pooled; "
                "exact Clopper-Pearson sample-size-honest upper bounds are reported for every regime."
            ),
        },
        "protocol": {
            "arms": list(E2_ARMS),
            "steps": 220,
            "reset_every": 14,
            "obs_noise_std": 0.015,
            "include_noise_trap": True,
            "n_per_main_kind": n_per_main_kind,
            "n_nonlinear_total": 3 * n_per_main_kind,
            "n_simple_1d_control": n_per_main_kind,
            "n_std_null": n_std_null,
            "n_adv_per_regime": n_adv_per_regime,
            "n_adv_total": n_adv_total,
            "max_workers": 2,
            "threads_per_worker": 1,
            "subprocess_ipc_audit_seeds_count": 6,
            "seed_range": "[5000000000000, 6000000000000)",
            "prior_v5_v6_v7_v8_overlap_count": 0,
            "historical_dev_overlap_count": 0,
            "total_forbidden_seeds_checked": len(forbidden),
        },
        "a_priori_power_plan": power_plan,
        "preregistered_gates": {
            "G1_h1_beats_exact_1d_ceilings_holm": "A2 beats Bayes1D_Bal, OOS1D_Bal, and Bayes1D_Uni across 120 nonlinear worlds after Holm FWER 0.05",
            "G2_h1_beats_a0_a1_a3_holm": "A2 beats A0_FIXED_1D, A1_EXPANDED_NO_Q, and A3_STRONG_QFREE on balanced heldout MSE after Holm FWER 0.05",
            "G3_h1_all_three_nonlinear_kinds": "A2 beats Bayes1D_Bal (gain > 0.02, p_perm < 0.01) on EACH of AND, XOR, and BILINEAR individually (n=40 each)",
            "G4_h2_form_invariance": "World-mean A2_FORM paired action diff == 0.0000",
            "G5_h2_content_causality_world_level": "World-mean A2_C2_SWAP >= 0.50 AND world-level p_perm < 0.001 (0 directive keys)",
            "G6_h3_active_multivar_intervention_holm": "A2 beats A2_NO_STEER (BalMSE) AND A1_EXPANDED_NO_Q (QuadMin) after Holm FWER 0.05",
            "G7_h4_unseen_goal_reuse_holm": "A2(ALLOW) beats DENY, DROP_2D_KEEP_1D, REPLACE_WRONG_2D, A0_FIXED_1D, and A3_STRONG_QFREE after Holm FWER 0.05 AND ALLOW > SHUFFLE",
            "G8_h5_simple_1d_false_complexity": "On 40 SIMPLE_1D worlds, A2 false_2d_complexity_rate <= 0.05 AND approved_1d_correct_rate >= 0.85",
            "G9_h5_std_null_fpr_sub_1pct": "On 300 STD_NULL worlds, 0/300 FP_any AND Clopper-Pearson 95% upper <= 0.01",
            "G10_h5_adv_null_robustness": "On 180 6-regime ADV_NULL worlds (30x6), overall_fp_2d_rate <= 0.01 AND overall_fp_any_rate <= 0.02 (honest sample-size upper bounds disclosed)",
            "G11_provenance_integrity": "100% of A2 approved 2D rules carry CORE_RESIDUAL_COMPOSITE_SYNTHESIS provenance & non-empty derivation trace",
            "G12_engineering_and_ipc_integrity": "Static AST clean + 160/160 resume bit-exact + 6/6 subprocess-IPC isolated, oracle-rejected, and bit-exact",
        },
        "seeds": {
            "main_by_kind": main_by_kind,
            "std_null_worlds": std_null_seeds,
            "adversarial_null_worlds_by_regime": adv_by_regime,
        },
    }
    manifest["freeze_manifest_sha256"] = canonical_digest(manifest)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    FREEZE_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def run_subprocess_ipc_audit_e2(kind_seeds: Sequence[Tuple[str, int]], *, steps: int = 220) -> Dict[str, Any]:
    rows = []
    for kind, seed in kind_seeds:
        w_in = E2World(int(seed), kind)
        w_ipc = w_in.clone()
        c_in = E2SynthesisCore(w_in.WIDTH, w_in.ACTIONS, arm="E2_A2_CORE_SYNTHESIS")
        rng = random.Random(int(seed) ^ 0x13579BDF)
        draws = [rng.randrange(w_in.ACTIONS) for _ in range(steps)]
        action_mismatches = 0
        oracle_rejection_ok = False
        mod_isolated = False

        with SubprocessCoreClientE2(w_ipc.WIDTH, w_ipc.ACTIONS, arm="E2_A2_CORE_SYNTHESIS") as client:
            mod_audit = client.audit_modules()
            mod_isolated = bool(mod_audit["isolated"] and not mod_audit["forbidden_modules_loaded"])
            try:
                client.call({"cmd": "prepare", "obs": [0.0] * w_ipc.WIDTH, "step": 0, "evaluator_spec": {}})
                oracle_rejection_ok = False
            except ValueError:
                oracle_rejection_ok = True

            obs_in = w_in.reset(unbiased=False)
            obs_ipc = w_ipc.reset(unbiased=False)
            for st in range(steps):
                if st > 0 and st % 14 == 0:
                    obs_in = w_in.reset(unbiased=False)
                    obs_ipc = w_ipc.reset(unbiased=False)
                p_in = c_in.prepare(obs_in, step=st)
                p_ipc = client.prepare(obs_ipc, step=st)
                q_in, _ = deliver_question_e2("A2", p_in, st, w_in.WIDTH, w_in.ACTIONS)
                q_ipc, _ = deliver_question_e2("A2", p_ipc, st, w_ipc.WIDTH, w_ipc.ACTIONS)
                d_in = c_in.act(draw=draws[st], effective_question=q_in)
                d_ipc = client.act(draw=draws[st], effective_question=q_ipc)
                if d_in["action"] != d_ipc["action"]:
                    action_mismatches += 1
                obs_in = w_in.step(d_in["action"])
                obs_ipc = w_ipc.step(d_ipc["action"])
                c_in.observe(obs_in)
                client.observe(obs_ipc)

            sha_in = canonical_digest(c_in.checkpoint())
            sha_ipc = canonical_digest(client.checkpoint())
            rows.append({
                "kind": kind,
                "seed": int(seed),
                "steps_verified": steps,
                "wire_messages_sent": client.wire_messages_sent,
                "child_process_isolated": mod_isolated,
                "oracle_wire_rejection_ok": oracle_rejection_ok,
                "action_mismatches": action_mismatches,
                "inprocess_final_sha256": sha_in,
                "subprocess_final_sha256": sha_ipc,
                "bit_exact_match": sha_in == sha_ipc,
            })

    return {
        "schema": "pm_p18_v9_e2_subprocess_ipc_audit_v1",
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
    stored_fsha = freeze["freeze_manifest_sha256"]
    recomp_fsha = canonical_digest({k: v for k, v in freeze.items() if k != "freeze_manifest_sha256"})
    assert stored_fsha == recomp_fsha, "Freeze manifest tampered!"
    live_hashes = compute_code_hashes()
    for rel, expected in freeze["code_sha256"].items():
        assert live_hashes[rel] == expected, f"Code hash mismatch for {rel}: frozen={expected} live={live_hashes[rel]}"

    t_start = time.perf_counter()
    proto = freeze["protocol"]
    main_pairs: List[Tuple[str, int]] = [
        (k, int(s))
        for k in MAIN_KINDS
        for s in freeze["seeds"]["main_by_kind"][k]
    ]
    std_null_pairs: List[Tuple[str, int]] = [("STD_NULL", int(s)) for s in freeze["seeds"]["std_null_worlds"]]
    adv_pairs: List[Tuple[str, int]] = [
        (reg, int(s))
        for reg, slist in freeze["seeds"]["adversarial_null_worlds_by_regime"].items()
        for s in slist
    ]

    print(f"[Phase D v9-E2] Verified freeze {stored_fsha[:12]}... Running Main ({len(main_pairs)} worlds x 5 arms)...", flush=True)
    main_rep = run_e2_batch(
        main_pairs,
        steps=proto["steps"],
        reset_every=proto["reset_every"],
        obs_noise_std=proto["obs_noise_std"],
        arms=proto["arms"],
        max_workers=proto["max_workers"],
        record_trace_first_per_kind=True,
    )
    main_stats = build_e2_statistical_report(main_rep, alpha_fwer=0.05)

    print(f"[Phase D v9-E2] Main done ({main_rep['wall_seconds']}s). Running Std Null ({len(std_null_pairs)} worlds)...", flush=True)
    std_null_rep = run_e2_null_batch(std_null_pairs, steps=proto["steps"], max_workers=proto["max_workers"])

    print(f"[Phase D v9-E2] Std Null done ({std_null_rep['wall_seconds']}s). Running Adv Null ({len(adv_pairs)} worlds)...", flush=True)
    adv_null_rep = run_e2_null_batch(adv_pairs, steps=proto["steps"], max_workers=proto["max_workers"])

    ipc_seeds: List[Tuple[str, int]] = []
    for k in E2_NONLINEAR_KINDS:
        for s in freeze["seeds"]["main_by_kind"][k][:2]:
            ipc_seeds.append((k, int(s)))
    print(f"[Phase D v9-E2] Adv Null done ({adv_null_rep['wall_seconds']}s). Running Subprocess IPC Audit ({len(ipc_seeds)} seeds)...", flush=True)
    ipc_audit = run_subprocess_ipc_audit_e2(ipc_seeds, steps=proto["steps"])
    IPC_AUDIT_PATH.write_text(json.dumps(ipc_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    prim = {c["contrast"]: c for c in main_stats["primary_contrasts_holm"]}
    h2_sum = main_rep["h2_paired_question_causality"]
    h2_wt = main_stats["h2_world_level_test"]
    nl_a2 = main_rep["nonlinear_pooled_summary"]["E2_A2_CORE_SYNTHESIS"]
    s1d_a2 = main_rep["by_kind"]["E2_SIMPLE_1D_CONTROL"]["by_arm"]["E2_A2_CORE_SYNTHESIS"]
    pk_tests = main_stats["per_kind_secondary_tests"]

    # Provenance check on every approved 2D rule across all nonlinear worlds
    appr_2d_rows = [
        r["arms"]["E2_A2_CORE_SYNTHESIS"]
        for r in main_rep["per_world"]
        if r["kind"] in E2_NONLINEAR_KINDS and r["arms"]["E2_A2_CORE_SYNTHESIS"]["approved_2d_correct_sensors"]
    ]
    prov_ok = len(appr_2d_rows) > 0 and all(
        d["approved_2d_provenance"] == PROVENANCE_CORE_SYNTHESIS and d["approved_2d_origin_trigger"] is not None
        for d in appr_2d_rows
    )

    all_3_kinds_ok = all(
        main_rep["by_kind"][k]["by_arm"]["E2_A2_CORE_SYNTHESIS"]["gain_over_bayes_1d_bal_mean"] > 0.02
        and pk_tests[k]["A2_vs_Bayes1D"]["p_perm_one_sided"] < 0.01
        for k in E2_NONLINEAR_KINDS
    )

    gates = {
        "G1_h1_beats_exact_1d_ceilings_holm": bool(
            prim["H1_BalMSE: A2 vs Bayes1D"]["pass_holm_0_05"]
            and prim["H1_BalMSE: A2 vs OOS1D"]["pass_holm_0_05"]
            and prim["H1_UniMSE: A2 vs Bayes1D"]["pass_holm_0_05"]
        ),
        "G2_h1_beats_a0_a1_a3_holm": bool(
            prim["H1_BalMSE: A2 vs A0_FIXED_1D"]["pass_holm_0_05"]
            and prim["H1_BalMSE: A2 vs A1_EXPANDED_NO_Q"]["pass_holm_0_05"]
            and prim["H1_BalMSE: A2 vs A3_STRONG_QFREE"]["pass_holm_0_05"]
        ),
        "G3_h1_all_three_nonlinear_kinds": bool(all_3_kinds_ok),
        "G4_h2_form_invariance": bool(h2_sum["world_mean_a2_form_diff"] == 0.0),
        "G5_h2_content_causality_world_level": bool(
            (h2_sum["world_mean_a2_c2_diff"] or 0.0) >= 0.50
            and h2_wt is not None
            and h2_wt["p_perm_one_sided"] < 0.001
        ),
        "G6_h3_active_multivar_intervention_holm": bool(
            prim["H3_BalMSE: A2 vs A2_NO_STEER"]["pass_holm_0_05"]
            and prim["H3_QuadMin: A2 vs A1_EXPANDED_NO_Q"]["pass_holm_0_05"]
        ),
        "G7_h4_unseen_goal_reuse_holm": bool(
            prim["H4_Goal: A2(ALLOW) vs A2(DENY)"]["pass_holm_0_05"]
            and prim["H4_Goal: A2(ALLOW) vs A2(DROP_2D)"]["pass_holm_0_05"]
            and prim["H4_Goal: A2(ALLOW) vs A2(WRONG_2D)"]["pass_holm_0_05"]
            and prim["H4_Goal: A2(ALLOW) vs A0_FIXED_1D"]["pass_holm_0_05"]
            and prim["H4_Goal: A2(ALLOW) vs A3_STRONG_QFREE"]["pass_holm_0_05"]
            and nl_a2["goal_allow_mean"] > nl_a2["goal_shuffle_mean"]
        ),
        "G8_h5_simple_1d_false_complexity": bool(
            s1d_a2["false_2d_complexity_rate"] <= 0.05
            and s1d_a2["approved_1d_correct_rate"] >= 0.85
        ),
        "G9_h5_std_null_fpr_sub_1pct": bool(
            std_null_rep["total_fp_any_worlds"] == 0
            and std_null_rep["clopper_pearson_95_upper_any"] <= 0.01
        ),
        "G10_h5_adv_null_robustness": bool(
            adv_null_rep["overall_fp_2d_rate"] <= 0.01
            and adv_null_rep["overall_fp_any_rate"] <= 0.02
        ),
        "G11_provenance_integrity": bool(prov_ok),
        "G12_engineering_and_ipc_integrity": bool(
            main_rep["leakage_audit"]["clean"]
            and main_rep["all_resume_bit_exact"]
            and ipc_audit["all_isolated"]
            and ipc_audit["all_oracle_wire_rejected"]
            and ipc_audit["all_bit_exact"]
        ),
    }

    result = {
        "schema": "pm_p18_v9_e2_confirmation_result_v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "total_wall_seconds": round(time.perf_counter() - t_start, 3),
        "freeze_manifest_sha256": stored_fsha,
        "code_sha256": live_hashes,
        "gates_passed_count": sum(1 for v in gates.values() if v),
        "gates_total_count": len(gates),
        "gates": gates,
        "main_160_worlds": {
            "by_kind": main_rep["by_kind"],
            "nonlinear_pooled_summary": main_rep["nonlinear_pooled_summary"],
            "h2_paired_question_causality": main_rep["h2_paired_question_causality"],
            "sample_approved_rules": main_rep["sample_approved_rules"],
            "statistics": main_stats,
            "all_resume_bit_exact": main_rep["all_resume_bit_exact"],
            "leakage_audit": main_rep["leakage_audit"],
            "wall_seconds": main_rep["wall_seconds"],
            "per_world": main_rep["per_world"],
        },
        "std_null_300_worlds": std_null_rep,
        "adv_null_180_worlds": adv_null_rep,
        "subprocess_ipc_audit": ipc_audit,
    }
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"\n=== P18-v9/E2 CONFIRMATION COMPLETE ({result['total_wall_seconds']}s) ===", flush=True)
    print(f"Gates passed: {result['gates_passed_count']}/{result['gates_total_count']}", flush=True)
    for g, ok in gates.items():
        print(f"  {g:42s}: {'PASS' if ok else 'FAIL'}", flush=True)
    print(f"Primary Holm: {main_stats['primary_passed_holm_count']}/{main_stats['n_primary_contrasts']}", flush=True)
    print(f"Std Null 300: FP_any={std_null_rep['total_fp_any_worlds']}/300 FP_2D={std_null_rep['total_fp_2d_worlds']}/300 upper95={std_null_rep['clopper_pearson_95_upper_any']}", flush=True)
    print(f"Adv Null 180: FP_any={adv_null_rep['total_fp_any_worlds']}/180 FP_2D={adv_null_rep['total_fp_2d_worlds']}/180 upper95_any={adv_null_rep['clopper_pearson_95_upper_any']}", flush=True)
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
        print("underpowered:", m["a_priori_power_plan"]["underpowered_contrasts_disclosed"])
        for rel, h in m["code_sha256"].items():
            print(f"  {rel:34s} {h}")
    if args.execute:
        execute_frozen_confirmation()
