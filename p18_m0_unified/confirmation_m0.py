"""Phase C (Pre-Confirmation Freeze) & Phase D (One-Shot Independent Confirmation)
for P18-M0 — Unified Core Capability Accumulation.

Strictly enforces:
  - 532 brand-new cryptographically random seeds in [7*10^12, 8*10^12):
      84 Main Mixed 1D+2D (12 x 7 shift regimes)
      + 28 Phase-11 Generalization (14 GEN_PERMUTED + 14 GEN_DYNAMICS_SHIFT)
      + 300 Std Null + 120 Adv Null (20 x 6 regimes),
    verified 0 overlap with ALL v5 (64), v6 (360), v7 (492), v8 (496), v9 (640), and all dev seeds.
  - Pre-confirmation freeze manifest (CONFIRMATION_FREEZE_M0.json) with exact SHA-256 locks,
    Phase-A code/statistical disclosures, and 0.75x conservative-shrinkage a priori power plan.
  - Hard pre-execution hash verification before Phase D.
  - One-shot execution with max 2 CPU workers, 1 thread per worker, plus 6-seed subprocess IPC audit.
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

from p18_v9_e2.e2_world import E2_ADVERSARIAL_REGIMES  # noqa: E402
from p18_m0_unified.analysis_m0 import (  # noqa: E402
    build_m0_statistical_report,
    compute_m0_conservative_power_plan,
)
from p18_m0_unified.core_unified import HUMAN_PRIOR_GRAMMAR_DISCLOSURE, UnifiedInquiryCore  # noqa: E402
from p18_m0_unified.core_worker_ipc_m0 import SubprocessCoreClientM0  # noqa: E402
from p18_m0_unified.runner_m0 import (  # noqa: E402
    PRIMARY_CONFIRM_ARMS,
    audit_core_no_leakage,
    run_m0_batch,
    run_m0_null_batch,
    sha_file,
)
from p18_m0_unified.worlds_m0 import (  # noqa: E402
    M0_SHIFT_KINDS,
    MixedRelationalWorld,
    audit_world_identifiability_and_reachability,
    canonical_digest,
)

ARTIFACTS_DIR = REPO_ROOT / "p18_m0_unified/artifacts"
FREEZE_PATH = ARTIFACTS_DIR / "CONFIRMATION_FREEZE_M0.json"
RESULT_PATH = ARTIFACTS_DIR / "CONFIRMATION_RESULT_M0.json"
IPC_AUDIT_PATH = ARTIFACTS_DIR / "SUBPROCESS_IPC_AUDIT_M0.json"

FROZEN_CODE_FILES = (
    "p18_m0_unified/worlds_m0.py",
    "p18_m0_unified/core_unified.py",
    "p18_m0_unified/core_worker_ipc_m0.py",
    "p18_m0_unified/baselines_m0.py",
    "p18_m0_unified/runner_m0.py",
    "p18_m0_unified/analysis_m0.py",
    "p18_m0_unified/confirmation_m0.py",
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
    for pat in (
        "p18_self_inquiry/artifacts/*.json",
        "p18_v6/artifacts/*.json",
        "p18_v7/artifacts/*.json",
        "p18_v8/artifacts/*.json",
        "p18_v9_e2/artifacts/*.json",
        "p18_m0_unified/artifacts/*.json",
    ):
        for p in REPO_ROOT.glob(pat):
            if p.name in (FREEZE_PATH.name, RESULT_PATH.name, IPC_AUDIT_PATH.name):
                continue
            try:
                _extract_ints_recursive(json.loads(p.read_text(encoding="utf-8")), forbidden)
            except Exception:  # noqa: BLE001
                continue
    return forbidden


def draw_disjoint_crypto_seeds(count: int, forbidden: Set[int]) -> List[int]:
    lo = 7 * 10**12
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


def run_subprocess_ipc_audit_m0(shift_seeds: Sequence[Tuple[str, int]]) -> Dict[str, Any]:
    rows = []
    for sk, seed in shift_seeds:
        w_in = MixedRelationalWorld(int(seed), sk)
        w_ipc = w_in.clone()
        c_in = UnifiedInquiryCore(w_in.WIDTH, w_in.ACTIONS, mode="U_FULL")
        rng = random.Random(int(seed) ^ 0x13572468)
        steps = 180
        draws = [rng.randrange(w_in.ACTIONS) for _ in range(steps)]
        mismatches = 0
        with SubprocessCoreClientM0(w_ipc.WIDTH, w_ipc.ACTIONS, mode="U_FULL") as client:
            ma = client.audit_modules()
            isolated = bool(ma["isolated"] and not ma["forbidden_modules_loaded"])
            try:
                client.call({"cmd": "prepare", "obs": [0.0] * w_ipc.WIDTH, "step": 0, "shift_kind": "LEAK"})
                wire_rej = False
            except ValueError:
                wire_rej = True
            oi = w_in.reset(unbiased=False)
            op = w_ipc.reset(unbiased=False)
            for st in range(steps):
                if st == 110:
                    w_in.trigger_phase2()
                    w_ipc.trigger_phase2()
                    oi = w_in.reset(unbiased=False)
                    op = w_ipc.reset(unbiased=False)
                elif st > 0 and st % 14 == 0:
                    oi = w_in.reset(unbiased=False)
                    op = w_ipc.reset(unbiased=False)
                pi = c_in.prepare(oi, step=st)
                pp = client.prepare(op, step=st)
                di = c_in.act(draw=draws[st], effective_question=pi["selected"])
                dp = client.act(draw=draws[st], effective_question=pp["selected"])
                if di["action"] != dp["action"]:
                    mismatches += 1
                oi = w_in.step(di["action"])
                op = w_ipc.step(dp["action"])
                c_in.observe(oi)
                client.observe(op)
            s_in = canonical_digest(c_in.checkpoint())
            s_ipc = canonical_digest(client.checkpoint())
            rows.append({
                "shift_kind": sk, "seed": int(seed), "steps_verified": steps,
                "child_process_isolated": isolated, "oracle_wire_rejection_ok": wire_rej,
                "action_mismatches": mismatches, "inprocess_final_sha256": s_in,
                "subprocess_final_sha256": s_ipc, "bit_exact_match": s_in == s_ipc,
            })
    return {
        "schema": "pm_p18_m0_subprocess_ipc_audit_v1",
        "n_seeds_audited": len(rows),
        "all_isolated": all(r["child_process_isolated"] for r in rows),
        "all_oracle_wire_rejected": all(r["oracle_wire_rejection_ok"] for r in rows),
        "all_bit_exact": all(r["bit_exact_match"] and r["action_mismatches"] == 0 for r in rows),
        "per_seed": rows,
    }


def create_freeze_manifest(
    *,
    n_per_shift: int = 12,
    n_gen_per_shift: int = 2,
    n_std_null: int = 300,
    n_adv_per_regime: int = 20,
    dev_report_path: Path = ARTIFACTS_DIR / "phase_b_dev_m0_v2.json",
    phase_a_path: Path = ARTIFACTS_DIR / "phase_a_m0_audit.json",
) -> Dict[str, Any]:
    if FREEZE_PATH.exists():
        raise FileExistsError(f"Freeze manifest already exists: {FREEZE_PATH}")

    leak = audit_core_no_leakage(REPO_ROOT / "p18_m0_unified/core_unified.py")
    assert leak["clean"], f"AST leakage failed: {leak['violations']}"
    ident = audit_world_identifiability_and_reachability()
    assert ident["all_regimes_identifiable_and_reachable"], "World identifiability/reachability audit failed"

    dev_rep = json.loads(dev_report_path.read_text(encoding="utf-8"))
    power_plan = compute_m0_conservative_power_plan(
        dev_rep["statistics_dev"],
        planned_n_per_shift=n_per_shift,
        shrinkage=0.75,
        alpha_fwer=0.05,
    )

    forbidden = collect_all_forbidden_seeds()
    n_main = len(M0_SHIFT_KINDS) * n_per_shift
    n_gp = len(M0_SHIFT_KINDS) * n_gen_per_shift
    n_gd = len(M0_SHIFT_KINDS) * n_gen_per_shift
    n_adv = len(E2_ADVERSARIAL_REGIMES) * n_adv_per_regime
    tot = n_main + n_gp + n_gd + n_std_null + n_adv
    all_new = draw_disjoint_crypto_seeds(tot, forbidden)

    idx = 0
    main_by_shift: Dict[str, List[int]] = {}
    for sk in M0_SHIFT_KINDS:
        main_by_shift[sk] = all_new[idx : idx + n_per_shift]
        idx += n_per_shift
    gp_by_shift: Dict[str, List[int]] = {}
    for sk in M0_SHIFT_KINDS:
        gp_by_shift[sk] = all_new[idx : idx + n_gen_per_shift]
        idx += n_gen_per_shift
    gd_by_shift: Dict[str, List[int]] = {}
    for sk in M0_SHIFT_KINDS:
        gd_by_shift[sk] = all_new[idx : idx + n_gen_per_shift]
        idx += n_gen_per_shift
    std_null_seeds = all_new[idx : idx + n_std_null]
    idx += n_std_null
    adv_by_reg: Dict[str, List[int]] = {}
    for reg in E2_ADVERSARIAL_REGIMES:
        adv_by_reg[reg] = all_new[idx : idx + n_adv_per_regime]
        idx += n_adv_per_regime

    # Verify 0 overlap with ALL v5..v9 confirmation freezes (2,052 prior seeds!)
    prior = [
        ("v5", "p18_self_inquiry/artifacts/CONFIRMATION_FREEZE.json", 10**12, 2 * 10**12, 64),
        ("v6", "p18_v6/artifacts/CONFIRMATION_FREEZE_V6.json", 2 * 10**12, 3 * 10**12, 360),
        ("v7", "p18_v7/artifacts/CONFIRMATION_FREEZE_V7.json", 3 * 10**12, 4 * 10**12, 492),
        ("v8", "p18_v8/artifacts/CONFIRMATION_FREEZE_V8.json", 4 * 10**12, 5 * 10**12, 496),
        ("v9", "p18_v9_e2/artifacts/CONFIRMATION_FREEZE_V9_E2.json", 5 * 10**12, 6 * 10**12, 640),
    ]
    ns = set(all_new)
    assert len(ns) == tot and not ns.intersection(forbidden)
    for tag, rel, lo, hi, cnt in prior:
        ps: Set[int] = set()
        _extract_ints_recursive(json.loads((REPO_ROOT / rel).read_text(encoding="utf-8")), ps)
        ps = {s for s in ps if lo <= s < hi}
        assert len(ps) == cnt and not ns.intersection(ps), f"Overlap or mismatch on {tag}"

    # Deterministic Phase-11 dynamics-shift parameters locked at freeze time!
    rng_gd = random.Random(700000180001)
    gd_alphas = [round(rng_gd.uniform(0.72, 0.92), 3) for _ in range(n_gd)]
    gd_noises = [round(rng_gd.uniform(0.015, 0.032), 4) for _ in range(n_gd)]
    gd_biases = [rng_gd.choice(["BIASED_HIGH", "UNIFORM_SHIFTED"]) for _ in range(n_gd)]

    manifest: Dict[str, Any] = {
        "schema": "pm_p18_m0_confirmation_freeze_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_references": {
            "v8_commit": "60dac056c1ee5c43681c0433990f4f3f85262969",
            "v9_e2_commit": "73cc299d00e691bf1aea95a919aa2f60f40eb839",
            "argon_audit": "PROTOMIND_INDEPENDENT_SCIENTIFIC_AUDIT_20261122_KO.md",
        },
        "human_prior_grammar_disclosure": HUMAN_PRIOR_GRAMMAR_DISCLOSURE,
        "phase_a_audit_sha256": sha_file(phase_a_path),
        "dev_calibration_report": str(dev_report_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "dev_calibration_sha256": sha_file(dev_report_path),
        "code_sha256": compute_code_hashes(),
        "leakage_audit": leak,
        "identifiability_audit": ident,
        "scientific_scope_and_honesty_disclosures": {
            "statistical_guarantee_scope": (
                "Exact anytime-valid control via de la Pena supermartingale holds ONLY for H0_locked "
                "under conditionally symmetric zero-mean noise; AR(1), non-stationarity, imperfect-1D-lock "
                "bias, and Phase-2 revision gates are validated empirically only."
            ),
            "depth2_m1_separation": (
                "P18-M0 tests capability accumulation (1D+2D discovery, revision, preservation, planning) inside "
                "one UnifiedInquiryCore. Depth-2 concept reification is NOT claimed here and is deferred to "
                "P18-M1-Concept-Reification (KnowledgeRecord already includes concept_id, depends_on, revision_id, "
                "provenance, validity_scope)."
            ),
            "adv_null_sample_size_honesty": (
                "120 adversarial null worlds (20 x 6 regimes) yield 95% Clopper-Pearson upper bound ~0.0247 "
                "overall and ~0.1391 per regime at 0 FP — never claimed as <= 1% upper bound."
            ),
        },
        "protocol": {
            "primary_confirm_arms": list(PRIMARY_CONFIRM_ARMS),
            "p1_steps": 320,
            "p2_steps": 220,
            "null_steps": 220,
            "n_per_shift": n_per_shift,
            "n_main_total": n_main,
            "n_gen_permuted": n_gp,
            "n_gen_dynamics_shift": n_gd,
            "n_std_null": n_std_null,
            "n_adv_total": n_adv,
            "total_new_confirmation_seeds": tot,
            "max_workers": 2,
            "threads_per_worker": 1,
            "seed_range": "[7000000000000, 8000000000000)",
            "prior_v5_v6_v7_v8_v9_overlap_count": 0,
            "total_forbidden_seeds_checked": len(forbidden),
        },
        "a_priori_power_plan": power_plan,
        "preregistered_gates": {
            "G1_h_cum_1d_and_2d_accumulation_holm": "U_FULL beats V8_ONLY on P1 1D+2D simultaneous discovery AND beats U_NO_2D on Law B MSE (Holm 0.05) AND 1D rate >= V8_ONLY - 0.05",
            "G2_h_rev_beats_v9_and_norev_holm": "U_FULL beats V9_E2_ONLY AND U_NO_STRUCTURAL_REVISION on Phase-2 shifted MSE (Holm 0.05)",
            "G3_h_rev_structural_beats_param_only_holm": "U_FULL beats U_PARAM_ONLY on structural-shift MSE (AND->XOR, XOR->AND, SENSOR_SWAP; Holm 0.05)",
            "G4_h_rev_and_joint_beat_dual_expert_holm": "U_FULL beats U_DUAL_EXPERT on Phase-2 shifted MSE AND all-world JointSuccess (Holm 0.05)",
            "G5_h_ret_unaffected_functional_preservation": "Unaffected conditional functional retention >= 0.90 (CI95 lower >= 0.80) AND wrongful retraction <= 0.05",
            "G6_h_ret_invariant_specificity": "On NO_SHIFT + NOISE_SHIFT_ONLY, false_revision <= 0.10, false_retraction <= 0.05, AND inv_both_retained >= 0.70",
            "G7_h_plan_causal_reuse_holm": "U_FULL(ALLOW) beats REPLACE_STALE, DROP_REVISED, BLOCK_UNAFFECTED, and SHUFFLE on Phase-3 goals (Holm 0.05)",
            "G8_h_joint_beats_v9_and_dual_holm": "U_FULL beats V9_E2_ONLY AND U_DUAL_EXPERT on JointSuccess (Holm 0.05) AND U_FULL JointSuccess >= 0.45",
            "G9_std_null_fpr_sub_1pct": "On 300 STD_NULL worlds, 0/300 FP_any (Clopper-Pearson 95% upper <= 0.01) AND 0/300 false revisions",
            "G10_adv_null_robustness": "On 120 6-regime ADV_NULL worlds (20x6), fp_2d <= 0.01, fp_any <= 0.02, AND 0/120 false revisions",
            "G11_generalization_zero_core_edit": "On 28 unseen GEN_PERMUTED + GEN_DYNAMICS_SHIFT worlds (0 Core edits), unaff_cond_retention >= 0.90, shifted_recovery >= 0.50, and U_FULL JointSuccess > V9_E2_ONLY",
            "G12_engineering_and_ipc_integrity": "AST clean + identifiability clean + 100% resume bit-exact + 6/6 subprocess IPC isolated, oracle-rejected, bit-exact",
        },
        "gen_dynamics_params": {"alphas": gd_alphas, "noises": gd_noises, "biases": gd_biases},
        "seeds": {
            "main_by_shift": main_by_shift,
            "gen_permuted_by_shift": gp_by_shift,
            "gen_dynamics_by_shift": gd_by_shift,
            "std_null_worlds": std_null_seeds,
            "adv_null_by_regime": adv_by_reg,
        },
    }
    manifest["freeze_manifest_sha256"] = canonical_digest(manifest)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    FREEZE_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def execute_frozen_confirmation() -> Dict[str, Any]:
    if not FREEZE_PATH.exists():
        raise FileNotFoundError(f"Freeze missing: {FREEZE_PATH}")
    if RESULT_PATH.exists():
        raise FileExistsError(f"One-shot lock! Result already exists: {RESULT_PATH}")

    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    stored_fsha = freeze["freeze_manifest_sha256"]
    check_copy = {k: v for k, v in freeze.items() if k != "freeze_manifest_sha256"}
    assert canonical_digest(check_copy) == stored_fsha, "Freeze manifest tampered!"
    live_hashes = compute_code_hashes()
    for rel, exp in freeze["code_sha256"].items():
        assert live_hashes[rel] == exp, f"Code hash mismatch on {rel}!"

    t0 = time.perf_counter()
    proto = freeze["protocol"]
    seeds = freeze["seeds"]
    arms = tuple(proto["primary_confirm_arms"])

    main_pairs = [(sk, s) for sk in M0_SHIFT_KINDS for s in seeds["main_by_shift"][sk]]
    print(f"[Phase D 1/5] Main Mixed 1D+2D ({len(main_pairs)} worlds x {len(arms)} arms)...", flush=True)
    main_rep = run_m0_batch(main_pairs, p1_steps=proto["p1_steps"], p2_steps=proto["p2_steps"], arms=arms, max_workers=2)
    stats_conf = build_m0_statistical_report(main_rep, alpha_fwer=0.05)

    gp_pairs = [(sk, s) for sk in M0_SHIFT_KINDS for s in seeds["gen_permuted_by_shift"][sk]]
    gd_pairs = [(sk, s) for sk in M0_SHIFT_KINDS for s in seeds["gen_dynamics_by_shift"][sk]]
    gdp = freeze["gen_dynamics_params"]
    print(f"[Phase D 2/5] Main done ({main_rep['wall_seconds']}s). Phase-11 Generalization ({len(gp_pairs)+len(gd_pairs)}w, 0 Core edits)...", flush=True)
    gp_rep = run_m0_batch(gp_pairs, p1_steps=proto["p1_steps"], p2_steps=proto["p2_steps"], arms=("U_FULL", "V9_E2_ONLY"), max_workers=2)
    gd_rep = run_m0_batch(
        gd_pairs, decay_alphas=gdp["alphas"], noise_stds=gdp["noises"], init_bias_modes=gdp["biases"],
        p1_steps=proto["p1_steps"], p2_steps=proto["p2_steps"], arms=("U_FULL", "V9_E2_ONLY"), max_workers=2,
    )

    print(f"[Phase D 3/5] Standard Null ({len(seeds['std_null_worlds'])} worlds)...", flush=True)
    std_rep = run_m0_null_batch([("STD_NULL", s) for s in seeds["std_null_worlds"]], steps=proto["null_steps"], max_workers=2)

    adv_pairs = [(reg, s) for reg in E2_ADVERSARIAL_REGIMES for s in seeds["adv_null_by_regime"][reg]]
    print(f"[Phase D 4/5] 6-Regime Adversarial Null ({len(adv_pairs)} worlds)...", flush=True)
    adv_rep = run_m0_null_batch(adv_pairs, steps=proto["null_steps"], max_workers=2)

    print("[Phase D 5/5] Subprocess IPC Isolation Audit (6 confirmation seeds)...", flush=True)
    ipc_pairs = [(sk, seeds["main_by_shift"][sk][0]) for sk in M0_SHIFT_KINDS[:6]]
    ipc_audit = run_subprocess_ipc_audit_m0(ipc_pairs)
    IPC_AUDIT_PATH.write_text(json.dumps(ipc_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Evaluate all 12 preregistered gates strictly!
    prim = {c["contrast"]: c for c in stats_conf["primary_contrasts_holm"]}
    uf = main_rep["summary_by_arm"]["U_FULL"]
    v8 = main_rep["summary_by_arm"]["V8_ONLY"]
    gp_u, gp_v9 = gp_rep["summary_by_arm"]["U_FULL"], gp_rep["summary_by_arm"]["V9_E2_ONLY"]
    gd_u, gd_v9 = gd_rep["summary_by_arm"]["U_FULL"], gd_rep["summary_by_arm"]["V9_E2_ONLY"]
    gen_sh_rec = 0.5 * (gp_u["shifted_recovery_rate"] + gd_u["shifted_recovery_rate"])
    gen_un_ret = min(gp_u["unaff_cond_func_retention_rate"] or 0.0, gd_u["unaff_cond_func_retention_rate"] or 0.0)
    gen_j_u = 0.5 * (gp_u["joint_success_all_worlds_rate"] + gd_u["joint_success_all_worlds_rate"])
    gen_j_v9 = 0.5 * (gp_v9["joint_success_all_worlds_rate"] + gd_v9["joint_success_all_worlds_rate"])

    gates = {
        "G1_h_cum_1d_and_2d_accumulation_holm": bool(
            prim["H_CUM_P1Both: U_FULL vs V8_ONLY"]["pass_holm_0_05"]
            and prim["H_CUM_P1LawBMSE: U_FULL vs U_NO_2D"]["pass_holm_0_05"]
            and uf["p1_lawA_1d_rate"] >= v8["p1_lawA_1d_rate"] - 0.05
        ),
        "G2_h_rev_beats_v9_and_norev_holm": bool(
            prim["H_REV_ShMSE: U_FULL vs V9_E2_ONLY"]["pass_holm_0_05"]
            and prim["H_REV_ShMSE: U_FULL vs NO_REV"]["pass_holm_0_05"]
        ),
        "G3_h_rev_structural_beats_param_only_holm": bool(
            prim["H_REV_StructMSE: U_FULL vs PARAM_ONLY"]["pass_holm_0_05"]
        ),
        "G4_h_rev_and_joint_beat_dual_expert_holm": bool(
            prim["H_REV_ShMSE: U_FULL vs DUAL_EXPERT"]["pass_holm_0_05"]
            and prim["H_JOINT_All: U_FULL vs DUAL_EXPERT"]["pass_holm_0_05"]
        ),
        "G5_h_ret_unaffected_functional_preservation": bool(
            (uf["unaff_cond_func_retention_rate"] or 0.0) >= 0.90
            and (uf["unaff_cond_func_retention_ci95"] or [0.0, 0.0])[0] >= 0.80
            and (uf["unaff_cond_wrongful_retract_rate"] if uf["unaff_cond_wrongful_retract_rate"] is not None else 1.0) <= 0.05
        ),
        "G6_h_ret_invariant_specificity": bool(
            (uf["inv_false_revision_rate"] if uf["inv_false_revision_rate"] is not None else 1.0) <= 0.10
            and (uf["inv_false_retraction_rate"] if uf["inv_false_retraction_rate"] is not None else 1.0) <= 0.05
            and (uf["inv_both_retained_rate"] or 0.0) >= 0.70
        ),
        "G7_h_plan_causal_reuse_holm": bool(
            prim["H_PLAN_Goal: ALLOW vs REPLACE_STALE"]["pass_holm_0_05"]
            and prim["H_PLAN_Goal: ALLOW vs DROP_REVISED"]["pass_holm_0_05"]
            and prim["H_PLAN_Goal: ALLOW vs BLOCK_UNAFF"]["pass_holm_0_05"]
            and prim["H_PLAN_Goal: ALLOW vs SHUFFLE"]["pass_holm_0_05"]
        ),
        "G8_h_joint_beats_v9_and_dual_holm": bool(
            prim["H_JOINT_All: U_FULL vs V9_E2_ONLY"]["pass_holm_0_05"]
            and prim["H_JOINT_All: U_FULL vs DUAL_EXPERT"]["pass_holm_0_05"]
            and uf["joint_success_all_worlds_rate"] >= 0.45
        ),
        "G9_std_null_fpr_sub_1pct": bool(
            std_rep["total_fp_any_worlds"] == 0
            and std_rep["clopper_pearson_95_upper_any"] <= 0.01
            and std_rep["total_false_revision_worlds"] == 0
        ),
        "G10_adv_null_robustness": bool(
            adv_rep["overall_fp_2d_rate"] <= 0.01
            and adv_rep["overall_fp_any_rate"] <= 0.02
            and adv_rep["total_false_revision_worlds"] == 0
        ),
        "G11_generalization_zero_core_edit": bool(
            gen_un_ret >= 0.90 and gen_sh_rec >= 0.50 and gen_j_u > gen_j_v9
        ),
        "G12_engineering_and_ipc_integrity": bool(
            freeze["leakage_audit"]["clean"]
            and freeze["identifiability_audit"]["all_regimes_identifiable_and_reachable"]
            and main_rep["all_resume_bit_exact"]
            and ipc_audit["all_isolated"]
            and ipc_audit["all_oracle_wire_rejected"]
            and ipc_audit["all_bit_exact"]
        ),
    }

    result = {
        "schema": "pm_p18_m0_confirmation_result_v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "total_wall_seconds": round(time.perf_counter() - t0, 3),
        "freeze_manifest_sha256": stored_fsha,
        "code_sha256": live_hashes,
        "gates_passed_count": sum(1 for v in gates.values() if v),
        "gates_total_count": len(gates),
        "gates": gates,
        "main_84_worlds": main_rep,
        "statistics_confirmation": stats_conf,
        "generalization_permuted_14w": {k: v for k, v in gp_rep.items() if k != "per_world"},
        "generalization_dynamics_shift_14w": {k: v for k, v in gd_rep.items() if k != "per_world"},
        "std_null_300_worlds": std_rep,
        "adv_null_120_worlds": adv_rep,
        "subprocess_ipc_audit": ipc_audit,
    }
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> None:
    if "--freeze" in sys.argv:
        m = create_freeze_manifest()
        print("FREEZE CREATED:", FREEZE_PATH)
        print("  freeze_manifest_sha256:", m["freeze_manifest_sha256"])
        print("  total_new_seeds:", m["protocol"]["total_new_confirmation_seeds"])
        print("  prior_overlap:", m["protocol"]["prior_v5_v6_v7_v8_v9_overlap_count"])
        print("  underpowered_contrasts:", m["a_priori_power_plan"]["underpowered_contrasts_disclosed"])
    elif "--execute" in sys.argv:
        res = execute_frozen_confirmation()
        print(f"\n=== P18-M0 ONE-SHOT CONFIRMATION COMPLETE ({res['total_wall_seconds']}s) ===")
        print(f"GATES: {res['gates_passed_count']}/{res['gates_total_count']}")
        for g, ok in res["gates"].items():
            print(f"  [{'PASS' if ok else 'FAIL'}] {g}")
        sc = res["statistics_confirmation"]
        print(f"\nHOLM 12 PRIMARY CONTRASTS: {sc['primary_passed_holm_count']}/{sc['n_primary_contrasts']}")
        for c in sc["primary_contrasts_holm"]:
            print(f"  {c['contrast']:40s} A={c['mean_A']:.4f} B={c['mean_B']:.4f} dz={c['cohens_dz']:+.3f} p_holm={c['p_holm_perm']:.5f} pass={c['pass_holm_0_05']}")
    else:
        print("Usage: python confirmation_m0.py [--freeze | --execute]")


if __name__ == "__main__":
    main()
