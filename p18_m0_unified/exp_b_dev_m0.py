"""Phase B-2, Phase B-3, and Phase 11 Development Ablation & Diagnostic Suite for P18-M0.

Runs high-information small-scale dev experiments (strictly dev seeds 981001..989999):
  1. Main Mixed 1D+2D (SHARED_SENSOR) x 28 worlds (4 x 7 shifts) x ALL 9 models.
  2. Integration Conflict Ablations:
       - SHARED_ACTION (14 worlds: same action affects BOTH 1D t_A and 2D t_B + noise trap!)
       - 2D_PLUS_2D (10 worlds: two concurrent 2D laws!)
  3. Phase B-3 SHIFT_CUTOFF 5-Strategy Focused Diagnostic (10 SHIFT_CUTOFF + 4 NO_SHIFT worlds).
  4. Phase B-3 QGEN Reversal Decomposition (U_FULL vs U_QGEN_REUSE_OFF).
  5. Phase 11 Generalization Stress Audit (ZERO edits to UnifiedInquiryCore!):
       - GEN_PERMUTED (14 worlds)
       - GEN_DYNAMICS_SHIFT (14 worlds: decay_alpha in [0.72, 0.92], varied noise & init bias)
  6. Phase B-3 Null & 6-Regime Adversarial Null Dev Safety Audit (30 STD_NULL + 60 ADV_NULL).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import random
from statistics import mean
import sys
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p18_v9_e2.e2_world import E2_ADVERSARIAL_REGIMES  # noqa: E402
from p18_m0_unified.analysis_m0 import build_m0_statistical_report, compute_m0_conservative_power_plan  # noqa: E402
from p18_m0_unified.core_unified import CUTOFF_STRATEGIES  # noqa: E402
from p18_m0_unified.runner_m0 import (  # noqa: E402
    ALL_M0_ARMS,
    audit_core_no_leakage,
    run_m0_batch,
    run_m0_null_batch,
)
from p18_m0_unified.worlds_m0 import (  # noqa: E402
    M0_REAL_SHIFT_KINDS,
    M0_SHIFT_KINDS,
    audit_world_identifiability_and_reachability,
)


def main() -> None:
    leak = audit_core_no_leakage(REPO_ROOT / "p18_m0_unified/core_unified.py")
    ident = audit_world_identifiability_and_reachability()
    print("AST leakage audit:", leak["clean"], leak["violations"], flush=True)
    print("World identifiability & reachability:", ident["all_regimes_identifiable_and_reachable"], flush=True)

    # 1. Main Mixed 1D+2D x 28 worlds x all 9 models
    main_pairs = [(sk, 981001 + i * 20 + j) for i, sk in enumerate(M0_SHIFT_KINDS) for j in range(4)]
    print(f"[B-2 Main] Running {len(main_pairs)} mixed worlds x {len(ALL_M0_ARMS)} arms...", flush=True)
    main_rep = run_m0_batch(main_pairs, conflict_mode="SHARED_SENSOR", pair_mode="1D_PLUS_2D", p1_steps=320, p2_steps=220, arms=ALL_M0_ARMS, max_workers=2)
    stats_dev = build_m0_statistical_report(main_rep, alpha_fwer=0.05)
    power_plan = compute_m0_conservative_power_plan(stats_dev, planned_n_per_shift=12, shrinkage=0.75)

    # 2. Integration Conflict Ablations (SHARED_ACTION + 2D_PLUS_2D)
    print(f"[B-2 Conflict] Main done ({main_rep['wall_seconds']}s). Running SHARED_ACTION (14w) & 2D_PLUS_2D (10w)...", flush=True)
    sa_pairs = [(sk, 982001 + i * 20 + j) for i, sk in enumerate(M0_SHIFT_KINDS) for j in range(2)]
    sa_rep = run_m0_batch(sa_pairs, conflict_mode="SHARED_ACTION", pair_mode="1D_PLUS_2D", p1_steps=360, p2_steps=240, arms=("U_FULL", "V8_ONLY", "V9_E2_ONLY", "U_DUAL_EXPERT"), max_workers=2)

    p2d_pairs = [(sk, 982501 + i * 20 + j) for i, sk in enumerate(M0_REAL_SHIFT_KINDS) for j in range(2)]
    p2d_rep = run_m0_batch(p2d_pairs, conflict_mode="SHARED_SENSOR", pair_mode="2D_PLUS_2D", p1_steps=380, p2_steps=260, arms=("U_FULL", "V9_E2_ONLY", "U_PARAM_ONLY"), max_workers=2)

    # 3. Phase B-3 SHIFT_CUTOFF 5-Strategy Focused Diagnostic
    print("[B-3 SHIFT_CUTOFF] Comparing 5 strategies on 10 SHIFT_CUTOFF + 4 NO_SHIFT worlds...", flush=True)
    cut_pairs = [("SHIFT_CUTOFF", 983001 + j) for j in range(10)] + [("NO_SHIFT", 983101 + j) for j in range(4)]
    cutoff_diag: Dict[str, Any] = {}
    for strat in CUTOFF_STRATEGIES:
        r_st = run_m0_batch(cut_pairs, p1_steps=340, p2_steps=240, arms=("U_FULL",), cutoff_strategy=strat, max_workers=2)
        s_u = r_st["summary_by_arm"]["U_FULL"]
        cutoff_diag[strat] = {
            "cutoff_recovery_rate": s_u["shifted_recovery_rate"],
            "cutoff_mse_mean": s_u["shifted_mse_mean"],
            "cutoff_mean_latency": s_u["shifted_mean_rev_latency"],
            "unaff_cond_retention": s_u["unaff_cond_func_retention_rate"],
            "noshift_false_revision_rate": s_u["inv_false_revision_rate"],
            "joint_success": s_u["joint_success_all_worlds_rate"],
        }

    # 4. Phase B-3 QGEN Reversal Decomposition (directly from main_rep U_FULL vs U_QGEN_REUSE_OFF!)
    qgen_diag: Dict[str, Any] = {}
    for arm in ("U_FULL", "U_QGEN_REUSE_OFF"):
        rows_a = [w["arms"][arm] for w in main_rep["per_world"]]
        sh_a = [w["arms"][arm] for w in main_rep["per_world"] if w["shift_kind"] in M0_REAL_SHIFT_KINDS]
        da = [r["p1_disc_step_A"] for r in rows_a if r["p1_disc_step_A"] is not None]
        db = [r["p1_disc_step_B"] for r in rows_a if r["p1_disc_step_B"] is not None]
        lats = [r["p2_shifted_rev_latency"] for r in sh_a if r["p2_shifted_rev_latency"] is not None]
        qgen_diag[arm] = {
            "mean_q_trigger_diversity": round(mean(r["q_trigger_diversity"] for r in rows_a), 2),
            "mean_qgen_prior_law_refs": round(mean(r["costs"]["qgen_prior_law_refs"] for r in rows_a), 1),
            "mean_steering_actions": round(mean(r["costs"]["steering_actions_taken"] for r in rows_a), 1),
            "mean_disc_step_1d": round(mean(da), 1) if da else None,
            "mean_disc_step_2d": round(mean(db), 1) if db else None,
            "p1_both_rate": main_rep["summary_by_arm"][arm]["p1_both_1d_and_2d_rate"],
            "p2_shifted_recovery": main_rep["summary_by_arm"][arm]["shifted_recovery_rate"],
            "p2_mean_rev_latency": round(mean(lats), 1) if lats else None,
            "unaff_cond_retention": main_rep["summary_by_arm"][arm]["unaff_cond_func_retention_rate"],
            "joint_success": main_rep["summary_by_arm"][arm]["joint_success_all_worlds_rate"],
        }

    # 5. Phase 11 Generalization Stress Audit (ZERO modifications to UnifiedInquiryCore!)
    print("[Phase 11 Gen] Running GEN_PERMUTED (14w) & GEN_DYNAMICS_SHIFT (14w, varied alpha/noise/init)...", flush=True)
    gp_pairs = [(sk, 984001 + i * 20 + j) for i, sk in enumerate(M0_SHIFT_KINDS) for j in range(2)]
    gen_perm = run_m0_batch(gp_pairs, p1_steps=340, p2_steps=240, arms=("U_FULL", "V9_E2_ONLY"), max_workers=2)

    rng_g = random.Random(984999)
    gd_pairs = [(sk, 984501 + i * 20 + j) for i, sk in enumerate(M0_SHIFT_KINDS) for j in range(2)]
    gd_alphas = [round(rng_g.uniform(0.72, 0.92), 3) for _ in gd_pairs]
    gd_noises = [round(rng_g.uniform(0.015, 0.032), 4) for _ in gd_pairs]
    gd_biases = [rng_g.choice(["BIASED_HIGH", "UNIFORM_SHIFTED"]) for _ in gd_pairs]
    gen_dyn = run_m0_batch(
        gd_pairs, decay_alphas=gd_alphas, noise_stds=gd_noises, init_bias_modes=gd_biases,
        p1_steps=340, p2_steps=240, arms=("U_FULL", "V9_E2_ONLY"), max_workers=2,
    )

    # 6. Phase B-3 Dev Null & AdvNull Safety Check
    print("[B-3 Null] Running 30 STD_NULL + 60 ADV_NULL dev worlds...", flush=True)
    std_null_dev = run_m0_null_batch([("STD_NULL", 985001 + i) for i in range(30)], steps=220, max_workers=2)
    adv_null_dev = run_m0_null_batch([(reg, 985101 + ri * 20 + j) for ri, reg in enumerate(E2_ADVERSARIAL_REGIMES) for j in range(10)], steps=220, max_workers=2)

    out = {
        "schema": "pm_p18_m0_phase_b_dev_v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "leakage_audit": leak,
        "identifiability_audit": ident,
        "main_28w_9arms": {k: v for k, v in main_rep.items() if k != "per_world"},
        "statistics_dev": stats_dev,
        "power_plan_12_per_shift": power_plan,
        "shared_action_conflict_14w": {k: v for k, v in sa_rep.items() if k != "per_world"},
        "two_2d_pair_ablation_10w": {k: v for k, v in p2d_rep.items() if k != "per_world"},
        "shift_cutoff_5_strategies": cutoff_diag,
        "qgen_reversal_decomposition": qgen_diag,
        "generalization_permuted_14w": {k: v for k, v in gen_perm.items() if k != "per_world"},
        "generalization_dynamics_shift_14w": {
            "alphas": gd_alphas, "noises": gd_noises, "biases": gd_biases,
            **{k: v for k, v in gen_dyn.items() if k != "per_world"},
        },
        "std_null_dev_30w": std_null_dev,
        "adv_null_dev_60w": adv_null_dev,
    }
    out_path = REPO_ROOT / "p18_m0_unified/artifacts/phase_b_dev_m0_v2.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("\n=== MAIN MIXED 1D+2D DEV SUMMARY (28 worlds = 4 x 7 shifts) ===")
    print("Resume 100% bit-exact:", main_rep["all_resume_bit_exact"])
    for arm, d in main_rep["summary_by_arm"].items():
        print(
            f"  {arm:25s} P1_1D={d['p1_lawA_1d_rate']:.2f} P1_2D={d['p1_lawB_2d_rate']:.2f} Both={d['p1_both_1d_and_2d_rate']:.2f} "
            f"ShRec={d['shifted_recovery_rate']:.3f} StRec={d['structural_recovery_rate']:.3f} ShMSE={d['shifted_mse_mean']:.4f} "
            f"UnCondR={d['unaff_cond_func_retention_rate']} UnAllR={d['unaff_all_world_disc_and_retain_rate']} "
            f"InvFRev={d['inv_false_revision_rate']} Goal={d['p3_goal_allow_all_worlds']:.3f} JOINT={d['joint_success_all_worlds_rate']:.3f} "
            f"CPU={d['mean_wall_seconds']:.2f}s"
        )

    print("\n=== BY SHIFT KIND (U_FULL vs U_DUAL_EXPERT vs V8_ONLY vs V9_E2_ONLY vs U_PARAM_ONLY) ===")
    for sk, sd in main_rep["by_shift_kind"].items():
        ba = sd["by_arm"]
        print(
            f"  {sk:20s} FULL={ba['U_FULL']['p2_sh_rec']:.2f}(J={ba['U_FULL']['joint_success']:.2f}) "
            f"DUAL={ba['U_DUAL_EXPERT']['p2_sh_rec']:.2f}(J={ba['U_DUAL_EXPERT']['joint_success']:.2f}) "
            f"V8={ba['V8_ONLY']['p2_sh_rec']:.2f} V9={ba['V9_E2_ONLY']['p2_sh_rec']:.2f} PARAM={ba['U_PARAM_ONLY']['p2_sh_rec']:.2f}"
        )

    print("\n=== PHASE 3 GOAL CAUSAL INTERVENTIONS (U_FULL shifted worlds) ===")
    print(" ", main_rep["summary_by_arm"]["U_FULL"]["p3_goals_shifted_worlds"])

    print("\n=== SHARED_ACTION CONFLICT (14w) & 2D+2D (10w) ===")
    for arm, d in sa_rep["summary_by_arm"].items():
        print(f"  [SHARED_ACT] {arm:15s} Both={d['p1_both_1d_and_2d_rate']:.2f} ShRec={d['shifted_recovery_rate']:.2f} JOINT={d['joint_success_all_worlds_rate']:.2f}")
    for arm, d in p2d_rep["summary_by_arm"].items():
        print(f"  [2D+2D]      {arm:15s} Both={d['p1_both_1d_and_2d_rate']:.2f} ShRec={d['shifted_recovery_rate']:.2f} JOINT={d['joint_success_all_worlds_rate']:.2f}")

    print("\n=== B-3 SHIFT_CUTOFF 5-STRATEGY DIAGNOSTIC ===")
    for st, d in cutoff_diag.items():
        print(f"  {st:22s} {d}")

    print("\n=== B-3 QGEN REVERSAL DECOMPOSITION ===")
    for arm, d in qgen_diag.items():
        print(f"  {arm:20s} {d}")

    print("\n=== PHASE 11 GENERALIZATION AUDIT (ZERO CORE EDITS) ===")
    print("  GEN_PERMUTED U_FULL:", {k: gen_perm["summary_by_arm"]["U_FULL"][k] for k in ("p1_both_1d_and_2d_rate", "shifted_recovery_rate", "unaff_cond_func_retention_rate", "joint_success_all_worlds_rate")})
    print("  GEN_DYN_SHIFT U_FULL:", {k: gen_dyn["summary_by_arm"]["U_FULL"][k] for k in ("p1_both_1d_and_2d_rate", "shifted_recovery_rate", "unaff_cond_func_retention_rate", "joint_success_all_worlds_rate")})

    print("\n=== B-3 DEV NULL SAFETY (30 STD + 60 ADV) ===")
    print(f"  STD_NULL: fp_any={std_null_dev['total_fp_any_worlds']}/30, fp_1d={std_null_dev['total_fp_1d_worlds']}/30, fp_2d={std_null_dev['total_fp_2d_worlds']}/30, false_rev={std_null_dev['total_false_revision_worlds']}/30")
    print(f"  ADV_NULL: fp_any={adv_null_dev['total_fp_any_worlds']}/60, fp_1d={adv_null_dev['total_fp_1d_worlds']}/60, fp_2d={adv_null_dev['total_fp_2d_worlds']}/60, false_rev={adv_null_dev['total_false_revision_worlds']}/60")

    print(f"\n=== DEV HOLM 12 PRIMARY CONTRASTS ({stats_dev['primary_passed_holm_count']}/{stats_dev['n_primary_contrasts']}) ===")
    for c in stats_dev["primary_contrasts_holm"]:
        print(f"  {c['contrast']:40s} A={c['mean_A']:.4f} B={c['mean_B']:.4f} dz={c['cohens_dz']:+.3f} p_holm={c['p_holm_perm']:.5f} pass={c['pass_holm_0_05']}")
    print("Underpowered at 12/shift (84w total):", power_plan["underpowered_contrasts_disclosed"])


if __name__ == "__main__":
    main()
