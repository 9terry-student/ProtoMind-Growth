"""Phase B Dev Diagnostic — Evaluates E2SynthesisCore (A0, A1, A2, A3, A2_NO_STEER)
across AND, XOR, BILINEAR, SIMPLE_1D, Standard Null, and 6 Adversarial Null Regimes
on strictly fresh dev seeds (962001..962999).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p18_v9_e2.analysis_e2 import build_e2_statistical_report, compute_e2_conservative_power_plan  # noqa: E402
from p18_v9_e2.e2_world import E2_ADVERSARIAL_REGIMES  # noqa: E402
from p18_v9_e2.runner_e2 import run_e2_batch, run_e2_null_batch  # noqa: E402


def main() -> None:
    kind_seeds = []
    kinds = ("E2_CONJUNCTION_AND", "E2_XOR_INTERACTION", "E2_BILINEAR_PRODUCT", "E2_SIMPLE_1D_CONTROL")
    for k_idx, kind in enumerate(kinds):
        for i in range(12):
            kind_seeds.append((kind, 962001 + k_idx * 50 + i))

    print(f"[Phase B Dev] Running {len(kind_seeds)} worlds x 5 arms (2 workers)...", flush=True)
    rep = run_e2_batch(
        kind_seeds,
        steps=220,
        reset_every=14,
        max_workers=2,
        record_trace_first_per_kind=True,
    )

    null_pairs = [("STD_NULL", 962500 + i) for i in range(30)]
    for r_idx, reg in enumerate(E2_ADVERSARIAL_REGIMES):
        for i in range(10):
            null_pairs.append((reg, 962600 + r_idx * 30 + i))

    print(f"[Phase B Dev] Main done ({rep['wall_seconds']}s). Running {len(null_pairs)} Null/AdvNull worlds...", flush=True)
    null_rep = run_e2_null_batch(null_pairs, steps=220, max_workers=2)

    stats_rep = build_e2_statistical_report(rep, alpha_fwer=0.05)
    power_72 = compute_e2_conservative_power_plan(stats_rep, planned_n_nonlinear=72, planned_n_std_null=300, planned_n_adv_per_regime=20)
    power_90 = compute_e2_conservative_power_plan(stats_rep, planned_n_nonlinear=90, planned_n_std_null=300, planned_n_adv_per_regime=20)

    out = {
        "schema": "pm_p18_v9_e2_phase_b_dev_v5",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "main_dev": {k: v for k, v in rep.items() if k != "per_world"},
        "statistics_dev": stats_rep,
        "power_plan_n72": power_72,
        "power_plan_n90": power_90,
        "null_and_adv_dev": null_rep,
    }
    out_path = REPO_ROOT / "p18_v9_e2/artifacts/phase_b_dev_v5.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("\n=== LEAKAGE & DETERMINISM ===")
    print("AST clean:", rep["leakage_audit"]["clean"], "violations:", rep["leakage_audit"]["violations"])
    print("Resume 100% bit-exact:", rep["all_resume_bit_exact"])
    print("H2 paired causality:", rep["h2_paired_question_causality"])

    print("\n=== POOLED NONLINEAR (AND + XOR + BILINEAR, n=36) ===")
    for arm, d in rep["nonlinear_pooled_summary"].items():
        print(
            f"{arm:32s} BalMSE={d['balanced_mse_mean']:.5f} GainBayes={d['gain_over_bayes_1d_bal_mean']:+.5f} "
            f"Beat1D={d['beats_bayes_1d_rate']:.3f} Appr2D={d['approved_2d_correct_rate']:.3f} "
            f"QCov={d['law_quad_coverage_mean']:.3f} GoalA={d['goal_allow_mean']:.3f} "
            f"Drop2D={d['goal_drop2d_mean']:.3f} GoalD={d['goal_deny_mean']:.3f} "
            f"Evals={d['mean_cand_evals']:.0f} Q={d['mean_questions']:.0f}"
        )

    print("\n=== BY WORLD KIND (n=12 each) ===")
    for kind in kinds:
        kd = rep["by_kind"][kind]
        print(f"\n--- {kind} (Bayes1D_Bal={kd['oracle_bayes_1d_bal_mean']:.5f}, OOS1D_Bal={kd['oracle_oos_1d_bal_mean']:.5f}) ---")
        for arm, d in kd["by_arm"].items():
            print(
                f"  {arm:30s} BalMSE={d['balanced_mse_mean']:.5f} GainB={d['gain_over_bayes_1d_bal_mean']:+.5f} "
                f"Appr2D={d['approved_2d_correct_rate']:.3f} Appr1D={d['approved_1d_correct_rate']:.3f} "
                f"False2D={d['false_2d_complexity_rate']:.3f} FP={d['fp_any_world_rate']:.3f} "
                f"Step2D={d['mean_step_to_2d_approval']} QMin={d['law_quad_min_count_mean']:.1f} "
                f"GoalA={d['goal_allow_mean']:.3f} Drop2D={d['goal_drop2d_mean']:.3f}"
            )

    print("\n=== NULL & ADVERSARIAL NULL (30 Std + 60 Adv) ===")
    for reg, d in null_rep["by_regime"].items():
        print(f"  {reg:22s} FP_any={d['fp_any_worlds']}/{d['n_worlds']} FP_2D={d['fp_2d_worlds']}/{d['n_worlds']} Q={d['mean_questions']}")

    print(f"\n=== DEV HOLM 13 CONTRASTS ({stats_rep['primary_passed_holm_count']}/{stats_rep['n_primary_contrasts']}) ===")
    for c in stats_rep["primary_contrasts_holm"]:
        print(f"  {c['contrast']:40s} dz={c['cohens_dz']:+.3f} p_holm={c['p_holm_perm']:.5f} pass={c['pass_holm_0_05']}")
    print("Power N=72 underpowered:", power_72["underpowered_contrasts_disclosed"])
    print("Power N=90 underpowered:", power_90["underpowered_contrasts_disclosed"])


if __name__ == "__main__":
    main()
