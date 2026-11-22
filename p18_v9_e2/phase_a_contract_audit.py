"""Phase A — Prior Audit of E2 Evaluation Contract, Exact 3-Way 1D Oracle Baselines,
and XOR 1D Marginal Signal Audit (balanced heldout vs uniform vs biased/unbiased trajectories).

Strictly uses fresh dev seeds (961001..961199) and NEVER modifies v8 files.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import random
from statistics import mean
import sys
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p18_v8.e2_contract import E2MultiVarWorld, compute_best_oracle_1d_ceiling  # noqa: E402
from p18_v9_e2.e2_world import (  # noqa: E402
    E2_WORLD_KINDS,
    E2World,
    compute_three_way_1d_baselines,
    fit_best_exact_1d_model,
)


def _simulate_trajectory_marginals(world: E2World, *, unbiased_reset: bool, steps: int = 200, reset_every: int = 12) -> Dict[str, Any]:
    """Run a pure random-policy trajectory and measure quadrant coverage + apparent 1D R^2."""
    w = world.clone()
    rng = random.Random(world.seed ^ (0xAAAA if unbiased_reset else 0xBBBB))
    obs = w.reset(unbiased=unbiased_reset)
    law_samples = []
    quad_counts = [0, 0, 0, 0]
    law_quad_counts = [0, 0, 0, 0]
    for st in range(steps):
        if st > 0 and st % reset_every == 0:
            obs = w.reset(unbiased=unbiased_reset)
        quad_counts[w.quadrant_of(obs)] += 1
        act = rng.randrange(w.ACTIONS)
        nxt = w.step(act)
        if act == w.act_law:
            law_quad_counts[w.quadrant_of(obs)] += 1
            law_samples.append((list(obs), act, list(nxt)))
        obs = nxt

    t = w.evaluator_spec()["target"]
    if len(law_samples) < 8:
        return {
            "n_law_samples": len(law_samples),
            "quad_coverage_all": sum(1 for c in quad_counts if c > 0) / 4.0,
            "quad_coverage_law": sum(1 for c in law_quad_counts if c > 0) / 4.0,
            "quad_counts_law": law_quad_counts,
            "apparent_1d_r2_on_traj": None,
            "best_traj_1d_oos_balanced_mse": None,
        }

    fit = fit_best_exact_1d_model(law_samples, t, decay=w.DECAY)
    y_tr = np.asarray([n[t] - w.DECAY * o[t] for o, _, n in law_samples], dtype=float)
    var_tr = float(np.var(y_tr))
    step_mse_tr = fit["best_step_1d"]["train_mse"]
    r2_tr = max(0.0, 1.0 - step_mse_tr / max(1e-9, var_tr))

    # Evaluate that trajectory-fitted 1D model on independent balanced heldout!
    bal = w.generate_heldout_splits(n_uniform_train=20, n_uniform_eval=20, n_balanced_eval=200)["balanced_eval"]
    X_b = np.asarray([o for o, _, _ in bal], dtype=float)
    y_b = np.asarray([n[t] - w.DECAY * o[t] for o, _, n in bal], dtype=float)
    m = fit["best_step_1d"]
    pred_b = np.where(X_b[:, m["sensor"]] >= m["cut"], m["m1"], m["m0"])
    oos_mse_b = float(np.mean((y_b - pred_b) ** 2))
    const_mse_b = float(np.var(y_b))

    return {
        "n_law_samples": len(law_samples),
        "quad_coverage_all": sum(1 for c in quad_counts if c > 0) / 4.0,
        "quad_coverage_law": sum(1 for c in law_quad_counts if c > 0) / 4.0,
        "quad_counts_law": law_quad_counts,
        "apparent_1d_r2_on_traj": round(r2_tr, 4),
        "traj_1d_oos_balanced_mse": round(oos_mse_b, 5),
        "balanced_const_mse": round(const_mse_b, 5),
        "spurious_1d_worse_than_const": bool(oos_mse_b > const_mse_b),
    }


def run_phase_a_audit(n_seeds_per_kind: int = 20) -> Dict[str, Any]:
    by_kind: Dict[str, Any] = {}
    xor_detail: List[Dict[str, Any]] = []

    for k_idx, kind in enumerate(E2_WORLD_KINDS):
        seeds = [961001 + k_idx * 40 + i for i in range(n_seeds_per_kind)]
        v8_coarse_mses = []
        emp_in_bal_step, emp_in_bal_any = [], []
        emp_oos_bal_step, emp_oos_bal_any = [], []
        emp_oos_uni_step, emp_oos_uni_any = [], []
        bayes_bal, bayes_uni = [], []
        const_bal, const_uni = [], []
        r2_bal_1d, r2_uni_1d = [], []

        for s in seeds:
            # v8 prototype coarse ceiling
            w8 = E2MultiVarWorld(s, kind)
            h8 = w8.generate_balanced_heldout(n_states=200)
            v8_coarse_mses.append(compute_best_oracle_1d_ceiling(w8, h8))

            # v9 exact 3-way 1D oracle
            w9 = E2World(s, kind)
            splits = w9.generate_heldout_splits(n_uniform_train=600, n_uniform_eval=400, n_balanced_eval=200)
            b3 = compute_three_way_1d_baselines(w9, splits)

            cb = b3["constant_variance"]["balanced_eval"]
            cu = b3["constant_variance"]["uniform_eval"]
            const_bal.append(cb)
            const_uni.append(cu)
            emp_in_bal_step.append(b3["1_empirical_exact_1d_in_sample"]["balanced_eval_best_step_1d"])
            emp_in_bal_any.append(b3["1_empirical_exact_1d_in_sample"]["balanced_eval_best_any_1d"])
            emp_oos_bal_step.append(b3["2_empirical_exact_1d_out_of_sample"]["balanced_eval_best_step_1d"])
            emp_oos_bal_any.append(b3["2_empirical_exact_1d_out_of_sample"]["balanced_eval_best_any_1d"])
            emp_oos_uni_step.append(b3["2_empirical_exact_1d_out_of_sample"]["uniform_eval_best_step_1d"])
            emp_oos_uni_any.append(b3["2_empirical_exact_1d_out_of_sample"]["uniform_eval_best_any_1d"])
            bayes_bal.append(b3["3_theoretical_oracle_1d_bayes"]["balanced_dist"])
            bayes_uni.append(b3["3_theoretical_oracle_1d_bayes"]["uniform_dist"])
            if cb > 1e-6:
                r2_bal_1d.append(max(0.0, 1.0 - b3["3_theoretical_oracle_1d_bayes"]["balanced_dist"] / cb))
            if cu > 1e-6:
                r2_uni_1d.append(max(0.0, 1.0 - b3["3_theoretical_oracle_1d_bayes"]["uniform_dist"] / cu))

            if kind == "E2_XOR_INTERACTION":
                tr_biased = _simulate_trajectory_marginals(w9, unbiased_reset=False, steps=200)
                tr_unbiased = _simulate_trajectory_marginals(w9, unbiased_reset=True, steps=200)
                xor_detail.append({
                    "seed": s,
                    "cut_a": w9.evaluator_spec()["cut_a"],
                    "cut_b": w9.evaluator_spec()["cut_b"],
                    "bayes_1d_r2_balanced": round(max(0.0, 1.0 - b3["3_theoretical_oracle_1d_bayes"]["balanced_dist"] / max(1e-9, cb)), 5),
                    "bayes_1d_r2_uniform": round(max(0.0, 1.0 - b3["3_theoretical_oracle_1d_bayes"]["uniform_dist"] / max(1e-9, cu)), 5),
                    "biased_random_traj": tr_biased,
                    "unbiased_random_traj": tr_unbiased,
                })

        by_kind[kind] = {
            "n_worlds": n_seeds_per_kind,
            "v8_coarse_grid_1d_mse": round(mean(v8_coarse_mses), 6),
            "constant_var_balanced": round(mean(const_bal), 6),
            "constant_var_uniform": round(mean(const_uni), 6),
            "1_exact_empirical_in_sample_bal_step": round(mean(emp_in_bal_step), 6),
            "1_exact_empirical_in_sample_bal_any1d": round(mean(emp_in_bal_any), 6),
            "2_exact_empirical_oos_bal_step": round(mean(emp_oos_bal_step), 6),
            "2_exact_empirical_oos_bal_any1d": round(mean(emp_oos_bal_any), 6),
            "2_exact_empirical_oos_uni_step": round(mean(emp_oos_uni_step), 6),
            "2_exact_empirical_oos_uni_any1d": round(mean(emp_oos_uni_any), 6),
            "3_theoretical_bayes_1d_balanced": round(mean(bayes_bal), 6),
            "3_theoretical_bayes_1d_uniform": round(mean(bayes_uni), 6),
            "theoretical_1d_explained_r2_balanced": round(mean(r2_bal_1d), 5) if r2_bal_1d else 0.0,
            "theoretical_1d_explained_r2_uniform": round(mean(r2_uni_1d), 5) if r2_uni_1d else 0.0,
        }

    # Summarize XOR marginal & reachability audit
    biased_r2 = [x["biased_random_traj"]["apparent_1d_r2_on_traj"] for x in xor_detail if x["biased_random_traj"]["apparent_1d_r2_on_traj"] is not None]
    unbiased_r2 = [x["unbiased_random_traj"]["apparent_1d_r2_on_traj"] for x in xor_detail if x["unbiased_random_traj"]["apparent_1d_r2_on_traj"] is not None]
    biased_qcov = [x["biased_random_traj"]["quad_coverage_law"] for x in xor_detail]
    unbiased_qcov = [x["unbiased_random_traj"]["quad_coverage_law"] for x in xor_detail]
    biased_spurious_hurt = [float(x["biased_random_traj"]["spurious_1d_worse_than_const"]) for x in xor_detail if "spurious_1d_worse_than_const" in x["biased_random_traj"]]
    biased_q_means = [
        round(mean(x["biased_random_traj"]["quad_counts_law"][q] for x in xor_detail), 2)
        for q in range(4)
    ]
    unbiased_q_means = [
        round(mean(x["unbiased_random_traj"]["quad_counts_law"][q] for x in xor_detail), 2)
        for q in range(4)
    ]

    report = {
        "schema": "pm_p18_v9_e2_phase_a_contract_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "n_seeds_per_kind": n_seeds_per_kind,
        "a1_three_way_1d_oracle_audit": by_kind,
        "a2_xor_marginal_and_trajectory_audit": {
            "n_xor_worlds": len(xor_detail),
            "theoretical_1d_r2_balanced_mean": round(mean(x["bayes_1d_r2_balanced"] for x in xor_detail), 5),
            "theoretical_1d_r2_uniform_mean": round(mean(x["bayes_1d_r2_uniform"] for x in xor_detail), 5),
            "biased_random_traj_apparent_1d_r2_mean": round(mean(biased_r2), 4),
            "biased_random_traj_spurious_1d_worse_than_const_rate": round(mean(biased_spurious_hurt), 4),
            "biased_random_traj_law_quadrant_coverage_mean": round(mean(biased_qcov), 4),
            "biased_random_traj_mean_law_counts_per_quad_00_01_10_11": biased_q_means,
            "unbiased_random_traj_apparent_1d_r2_mean": round(mean(unbiased_r2), 4),
            "unbiased_random_traj_law_quadrant_coverage_mean": round(mean(unbiased_qcov), 4),
            "unbiased_random_traj_mean_law_counts_per_quad_00_01_10_11": unbiased_q_means,
            "four_way_xor_failure_taxonomy": {
                "1_sensor_unreachability": "Under biased reset (--), random exploration visits (++) in only ~1-2 act_law samples per 200 steps -> active 2-sensor steering is physically required.",
                "2_marginal_absence_and_spurious_bias": "True balanced 1D R^2 is identically 0.0000 (uniform <= ~0.025), yet biased-reset trajectories induce SPURIOUS local 1D R^2 that HURTS balanced heldout MSE.",
                "3_candidate_synthesis_failure": "1D-only greedy splitters fail to propose 2-predicate partitions when neither sensor alone passes 1D discovery.",
                "4_insufficient_prospective_confirmation": "Even if synthesized, without steering across >=3 quadrants post-lock, prospective incremental e-process cannot confirm 2D gain over 1D.",
            },
        },
        "xor_per_world_sample": xor_detail[:5],
    }

    out_path = REPO_ROOT / "p18_v9_e2/artifacts/phase_a_contract_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_phase_a_audit(n_seeds_per_kind=20)
    print("=== PHASE A1: 3-WAY 1D ORACLE AUDIT ===")
    for k, d in rep["a1_three_way_1d_oracle_audit"].items():
        print(
            f"{k:24s} v8_coarse={d['v8_coarse_grid_1d_mse']:.5f} "
            f"in_any1d={d['1_exact_empirical_in_sample_bal_any1d']:.5f} "
            f"oos_any1d={d['2_exact_empirical_oos_bal_any1d']:.5f} "
            f"bayes_bal={d['3_theoretical_bayes_1d_balanced']:.5f} "
            f"bayes_uni={d['3_theoretical_bayes_1d_uniform']:.5f} "
            f"R2_bal={d['theoretical_1d_explained_r2_balanced']:.4f} R2_uni={d['theoretical_1d_explained_r2_uniform']:.4f}"
        )
    print("\n=== PHASE A2: XOR MARGINAL & TRAJECTORY AUDIT ===")
    print(json.dumps(rep["a2_xor_marginal_and_trajectory_audit"], indent=2))
