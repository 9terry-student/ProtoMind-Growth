"""Statistical Analysis, Holm-Bonferroni FWER Control, and Conservative-Shrinkage
Power Plan for P18-v9 / E2 Autonomous Representation Synthesis.

All hypothesis tests operate strictly at the independent world level.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats

from p18_v9_e2.e2_world import E2_NONLINEAR_KINDS


def paired_world_test(
    name: str,
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    higher_is_better: bool = True,
    n_perm: int = 10000,
    n_boot: int = 4000,
    seed: int = 20260901,
) -> Dict[str, Any]:
    a = np.asarray(vals_a, dtype=float)
    b = np.asarray(vals_b, dtype=float)
    assert len(a) == len(b) and len(a) > 0
    n = len(a)
    imp = (a - b) if higher_is_better else (b - a)
    mean_imp = float(np.mean(imp))
    sd_imp = float(np.std(imp, ddof=1)) if n > 1 else 0.0
    dz = mean_imp / sd_imp if sd_imp > 1e-12 else (99.0 if mean_imp > 0 else 0.0)

    wins = int(np.sum(imp > 1e-12))
    losses = int(np.sum(imp < -1e-12))
    ties = n - wins - losses

    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, n))
    perm_means = (signs @ imp) / n
    p_perm = float((np.sum(perm_means >= mean_imp - 1e-15) + 1) / (n_perm + 1))

    # Wilcoxon signed-rank one-sided
    nz = imp[np.abs(imp) > 1e-12]
    if len(nz) >= 3:
        try:
            p_wilc = float(stats.wilcoxon(nz, alternative="greater").pvalue)
        except Exception:  # noqa: BLE001
            p_wilc = 1.0
    else:
        p_wilc = p_perm

    # Bootstrap 95% CI for mean improvement
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(imp[idx], axis=1)
    ci_lo, ci_hi = float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))

    return {
        "contrast": name,
        "n_worlds": n,
        "mean_A": round(float(np.mean(a)), 6),
        "mean_B": round(float(np.mean(b)), 6),
        "mean_improvement_A_over_B": round(mean_imp, 6),
        "ci95_improvement": [round(ci_lo, 6), round(ci_hi, 6)],
        "cohens_dz": round(dz, 4),
        "wins_ties_losses": [wins, ties, losses],
        "p_perm_one_sided": round(p_perm, 8),
        "p_wilcoxon_one_sided": round(p_wilc, 8),
    }


def apply_holm_bonferroni(rows: List[Dict[str, Any]], *, alpha: float = 0.05) -> List[Dict[str, Any]]:
    m = len(rows)
    order = sorted(range(m), key=lambda i: rows[i]["p_perm_one_sided"])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, rows[idx]["p_perm_one_sided"] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    out = []
    for i, r in enumerate(rows):
        rc = dict(r)
        rc["p_holm_perm"] = round(adj[i], 8)
        rc["pass_holm_0_05"] = bool(adj[i] <= alpha and rc["mean_improvement_A_over_B"] > 0.0)
        out.append(rc)
    return out


def build_e2_statistical_report(batch_rep: Dict[str, Any], *, alpha_fwer: float = 0.05) -> Dict[str, Any]:
    rows = batch_rep["per_world"]
    nl = [r for r in rows if r["kind"] in E2_NONLINEAR_KINDS]
    assert len(nl) > 0, "No nonlinear worlds in batch report"

    def _ext(arm: str, key: str) -> List[float]:
        return [float(r["arms"][arm][key]) for r in nl]

    def _ext_goal(arm: str, mode: str) -> List[float]:
        return [float(r["arms"][arm]["goal_reuse"][mode]["success_rate"]) for r in nl]

    bayes_bal = [float(r["oracle_1d"]["3_theoretical_oracle_1d_bayes"]["balanced_dist"]) for r in nl]
    bayes_uni = [float(r["oracle_1d"]["3_theoretical_oracle_1d_bayes"]["uniform_dist"]) for r in nl]
    oos_bal = [float(r["oracle_1d"]["2_empirical_exact_1d_out_of_sample"]["balanced_eval_best_any_1d"]) for r in nl]

    primary_raw = [
        paired_world_test("H1_BalMSE: A2 vs Bayes1D", _ext("E2_A2_CORE_SYNTHESIS", "balanced_mse"), bayes_bal, higher_is_better=False, seed=9101),
        paired_world_test("H1_BalMSE: A2 vs OOS1D", _ext("E2_A2_CORE_SYNTHESIS", "balanced_mse"), oos_bal, higher_is_better=False, seed=9102),
        paired_world_test("H1_UniMSE: A2 vs Bayes1D", _ext("E2_A2_CORE_SYNTHESIS", "uniform_mse"), bayes_uni, higher_is_better=False, seed=9103),
        paired_world_test("H1_BalMSE: A2 vs A0_FIXED_1D", _ext("E2_A2_CORE_SYNTHESIS", "balanced_mse"), _ext("E2_A0_FIXED_1D", "balanced_mse"), higher_is_better=False, seed=9104),
        paired_world_test("H1_BalMSE: A2 vs A1_EXPANDED_NO_Q", _ext("E2_A2_CORE_SYNTHESIS", "balanced_mse"), _ext("E2_A1_EXPANDED_NO_Q", "balanced_mse"), higher_is_better=False, seed=9105),
        paired_world_test("H1_BalMSE: A2 vs A3_STRONG_QFREE", _ext("E2_A2_CORE_SYNTHESIS", "balanced_mse"), _ext("E2_A3_STRONG_QFREE_MODEL_SELECT", "balanced_mse"), higher_is_better=False, seed=9106),
        paired_world_test("H3_BalMSE: A2 vs A2_NO_STEER", _ext("E2_A2_CORE_SYNTHESIS", "balanced_mse"), _ext("E2_A2_NO_STEER", "balanced_mse"), higher_is_better=False, seed=9107),
        paired_world_test("H3_QuadMin: A2 vs A1_EXPANDED_NO_Q", _ext("E2_A2_CORE_SYNTHESIS", "law_quad_min_count"), _ext("E2_A1_EXPANDED_NO_Q", "law_quad_min_count"), higher_is_better=True, seed=9108),
        paired_world_test("H4_Goal: A2(ALLOW) vs A2(DENY)", _ext_goal("E2_A2_CORE_SYNTHESIS", "ALLOW"), _ext_goal("E2_A2_CORE_SYNTHESIS", "DENY"), higher_is_better=True, seed=9109),
        paired_world_test("H4_Goal: A2(ALLOW) vs A2(DROP_2D)", _ext_goal("E2_A2_CORE_SYNTHESIS", "ALLOW"), _ext_goal("E2_A2_CORE_SYNTHESIS", "DROP_2D_KEEP_1D"), higher_is_better=True, seed=9110),
        paired_world_test("H4_Goal: A2(ALLOW) vs A2(WRONG_2D)", _ext_goal("E2_A2_CORE_SYNTHESIS", "ALLOW"), _ext_goal("E2_A2_CORE_SYNTHESIS", "REPLACE_WRONG_2D"), higher_is_better=True, seed=9111),
        paired_world_test("H4_Goal: A2(ALLOW) vs A0_FIXED_1D", _ext_goal("E2_A2_CORE_SYNTHESIS", "ALLOW"), _ext_goal("E2_A0_FIXED_1D", "ALLOW"), higher_is_better=True, seed=9112),
        paired_world_test("H4_Goal: A2(ALLOW) vs A3_STRONG_QFREE", _ext_goal("E2_A2_CORE_SYNTHESIS", "ALLOW"), _ext_goal("E2_A3_STRONG_QFREE_MODEL_SELECT", "ALLOW"), higher_is_better=True, seed=9113),
    ]
    primary_holm = apply_holm_bonferroni(primary_raw, alpha=alpha_fwer)

    # H2 World-Level Question Content Causality Test
    h2_c2_vals = [
        float(r["paired_h2"]["a2_c2_diff_rate"])
        for r in nl
        if r.get("paired_h2") and r["paired_h2"]["a2_c2_diff_rate"] is not None
    ]
    h2_world_test = (
        paired_world_test("H2_WorldLevel_C2_Swap_gt_0", h2_c2_vals, [0.0] * len(h2_c2_vals), higher_is_better=True, seed=9199)
        if h2_c2_vals
        else None
    )

    # Per-kind secondary breakdown (AND, XOR, BILINEAR individually)
    per_kind_tests: Dict[str, Any] = {}
    for kind in E2_NONLINEAR_KINDS:
        sub = [r for r in nl if r["kind"] == kind]
        if not sub:
            continue
        k_bayes = [float(r["oracle_1d"]["3_theoretical_oracle_1d_bayes"]["balanced_dist"]) for r in sub]
        k_a2 = [float(r["arms"]["E2_A2_CORE_SYNTHESIS"]["balanced_mse"]) for r in sub]
        k_a0 = [float(r["arms"]["E2_A0_FIXED_1D"]["balanced_mse"]) for r in sub]
        k_a1 = [float(r["arms"]["E2_A1_EXPANDED_NO_Q"]["balanced_mse"]) for r in sub]
        k_a3 = [float(r["arms"]["E2_A3_STRONG_QFREE_MODEL_SELECT"]["balanced_mse"]) for r in sub]
        per_kind_tests[kind] = {
            "A2_vs_Bayes1D": paired_world_test(f"{kind}: A2 vs Bayes1D", k_a2, k_bayes, higher_is_better=False, seed=9201),
            "A2_vs_A0": paired_world_test(f"{kind}: A2 vs A0", k_a2, k_a0, higher_is_better=False, seed=9202),
            "A2_vs_A1": paired_world_test(f"{kind}: A2 vs A1", k_a2, k_a1, higher_is_better=False, seed=9203),
            "A2_vs_A3": paired_world_test(f"{kind}: A2 vs A3", k_a2, k_a3, higher_is_better=False, seed=9204),
        }

    return {
        "n_nonlinear_worlds": len(nl),
        "alpha_fwer": alpha_fwer,
        "n_primary_contrasts": len(primary_holm),
        "primary_passed_holm_count": sum(1 for c in primary_holm if c["pass_holm_0_05"]),
        "primary_contrasts_holm": primary_holm,
        "h2_world_level_test": h2_world_test,
        "per_kind_secondary_tests": per_kind_tests,
    }


def compute_e2_conservative_power_plan(
    dev_stats: Dict[str, Any],
    *,
    planned_n_nonlinear: int = 72,
    planned_n_std_null: int = 300,
    planned_n_adv_per_regime: int = 20,
    shrinkage: float = 0.75,
    alpha_fwer: float = 0.05,
) -> Dict[str, Any]:
    """Conservative-shrinkage (0.75x) a priori power plan for all primary Holm contrasts."""
    contrasts = dev_stats["primary_contrasts_holm"]
    m = len(contrasts)
    alpha_worst = alpha_fwer / max(1, m)
    z_nom = float(stats.norm.ppf(1.0 - alpha_fwer))
    z_worst = float(stats.norm.ppf(1.0 - alpha_worst))

    table = []
    underpowered = []
    for c in contrasts:
        dz = max(0.0, float(c["cohens_dz"]))
        shrunk_dz = dz * shrinkage
        ncp = shrunk_dz * math.sqrt(planned_n_nonlinear)
        pw_nom = float(1.0 - stats.norm.cdf(z_nom - ncp))
        pw_worst = float(1.0 - stats.norm.cdf(z_worst - ncp))
        row = {
            "contrast": c["contrast"],
            "dev_cohens_dz": round(dz, 4),
            "shrunk_dz_0_75": round(shrunk_dz, 4),
            "power_nominal_0_05": round(pw_nom, 4),
            "power_worst_holm": round(pw_worst, 4),
        }
        table.append(row)
        if pw_worst < 0.80:
            underpowered.append(c["contrast"])

    std_null_upper95 = round(float(stats.beta.ppf(0.95, 1, planned_n_std_null)), 6)
    adv_per_reg_upper95 = round(float(stats.beta.ppf(0.95, 1, planned_n_adv_per_regime)), 6)
    adv_pooled_upper95 = round(float(stats.beta.ppf(0.95, 1, 6 * planned_n_adv_per_regime)), 6)

    return {
        "planned_n_nonlinear": planned_n_nonlinear,
        "planned_n_std_null": planned_n_std_null,
        "planned_n_adv_per_regime": planned_n_adv_per_regime,
        "shrinkage_factor": shrinkage,
        "primary_power_table": table,
        "underpowered_contrasts_disclosed": underpowered,
        "null_sample_size_honesty": {
            "std_null_zero_fp_95pct_upper": std_null_upper95,
            "adv_null_pooled_zero_fp_95pct_upper": adv_pooled_upper95,
            "adv_null_per_regime_zero_fp_95pct_upper": adv_per_reg_upper95,
            "explicit_scope_note": (
                f"Only STD_NULL (N={planned_n_std_null}) achieves 95% upper <= 0.01 ({std_null_upper95}) at 0 FP. "
                f"Pooled AdvNull (N={6 * planned_n_adv_per_regime}) yields 95% upper={adv_pooled_upper95} "
                f"and per-regime (N={planned_n_adv_per_regime}) yields 95% upper={adv_per_reg_upper95}; "
                "we NEVER claim <=1% 95% upper bound from 0/120 AdvNull!"
            ),
        },
    }
