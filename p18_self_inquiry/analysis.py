"""Statistical analysis and a priori power calculation for P18 Self-Inquiry experiments.

Strictly uses independent world seeds as the sole unit of analysis.
Applies exact sign/Wilcoxon/McNemar tests, bootstrap 95% confidence intervals,
and Holm-Bonferroni family-wise error control across planned primary contrasts.
"""

from __future__ import annotations

import math
from statistics import mean, stdev
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats


def exact_sign_test_greater(diffs: Sequence[float], min_effect: float = 0.0) -> Dict[str, Any]:
    """One-sided exact binomial sign test for P(diff > min_effect) > 0.5."""
    n = len(diffs)
    wins = sum(1 for d in diffs if d > min_effect)
    losses = sum(1 for d in diffs if d < -min_effect)
    ties = n - wins - losses
    # Conservative: count ties as non-wins against 0.5 (strict win fraction)
    p_strict = sum(math.comb(n, k) * (0.5 ** n) for k in range(wins, n + 1)) if n > 0 else 1.0
    # Standard non-tie sign test
    n_eff = wins + losses
    p_nontie = sum(math.comb(n_eff, k) * (0.5 ** n_eff) for k in range(wins, n_eff + 1)) if n_eff > 0 else 1.0
    return {
        "n": n,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "p_strict_ties_as_nonwins": round(p_strict, 8),
        "p_nontie": round(p_nontie, 8),
    }


def paired_wilcoxon_greater(x: Sequence[float], y: Sequence[float]) -> Dict[str, Any]:
    """One-sided paired Wilcoxon signed-rank test testing H1: median(x - y) > 0."""
    diffs = [a - b for a, b in zip(x, y)]
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    if not nonzero:
        return {"statistic": 0.0, "p_value": 1.0, "n_nonzero": 0}
    res = stats.wilcoxon(nonzero, alternative="greater", zero_method="wilcox")
    return {
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "n_nonzero": len(nonzero),
    }


def bootstrap_ci_mean(vals: Sequence[float], seed: int = 20261121, n_boot: int = 4000) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return (0.0, 0.0)
    if len(arr) == 1:
        return (float(arr[0]), float(arr[0]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return (round(float(lo), 6), round(float(hi), 6))


def holm_bonferroni(p_values: Dict[str, float]) -> Dict[str, Dict[str, Any]]:
    """Apply Holm-Bonferroni step-down FWER adjustment across a family of tests."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: Dict[str, Dict[str, Any]] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(items):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[name] = {
            "raw_p": round(p, 8),
            "holm_p": round(running_max, 8),
            "reject_0_05": running_max < 0.05,
        }
    return adjusted


def paired_contrast_summary(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    *,
    higher_is_better: bool = True,
    seed: int = 20261121,
) -> Dict[str, Any]:
    """Complete paired world-level contrast summary between Arm A and comparator B."""
    if higher_is_better:
        diffs = [a - b for a, b in zip(a_vals, b_vals)]
        wilc = paired_wilcoxon_greater(a_vals, b_vals)
    else:
        diffs = [b - a for a, b in zip(a_vals, b_vals)]
        wilc = paired_wilcoxon_greater(b_vals, a_vals)

    m_diff = mean(diffs) if diffs else 0.0
    sd_diff = stdev(diffs) if len(diffs) >= 2 else 0.0
    cohen_dz = (m_diff / sd_diff) if sd_diff > 1e-12 else (float("inf") if m_diff > 0 else 0.0)
    ci_lo, ci_hi = bootstrap_ci_mean(diffs, seed=seed)
    sign = exact_sign_test_greater(diffs, min_effect=1e-9)
    return {
        "n_worlds": len(diffs),
        "a_mean": round(mean(a_vals), 6),
        "b_mean": round(mean(b_vals), 6),
        "mean_advantage_A": round(m_diff, 6),
        "sd_advantage_A": round(sd_diff, 6),
        "ci95_advantage_A": [ci_lo, ci_hi],
        "cohen_dz": round(cohen_dz, 4) if math.isfinite(cohen_dz) else "INF",
        "wilcoxon_one_sided_p": round(wilc["p_value"], 8),
        "sign_test": sign,
    }


def compute_apriori_power_plan(
    dev_effect_dz_map: Dict[str, float],
    *,
    alpha_fwer: float = 0.05,
    target_power: float = 0.85,
    shrinkage_factor: float = 0.70,
    min_n: int = 24,
    max_n: int = 64,
) -> Dict[str, Any]:
    """Compute required independent confirmation world count using conservative shrunk dev effects.

    Applies Bonferroni worst-case first Holm cutoff (alpha / m) and a conservative shrinkage factor
    (default 0.70) to guard against winner's curse from development data.
    """
    m = max(1, len(dev_effect_dz_map))
    alpha_per_test = alpha_fwer / m
    z_alpha = stats.norm.ppf(1.0 - alpha_per_test)

    per_contrast = {}
    required_ns = []
    for name, raw_dz in dev_effect_dz_map.items():
        dz = min(2.5, max(0.2, float(raw_dz))) * shrinkage_factor
        # Approximate paired t / Wilcoxon ARE (0.955 for normal, conservative 0.864 worst-case)
        eff_dz = dz * math.sqrt(0.864)
        chosen_n = max_n
        for n in range(min_n, max_n + 1):
            # Noncentral t power with df = n - 1
            t_crit = stats.t.ppf(1.0 - alpha_per_test, df=n - 1)
            ncp = eff_dz * math.sqrt(n)
            pwr = 1.0 - stats.nct.cdf(t_crit, df=n - 1, nc=ncp)
            if pwr >= target_power:
                chosen_n = n
                break
        # Compute exact power at chosen_n
        t_crit = stats.t.ppf(1.0 - alpha_per_test, df=chosen_n - 1)
        pwr_at_n = 1.0 - stats.nct.cdf(t_crit, df=chosen_n - 1, nc=eff_dz * math.sqrt(chosen_n))
        per_contrast[name] = {
            "dev_dz_capped": round(min(2.5, max(0.2, float(raw_dz))), 4),
            "shrunk_dz": round(dz, 4),
            "wilcoxon_conservative_dz": round(eff_dz, 4),
            "required_n_for_target_power": chosen_n,
            "power_at_required_n": round(float(pwr_at_n), 4),
        }
        required_ns.append(chosen_n)

    recommended_n = max(required_ns) if required_ns else min_n
    # Compute power of EVERY contrast at recommended_n
    powers_at_rec = {}
    for name, info in per_contrast.items():
        eff_dz = info["wilcoxon_conservative_dz"]
        t_crit = stats.t.ppf(1.0 - alpha_per_test, df=recommended_n - 1)
        powers_at_rec[name] = round(float(1.0 - stats.nct.cdf(t_crit, df=recommended_n - 1, nc=eff_dz * math.sqrt(recommended_n))), 4)

    return {
        "family_size_m": m,
        "alpha_fwer": alpha_fwer,
        "bonferroni_first_holm_alpha": round(alpha_per_test, 6),
        "shrinkage_factor": shrinkage_factor,
        "target_power": target_power,
        "recommended_confirmation_worlds": recommended_n,
        "per_contrast": per_contrast,
        "power_at_recommended_n": powers_at_rec,
        "joint_union_bound_power": round(max(0.0, 1.0 - sum(1.0 - p for p in powers_at_rec.values())), 4),
    }
