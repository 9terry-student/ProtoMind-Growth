"""Statistical analysis, Holm-Bonferroni FWER control, Clopper-Pearson bounds, and a priori power analysis for P18-v6."""

from __future__ import annotations

from math import ceil, log, sqrt
import random
from statistics import mean, stdev
from typing import Any, Dict, List, Sequence, Tuple

from scipy import stats


def paired_permutation_pvalue(diffs: Sequence[float], *, n_perm: int = 10000, seed: int = 20261121) -> float:
    """One-sided paired sign-flip permutation p-value testing H1: mean(diffs) > 0."""
    nz = [d for d in diffs if abs(d) > 1e-12]
    if not nz:
        return 1.0
    obs = sum(nz)
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        s = sum(d if rng.random() < 0.5 else -d for d in nz)
        if s >= obs - 1e-12:
            ge += 1
    return (ge + 1) / (n_perm + 1)


def paired_bootstrap_ci(diffs: Sequence[float], *, n_boot: int = 2000, seed: int = 20261122) -> Tuple[float, float]:
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        means.append(mean(diffs[rng.randrange(n)] for _ in range(n)))
    means.sort()
    return round(means[int(0.025 * n_boot)], 6), round(means[int(0.975 * n_boot)], 6)


def paired_contrast(
    name: str,
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    higher_is_better: bool = False,
    seed_offset: int = 0,
) -> Dict[str, Any]:
    """Paired one-sided contrast testing whether A is better than B."""
    assert len(vals_a) == len(vals_b) and len(vals_a) > 0
    diffs = [(a - b) if higher_is_better else (b - a) for a, b in zip(vals_a, vals_b)]
    n = len(diffs)
    m_d = mean(diffs)
    sd_d = stdev(diffs) if n > 1 else 0.0
    dz = (m_d / sd_d) if sd_d > 1e-12 else (99.0 if m_d > 0 else (-99.0 if m_d < 0 else 0.0))

    nz = [d for d in diffs if abs(d) > 1e-12]
    if nz:
        try:
            w_res = stats.wilcoxon(nz, alternative="greater", zero_method="wilcox")
            p_wilcox = float(w_res.pvalue)
        except Exception:  # noqa: BLE001
            p_wilcox = 1.0
    else:
        p_wilcox = 1.0

    p_perm = paired_permutation_pvalue(diffs, n_perm=10000, seed=20261121 + seed_offset)
    ci_lo, ci_hi = paired_bootstrap_ci(diffs, n_boot=2000, seed=20261122 + seed_offset)
    wins = sum(1 for d in diffs if d > 1e-12)
    losses = sum(1 for d in diffs if d < -1e-12)
    ties = n - wins - losses
    return {
        "contrast": name,
        "n_pairs": n,
        "mean_A": round(mean(vals_a), 6),
        "mean_B": round(mean(vals_b), 6),
        "mean_improvement_A_over_B": round(m_d, 6),
        "ci95_improvement": [ci_lo, ci_hi],
        "cohens_dz": round(dz, 4),
        "wins_ties_losses": [wins, ties, losses],
        "p_wilcoxon_one_sided": round(p_wilcox, 8),
        "p_perm_one_sided": round(p_perm, 8),
    }


def apply_holm_bonferroni(contrasts: List[Dict[str, Any]], *, alpha: float = 0.05) -> List[Dict[str, Any]]:
    m = len(contrasts)
    indexed = sorted(enumerate(contrasts), key=lambda x: x[1]["p_perm_one_sided"])
    running_max = 0.0
    out = [dict(c) for c in contrasts]
    for rank, (orig_idx, c) in enumerate(indexed):
        adj = min(1.0, (m - rank) * c["p_perm_one_sided"])
        running_max = max(running_max, adj)
        out[orig_idx]["p_holm_perm"] = round(running_max, 8)
        out[orig_idx]["pass_holm_0_05"] = bool(running_max < alpha)
    return out


def clopper_pearson_upper(k: int, n: int, *, confidence: float = 0.95) -> float:
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(stats.beta.ppf(confidence, k + 1, n - k))


def min_null_worlds_for_upper_bound(target_upper: float = 0.01, *, confidence: float = 0.95) -> int:
    """Exact minimum N such that 0/N false positives gives one-sided Clopper-Pearson upper <= target_upper."""
    # 1 - (1 - target_upper)^N >= confidence => N >= log(1 - confidence) / log(1 - target_upper)
    return int(ceil(log(1.0 - confidence) / log(1.0 - target_upper)))


def approx_paired_power(dz: float, n: int, *, alpha_eff: float = 0.05) -> float:
    """One-sided paired t-test power approximation for given Cohen's dz and sample size n."""
    if n <= 2 or dz <= 0.0:
        return 0.0
    df = n - 1
    t_crit = float(stats.t.ppf(1.0 - alpha_eff, df))
    ncp = dz * sqrt(n)
    return round(float(stats.nct.sf(t_crit, df, ncp)), 4)


def build_v6_statistical_report(batch_report: Dict[str, Any], *, alpha_fwer: float = 0.05) -> Dict[str, Any]:
    rows = batch_report["per_world"]
    arms_present = set(batch_report["summary_by_arm"].keys())

    def vec_p1_mse(arm: str) -> List[float]:
        return [r["arms"][arm]["phase1"]["laws_mean_mse"] for r in rows]

    def vec_p1_l2(arm: str) -> List[float]:
        return [float(r["arms"][arm]["phase1"]["law2_discovered"]) for r in rows]

    def vec_p1_both(arm: str) -> List[float]:
        return [float(r["arms"][arm]["phase1"]["exact_discovered_count"] == 2) for r in rows]

    def vec_p2_mse(arm: str) -> List[float]:
        return [r["arms"][arm]["phase2_refutation"]["shifted_law_mse_post"] for r in rows]

    def vec_p2_rec(arm: str) -> List[float]:
        return [float(r["arms"][arm]["phase2_refutation"]["shifted_law_recovered"]) for r in rows]

    def vec_goal(arm: str, mode: str) -> List[float]:
        return [r["arms"][arm]["phase1"]["goal_reuse"][mode]["success_rate"] for r in rows]

    primary: List[Dict[str, Any]] = []
    idx = 0
    for other in ("B", "C1", "C2", "D", "E", "F", "G", "H", "I"):
        if other in arms_present:
            primary.append(paired_contrast(
                f"P1_LawMSE: A vs {other}", vec_p1_mse("A"), vec_p1_mse(other),
                higher_is_better=False, seed_offset=idx,
            ))
            idx += 1

    if "I" in arms_present:
        primary.append(paired_contrast(
            "P2_ShiftedRec: A vs I (Q-Free Structural)", vec_p2_rec("A"), vec_p2_rec("I"),
            higher_is_better=True, seed_offset=idx,
        ))
        idx += 1
    if "A_PARAM_ONLY" in arms_present:
        primary.append(paired_contrast(
            "P2_ShiftedRec: A vs A_PARAM_ONLY", vec_p2_rec("A"), vec_p2_rec("A_PARAM_ONLY"),
            higher_is_better=True, seed_offset=idx,
        ))
        idx += 1

    primary.append(paired_contrast(
        "H4_Stage1_GoalReuse: A(ALLOW) vs A(DENY)", vec_goal("A", "ALLOW"), vec_goal("A", "DENY"),
        higher_is_better=True, seed_offset=idx,
    ))
    idx += 1

    if "A_REUSE_BLOCK_ALL" in arms_present:
        primary.append(paired_contrast(
            "H4_NaturalReuse_Law2: A vs A_REUSE_BLOCK_ALL", vec_p1_l2("A"), vec_p1_l2("A_REUSE_BLOCK_ALL"),
            higher_is_better=True, seed_offset=idx,
        ))
        idx += 1

    primary_holm = apply_holm_bonferroni(primary, alpha=alpha_fwer)

    # Secondary mechanistic contrasts (reported transparently alongside primary)
    secondary: List[Dict[str, Any]] = []
    for arm_name, label, fn, hib in (
        ("A_NO_STEER", "P1_LawMSE: A vs A_NO_STEER", vec_p1_mse, False),
        ("A_REUSE_BLOCK_STEER", "H4_NaturalReuse_Law2: A vs A_REUSE_BLOCK_STEER", vec_p1_l2, True),
        ("A_REUSE_REPLACE_WRONG", "H4_NaturalReuse_Law2: A vs A_REUSE_REPLACE_WRONG", vec_p1_l2, True),
        ("A_REUSE_BLOCK_ALL", "H4_NaturalReuse_BothLaws: A vs A_REUSE_BLOCK_ALL", vec_p1_both, True),
        ("I", "P2_ShiftedMSE: A vs I", vec_p2_mse, False),
        ("A_PARAM_ONLY", "P2_ShiftedMSE: A vs A_PARAM_ONLY", vec_p2_mse, False),
    ):
        if arm_name in arms_present:
            secondary.append(paired_contrast(label, fn("A"), fn(arm_name), higher_is_better=hib, seed_offset=100 + idx))
            idx += 1
    secondary.append(paired_contrast(
        "H4_Stage1_GoalReuse: A(ALLOW) vs A(SHUFFLE)", vec_goal("A", "ALLOW"), vec_goal("A", "SHUFFLE"),
        higher_is_better=True, seed_offset=200,
    ))

    return {
        "alpha_fwer": alpha_fwer,
        "n_primary_contrasts": len(primary_holm),
        "primary_passed_holm_count": sum(1 for c in primary_holm if c["pass_holm_0_05"]),
        "primary_contrasts_holm": primary_holm,
        "secondary_contrasts": secondary,
    }


def compute_power_plan_from_dev(
    dev_report: Dict[str, Any],
    *,
    planned_n_main: int = 40,
    planned_n_null: int = 300,
) -> Dict[str, Any]:
    """Transparent a priori power table derived strictly from dev data before confirmation freeze."""
    st = build_v6_statistical_report(dev_report, alpha_fwer=0.05)
    m_prim = max(1, st["n_primary_contrasts"])
    alpha_worst = 0.05 / m_prim
    rows = []
    underpowered_warnings: List[str] = []
    for c in st["primary_contrasts_holm"]:
        dz = c["cohens_dz"]
        p_nom = approx_paired_power(dz, planned_n_main, alpha_eff=0.05)
        p_bonf = approx_paired_power(dz, planned_n_main, alpha_eff=alpha_worst)
        rows.append({
            "contrast": c["contrast"],
            "dev_cohens_dz": dz,
            "dev_improvement": c["mean_improvement_A_over_B"],
            "power_at_N_nominal_0_05": p_nom,
            "power_at_N_worst_holm": p_bonf,
        })
        if p_bonf < 0.80:
            underpowered_warnings.append(
                f"{c['contrast']} has projected worst-case Holm power {p_bonf:.2f} (<0.80) at N={planned_n_main} (dev dz={dz:.2f})"
            )

    req_null_1pct = min_null_worlds_for_upper_bound(0.01, confidence=0.95)
    ach_null_upper_if_zero = round(clopper_pearson_upper(0, planned_n_null, confidence=0.95), 6)
    return {
        "planned_n_main": planned_n_main,
        "planned_n_null": planned_n_null,
        "null_required_N_for_95pct_upper_le_1pct_given_zero_fp": req_null_1pct,
        "null_achievable_95pct_upper_given_zero_fp": ach_null_upper_if_zero,
        "null_achieves_sub_1pct_upper_bound": bool(ach_null_upper_if_zero <= 0.01),
        "primary_power_table": rows,
        "underpowered_contrasts_disclosed": underpowered_warnings,
    }
