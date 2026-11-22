"""World-Level Paired Statistical Analysis, Holm-Bonferroni FWER Control,
and 0.75x Conservative-Shrinkage A Priori Power Plan for P18-M0.
"""

from __future__ import annotations

import math
from statistics import mean
from typing import Any, Dict, List, Sequence

import numpy as np
from scipy import stats

from p18_m0_unified.worlds_m0 import M0_REAL_SHIFT_KINDS, M0_STRUCTURAL_SHIFT_KINDS


def paired_world_test(
    name: str,
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    higher_is_better: bool = True,
    n_perm: int = 10000,
    seed: int = 18001,
) -> Dict[str, Any]:
    a = np.asarray(vals_a, dtype=float)
    b = np.asarray(vals_b, dtype=float)
    assert len(a) == len(b) and len(a) > 0
    diffs = (a - b) if higher_is_better else (b - a)
    n = len(diffs)
    md = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    dz = md / sd if sd > 1e-12 else (float("inf") if md > 0 else (float("-inf") if md < 0 else 0.0))

    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    null_means = np.mean(signs * diffs[None, :], axis=1)
    p_perm = float((np.sum(null_means >= md - 1e-12) + 1) / (n_perm + 1))

    nz = diffs[np.abs(diffs) > 1e-12]
    if len(nz) >= 1:
        try:
            p_wilc = float(stats.wilcoxon(nz, alternative="greater").pvalue)
        except Exception:  # noqa: BLE001
            p_wilc = 1.0
    else:
        p_wilc = 1.0

    return {
        "contrast": name,
        "n_worlds": n,
        "mean_A": round(float(np.mean(a)), 5),
        "mean_B": round(float(np.mean(b)), 5),
        "mean_improvement_A_over_B": round(md, 5),
        "cohens_dz": round(max(-99.0, min(99.0, dz)), 4),
        "wins_A": int(np.sum(diffs > 1e-12)),
        "ties": int(np.sum(np.abs(diffs) <= 1e-12)),
        "losses_A": int(np.sum(diffs < -1e-12)),
        "p_perm_one_sided": round(p_perm, 8),
        "p_wilcoxon_one_sided": round(p_wilc, 8),
    }


def apply_holm(rows: Sequence[Dict[str, Any]], alpha: float = 0.05) -> List[Dict[str, Any]]:
    m = len(rows)
    indexed = sorted(enumerate(rows), key=lambda x: x[1]["p_perm_one_sided"])
    adj = [1.0] * m
    run_max = 0.0
    for rank, (orig_i, r) in enumerate(indexed):
        val = min(1.0, (m - rank) * float(r["p_perm_one_sided"]))
        run_max = max(run_max, val)
        adj[orig_i] = run_max
    out = []
    for i, r in enumerate(rows):
        rc = dict(r)
        rc["p_holm_perm"] = round(adj[i], 8)
        rc["pass_holm_0_05"] = bool(adj[i] <= alpha and rc["mean_improvement_A_over_B"] > 0.0)
        out.append(rc)
    return out


def build_m0_statistical_report(batch_rep: Dict[str, Any], *, alpha_fwer: float = 0.05) -> Dict[str, Any]:
    all_w = batch_rep["per_world"]
    sh_w = [r for r in all_w if r["shift_kind"] in M0_REAL_SHIFT_KINDS]
    st_w = [r for r in all_w if r["shift_kind"] in M0_STRUCTURAL_SHIFT_KINDS]

    def _v(rows: Sequence[Dict[str, Any]], arm: str, key: str) -> List[float]:
        return [float(r["arms"][arm][key]) for r in rows]

    def _g(rows: Sequence[Dict[str, Any]], arm: str, gkey: str) -> List[float]:
        return [float(r["arms"][arm]["goals"][gkey]) for r in rows]

    primary_raw = [
        # H-CUM: Simultaneous 1D + 2D accumulation vs paired V8_ONLY & U_NO_2D_SYNTHESIS
        paired_world_test("H_CUM_P1Both: U_FULL vs V8_ONLY", _v(all_w, "U_FULL", "p1_both_ok"), _v(all_w, "V8_ONLY", "p1_both_ok"), higher_is_better=True, seed=19101),
        paired_world_test("H_CUM_P1LawBMSE: U_FULL vs U_NO_2D", _v(all_w, "U_FULL", "p1_mse_B"), _v(all_w, "U_NO_2D_SYNTHESIS", "p1_mse_B"), higher_is_better=False, seed=19102),
        # H-REV: Dynamic revision vs V9_E2_ONLY, U_NO_STRUCTURAL_REVISION, U_PARAM_ONLY (structural), and U_DUAL_EXPERT!
        paired_world_test("H_REV_ShMSE: U_FULL vs V9_E2_ONLY", _v(sh_w, "U_FULL", "p2_shifted_mse"), _v(sh_w, "V9_E2_ONLY", "p2_shifted_mse"), higher_is_better=False, seed=19103),
        paired_world_test("H_REV_ShMSE: U_FULL vs NO_REV", _v(sh_w, "U_FULL", "p2_shifted_mse"), _v(sh_w, "U_NO_STRUCTURAL_REVISION", "p2_shifted_mse"), higher_is_better=False, seed=19104),
        paired_world_test("H_REV_StructMSE: U_FULL vs PARAM_ONLY", _v(st_w, "U_FULL", "p2_shifted_mse"), _v(st_w, "U_PARAM_ONLY", "p2_shifted_mse"), higher_is_better=False, seed=19105),
        paired_world_test("H_REV_ShMSE: U_FULL vs DUAL_EXPERT", _v(sh_w, "U_FULL", "p2_shifted_mse"), _v(sh_w, "U_DUAL_EXPERT", "p2_shifted_mse"), higher_is_better=False, seed=19106),
        # H-PLAN: Causal reuse of revised & unaffected knowledge
        paired_world_test("H_PLAN_Goal: ALLOW vs REPLACE_STALE", _g(sh_w, "U_FULL", "ALLOW_SHIFTED_LAW"), _g(sh_w, "U_FULL", "REPLACE_STALE_SHIFTED_LAW"), higher_is_better=True, seed=19107),
        paired_world_test("H_PLAN_Goal: ALLOW vs DROP_REVISED", _g(sh_w, "U_FULL", "ALLOW_SHIFTED_LAW"), _g(sh_w, "U_FULL", "DROP_REVISED_SHIFTED_LAW"), higher_is_better=True, seed=19108),
        paired_world_test("H_PLAN_Goal: ALLOW vs BLOCK_UNAFF", _g(sh_w, "U_FULL", "ALLOW_UNAFFECTED_LAW"), _g(sh_w, "U_FULL", "BLOCK_UNAFFECTED_LAW"), higher_is_better=True, seed=19109),
        paired_world_test("H_PLAN_Goal: ALLOW vs SHUFFLE", _g(sh_w, "U_FULL", "ALLOW"), _g(sh_w, "U_FULL", "SHUFFLE"), higher_is_better=True, seed=19110),
        # H-JOINT: JointSuccess over ALL eligible worlds vs V8_ONLY, V9_E2_ONLY, and U_DUAL_EXPERT!
        paired_world_test("H_JOINT_All: U_FULL vs V9_E2_ONLY", _v(all_w, "U_FULL", "joint_success"), _v(all_w, "V9_E2_ONLY", "joint_success"), higher_is_better=True, seed=19111),
        paired_world_test("H_JOINT_All: U_FULL vs DUAL_EXPERT", _v(all_w, "U_FULL", "joint_success"), _v(all_w, "U_DUAL_EXPERT", "joint_success"), higher_is_better=True, seed=19112),
    ]
    primary_holm = apply_holm(primary_raw, alpha=alpha_fwer)

    # Secondary honest non-regression & diagnostic checks
    secondary = {
        "H_CUM_1D_non_regression_vs_V8": paired_world_test("Sec_1D_P1MSE: U_FULL vs V8_ONLY", _v(all_w, "U_FULL", "p1_mse_A"), _v(all_w, "V8_ONLY", "p1_mse_A"), higher_is_better=False, seed=19201),
        "H_CUM_2D_non_regression_vs_V9": paired_world_test("Sec_2D_P1MSE: U_FULL vs V9_E2_ONLY", _v(all_w, "U_FULL", "p1_mse_B"), _v(all_w, "V9_E2_ONLY", "p1_mse_B"), higher_is_better=False, seed=19202),
        "H_JOINT_All_vs_V8_ONLY": paired_world_test("Sec_JOINT: U_FULL vs V8_ONLY", _v(all_w, "U_FULL", "joint_success"), _v(all_w, "V8_ONLY", "joint_success"), higher_is_better=True, seed=19203),
        "H_REV_AllShifted_vs_PARAM_ONLY": paired_world_test("Sec_AllShMSE: U_FULL vs PARAM_ONLY", _v(sh_w, "U_FULL", "p2_shifted_mse"), _v(sh_w, "U_PARAM_ONLY", "p2_shifted_mse"), higher_is_better=False, seed=19204),
    }
    if "U_QGEN_REUSE_OFF" in all_w[0]["arms"]:
        secondary["Diag_QGEN_Joint_FULL_vs_QGEN_OFF"] = paired_world_test("Sec_QGEN: U_FULL vs QGEN_OFF", _v(all_w, "U_FULL", "joint_success"), _v(all_w, "U_QGEN_REUSE_OFF", "joint_success"), higher_is_better=True, seed=19205)
    if "U_NO_MEMORY_REUSE" in all_w[0]["arms"]:
        secondary["Diag_MEM_Goal_FULL_vs_NO_MEM"] = paired_world_test("Sec_MEM: U_FULL vs NO_MEM_REUSE", _v(all_w, "U_FULL", "p3_goal_allow"), _v(all_w, "U_NO_MEMORY_REUSE", "p3_goal_allow"), higher_is_better=True, seed=19206)

    return {
        "n_all_worlds": len(all_w),
        "n_shifted_worlds": len(sh_w),
        "n_structural_worlds": len(st_w),
        "alpha_fwer": alpha_fwer,
        "n_primary_contrasts": len(primary_holm),
        "primary_passed_holm_count": sum(1 for c in primary_holm if c["pass_holm_0_05"]),
        "primary_contrasts_holm": primary_holm,
        "secondary_diagnostics": secondary,
    }


def compute_m0_conservative_power_plan(
    dev_stats: Dict[str, Any],
    *,
    planned_n_per_shift: int = 12,
    shrinkage: float = 0.75,
    alpha_fwer: float = 0.05,
) -> Dict[str, Any]:
    contrasts = dev_stats["primary_contrasts_holm"]
    m = len(contrasts)
    alpha_worst = alpha_fwer / max(1, m)
    z_nom = float(stats.norm.ppf(1.0 - alpha_fwer))
    z_worst = float(stats.norm.ppf(1.0 - alpha_worst))

    n_all = 7 * planned_n_per_shift
    n_sh = 5 * planned_n_per_shift
    n_st = 3 * planned_n_per_shift

    table = []
    underpowered = []
    for c in contrasts:
        dz = max(0.0, float(c["cohens_dz"]))
        shrunk = dz * shrinkage
        if "StructMSE" in c["contrast"]:
            n_eff = n_st
        elif c["contrast"].startswith("H_CUM") or c["contrast"].startswith("H_JOINT"):
            n_eff = n_all
        else:
            n_eff = n_sh
        ncp = shrunk * math.sqrt(n_eff)
        pw_nom = float(1.0 - stats.norm.cdf(z_nom - ncp))
        pw_worst = float(1.0 - stats.norm.cdf(z_worst - ncp))
        table.append({
            "contrast": c["contrast"],
            "planned_n": n_eff,
            "dev_cohens_dz": round(dz, 4),
            "shrunk_dz_0_75": round(shrunk, 4),
            "power_nominal_0_05": round(pw_nom, 4),
            "power_worst_holm": round(pw_worst, 4),
        })
        if pw_worst < 0.80:
            underpowered.append(c["contrast"])

    return {
        "planned_n_per_shift": planned_n_per_shift,
        "planned_n_all": n_all,
        "planned_n_shifted": n_sh,
        "planned_n_structural": n_st,
        "shrinkage_factor": shrinkage,
        "alpha_fwer": alpha_fwer,
        "alpha_worst_holm": round(alpha_worst, 6),
        "contrasts": table,
        "underpowered_contrasts_disclosed": underpowered,
    }
