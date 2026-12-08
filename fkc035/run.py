"""Deterministic runner and packager for FKC-035: Autonomous Knowledge Expansion.

Usage (from repo/):
    python -u -m fkc035.run <out_dir> [--scale 1.0] [--package <pkg_dir>]

Guarantees:
  - Strict RFC 8259 JSON serialization (`allow_nan=False`, zero NaN/Infinity).
  - CPU-only, zero gradients.
  - Verifies parent FKC-034 archive SHA-256 read-only without modification.
  - Records exact registration and source code SHA-256 hashes + git dirty status.
  - Archives 100% of extracted E1 lemma libraries, 100% of extracted E2 combinator
    DAGs, 100% of E3a T_min laws, and 100% of E3c simplified expression pairs.
"""

import argparse
import hashlib
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import time
import zipfile

from fkc034.sk_core import build_panels
from fkc035.dxd_theory import evaluate_decoupled_e3c, synthesize_dxd_laws
from fkc035.indep_verify import (
    dumps_strict_json,
    indep_db_negative_control,
    indep_ipc_negative_control,
    parse_strict_json,
    pat_has_primitive_ks,
    verify_ipc_lemma_library,
    verify_open_equiv_db,
    verify_sk_dag_nodes,
    wilcoxon_onesided_greater,
)
from fkc035.ipc_stack import (
    TYPE_K,
    TYPE_S,
    build_ipc_panels,
    run_ipc_arm,
    run_ipc_external_solver,
)
from fkc035.sk_stack import run_sk_arm, run_sk_external_solver

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
PKG_DIR = pathlib.Path(__file__).resolve().parent
REG_DIR = PKG_DIR / "registry"

CODE_FILES_TO_HASH = [
    "fkc035/__init__.py",
    "fkc035/AGENTS.md",
    "fkc035/indep_verify.py",
    "fkc035/ipc_stack.py",
    "fkc035/sk_stack.py",
    "fkc035/dxd_theory.py",
    "fkc035/run.py",
    "fkc035/verify.py",
    "fkc034/sk_core.py",
    "fkc032/sk_core.py",
    "fkc031/sk_core.py",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info():
    def run_git(args):
        try:
            out = subprocess.check_output(
                ["git", "-C", str(REPO_ROOT)] + args,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            return out
        except Exception:
            return None

    head = run_git(["rev-parse", "HEAD"])
    branch = run_git(["rev-parse", "--abbrev-ref", "HEAD"])
    st = run_git(["status", "--porcelain", "--", "fkc035/*.py", "fkc035/registry"])
    dirty = (st is None) or (len(st) > 0)
    return {"head": head, "branch": branch, "code_or_registry_dirty": dirty}


def load_and_check_registry():
    sums_path = REG_DIR / "REGISTRATION_SHA256SUMS"
    expected = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        h, fn = line.split(None, 1)
        expected[fn.strip()] = h.strip()
    reg_hashes = {"REGISTRATION_SHA256SUMS": sha256_file(sums_path)}
    regs = {}
    for fn, exp_h in expected.items():
        p = REG_DIR / fn
        got_h = sha256_file(p)
        if got_h != exp_h:
            raise RuntimeError(f"Registry hash mismatch for {fn}: got {got_h}, expected {exp_h}")
        reg_hashes[fn] = got_h
        regs[fn] = parse_strict_json(p.read_bytes())
    return regs, reg_hashes


def safe_ratio(treat, ctrl):
    """Strict RFC 8259 zero-control diagnostic ratio: JSON null when ctrl == 0."""
    if ctrl == 0:
        return None
    return round(treat / float(ctrl), 6)


def eval_all_verdicts(e1_data, e2_data, e3_data, indep_stats):
    """Compute all 9 pre-registered confirmatory verdicts strictly from archived data."""
    seeds = e1_data["seeds"]

    def get_e1(arm):
        return {r["seed"]: r for r in e1_data["arms"][arm]}

    def get_e2(arm):
        return {r["seed"]: r for r in e2_data["arms"][arm]}

    # ---- E1 ----
    low = get_e1("SELF_SUP_LOW_REPROV")
    high = get_e1("SELF_SUP_HIGH_REPROV")
    comp = get_e1("SELF_SUP_COMPACT_MG")
    rndl = get_e1("SELF_SUP_RAND_LEMMA")
    shuf = get_e1("SHUF_GOAL_LOW_REPROV")
    rpol = get_e1("RAND_POL_LOW_REPROV")
    nrl = get_e1("NO_REUSE_LONG")
    nrs = get_e1("NO_REUSE_SHORT")

    mono_vals = [low[s]["final"]["monotone_mg_b7_transitions"] for s in seeds]
    d_nrs = [low[s]["final"]["mg_beyond_raw7"] - nrs[s]["final"]["mg_beyond_raw7"] for s in seeds]
    d_nrl = [low[s]["final"]["mg_beyond_raw7"] - nrl[s]["final"]["mg_beyond_raw7"] for s in seeds]
    p_nrl, w_nrl, _ = wilcoxon_onesided_greater(d_nrl)

    h1a_checks = {
        "indep_lemma_replay_failures_all_arms": indep_stats["e1_lemma_failures"] == 0,
        "indep_negative_control_rejected": indep_stats["e1_neg_ctrl_ok"] is True,
        "strict_monotone_transitions_gte_5_of_5_seeds": sum(1 for v in mono_vals if v >= 5) >= 6,
        "treat_minus_no_reuse_short_mg_b7_gte_150_seeds": sum(1 for d in d_nrs if d >= 150) >= 6,
        "treat_minus_no_reuse_long_mg_b7_gte_100_seeds": sum(1 for d in d_nrl if d >= 100) >= 6,
        "wilcoxon_onesided_p_vs_no_reuse_long": p_nrl <= 0.015625,
    }
    h1a = {
        "verdict": "SUPPORTED" if all(h1a_checks.values()) else "NOT_SUPPORTED",
        "checks": h1a_checks,
        "metrics": {
            "indep_lemmas_verified": indep_stats["e1_lemmas_verified"],
            "indep_lemma_failures": indep_stats["e1_lemma_failures"],
            "low_mg_b7": [low[s]["final"]["mg_beyond_raw7"] for s in seeds],
            "no_reuse_short_mg_b7": [nrs[s]["final"]["mg_beyond_raw7"] for s in seeds],
            "no_reuse_long_mg_b7": [nrl[s]["final"]["mg_beyond_raw7"] for s in seeds],
            "monotone_transitions": mono_vals,
            "diff_vs_no_reuse_short": d_nrs,
            "diff_vs_no_reuse_long": d_nrl,
            "median_diff_vs_no_reuse_long": statistics.median(d_nrl),
            "wilcoxon_p_vs_no_reuse_long": p_nrl,
            "wilcoxon_w_vs_no_reuse_long": w_nrl,
            "ratio_vs_no_reuse_short_diag": [
                safe_ratio(low[s]["final"]["mg_beyond_raw7"], nrs[s]["final"]["mg_beyond_raw7"]) for s in seeds
            ],
            "ratio_vs_no_reuse_long_diag": [
                safe_ratio(low[s]["final"]["mg_beyond_raw7"], nrl[s]["final"]["mg_beyond_raw7"]) for s in seeds
            ],
        },
    }

    rep_low = [low[s]["final"]["mean_reprov_rate"] for s in seeds]
    rep_shuf = [shuf[s]["final"]["mean_reprov_rate"] for s in seeds]
    rep_rpol = [rpol[s]["final"]["mean_reprov_rate"] for s in seeds]
    d_rep_shuf = [a - b for a, b in zip(rep_low, rep_shuf)]
    d_rep_rpol = [a - b for a, b in zip(rep_low, rep_rpol)]
    p_rep_shuf, _, _ = wilcoxon_onesided_greater(d_rep_shuf)
    p_rep_rpol, _, _ = wilcoxon_onesided_greater(d_rep_rpol)
    d_rpol_mg = [low[s]["final"]["mg_beyond_raw7"] - rpol[s]["final"]["mg_beyond_raw7"] for s in seeds]
    p_rpol_mg, _, _ = wilcoxon_onesided_greater(d_rpol_mg)
    d_shuf_mg_diag = [low[s]["final"]["mg_beyond_raw7"] - shuf[s]["final"]["mg_beyond_raw7"] for s in seeds]

    h1b_checks = {
        "mean_reprov_gt_shuf_goal_seeds": sum(1 for d in d_rep_shuf if d > 0) >= 6,
        "wilcoxon_onesided_p_reprov_vs_shuf_goal": p_rep_shuf <= 0.015625,
        "mean_reprov_gt_rand_pol_seeds": sum(1 for d in d_rep_rpol if d > 0) >= 6,
        "wilcoxon_onesided_p_reprov_vs_rand_pol": p_rep_rpol <= 0.015625,
        "treat_minus_rand_pol_mg_b7_gte_50_seeds": sum(1 for d in d_rpol_mg if d >= 50) >= 6,
        "wilcoxon_onesided_p_mg_b7_vs_rand_pol": p_rpol_mg <= 0.015625,
    }
    h1b = {
        "verdict": "SUPPORTED" if all(h1b_checks.values()) else "NOT_SUPPORTED",
        "checks": h1b_checks,
        "metrics": {
            "low_mean_reprov": [round(x, 6) for x in rep_low],
            "shuf_mean_reprov": [round(x, 6) for x in rep_shuf],
            "rpol_mean_reprov": [round(x, 6) for x in rep_rpol],
            "wilcoxon_p_reprov_vs_shuf_goal": p_rep_shuf,
            "wilcoxon_p_reprov_vs_rand_pol": p_rep_rpol,
            "diff_mg_b7_vs_rand_pol": d_rpol_mg,
            "median_diff_mg_b7_vs_rand_pol": statistics.median(d_rpol_mg),
            "wilcoxon_p_mg_b7_vs_rand_pol": p_rpol_mg,
            "diag_shuf_mg_b7": [shuf[s]["final"]["mg_beyond_raw7"] for s in seeds],
            "diag_diff_mg_b7_low_minus_shuf": d_shuf_mg_diag,
        },
    }

    d_rndl = [low[s]["final"]["mg_beyond_raw7"] - rndl[s]["final"]["mg_beyond_raw7"] for s in seeds]
    d_high = [low[s]["final"]["mg_beyond_raw7"] - high[s]["final"]["mg_beyond_raw7"] for s in seeds]
    p_rndl, _, _ = wilcoxon_onesided_greater(d_rndl)
    p_high, _, _ = wilcoxon_onesided_greater(d_high)

    h1c_checks = {
        "treat_minus_rand_lemma_mg_b7_gte_100_seeds": sum(1 for d in d_rndl if d >= 100) >= 6,
        "wilcoxon_onesided_p_vs_rand_lemma": p_rndl <= 0.015625,
        "treat_minus_high_reprov_mg_b7_gt_0_seeds": sum(1 for d in d_high if d > 0) >= 6,
        "wilcoxon_onesided_p_vs_high_reprov": p_high <= 0.015625,
    }
    h1c = {
        "verdict": "SUPPORTED" if all(h1c_checks.values()) else "NOT_SUPPORTED",
        "checks": h1c_checks,
        "metrics": {
            "low_mg_b7": [low[s]["final"]["mg_beyond_raw7"] for s in seeds],
            "high_mg_b7": [high[s]["final"]["mg_beyond_raw7"] for s in seeds],
            "compact_mg_b7_diag": [comp[s]["final"]["mg_beyond_raw7"] for s in seeds],
            "rand_lemma_mg_b7": [rndl[s]["final"]["mg_beyond_raw7"] for s in seeds],
            "diff_vs_rand_lemma": d_rndl,
            "median_diff_vs_rand_lemma": statistics.median(d_rndl),
            "wilcoxon_p_vs_rand_lemma": p_rndl,
            "diff_vs_high_reprov": d_high,
            "median_diff_vs_high_reprov": statistics.median(d_high),
            "wilcoxon_p_vs_high_reprov": p_high,
        },
    }

    # ---- E2 ----
    sc = get_e2("SK_COMPACT_REL")
    sl = get_e2("SK_LOW_REPROV_REL")
    sr = get_e2("SK_RAND_LEMMA")
    ss = get_e2("SK_SHUF_GOAL")
    sp = get_e2("SK_RAND_POL")
    sn = get_e2("SK_NO_REUSE_LONG")

    total_dangling = sum(
        r["dangling_rule_hits"] for lst in e2_data["arms"].values() for r in lst
    )
    uh_c = [sc[s]["final"]["u_hard"] for s in seeds]
    uh_n = [sn[s]["final"]["u_hard"] for s in seeds]
    uh_untyp_c = [sc[s]["final"]["u_hard_untypable"] for s in seeds]
    d_c_n = [a - b for a, b in zip(uh_c, uh_n)]
    p_c_n, _, _ = wilcoxon_onesided_greater(d_c_n)

    h2a_checks = {
        "indep_dag_verify_failures_all_arms": indep_stats["e2_dag_failures"] == 0,
        "dangling_rule_hits_all_arms": total_dangling == 0,
        "compact_minus_no_reuse_long_u_hard_gte_5_seeds": sum(1 for d in d_c_n if d >= 5) >= 6,
        "wilcoxon_onesided_p_vs_no_reuse_long": p_c_n <= 0.015625,
        "compact_untypable_u_hard_gte_3_seeds": sum(1 for v in uh_untyp_c if v >= 3) >= 6,
    }
    h2a = {
        "verdict": "SUPPORTED" if all(h2a_checks.values()) else "NOT_SUPPORTED",
        "checks": h2a_checks,
        "metrics": {
            "indep_dag_nodes_verified": indep_stats["e2_dag_nodes_verified"],
            "indep_dag_failures": indep_stats["e2_dag_failures"],
            "indep_db_neg_ctrl_ok": indep_stats["e2_neg_ctrl_ok"],
            "dangling_rule_hits": total_dangling,
            "compact_u_hard": uh_c,
            "no_reuse_long_u_hard": uh_n,
            "compact_u_hard_untypable": uh_untyp_c,
            "diff_vs_no_reuse_long": d_c_n,
            "median_diff_vs_no_reuse_long": statistics.median(d_c_n),
            "wilcoxon_p_vs_no_reuse_long": p_c_n,
        },
    }

    uh_l = [sl[s]["final"]["u_hard"] for s in seeds]
    uh_r = [sr[s]["final"]["u_hard"] for s in seeds]
    d_c_l = [a - b for a, b in zip(uh_c, uh_l)]
    d_c_r = [a - b for a, b in zip(uh_c, uh_r)]
    p_c_l, _, _ = wilcoxon_onesided_greater(d_c_l)
    p_c_r, _, _ = wilcoxon_onesided_greater(d_c_r)

    h2b_checks = {
        "compact_minus_low_reprov_u_hard_gte_5_seeds": sum(1 for d in d_c_l if d >= 5) >= 6,
        "wilcoxon_onesided_p_vs_low_reprov": p_c_l <= 0.015625,
        "compact_minus_rand_lemma_u_hard_gte_5_seeds": sum(1 for d in d_c_r if d >= 5) >= 6,
        "wilcoxon_onesided_p_vs_rand_lemma": p_c_r <= 0.015625,
    }
    h2b = {
        "verdict": "SUPPORTED" if all(h2b_checks.values()) else "NOT_SUPPORTED",
        "checks": h2b_checks,
        "metrics": {
            "compact_u_hard": uh_c,
            "low_reprov_u_hard": uh_l,
            "rand_lemma_u_hard": uh_r,
            "diff_vs_low_reprov": d_c_l,
            "median_diff_vs_low_reprov": statistics.median(d_c_l),
            "wilcoxon_p_vs_low_reprov": p_c_l,
            "diff_vs_rand_lemma": d_c_r,
            "median_diff_vs_rand_lemma": statistics.median(d_c_r),
            "wilcoxon_p_vs_rand_lemma": p_c_r,
        },
    }

    srep_c = [sc[s]["final"]["mean_reprov_rate"] for s in seeds]
    srep_s = [ss[s]["final"]["mean_reprov_rate"] for s in seeds]
    srep_p = [sp[s]["final"]["mean_reprov_rate"] for s in seeds]
    uh_p = [sp[s]["final"]["u_hard"] for s in seeds]
    uh_s = [ss[s]["final"]["u_hard"] for s in seeds]
    d_sr_s = [a - b for a, b in zip(srep_c, srep_s)]
    d_sr_p = [a - b for a, b in zip(srep_c, srep_p)]
    d_uh_p = [a - b for a, b in zip(uh_c, uh_p)]
    p_sr_s, _, _ = wilcoxon_onesided_greater(d_sr_s)
    p_sr_p, _, _ = wilcoxon_onesided_greater(d_sr_p)
    p_uh_p, _, _ = wilcoxon_onesided_greater(d_uh_p)

    h2c_checks = {
        "mean_reprov_gt_shuf_goal_seeds": sum(1 for d in d_sr_s if d > 0) >= 6,
        "wilcoxon_onesided_p_reprov_vs_shuf_goal": p_sr_s <= 0.015625,
        "mean_reprov_gt_rand_pol_seeds": sum(1 for d in d_sr_p if d > 0) >= 6,
        "wilcoxon_onesided_p_reprov_vs_rand_pol": p_sr_p <= 0.015625,
        "compact_minus_rand_pol_u_hard_gte_2_seeds": sum(1 for d in d_uh_p if d >= 2) >= 6,
        "wilcoxon_onesided_p_u_hard_vs_rand_pol": p_uh_p <= 0.015625,
    }
    h2c = {
        "verdict": "SUPPORTED" if all(h2c_checks.values()) else "NOT_SUPPORTED",
        "checks": h2c_checks,
        "metrics": {
            "compact_mean_reprov": [round(x, 6) for x in srep_c],
            "shuf_mean_reprov": [round(x, 6) for x in srep_s],
            "rpol_mean_reprov": [round(x, 6) for x in srep_p],
            "wilcoxon_p_reprov_vs_shuf_goal": p_sr_s,
            "wilcoxon_p_reprov_vs_rand_pol": p_sr_p,
            "compact_u_hard": uh_c,
            "rpol_u_hard": uh_p,
            "shuf_u_hard_diag": uh_s,
            "diff_u_hard_vs_rand_pol": d_uh_p,
            "median_diff_u_hard_vs_rand_pol": statistics.median(d_uh_p),
            "wilcoxon_p_u_hard_vs_rand_pol": p_uh_p,
        },
    }

    # ---- E3 ----
    e3a_c = {r["seed"]: r for r in e3_data["e3a"]["SK_COMPACT_REL"]}
    e3a_l = {r["seed"]: r for r in e3_data["e3a"]["SK_LOW_REPROV_REL"]}
    e3a_r = {r["seed"]: r for r in e3_data["e3a"]["SK_RAND_LEMMA"]}

    tm_c = [e3a_c[s]["t_min_count"] for s in seeds]
    tm_l = [e3a_l[s]["t_min_count"] for s in seeds]
    tm_r = [e3a_r[s]["t_min_count"] for s in seeds]
    ge2_c = [e3a_c[s]["t_min_ge2var_count"] for s in seeds]
    d_tm_r = [a - b for a, b in zip(tm_c, tm_r)]
    p_tm_r, _, _ = wilcoxon_onesided_greater(d_tm_r)
    gsub_mm = sum(
        r["bank_wide_ground_sub"]["mismatches"]
        for lst in e3_data["e3a"].values()
        for r in lst
    )
    gsub_tot = sum(
        r["bank_wide_ground_sub"]["checked"]
        for lst in e3_data["e3a"].values()
        for r in lst
    )

    h3a_checks = {
        "indep_t_min_proof_failures_all_arms": indep_stats["e3a_law_failures"] == 0,
        "zero_primitive_ks_atoms_in_all_laws": indep_stats["e3a_prim_ks_violations"] == 0,
        "bank_wide_ground_sub_mismatches": gsub_mm == 0,
        "compact_t_min_count_gte_15_seeds": sum(1 for v in tm_c if v >= 15) >= 6,
        "compact_t_min_ge2var_gte_1_seeds": sum(1 for v in ge2_c if v >= 1) >= 6,
        "compact_minus_rand_lemma_t_min_gte_10_seeds": sum(1 for d in d_tm_r if d >= 10) >= 6,
        "wilcoxon_onesided_p_vs_rand_lemma": p_tm_r <= 0.015625,
    }
    h3a = {
        "verdict": "SUPPORTED" if all(h3a_checks.values()) else "NOT_SUPPORTED",
        "checks": h3a_checks,
        "metrics": {
            "indep_t_min_laws_verified": indep_stats["e3a_laws_verified"],
            "indep_t_min_failures": indep_stats["e3a_law_failures"],
            "prim_ks_violations": indep_stats["e3a_prim_ks_violations"],
            "bank_wide_ground_sub_checked": gsub_tot,
            "bank_wide_ground_sub_mismatches": gsub_mm,
            "compact_t_min": tm_c,
            "compact_t_min_ge2var": ge2_c,
            "low_reprov_t_min_diag": tm_l,
            "rand_lemma_t_min": tm_r,
            "shuffled_rhs_t_min_diag": [e3a_c[s]["shuffled_rhs_control"]["t_min_count"] for s in seeds],
            "diff_vs_rand_lemma": d_tm_r,
            "median_diff_vs_rand_lemma": statistics.median(d_tm_r),
            "wilcoxon_p_vs_rand_lemma": p_tm_r,
        },
    }

    # E3b external transfer
    e3b_ipc = {str(s): e3_data["e3b"]["ipc"][str(s)] for s in seeds}
    e3b_sk = {str(s): e3_data["e3b"]["sk"][str(s)] for s in seeds}
    ip_p = [e3b_ipc[str(s)]["PRIMITIVE_ONLY"]["mg_beyond_raw7"] for s in seeds]
    ip_l = [e3b_ipc[str(s)]["WITH_LOW_REPROV_LEMMAS"]["mg_beyond_raw7"] for s in seeds]
    ip_r = [e3b_ipc[str(s)]["WITH_RAND_LEMMAS"]["mg_beyond_raw7"] for s in seeds]
    d_ip_p = [a - b for a, b in zip(ip_l, ip_p)]
    d_ip_r = [a - b for a, b in zip(ip_l, ip_r)]
    p_ip_p, _, _ = wilcoxon_onesided_greater(d_ip_p)
    p_ip_r, _, _ = wilcoxon_onesided_greater(d_ip_r)

    sk_p = [e3b_sk[str(s)]["PRIMITIVE_ONLY"]["u_hard"] for s in seeds]
    sk_c = [e3b_sk[str(s)]["WITH_COMPACT_REL_LEMMAS"]["u_hard"] for s in seeds]
    sk_r = [e3b_sk[str(s)]["WITH_RAND_LEMMAS"]["u_hard"] for s in seeds]
    d_sk_p = [a - b for a, b in zip(sk_c, sk_p)]
    d_sk_r = [a - b for a, b in zip(sk_c, sk_r)]
    p_sk_p, _, _ = wilcoxon_onesided_greater(d_sk_p)
    p_sk_r, _, _ = wilcoxon_onesided_greater(d_sk_r)

    h3b_checks = {
        "ipc_low_reprov_minus_prim_mg_b7_gte_50_seeds": sum(1 for d in d_ip_p if d >= 50) >= 6,
        "ipc_wilcoxon_p_vs_prim": p_ip_p <= 0.015625,
        "ipc_low_reprov_minus_rand_mg_b7_gte_20_seeds": sum(1 for d in d_ip_r if d >= 20) >= 6,
        "ipc_wilcoxon_p_vs_rand": p_ip_r <= 0.015625,
        "sk_compact_minus_prim_u_hard_gte_4_seeds": sum(1 for d in d_sk_p if d >= 4) >= 6,
        "sk_wilcoxon_p_vs_prim": p_sk_p <= 0.015625,
        "sk_compact_minus_rand_u_hard_gte_3_seeds": sum(1 for d in d_sk_r if d >= 3) >= 6,
        "sk_wilcoxon_p_vs_rand": p_sk_r <= 0.015625,
    }
    h3b = {
        "verdict": "SUPPORTED" if all(h3b_checks.values()) else "NOT_SUPPORTED",
        "checks": h3b_checks,
        "metrics": {
            "ipc_prim_mg_b7": ip_p,
            "ipc_low_reprov_mg_b7": ip_l,
            "ipc_low_reprov_newly_composed_diag": [
                e3b_ipc[str(s)]["WITH_LOW_REPROV_LEMMAS"].get("mg_b7_newly_composed") for s in seeds
            ],
            "ipc_compact_mg_b7_diag": [e3b_ipc[str(s)]["WITH_COMPACT_LEMMAS"]["mg_beyond_raw7"] for s in seeds],
            "ipc_rand_mg_b7": ip_r,
            "ipc_diff_vs_prim": d_ip_p,
            "ipc_p_vs_prim": p_ip_p,
            "ipc_diff_vs_rand": d_ip_r,
            "ipc_p_vs_rand": p_ip_r,
            "sk_prim_u_hard": sk_p,
            "sk_compact_u_hard": sk_c,
            "sk_compact_newly_composed_diag": [
                e3b_sk[str(s)]["WITH_COMPACT_REL_LEMMAS"].get("u_hard_newly_composed") for s in seeds
            ],
            "sk_low_reprov_u_hard_diag": [e3b_sk[str(s)]["WITH_LOW_REPROV_LEMMAS"]["u_hard"] for s in seeds],
            "sk_rand_u_hard": sk_r,
            "sk_diff_vs_prim": d_sk_p,
            "sk_p_vs_prim": p_sk_p,
            "sk_diff_vs_rand": d_sk_r,
            "sk_p_vs_rand": p_sk_r,
        },
    }

    # E3c decoupled simplification
    e3c_map = {str(s): e3_data["e3c"][str(s)] for s in seeds}
    sm_min = [e3c_map[str(s)]["t_min_simplified"] for s in seeds]
    sm_full = [e3c_map[str(s)]["t_full_simplified"] for s in seeds]
    sm_shuf = [e3c_map[str(s)]["shuffled_ctrl_simplified"] for s in seeds]
    sm_ret = [e3c_map[str(s)]["t_min_over_t_full_retention"] for s in seeds]
    d_sm = [a - b for a, b in zip(sm_min, sm_shuf)]
    p_sm, _, _ = wilcoxon_onesided_greater(d_sm)

    h3c_checks = {
        "indep_simplification_mismatches": indep_stats["e3c_simp_failures"] == 0,
        "compact_simplified_gte_25_of_250_seeds": sum(1 for v in sm_min if v >= 25) >= 6,
        "compact_minus_shuffled_ctrl_gte_20_seeds": sum(1 for d in d_sm if d >= 20) >= 6,
        "wilcoxon_onesided_p_vs_shuffled": p_sm <= 0.015625,
        "t_min_over_t_full_retention_gte_0_95_seeds": sum(1 for r in sm_ret if r >= 0.95) == 7,
    }
    h3c = {
        "verdict": "SUPPORTED" if all(h3c_checks.values()) else "NOT_SUPPORTED",
        "checks": h3c_checks,
        "metrics": {
            "indep_simp_checked": indep_stats["e3c_simp_checked"],
            "indep_simp_failures": indep_stats["e3c_simp_failures"],
            "corpus_sizes": [e3c_map[str(s)]["corpus_size"] for s in seeds],
            "t_min_simplified": sm_min,
            "t_full_simplified": sm_full,
            "shuffled_ctrl_simplified": sm_shuf,
            "retention_min_over_full": sm_ret,
            "diff_vs_shuffled": d_sm,
            "median_diff_vs_shuffled": statistics.median(d_sm),
            "wilcoxon_p_vs_shuffled": p_sm,
        },
    }

    verdicts = {
        "H1a": h1a, "H1b": h1b, "H1c": h1c,
        "H2a": h2a, "H2b": h2b, "H2c": h2c,
        "H3a": h3a, "H3b": h3b, "H3c": h3c,
    }
    counts = {
        "SUPPORTED": sum(1 for v in verdicts.values() if v["verdict"] == "SUPPORTED"),
        "NOT_SUPPORTED": sum(1 for v in verdicts.values() if v["verdict"] == "NOT_SUPPORTED"),
        "UNINFORMATIVE": sum(1 for v in verdicts.values() if v["verdict"] == "UNINFORMATIVE"),
        "total": len(verdicts),
    }
    return verdicts, counts


def run_independent_audit(e1_data, e2_data, e3_data):
    """Run 100% standalone formal verification via indep_verify.py."""
    e1_neg_ok = indep_ipc_negative_control()
    e2_neg_ok = indep_db_negative_control()

    # 1. Verify 100% of extracted IPC lemmas
    e1_ok = 0
    e1_fail = 0
    e1_fail_samples = []
    for arm, lst in e1_data["arms"].items():
        for rec in lst:
            ok_c, fails = verify_ipc_lemma_library(rec["extracted_lemmas"], max_nodes=128)
            e1_ok += ok_c
            e1_fail += len(fails)
            for fl in fails[:3]:
                e1_fail_samples.append((arm, rec["seed"], fl))

    # 2. Verify 100% of extracted SK combinator DAGs & keep db_map for E3
    e2_nodes_ok = 0
    e2_fail = 0
    e2_fail_samples = []
    e2_db_maps = {}  # (arm, seed) -> db_map
    for arm, lst in e2_data["arms"].items():
        for rec in lst:
            db_map, fails = verify_sk_dag_nodes(rec["extracted_dag"], max_steps=8000)
            e2_nodes_ok += max(0, len(db_map) - 2)
            e2_fail += len(fails)
            for fl in fails[:3]:
                e2_fail_samples.append((arm, rec["seed"], fl))
            e2_db_maps[(arm, rec["seed"])] = db_map

    # 3. Verify 100% of archived E3a T_min laws (and zero K/S atoms)
    e3a_ok = 0
    e3a_fail = 0
    e3a_prim_viol = 0
    e3a_fail_samples = []
    for arm, lst in e3_data["e3a"].items():
        for rec in lst:
            seed = rec["seed"]
            lemma_eids = rec["lemma_eids"]
            db_map = e2_db_maps[(arm, seed)]
            if any(eid not in db_map for eid in lemma_eids):
                e3a_fail += len(rec["t_min_laws"])
                e3a_fail_samples.append((arm, seed, "missing_lemma_in_verified_dag", None))
                continue
            lemma_db = [db_map[eid] for eid in lemma_eids]
            for lw in rec["t_min_laws"]:
                if pat_has_primitive_ks(lw["lhs"], lemma_eids) or pat_has_primitive_ks(lw["rhs"], lemma_eids):
                    e3a_prim_viol += 1
                ok, rsn = verify_open_equiv_db(lw["lhs"], lw["rhs"], lemma_db, max_steps=8000)
                if ok:
                    e3a_ok += 1
                else:
                    e3a_fail += 1
                    if len(e3a_fail_samples) < 5:
                        e3a_fail_samples.append((arm, seed, rsn, lw.get("pretty_eval_only")))

    # 4. Verify 100% of archived E3c simplified expression pairs
    e3c_ok = 0
    e3c_fail = 0
    e3c_fail_samples = []
    e3a_comp_map = {r["seed"]: r for r in e3_data["e3a"]["SK_COMPACT_REL"]}
    for s_str, rec in e3_data["e3c"].items():
        seed = int(s_str)
        lemma_eids = e3a_comp_map[seed]["lemma_eids"]
        db_map = e2_db_maps[("SK_COMPACT_REL", seed)]
        lemma_db = [db_map[eid] for eid in lemma_eids]
        for pair in rec["simplified_pairs"]:
            if pat_has_primitive_ks(pair["orig"], lemma_eids) or pat_has_primitive_ks(pair["rewritten"], lemma_eids):
                e3c_fail += 1
                continue
            ok, rsn = verify_open_equiv_db(pair["orig"], pair["rewritten"], lemma_db, max_steps=10000)
            if ok:
                e3c_ok += 1
            else:
                e3c_fail += 1
                if len(e3c_fail_samples) < 5:
                    e3c_fail_samples.append((seed, rsn))

    return {
        "e1_neg_ctrl_ok": e1_neg_ok,
        "e1_lemmas_verified": e1_ok,
        "e1_lemma_failures": e1_fail,
        "e1_fail_samples": e1_fail_samples,
        "e2_neg_ctrl_ok": e2_neg_ok,
        "e2_dag_nodes_verified": e2_nodes_ok,
        "e2_dag_failures": e2_fail,
        "e2_fail_samples": e2_fail_samples,
        "e3a_laws_verified": e3a_ok,
        "e3a_law_failures": e3a_fail,
        "e3a_prim_ks_violations": e3a_prim_viol,
        "e3a_fail_samples": e3a_fail_samples,
        "e3c_simp_checked": e3c_ok,
        "e3c_simp_failures": e3c_fail,
        "e3c_fail_samples": e3c_fail_samples,
    }


def main():
    ap = argparse.ArgumentParser(description="Run FKC-035 suite.")
    ap.add_argument("out_dir", help="Output directory for e1/e2/e3/summary JSON files")
    ap.add_argument("--scale", type=float, default=1.0, help="Budget scale (1.0 = full confirmatory)")
    ap.add_argument("--package", default=None, help="Optional archive directory for run.zip + summary.json + SHA256SUMS")
    args = ap.parse_args()

    t_start = time.perf_counter()
    regs, reg_hashes = load_and_check_registry()
    reg_e1 = regs["E1_IPC_STACK_EXPANSION.json"]
    reg_e2 = regs["E2_UNTYPED_SK_EXPANSION.json"]
    reg_e3 = regs["E3_DXD_LAWS_AND_TRANSFER.json"]

    # Read-only integrity check of parent FKC-034 archive
    p34_path = REPO_ROOT / reg_e1["parent_archive_path_readonly"]
    p34_sha = sha256_file(p34_path)
    if p34_sha != reg_e1["parent_archive_sha256"]:
        raise RuntimeError(f"Parent FKC-034 archive mismatch: {p34_sha}")

    code_sha = {rel: sha256_file(REPO_ROOT / rel) for rel in CODE_FILES_TO_HASH}
    ginfo = git_info()

    print(f"[FKC-035] scale={args.scale} head={ginfo['head']} dirty={ginfo['code_or_registry_dirty']}")
    t_pan = time.perf_counter()
    sk_panels, sk_cat_meta = build_panels(reg_e2["limits"])
    ipc_panels = build_ipc_panels(sk_panels, max_nodes=int(reg_e1["stack_machine_config"]["max_type_nodes"]))
    pan_sec = round(time.perf_counter() - t_pan, 4)
    print(
        f"[FKC-035] Panels ready in {pan_sec}s: raw_sk_7={len(sk_panels['raw_sk_7'])}, "
        f"u_hard={len(sk_panels['u_hard'])}, raw_ipc_7={ipc_panels['meta']['raw_ipc_7_count']}, "
        f"ipc_bench_ns={ipc_panels['meta']['ipc_bench_ns_count']}"
    )

    seeds = list(reg_e1["seeds"])
    assert seeds == list(reg_e2["seeds"]) == list(reg_e3["seeds"])

    # ---------------- E1 ----------------
    t_e1 = time.perf_counter()
    e1_arms_out = {a["name"]: [] for a in reg_e1["arms"]}
    e1_actions_mem = {}  # (arm_name, seed) -> list of type tuples
    for arm_cfg in reg_e1["arms"]:
        aname = arm_cfg["name"]
        for s in seeds:
            rec, act_types = run_ipc_arm(arm_cfg, s, reg_e1["stack_machine_config"], ipc_panels, scale=args.scale)
            e1_arms_out[aname].append(rec)
            e1_actions_mem[(aname, s)] = act_types
        mgs = [r["final"]["mg_beyond_raw7"] for r in e1_arms_out[aname]]
        print(f"  [E1] {aname:22s} mg_b7={mgs}")
    e1_sec = round(time.perf_counter() - t_e1, 4)
    e1_data = {
        "study": "FKC-035-E1",
        "phase": "FKC-035",
        "scale": args.scale,
        "seeds": seeds,
        "ipc_panel_meta": ipc_panels["meta"],
        "arms": e1_arms_out,
        "wall_sec": e1_sec,
    }
    print(f"[FKC-035] E1 done in {e1_sec}s")

    # ---------------- E2 ----------------
    t_e2 = time.perf_counter()
    e2_arms_out = {a["name"]: [] for a in reg_e2["arms"]}
    e2_bundles_mem = {}  # (arm_name, seed) -> bundle dict
    for arm_cfg in reg_e2["arms"]:
        aname = arm_cfg["name"]
        for s in seeds:
            rec, bundle = run_sk_arm(
                arm_cfg, s, reg_e2["stack_machine_config"], reg_e2["limits"], sk_panels, scale=args.scale
            )
            e2_arms_out[aname].append(rec)
            e2_bundles_mem[(aname, s)] = bundle
        uhs = [r["final"]["u_hard"] for r in e2_arms_out[aname]]
        utp = [r["final"]["u_hard_untypable"] for r in e2_arms_out[aname]]
        print(f"  [E2] {aname:18s} u_hard={uhs} untyp={utp}")
    e2_sec = round(time.perf_counter() - t_e2, 4)
    e2_data = {
        "study": "FKC-035-E2",
        "phase": "FKC-035",
        "scale": args.scale,
        "seeds": seeds,
        "sk_panel_meta": {
            "u_core": len(sk_panels["u_core"]),
            "u_ext": len(sk_panels["u_ext"]),
            "raw_sk_7": len(sk_panels["raw_sk_7"]),
            "u_hard": len(sk_panels["u_hard"]),
            "u5_a3": len(sk_panels["u5_a3"]),
        },
        "arms": e2_arms_out,
        "wall_sec": e2_sec,
    }
    print(f"[FKC-035] E2 done in {e2_sec}s")

    # ---------------- E3 ----------------
    t_e3 = time.perf_counter()
    e3a_cfg = reg_e3["e3a_dxd_law_synthesis"]
    e3b_cfg = reg_e3["e3b_external_solver_transfer"]
    e3c_cfg = reg_e3["e3c_decoupled_simplification"]
    e3_limits = e3a_cfg["certification_budget"]

    e3a_out = {aname: [] for aname in e3a_cfg["source_arms"]}
    e3c_out = {}
    for aname in e3a_cfg["source_arms"]:
        for s in seeds:
            is_comp = aname == "SK_COMPACT_REL"
            summ, tf_pairs, tm_pairs, sh_pairs = synthesize_dxd_laws(
                e2_bundles_mem[(aname, s)],
                e3a_cfg,
                e3_limits,
                rng_seed=91000 + s,
                run_shuffled_ctrl=is_comp,
            )
            e3a_out[aname].append(summ)
            if is_comp:
                e3c_out[str(s)] = evaluate_decoupled_e3c(
                    summ["n_lemmas"],
                    tm_pairs,
                    tf_pairs,
                    sh_pairs,
                    e3c_cfg,
                    rng_seed=98000 + s,
                    scale=args.scale,
                )
        tms = [r["t_min_count"] for r in e3a_out[aname]]
        g2s = [r["t_min_ge2var_count"] for r in e3a_out[aname]]
        print(f"  [E3a] {aname:18s} t_min={tms} ge2var={g2s}")

    e3b_ipc_out = {}
    e3b_sk_out = {}
    for s in seeds:
        rseed = 95000 + s
        e3b_ipc_out[str(s)] = {
            "PRIMITIVE_ONLY": run_ipc_external_solver([TYPE_K, TYPE_S], rseed, e3b_cfg["ipc_solver"], ipc_panels, scale=args.scale),
            "WITH_LOW_REPROV_LEMMAS": run_ipc_external_solver(e1_actions_mem[("SELF_SUP_LOW_REPROV", s)], rseed, e3b_cfg["ipc_solver"], ipc_panels, scale=args.scale),
            "WITH_COMPACT_LEMMAS": run_ipc_external_solver(e1_actions_mem[("SELF_SUP_COMPACT_MG", s)], rseed, e3b_cfg["ipc_solver"], ipc_panels, scale=args.scale),
            "WITH_RAND_LEMMAS": run_ipc_external_solver(e1_actions_mem[("SELF_SUP_RAND_LEMMA", s)], rseed, e3b_cfg["ipc_solver"], ipc_panels, scale=args.scale),
        }
        e3b_sk_out[str(s)] = {
            "PRIMITIVE_ONLY": run_sk_external_solver(None, rseed, e3b_cfg["untyped_sk_solver"], reg_e2["limits"], sk_panels, scale=args.scale),
            "WITH_COMPACT_REL_LEMMAS": run_sk_external_solver(e2_bundles_mem[("SK_COMPACT_REL", s)], rseed, e3b_cfg["untyped_sk_solver"], reg_e2["limits"], sk_panels, scale=args.scale),
            "WITH_LOW_REPROV_LEMMAS": run_sk_external_solver(e2_bundles_mem[("SK_LOW_REPROV_REL", s)], rseed, e3b_cfg["untyped_sk_solver"], reg_e2["limits"], sk_panels, scale=args.scale),
            "WITH_RAND_LEMMAS": run_sk_external_solver(e2_bundles_mem[("SK_RAND_LEMMA", s)], rseed, e3b_cfg["untyped_sk_solver"], reg_e2["limits"], sk_panels, scale=args.scale),
        }
    e3_sec = round(time.perf_counter() - t_e3, 4)
    e3_data = {
        "study": "FKC-035-E3",
        "phase": "FKC-035",
        "scale": args.scale,
        "seeds": seeds,
        "e3a": e3a_out,
        "e3b": {"ipc": e3b_ipc_out, "sk": e3b_sk_out},
        "e3c": e3c_out,
        "wall_sec": e3_sec,
    }
    print(f"[FKC-035] E3 done in {e3_sec}s")

    # ---------------- Independent Audit & Verdicts ----------------
    t_aud = time.perf_counter()
    indep_stats = run_independent_audit(e1_data, e2_data, e3_data)
    aud_sec = round(time.perf_counter() - t_aud, 4)
    print(
        f"[FKC-035] Independent audit in {aud_sec}s: "
        f"E1_lemmas={indep_stats['e1_lemmas_verified']}(fail={indep_stats['e1_lemma_failures']}), "
        f"E2_dag={indep_stats['e2_dag_nodes_verified']}(fail={indep_stats['e2_dag_failures']}), "
        f"E3a_laws={indep_stats['e3a_laws_verified']}(fail={indep_stats['e3a_law_failures']}), "
        f"E3c_simp={indep_stats['e3c_simp_checked']}(fail={indep_stats['e3c_simp_failures']})"
    )

    verdicts, counts = eval_all_verdicts(e1_data, e2_data, e3_data, indep_stats)
    total_sec = round(time.perf_counter() - t_start, 4)

    summary = {
        "phase": "FKC-035",
        "title": "Autonomous Knowledge Expansion",
        "scale": args.scale,
        "compute_mode": "CPU_ONLY_ZERO_GRADIENT",
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "git": ginfo,
        "parent_fkc034_archive_sha256": p34_sha,
        "registration_sha256": reg_hashes,
        "code_sha256": code_sha,
        "clocks_sec": {
            "panels": pan_sec,
            "e1": e1_sec,
            "e2": e2_sec,
            "e3": e3_sec,
            "indep_audit": aud_sec,
            "total": total_sec,
        },
        "independent_audit": indep_stats,
        "verdict_counts": counts,
        "verdicts": verdicts,
    }

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn, obj in (
        ("e1.json", e1_data),
        ("e2.json", e2_data),
        ("e3.json", e3_data),
    ):
        (out_dir / fn).write_bytes(
            (dumps_strict_json(obj, separators=(",", ":")) + "\n").encode("utf-8")
        )
    summary_bytes = (dumps_strict_json(summary, indent=2) + "\n").encode("utf-8")
    (out_dir / "summary.json").write_bytes(summary_bytes)

    if args.package:
        pkg = pathlib.Path(args.package)
        pkg.mkdir(parents=True, exist_ok=True)
        zpath = pkg / "run.zip"
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for fn in ("e1.json", "e2.json", "e3.json"):
                zi = zipfile.ZipInfo(fn, date_time=(2026, 12, 8, 0, 0, 0))
                zi.compress_type = zipfile.ZIP_DEFLATED
                zf.writestr(zi, (out_dir / fn).read_bytes())
        spath = pkg / "summary.json"
        spath.write_bytes(summary_bytes)
        zh = sha256_file(zpath)
        sh = sha256_file(spath)
        (pkg / "SHA256SUMS").write_bytes(
            f"{zh}  run.zip\n{sh}  summary.json\n".encode("utf-8")
        )
        print(f"[FKC-035] Packaged {pkg}: run.zip={zh[:16]}... ({zpath.stat().st_size} B), summary.json={sh[:16]}...")

    print(f"[FKC-035] Verdicts ({total_sec}s): {counts['SUPPORTED']} SUPPORTED / {counts['NOT_SUPPORTED']} NOT_SUPPORTED")
    for hid in ("H1a", "H1b", "H1c", "H2a", "H2b", "H2c", "H3a", "H3b", "H3c"):
        print(f"  {hid}: {verdicts[hid]['verdict']}")


if __name__ == "__main__":
    main()
