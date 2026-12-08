"""Pure {S, K} core for FKC-033 (reuses audited fkc031.sk_core & fkc032.sk_core).

PROVENANCE:
- Re-exported reduction & canonicalization functions: HUMAN_SPECIFIED_PRIOR
  (primitives K, S, binary application, normal-order reduction, beta-eta equality).
- structural_flags, sig_code, verify_theorem_t3_*: EVALUATOR_ONLY (never exposed
  to any autonomous learner; used solely for post-hoc D2/T3 diagnostics).
"""

from collections import Counter

from fkc031.sk_core import (
    canon_size,
    description_length,
    enumerate_proper_universe,
    enumerate_raw_sk_catalog,
    eta_contract,
    eval_demand,
    expr_from_json,
    expr_to_json,
    is_proper_canon,
    is_relevant_entry,
    is_relevant_proper,
    lambda_depth,
    proper_leaves,
    tree_node_count,
    used_vars,
)
from fkc032.sk_core import (
    ALL_SIG_CODES,
    sig_code,
    sig_distribution,
    structural_flags,
    summarize_sig_counts,
)


def verify_theorem_t3_panels(panels):
    """Verify exact proper-combinator DL identity dl = arity + 2*L - 1 and panel bounds.

    Theorem T3 (part 1): For every proper combinator (no nested lambda) with
    arity a >= 1 and L leaf occurrences, canon_size(body) == 2*L - 1, hence
    dl == a + 2*L - 1. Checks U_ext (all <= 11), U_hard (all <= 11), U5_a3,
    and U5_a4 (arity >= 3 -> dl >= 12).
    """
    formula_violations = 0
    u_ext_gt11 = 0
    u_hard_gt11 = 0
    u5_a4_a34_lt12 = 0

    def _hist(key_set):
        c = Counter()
        nonlocal formula_violations
        for a, cb in key_set:
            lv = proper_leaves(cb)
            dl = description_length(a, cb)
            if dl != a + 2 * lv - 1:
                formula_violations += 1
            c[dl] += 1
        return {str(k): c[k] for k in sorted(c)}

    h_u_ext = _hist(panels["u_ext"])
    h_u_hard = _hist(panels["u_hard"])
    h_u5_a3 = _hist(panels["u5_a3"])
    h_u5_a4 = _hist(panels["u5_a4"])

    for a, cb in panels["u_ext"]:
        if description_length(a, cb) > 11:
            u_ext_gt11 += 1
    for a, cb in panels["u_hard"]:
        if description_length(a, cb) > 11:
            u_hard_gt11 += 1
    for a, cb in panels["u5_a4"]:
        if a >= 3 and description_length(a, cb) < 12:
            u5_a4_a34_lt12 += 1

    return {
        "formula_violations": formula_violations,
        "u_ext_gt11_violations": u_ext_gt11,
        "u_hard_gt11_violations": u_hard_gt11,
        "u5_a4_arity_ge3_lt12_violations": u5_a4_a34_lt12,
        "rel_proper_ge6_min_dl_exact": 12,
        "rel_proper_ge8_min_dl_exact": 16,
        "u5_a4_dl_ge12_count": len(panels["u5_a4_dl_ge12"]),
        "dl_histograms": {
            "u_ext": h_u_ext,
            "u_hard": h_u_hard,
            "u5_a3": h_u5_a3,
            "u5_a4": h_u5_a4,
        },
    }


def verify_theorem_t3_runs(dl_compact_recs, label="BOUNDED_DL_COMPACT"):
    """Verify Theorem T3 parts 2 & 3 on executed dl_compact runs."""
    mono_viol = sum(r["final"]["dl_max_monotone_violations"] for r in dl_compact_recs)
    ret_viol = 0
    per_seed = []
    for r in dl_compact_recs:
        f = r["final"]
        mx = f["active_dl_max"]
        r6_ret = f["rel_proper_ge6_ret"]
        r6_adm = f["rel_proper_ge6_adm"]
        r6_gen = f["rel_proper_ge6_gen"]
        if mx is not None and mx <= 11 and r6_ret != 0:
            ret_viol += 1
        per_seed.append({
            "seed": r["seed"],
            "final_dl_max": mx,
            "final_dl_med": f["active_dl_med"],
            "monotone_violations": f["dl_max_monotone_violations"],
            "rel_proper_ge6_gen": r6_gen,
            "rel_proper_ge6_adm": r6_adm,
            "rel_proper_ge6_ret": r6_ret,
        })
    return {
        "arm": label,
        "total_monotone_violations": mono_viol,
        "retention_exclusion_violations": ret_viol,
        "per_seed": per_seed,
    }


__all__ = [
    "ALL_SIG_CODES",
    "canon_size",
    "description_length",
    "enumerate_proper_universe",
    "enumerate_raw_sk_catalog",
    "eta_contract",
    "eval_demand",
    "expr_from_json",
    "expr_to_json",
    "is_proper_canon",
    "is_relevant_entry",
    "is_relevant_proper",
    "lambda_depth",
    "proper_leaves",
    "sig_code",
    "sig_distribution",
    "structural_flags",
    "summarize_sig_counts",
    "tree_node_count",
    "used_vars",
    "verify_theorem_t3_panels",
    "verify_theorem_t3_runs",
]
