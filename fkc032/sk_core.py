"""Pure {S, K} core for FKC-032 (reuses audited fkc031.sk_core reducer).

PROVENANCE:
- Re-exported reduction & canonicalization functions: HUMAN_SPECIFIED_PRIOR
  (primitives K, S, binary application, normal-order reduction, beta-eta equality).
- structural_flags, sig_code, verify_theorem_t2: EVALUATOR_ONLY (never exposed
  to any autonomous learner in E2 or E3; used only for E1 causal interventions
  and post-hoc D2/T2 diagnostics).
"""

import math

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

ALL_SIG_CODES = tuple(
    f"{d}{u}{r}{n}" for d in (0, 1) for u in (0, 1) for r in (0, 1) for n in (0, 1)
)


def structural_flags(arity, canon_body):
    """Intrinsic 4-axis structural flags (drops, dups, reorders, right_nested).

    canon_body encodes bound variables as de Bruijn levels: top-level bound
    variables are ALWAYS ints 0..arity-1, unshifted across nested ('L', k, sub).
    PROVENANCE: EVALUATOR_ONLY.
    """
    occ = [0] * arity
    first_order = []
    seen_v = set()
    right_nest = False
    stack = [canon_body]
    while stack:
        cur = stack.pop()
        if isinstance(cur, int):
            if 0 <= cur < arity:
                occ[cur] += 1
                if cur not in seen_v:
                    seen_v.add(cur)
                    first_order.append(cur)
        elif isinstance(cur, tuple):
            tag = cur[0]
            if tag == "L":
                stack.append(cur[2])
            elif tag != "D":
                if isinstance(cur[1], tuple):
                    right_nest = True
                stack.append(cur[1])
                stack.append(cur[0])
    drops = any(c == 0 for c in occ)
    dups = any(c >= 2 for c in occ)
    reorders = any(first_order[i] > first_order[i + 1] for i in range(len(first_order) - 1))
    return (drops, dups, reorders, right_nest)


def sig_code(flags):
    """4-bit string '<drop><dup><reord><rnest>'."""
    return f"{int(flags[0])}{int(flags[1])}{int(flags[2])}{int(flags[3])}"


def sig_distribution(keys):
    """Exact 16-cell count dict + active classes + Shannon entropy (bits)."""
    counts = {c: 0 for c in ALL_SIG_CODES}
    for arity, body in keys:
        counts[sig_code(structural_flags(arity, body))] += 1
    return summarize_sig_counts(counts)


def summarize_sig_counts(counts):
    full = {c: int(counts.get(c, 0)) for c in ALL_SIG_CODES}
    total = sum(full.values())
    active = sum(1 for v in full.values() if v > 0)
    ent = 0.0
    if total > 0:
        for v in full.values():
            if v > 0:
                p = v / total
                ent -= p * math.log2(p)
    return {
        "total": total,
        "active_classes": active,
        "entropy_bits": round(ent, 6),
        "counts": full,
    }


def verify_theorem_t2(panels):
    """Verify Curry-Feys basis classification & pigeonhole non-duplication invariant."""
    basis_terms = {
        "I": ((1, 0), (False, False, False, False)),
        "K": ((2, 0), (True, False, False, False)),
        "B": ((3, (0, (1, 2))), (False, False, False, True)),
        "C": ((3, ((0, 2), 1)), (False, False, True, False)),
        "W": ((2, ((0, 1), 1)), (False, True, False, False)),
        "S": ((3, ((0, 2), (1, 2))), (False, True, True, True)),
    }
    basis_report = {}
    basis_violations = 0
    for name, ((ar, body), exp) in basis_terms.items():
        got = structural_flags(ar, body)
        ok = got == exp
        if not ok:
            basis_violations += 1
        basis_report[name] = {"flags": list(got), "code": sig_code(got), "expected": list(exp), "ok": ok}

    u5_non_dup = 0
    u5_pigeonhole_violations = 0
    for ar, body in panels["u5_a4"]:
        d, u, _r, _n = structural_flags(ar, body)
        if not u:
            u5_non_dup += 1
        if (not d) and proper_leaves(body) > ar and (not u):
            u5_pigeonhole_violations += 1

    tables = {
        "raw_sk_7": sig_distribution(panels["raw_sk_7"]),
        "u_ext": sig_distribution(panels["u_ext"]),
        "u_hard": sig_distribution(panels["u_hard"]),
        "u5_a4": sig_distribution(panels["u5_a4"]),
    }
    return {
        "basis_classification": basis_report,
        "basis_violations": basis_violations,
        "u5_a4_total": len(panels["u5_a4"]),
        "u5_a4_non_dup_count": u5_non_dup,
        "u5_a4_pigeonhole_violations": u5_pigeonhole_violations,
        "u_hard_complements": {
            "non_drop": len(panels["u_hard_non_drop"]),
            "non_dup": len(panels["u_hard_non_dup"]),
            "non_reord": len(panels["u_hard_non_reord"]),
            "non_rnest": len(panels["u_hard_non_rnest"]),
        },
        "signature_tables": tables,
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
    "verify_theorem_t2",
]
