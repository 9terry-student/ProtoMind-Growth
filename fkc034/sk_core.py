"""Pure {S, K} core for FKC-034 (reuses audited fkc031.sk_core & fkc032.sk_core).

PROVENANCE:
- Re-exported reduction & canonicalization functions, extract_comp_deps,
  count_dangling_in_term, weak_nf: HUMAN_SPECIFIED_PRIOR (pure {K, S},
  binary application, normal-order beta-eta and weak reduction).
- build_panels, structural_flags, sig_code, CLASSIC_20_DEFS, classic_20_map:
  EVALUATOR_ONLY (never exposed to any autonomous learner or theory builder).
"""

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

DEFAULT_LIMITS = {
    "max_steps": 400,
    "max_allocs": 1200,
    "max_visits": 4800,
    "max_arity": 6,
    "max_lambda_depth": 12,
    "max_canon_tree": 1200,
}

WEAK_NF_LIMITS = {
    "max_steps": 800,
    "max_allocs": 2400,
}


def extract_comp_deps(expr):
    """Sorted tuple of distinct derived rule IDs v >= 2 referenced via ('D', v) in expr."""
    deps = set()
    stack = [expr]
    while stack:
        cur = stack.pop()
        if isinstance(cur, tuple):
            tag = cur[0]
            if tag == "D":
                vid = cur[1]
                if vid >= 2:
                    deps.add(vid)
            elif tag == "L":
                stack.append(cur[2])
            else:
                stack.append(cur[0])
                stack.append(cur[1])
    return tuple(sorted(deps))


def count_dangling_in_term(term, rules):
    """Return count of ('D', v) atoms directly inside term whose rules[v] is None."""
    if rules is None:
        return 0
    bad = 0
    stack = [term]
    while stack:
        cur = stack.pop()
        if isinstance(cur, tuple):
            tag = cur[0]
            if tag == "D":
                if rules[cur[1]] is None:
                    bad += 1
            elif tag != "L":
                stack.append(cur[0])
                stack.append(cur[1])
    return bad


def weak_nf(term, max_steps=800, max_allocs=2400):
    """Pure {K, S} weak combinatory normal-order reduction (NO eta, NO under-lambda).

    Returns (True, nf) on exact weak normal form, or (False, reason) on budget cap.
    Free variables are ints; primitives are 'K' and 'S'; applications are 2-tuples.
    """
    steps = 0
    allocs = 0

    def whnf(t):
        nonlocal steps, allocs
        while True:
            spine = []
            h = t
            while isinstance(h, tuple):
                spine.append(h[1])
                h = h[0]
            n = len(spine)
            if h == "K" and n >= 2:
                if steps >= max_steps:
                    return None, "steps"
                steps += 1
                res = spine[-1]
                for a in reversed(spine[:-2]):
                    allocs += 1
                    if allocs > max_allocs:
                        return None, "allocs"
                    res = (res, a)
                t = res
                continue
            if h == "S" and n >= 3:
                if steps >= max_steps:
                    return None, "steps"
                if allocs + 3 > max_allocs:
                    return None, "allocs"
                steps += 1
                allocs += 3
                x, y, z = spine[-1], spine[-2], spine[-3]
                res = ((x, z), (y, z))
                for a in reversed(spine[:-3]):
                    allocs += 1
                    if allocs > max_allocs:
                        return None, "allocs"
                    res = (res, a)
                t = res
                continue
            return t, "ok"

    stack = [(0, term)]
    res = []
    while stack:
        mode, t = stack.pop()
        if mode == 0:
            t2, rsn = whnf(t)
            if t2 is None:
                return False, rsn
            if isinstance(t2, tuple):
                stack.append((1, t2))
                stack.append((0, t2[1]))
                stack.append((0, t2[0]))
            else:
                res.append(t2)
        else:
            r = res.pop()
            l = res.pop()
            if l is t[0] and r is t[1]:
                res.append(t)
            else:
                allocs += 1
                if allocs > max_allocs:
                    return False, "allocs"
                res.append((l, r))
    return True, res[0]


def build_panels(limits=None):
    """Build exact unbiased EVALUATOR_ONLY combinator universe panels."""
    lim = DEFAULT_LIMITS if limits is None else limits
    u_core = set(enumerate_proper_universe(max_arity=3, max_leaves=4, relevant_only=True))
    u_ext = set(enumerate_proper_universe(max_arity=4, max_leaves=4, relevant_only=True))
    u5_a3 = {
        k for k in enumerate_proper_universe(max_arity=3, max_leaves=5, relevant_only=True)
        if proper_leaves(k[1]) == 5
    }
    u5_a4 = {
        k for k in enumerate_proper_universe(max_arity=4, max_leaves=5, relevant_only=True)
        if proper_leaves(k[1]) == 5
    }
    u5_a4_dl_ge12 = {k for k in u5_a4 if description_length(k[0], k[1]) >= 12}
    cat = enumerate_raw_sk_catalog(max_leaves=7, **lim)
    raw_sk_7 = set(cat["keys"]) if isinstance(cat, dict) else set(cat[0])
    cat_meta = cat if isinstance(cat, dict) else {
        "distinct": len(raw_sk_7),
        "raw_meta": cat[1] if len(cat) > 1 else {},
    }
    u_hard = u_ext - raw_sk_7
    return {
        "u_core": u_core,
        "u_ext": u_ext,
        "u_hard": u_hard,
        "u5_a3": u5_a3,
        "u5_a4": u5_a4,
        "u5_a4_dl_ge12": u5_a4_dl_ge12,
        "raw_sk_7": raw_sk_7,
    }, cat_meta


# Read-only EVALUATOR_ONLY human-readable annotations for post-hoc law catalog.
CLASSIC_20_KEYS = {
    (2, 0): "K",
    (3, ((0, 2), (1, 2))): "S",
    (1, 0): "I",
    (2, 1): "KI",
    (1, (0, 0)): "M",
    (3, (0, (1, 2))): "B",
    (3, ((0, 2), 1)): "C",
    (2, ((0, 1), 1)): "W",
    (2, (1, 0)): "T",
    (3, (1, (0, 2))): "Q",
    (2, (0, (1, 1))): "L",
    (2, ((0, (0, 1)))): "c2",
    (2, (0, (0, (0, 1)))): "c3",
    (2, (0, (0, (0, (0, 1))))): "c4",
    (3, ((2, 0), 1)): "V",
    (3, ((2, 1), 0)): "F",
    (3, ((1, 2), 0)): "R",
    (4, (0, ((1, 2), 3))): "B1",
    (4, (((0, 1), 3), 2)): "C*",
    (3, ((0, 1), (0, 2))): "S_alt",
}


def has_var(expr, target_var):
    """True iff de Bruijn level target_var occurs in canonical body expr."""
    stack = [expr]
    while stack:
        cur = stack.pop()
        if isinstance(cur, int):
            if cur == target_var:
                return True
        elif isinstance(cur, tuple):
            tag = cur[0]
            if tag == "L":
                stack.append(cur[2])
            elif tag != "D":
                stack.append(cur[0])
                stack.append(cur[1])
    return False


__all__ = [
    "ALL_SIG_CODES",
    "CLASSIC_20_KEYS",
    "DEFAULT_LIMITS",
    "WEAK_NF_LIMITS",
    "build_panels",
    "canon_size",
    "count_dangling_in_term",
    "description_length",
    "enumerate_proper_universe",
    "enumerate_raw_sk_catalog",
    "eta_contract",
    "eval_demand",
    "expr_from_json",
    "expr_to_json",
    "extract_comp_deps",
    "has_var",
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
    "weak_nf",
]
