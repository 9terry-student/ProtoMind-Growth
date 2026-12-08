"""Minimal pure {S, K} combinatory logic engine with exact allocation accounting
and representation-invariant beta-eta canonicalization.

PROVENANCE: HUMAN_SPECIFIED_PRIOR — ONLY the two combinators K and S,
their rewrite rules (K x y -> x, S x y z -> x z (y z)), binary application,
normal-order demand-driven symbolic reduction, and canonical beta-eta equivalence.
Zero domain concepts, target combinators, or task datasets exist in this module.
"""


def _contains_var(expr, var):
    if isinstance(expr, int):
        return expr == var
    if isinstance(expr, tuple):
        tag = expr[0]
        if tag == "D":
            return False
        if tag == "L":
            return _contains_var(expr[2], var)
        return _contains_var(expr[0], var) or _contains_var(expr[1], var)
    return False


_ABORT = object()


def _check_tree_bound(expr, limit):
    """Iterative unmemoized tree-node count bound.

    Prevents exponential hash/equality/JSON hangs when normal-order sharing
    creates a small Python tuple DAG whose unfolded tree has 2^d nodes.
    """
    stack = [expr]
    cnt = 0
    while stack:
        cur = stack.pop()
        cnt += 1
        if cnt > limit:
            return False
        if isinstance(cur, tuple):
            tag = cur[0]
            if tag == "D":
                continue
            if tag == "L":
                stack.append(cur[2])
            else:
                stack.append(cur[0])
                stack.append(cur[1])
    return True


def _shift_vars(expr, delta, counter, limit):
    """Shift all de Bruijn level ints in a closed canonical body by +delta."""
    if counter[0] >= limit:
        return _ABORT
    if isinstance(expr, int):
        return expr + delta
    if isinstance(expr, tuple):
        tag = expr[0]
        if tag == "L":
            counter[0] += 1
            sub = _shift_vars(expr[2], delta, counter, limit)
            return _ABORT if sub is _ABORT else ("L", expr[1], sub)
        counter[0] += 1
        l = _shift_vars(expr[0], delta, counter, limit)
        if l is _ABORT:
            return _ABORT
        r = _shift_vars(expr[1], delta, counter, limit)
        if r is _ABORT:
            return _ABORT
        return (l, r)
    return expr


def _decrement_above(expr, threshold):
    """Shift de Bruijn levels strictly above threshold down by 1 after eta-contraction."""
    if isinstance(expr, int):
        return expr - 1 if expr > threshold else expr
    if isinstance(expr, tuple):
        tag = expr[0]
        if tag == "D":
            return expr
        if tag == "L":
            sub = _decrement_above(expr[2], threshold)
            return expr if sub is expr[2] else ("L", expr[1], sub)
        l = _decrement_above(expr[0], threshold)
        r = _decrement_above(expr[1], threshold)
        return expr if (l is expr[0] and r is expr[1]) else (l, r)
    return expr


def eta_contract(arity, body, base_level=0):
    """Right-side eta contraction on de Bruijn level variables, preserving nested L levels."""
    while arity > 0 and isinstance(body, tuple) and body[0] not in ("D", "L"):
        last_var = base_level + arity - 1
        if body[1] == last_var and not _contains_var(body[0], last_var):
            body = _decrement_above(body[0], last_var)
            arity -= 1
        else:
            break
    return arity, body


def eval_demand(
    term,
    rules=None,
    canon_rules=None,
    max_steps=400,
    max_allocs=1200,
    max_arity=6,
    max_canon_depth=4,
    base_level=0,
):
    """Demand-driven normal-order reduction + beta-eta canonicalization.

    Parameters
    ----------
    term : "K" | "S" | int | ("D", id) | (f, a)
    rules : list[(arity, body)] | None
        Compiled executable rewrite rules indexed by rule id.
    canon_rules : list[(arity, canon_body)] | None
        Precomputed canonical beta-eta forms for closed compiled rules (at base_level 0).

    Returns
    -------
    (ok, arity, raw_nf, canon_nf, steps, eval_allocs, canon_allocs)
        When ok is False (budget/arity/depth overflow), caller MUST treat as ABSTAIN
        and still charge eval_allocs + canon_allocs and steps!
    """
    steps = 0
    eval_allocs = 0
    visits = 0
    max_visits = max_allocs * 4

    def subst(expr, env):
        nonlocal eval_allocs, visits
        visits += 1
        if eval_allocs >= max_allocs or visits > max_visits:
            return _ABORT
        if isinstance(expr, int):
            return env[expr]
        if isinstance(expr, tuple) and expr[0] != "D":
            eval_allocs += 1
            l = subst(expr[0], env)
            if l is _ABORT:
                return _ABORT
            r = subst(expr[1], env)
            if r is _ABORT:
                return _ABORT
            return (l, r)
        return expr

    def whnf_step(t):
        nonlocal steps, eval_allocs, visits
        spine = []
        h = t
        while isinstance(h, tuple) and h[0] != "D":
            visits += 1
            if visits > max_visits:
                return _ABORT, False, 0
            spine.append(h[1])
            h = h[0]
        n = len(spine)
        if h == "K":
            if n >= 2:
                steps += 1
                res = spine[-1]
                for a in reversed(spine[:-2]):
                    eval_allocs += 1
                    if eval_allocs >= max_allocs:
                        return _ABORT, False, 0
                    res = (res, a)
                return res, True, 0
            return t, False, 2 - n
        if h == "S":
            if n >= 3:
                steps += 1
                x, y, z = spine[-1], spine[-2], spine[-3]
                eval_allocs += 3
                if eval_allocs >= max_allocs:
                    return _ABORT, False, 0
                res = ((x, z), (y, z))
                for a in reversed(spine[:-3]):
                    eval_allocs += 1
                    if eval_allocs >= max_allocs:
                        return _ABORT, False, 0
                    res = (res, a)
                return res, True, 0
            return t, False, 3 - n
        if rules is not None and isinstance(h, tuple) and h[0] == "D":
            r_arity, r_body = rules[h[1]]
            if n >= r_arity:
                steps += 1
                env = [spine[-1 - i] for i in range(r_arity)]
                res = subst(r_body, env)
                if res is _ABORT:
                    return _ABORT, False, 0
                for a in reversed(spine[:-r_arity]):
                    eval_allocs += 1
                    if eval_allocs >= max_allocs:
                        return _ABORT, False, 0
                    res = (res, a)
                return res, True, 0
            return t, False, r_arity - n
        return t, False, 0

    def norm_full(t):
        nonlocal eval_allocs, visits
        visits += 1
        if visits > max_visits:
            return None
        while True:
            if steps >= max_steps or eval_allocs >= max_allocs or visits > max_visits:
                return None
            t2, reduced, _ = whnf_step(t)
            if t2 is _ABORT:
                return None
            if not reduced:
                break
            t = t2
        if isinstance(t, tuple) and t[0] != "D":
            f2 = norm_full(t[0])
            if f2 is None:
                return None
            a2 = norm_full(t[1])
            if a2 is None:
                return None
            if f2 is t[0] and a2 is t[1]:
                return t
            eval_allocs += 1
            return (f2, a2)
        return t

    def head_of(t):
        nonlocal visits
        h = t
        while isinstance(h, tuple) and h[0] != "D":
            visits += 1
            if visits > max_visits:
                return _ABORT
            h = h[0]
        return h

    arity = 0
    cur = term
    while True:
        if steps >= max_steps or eval_allocs >= max_allocs or visits > max_visits:
            return (False, 0, None, None, steps, eval_allocs, 0)
        cur2, reduced, need = whnf_step(cur)
        if cur2 is _ABORT:
            return (False, 0, None, None, steps, eval_allocs, 0)
        if reduced:
            cur = cur2
            continue
        if need > 0:
            if arity >= max_arity:
                return (False, 0, None, None, steps, eval_allocs, 0)
            eval_allocs += 1
            cur = (cur, base_level + arity)
            arity += 1
            continue
        break

    raw_nf = norm_full(cur)
    if raw_nf is None or not _check_tree_bound(raw_nf, max_allocs):
        return (False, 0, None, None, steps, eval_allocs, 0)

    # Canonicalize any under-saturated combinator subterms to beta-eta de Bruijn level form
    # so LITERAL (unfolded S/K) and COMPILED (D_i) always get identical canon_nf and dl.
    canon_allocs = 0

    def canonicalize(expr, cur_level, cdepth):
        nonlocal canon_allocs, steps, visits
        visits += 1
        if visits > max_visits or eval_allocs + canon_allocs >= max_allocs:
            return None
        if isinstance(expr, int):
            return expr
        h = head_of(expr)
        if h is _ABORT:
            return None
        if isinstance(h, int):
            f_c = canonicalize(expr[0], cur_level, cdepth)
            if f_c is None:
                return None
            a_c = canonicalize(expr[1], cur_level, cdepth)
            if a_c is None:
                return None
            if f_c is expr[0] and a_c is expr[1]:
                return expr
            canon_allocs += 1
            return (f_c, a_c)
        # Under-saturated combinator subterm (head is K, S, or ("D", j))
        if cdepth <= 0:
            return None
        if expr == "K":
            canon_allocs += 1
            return ("L", 2, cur_level)
        if expr == "S":
            canon_allocs += 4
            return ("L", 3, ((cur_level, cur_level + 2), (cur_level + 1, cur_level + 2)))
        if canon_rules is not None and isinstance(expr, tuple) and expr[0] == "D":
            ca, cb = canon_rules[expr[1]]
            rem = max_allocs - (eval_allocs + canon_allocs)
            ctr = [0]
            shifted = _shift_vars(cb, cur_level, ctr, rem)
            canon_allocs += ctr[0] + 1
            if shifted is _ABORT or eval_allocs + canon_allocs >= max_allocs:
                return None
            return ("L", ca, shifted)
        rem_steps = max_steps - steps
        rem_allocs = max_allocs - (eval_allocs + canon_allocs)
        if rem_steps <= 0 or rem_allocs <= 0:
            return None
        ok, sub_a, _sub_raw, sub_c, sub_s, sub_ea, sub_ca = eval_demand(
            expr,
            rules=rules,
            canon_rules=canon_rules,
            max_steps=rem_steps,
            max_allocs=rem_allocs,
            max_arity=max_arity,
            max_canon_depth=cdepth - 1,
            base_level=cur_level,
        )
        steps += sub_s
        canon_allocs += sub_ea + sub_ca
        if not ok:
            return None
        canon_allocs += 1
        return ("L", sub_a, sub_c) if sub_a > 0 else sub_c

    c_body = canonicalize(raw_nf, base_level + arity, max_canon_depth)
    if c_body is None or not _check_tree_bound(c_body, max_allocs):
        return (False, 0, None, None, steps, eval_allocs, canon_allocs)

    c_arity, c_body = eta_contract(arity, c_body, base_level=base_level)
    r_arity, r_body = eta_contract(arity, raw_nf, base_level=base_level)
    return (True, c_arity, (r_arity, r_body), c_body, steps, eval_allocs, canon_allocs)


def canon_size(expr):
    """Exact representation-invariant AST size of a canonical beta-eta body."""
    if isinstance(expr, int):
        return 1
    if isinstance(expr, tuple):
        if expr[0] == "L":
            return expr[1] + canon_size(expr[2])
        return 1 + canon_size(expr[0]) + canon_size(expr[1])
    return 1


def description_length(arity, canon_body):
    return arity + canon_size(canon_body)


def is_proper_canon(expr):
    """True iff expr contains ONLY variable ints and binary applications (no residual L/S/K/D)."""
    if isinstance(expr, int):
        return True
    if isinstance(expr, tuple) and expr[0] not in ("L", "D"):
        return is_proper_canon(expr[0]) and is_proper_canon(expr[1])
    return False


def proper_leaves(expr):
    if isinstance(expr, int):
        return 1
    return proper_leaves(expr[0]) + proper_leaves(expr[1])


def used_vars(expr):
    if isinstance(expr, int):
        return 1 << expr
    return used_vars(expr[0]) | used_vars(expr[1])


def is_relevant_proper(arity, canon_body):
    """True iff proper combinator uses every variable x_0..x_{arity-1} at least once."""
    if arity <= 0 or not is_proper_canon(canon_body):
        return False
    return used_vars(canon_body) == (1 << arity) - 1


def expr_to_json(expr):
    if isinstance(expr, (int, str)):
        return expr
    if expr[0] == "L":
        return ["L", expr[1], expr_to_json(expr[2])]
    if expr[0] == "D":
        return ["D", expr[1]]
    return [expr_to_json(expr[0]), expr_to_json(expr[1])]


def expr_from_json(obj):
    if isinstance(obj, (int, str)):
        return obj
    if obj[0] == "L":
        return ("L", obj[1], expr_from_json(obj[2]))
    if obj[0] == "D":
        return ("D", obj[1])
    return (expr_from_json(obj[0]), expr_from_json(obj[1]))


def enumerate_proper_universe(max_arity, max_leaves, min_leaves=1, relevant_only=True):
    """Exhaustive unbiased mathematical catalog of eta-normal proper combinators."""
    cache = {}

    def gen(leaves, k):
        key = (leaves, k)
        if key in cache:
            return cache[key]
        if leaves == 1:
            out = list(range(k))
        else:
            out = []
            for l in range(1, leaves):
                r = leaves - l
                for lt in gen(l, k):
                    for rt in gen(r, k):
                        out.append((lt, rt))
        cache[key] = out
        return out

    univ = set()
    for k in range(1, max_arity + 1):
        full_mask = (1 << k) - 1
        for l in range(min_leaves, max_leaves + 1):
            for t in gen(l, k):
                if relevant_only and used_vars(t) != full_mask:
                    continue
                if isinstance(t, tuple) and t[1] == k - 1 and not _contains_var(t[0], k - 1):
                    continue
                univ.add((k, t))
    return univ


def enumerate_raw_sk_catalog(max_leaves=7, max_steps=400, max_allocs=1200, max_arity=6, max_canon_depth=4):
    """Exhaustive raw {S, K} tree enumeration up to max_leaves."""
    by_leaves = {1: ["K", "S"]}
    seen = {}
    trees_total = 0
    abstains = 0
    total_allocs = 0
    total_steps = 0
    per_level = []
    for x in ("K", "S"):
        trees_total += 1
        ok, ca, _r, cb, st, ea, cal = eval_demand(
            x, max_steps=max_steps, max_allocs=max_allocs,
            max_arity=max_arity, max_canon_depth=max_canon_depth,
        )
        total_steps += st
        total_allocs += ea + cal
        if ok:
            seen.setdefault((ca, cb), 1)
    per_level.append({
        "leaves": 1, "trees": 2, "distinct_total": len(seen),
        "abstains": abstains, "total_allocs": total_allocs,
    })
    for n in range(2, max_leaves + 1):
        cur = []
        lvl_trees = 0
        for l in range(1, n):
            r = n - l
            for lt in by_leaves[l]:
                for rt in by_leaves[r]:
                    t = (lt, rt)
                    cur.append(t)
                    lvl_trees += 1
                    trees_total += 1
                    ok, ca, _r, cb, st, ea, cal = eval_demand(
                        t, max_steps=max_steps, max_allocs=max_allocs,
                        max_arity=max_arity, max_canon_depth=max_canon_depth,
                    )
                    total_steps += st
                    total_allocs += ea + cal
                    if not ok:
                        abstains += 1
                    else:
                        key = (ca, cb)
                        if key not in seen:
                            seen[key] = n
        by_leaves[n] = cur
        per_level.append({
            "leaves": n, "trees": lvl_trees, "distinct_total": len(seen),
            "abstains": abstains, "total_allocs": total_allocs,
        })
    return seen, {
        "max_leaves": max_leaves,
        "trees_total": trees_total,
        "distinct_total": len(seen),
        "abstains": abstains,
        "total_steps": total_steps,
        "total_allocs": total_allocs,
        "per_level": per_level,
    }
