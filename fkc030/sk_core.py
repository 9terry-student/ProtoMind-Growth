"""Minimal pure {S, K} combinatory logic engine with exact allocation accounting,
representation-invariant semantic lambda-depth parity, and explicit abstain reasons.

PROVENANCE: HUMAN_SPECIFIED_PRIOR — ONLY the two combinators K and S,
their rewrite rules (K x y -> x, S x y z -> x z (y z)), binary application,
normal-order demand-driven symbolic reduction, and canonical beta-eta equivalence.
Zero domain concepts, target combinators, or task datasets exist in this module.
"""

_ABORT = object()


def lambda_depth(expr):
    """Exact maximum nesting depth of ('L', arity, body) in a canonical body."""
    best = 0
    stack = [(expr, 0)]
    while stack:
        cur, d = stack.pop()
        if isinstance(cur, tuple):
            tag = cur[0]
            if tag == "L":
                nd = d + 1
                if nd > best:
                    best = nd
                stack.append((cur[2], nd))
            elif tag != "D":
                stack.append((cur[1], d))
                stack.append((cur[0], d))
    return best


def _check_tree_bound(expr, limit):
    """Iterative unmemoized tree-node count bound (prevents exponential DAG hangs)."""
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


def tree_node_count(expr, limit=None):
    """Iterative tree node count (counts ('D', id) as 1 leaf). Returns None if > limit."""
    stack = [expr]
    cnt = 0
    while stack:
        cur = stack.pop()
        cnt += 1
        if limit is not None and cnt > limit:
            return None
        if isinstance(cur, tuple):
            tag = cur[0]
            if tag == "D":
                continue
            if tag == "L":
                stack.append(cur[2])
            else:
                stack.append(cur[0])
                stack.append(cur[1])
    return cnt


def _contains_var(expr, var):
    stack = [expr]
    seen = set()
    while stack:
        cur = stack.pop()
        if isinstance(cur, int):
            if cur == var:
                return True
        elif isinstance(cur, tuple):
            cid = id(cur)
            if cid in seen:
                continue
            seen.add(cid)
            tag = cur[0]
            if tag == "D":
                continue
            if tag == "L":
                stack.append(cur[2])
            else:
                stack.append(cur[1])
                stack.append(cur[0])
    return False


def _decrement_above(expr, threshold):
    """Shift de Bruijn levels strictly above threshold down by 1 after eta-contraction."""
    stack = [(0, expr)]
    res = []
    while stack:
        mode, cur = stack.pop()
        if mode == 0:
            if isinstance(cur, int):
                res.append(cur - 1 if cur > threshold else cur)
            elif isinstance(cur, tuple):
                tag = cur[0]
                if tag == "D":
                    res.append(cur)
                elif tag == "L":
                    stack.append((1, cur))
                    stack.append((0, cur[2]))
                else:
                    stack.append((2, cur))
                    stack.append((0, cur[1]))
                    stack.append((0, cur[0]))
            else:
                res.append(cur)
        elif mode == 1:
            sub = res.pop()
            res.append(cur if sub is cur[2] else ("L", cur[1], sub))
        else:
            r = res.pop()
            l = res.pop()
            res.append(cur if (l is cur[0] and r is cur[1]) else (l, r))
    return res[0]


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


def _shift_vars(expr, delta, alloc_ctr, alloc_lim, visits_box, max_visits):
    """Shift all de Bruijn level ints in a closed canonical body by +delta."""
    stack = [(0, expr)]
    res = []
    while stack:
        mode, cur = stack.pop()
        if mode == 0:
            visits_box[0] += 1
            if visits_box[0] > max_visits:
                return "visits", _ABORT
            if isinstance(cur, int):
                res.append(cur + delta)
            elif isinstance(cur, tuple):
                if alloc_ctr[0] >= alloc_lim:
                    return "allocs", _ABORT
                alloc_ctr[0] += 1
                if cur[0] == "L":
                    stack.append((1, cur[1]))
                    stack.append((0, cur[2]))
                else:
                    stack.append((2, None))
                    stack.append((0, cur[1]))
                    stack.append((0, cur[0]))
            else:
                res.append(cur)
        elif mode == 1:
            res.append(("L", cur, res.pop()))
        else:
            r = res.pop()
            l = res.pop()
            res.append((l, r))
    return "ok", res[0]


def eval_demand(
    term,
    rules=None,
    canon_rules=None,
    canon_ldepths=None,
    max_steps=400,
    max_allocs=1200,
    max_visits=4800,
    max_arity=6,
    max_lambda_depth=12,
    max_canon_tree=1200,
    base_level=0,
    need_raw=False,
    _visits_box=None,
):
    """Demand-driven normal-order reduction + beta-eta canonicalization with exact parity.

    Returns
    -------
    (ok, reason, c_arity, raw_pair, c_body, prim_steps, macro_steps, eval_allocs, canon_allocs)
        reason in {"ok", "steps", "allocs", "visits", "arity", "lambda_depth", "tree_bound"}.
        Caller MUST charge eval_allocs + canon_allocs and steps even when ok is False.
    """
    prim_steps = 0
    macro_steps = 0
    eval_allocs = 0
    visits_box = [0] if _visits_box is None else _visits_box

    def subst(expr, env):
        nonlocal eval_allocs
        stack = [(0, expr)]
        res = []
        while stack:
            mode, cur = stack.pop()
            if mode == 0:
                visits_box[0] += 1
                if visits_box[0] > max_visits:
                    return "visits", _ABORT
                if isinstance(cur, int):
                    res.append(env[cur])
                elif isinstance(cur, tuple) and cur[0] != "D":
                    eval_allocs += 1
                    if eval_allocs > max_allocs:
                        return "allocs", _ABORT
                    stack.append((1, None))
                    stack.append((0, cur[1]))
                    stack.append((0, cur[0]))
                else:
                    res.append(cur)
            else:
                r = res.pop()
                l = res.pop()
                res.append((l, r))
        return "ok", res[0]

    def whnf_step(t):
        nonlocal prim_steps, macro_steps, eval_allocs
        spine = []
        h = t
        while isinstance(h, tuple) and h[0] != "D":
            visits_box[0] += 1
            if visits_box[0] > max_visits:
                return "visits", _ABORT, False, 0
            spine.append(h[1])
            h = h[0]
        n = len(spine)
        if h == "K":
            if n >= 2:
                if prim_steps + macro_steps >= max_steps:
                    return "steps", _ABORT, False, 0
                prim_steps += 1
                res = spine[-1]
                for a in reversed(spine[:-2]):
                    eval_allocs += 1
                    if eval_allocs > max_allocs:
                        return "allocs", _ABORT, False, 0
                    res = (res, a)
                return "ok", res, True, 0
            return "ok", t, False, 2 - n
        if h == "S":
            if n >= 3:
                if prim_steps + macro_steps >= max_steps:
                    return "steps", _ABORT, False, 0
                prim_steps += 1
                x, y, z = spine[-1], spine[-2], spine[-3]
                eval_allocs += 3
                if eval_allocs > max_allocs:
                    return "allocs", _ABORT, False, 0
                res = ((x, z), (y, z))
                for a in reversed(spine[:-3]):
                    eval_allocs += 1
                    if eval_allocs > max_allocs:
                        return "allocs", _ABORT, False, 0
                    res = (res, a)
                return "ok", res, True, 0
            return "ok", t, False, 3 - n
        if rules is not None and isinstance(h, tuple) and h[0] == "D":
            r_arity, r_body = rules[h[1]]
            if n >= r_arity:
                if prim_steps + macro_steps >= max_steps:
                    return "steps", _ABORT, False, 0
                macro_steps += 1
                env = [spine[-1 - i] for i in range(r_arity)]
                rsn, res = subst(r_body, env)
                if res is _ABORT:
                    return rsn, _ABORT, False, 0
                for a in reversed(spine[:-r_arity]):
                    eval_allocs += 1
                    if eval_allocs > max_allocs:
                        return "allocs", _ABORT, False, 0
                    res = (res, a)
                return "ok", res, True, 0
            return "ok", t, False, r_arity - n
        return "ok", t, False, 0

    def norm_full(root):
        nonlocal eval_allocs
        stack = [(0, root)]
        res = []
        while stack:
            mode, t = stack.pop()
            if mode == 0:
                visits_box[0] += 1
                if visits_box[0] > max_visits:
                    return "visits", None
                while True:
                    if eval_allocs > max_allocs:
                        return "allocs", None
                    if visits_box[0] > max_visits:
                        return "visits", None
                    rsn, t2, reduced, _ = whnf_step(t)
                    if t2 is _ABORT:
                        return rsn, None
                    if not reduced:
                        break
                    t = t2
                if isinstance(t, tuple) and t[0] != "D":
                    stack.append((1, t))
                    stack.append((0, t[1]))
                    stack.append((0, t[0]))
                else:
                    res.append(t)
            else:
                a2 = res.pop()
                f2 = res.pop()
                if f2 is t[0] and a2 is t[1]:
                    res.append(t)
                else:
                    eval_allocs += 1
                    if eval_allocs > max_allocs:
                        return "allocs", None
                    res.append((f2, a2))
        return "ok", res[0]

    def head_of(t):
        h = t
        while isinstance(h, tuple) and h[0] != "D":
            visits_box[0] += 1
            if visits_box[0] > max_visits:
                return _ABORT
            h = h[0]
        return h

    arity = 0
    cur = term
    while True:
        if eval_allocs > max_allocs:
            return (False, "allocs", 0, None, None, prim_steps, macro_steps, eval_allocs, 0)
        if visits_box[0] > max_visits:
            return (False, "visits", 0, None, None, prim_steps, macro_steps, eval_allocs, 0)
        rsn, cur2, reduced, need = whnf_step(cur)
        if cur2 is _ABORT:
            return (False, rsn, 0, None, None, prim_steps, macro_steps, eval_allocs, 0)
        if reduced:
            cur = cur2
            continue
        if need > 0:
            if arity >= max_arity:
                return (False, "arity", 0, None, None, prim_steps, macro_steps, eval_allocs, 0)
            eval_allocs += 1
            if eval_allocs > max_allocs:
                return (False, "allocs", 0, None, None, prim_steps, macro_steps, eval_allocs, 0)
            cur = (cur, base_level + arity)
            arity += 1
            continue
        break

    rsn, raw_nf = norm_full(cur)
    if raw_nf is None:
        return (False, rsn, 0, None, None, prim_steps, macro_steps, eval_allocs, 0)

    canon_allocs = 0

    def canonicalize(root, cur_level, rem_ldepth):
        nonlocal canon_allocs, prim_steps, macro_steps
        stack = [(0, root)]
        res = []
        while stack:
            mode, expr = stack.pop()
            if mode == 1:
                a_c = res.pop()
                f_c = res.pop()
                if f_c is expr[0] and a_c is expr[1]:
                    res.append(expr)
                else:
                    canon_allocs += 1
                    if eval_allocs + canon_allocs > max_allocs:
                        return "allocs", None
                    res.append((f_c, a_c))
                continue
            visits_box[0] += 1
            if visits_box[0] > max_visits:
                return "visits", None
            if eval_allocs + canon_allocs > max_allocs:
                return "allocs", None
            if isinstance(expr, int):
                res.append(expr)
                continue
            h = head_of(expr)
            if h is _ABORT:
                return "visits", None
            if isinstance(h, int):
                stack.append((1, expr))
                stack.append((0, expr[1]))
                stack.append((0, expr[0]))
                continue
            if expr == "K":
                if rem_ldepth < 1:
                    return "lambda_depth", None
                canon_allocs += 1
                if eval_allocs + canon_allocs > max_allocs:
                    return "allocs", None
                res.append(("L", 2, cur_level))
                continue
            if expr == "S":
                if rem_ldepth < 1:
                    return "lambda_depth", None
                canon_allocs += 4
                if eval_allocs + canon_allocs > max_allocs:
                    return "allocs", None
                res.append(("L", 3, ((cur_level, cur_level + 2), (cur_level + 1, cur_level + 2))))
                continue
            if canon_rules is not None and isinstance(expr, tuple) and expr[0] == "D":
                did = expr[1]
                ca, cb = canon_rules[did]
                ld = canon_ldepths[did] if canon_ldepths is not None else lambda_depth(cb)
                wrap = 1 if ca > 0 else 0
                if wrap + ld > rem_ldepth:
                    return "lambda_depth", None
                rem_a = max_allocs - (eval_allocs + canon_allocs)
                ctr = [0]
                rsn_s, shifted = _shift_vars(cb, cur_level, ctr, rem_a, visits_box, max_visits)
                canon_allocs += ctr[0]
                if shifted is _ABORT:
                    return rsn_s, None
                canon_allocs += wrap
                if eval_allocs + canon_allocs > max_allocs:
                    return "allocs", None
                res.append(("L", ca, shifted) if ca > 0 else shifted)
                continue
            if rem_ldepth < 1:
                return "lambda_depth", None
            rem_steps = max_steps - (prim_steps + macro_steps)
            rem_allocs = max_allocs - (eval_allocs + canon_allocs)
            if rem_allocs <= 0:
                return "allocs", None
            ok_s, rsn_s, sub_a, _sub_raw, sub_c, sub_ps, sub_ms, sub_ea, sub_ca = eval_demand(
                expr,
                rules=rules,
                canon_rules=canon_rules,
                canon_ldepths=canon_ldepths,
                max_steps=rem_steps,
                max_allocs=rem_allocs,
                max_visits=max_visits,
                max_arity=max_arity,
                max_lambda_depth=rem_ldepth - 1,
                max_canon_tree=max_canon_tree,
                base_level=cur_level,
                need_raw=False,
                _visits_box=visits_box,
            )
            prim_steps += sub_ps
            macro_steps += sub_ms
            canon_allocs += sub_ea + sub_ca
            if not ok_s:
                return rsn_s, None
            if sub_a > 0:
                canon_allocs += 1
                if eval_allocs + canon_allocs > max_allocs:
                    return "allocs", None
                res.append(("L", sub_a, sub_c))
            else:
                res.append(sub_c)
        return "ok", res[0]

    rsn_c, c_body = canonicalize(raw_nf, base_level + arity, max_lambda_depth)
    if c_body is None:
        return (False, rsn_c, 0, None, None, prim_steps, macro_steps, eval_allocs, canon_allocs)
    if not _check_tree_bound(c_body, max_canon_tree):
        return (False, "tree_bound", 0, None, None, prim_steps, macro_steps, eval_allocs, canon_allocs)

    c_arity, c_body = eta_contract(arity, c_body, base_level=base_level)
    raw_pair = None
    if need_raw:
        if not _check_tree_bound(raw_nf, max_visits):
            return (False, "tree_bound", 0, None, None, prim_steps, macro_steps, eval_allocs, canon_allocs)
        raw_pair = eta_contract(arity, raw_nf, base_level=base_level)
    return (True, "ok", c_arity, raw_pair, c_body, prim_steps, macro_steps, eval_allocs, canon_allocs)


def canon_size(expr):
    """Exact representation-invariant AST size of a canonical beta-eta body."""
    total = 0
    stack = [expr]
    while stack:
        cur = stack.pop()
        if isinstance(cur, tuple):
            if cur[0] == "L":
                total += cur[1]
                stack.append(cur[2])
            else:
                total += 1
                stack.append(cur[1])
                stack.append(cur[0])
        else:
            total += 1
    return total


def description_length(arity, canon_body):
    return arity + canon_size(canon_body)


def is_proper_canon(expr):
    """True iff expr contains ONLY variable ints and binary applications (no residual L/S/K/D)."""
    stack = [expr]
    while stack:
        cur = stack.pop()
        if isinstance(cur, int):
            continue
        if isinstance(cur, tuple) and cur[0] not in ("L", "D"):
            stack.append(cur[1])
            stack.append(cur[0])
            continue
        return False
    return True


def proper_leaves(expr):
    cnt = 0
    stack = [expr]
    while stack:
        cur = stack.pop()
        if isinstance(cur, int):
            cnt += 1
        else:
            stack.append(cur[1])
            stack.append(cur[0])
    return cnt


def used_vars(expr):
    mask = 0
    stack = [expr]
    while stack:
        cur = stack.pop()
        if isinstance(cur, int):
            mask |= 1 << cur
        elif isinstance(cur, tuple):
            if cur[0] == "L":
                stack.append(cur[2])
            elif cur[0] != "D":
                stack.append(cur[1])
                stack.append(cur[0])
    return mask


def is_relevant_entry(arity, canon_body):
    """True iff every top-level argument x_0..x_{arity-1} appears in canon_body."""
    if arity <= 0:
        return True
    mask = (1 << arity) - 1
    return (used_vars(canon_body) & mask) == mask


def is_relevant_proper(arity, canon_body):
    if arity <= 0 or not is_proper_canon(canon_body):
        return False
    return used_vars(canon_body) == (1 << arity) - 1


def expr_to_json(expr):
    stack = [(0, expr)]
    res = []
    while stack:
        mode, cur = stack.pop()
        if mode == 0:
            if isinstance(cur, (int, str)):
                res.append(cur)
            elif cur[0] == "L":
                stack.append((1, cur[1]))
                stack.append((0, cur[2]))
            elif cur[0] == "D":
                res.append(["D", cur[1]])
            else:
                stack.append((2, None))
                stack.append((0, cur[1]))
                stack.append((0, cur[0]))
        elif mode == 1:
            res.append(["L", cur, res.pop()])
        else:
            r = res.pop()
            l = res.pop()
            res.append([l, r])
    return res[0]


def expr_from_json(obj):
    stack = [(0, obj)]
    res = []
    while stack:
        mode, cur = stack.pop()
        if mode == 0:
            if isinstance(cur, (int, str)):
                res.append(cur)
            elif cur[0] == "L":
                stack.append((1, cur[1]))
                stack.append((0, cur[2]))
            elif cur[0] == "D":
                res.append(("D", cur[1]))
            else:
                stack.append((2, None))
                stack.append((0, cur[1]))
                stack.append((0, cur[0]))
        elif mode == 1:
            res.append(("L", cur, res.pop()))
        else:
            r = res.pop()
            l = res.pop()
            res.append((l, r))
    return res[0]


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


def enumerate_raw_sk_catalog(max_leaves=7, **limits):
    """Exhaustive raw {S, K} tree enumeration up to max_leaves under exact limits."""
    by_leaves = {1: ["K", "S"]}
    seen = {}
    trees_total = 0
    abstains = 0
    abstain_reasons = {}
    total_allocs = 0
    total_steps = 0
    per_level = []
    for x in ("K", "S"):
        trees_total += 1
        ok, rsn, ca, _r, cb, ps, ms, ea, cal = eval_demand(x, **limits)
        total_steps += ps + ms
        total_allocs += ea + cal
        if ok:
            seen.setdefault((ca, cb), 1)
        else:
            abstains += 1
            abstain_reasons[rsn] = abstain_reasons.get(rsn, 0) + 1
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
                    ok, rsn, ca, _r, cb, ps, ms, ea, cal = eval_demand(t, **limits)
                    total_steps += ps + ms
                    total_allocs += ea + cal
                    if not ok:
                        abstains += 1
                        abstain_reasons[rsn] = abstain_reasons.get(rsn, 0) + 1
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
        "abstain_reasons": dict(sorted(abstain_reasons.items())),
        "total_steps": total_steps,
        "total_allocs": total_allocs,
        "per_level": per_level,
    }
