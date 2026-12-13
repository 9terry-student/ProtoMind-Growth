"""Standalone pure {S, K} combinatory logic engine for ProtoMindCore v1.0.0.

PROVENANCE: HUMAN_SPECIFIED_PRIOR — contains ONLY primitives K and S, binary
application, demand-driven normal-order lambda-beta-eta reduction, weak
combinatory reduction, canonical description length, intrinsic argument
relevance, and executable DAG dependency integrity checks.
Zero imports from any fkc* research phase; zero evaluator panels or targets.
"""

K_KEY = (2, 0)
S_KEY = (3, ((0, 2), (1, 2)))
I_KEY = (1, 0)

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

_ABORT = object()


def _check_tree_bound(expr, limit):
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
    """Demand-driven normal-order reduction + beta-eta canonicalization.

    Matches fkc031.sk_core.eval_demand canonical level-key representation and
    enforces eval_allocs + canon_allocs <= max_allocs strictly on every call.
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
                    if eval_allocs + 1 > max_allocs:
                        return "allocs", _ABORT
                    eval_allocs += 1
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
                    if eval_allocs + 1 > max_allocs:
                        return "allocs", _ABORT, False, 0
                    eval_allocs += 1
                    res = (res, a)
                return "ok", res, True, 0
            return "ok", t, False, 2 - n
        if h == "S":
            if n >= 3:
                if prim_steps + macro_steps >= max_steps:
                    return "steps", _ABORT, False, 0
                if eval_allocs + 3 > max_allocs:
                    return "allocs", _ABORT, False, 0
                prim_steps += 1
                eval_allocs += 3
                x, y, z = spine[-1], spine[-2], spine[-3]
                res = ((x, z), (y, z))
                for a in reversed(spine[:-3]):
                    if eval_allocs + 1 > max_allocs:
                        return "allocs", _ABORT, False, 0
                    eval_allocs += 1
                    res = (res, a)
                return "ok", res, True, 0
            return "ok", t, False, 3 - n
        if rules is not None and isinstance(h, tuple) and h[0] == "D":
            did = h[1]
            rule = rules[did]
            if rule is not None:
                r_arity, r_body = rule
                if n >= r_arity:
                    if prim_steps + macro_steps >= max_steps:
                        return "steps", _ABORT, False, 0
                    if did < 2:
                        prim_steps += 1
                    else:
                        macro_steps += 1
                    env = [spine[-1 - i] for i in range(r_arity)]
                    rsn, res = subst(r_body, env)
                    if res is _ABORT:
                        return rsn, _ABORT, False, 0
                    for a in reversed(spine[:-r_arity]):
                        if eval_allocs + 1 > max_allocs:
                            return "allocs", _ABORT, False, 0
                        eval_allocs += 1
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
                    if eval_allocs + 1 > max_allocs:
                        return "allocs", None
                    eval_allocs += 1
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
            if eval_allocs + 1 > max_allocs:
                return (False, "allocs", 0, None, None, prim_steps, macro_steps, eval_allocs, 0)
            eval_allocs += 1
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
                    if eval_allocs + canon_allocs + 1 > max_allocs:
                        return "allocs", None
                    canon_allocs += 1
                    res.append((f_c, a_c))
                continue
            visits_box[0] += 1
            if visits_box[0] > max_visits:
                return "visits", None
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
                if eval_allocs + canon_allocs + 1 > max_allocs:
                    return "allocs", None
                canon_allocs += 1
                res.append(("L", 2, cur_level))
                continue
            if expr == "S":
                if rem_ldepth < 1:
                    return "lambda_depth", None
                if eval_allocs + canon_allocs + 4 > max_allocs:
                    return "allocs", None
                canon_allocs += 4
                res.append(("L", 3, ((cur_level, cur_level + 2), (cur_level + 1, cur_level + 2))))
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
                if eval_allocs + canon_allocs + 1 > max_allocs:
                    return "allocs", None
                canon_allocs += 1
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


def is_intrinsic_relevant_tool(key):
    """Domain-free intrinsic filter: non-identity and all outer args 0..arity-1 occur."""
    if key == I_KEY:
        return False
    arity, body = key
    if arity <= 0:
        return False
    found = set()
    stack = [body]
    while stack:
        cur = stack.pop()
        if isinstance(cur, int):
            if 0 <= cur < arity:
                found.add(cur)
                if len(found) == arity:
                    return True
        elif isinstance(cur, tuple):
            if cur[0] == "L":
                stack.append(cur[2])
            elif cur[0] != "D":
                stack.append(cur[0])
                stack.append(cur[1])
    return len(found) == arity


def expr_to_json(expr):
    if isinstance(expr, tuple):
        if expr[0] == "L":
            return ["L", expr[1], expr_to_json(expr[2])]
        if expr[0] == "D":
            return ["D", expr[1]]
        return [expr_to_json(expr[0]), expr_to_json(expr[1])]
    return expr


def expr_from_json(obj):
    if isinstance(obj, list):
        if len(obj) == 3 and obj[0] == "L":
            return ("L", int(obj[1]), expr_from_json(obj[2]))
        if len(obj) == 2 and obj[0] == "D":
            return ("D", int(obj[1]))
        return (expr_from_json(obj[0]), expr_from_json(obj[1]))
    return obj


def key_to_json(key):
    return [int(key[0]), expr_to_json(key[1])]


def key_from_json(obj):
    return (int(obj[0]), expr_from_json(obj[1]))


def count_dangling_in_term(term, rules):
    if rules is None:
        return 0
    bad = 0
    stack = [term]
    while stack:
        cur = stack.pop()
        if isinstance(cur, tuple):
            tag = cur[0]
            if tag == "D":
                vid = cur[1]
                if vid < 2 or vid >= len(rules) or rules[vid] is None:
                    bad += 1
            elif tag == "L":
                stack.append(cur[2])
            else:
                stack.append(cur[0])
                stack.append(cur[1])
    return bad


def check_dag_integrity(id_pair, id_rules, target_ids):
    """Verify zero dangling ('D', v) rules, zero missing parents, and zero cycles."""
    errors = []
    n = len(id_pair)
    state = {}

    for root in target_ids:
        if root in (0, 1):
            continue
        if root < 0 or root >= n:
            errors.append(("out_of_range", root))
            continue
        if state.get(root) == 2:
            continue
        stack = [(root, 0)]
        while stack:
            u, phase = stack.pop()
            if u in (0, 1):
                continue
            if phase == 1:
                state[u] = 2
                continue
            st = state.get(u, 0)
            if st == 2:
                continue
            if st == 1:
                errors.append(("cycle", u))
                continue
            state[u] = 1
            stack.append((u, 1))
            pair = id_pair[u]
            if pair is None:
                errors.append(("missing_pair", u))
                continue
            lf, rg = pair
            if lf < 0 or lf >= n or rg < 0 or rg >= n:
                errors.append(("missing_parent", u))
                continue
            rule = id_rules[u]
            if rule is None:
                errors.append(("dangling_self_rule", u))
            else:
                if count_dangling_in_term(rule[1], id_rules) > 0:
                    errors.append(("dangling_rule_ref", u))
                # Also traverse rule dependencies for cycles
                rstack = [rule[1]]
                while rstack:
                    cur = rstack.pop()
                    if isinstance(cur, tuple):
                        if cur[0] == "D":
                            v = cur[1]
                            if v >= 2:
                                if state.get(v) == 1:
                                    errors.append(("rule_cycle", u, v))
                                elif state.get(v, 0) == 0:
                                    stack.append((v, 0))
                        elif cur[0] == "L":
                            rstack.append(cur[2])
                        else:
                            rstack.append(cur[0])
                            rstack.append(cur[1])
            for p in (lf, rg):
                if p >= 2:
                    if state.get(p) == 1:
                        errors.append(("parent_cycle", u, p))
                    elif state.get(p, 0) == 0:
                        stack.append((p, 0))
    return len(errors) == 0, errors


def weak_nf(term, max_steps=800, max_allocs=2400):
    """Pure {K, S} weak normal-order reduction (NO eta, NO under-lambda)."""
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
