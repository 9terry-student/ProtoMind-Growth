"""Standalone 3-valued structural and semantic verifier for ProtoMindCore v1.0.0.

ISOLATION INVARIANT: imports ONLY Python stdlib (`enum`, `json`).
Zero imports from sk_engine.py, core.py, or any fkc* research phase.

Three-valued verification outcomes:
- PROVED: mathematically certified valid (via normal-form identity, weak NF
  identity, IPC(->) proof replay, or sound structural contextual rewrite trace).
- REFUTED: mathematically certified invalid (distinct normal forms, typing or
  occurs-check failure, dangling/cyclic DAG edge, or structural rewrite rule,
  path, nonlinear-variable, or unbound-variable violation).
- UNRESOLVED: resource cap (steps, depth, allocs, recursion) reached without
  normal form and without a structural proof trace. NEVER mapped to REFUTED.

Soundness congruence theorems (for first-order open terms without binders):
- Weak congruence (CL_w / lambda-beta): if l =_w r, then for every capture-free
  substitution sigma and every applicative context C[.], C[sigma(l)] =_w
  C[sigma(r)], even when C[sigma(l)] has no normal form.
- Extensional congruence (lambda-beta-eta): if l =_{beta-eta} r, then for every
  sigma and applicative context C[.], C[sigma(l)] =_{beta-eta} C[sigma(r)],
  even when C[sigma(l)] has no normal form.
"""

from enum import Enum
import json


class VerifyStatus(str, Enum):
    PROVED = "PROVED"
    REFUTED = "REFUTED"
    UNRESOLVED = "UNRESOLVED"


# ---------------------------------------------------------------------------
# Strict RFC 8259 JSON helpers
# ---------------------------------------------------------------------------

def _reject_constant(token):
    raise ValueError(f"Non-RFC-8259 JSON constant rejected: {token!r}")


def parse_strict_json(raw):
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8")
    return json.loads(raw, parse_constant=_reject_constant)


def dumps_strict_json(obj, **kwargs):
    kwargs["allow_nan"] = False
    return json.dumps(obj, **kwargs)


# ---------------------------------------------------------------------------
# Standalone IPC(->) Curry-Howard {K, S, MP} proof checker
# ---------------------------------------------------------------------------

IPC_K = (0, (1, 0))
IPC_S = ((0, (1, 2)), ((0, 1), (0, 2)))


def json_to_type(obj):
    if isinstance(obj, int):
        return obj
    if isinstance(obj, list) and len(obj) == 2:
        return (json_to_type(obj[0]), json_to_type(obj[1]))
    raise ValueError(f"Malformed type JSON: {obj!r}")


def _max_var(t):
    best = -1
    stack = [t]
    while stack:
        cur = stack.pop()
        if isinstance(cur, int):
            if cur > best:
                best = cur
        else:
            stack.append(cur[0])
            stack.append(cur[1])
    return best


def _shift_type(t, offset):
    if isinstance(t, int):
        return t + offset
    return (_shift_type(t[0], offset), _shift_type(t[1], offset))


def indep_norm_type(t):
    mapping = {}
    nxt = [0]

    def walk(node):
        if isinstance(node, int):
            v = mapping.get(node)
            if v is None:
                v = nxt[0]
                nxt[0] = v + 1
                mapping[node] = v
            return v
        return (walk(node[0]), walk(node[1]))

    return walk(t)


def indep_mp_apply(fn_type, arg_type, max_nodes=128):
    shift = _max_var(fn_type) + 1
    arg_s = _shift_type(arg_type, shift)
    ret_var = _max_var(arg_s) + 1
    subst = {}

    def resolve(x):
        while isinstance(x, int) and x in subst:
            x = subst[x]
        return x

    def occurs_in(var, expr):
        stack = [expr]
        while stack:
            cur = resolve(stack.pop())
            if isinstance(cur, int):
                if cur == var:
                    return True
            else:
                stack.append(cur[0])
                stack.append(cur[1])
        return False

    work = [(fn_type, (arg_s, ret_var))]
    while work:
        a, b = work.pop()
        a = resolve(a)
        b = resolve(b)
        if a == b:
            continue
        if isinstance(a, int):
            if occurs_in(a, b):
                return VerifyStatus.REFUTED, "occurs_check"
            subst[a] = b
        elif isinstance(b, int):
            if occurs_in(b, a):
                return VerifyStatus.REFUTED, "occurs_check"
            subst[b] = a
        else:
            work.append((a[1], b[1]))
            work.append((a[0], b[0]))

    nodes = [0]

    def build(node):
        cur = resolve(node)
        nodes[0] += 1
        if nodes[0] > max_nodes:
            raise OverflowError("type_node_limit")
        if isinstance(cur, int):
            return cur
        return (build(cur[0]), build(cur[1]))

    try:
        out = build(ret_var)
    except OverflowError:
        return VerifyStatus.UNRESOLVED, "type_node_limit"
    return VerifyStatus.PROVED, indep_norm_type(out)


def replay_ipc_rpn(tokens, lemma_env=None, max_nodes=128):
    stack = []
    for tok in tokens:
        if tok == "K":
            stack.append(IPC_K)
        elif tok == "S":
            stack.append(IPC_S)
        elif tok == "MP":
            if len(stack) < 2:
                return VerifyStatus.REFUTED, "stack_underflow"
            fn = stack.pop()
            arg = stack.pop()
            st, res = indep_mp_apply(fn, arg, max_nodes=max_nodes)
            if st != VerifyStatus.PROVED:
                return st, res
            stack.append(res)
        elif isinstance(tok, str) and tok.startswith("L") and lemma_env is not None:
            if tok not in lemma_env:
                return VerifyStatus.REFUTED, f"unknown_lemma:{tok}"
            stack.append(lemma_env[tok])
        else:
            return VerifyStatus.REFUTED, f"invalid_token:{tok!r}"
    if len(stack) != 1:
        return VerifyStatus.REFUTED, f"stack_leftover:{len(stack)}"
    return VerifyStatus.PROVED, indep_norm_type(stack[0])


def verify_ipc_lemma_library(lemmas, max_nodes=128):
    """Verify every lemma in an IPC(->) library via dag_actions and/or prim_rpn.

    Returns (proved_count, refuted_list, unresolved_list).
    """
    env = {}
    proved = 0
    refuted = []
    unresolved = []
    for idx, lem in enumerate(lemmas):
        label = lem.get("label", f"L{idx}")
        try:
            claimed = indep_norm_type(json_to_type(lem["type"]))
        except Exception as exc:
            refuted.append((label, "bad_type_json", str(exc)))
            continue
        dag_actions = lem.get("dag_actions")
        prim_rpn = lem.get("prim_rpn")
        if not dag_actions and not prim_rpn:
            refuted.append((label, "missing_proof", None))
            continue
        if dag_actions is not None:
            st_d, res_d = replay_ipc_rpn(dag_actions, lemma_env=env, max_nodes=max_nodes)
            if st_d == VerifyStatus.UNRESOLVED:
                unresolved.append((label, "dag_unresolved", res_d))
                continue
            if st_d != VerifyStatus.PROVED or res_d != claimed:
                refuted.append((label, "dag_mismatch", res_d))
                continue
        if prim_rpn is not None:
            st_p, res_p = replay_ipc_rpn(prim_rpn, lemma_env=None, max_nodes=max_nodes)
            if st_p == VerifyStatus.UNRESOLVED:
                unresolved.append((label, "prim_rpn_unresolved", res_p))
                continue
            if st_p != VerifyStatus.PROVED:
                refuted.append((label, "prim_rpn_invalid", res_p))
                continue
            if res_p != claimed:
                refuted.append((label, "prim_type_mismatch", (res_p, claimed)))
                continue
        env[label] = claimed
        proved += 1
    return proved, refuted, unresolved


# ---------------------------------------------------------------------------
# Standalone de Bruijn lambda-beta-eta normalizer (untyped {K, S})
# ---------------------------------------------------------------------------

DB_K = ("l", ("l", ("v", 1)))
DB_S = ("l", ("l", ("l", ("a", ("a", ("v", 2), ("v", 0)), ("a", ("v", 1), ("v", 0))))))
DB_M = ("l", ("a", ("v", 0), ("v", 0)))
DB_T = ("l", ("l", ("a", ("v", 0), ("v", 1))))
DB_OMEGA = ("a", DB_M, DB_M)


def db_is_closed(term, depth=0):
    stack = [(term, depth)]
    while stack:
        cur, d = stack.pop()
        tag = cur[0]
        if tag == "v":
            if cur[1] >= d:
                return False
        elif tag == "l":
            stack.append((cur[1], d + 1))
        elif tag == "a":
            stack.append((cur[1], d))
            stack.append((cur[2], d))
        else:
            return False
    return True


def _db_shift(term, delta, cutoff=0):
    tag = term[0]
    if tag == "v":
        idx = term[1]
        return ("v", idx + delta) if idx >= cutoff else term
    if tag == "l":
        return ("l", _db_shift(term[1], delta, cutoff + 1))
    return ("a", _db_shift(term[1], delta, cutoff), _db_shift(term[2], delta, cutoff))


def _db_subst(term, target, repl):
    tag = term[0]
    if tag == "v":
        return repl if term[1] == target else term
    if tag == "l":
        return ("l", _db_subst(term[1], target + 1, _db_shift(repl, 1, 0)))
    return ("a", _db_subst(term[1], target, repl), _db_subst(term[2], target, repl))


def _db_has_free(term, idx):
    stack = [(term, idx)]
    while stack:
        cur, k = stack.pop()
        tag = cur[0]
        if tag == "v":
            if cur[1] == k:
                return True
        elif tag == "l":
            stack.append((cur[1], k + 1))
        else:
            stack.append((cur[1], k))
            stack.append((cur[2], k))
    return False


def db_normalize(term, max_steps=6000, max_depth=96):
    """Independent normal-order beta-eta normalization on de Bruijn terms.

    Returns (VerifyStatus.PROVED, nf) or (VerifyStatus.UNRESOLVED, reason).
    """
    steps = [0]

    def whnf(e):
        while e[0] == "a":
            fn = whnf(e[1])
            if fn[0] == "l":
                steps[0] += 1
                if steps[0] > max_steps:
                    raise TimeoutError("db_steps")
                e = _db_shift(_db_subst(fn[1], 0, _db_shift(e[2], 1, 0)), -1, 0)
            else:
                return ("a", fn, e[2])
        return e

    def nf(e, depth=0):
        if depth > max_depth:
            raise TimeoutError("db_depth")
        e = whnf(e)
        tag = e[0]
        if tag == "l":
            body = nf(e[1], depth + 1)
            if body[0] == "a" and body[2] == ("v", 0) and not _db_has_free(body[1], 0):
                return _db_shift(body[1], -1, 0)
            return ("l", body)
        if tag == "a":
            return ("a", nf(e[1], depth + 1), nf(e[2], depth + 1))
        return e

    try:
        return VerifyStatus.PROVED, nf(term, 0)
    except TimeoutError as exc:
        return VerifyStatus.UNRESOLVED, str(exc)
    except RecursionError:
        return VerifyStatus.UNRESOLVED, "recursion_limit"


def db_to_level_key(db_term):
    arity = 0
    cur = db_term
    while cur[0] == "l":
        arity += 1
        cur = cur[1]

    def conv(node, depth):
        tag = node[0]
        if tag == "v":
            lvl = depth - 1 - node[1]
            if lvl < 0:
                raise ValueError(f"Unbound variable in closed term: idx={node[1]} depth={depth}")
            return lvl
        if tag == "l":
            k = 0
            inner = node
            while inner[0] == "l":
                k += 1
                inner = inner[1]
            return ["L", k, conv(inner, depth + k)]
        return [conv(node[1], depth), conv(node[2], depth)]

    return [arity, conv(cur, arity)]


def verify_sk_dag_nodes(dag_nodes, max_steps=8000):
    """Independently verify a {K, S} combinator DAG with cycle & dangling detection.

    dag_nodes: dict mapping str(eid) -> {'left': int, 'right': int, 'key': [arity, body]}
    Returns (verified_db_map, refuted_list, unresolved_list).
    """
    node_ids = sorted(int(k) for k in dag_nodes.keys())
    id_set = set(node_ids) | {0, 1}
    refuted = []
    unresolved = []

    # Topological ordering & explicit cycle/missing-parent detection
    state = {0: 2, 1: 2}
    order = []
    bad_ids = set()
    for nid in node_ids:
        if nid in (0, 1) or state.get(nid) == 2:
            continue
        stack = [(nid, 0)]
        while stack:
            u, phase = stack.pop()
            if u in (0, 1):
                continue
            if phase == 1:
                state[u] = 2
                order.append(u)
                continue
            st = state.get(u, 0)
            if st == 2:
                continue
            if st == 1:
                refuted.append((u, "dag_cycle", None))
                bad_ids.add(u)
                continue
            rec = dag_nodes.get(str(u))
            if rec is None or "left" not in rec or "right" not in rec or "key" not in rec:
                refuted.append((u, "malformed_node", None))
                bad_ids.add(u)
                state[u] = 2
                continue
            lf, rg = int(rec["left"]), int(rec["right"])
            if lf not in id_set or rg not in id_set:
                refuted.append((u, "missing_parent", (lf, rg)))
                bad_ids.add(u)
                state[u] = 2
                continue
            state[u] = 1
            stack.append((u, 1))
            for p in (rg, lf):
                if state.get(p) == 1:
                    refuted.append((u, "dag_cycle", p))
                    bad_ids.add(u)
                elif state.get(p, 0) == 0:
                    stack.append((p, 0))

    db_map = {0: DB_K, 1: DB_S}
    for eid in order:
        if eid in bad_ids:
            continue
        rec = dag_nodes[str(eid)]
        lf, rg = int(rec["left"]), int(rec["right"])
        if lf not in db_map or rg not in db_map:
            refuted.append((eid, "unverified_parent", (lf, rg)))
            continue
        st, nf = db_normalize(("a", db_map[lf], db_map[rg]), max_steps=max_steps)
        if st == VerifyStatus.UNRESOLVED:
            unresolved.append((eid, f"normalize_{nf}", None))
            continue
        if not db_is_closed(nf):
            refuted.append((eid, "not_closed", None))
            continue
        got_key = db_to_level_key(nf)
        if got_key != rec["key"]:
            refuted.append((eid, "canonical_key_mismatch", (got_key, rec["key"])))
            continue
        db_map[eid] = nf
    return db_map, refuted, unresolved


# ---------------------------------------------------------------------------
# Open first-order pattern utilities & 3-valued equivalence
# ---------------------------------------------------------------------------

def is_valid_pat(pat, n_tools):
    if isinstance(pat, bool):
        return False
    if isinstance(pat, int):
        return 0 <= pat < n_tools
    if isinstance(pat, list) and len(pat) == 2:
        if pat[0] == "V":
            return isinstance(pat[1], int) and not isinstance(pat[1], bool) and pat[1] >= 0
        return is_valid_pat(pat[0], n_tools) and is_valid_pat(pat[1], n_tools)
    return False


def pat_vars(pat):
    out = set()
    stack = [pat]
    while stack:
        cur = stack.pop()
        if isinstance(cur, list) and len(cur) == 2:
            if cur[0] == "V":
                out.add(cur[1])
            else:
                stack.append(cur[0])
                stack.append(cur[1])
    return out


def pat_has_primitive_ks(pat, lemma_eids):
    if isinstance(pat, bool):
        return True
    if isinstance(pat, int):
        if pat < 0 or pat >= len(lemma_eids):
            return True
        return lemma_eids[pat] < 2
    if isinstance(pat, list) and len(pat) == 2:
        if pat[0] == "V":
            return False
        return pat_has_primitive_ks(pat[0], lemma_eids) or pat_has_primitive_ks(pat[1], lemma_eids)
    return True


def _pat_to_db(pat, lemma_db):
    if isinstance(pat, int):
        return lemma_db[pat]
    if isinstance(pat, list) and len(pat) == 2 and pat[0] == "V":
        return ("v", int(pat[1]))
    return ("a", _pat_to_db(pat[0], lemma_db), _pat_to_db(pat[1], lemma_db))


def verify_open_equiv_db(lhs_pat, rhs_pat, lemma_db, max_steps=8000):
    """3-valued lambda-beta-eta equivalence check over closed lemma terms.

    Returns (VerifyStatus, reason). Timeouts return UNRESOLVED, never REFUTED.
    """
    n_tools = len(lemma_db)
    if not is_valid_pat(lhs_pat, n_tools) or not is_valid_pat(rhs_pat, n_tools):
        return VerifyStatus.REFUTED, "malformed_pattern"
    for term in lemma_db:
        if not db_is_closed(term):
            return VerifyStatus.REFUTED, "open_lemma_in_env"
    st1, n1 = db_normalize(_pat_to_db(lhs_pat, lemma_db), max_steps=max_steps)
    if st1 != VerifyStatus.PROVED:
        return VerifyStatus.UNRESOLVED, f"lhs_{n1}"
    st2, n2 = db_normalize(_pat_to_db(rhs_pat, lemma_db), max_steps=max_steps)
    if st2 != VerifyStatus.PROVED:
        return VerifyStatus.UNRESOLVED, f"rhs_{n2}"
    if n1 == n2:
        return VerifyStatus.PROVED, "nf_equal"
    return VerifyStatus.REFUTED, "nf_distinct"


# ---------------------------------------------------------------------------
# Standalone weak {K, S} normal-order reducer (for weak_beta vs extensional_eta)
# ---------------------------------------------------------------------------

def indep_weak_nf(term, max_steps=1200, max_allocs=4000):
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
                return VerifyStatus.UNRESOLVED, rsn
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
                    return VerifyStatus.UNRESOLVED, "allocs"
                res.append((l, r))
    return VerifyStatus.PROVED, res[0]


def classify_law_weak_vs_ext(lhs_pat, rhs_pat, lemma_sk, max_steps=1200, max_allocs=4000):
    def expand(p):
        if isinstance(p, int):
            return lemma_sk[p]
        if isinstance(p, list) and len(p) == 2 and p[0] == "V":
            return int(p[1])
        return (expand(p[0]), expand(p[1]))

    st1, n1 = indep_weak_nf(expand(lhs_pat), max_steps=max_steps, max_allocs=max_allocs)
    st2, n2 = indep_weak_nf(expand(rhs_pat), max_steps=max_steps, max_allocs=max_allocs)
    if st1 != VerifyStatus.PROVED or st2 != VerifyStatus.PROVED:
        return "weak_unresolved"
    return "weak_beta" if n1 == n2 else "extensional_beta_eta"


# ---------------------------------------------------------------------------
# Sound Structural Contextual Rewriting Verifier (valid even on diverging terms)
# ---------------------------------------------------------------------------

def _get_subterm(expr, path):
    cur = expr
    for bit in path:
        if bit not in (0, 1) or not isinstance(cur, list) or len(cur) != 2 or cur[0] == "V":
            return False, None
        cur = cur[bit]
    return True, cur


def _replace_subterm(expr, path, repl):
    if not path:
        return True, repl
    if not isinstance(expr, list) or len(expr) != 2 or expr[0] == "V":
        return False, None
    bit = path[0]
    if bit == 0:
        ok, nl = _replace_subterm(expr[0], path[1:], repl)
        return (True, [nl, expr[1]]) if ok else (False, None)
    if bit == 1:
        ok, nr = _replace_subterm(expr[1], path[1:], repl)
        return (True, [expr[0], nr]) if ok else (False, None)
    return False, None


def _subst_pat(pat, sigma):
    if isinstance(pat, int):
        return True, pat
    if isinstance(pat, list) and len(pat) == 2:
        if pat[0] == "V":
            key = str(pat[1])
            if key not in sigma:
                return False, None
            return True, sigma[key]
        ok_l, l = _subst_pat(pat[0], sigma)
        if not ok_l:
            return False, None
        ok_r, r = _subst_pat(pat[1], sigma)
        if not ok_r:
            return False, None
        return True, [l, r]
    return False, None


def _match_pat(pat, term, env):
    if isinstance(pat, int):
        return isinstance(term, int) and not isinstance(term, bool) and pat == term
    if isinstance(pat, list) and len(pat) == 2:
        if pat[0] == "V":
            key = str(pat[1])
            if key in env:
                # Non-linearity check: repeated variable must match identical subterm
                return env[key] == term
            env[key] = term
            return True
        if isinstance(term, list) and len(term) == 2 and term[0] != "V":
            return _match_pat(pat[0], term[0], env) and _match_pat(pat[1], term[1], env)
    return False


def verify_rewrite_trace(orig, rewritten, trace, verified_laws, n_tools):
    """Independently verify a contextual equational rewrite trace.

    verified_laws: list of dicts with {'lhs', 'rhs', 'status': 'PROVED', 'weak_class': ...}
    trace: list of steps {'law_idx': int, 'path': list[0|1], 'subst': {str(var): pat},
                          optional 'direction': 'fwd'|'bwd' (default 'fwd')}

    Returns (VerifyStatus, reason, detail).
    """
    if not is_valid_pat(orig, n_tools) or not is_valid_pat(rewritten, n_tools):
        return VerifyStatus.REFUTED, "malformed_endpoint", None
    if not isinstance(trace, list) or len(trace) == 0:
        if orig == rewritten:
            return VerifyStatus.PROVED, "proved_reflexive", {"steps": 0}
        return VerifyStatus.REFUTED, "empty_trace_distinct_terms", None

    cur = orig
    all_weak = True
    for si, step in enumerate(trace):
        if not isinstance(step, dict):
            return VerifyStatus.REFUTED, "malformed_step", {"step": si}
        lidx = step.get("law_idx")
        if not isinstance(lidx, int) or isinstance(lidx, bool) or lidx < 0 or lidx >= len(verified_laws):
            return VerifyStatus.REFUTED, "invalid_law_idx", {"step": si, "law_idx": lidx}
        law = verified_laws[lidx]
        if law.get("status") != VerifyStatus.PROVED.value and law.get("status") != VerifyStatus.PROVED:
            return VerifyStatus.REFUTED, "unverified_law", {"step": si, "law_idx": lidx}
        direction = step.get("direction", "fwd")
        if direction == "fwd":
            lhs, rhs = law["lhs"], law["rhs"]
        elif direction == "bwd":
            lhs, rhs = law["rhs"], law["lhs"]
        else:
            return VerifyStatus.REFUTED, "invalid_direction", {"step": si, "direction": direction}

        if not is_valid_pat(lhs, n_tools) or not is_valid_pat(rhs, n_tools):
            return VerifyStatus.REFUTED, "malformed_law_pattern", {"step": si, "law_idx": lidx}

        lvars = pat_vars(lhs)
        rvars = pat_vars(rhs)
        if not rvars.issubset(lvars):
            return VerifyStatus.REFUTED, "unbound_fresh_rhs_var", {
                "step": si,
                "extra": sorted(rvars - lvars),
            }

        path = step.get("path")
        if not isinstance(path, list) or any(b not in (0, 1) or isinstance(b, bool) for b in path):
            return VerifyStatus.REFUTED, "invalid_path", {"step": si, "path": path}

        sigma = step.get("subst")
        if not isinstance(sigma, dict):
            return VerifyStatus.REFUTED, "invalid_subst_map", {"step": si}
        expected_keys = {str(v) for v in lvars}
        if not expected_keys.issubset(sigma.keys()):
            return VerifyStatus.REFUTED, "missing_subst_var", {
                "step": si,
                "missing": sorted(expected_keys - set(sigma.keys())),
            }
        for k in expected_keys:
            if not is_valid_pat(sigma[k], n_tools):
                return VerifyStatus.REFUTED, "malformed_subst_term", {"step": si, "var": k}

        ok_sub, redex = _get_subterm(cur, path)
        if not ok_sub:
            return VerifyStatus.REFUTED, "path_out_of_bounds", {"step": si, "path": path}

        ok_inst_l, inst_lhs = _subst_pat(lhs, sigma)
        if not ok_inst_l or inst_lhs != redex:
            return VerifyStatus.REFUTED, "lhs_redex_mismatch", {"step": si, "path": path}

        # Double-check via structural pattern matching (enforces non-linearity)
        matched_env = {}
        if not _match_pat(lhs, redex, matched_env):
            return VerifyStatus.REFUTED, "nonlinear_match_failure", {"step": si, "path": path}
        for k in expected_keys:
            if matched_env.get(k) != sigma[k]:
                return VerifyStatus.REFUTED, "subst_env_conflict", {"step": si, "var": k}

        ok_inst_r, inst_rhs = _subst_pat(rhs, sigma)
        if not ok_inst_r:
            return VerifyStatus.REFUTED, "rhs_subst_failed", {"step": si}

        ok_rep, nxt = _replace_subterm(cur, path, inst_rhs)
        if not ok_rep:
            return VerifyStatus.REFUTED, "replace_failed", {"step": si, "path": path}

        wc = law.get("weak_class", "extensional_beta_eta")
        if wc not in ("weak", "weak_beta"):
            all_weak = False
        cur = nxt

    if cur != rewritten:
        return VerifyStatus.REFUTED, "final_term_mismatch", None

    tag = "proved_structural_weak" if all_weak else "proved_structural_beta_eta"
    return VerifyStatus.PROVED, tag, {"steps": len(trace)}


def infer_single_step_witness(orig, rewritten, verified_laws, n_tools):
    """Search all binary paths in `orig` for a verified single-step contextual witness."""
    def iter_paths(expr, prefix):
        yield prefix, expr
        if isinstance(expr, list) and len(expr) == 2 and expr[0] != "V":
            yield from iter_paths(expr[0], prefix + [0])
            yield from iter_paths(expr[1], prefix + [1])

    for path, sub in iter_paths(orig, []):
        for lidx, law in enumerate(verified_laws):
            if law.get("status") not in (VerifyStatus.PROVED.value, VerifyStatus.PROVED):
                continue
            env = {}
            if _match_pat(law["lhs"], sub, env):
                ok_r, inst_r = _subst_pat(law["rhs"], env)
                if not ok_r:
                    continue
                ok_rep, cand = _replace_subterm(orig, path, inst_r)
                if ok_rep and cand == rewritten:
                    step = {"law_idx": lidx, "path": path, "subst": env, "direction": "fwd"}
                    st, rsn, det = verify_rewrite_trace(orig, rewritten, [step], verified_laws, n_tools)
                    if st == VerifyStatus.PROVED:
                        return st, rsn, [step], det
    return VerifyStatus.UNRESOLVED, "no_single_step_witness_found", None, None


# ---------------------------------------------------------------------------
# Genuine Executable Adversarial & Divergence Control Battery (E1 H1a)
# ---------------------------------------------------------------------------

def run_control_battery():
    """Execute 8 negative controls (must REFUTE), 2 divergence boundary terms
    (must be NF-UNRESOLVED), and 2 diverging contextual rewrites (must be
    NF-UNRESOLVED AND PROVED_STRUCTURAL_WEAK).
    """
    neg = {}

    # 1. Genuine corrupted IPC lemma passed through verify_ipc_lemma_library
    bad_ipc_lib = [
        {"label": "L0", "type": [0, 1], "prim_rpn": ["K", "K", "S", "MP", "MP"]},
    ]
    p_cnt, p_ref, p_unr = verify_ipc_lemma_library(bad_ipc_lib)
    neg["corrupted_ipc_lemma_via_verify_ipc_lemma_library"] = (
        VerifyStatus.REFUTED.value if (p_cnt == 0 and len(p_ref) == 1 and len(p_unr) == 0) else "FAILED_TO_REFUTE"
    )

    # 2. Corrupted de Bruijn open law: (B x0 x1) != (B x1 x0)
    st_b, nf_b = db_normalize(("a", ("a", DB_S, ("a", DB_K, DB_S)), DB_K))
    st_bad_law, _ = verify_open_equiv_db([[0, ["V", 0]], ["V", 1]], [[0, ["V", 1]], ["V", 0]], [nf_b])
    neg["corrupted_db_open_law_non_equal_rhs"] = st_bad_law.value if st_b == VerifyStatus.PROVED else "SETUP_FAIL"

    # Build verified laws over tool env [0: M, 1: T, 2: K, 3: L3=lam x.xxx]
    db_l3 = ("l", ("a", ("a", ("v", 0), ("v", 0)), ("v", 0)))
    env_db = [DB_M, DB_T, DB_K, db_l3]
    st_mt, _ = verify_open_equiv_db([0, [1, ["V", 0]]], [0, ["V", 0]], env_db)
    st_tk, _ = verify_open_equiv_db([[1, ["V", 0]], [2, ["V", 1]]], [[2, ["V", 1]], ["V", 0]], env_db)
    # Valid nonlinear reflexive law: [0, ["V", 0]] -> [0, ["V", 0]] and [[2, ["V", 0]], ["V", 0]] -> ["V", 0]
    st_nl, _ = verify_open_equiv_db([[2, ["V", 0]], ["V", 0]], ["V", 0], env_db)
    assert st_mt == VerifyStatus.PROVED and st_tk == VerifyStatus.PROVED and st_nl == VerifyStatus.PROVED

    laws = [
        {"lhs": [0, [1, ["V", 0]]], "rhs": [0, ["V", 0]], "status": VerifyStatus.PROVED.value, "weak_class": "weak_beta"},
        {"lhs": [[1, ["V", 0]], [2, ["V", 1]]], "rhs": [[2, ["V", 1]], ["V", 0]], "status": VerifyStatus.PROVED.value, "weak_class": "weak_beta"},
        {"lhs": [[2, ["V", 0]], ["V", 0]], "rhs": ["V", 0], "status": VerifyStatus.PROVED.value, "weak_class": "weak_beta"},
        {"lhs": [0, ["V", 0]], "rhs": [1, ["V", 0]], "status": VerifyStatus.REFUTED.value, "weak_class": "weak_beta"},
        {"lhs": [0, ["V", 0]], "rhs": [0, ["V", 1]], "status": VerifyStatus.PROVED.value, "weak_class": "weak_beta"},
    ]

    # 3. Corrupted rewrite: wrong context path
    st3, _, _ = verify_rewrite_trace(
        [[0, [1, 3]], ["V", 0]], [[0, 3], ["V", 0]],
        [{"law_idx": 0, "path": [1], "subst": {"0": 3}}], laws, 4,
    )
    neg["corrupted_rewrite_wrong_context_path"] = st3.value

    # 4. Corrupted rewrite: nonlinear variable mismatch (K 0 1 cannot match K x0 x0)
    st4, _, _ = verify_rewrite_trace(
        [[2, 0], 1], 0,
        [{"law_idx": 2, "path": [], "subst": {"0": 0}}], laws, 4,
    )
    neg["corrupted_rewrite_nonlinear_var_mismatch"] = st4.value

    # 5. Corrupted rewrite: forged / unverified law id
    st5, _, _ = verify_rewrite_trace(
        [0, 3], [1, 3],
        [{"law_idx": 3, "path": [], "subst": {"0": 3}}], laws, 4,
    )
    neg["corrupted_rewrite_forged_unverified_law_id"] = st5.value

    # 6. Corrupted rewrite: wrong RHS replacement
    st6, _, _ = verify_rewrite_trace(
        [0, [1, 3]], [1, 3],
        [{"law_idx": 0, "path": [], "subst": {"0": 3}}], laws, 4,
    )
    neg["corrupted_rewrite_wrong_rhs_replacement"] = st6.value

    # 7. Corrupted rewrite: unbound fresh RHS variable
    st7, _, _ = verify_rewrite_trace(
        [0, 3], [0, 2],
        [{"law_idx": 4, "path": [], "subst": {"0": 3, "1": 2}}], laws, 4,
    )
    neg["corrupted_rewrite_unbound_fresh_rhs_var"] = st7.value

    # 8. Corrupted DAG: cyclic & dangling parent
    bad_dag = {
        "2": {"left": 3, "right": 0, "key": [1, 0]},
        "3": {"left": 2, "right": 1, "key": [1, 0]},
        "4": {"left": 99, "right": 0, "key": [1, 0]},
    }
    _, dag_ref, _ = verify_sk_dag_nodes(bad_dag, max_steps=1000)
    neg["corrupted_dag_dangling_or_cyclic_parent"] = (
        VerifyStatus.REFUTED.value if len(dag_ref) >= 2 else "FAILED_TO_REFUTE"
    )

    # Divergence boundary terms: must be UNRESOLVED under NF (never REFUTED or PROVED)
    div = {}
    st_om, _ = db_normalize(DB_OMEGA, max_steps=500)
    div["omega_self_application"] = st_om.value
    st_ml3, _ = db_normalize(("a", DB_M, db_l3), max_steps=500)
    div["m_applied_to_triple_self_applicator"] = st_ml3.value

    # Diverging contextual rewrites: NF=UNRESOLVED AND structural=PROVED (weak)
    div_rw = {}
    # Case A: (M (T (M M))) -> (M (M M)) via law 0: M (T x0) -> M x0
    orig_a = [0, [1, [0, 0]]]
    rew_a = [0, [0, 0]]
    nf_a, nf_a_rsn = verify_open_equiv_db(orig_a, rew_a, env_db, max_steps=500)
    sr_a, sr_a_rsn, _ = verify_rewrite_trace(
        orig_a, rew_a, [{"law_idx": 0, "path": [], "subst": {"0": [0, 0]}}], laws, 4,
    )
    div_rw["M_T_omega_to_M_omega"] = {
        "nf_status": nf_a.value,
        "nf_reason": nf_a_rsn,
        "structural_status": sr_a.value,
        "structural_reason": sr_a_rsn,
    }

    # Case B: ((T (M M)) (K x0)) -> ((K x0) (M M)) inside context applied to (M M)
    orig_b = [[[1, [0, 0]], [2, ["V", 0]]], [0, 0]]
    rew_b = [[[2, ["V", 0]], [0, 0]], [0, 0]]
    nf_b_st, nf_b_rsn = verify_open_equiv_db(orig_b, rew_b, env_db, max_steps=500)
    sr_b, sr_b_rsn, _ = verify_rewrite_trace(
        orig_b, rew_b,
        [{"law_idx": 1, "path": [0], "subst": {"0": [0, 0], "1": ["V", 0]}}], laws, 4,
    )
    div_rw["T_omega_Kx0_to_Kx0_omega"] = {
        "nf_status": nf_b_st.value,
        "nf_reason": nf_b_rsn,
        "structural_status": sr_b.value,
        "structural_reason": sr_b_rsn,
    }

    return {
        "negative_controls": neg,
        "divergence_boundary": div,
        "diverging_context_rewrites": div_rw,
    }
