"""Standalone independent formal verifier for FKC-035.

CRITICAL INVARIANT: ZERO imports from any fkc* module (Python stdlib only).
Provides:
  1. Exact strict RFC 8259 JSON parser (rejects NaN / Infinity / -Infinity).
  2. Exact one-sided Wilcoxon signed-rank test (complete 2^n enumeration).
  3. Standalone Hindley-Milner type unifier and {K, S, MP} stack proof checker
     (both flat primitive RPN and multi-generation lemma DAGs) + negative control.
  4. Standalone de Bruijn index lambda-beta-eta normalizer for untyped {K, S}
     combinator DAGs, strict derived x derived open equational laws, and held-out
     open expression simplification checks + negative control.
  5. Standalone weak {K, S} combinatory normal-order reducer (for weak vs
     extensional_eta law classification).
"""

import json

INDEP_TYPE_K = (0, (1, 0))
INDEP_TYPE_S = ((0, (1, 2)), ((0, 1), (0, 2)))

# de Bruijn lambda terms (0 = innermost bound variable):
#   ("v", idx) | ("l", body) | ("a", fn, arg)
DB_K = ("l", ("l", ("v", 1)))
DB_S = (
    "l",
    (
        "l",
        (
            "l",
            (
                "a",
                ("a", ("v", 2), ("v", 0)),
                ("a", ("v", 1), ("v", 0)),
            ),
        ),
    ),
)


# ---------------------------------------------------------------------------
# 1. Strict RFC 8259 JSON
# ---------------------------------------------------------------------------

def _reject_constant(token):
    raise ValueError(f"Non-RFC-8259 JSON constant rejected: {token!r}")


def parse_strict_json(raw):
    """Parse UTF-8 bytes or str rejecting bare NaN, Infinity, -Infinity."""
    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
    return json.loads(text, parse_constant=_reject_constant)


def dumps_strict_json(obj, **kwargs):
    """Serialize strictly under RFC 8259 (allow_nan=False enforced)."""
    kw = dict(kwargs)
    kw["allow_nan"] = False
    return json.dumps(obj, **kw)


# ---------------------------------------------------------------------------
# 2. Exact one-sided Wilcoxon signed-rank test (H1: median(diffs) > 0)
# ---------------------------------------------------------------------------

def wilcoxon_onesided_greater(diffs):
    """Exact permutation p-value for paired differences diffs (H1: diffs > 0).

    Uses Pratt/standard exclusion of exact zeros, average midranks for ties on
    |d_i|, and exact enumeration over all 2^m sign patterns (m <= 20).
    Returns (p_value, w_plus, n_nonzero). If all diffs == 0, returns (1.0, 0.0, 0).
    """
    nz = [float(d) for d in diffs if d != 0]
    m = len(nz)
    if m == 0:
        return 1.0, 0.0, 0
    if m > 20:
        raise ValueError(f"Exact enumeration limited to m <= 20, got {m}")
    # Compute average midranks of |d|
    indexed = sorted(enumerate(nz), key=lambda kv: abs(kv[1]))
    ranks = [0.0] * m
    i = 0
    while i < m:
        j = i
        ai = abs(indexed[i][1])
        while j + 1 < m and abs(indexed[j + 1][1]) == ai:
            j += 1
        avg_r = 0.5 * ((i + 1) + (j + 1))
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_r
        i = j + 1
    w_obs = sum(ranks[k] for k in range(m) if nz[k] > 0)
    # Use integer doubled ranks to avoid floating-point rounding ambiguity
    r2 = [int(round(r * 2.0)) for r in ranks]
    w2_obs = int(round(w_obs * 2.0))
    # Exact DP over subset sums of r2
    max_s = sum(r2)
    dp = [0] * (max_s + 1)
    dp[0] = 1
    for rv in r2:
        for s in range(max_s, rv - 1, -1):
            dp[s] += dp[s - rv]
    ge = sum(dp[s] for s in range(w2_obs, max_s + 1))
    return ge / float(1 << m), w_obs, m


# ---------------------------------------------------------------------------
# 3. Standalone Hindley-Milner {K, S, MP} stack proof verifier
# ---------------------------------------------------------------------------

def json_to_type(obj):
    if isinstance(obj, int):
        return obj
    if isinstance(obj, list) and len(obj) == 2:
        return (json_to_type(obj[0]), json_to_type(obj[1]))
    raise ValueError(f"Malformed type JSON: {obj!r}")


def _indep_max_var(t):
    best = -1
    st = [t]
    while st:
        cur = st.pop()
        if isinstance(cur, int):
            if cur > best:
                best = cur
        else:
            st.append(cur[0])
            st.append(cur[1])
    return best


def _indep_shift_type(t, offset):
    if isinstance(t, int):
        return t + offset
    return (_indep_shift_type(t[0], offset), _indep_shift_type(t[1], offset))


def indep_norm_type(t):
    mapping = {}
    def walk(node):
        if isinstance(node, int):
            val = mapping.get(node)
            if val is None:
                val = len(mapping)
                mapping[node] = val
            return val
        return (walk(node[0]), walk(node[1]))
    return walk(t)


def indep_mp_apply(fn_type, arg_type, max_nodes=128):
    """Independent first-order Robinson unification for Modus Ponens (fn_type @ arg_type)."""
    shift = _indep_max_var(fn_type) + 1
    arg_renamed = _indep_shift_type(arg_type, shift)
    ret_var = _indep_max_var(arg_renamed) + 1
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

    eqs = [(fn_type, (arg_renamed, ret_var))]
    while eqs:
        lhs, rhs = eqs.pop()
        lhs, rhs = resolve(lhs), resolve(rhs)
        if lhs == rhs:
            continue
        if isinstance(lhs, int):
            if occurs_in(lhs, rhs):
                return None
            subst[lhs] = rhs
        elif isinstance(rhs, int):
            if occurs_in(rhs, lhs):
                return None
            subst[rhs] = lhs
        else:
            eqs.append((lhs[0], rhs[0]))
            eqs.append((lhs[1], rhs[1]))

    seen_count = [0]
    ren = {}

    def build(node):
        node = resolve(node)
        seen_count[0] += 1
        if seen_count[0] > max_nodes:
            raise OverflowError("type_node_limit")
        if isinstance(node, int):
            v = ren.get(node)
            if v is None:
                v = len(ren)
                ren[node] = v
            return v
        return (build(node[0]), build(node[1]))

    try:
        return build(ret_var)
    except OverflowError:
        return None


def replay_ipc_rpn(tokens, lemma_env=None, max_nodes=128):
    """Replay a stack-machine action sequence ('K', 'S', 'MP', or 'L<idx>').

    Returns (True, normalized_type) if the sequence terminates cleanly with a
    single formula on the stack; otherwise (False, reason).
    """
    stack = []
    env = lemma_env or {}
    for step_idx, tok in enumerate(tokens):
        if tok == "K":
            stack.append(INDEP_TYPE_K)
        elif tok == "S":
            stack.append(INDEP_TYPE_S)
        elif tok == "MP":
            if len(stack) < 2:
                return False, f"underflow_at_{step_idx}"
            fn_t = stack.pop()
            arg_t = stack.pop()
            res = indep_mp_apply(fn_t, arg_t, max_nodes=max_nodes)
            if res is None:
                return False, f"unify_fail_at_{step_idx}"
            stack.append(res)
        elif isinstance(tok, str) and tok.startswith("L"):
            if tok not in env:
                return False, f"unknown_lemma_{tok}_at_{step_idx}"
            stack.append(env[tok])
        else:
            return False, f"invalid_token_{tok!r}_at_{step_idx}"
    if len(stack) != 1:
        return False, f"final_stack_len_{len(stack)}"
    return True, indep_norm_type(stack[0])


def verify_ipc_lemma_library(lemmas, max_nodes=128):
    """Verify an ordered list of extracted IPC lemmas independently.

    Each lemma dict has:
      - 'label': 'L0', 'L1', ...
      - 'type': nested JSON type
      - 'dag_actions': list referencing only 'K', 'S', 'MP', and strictly earlier 'L<j>'
      - optional 'prim_rpn': expanded primitive-only {'K', 'S', 'MP'} list
    Returns (ok_count, fail_list).
    """
    verified_env = {}
    fails = []
    ok_count = 0
    for idx, entry in enumerate(lemmas):
        label = entry["label"]
        expected = indep_norm_type(json_to_type(entry["type"]))
        ok_dag, got_dag = replay_ipc_rpn(entry["dag_actions"], verified_env, max_nodes=max_nodes)
        if not ok_dag or got_dag != expected:
            fails.append((idx, label, "dag_mismatch", got_dag))
            continue
        if entry.get("prim_rpn") is not None:
            rpn = entry["prim_rpn"]
            if any(t not in ("K", "S", "MP") for t in rpn):
                fails.append((idx, label, "non_primitive_token_in_prim_rpn", None))
                continue
            ok_p, got_p = replay_ipc_rpn(rpn, None, max_nodes=max_nodes)
            if not ok_p or got_p != expected:
                fails.append((idx, label, "prim_rpn_mismatch", got_p))
                continue
        verified_env[label] = expected
        ok_count += 1
    return ok_count, fails


def indep_ipc_negative_control():
    """Confirm replay_ipc_rpn rejects a corrupted claim (A -> B instead of A -> A)."""
    ok, got = replay_ipc_rpn(["K", "K", "S", "MP", "MP"])
    if not ok or got != (0, 0):
        return False
    corrupted_claim = (0, 1)
    return got != corrupted_claim


# ---------------------------------------------------------------------------
# 4. Standalone de Bruijn lambda-beta-eta normalizer for untyped {K, S}
# ---------------------------------------------------------------------------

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
    """Independent normal-order beta-eta normalization on de Bruijn lambda terms."""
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
        return True, nf(term, 0)
    except (TimeoutError, RecursionError):
        return False, None


def db_to_level_key(db_term):
    """Convert a closed de Bruijn index lambda-beta-eta normal form into
    (arity, body) using de Bruijn levels (0 = outermost lambda) matching the
    archived canonical JSON convention: int | ['L', lvl, body] | [l, r].
    """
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
    """Independently verify a minimal transitive {K, S} combinator DAG.

    dag_nodes: dict mapping str(eid) -> {'left': int, 'right': int, 'key': [arity, body]}
    where '0' is K and '1' is S (implicit). Nodes are verified in ascending integer ID order.
    Returns (verified_db_map, fail_list).
    """
    db_map = {0: DB_K, 1: DB_S}
    fails = []
    for eid in sorted(int(k) for k in dag_nodes.keys()):
        if eid in (0, 1):
            continue
        rec = dag_nodes[str(eid)]
        lf, rg = int(rec["left"]), int(rec["right"])
        if lf not in db_map or rg not in db_map:
            fails.append((eid, "missing_parent", (lf, rg)))
            continue
        ok, nf = db_normalize(("a", db_map[lf], db_map[rg]), max_steps=max_steps)
        if not ok:
            fails.append((eid, "normalize_timeout", None))
            continue
        got_key = db_to_level_key(nf)
        if got_key != rec["key"]:
            fails.append((eid, "canonical_key_mismatch", (got_key, rec["key"])))
            continue
        db_map[eid] = nf
    return db_map, fails


def pat_has_primitive_ks(pat, lemma_eids):
    """True if pattern references a primitive K/S (eid < 2) or invalid index."""
    if isinstance(pat, int):
        if pat < 0 or pat >= len(lemma_eids):
            return True
        return lemma_eids[pat] < 2
    if isinstance(pat, list):
        if len(pat) == 2 and pat[0] == "V":
            return False
        if len(pat) == 2:
            return pat_has_primitive_ks(pat[0], lemma_eids) or pat_has_primitive_ks(pat[1], lemma_eids)
    return True


def _pat_to_db(pat, lemma_db):
    """Translate open pattern JSON (int lemma idx | ['V', v] | [l, r]) into de Bruijn term.

    Free variable v is represented as ('v', v) at depth 0 (safe because every lemma_db[c] is closed).
    """
    if isinstance(pat, int):
        return lemma_db[pat]
    if isinstance(pat, list) and len(pat) == 2 and pat[0] == "V":
        return ("v", int(pat[1]))
    return ("a", _pat_to_db(pat[0], lemma_db), _pat_to_db(pat[1], lemma_db))


def verify_open_equiv_db(lhs_pat, rhs_pat, lemma_db, max_steps=8000):
    """Independently check if two open patterns over closed lemmas are lambda-beta-eta equal."""
    ok1, n1 = db_normalize(_pat_to_db(lhs_pat, lemma_db), max_steps=max_steps)
    if not ok1:
        return False, "lhs_timeout"
    ok2, n2 = db_normalize(_pat_to_db(rhs_pat, lemma_db), max_steps=max_steps)
    if not ok2:
        return False, "rhs_timeout"
    if n1 == n2:
        return True, "ok"
    return False, "not_equal"


def indep_db_negative_control():
    """Confirm db_normalize rejects a corrupted RHS (S K K != K and (B x0 x1) != (B x1 x0))."""
    ok_i, nf_i = db_normalize(("a", ("a", DB_S, DB_K), DB_K))
    if not ok_i or nf_i != ("l", ("v", 0)):
        return False
    if nf_i == DB_K:
        return False
    ok_b, nf_b = db_normalize(("a", ("a", DB_S, ("a", DB_K, DB_S)), DB_K))
    if not ok_b:
        return False
    eq_bad, _ = verify_open_equiv_db([[0, ["V", 0]], ["V", 1]], [[0, ["V", 1]], ["V", 0]], [nf_b])
    return not eq_bad


# ---------------------------------------------------------------------------
# 5. Standalone weak {K, S} normal-order reducer (for weak vs extensional_eta)
# ---------------------------------------------------------------------------

def indep_weak_nf(term, max_steps=1200, max_allocs=4000):
    """Pure weak {K, S} reduction (no eta, no reduction under lambda).

    Term encoding: 'K' | 'S' | int (free var) | (fn, arg).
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
                if steps >= max_steps or allocs + 3 > max_allocs:
                    return None, "cap"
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
    out = []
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
                out.append(t2)
        else:
            r = out.pop()
            l = out.pop()
            if l is t[0] and r is t[1]:
                out.append(t)
            else:
                allocs += 1
                if allocs > max_allocs:
                    return False, "allocs"
                out.append((l, r))
    return True, out[0]


def classify_law_weak_vs_ext(lhs_pat, rhs_pat, lemma_sk, max_steps=1200, max_allocs=4000):
    """Classify a already lambda-beta-eta-proved law as 'weak', 'extensional_eta', or 'weak_undecided'."""
    def expand(p):
        if isinstance(p, int):
            return lemma_sk[p]
        if isinstance(p, list) and len(p) == 2 and p[0] == "V":
            return int(p[1])
        return (expand(p[0]), expand(p[1]))

    o1, w1 = indep_weak_nf(expand(lhs_pat), max_steps=max_steps, max_allocs=max_allocs)
    o2, w2 = indep_weak_nf(expand(rhs_pat), max_steps=max_steps, max_allocs=max_allocs)
    if not (o1 and o2):
        return "weak_undecided"
    return "weak" if w1 == w2 else "extensional_eta"
