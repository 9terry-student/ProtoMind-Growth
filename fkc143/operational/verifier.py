"""Standalone 4-valued structural and semantic verifier for ProtoMindCore v1.4.0.

ISOLATION INVARIANT: imports ONLY Python stdlib (`enum`, `json`).
Zero imports from sk_engine.py, core.py, or any fkc* research phase.

Four-valued epistemic outcomes:
- PROVED: mathematically certified valid (via normal-form identity, weak NF
  identity, IPC(->) proof replay, or sound structural contextual rewrite trace
  over independently re-verified laws).
- REFUTED: genuine mathematical/semantic refutation (distinct normal forms,
  DAG node canonical key mismatch, or IPC(->) replayed principal type mismatch).
- INVALID_EVIDENCE: malformed or unsound proof artifact — does NOT certify that
  the underlying mathematical claim is false (wrong rewrite path, nonlinear var
  mismatch, forged/unverified law ID including false laws tagged PROVED, wrong
  RHS replacement, unbound fresh RHS var, float path bit, cyclic/dangling DAG
  edge, malformed/open lemma_db entry, untrusted cache object, or malformed IPC
  RPN / stack error).
- UNRESOLVED: resource cap (steps, depth, allocs, ops, recursion) reached
  without normal form and without a valid structural proof trace. NEVER
  conflated with REFUTED or INVALID_EVIDENCE.
"""

from enum import Enum
import json


class VerifyStatus(str, Enum):
    PROVED = "PROVED"
    REFUTED = "REFUTED"
    INVALID_EVIDENCE = "INVALID_EVIDENCE"
    UNRESOLVED = "UNRESOLVED"


_CACHE_SEAL = object()


class VerifyCache:
    """Encapsulated non-dict cache handle for verify_rewrite_trace (m-C / m39-A).

    Rejects raw mutable dicts and subclasses (failing closed with
    INVALID_EVIDENCE("invalid_cache_object")) and separates cached entries
    behind a module-private closure seal against accidental caller mutation.
    Security boundary note (m39-A): an encapsulated Python object is NOT
    hardened against arbitrary in-process reflection or memory modification
    (e.g., attribute reassignment, closure-cell writes, or accessing module
    globals); independent audits must instantiate a fresh VerifyCache or pass
    cache=None.
    """

    __slots__ = ("_access",)

    def __init__(self):
        law_map = {}
        weak_map = {}

        def _access(seal):
            if seal is not _CACHE_SEAL:
                raise PermissionError("VerifyCache is opaque")
            return law_map, weak_map

        self._access = _access

    def clear(self):
        lm, wm = self._access(_CACHE_SEAL)
        lm.clear()
        wm.clear()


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
    if type(obj) is int and obj >= 0:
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
                return VerifyStatus.INVALID_EVIDENCE, "occurs_check"
            subst[a] = b
        elif isinstance(b, int):
            if occurs_in(b, a):
                return VerifyStatus.INVALID_EVIDENCE, "occurs_check"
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
    if not isinstance(tokens, list):
        return VerifyStatus.INVALID_EVIDENCE, "tokens_not_list"
    stack = []
    for tok in tokens:
        if tok == "K":
            stack.append(IPC_K)
        elif tok == "S":
            stack.append(IPC_S)
        elif tok == "MP":
            if len(stack) < 2:
                return VerifyStatus.INVALID_EVIDENCE, "stack_underflow"
            fn = stack.pop()
            arg = stack.pop()
            st, res = indep_mp_apply(fn, arg, max_nodes=max_nodes)
            if st != VerifyStatus.PROVED:
                return st, res
            stack.append(res)
        elif isinstance(tok, str) and tok.startswith("L") and lemma_env is not None:
            if tok not in lemma_env:
                return VerifyStatus.INVALID_EVIDENCE, f"unknown_lemma:{tok}"
            stack.append(lemma_env[tok])
        else:
            return VerifyStatus.INVALID_EVIDENCE, f"invalid_token:{tok!r}"
    if len(stack) != 1:
        return VerifyStatus.INVALID_EVIDENCE, f"stack_leftover:{len(stack)}"
    return VerifyStatus.PROVED, indep_norm_type(stack[0])


def is_type_instance(principal, claimed):
    """Return True iff `claimed` is a first-order substitution instance of `principal`."""
    subst = {}
    stack = [(principal, claimed)]
    while stack:
        p, c = stack.pop()
        if isinstance(p, int):
            bound = subst.get(p)
            if bound is None:
                subst[p] = c
            elif bound != c:
                return False
        elif isinstance(p, tuple) and len(p) == 2 and isinstance(c, tuple) and len(c) == 2:
            stack.append((p[0], c[0]))
            stack.append((p[1], c[1]))
        else:
            return False
    return True


def verify_ipc_lemma_library(lemmas, max_nodes=128, require_principal=False):
    """Verify every lemma in an IPC(->) library via dag_actions and/or prim_rpn.

    Valid non-principal substitution instances (e.g. SKK : (a->a)->(a->a)) are
    PROVED by default (`require_principal=False`), or INVALID_EVIDENCE
    (`*_non_principal_instance`) when `require_principal=True` — never REFUTED.
    Only non-instances are semantically REFUTED (`*_type_mismatch`).

    Returns 4-tuple (proved_count, refuted_list, invalid_evidence_list, unresolved_list).
    """
    env = {}
    proved = 0
    refuted = []
    invalid_evidence = []
    unresolved = []
    for idx, lem in enumerate(lemmas):
        if not isinstance(lem, dict):
            invalid_evidence.append((f"L{idx}", "malformed_lemma", None))
            continue
        label = lem.get("label", f"L{idx}")
        try:
            claimed = indep_norm_type(json_to_type(lem["type"]))
        except Exception as exc:
            invalid_evidence.append((label, "bad_type_json", str(exc)))
            continue
        dag_actions = lem.get("dag_actions")
        prim_rpn = lem.get("prim_rpn")
        if not dag_actions and not prim_rpn:
            invalid_evidence.append((label, "missing_proof", None))
            continue
        if dag_actions is not None:
            st_d, res_d = replay_ipc_rpn(dag_actions, lemma_env=env, max_nodes=max_nodes)
            if st_d == VerifyStatus.UNRESOLVED:
                unresolved.append((label, "dag_unresolved", res_d))
                continue
            if st_d != VerifyStatus.PROVED:
                invalid_evidence.append((label, "dag_rpn_invalid", res_d))
                continue
            if res_d != claimed:
                if is_type_instance(res_d, claimed):
                    if require_principal:
                        invalid_evidence.append((label, "dag_non_principal_instance", (res_d, claimed)))
                        continue
                else:
                    refuted.append((label, "dag_type_mismatch", (res_d, claimed)))
                    continue
        if prim_rpn is not None:
            st_p, res_p = replay_ipc_rpn(prim_rpn, lemma_env=None, max_nodes=max_nodes)
            if st_p == VerifyStatus.UNRESOLVED:
                unresolved.append((label, "prim_rpn_unresolved", res_p))
                continue
            if st_p != VerifyStatus.PROVED:
                invalid_evidence.append((label, "prim_rpn_invalid", res_p))
                continue
            if res_p != claimed:
                if is_type_instance(res_p, claimed):
                    if require_principal:
                        invalid_evidence.append((label, "prim_non_principal_instance", (res_p, claimed)))
                        continue
                else:
                    refuted.append((label, "prim_type_mismatch", (res_p, claimed)))
                    continue
        env[label] = claimed
        proved += 1
    return proved, refuted, invalid_evidence, unresolved


# ---------------------------------------------------------------------------
# Standalone de Bruijn lambda-beta-eta normalizer (untyped {K, S})
# ---------------------------------------------------------------------------

DB_K = ("l", ("l", ("v", 1)))
DB_S = ("l", ("l", ("l", ("a", ("a", ("v", 2), ("v", 0)), ("a", ("v", 1), ("v", 0))))))
DB_M = ("l", ("a", ("v", 0), ("v", 0)))
DB_T = ("l", ("l", ("a", ("v", 0), ("v", 1))))
DB_OMEGA = ("a", DB_M, DB_M)


def _is_valid_db_term(term):
    stack = [term]
    while stack:
        cur = stack.pop()
        if type(cur) is not tuple or len(cur) < 2:
            return False
        tag = cur[0]
        if tag == "v":
            if len(cur) != 2 or type(cur[1]) is not int or cur[1] < 0:
                return False
        elif tag == "l":
            if len(cur) != 2:
                return False
            stack.append(cur[1])
        elif tag == "a":
            if len(cur) != 3:
                return False
            stack.append(cur[1])
            stack.append(cur[2])
        else:
            return False
    return True


def _is_valid_sk_term(term):
    stack = [term]
    while stack:
        cur = stack.pop()
        if cur == "K" or cur == "S":
            continue
        if type(cur) is tuple and len(cur) == 2:
            stack.append(cur[0])
            stack.append(cur[1])
        else:
            return False
    return True


def db_is_closed(term, depth=0):
    stack = [(term, depth)]
    while stack:
        cur, d = stack.pop()
        if type(cur) is not tuple or len(cur) < 2:
            return False
        tag = cur[0]
        if tag == "v":
            if len(cur) != 2 or type(cur[1]) is not int or cur[1] < 0 or cur[1] >= d:
                return False
        elif tag == "l":
            if len(cur) != 2:
                return False
            stack.append((cur[1], d + 1))
        elif tag == "a":
            if len(cur) != 3:
                return False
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


def db_normalize(term, max_steps=6000, max_depth=512, max_ops=8000000, stats=None):
    """Independent normal-order beta-eta normalization on de Bruijn terms.

    Bounds beta steps (`max_steps`), recursion depth (`max_depth`), and total
    structural traversal/allocation ops (`max_ops`) so exponential duplication
    terminates cleanly as `VerifyStatus.UNRESOLVED` ("db_ops").
    When `stats` dict is supplied, accumulates exact `db_steps` and `db_ops`.
    """
    steps = [0]
    ops = [0]

    def shift(t, delta, cutoff):
        ops[0] += 1
        if ops[0] > max_ops:
            raise TimeoutError("db_ops")
        tag = t[0]
        if tag == "v":
            idx = t[1]
            return ("v", idx + delta) if idx >= cutoff else t
        if tag == "l":
            return ("l", shift(t[1], delta, cutoff + 1))
        return ("a", shift(t[1], delta, cutoff), shift(t[2], delta, cutoff))

    def subst(t, target, repl):
        ops[0] += 1
        if ops[0] > max_ops:
            raise TimeoutError("db_ops")
        tag = t[0]
        if tag == "v":
            return repl if t[1] == target else t
        if tag == "l":
            return ("l", subst(t[1], target + 1, shift(repl, 1, 0)))
        return ("a", subst(t[1], target, repl), subst(t[2], target, repl))

    def has_free(t, idx):
        stack = [(t, idx)]
        while stack:
            ops[0] += 1
            if ops[0] > max_ops:
                raise TimeoutError("db_ops")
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

    def whnf(e):
        spine = []
        while True:
            while e[0] == "a":
                spine.append(e[2])
                e = e[1]
            if e[0] == "l" and spine:
                steps[0] += 1
                if steps[0] > max_steps:
                    raise TimeoutError("db_steps")
                arg = spine.pop()
                e = shift(subst(e[1], 0, shift(arg, 1, 0)), -1, 0)
                continue
            while spine:
                ops[0] += 1
                if ops[0] > max_ops:
                    raise TimeoutError("db_ops")
                e = ("a", e, spine.pop())
            return e

    def nf(e, depth=0):
        if depth > max_depth:
            raise TimeoutError("db_depth")
        e = whnf(e)
        tag = e[0]
        if tag == "l":
            body = nf(e[1], depth + 1)
            if body[0] == "a" and body[2] == ("v", 0) and not has_free(body[1], 0):
                return shift(body[1], -1, 0)
            return ("l", body)
        if tag == "a":
            return ("a", nf(e[1], depth + 1), nf(e[2], depth + 1))
        return e

    try:
        out = nf(term, 0)
        return VerifyStatus.PROVED, out
    except TimeoutError as exc:
        return VerifyStatus.UNRESOLVED, str(exc)
    except RecursionError:
        return VerifyStatus.UNRESOLVED, "recursion_limit"
    finally:
        if stats is not None:
            stats["db_steps"] = stats.get("db_steps", 0) + steps[0]
            stats["db_ops"] = stats.get("db_ops", 0) + ops[0]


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


def verify_sk_dag_nodes(dag_nodes, max_steps=8000, max_depth=512, max_ops=8000000, stats=None):
    """Independently verify a {K, S} combinator DAG with cycle & dangling detection.

    dag_nodes: dict mapping str(eid) -> {'left': int, 'right': int, 'key': [arity, body]}
    Forwards configurable (max_steps, max_depth, max_ops, stats) to db_normalize (D1 fix).
    Returns 4-tuple (verified_db_map, refuted_list, invalid_evidence_list, unresolved_list).
    """
    node_ids = sorted(int(k) for k in dag_nodes.keys())
    id_set = set(node_ids) | {0, 1}
    refuted = []
    invalid_evidence = []
    unresolved = []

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
                invalid_evidence.append((u, "dag_cycle", None))
                bad_ids.add(u)
                continue
            rec = dag_nodes.get(str(u))
            if not isinstance(rec, dict) or "left" not in rec or "right" not in rec or "key" not in rec:
                invalid_evidence.append((u, "malformed_node", None))
                bad_ids.add(u)
                state[u] = 2
                continue
            lf, rg = rec["left"], rec["right"]
            if type(lf) is not int or type(rg) is not int:
                invalid_evidence.append((u, "malformed_node", (lf, rg)))
                bad_ids.add(u)
                state[u] = 2
                continue
            if lf not in id_set or rg not in id_set:
                invalid_evidence.append((u, "missing_parent", (lf, rg)))
                bad_ids.add(u)
                state[u] = 2
                continue
            state[u] = 1
            stack.append((u, 1))
            for p in (rg, lf):
                if state.get(p) == 1:
                    invalid_evidence.append((u, "dag_cycle", p))
                    bad_ids.add(u)
                elif state.get(p, 0) == 0:
                    stack.append((p, 0))

    db_map = {0: DB_K, 1: DB_S}
    unresolved_ids = set()
    refuted_ids = set()
    for eid in order:
        if eid in bad_ids:
            continue
        rec = dag_nodes[str(eid)]
        lf, rg = rec["left"], rec["right"]
        if lf not in db_map or rg not in db_map:
            missing = [p for p in (lf, rg) if p not in db_map]
            if any(p in bad_ids or p in refuted_ids for p in missing):
                invalid_evidence.append((eid, "unverified_parent", (lf, rg)))
                bad_ids.add(eid)
            elif any(p in unresolved_ids for p in missing):
                unresolved.append((eid, "unresolved_parent", (lf, rg)))
                unresolved_ids.add(eid)
            else:
                invalid_evidence.append((eid, "unverified_parent", (lf, rg)))
                bad_ids.add(eid)
            continue
        if stats is not None:
            stats["calls"] = stats.get("calls", 0) + 1
        st, nf = db_normalize(
            ("a", db_map[lf], db_map[rg]),
            max_steps=max_steps,
            max_depth=max_depth,
            max_ops=max_ops,
            stats=stats,
        )
        if st == VerifyStatus.UNRESOLVED:
            unresolved.append((eid, f"normalize_{nf}", None))
            unresolved_ids.add(eid)
            continue
        if not db_is_closed(nf):
            refuted.append((eid, "not_closed", None))
            refuted_ids.add(eid)
            continue
        got_key = db_to_level_key(nf)
        if got_key != rec["key"]:
            refuted.append((eid, "canonical_key_mismatch", (got_key, rec["key"])))
            refuted_ids.add(eid)
            continue
        db_map[eid] = nf
    return db_map, refuted, invalid_evidence, unresolved


def expand_dag_to_sk(dag_nodes, target_eids, max_leaves=4096):
    """Expand verified DAG node IDs into bounded {K, S} binary tuples (None if > max_leaves)."""
    memo = {0: ("K", 1), 1: ("S", 1)}

    def exp(eid):
        if eid in memo:
            return memo[eid]
        rec = dag_nodes.get(str(eid))
        if rec is None:
            memo[eid] = (None, max_leaves + 1)
            return memo[eid]
        lt, lc = exp(rec["left"])
        if lt is None or lc > max_leaves:
            memo[eid] = (None, max_leaves + 1)
            return memo[eid]
        rt, rc = exp(rec["right"])
        if rt is None or lc + rc > max_leaves:
            memo[eid] = (None, max_leaves + 1)
            return memo[eid]
        memo[eid] = ((lt, rt), lc + rc)
        return memo[eid]

    return [exp(int(e))[0] for e in target_eids]


# ---------------------------------------------------------------------------
# Open first-order pattern utilities & 4-valued equivalence
# ---------------------------------------------------------------------------

def is_valid_pat(pat, n_tools):
    if type(pat) is int:
        return 0 <= pat < n_tools
    if isinstance(pat, list) and len(pat) == 2:
        if pat[0] == "V":
            return type(pat[1]) is int and pat[1] >= 0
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


def verify_open_equiv_db(lhs_pat, rhs_pat, lemma_db, max_steps=8000, max_depth=512, max_ops=8000000, stats=None):
    """4-valued lambda-beta-eta equivalence check over closed lemma terms.

    Returns (VerifyStatus, reason).
    - PROVED: identical normal forms.
    - REFUTED: distinct normal forms (genuine semantic refutation).
    - INVALID_EVIDENCE: malformed pattern, malformed lemma term, or non-closed lemma in env.
    - UNRESOLVED: resource bound reached (never mapped to REFUTED/INVALID_EVIDENCE).
    """
    if stats is not None:
        stats["calls"] = stats.get("calls", 0) + 1
    if not isinstance(lemma_db, (list, tuple)):
        return VerifyStatus.INVALID_EVIDENCE, "malformed_lemma_db_entry"
    n_tools = len(lemma_db)
    if not is_valid_pat(lhs_pat, n_tools) or not is_valid_pat(rhs_pat, n_tools):
        return VerifyStatus.INVALID_EVIDENCE, "malformed_pattern"
    for term in lemma_db:
        if not _is_valid_db_term(term):
            return VerifyStatus.INVALID_EVIDENCE, "malformed_lemma_db_entry"
        if not db_is_closed(term):
            return VerifyStatus.INVALID_EVIDENCE, "open_lemma_in_env"
    st1, n1 = db_normalize(
        _pat_to_db(lhs_pat, lemma_db), max_steps=max_steps, max_depth=max_depth, max_ops=max_ops, stats=stats
    )
    if st1 != VerifyStatus.PROVED:
        return VerifyStatus.UNRESOLVED, f"lhs_{n1}"
    st2, n2 = db_normalize(
        _pat_to_db(rhs_pat, lemma_db), max_steps=max_steps, max_depth=max_depth, max_ops=max_ops, stats=stats
    )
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
        if type(bit) is not int or bit not in (0, 1) or not isinstance(cur, list) or len(cur) != 2 or cur[0] == "V":
            return False, None
        cur = cur[bit]
    return True, cur


def _replace_subterm(expr, path, repl):
    if not path:
        return True, repl
    if not isinstance(expr, list) or len(expr) != 2 or expr[0] == "V":
        return False, None
    bit = path[0]
    if type(bit) is not int:
        return False, None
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


def verify_rewrite_trace(
    orig,
    rewritten,
    trace,
    verified_laws,
    n_tools,
    lemma_db=None,
    lemma_sk=None,
    max_law_steps=8000,
    max_law_depth=512,
    max_law_ops=8000000,
    cache=None,
):
    """Independently verify a contextual equational rewrite trace (v1.3.0).

    Every structural/proof defect returns INVALID_EVIDENCE (NOT REFUTED), because
    an invalid rewrite trace does not certify that `orig != rewritten`.

    `lemma_db` is required unconditionally (m1 fix): all entries are checked for
    canonical tuple structure and closedness independently of cache state (m-C),
    and each referenced law equation is independently re-verified via
    `verify_open_equiv_db`. Substitution maps must match the exact variable set
    of the matched LHS (m2 fix). Optional `cache` must be an opaque `VerifyCache`
    instance (passing raw dicts returns INVALID_EVIDENCE("invalid_cache_object")).

    When `lemma_sk` is supplied, each referenced law's weak vs extensional status
    is independently computed via `classify_law_weak_vs_ext` — caller-supplied
    `"weak_class"` labels are ignored and missing/unresolved tags fail closed.
    """
    if not is_valid_pat(orig, n_tools) or not is_valid_pat(rewritten, n_tools):
        return VerifyStatus.INVALID_EVIDENCE, "malformed_endpoint", None
    if cache is None:
        law_cache = {}
        weak_cache = {}
    elif type(cache) is VerifyCache:
        law_cache, weak_cache = cache._access(_CACHE_SEAL)
    else:
        return VerifyStatus.INVALID_EVIDENCE, "invalid_cache_object", None
    if not isinstance(trace, list) or len(trace) == 0:
        if orig == rewritten:
            return VerifyStatus.PROVED, "proved_reflexive", {"steps": 0, "weak_classes": []}
        return VerifyStatus.INVALID_EVIDENCE, "empty_trace_distinct_terms", None
    if lemma_db is None:
        return VerifyStatus.INVALID_EVIDENCE, "missing_lemma_db_for_law_recheck", None
    if not isinstance(lemma_db, (list, tuple)):
        return VerifyStatus.INVALID_EVIDENCE, "malformed_lemma_db_entry", None
    if len(lemma_db) != n_tools:
        return VerifyStatus.INVALID_EVIDENCE, "lemma_db_length_mismatch", {
            "expected": n_tools,
            "got": len(lemma_db),
        }
    for ti, term in enumerate(lemma_db):
        if not _is_valid_db_term(term):
            return VerifyStatus.INVALID_EVIDENCE, "malformed_lemma_db_entry", {"tool_idx": ti}
        if not db_is_closed(term):
            return VerifyStatus.INVALID_EVIDENCE, "open_lemma_in_env", {"tool_idx": ti}

    def _pat_freeze(p):
        if type(p) is int:
            return p
        if p[0] == "V":
            return ("V", p[1])
        return (_pat_freeze(p[0]), _pat_freeze(p[1]))

    def _pat_tools(p):
        out = set()
        stk = [p]
        while stk:
            c = stk.pop()
            if type(c) is int:
                out.add(c)
            elif isinstance(c, list) and len(c) == 2 and c[0] != "V":
                stk.append(c[0])
                stk.append(c[1])
        return out

    cur = orig
    all_weak = True
    step_wcs = []
    for si, step in enumerate(trace):
        if not isinstance(step, dict):
            return VerifyStatus.INVALID_EVIDENCE, "malformed_step", {"step": si}
        lidx = step.get("law_idx")
        if type(lidx) is not int or lidx < 0 or lidx >= len(verified_laws):
            return VerifyStatus.INVALID_EVIDENCE, "invalid_law_idx", {"step": si, "law_idx": lidx}
        law = verified_laws[lidx]
        if not isinstance(law, dict) or "lhs" not in law or "rhs" not in law:
            return VerifyStatus.INVALID_EVIDENCE, "malformed_law_pattern", {"step": si, "law_idx": lidx}
        direction = step.get("direction", "fwd")
        if direction == "fwd":
            lhs, rhs = law["lhs"], law["rhs"]
        elif direction == "bwd":
            lhs, rhs = law["rhs"], law["lhs"]
        else:
            return VerifyStatus.INVALID_EVIDENCE, "invalid_direction", {"step": si, "direction": direction}

        if not is_valid_pat(lhs, n_tools) or not is_valid_pat(rhs, n_tools):
            return VerifyStatus.INVALID_EVIDENCE, "malformed_law_pattern", {"step": si, "law_idx": lidx}

        lvars = pat_vars(lhs)
        rvars = pat_vars(rhs)
        if not rvars.issubset(lvars):
            return VerifyStatus.INVALID_EVIDENCE, "unbound_fresh_rhs_var", {
                "step": si,
                "extra": sorted(rvars - lvars),
            }

        # Independent law equation re-verification (unconditional; opaque content-keyed cache, m1+m8+m-C)
        used = sorted(_pat_tools(law["lhs"]) | _pat_tools(law["rhs"]))
        f_lhs = _pat_freeze(law["lhs"])
        f_rhs = _pat_freeze(law["rhs"])
        db_ck = (
            f_lhs,
            f_rhs,
            max_law_steps,
            max_law_depth,
            max_law_ops,
            tuple((ti, lemma_db[ti]) for ti in used),
        )
        cached = law_cache.get(db_ck)
        if cached is None:
            cached = verify_open_equiv_db(
                law["lhs"],
                law["rhs"],
                lemma_db,
                max_steps=max_law_steps,
                max_depth=max_law_depth,
                max_ops=max_law_ops,
            )
            law_cache[db_ck] = cached
        lst, lrsn = cached
        if lst != VerifyStatus.PROVED:
            return VerifyStatus.INVALID_EVIDENCE, "referenced_law_not_proved", {
                "step": si,
                "law_idx": lidx,
                "law_status": lst.value,
                "law_reason": lrsn,
            }

        path = step.get("path")
        if not isinstance(path, list) or any(type(b) is not int or b not in (0, 1) for b in path):
            return VerifyStatus.INVALID_EVIDENCE, "invalid_path", {"step": si, "path": path}

        sigma = step.get("subst")
        if not isinstance(sigma, dict):
            return VerifyStatus.INVALID_EVIDENCE, "invalid_subst_map", {"step": si}
        expected_keys = {str(v) for v in lvars}
        sigma_keys = set(sigma.keys())
        if not expected_keys.issubset(sigma_keys):
            return VerifyStatus.INVALID_EVIDENCE, "missing_subst_var", {
                "step": si,
                "missing": sorted(expected_keys - sigma_keys),
            }
        extra_keys = sigma_keys - expected_keys
        if extra_keys:
            return VerifyStatus.INVALID_EVIDENCE, "extra_subst_var", {
                "step": si,
                "extra": sorted(str(k) for k in extra_keys),
            }
        for k in expected_keys:
            if not is_valid_pat(sigma[k], n_tools):
                return VerifyStatus.INVALID_EVIDENCE, "malformed_subst_term", {"step": si, "var": k}

        ok_sub, redex = _get_subterm(cur, path)
        if not ok_sub:
            return VerifyStatus.INVALID_EVIDENCE, "path_out_of_bounds", {"step": si, "path": path}

        ok_inst_l, inst_lhs = _subst_pat(lhs, sigma)
        if not ok_inst_l or inst_lhs != redex:
            return VerifyStatus.INVALID_EVIDENCE, "lhs_redex_mismatch", {"step": si, "path": path}

        matched_env = {}
        if not _match_pat(lhs, redex, matched_env):
            return VerifyStatus.INVALID_EVIDENCE, "nonlinear_match_failure", {"step": si, "path": path}
        for k in expected_keys:
            if matched_env.get(k) != sigma[k]:
                return VerifyStatus.INVALID_EVIDENCE, "subst_env_conflict", {"step": si, "var": k}

        ok_inst_r, inst_rhs = _subst_pat(rhs, sigma)
        if not ok_inst_r:
            return VerifyStatus.INVALID_EVIDENCE, "rhs_subst_failed", {"step": si}

        ok_rep, nxt = _replace_subterm(cur, path, inst_rhs)
        if not ok_rep:
            return VerifyStatus.INVALID_EVIDENCE, "replace_failed", {"step": si, "path": path}

        # Independent weak vs extensional classification (opaque content-keyed cache, m8+m-C)
        if isinstance(lemma_sk, (list, tuple)) and len(lemma_sk) == n_tools:
            if all(lemma_sk[ti] is not None and _is_valid_sk_term(lemma_sk[ti]) for ti in used):
                wk_ck = (f_lhs, f_rhs, tuple((ti, lemma_sk[ti]) for ti in used))
                wc = weak_cache.get(wk_ck)
                if wc is None:
                    wc = classify_law_weak_vs_ext(law["lhs"], law["rhs"], lemma_sk)
                    weak_cache[wk_ck] = wc
            else:
                wc = "weak_unresolved"
        else:
            wc = "weak_unresolved"
        step_wcs.append(wc)
        if wc != "weak_beta":
            all_weak = False
        cur = nxt

    if cur != rewritten:
        return VerifyStatus.INVALID_EVIDENCE, "final_term_mismatch", None

    tag = "proved_structural_weak" if all_weak else "proved_structural_beta_eta"
    return VerifyStatus.PROVED, tag, {"steps": len(trace), "weak_classes": step_wcs}


def infer_single_step_witness(
    orig,
    rewritten,
    verified_laws,
    n_tools,
    lemma_db=None,
    lemma_sk=None,
    max_law_steps=8000,
    max_law_depth=512,
    max_law_ops=8000000,
):
    """Search all binary paths in `orig` for a verified single-step contextual witness.

    Requires `lemma_db` unconditionally (no caller status-label trusting, m1 fix).
    """
    if lemma_db is None:
        return VerifyStatus.INVALID_EVIDENCE, "missing_lemma_db_for_law_recheck", None, None

    def iter_paths(expr, prefix):
        yield prefix, expr
        if isinstance(expr, list) and len(expr) == 2 and expr[0] != "V":
            yield from iter_paths(expr[0], prefix + [0])
            yield from iter_paths(expr[1], prefix + [1])

    vcache = VerifyCache()
    for path, sub in iter_paths(orig, []):
        for lidx, law in enumerate(verified_laws):
            env = {}
            if _match_pat(law["lhs"], sub, env):
                ok_r, inst_r = _subst_pat(law["rhs"], env)
                if not ok_r:
                    continue
                ok_rep, cand = _replace_subterm(orig, path, inst_r)
                if ok_rep and cand == rewritten:
                    step = {"law_idx": lidx, "path": path, "subst": env, "direction": "fwd"}
                    st, rsn, det = verify_rewrite_trace(
                        orig, rewritten, [step], verified_laws, n_tools,
                        lemma_db=lemma_db, lemma_sk=lemma_sk,
                        max_law_steps=max_law_steps,
                        max_law_depth=max_law_depth,
                        max_law_ops=max_law_ops,
                        cache=vcache,
                    )
                    if st == VerifyStatus.PROVED:
                        return st, rsn, [step], det
    return VerifyStatus.UNRESOLVED, "no_single_step_witness_found", None, None


# ---------------------------------------------------------------------------
# Hardened 4-Valued Adversarial & Divergence Control Battery (v1.1.0, E1 H1a)
# ---------------------------------------------------------------------------

def run_control_battery():
    """Execute v1.2.0 4-valued verifier control battery (26 executable controls):
    - 4 semantic REFUTED controls (wrong mathematical claims, incl. IPC non-instance m4)
    - 15 INVALID_EVIDENCE controls (unsound/malformed proof artifacts, incl. m1/m2/m4/m8)
    - 2 valid soundness / non-admission controls (IPC non-principal instance m4,
      infer_single_step_witness rejecting forged PROVED law m1)
    - 3 divergence boundary controls (2 open equiv + DAG child of UNRESOLVED parent m3)
    - 2 diverging contextual rewrites (NF=UNRESOLVED, structural=PROVED_STRUCTURAL_WEAK)
    """
    sem_ref = {}
    inv_ev = {}
    valid_snd = {}

    # --- Semantic REFUTED controls (4) ---
    # 1. Valid IPC proof of I = S K K : [0, 0], falsely claiming [0, 1]
    bad_ipc_type = [{"label": "L0", "type": [0, 1], "prim_rpn": ["K", "K", "S", "MP", "MP"]}]
    p1, r1, i1, u1 = verify_ipc_lemma_library(bad_ipc_type)
    sem_ref["corrupted_ipc_lemma_wrong_claimed_type"] = {
        "status": VerifyStatus.REFUTED.value if (p1 == 0 and len(r1) == 1 and not i1 and not u1) else "UNEXPECTED",
        "reason": r1[0][1] if len(r1) == 1 else None,
    }

    # 2. Asymmetric IPC non-instance: K : 0->(1->0) falsely claiming 0->0 (m4)
    bad_ipc_k = [{"label": "L0", "type": [0, 0], "prim_rpn": ["K"]}]
    pk, rk, ik, uk = verify_ipc_lemma_library(bad_ipc_k)
    sem_ref["corrupted_ipc_k_claiming_id_non_instance"] = {
        "status": VerifyStatus.REFUTED.value if (pk == 0 and len(rk) == 1 and not ik and not uk) else "UNEXPECTED",
        "reason": rk[0][1] if len(rk) == 1 else None,
    }

    # 3. Corrupted de Bruijn open law: (B x0 x1) != (B x1 x0)
    st_b, nf_b = db_normalize(("a", ("a", DB_S, ("a", DB_K, DB_S)), DB_K))
    st_bl, rsn_bl = verify_open_equiv_db([[0, ["V", 0]], ["V", 1]], [[0, ["V", 1]], ["V", 0]], [nf_b])
    sem_ref["corrupted_db_open_law_non_equal_rhs"] = {
        "status": st_bl.value if st_b == VerifyStatus.PROVED else "SETUP_FAIL",
        "reason": rsn_bl,
    }

    # 4. Valid DAG node (K S) claiming wrong canonical key I = [1, 0]
    bad_dag_key = {"2": {"left": 0, "right": 1, "key": [1, 0]}}
    _, dr_k, di_k, du_k = verify_sk_dag_nodes(bad_dag_key, max_steps=1000)
    sem_ref["corrupted_dag_wrong_canonical_key"] = {
        "status": VerifyStatus.REFUTED.value if (len(dr_k) == 1 and not di_k and not du_k) else "UNEXPECTED",
        "reason": dr_k[0][1] if len(dr_k) == 1 else None,
    }

    # Build tool env: [0: M, 1: T, 2: K, 3: L3=lam x.xxx, 4: I] with exact {K, S} terms
    sk_i = (("S", "K"), "K")
    sk_m = (("S", sk_i), sk_i)
    sk_t = (("S", ("K", ("S", sk_i))), "K")
    sk_l3 = (("S", sk_m), sk_i)
    env_sk = [sk_m, sk_t, "K", sk_l3, sk_i]
    db_l3 = ("l", ("a", ("a", ("v", 0), ("v", 0)), ("v", 0)))
    db_i = ("l", ("v", 0))
    env_db = [DB_M, DB_T, DB_K, db_l3, db_i]

    # Note: weak_class intentionally set to WRONG "extensional_beta_eta" to verify
    # verify_rewrite_trace ignores caller labels and classifies live from env_sk.
    laws = [
        {"lhs": [0, [1, ["V", 0]]], "rhs": [0, ["V", 0]], "status": "PROVED", "weak_class": "extensional_beta_eta"},
        {"lhs": [[1, ["V", 0]], [2, ["V", 1]]], "rhs": [[2, ["V", 1]], ["V", 0]], "status": "PROVED", "weak_class": "extensional_beta_eta"},
        {"lhs": [[2, ["V", 0]], ["V", 0]], "rhs": ["V", 0], "status": "PROVED", "weak_class": "extensional_beta_eta"},
        {"lhs": [0, ["V", 0]], "rhs": [1, ["V", 0]], "status": "REFUTED", "weak_class": "weak_beta"},
        # False law deliberately forged with status="PROVED"
        {"lhs": [0, ["V", 0]], "rhs": [1, ["V", 0]], "status": "PROVED", "weak_class": "weak_beta"},
        # Semantically TRUE law K x0 x1 = x0; backward direction introduces unbound fresh x1
        {"lhs": [[2, ["V", 0]], ["V", 1]], "rhs": ["V", 0], "status": "PROVED", "weak_class": "weak_beta"},
    ]

    # --- INVALID_EVIDENCE controls (15) ---
    # 1. Malformed IPC RPN (stack underflow)
    bad_ipc_rpn = [{"label": "L0", "type": [0, 0], "prim_rpn": ["K", "MP"]}]
    p_r, r_r, i_r, u_r = verify_ipc_lemma_library(bad_ipc_rpn)
    inv_ev["corrupted_ipc_lemma_malformed_rpn"] = {
        "status": VerifyStatus.INVALID_EVIDENCE.value if (p_r == 0 and not r_r and len(i_r) == 1 and not u_r) else "UNEXPECTED",
        "reason": i_r[0][1] if len(i_r) == 1 else None,
    }

    # 2. Valid non-principal IPC instance SKK : (0->0)->(0->0) rejected strictly under require_principal=True (m4)
    np_ipc = [{"label": "L0", "type": [[0, 0], [0, 0]], "prim_rpn": ["K", "K", "S", "MP", "MP"]}]
    p_ns, r_ns, i_ns, u_ns = verify_ipc_lemma_library(np_ipc, require_principal=True)
    inv_ev["ipc_non_principal_strict_mode_rejected"] = {
        "status": VerifyStatus.INVALID_EVIDENCE.value if (p_ns == 0 and not r_ns and len(i_ns) == 1 and not u_ns) else "UNEXPECTED",
        "reason": i_ns[0][1] if len(i_ns) == 1 else None,
    }

    # 3. Wrong context path (underlying equation IS true, trace is invalid!)
    st2, rsn2, _ = verify_rewrite_trace(
        [[0, [1, 3]], ["V", 0]], [[0, 3], ["V", 0]],
        [{"law_idx": 0, "path": [1], "subst": {"0": 3}}],
        laws, 5, lemma_db=env_db, lemma_sk=env_sk,
    )
    inv_ev["corrupted_rewrite_wrong_context_path"] = {"status": st2.value, "reason": rsn2}

    # 4. Nonlinear variable mismatch (K 0 1 cannot match K x0 x0)
    st3, rsn3, _ = verify_rewrite_trace(
        [[2, 0], 1], 0,
        [{"law_idx": 2, "path": [], "subst": {"0": 0}}],
        laws, 5, lemma_db=env_db, lemma_sk=env_sk,
    )
    inv_ev["corrupted_rewrite_nonlinear_var_mismatch"] = {"status": st3.value, "reason": rsn3}

    # 5. Forged law ID tagged REFUTED
    st4, rsn4, _ = verify_rewrite_trace(
        [0, 3], [1, 3],
        [{"law_idx": 3, "path": [], "subst": {"0": 3}}],
        laws, 5, lemma_db=env_db, lemma_sk=env_sk,
    )
    inv_ev["corrupted_rewrite_forged_refuted_law_id"] = {"status": st4.value, "reason": rsn4}

    # 6. False law forged with status="PROVED"
    st5, rsn5, _ = verify_rewrite_trace(
        [0, 3], [1, 3],
        [{"law_idx": 4, "path": [], "subst": {"0": 3}}],
        laws, 5, lemma_db=env_db, lemma_sk=env_sk,
    )
    inv_ev["corrupted_rewrite_false_law_labeled_proved"] = {"status": st5.value, "reason": rsn5}

    # 7. Wrong RHS replacement
    st6, rsn6, _ = verify_rewrite_trace(
        [0, [1, 3]], [1, 3],
        [{"law_idx": 0, "path": [], "subst": {"0": 3}}],
        laws, 5, lemma_db=env_db, lemma_sk=env_sk,
    )
    inv_ev["corrupted_rewrite_wrong_rhs_replacement"] = {"status": st6.value, "reason": rsn6}

    # 8. Unbound fresh RHS variable using backward direction of true law K x0 x1 = x0
    st7, rsn7, _ = verify_rewrite_trace(
        3, [[2, 3], 4],
        [{"law_idx": 5, "path": [], "subst": {"0": 3, "1": 4}, "direction": "bwd"}],
        laws, 5, lemma_db=env_db, lemma_sk=env_sk,
    )
    inv_ev["corrupted_rewrite_unbound_fresh_rhs_var"] = {"status": st7.value, "reason": rsn7}

    # 9. Float path bit (0.0) must return INVALID_EVIDENCE without TypeError
    st8, rsn8, _ = verify_rewrite_trace(
        [[0, [1, 3]], ["V", 0]], [[0, 3], ["V", 0]],
        [{"law_idx": 0, "path": [0.0], "subst": {"0": 3}}],
        laws, 5, lemma_db=env_db, lemma_sk=env_sk,
    )
    inv_ev["corrupted_rewrite_float_path_bit"] = {"status": st8.value, "reason": rsn8}

    # 10. Extra unused substitution variable must return INVALID_EVIDENCE (m2 fix)
    st_m2, rsn_m2, _ = verify_rewrite_trace(
        [0, [1, 3]], [0, 3],
        [{"law_idx": 0, "path": [], "subst": {"0": 3, "9": "garbage"}}],
        laws, 5, lemma_db=env_db, lemma_sk=env_sk,
    )
    inv_ev["corrupted_rewrite_extra_subst_var_m2"] = {"status": st_m2.value, "reason": rsn_m2}

    # 11. infer_single_step_witness called without lemma_db must return INVALID_EVIDENCE (m1 fix)
    forged_only = [{"lhs": [4, ["V", 0]], "rhs": [2, ["V", 0]], "status": "PROVED"}]
    st_m1a, rsn_m1a, _, _ = infer_single_step_witness([4, 3], [2, 3], forged_only, 5)
    inv_ev["infer_witness_missing_lemma_db_m1"] = {"status": st_m1a.value, "reason": rsn_m1a}

    # 12. Shared VerifyCache across distinct law lists must not return stale PROVED (m8 fix)
    shared_vc = VerifyCache()
    st_warm, _, _ = verify_rewrite_trace(
        [0, [1, 3]], [0, 3],
        [{"law_idx": 0, "path": [], "subst": {"0": 3}}],
        laws, 5, lemma_db=env_db, lemma_sk=env_sk, cache=shared_vc,
    )
    assert st_warm == VerifyStatus.PROVED
    st_m8a, rsn_m8a, _ = verify_rewrite_trace(
        [4, 3], [2, 3],
        [{"law_idx": 0, "path": [], "subst": {"0": 3}}],
        forged_only, 5, lemma_db=env_db, lemma_sk=env_sk, cache=shared_vc,
    )
    inv_ev["shared_law_cache_cross_list_m8"] = {"status": st_m8a.value, "reason": rsn_m8a}

    # 13. Shared VerifyCache across distinct lemma_db envs with same law index & syntax (m8 fix)
    swapped_db = [DB_K, DB_T, DB_M, db_l3, db_i]  # tool 0 is K instead of M: K (T x) != K x
    st_m8b, rsn_m8b, _ = verify_rewrite_trace(
        [0, [1, 3]], [0, 3],
        [{"law_idx": 0, "path": [], "subst": {"0": 3}}],
        laws, 5, lemma_db=swapped_db, cache=shared_vc,
    )
    inv_ev["shared_law_cache_cross_env_m8"] = {"status": st_m8b.value, "reason": rsn_m8b}

    # 14. Cached law hit must still reject an open UNUSED tool in lemma_db (m-C fix)
    open_unused_db = [DB_M, DB_T, DB_K, db_l3, ("v", 0)]
    st_mca, rsn_mca, _ = verify_rewrite_trace(
        [0, [1, 3]], [0, 3],
        [{"law_idx": 0, "path": [], "subst": {"0": 3}}],
        laws, 5, lemma_db=open_unused_db, cache=shared_vc,
    )
    inv_ev["cache_hit_with_unused_open_lemma_mc"] = {"status": st_mca.value, "reason": rsn_mca}

    # 15. JSON-list lemma_db entry rejected cleanly without TypeError (m-C fix)
    list_entry_db = [DB_M, DB_T, DB_K, db_l3, ["l", ["v", 0]]]
    st_mcb, rsn_mcb, _ = verify_rewrite_trace(
        [0, [1, 3]], [0, 3],
        [{"law_idx": 0, "path": [], "subst": {"0": 3}}],
        laws, 5, lemma_db=list_entry_db, cache=shared_vc,
    )
    inv_ev["json_list_lemma_db_entry_mc"] = {"status": st_mcb.value, "reason": rsn_mcb}

    # 16. Pre-poisoned raw dict passed as cache rejected cleanly (m-C fix)
    poisoned_dict = {"forged": (VerifyStatus.PROVED, "nf_equal")}
    st_mcc, rsn_mcc, _ = verify_rewrite_trace(
        [4, 3], [2, 3],
        [{"law_idx": 0, "path": [], "subst": {"0": 3}}],
        forged_only, 5, lemma_db=env_db, cache=poisoned_dict,
    )
    inv_ev["poisoned_raw_dict_cache_rejected_mc"] = {"status": st_mcc.value, "reason": rsn_mcc}

    # 17. Separate cyclic DAG check asserting explicit dag_cycle reason
    cyc_dag = {
        "2": {"left": 3, "right": 0, "key": [1, 0]},
        "3": {"left": 2, "right": 1, "key": [1, 0]},
    }
    _, dr_c, di_c, du_c = verify_sk_dag_nodes(cyc_dag, max_steps=1000)
    cyc_reasons = [x[1] for x in di_c]
    inv_ev["corrupted_dag_cycle"] = {
        "status": VerifyStatus.INVALID_EVIDENCE.value if (not dr_c and not du_c and "dag_cycle" in cyc_reasons) else "UNEXPECTED",
        "reason": "dag_cycle" if "dag_cycle" in cyc_reasons else (cyc_reasons[0] if cyc_reasons else None),
    }

    # 18. Separate dangling parent DAG check asserting explicit missing_parent reason
    dang_dag = {"4": {"left": 99, "right": 0, "key": [1, 0]}}
    _, dr_d, di_d, du_d = verify_sk_dag_nodes(dang_dag, max_steps=1000)
    dang_reasons = [x[1] for x in di_d]
    inv_ev["corrupted_dag_dangling_parent"] = {
        "status": VerifyStatus.INVALID_EVIDENCE.value if (not dr_d and not du_d and "missing_parent" in dang_reasons) else "UNEXPECTED",
        "reason": "missing_parent" if "missing_parent" in dang_reasons else (dang_reasons[0] if dang_reasons else None),
    }

    # --- Valid soundness & non-admission controls (3, incl. D1) ---
    # 1. Valid non-principal IPC instance SKK : (0->0)->(0->0) is PROVED by default (m4 fix)
    p_np, r_np, i_np, u_np = verify_ipc_lemma_library(np_ipc, require_principal=False)
    valid_snd["ipc_valid_non_principal_instance_m4"] = {
        "status": VerifyStatus.PROVED.value if (p_np == 1 and not r_np and not i_np and not u_np) else "UNEXPECTED",
        "reason": "proved_instance" if p_np == 1 else None,
    }

    # 2. infer_single_step_witness with lemma_db rejects forged PROVED law I x = K x (m1 fix)
    st_m1b, rsn_m1b, _, _ = infer_single_step_witness([4, 3], [2, 3], forged_only, 5, lemma_db=env_db)
    valid_snd["infer_witness_forged_proved_law_rejected_m1"] = {
        "status": st_m1b.value,
        "reason": rsn_m1b,
    }

    # 3. Deep nested K^k(I) DAG resolved PROVED when max_depth is sufficient (D1 fix)
    deep_dag = {
        "2": {"left": 1, "right": 0, "key": [2, 1]},  # SK = lam x0 x1. x1
        "3": {"left": 2, "right": 0, "key": [1, 0]},  # SKK = I = lam x0. x0
    }
    for k in range(1, 10):
        deep_dag[str(3 + k)] = {"left": 0, "right": 2 + k, "key": [1 + k, k]}
    dm_hi, dr_hi, di_hi, du_hi = verify_sk_dag_nodes(deep_dag, max_steps=1000, max_depth=64)
    valid_snd["deep_dag_node_resolved_high_max_depth_d1"] = {
        "status": VerifyStatus.PROVED.value if (not dr_hi and not di_hi and not du_hi and 12 in dm_hi) else "UNEXPECTED",
        "reason": "proved_within_depth" if (not dr_hi and not di_hi and not du_hi and 12 in dm_hi) else None,
    }

    # --- Divergence & resource-boundary controls (5, incl. m3 and D1) ---
    div = {}
    st_om, rsn_om = verify_open_equiv_db([0, 0], 4, env_db, max_steps=500)
    div["omega_self_application_vs_id"] = {"status": st_om.value, "reason": rsn_om}
    st_ml3, rsn_ml3 = verify_open_equiv_db([0, 3], 4, env_db, max_steps=500)
    div["m_applied_to_triple_self_applicator_vs_id"] = {"status": st_ml3.value, "reason": rsn_ml3}

    # DAG child of diverging parent Omega (m3 fix): 2=SK, 3=I, 4=SI=O, 5=SII=M, 6=MM=Omega, 7=K Omega
    unr_dag = {
        "2": {"left": 1, "right": 0, "key": [2, 1]},
        "3": {"left": 2, "right": 0, "key": [1, 0]},
        "4": {"left": 1, "right": 3, "key": [2, [1, [0, 1]]]},
        "5": {"left": 4, "right": 3, "key": [1, [0, 0]]},
        "6": {"left": 5, "right": 5, "key": [1, 0]},
        "7": {"left": 0, "right": 6, "key": [1, 0]},
    }
    _, dr_u, di_u, du_u = verify_sk_dag_nodes(unr_dag, max_steps=300)
    u_map = {eid: rsn for eid, rsn, _ in du_u}
    div["dag_child_of_unresolved_parent_m3"] = {
        "status": VerifyStatus.UNRESOLVED.value if (not dr_u and not di_u and u_map.get(7) == "unresolved_parent") else "UNEXPECTED",
        "reason": u_map.get(7),
    }

    # Deep DAG node at tight max_depth=5 hits normalize_db_depth and propagates unresolved_parent (D1 fix)
    _, dr_lo, di_lo, du_lo = verify_sk_dag_nodes(deep_dag, max_steps=1000, max_depth=5)
    lo_map = {eid: rsn for eid, rsn, _ in du_lo}
    ok_lo = (
        not dr_lo
        and not di_lo
        and lo_map.get(8) == "normalize_db_depth"
        and lo_map.get(9) == "unresolved_parent"
    )
    div["deep_dag_node_low_max_depth_d1"] = {
        "status": VerifyStatus.UNRESOLVED.value if ok_lo else "UNEXPECTED",
        "reason": lo_map.get(8),
    }

    # Open equivalence at tight max_depth=3 returns UNRESOLVED(lhs_db_depth) (D1 fix)
    k6i = [2, [2, [2, [2, [2, [2, 4]]]]]]
    st_dl, rsn_dl = verify_open_equiv_db(k6i, k6i, env_db, max_steps=500, max_depth=3)
    div["open_equiv_low_max_depth_d1"] = {"status": st_dl.value, "reason": rsn_dl}

    # --- Diverging contextual rewrites with live lemma_db + lemma_sk (2) ---
    div_rw = {}
    orig_a = [0, [1, [0, 0]]]
    rew_a = [0, [0, 0]]
    nf_a, nf_a_rsn = verify_open_equiv_db(orig_a, rew_a, env_db, max_steps=500)
    sr_a, sr_a_rsn, _ = verify_rewrite_trace(
        orig_a, rew_a, [{"law_idx": 0, "path": [], "subst": {"0": [0, 0]}}],
        laws, 5, lemma_db=env_db, lemma_sk=env_sk,
    )
    div_rw["M_T_omega_to_M_omega"] = {
        "nf_status": nf_a.value,
        "nf_reason": nf_a_rsn,
        "structural_status": sr_a.value,
        "structural_reason": sr_a_rsn,
    }

    orig_b = [[[1, [0, 0]], [2, ["V", 0]]], [0, 0]]
    rew_b = [[[2, ["V", 0]], [0, 0]], [0, 0]]
    nf_b_st, nf_b_rsn = verify_open_equiv_db(orig_b, rew_b, env_db, max_steps=500)
    sr_b, sr_b_rsn, _ = verify_rewrite_trace(
        orig_b, rew_b, [{"law_idx": 1, "path": [0], "subst": {"0": [0, 0], "1": ["V", 0]}}],
        laws, 5, lemma_db=env_db, lemma_sk=env_sk,
    )
    div_rw["T_omega_Kx0_to_Kx0_omega"] = {
        "nf_status": nf_b_st.value,
        "nf_reason": nf_b_rsn,
        "structural_status": sr_b.value,
        "structural_reason": sr_b_rsn,
    }

    return {
        "semantic_refuted": sem_ref,
        "invalid_evidence": inv_ev,
        "valid_soundness": valid_snd,
        "divergence_boundary": div,
        "diverging_context_rewrites": div_rw,
    }
