"""Standalone independent verifier for FKC-045 (ProtoMind Core v1.9.0).

Independence: this file never reads or imports `fkc045/run.py` or `fkc045/anatomy.py` (their bytes are
hashed for provenance only). Term algebra, the D2 canonical rule order, the D3 normaliser, D4
executability, D5 contribution (both directions), every witness replay, the revision replay including
the Phase-2 candidate list, the prospective join_r evaluation, statistics and verdicts are this file's
own code. protomind_core is used only for deterministic re-execution of the registered runs, the bounded
entailment search (gate S/L/NONE, 2-valued label re-checks), the semantic verifier (re-proofs) and the
E1 probes; `report["independence"]` lists every check by category.
"""

import argparse
import ast
import bisect
import dataclasses
import hashlib
import inspect
import itertools
import json
import math
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter
from fractions import Fraction
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import fkc044.verify as V44  # noqa: E402  (frozen FKC-044 verifier: generic helpers only)
import protomind_core as pm  # noqa: E402
import protomind_core.core as C  # noqa: E402
from protomind_core.verifier import (  # noqa: E402
    VerifyCache,
    VerifyStatus,
    dumps_strict_json,
    run_control_battery,
    verify_open_equiv_db,
    verify_rewrite_trace,
    verify_sk_dag_nodes,
)

FKC_DIR = Path(__file__).resolve().parent
REG_DIR = FKC_DIR / "registry"
GATE_NM = ("MEMBER", "DORMANT_MEMBER", "J", "EQ", "S")
GATE_MAT = ("L", "NONE", "U")
GATE_CLASSES = GATE_NM + GATE_MAT
EXP_ACTIONS = ("MAINTAIN_EXECUTABLE_EXPERIENCE", "REACTIVATE_EXECUTABLE_EXPERIENCE")
KNOWN_ACTIONS = set(V44.KNOWN_ACTIONS) | set(EXP_ACTIONS)
REMOVAL_ACTIONS = ("DELETE_JOINABLE", "DELETE_EQUIVALENT", "DELETE_ENTAILED_SHORT", "DORMANT_DELETE_NOW_SHORT")
PHASE_RANK = {"phase1_inter_reduce_sr": 0, "phase1_inter_reduce_bal": 1, "phase2_entailment": 2, "phase3_dormant_review": 3}
REVISION_MODES = ("revise_v17", "coherent")
FORBIDDEN_SOURCES = ("fkc045/run.py", "fkc045/anatomy.py")
BUDGETS = {}
FIVE = ("tested", "proved", "refuted", "invalid", "unresolved")
loads_strict, canon, sha_b, sha_f = V44.loads_strict, V44.canon, V44.sha_b, V44.sha_f


def configure(P):
    BUDGETS.clear()
    BUDGETS.update(P["evaluator_budgets"])
    V44.configure(P)


class Report:
    def __init__(self):
        self.mismatches, self.checks, self.limitations, self.timing = [], {}, [], {}

    def check(self, name, cond, loc, got=None, want=None):
        c = self.checks.setdefault(name, {"n": 0, "failed": 0})
        c["n"] += 1
        if not cond:
            c["failed"] += 1
            self.mismatches.append({"check": name, "location": loc, "recomputed": got, "expected": want})
        return bool(cond)

    def eq(self, name, got, want, loc):
        return self.check(name, got == want, loc, got, want)

    def near(self, name, got, want, loc, tol=1e-9):
        ok = isinstance(got, (int, float)) and isinstance(want, (int, float)) and abs(float(got) - float(want)) <= tol
        return self.check(name, ok, loc, got, want)

    def nonempty(self, name, coll, loc):
        return self.check(name, len(coll) > 0, loc, len(coll), ">0")

    def limit(self, text):
        if text not in self.limitations:
            self.limitations.append(text)


# ----------------------------------------------------------------------------------------------
# own term algebra (independent of protomind_core). Terms: int (tool index), ("V", k), (a, b).
# ----------------------------------------------------------------------------------------------
def T(x):
    if type(x) is int:
        return x
    if type(x) is list and len(x) == 2:
        if x[0] == "V":
            if type(x[1]) is not int:
                raise ValueError("bad variable")
            return ("V", x[1])
        return (T(x[0]), T(x[1]))
    raise ValueError(f"bad term {x!r}")


def J(t):
    if type(t) is int:
        return t
    if t[0] == "V":
        return ["V", t[1]]
    return [J(t[0]), J(t[1])]


def is_var(t):
    return type(t) is tuple and t[0] == "V"


def is_app(t):
    return type(t) is tuple and t[0] != "V"


def size(t):
    if is_app(t):
        return 1 + size(t[0]) + size(t[1])
    return 1


def tvars(t, out=None):
    out = set() if out is None else out
    if is_var(t):
        out.add(t[1])
    elif is_app(t):
        tvars(t[0], out)
        tvars(t[1], out)
    return out


def fmt(t):
    if type(t) is int:
        return str(t)
    if t[0] == "V":
        return f"v{t[1]}"
    return f"({fmt(t[0])},{fmt(t[1])})"


def key(l, r):
    return f"{fmt(l)}=={fmt(r)}"


def parse_key(k):
    a, b = k.split("==")
    l, r = T(V44.parse_term(a)), T(V44.parse_term(b))
    if key(l, r) != k:
        raise ValueError(f"key not canonical: {k}")
    return l, r


def skey(t):
    if type(t) is int:
        return (0, t)
    if t[0] == "V":
        return (1, t[1])
    return (2, skey(t[0]), skey(t[1]))


def sort_key(l, r, base):
    """DESIGN D2 canonical rule order (base: set of key strings)."""
    sl, sr = size(l), size(r)
    return (sl + sr, sl, sr, 0 if key(l, r) in base else 1, skey(l), skey(r))


def exp_sort_key(p):
    return (size(p[0]), size(p[1]), skey(p[0]), skey(p[1]))


def norm_law(l, r):
    mp = {}

    def ren(t):
        if type(t) is int:
            return t
        if t[0] == "V":
            if t[1] not in mp:
                mp[t[1]] = len(mp)
            return ("V", mp[t[1]])
        a = ren(t[0])
        return (a, ren(t[1]))

    a = ren(l)
    return a, ren(r), len(mp)


def orient(l, r):
    if l == r:
        return None
    sl, sr = size(l), size(r)
    vl, vr = tvars(l), tvars(r)
    if sl > sr and vr <= vl:
        return norm_law(l, r)
    if sr > sl and vl <= vr:
        return norm_law(r, l)
    if sl == sr and vl == vr:
        kl, kr = skey(l), skey(r)
        if kl > kr:
            return norm_law(l, r)
        if kr > kl:
            return norm_law(r, l)
    return None


def has_prim_ks(t, teids):
    if type(t) is int:
        return t < 0 or t >= len(teids) or int(teids[t]) < 2
    if t[0] == "V":
        return False
    return has_prim_ks(t[0], teids) or has_prim_ks(t[1], teids)


def match(p, t, env):
    if type(p) is int:
        return type(t) is int and p == t
    if p[0] == "V":
        v = p[1]
        if v in env:
            return env[v] == t
        env[v] = t
        return True
    if type(t) is tuple and t[0] != "V":
        return match(p[0], t[0], env) and match(p[1], t[1], env)
    return False


def subst(p, env):
    if type(p) is int:
        return p
    if p[0] == "V":
        return env[p[1]]
    return (subst(p[0], env), subst(p[1], env))


def get_at(t, path):
    for b in path:
        if not is_app(t) or b not in (0, 1) or type(b) is not int:
            return None
        t = t[b]
    return t


def put_at(t, path, v):
    if not path:
        return v
    b = path[0]
    if not is_app(t) or b not in (0, 1):
        return None
    sub = put_at(t[b], path[1:], v)
    if sub is None:
        return None
    return (sub, t[1]) if b == 0 else (t[0], sub)


def spine(t):
    n = 0
    while is_app(t):
        t = t[0]
        n += 1
    return (t if type(t) is int else None), n


def nonvar_subterms(t, out):
    if is_var(t):
        return
    out.append(t)
    if is_app(t):
        nonvar_subterms(t[0], out)
        nonvar_subterms(t[1], out)


def apply_step(term, st):
    """One embedded step {rule_lhs, rule_rhs, path, direction, to}; returns the new term or None."""
    d = st.get("direction", "fwd")
    rl, rr = T(st["rule_lhs"]), T(st["rule_rhs"])
    if d == "fwd":
        src, dst = rl, rr
    elif d == "bwd":
        src, dst = rr, rl
    else:
        return None
    sub = get_at(term, list(st["path"]))
    if sub is None:
        return None
    env = {}
    if not match(src, sub, env):
        return None
    try:
        new = put_at(term, list(st["path"]), subst(dst, env))
    except KeyError:
        return None
    if new is None or ("to" in st and new != T(st["to"])):
        return None
    return new


def replay(start, steps, red, bal=None, forbid=None, bwd_ok=True):
    """Own replay. Reducing rules forward only; balanced rules both directions when `bal` is given.
    `red`/`bal`: key -> (lhs, rhs) tuples. Returns (term, reason)."""
    cur = start
    for st in steps:
        rl, rr = T(st["rule_lhs"]), T(st["rule_rhs"])
        rk = key(rl, rr)
        if forbid is not None and rk == forbid:
            return None, "self_rule"
        d = st.get("direction", "fwd")
        in_red, in_bal = rk in red, bal is not None and rk in bal
        if d == "fwd":
            if not (in_red or in_bal):
                return None, "rule_absent:" + rk
        elif d == "bwd":
            if not (bwd_ok and in_bal):
                return None, "bwd_rule_absent:" + rk
        else:
            return None, "bad_direction"
        if in_red and not in_bal and not size(rl) > size(rr):
            return None, "non_reducing_rule_in_reducing_pool:" + rk
        if in_bal and not in_red and size(rl) != size(rr):
            return None, "non_balanced_rule_in_balanced_pool:" + rk
        nxt = apply_step(cur, st)
        if nxt is None:
            return None, "step_not_applicable"
        cur = nxt
    return cur, "ok"


def rule_keys_of(steps):
    return {key(T(s["rule_lhs"]), T(s["rule_rhs"])) for s in steps}


# ----------------------------------------------------------------------------------------------
# own D3 normaliser, D4 executability and D5 contribution (independent of protomind_core)
# ----------------------------------------------------------------------------------------------
_MISS = object()


class NF:
    """Leftmost-outermost bounded normaliser over a priority list of reducing rules (DESIGN D3): at each
    position from the root the highest-priority rule whose lhs matches is applied; up to `steps` steps.
    `extra=(lhs, rhs, prio)` inserts one rule before every rule of index >= prio; `skip` disables one
    index; `kill` disables an index permanently."""

    def __init__(self, pairs, steps):
        self.pairs = list(pairs)
        self.steps = int(steps)
        self.dead = set()
        self.by_sig, self.wild = {}, []
        for i, (l, _r) in enumerate(self.pairs):
            h, n = spine(l)
            if h is None:
                self.wild.append((n, i))
            else:
                self.by_sig.setdefault((h, n), []).append(i)
        self._cands = {}
        self.memo = {}
        self.pcache = {}

    def kill(self, i):
        self.dead.add(i)
        self.memo, self.pcache = {}, {}

    def cands(self, t):
        sig = spine(t)
        c = self._cands.get(sig)
        if c is None:
            h, m = sig
            lst = [i for n, i in self.wild if n <= m]
            if h is not None:
                lst += self.by_sig.get((h, m), [])
            c = sorted(lst)
            self._cands[sig] = c
        return c

    def _root(self, t, extra, skip):
        pending = extra is not None
        for i in self.cands(t):
            if pending and i >= extra[2]:
                pending = False
                env = {}
                if match(extra[0], t, env):
                    return subst(extra[1], env), -1
            if i == skip or i in self.dead:
                continue
            env = {}
            if match(self.pairs[i][0], t, env):
                return subst(self.pairs[i][1], env), i
        if pending:
            env = {}
            if match(extra[0], t, env):
                return subst(extra[1], env), -1
        return None

    def step(self, t, extra=None, skip=-1, memo=None):
        memo = self.memo if memo is None else memo
        hit = memo.get(t, _MISS)
        if hit is not _MISS:
            return hit
        r = self._root(t, extra, skip)
        if r is not None:
            res = (r[0], r[1], ())
        elif is_app(t):
            sub = self.step(t[0], extra, skip, memo)
            if sub is not None:
                res = ((sub[0], t[1]), sub[1], (0,) + sub[2])
            else:
                sub = self.step(t[1], extra, skip, memo)
                res = None if sub is None else ((t[0], sub[0]), sub[1], (1,) + sub[2])
        else:
            res = None
        memo[t] = res
        return res

    def path(self, t, extra=None, skip=-1, memo=None):
        """(normal form, used rule indices (-1 = extra), terms on the path, steps [(rid, path, to)])."""
        plain = extra is None and skip < 0
        if plain:
            hit = self.pcache.get(t)
            if hit is not None:
                return hit
            memo = None
        elif memo is None:
            memo = {}
        cur, used, terms, steps = t, set(), [t], []
        for _ in range(self.steps):
            r = self.step(cur, extra, skip, memo)
            if r is None:
                break
            cur = r[0]
            used.add(r[1])
            terms.append(cur)
            steps.append((r[1], r[2], cur))
        res = (cur, frozenset(used), tuple(terms), tuple(steps))
        if plain:
            self.pcache[t] = res
        return res

    def rule(self, rid, extra=None):
        return (extra[0], extra[1]) if rid < 0 else self.pairs[rid]


class Coverage:
    """Own incremental executability of ground relations G under a reducing rule list (DESIGN D4/D5).
    Removing an index can only change relations whose path selected it; adding a rule can only change
    relations with a path term having a subterm its lhs matches (both follow from D3)."""

    def __init__(self, pairs, relations, steps):
        self.nf = NF(pairs, steps)
        self.rel = list(relations)
        n = len(self.rel)
        self.expl, self.used, self.terms, self.users = [False] * n, [frozenset()] * n, [()] * n, {}
        for g in range(n):
            self._set(g)
        self._subidx = None

    def _set(self, g):
        for rid in self.used[g]:
            self.users.get(rid, set()).discard(g)
        a, b = self.rel[g]
        na, ua, ta, _ = self.nf.path(a)
        nb, ub, tb, _ = self.nf.path(b)
        self.expl[g] = na == nb
        self.used[g] = ua | ub
        for rid in self.used[g]:
            self.users.setdefault(rid, set()).add(g)
        self.terms[g] = ta + tb

    def remove(self, i):
        self.nf.kill(i)
        self._subidx = None
        for g in sorted(self.users.get(i, ())):
            self._set(g)

    def contrib_remove(self, i):
        for g in sorted(self.users.get(i, ())):
            if not self.expl[g]:
                continue
            a, b = self.rel[g]
            memo = {}
            if self.nf.path(a, skip=i, memo=memo)[0] != self.nf.path(b, skip=i, memo=memo)[0]:
                return g
        return None

    def contrib_add(self, l, r, prio):
        if self._subidx is None:
            idx = {}
            for g in range(len(self.rel)):
                if self.expl[g]:
                    continue
                subs, seen = [], set()
                for term in self.terms[g]:
                    nonvar_subterms(term, subs)
                for s in subs:
                    if s in seen:
                        continue
                    seen.add(s)
                    idx.setdefault(spine(s), {}).setdefault(s, set()).add(g)
            self._subidx = idx
        h, n = spine(l)
        buckets = [self._subidx.get((h, n), {})] if h is not None else [bk for (hh, m), bk in self._subidx.items() if m >= n]
        gs = set()
        for bk in buckets:
            for s, gset in bk.items():
                if match(l, s, {}):
                    gs |= gset
        extra = (l, r, int(prio))
        for g in sorted(gs):
            a, b = self.rel[g]
            memo = {}
            if self.nf.path(a, extra=extra, memo=memo)[0] == self.nf.path(b, extra=extra, memo=memo)[0]:
                return g
        return None


def naive_executable(pairs, relations, steps):
    """Fresh-normaliser reference: the set of executable relation indices (no incremental filtering)."""
    nf = NF(pairs, steps)
    return {g for g, (a, b) in enumerate(relations) if nf.path(a)[0] == nf.path(b)[0]}


def _trace_equal(wsteps, mine, nf, extra=None):
    if len(wsteps) != len(mine):
        return False
    for w, (rid, pth, to) in zip(wsteps, mine):
        rl, rr = nf.rule(rid, extra)
        if w.get("direction", "fwd") != "fwd" or T(w["rule_lhs"]) != rl or T(w["rule_rhs"]) != rr \
                or list(w["path"]) != list(pth) or T(w["to"]) != to:
            return False
    return True


def check_remove_witness(cov, i, wit, gset):
    """D6 removal witness of rule index i of `cov`, recomputed with the own normaliser."""
    if not isinstance(wit, dict) or wit.get("kind") != "EXPERIENCE_REMOVE":
        return "kind"
    try:
        a, b = T(wit["relation_lhs"]), T(wit["relation_rhs"])
        if (a, b) not in gset:
            return "relation_not_in_experience"
        na, ua, _, sa = cov.nf.path(a)
        nb, ub, _, sb = cov.nf.path(b)
        if na != nb:
            return "relation_not_executable_with_rule"
        if not (T(wit["left_nf"]) == T(wit["base_left_nf"]) == na and T(wit["right_nf"]) == T(wit["base_right_nf"]) == nb):
            return "recorded_nf_differs_from_own_normaliser"
        if i not in ua | ub:
            return "rule_unused"
        if not (_trace_equal(wit["left_trace"], sa, cov.nf) and _trace_equal(wit["right_trace"], sb, cov.nf)):
            return "trace_differs_from_own_normaliser"
        memo = {}
        wa, wb = cov.nf.path(a, skip=i, memo=memo)[0], cov.nf.path(b, skip=i, memo=memo)[0]
        if T(wit["without_left_nf"]) != wa or T(wit["without_right_nf"]) != wb:
            return "without_nf_differs_from_own_normaliser"
        if wa == wb:
            return "joined_without_rule"
    except (KeyError, TypeError, ValueError) as exc:
        return f"malformed:{exc}"
    return "ok"


def check_add_witness(cov, l, r, prio, wit, gset):
    """D6 addition witness of candidate (l, r) at priority prio, recomputed with the own normaliser."""
    if not isinstance(wit, dict) or wit.get("kind") != "EXPERIENCE_ADD":
        return "kind"
    try:
        a, b = T(wit["relation_lhs"]), T(wit["relation_rhs"])
        if (a, b) not in gset:
            return "relation_not_in_experience"
        n0a, n0b = cov.nf.path(a)[0], cov.nf.path(b)[0]
        if T(wit["base_left_nf"]) != n0a or T(wit["base_right_nf"]) != n0b:
            return "base_nf_differs_from_own_normaliser"
        if n0a == n0b:
            return "joined_before"
        extra = (l, r, int(prio))
        memo = {}
        na, ua, _, sa = cov.nf.path(a, extra=extra, memo=memo)
        nb, ub, _, sb = cov.nf.path(b, extra=extra, memo=memo)
        if not (na == nb == T(wit["left_nf"]) == T(wit["right_nf"])):
            return "not_joined_or_nf_differs_from_own_normaliser"
        if -1 not in ua | ub:
            return "rule_unused"
        if not (_trace_equal(wit["left_trace"], sa, cov.nf, extra) and _trace_equal(wit["right_trace"], sb, cov.nf, extra)):
            return "trace_differs_from_own_normaliser"
    except (KeyError, TypeError, ValueError) as exc:
        return f"malformed:{exc}"
    return "ok"


class Pool:
    """A gate/theory snapshot: reducing laws in canonical order (D2), balanced laws, own normaliser."""

    def __init__(self, red_pairs, bal_pairs, base, steps):
        self.base = set(base)
        red = sorted(red_pairs, key=lambda p: sort_key(p[0], p[1], self.base))
        self.red_list = red
        self.red_sort = [sort_key(l, r, self.base) for l, r in red]
        self.bal_list = sorted(bal_pairs, key=lambda p: sort_key(p[0], p[1], self.base))
        self.red = {key(l, r): (l, r) for l, r in red}
        self.bal = {key(l, r): (l, r) for l, r in self.bal_list}
        self.keys = set(self.red) | set(self.bal)
        self.nf = NF(red, steps)
        self.steps = int(steps)
        self._cov = None
        self._entailment_index = None

    @classmethod
    def from_keys(cls, keys, base, steps):
        red, bal = [], []
        for k in keys:
            l, r = parse_key(k)
            (red if size(l) > size(r) else bal).append((l, r))
        return cls(red, bal, base, steps)

    def prio(self, l, r):
        return bisect.bisect_left(self.red_sort, sort_key(l, r, self.base))

    def coverage(self, relations):
        if self._cov is None:
            self._cov = Coverage(self.red_list, relations, self.steps)
        return self._cov


    def immediate_class(self, l, r, dormant):
        k = key(l, r)
        if k in self.keys:
            return "MEMBER"
        if k in dormant:
            return "DORMANT_MEMBER"
        nl, nr = self.nf.path(l)[0], self.nf.path(r)[0]
        if nl == nr:
            return "J"
        ori = orient(nl, nr)
        if ori is not None and key(*ori[:2]) in self.keys:
            return "EQ"
        return None

    def bounded_class(self, l, r, acc):
        if self._entailment_index is None:
            red = [(J(a), J(b)) for a, b in self.red_list]
            bal = [(J(a), J(b)) for a, b in self.bal_list]
            self._entailment_index = red, bal, C.build_entailment_index(red, bal, allow_expanding_steps=False)
        red, bal, index = self._entailment_index
        res = C.check_equational_entailment(
            J(l), J(r), red, bal, index=index, max_nodes=int(acc["max_nodes"]),
            max_term_size=int(acc["max_term_size"]), fwd_rewrite_steps=self.steps,
            allow_expanding_steps=False, enable_countermodel=False)
        if res["status"] != "ENTAILED_VERIFIED":
            return "NONE"
        return "S" if len(res["left_steps"]) + len(res["right_steps"]) <= acc["short_steps"] else "L"


def replay_gate_witness(l, r, cls, wit, pool, dorm_keys, acc, gset=None):
    """Own replay of an AccessibilityGate decision record (classes MEMBER..NONE and U) against `pool`."""
    if cls not in GATE_CLASSES:
        return False, "unknown_class"
    immediate = pool.immediate_class(l, r, dorm_keys)
    if (immediate is not None and immediate != cls) or (immediate is None and cls in ("MEMBER", "DORMANT_MEMBER", "J", "EQ")):
        return False, f"immediate_gate_class:{immediate}_vs_{cls}"
    if cls == "NONE":
        if wit is not None:
            return False, "none_with_witness"
        bounded = pool.bounded_class(l, r, acc)
        return bounded == "NONE", f"bounded_gate_class:{bounded}_vs_NONE"
    if cls == "U":
        if gset is None:
            return False, "U_without_experience"
        if not size(r) < size(l):
            return False, "U_not_reducing"
        ent = wit.get("entailment") if isinstance(wit, dict) else None
        if not isinstance(ent, dict) or ent.get("kind") != "S":
            return False, "U_without_class_S_entailment_witness"
        ok_s, why_s = replay_gate_witness(l, r, "S", ent, pool, dorm_keys, acc)
        if not ok_s:
            return False, "U_entailment:" + why_s
        why = check_add_witness(pool.coverage(gset["list"]), l, r, pool.prio(l, r), wit, gset["set"])
        return why == "ok", why
    if not isinstance(wit, dict) or wit.get("kind") != cls:
        return False, "witness_kind_mismatch"
    k = key(l, r)
    if cls == "MEMBER":
        return k in pool.keys, "member_absent"
    if cls == "DORMANT_MEMBER":
        return (k in set(dorm_keys) and k not in pool.keys), "dormant_member_absent"
    if k in pool.keys:
        return False, "claimed_non_member_is_member"
    rw = int(acc["rw_steps"])
    if cls in ("J", "EQ"):
        lt, rt = wit["left_trace"], wit["right_trace"]
        if len(lt) > rw or len(rt) > rw:
            return False, "trace_longer_than_rw_steps"
        ln, m1 = replay(l, lt, pool.red, None)
        rn, m2 = replay(r, rt, pool.red, None)
        if ln is None or rn is None:
            return False, f"trace:{m1}/{m2}"
        na, _, _, sa = pool.nf.path(l)
        nb, _, _, sb = pool.nf.path(r)
        if not (_trace_equal(lt, sa, pool.nf) and _trace_equal(rt, sb, pool.nf)):
            return False, "trace_differs_from_own_normaliser"
        if cls == "J":
            return (ln == rn == T(wit["meeting_term"])), "j_not_joined"
        if ln == rn or ln != T(wit["left_nf"]) or rn != T(wit["right_nf"]):
            return False, "eq_nf_mismatch"
        ori = orient(ln, rn)
        if ori is None or ori[0] != T(wit["oriented_lhs"]) or ori[1] != T(wit["oriented_rhs"]):
            return False, "eq_orientation_mismatch"
        return (key(ori[0], ori[1]) in pool.keys), "eq_target_absent"
    ls, rs = wit["left_steps"], wit["right_steps"]
    n = len(ls) + len(rs)
    if (cls == "S") != (n <= int(acc["short_steps"])) or n == 0:
        return False, f"step_count_{n}_vs_class_{cls}"
    ln, m1 = replay(l, ls, pool.red, pool.bal)
    rn, m2 = replay(r, rs, pool.red, pool.bal)
    if ln is None or rn is None:
        return False, f"steps:{m1}/{m2}"
    if not (ln == rn == T(wit["meeting_term"])):
        return False, "steps_not_meeting"
    for st in list(ls) + list(rs):
        if size(T(st["to"])) > int(acc["max_term_size"]):
            return False, "term_size_bound_exceeded"
    bounded = pool.bounded_class(l, r, acc)
    if bounded != cls:
        return False, f"bounded_gate_class:{bounded}_vs_{cls}"
    return True, "ok"


def gate_record_identity(record):
    return record["op"], record["round"], key(T(record["lhs"]), T(record["rhs"]))


def check_experience_decision_coverage(rep, gate, loc):
    samples, decisions, counts = gate["witness_samples"], gate["experience_decisions"], gate["counts_by_op"]
    recorded = [gate_record_identity(row) for row in decisions]
    rep.check("experience_decision_keys_unique", len({k for _, _, k in recorded}) == len(recorded), loc)
    recorded_s = {gate_record_identity(row) for row in decisions if row["class"] == "S"}
    sampled_balanced_s = Counter()
    for row in samples:
        if row["class"] == "S":
            identity = gate_record_identity(row)
            if size(T(row["lhs"])) > size(T(row["rhs"])):
                rep.check("sampled_reducing_s_in_experience_decisions", identity in recorded_s,
                          f"{loc}/expansion/{identity[2]}")
            else:
                sampled_balanced_s[row["op"]] += 1
    s_by_op = Counter(op for op, _, _ in recorded_s)
    balanced = gate.get("balanced_short_by_op")
    if not rep.check("balanced_short_operator_coverage", isinstance(balanced, dict) and set(balanced) == set(counts),
                     loc, sorted(balanced) if isinstance(balanced, dict) else balanced, sorted(counts)):
        return
    for op, classes in counts.items():
        ploc = f"{loc}/{op}"
        nb, total = balanced[op], classes.get("S", 0)
        valid_balanced = rep.check("balanced_short_count_valid", type(nb) is int and nb >= 0, ploc, nb)
        valid_total = rep.check("gate_short_count_valid", type(total) is int and total >= 0, ploc, total)
        if valid_balanced:
            rep.check("sampled_balanced_s_within_count", sampled_balanced_s[op] <= nb, ploc, sampled_balanced_s[op], nb)
        if valid_balanced and valid_total:
            rep.eq("reducing_s_ledger_coverage", s_by_op[op] + nb, total, ploc)


# ----------------------------------------------------------------------------------------------
# sequential revision replay (own), incl. the Phase-2 candidate list and both sides of the experience rule
# ----------------------------------------------------------------------------------------------
def own_rewrite_list(term, rules, max_steps):
    """First-match-in-list leftmost-outermost rewriting (rules: list of (lhs, rhs))."""
    nf = NF(rules, max_steps)
    return nf.path(term)[0]


def replay_revision(audit, ctx):
    """ctx: acc, base (set of key strings), arm (arm_cfg dict), experience (list of relation tuples or None),
    ldb (lemma db or None), teids, hit_free, max_cands. Returns a result dict; never raises on bad evidence."""
    acc, arm = ctx["acc"], ctx["arm"]
    short_steps, rw = int(acc["short_steps"]), int(acc["rw_steps"])
    bset = set(ctx["base"])
    G = ctx["experience"]
    gset = None if G is None else set(G)
    teids = ctx["teids"]
    examined_in = set(audit["examined_keys_in"])
    p2 = {"cands": [], "pos": 0, "deferred": 0, "skipped": 0, "laws": None}
    maint_keys, react_keys = set(), []
    pairs = lambda lst: {key(T(l), T(r)): (T(l), T(r)) for l, r in lst}  # noqa: E731
    alive_sr, alive_bal = pairs(audit["input_sr"]), pairs(audit["input_bal"])
    in_dsr, in_dbal = pairs(audit["input_dorm_sr"]), pairs(audit["input_dorm_bal"])
    sr_order, bal_order = list(alive_sr), []
    nd_sr, nd_bal, promoted = {}, {}, {}
    sr_frozen = None
    st = {"p2": False, "p3": False, "out_dsr": None, "out_dbal": None}
    deleted, fails, removed_info = set(), [], {}
    exp = {"witnesses": 0, "witness_failures": 0, "negative_checked": 0, "negative_violations": 0,
           "maintain": 0, "reactivate": 0, "decision_keys": set()}
    mods = {"total": 0, "dag_ok": 0, "dag_fail": 0, "replay_sound": 0}
    recheck = {"p2": 0, "p3": 0}
    bad_epi, last_rank = 0, -1
    log_counts = Counter()
    dag_cache = {}
    cov = {"p2": None, "pos": {}, "p3": None}

    def p3_cov():
        if cov["p3"] is None:
            cov["p3"] = Pool([alive_sr[k] for k in alive_sr], [], bset, rw)
            cov["p3"].coverage(G)
        return cov["p3"]

    def enter_p2():
        if st["p2"]:
            return
        for k, v in promoted.items():
            alive_sr[k] = v
            sr_order.append(k)
        promoted.clear()
        st["p2"] = True
        laws = [("sr", k, l, r) for k, (l, r) in alive_sr.items()] + [("bal", k, l, r) for k, (l, r) in alive_bal.items()]
        laws.sort(key=lambda x: sort_key(x[2], x[3], bset))
        p2["laws"] = laws
        if not arm["phase2"]:
            return
        idxs = range(len(laws) - 1, -1, -1) if arm["order"] == "largest_first" else range(len(laws))
        cands = [laws[i][1] for i in idxs if not (audit["phase2_exclude_base"] and laws[i][1] in bset)]
        if audit["phase2_examined_memory"]:
            n_all = len(cands)
            cands = [k for k in cands if k not in examined_in]
            p2["skipped"] = n_all - len(cands)
        mc = int(ctx["max_cands"])
        p2["deferred"] = max(0, len(cands) - mc)
        p2["cands"] = cands[:mc]
        sr_order[:] = [x[1] for x in laws if x[0] == "sr"]
        if G is not None:
            srl = [(x[1], x[2], x[3]) for x in laws if x[0] == "sr"]
            cov["pos"] = {k: n for n, (k, _l, _r) in enumerate(srl)}
            cov["p2"] = Coverage([(l, r) for _k, l, r in srl], G, rw)

    def enter_p3():
        enter_p2()
        if st["p3"]:
            return
        st["out_dsr"], st["out_dbal"] = dict(nd_sr), dict(nd_bal)
        st["p3"] = True
        bal_order[:] = sorted(alive_bal, key=lambda k: sort_key(alive_bal[k][0], alive_bal[k][1], bset))
        if p2["pos"] != len(p2["cands"]):
            fails.append((-1, f"p2_candidates_omitted:logged_{p2['pos']}_expected_{len(p2['cands'])}"))
        sc = audit["summary_counts"]
        for kk, mine in (("phase2_examined", len(p2["cands"])), ("phase2_deferred_budget", p2["deferred"]),
                         ("phase2_skipped_previously_examined", p2["skipped"])):
            if sc.get(kk) != mine:
                fails.append((-1, f"summary_{kk}:{sc.get(kk)}_vs_{mine}"))

    def reprove(nl, nr):
        if ctx["ldb"] is None:
            return None
        k = key(nl, nr)
        if k not in dag_cache:
            s, _ = verify_open_equiv_db(J(nl), J(nr), ctx["ldb"], **BUDGETS["law_reproof"])
            dag_cache[k] = s == VerifyStatus.PROVED
        return dag_cache[k]

    def modify_ok(i, ev, ln, rn):
        mods["total"] += 1
        ori = orient(ln, rn)
        nl, nr = T(ev["new_lhs"]), T(ev["new_rhs"])
        if ori is None or ori[0] != nl or ori[1] != nr:
            fails.append((i, "modify_orientation_mismatch"))
            return False
        if not ev.get("revision_parents") or has_prim_ks(nl, teids) or has_prim_ks(nr, teids):
            fails.append((i, "modify_parents_or_primitive_ks"))
            return False
        par = [(T(p[0]), T(p[1])) for p in ev["revision_parents"]]
        orig = (T(ev["orig_lhs"]), T(ev["orig_rhs"]))
        if par[0] != orig:
            fails.append((i, "modify_first_parent_not_original"))
            return False
        if {key(a, b) for a, b in par} != rule_keys_of(list(ev["left_trace"]) + list(ev["right_trace"])) | {key(*orig)}:
            fails.append((i, "modify_parents_do_not_match_trace_rules"))
            return False
        rp = reprove(nl, nr)
        if rp is None:
            mods["replay_sound"] += 1
        elif rp:
            mods["dag_ok"] += 1
        else:
            mods["dag_fail"] += 1
            fails.append((i, "modify_reproof_failed"))
            return False
        return True

    def entail_replay(i, ev, ol, orr, ok, tag):
        ln, m1 = replay(ol, ev["left_steps"], alive_sr, alive_bal, forbid=ok)
        rn, m2 = replay(orr, ev["right_steps"], alive_sr, alive_bal, forbid=ok)
        if ln is None or rn is None or ln != rn or ln != T(ev["meeting_term"]):
            fails.append((i, f"{tag}_entail:{m1}/{m2}"))
            return None
        n = len(ev["left_steps"]) + len(ev["right_steps"])
        if n == 0 or n != int(ev["entailment_steps"]):
            fails.append((i, f"{tag}_step_count_field"))
            return None
        return n

    for i, ev in enumerate(audit["decision_log"]):
        try:
            ph, act = ev["phase"], ev["action"]
            log_counts[act] += 1
            if ev.get("epistemic_status") in ("REFUTED", "INVALID_EVIDENCE"):
                bad_epi += 1
            rank = PHASE_RANK.get(ph)
            if rank is None or rank < last_rank:
                fails.append((i, "phase_order"))
                continue
            last_rank = rank
            if ("experience_witness" in ev) != (act in EXP_ACTIONS):
                fails.append((i, "experience_witness_field_vs_action"))
                exp["witness_failures"] += 1
            if act in EXP_ACTIONS and G is None:
                fails.append((i, "experience_action_without_experience"))
                continue
            ol, orr = T(ev["orig_lhs"]), T(ev["orig_rhs"])
            ok = key(ol, orr)
            if ph in ("phase1_inter_reduce_sr", "phase1_inter_reduce_bal"):
                is_sr = ph == "phase1_inter_reduce_sr"
                if not is_sr and sr_frozen is None:
                    sr_frozen = dict(alive_sr)
                if ok not in (alive_sr if is_sr else alive_bal):
                    fails.append((i, "orig_not_alive"))
                    continue
                pool = alive_sr if is_sr else sr_frozen
                ln, m1 = replay(ol, ev["left_trace"], pool, None, forbid=ok if is_sr else None)
                rn, m2 = replay(orr, ev["right_trace"], pool, None, forbid=ok if is_sr else None)
                if ln is None or rn is None or (not ev["left_trace"] and not ev["right_trace"]):
                    fails.append((i, f"p1_trace:{m1}/{m2}"))
                    continue
                rk = rule_keys_of(list(ev["left_trace"]) + list(ev["right_trace"]))
                if act == "DELETE_JOINABLE":
                    if ln != rn:
                        fails.append((i, "p1_not_joinable"))
                        continue
                    (alive_sr if is_sr else alive_bal).pop(ok)
                    deleted.add(ok)
                    removed_info[ok] = (act, rk)
                elif act == "DELETE_EQUIVALENT":
                    ori = orient(ln, rn)
                    if ori is None:
                        fails.append((i, "p1_equiv_orient_none"))
                        continue
                    nk = key(ori[0], ori[1])
                    present = (nk in alive_sr or nk in alive_bal) if is_sr else (nk in sr_frozen or nk in promoted or nk in alive_bal)
                    if nk == ok or not present:
                        fails.append((i, "p1_equiv_target_absent"))
                        continue
                    (alive_sr if is_sr else alive_bal).pop(ok)
                    deleted.add(ok)
                    removed_info[ok] = (act, rk | {nk})
                elif act in (("MODIFY_SR_TO_SR", "MODIFY_SR_TO_BAL") if is_sr else ("MODIFY_BAL_TO_SR", "MODIFY_BAL_TO_BAL")):
                    if not modify_ok(i, ev, ln, rn):
                        continue
                    nl, nr = T(ev["new_lhs"]), T(ev["new_rhs"])
                    nk = key(nl, nr)
                    dup = (nk in alive_sr or nk in alive_bal) if is_sr else (nk in sr_frozen or nk in promoted or nk in alive_bal)
                    if dup:
                        fails.append((i, "p1_modify_duplicate"))
                        continue
                    to_sr = act.endswith("_TO_SR")
                    if to_sr and not size(nr) < size(nl):
                        fails.append((i, "modify_not_reducing"))
                        continue
                    if not to_sr and size(nr) != size(nl):
                        fails.append((i, "modify_not_balanced"))
                        continue
                    if is_sr:
                        pos = sr_order.index(ok)
                        alive_sr.pop(ok)
                        if to_sr:
                            alive_sr[nk] = (nl, nr)
                            sr_order[pos] = nk
                        else:
                            sr_order.pop(pos)
                            alive_bal[nk] = (nl, nr)
                    else:
                        alive_bal.pop(ok)
                        (promoted if to_sr else alive_bal)[nk] = (nl, nr)
                    removed_info[ok] = (act, rk | {nk})
                else:
                    fails.append((i, f"unknown_p1_action:{act}"))
                if is_sr and ok not in alive_sr and ok in sr_order:
                    sr_order.remove(ok)
            elif ph == "phase2_entailment":
                enter_p2()
                kind = ev["kind"]
                pool = alive_sr if kind == "sr" else alive_bal if kind == "bal" else None
                if pool is None or ok not in pool:
                    fails.append((i, "p2_orig_not_alive"))
                    continue
                if p2["pos"] >= len(p2["cands"]) or p2["cands"][p2["pos"]] != ok:
                    fails.append((i, "p2_event_not_next_candidate"))
                p2["pos"] += 1
                hc = int(ev["online_hit_count"])
                if ctx["hit_free"] and hc != 0:
                    fails.append((i, "p2_hit_count_without_feedback"))
                if act == "MAINTAIN_ENTAILED_SHORTCUT" and hc <= 0:
                    fails.append((i, "p2_shortcut_without_hits"))
                if act in ("DELETE_ENTAILED_SHORT", "DEACTIVATE_ENTAILED_COSTLY", "MAINTAIN_EXECUTABLE_EXPERIENCE") and hc != 0:
                    fails.append((i, "p2_hit_count_nonzero_for_action"))
                if act.startswith("MAINTAIN"):
                    maint_keys.add(ok)
                if act in ("DELETE_ENTAILED_SHORT", "DEACTIVATE_ENTAILED_COSTLY", "MAINTAIN_ENTAILED_SHORTCUT", "MAINTAIN_EXECUTABLE_EXPERIENCE"):
                    n = entail_replay(i, ev, ol, orr, ok, "p2")
                    if n is None:
                        continue
                    if (act == "DELETE_ENTAILED_SHORT" and n > short_steps) or (act == "DEACTIVATE_ENTAILED_COSTLY" and n <= short_steps):
                        fails.append((i, "p2_step_count_vs_action"))
                        continue
                    cv = cov["p2"]
                    if act == "MAINTAIN_EXECUTABLE_EXPERIENCE":
                        exp["witnesses"] += 1
                        exp["maintain"] += 1
                        exp["decision_keys"].add(ok)
                        if kind != "sr":
                            exp["witness_failures"] += 1
                            fails.append((i, "p2_experience_not_sr"))
                            continue
                        idx = cov["pos"][ok]
                        why = check_remove_witness(cv, idx, ev.get("experience_witness"), gset)
                        if why != "ok":
                            exp["witness_failures"] += 1
                            fails.append((i, "p2_experience_witness:" + why))
                        elif cv.contrib_remove(idx) is None:
                            exp["witness_failures"] += 1
                            fails.append((i, "p2_experience_no_own_contribution"))
                        continue
                    if G is not None and kind == "sr" and hc == 0 and act in ("DELETE_ENTAILED_SHORT", "DEACTIVATE_ENTAILED_COSTLY"):
                        exp["negative_checked"] += 1
                        g = cv.contrib_remove(cov["pos"][ok])
                        if g is not None:
                            exp["negative_violations"] += 1
                            fails.append((i, f"p2_removed_law_contributes_on_removal:{key(*G[g])}"))
                    rk = rule_keys_of(list(ev["left_steps"]) + list(ev["right_steps"]))
                    if act == "DELETE_ENTAILED_SHORT":
                        pool.pop(ok)
                        deleted.add(ok)
                        removed_info[ok] = (act, rk)
                    elif act == "DEACTIVATE_ENTAILED_COSTLY":
                        (nd_sr if kind == "sr" else nd_bal)[ok] = pool.pop(ok)
                    if kind == "sr" and act in ("DELETE_ENTAILED_SHORT", "DEACTIVATE_ENTAILED_COSTLY"):
                        sr_order.remove(ok)
                        if cv is not None:
                            cv.remove(cov["pos"][ok])
                elif act == "MAINTAIN_NOT_PROVED_ENTAILED_2VAL":
                    r_oth = [(J(l), J(r)) for kd, k, l, r in p2["laws"] if kd == "sr" and k in alive_sr and k != ok]
                    b_oth = [(J(l), J(r)) for kd, k, l, r in p2["laws"] if kd == "bal" and k in alive_bal and k != ok]
                    res2 = C.check_equational_entailment(
                        J(ol), J(orr), r_oth, b_oth, lemma_db=ctx["ldb"], max_nodes=int(acc["max_nodes"]),
                        max_term_size=int(acc["max_term_size"]), fwd_rewrite_steps=rw, allow_expanding_steps=False,
                        enable_countermodel=False, max_rules_touching_sk_reinterp=int(acc["max_rules_touching_sk_reinterp"]),
                        enable_finite_magma_2=False)
                    recheck["p2"] += 1
                    if res2["status"] == "ENTAILED_VERIFIED" or res2["status"] != ev["entailment_status"]:
                        fails.append((i, f"p2_2val_label_recheck:{res2['status']}_vs_{ev['entailment_status']}"))
                elif act == "MAINTAIN_UNESTABLISHED_3VAL":
                    pass
                else:
                    fails.append((i, f"unknown_p2_action:{act}"))
            elif ph == "phase3_dormant_review":
                enter_p3()
                kind = ev["kind"]
                src = in_dsr if kind == "sr" else in_dbal if kind == "bal" else None
                if src is None or ok not in src:
                    fails.append((i, "p3_orig_not_in_input_dormant"))
                    continue
                pair = src.pop(ok)
                if act == "DORMANT_ALREADY_PRESENT":
                    if ok not in alive_sr and ok not in alive_bal and ok not in st["out_dsr"] and ok not in st["out_dbal"]:
                        fails.append((i, "p3_claimed_present_absent"))
                    continue
                if act == "DORMANT_SUPERSEDED_BY_SAME_CYCLE_DELETE":
                    if ok not in deleted:
                        fails.append((i, "p3_claimed_deleted_absent"))
                    continue
                if act in ("REACTIVATE_NOT_PROVED_ENTAILED_2VAL", "REACTIVATE_OBSERVED_SHORTCUT"):
                    p3_sr = [(J(alive_sr[k][0]), J(alive_sr[k][1])) for k in sr_order]
                    p3_bal = [(J(alive_bal[k][0]), J(alive_bal[k][1])) for k in bal_order]
                    res3 = C.check_equational_entailment(
                        J(ol), J(orr), p3_sr, p3_bal, lemma_db=ctx["ldb"], max_nodes=int(acc["max_nodes"]),
                        max_term_size=int(acc["max_term_size"]), fwd_rewrite_steps=rw, allow_expanding_steps=False,
                        enable_countermodel=False)
                    recheck["p3"] += 1
                    entailed = res3["status"] == "ENTAILED_VERIFIED"
                    if act == "REACTIVATE_NOT_PROVED_ENTAILED_2VAL":
                        if entailed:
                            fails.append((i, "p3_reactivated_but_entailed"))
                        (alive_sr if kind == "sr" else alive_bal)[ok] = pair
                        if kind == "sr":
                            sr_order.append(ok)
                            cov["p3"] = None
                        else:
                            bal_order.append(ok)
                        react_keys.append(ok)
                        continue
                    if not entailed or len(res3["left_steps"]) + len(res3["right_steps"]) <= short_steps:
                        fails.append((i, "p3_shortcut_not_costly_entailed"))
                entailed_sr_exp = G is not None and kind == "sr"
                if act in ("DORMANT_DELETE_NOW_SHORT", "DORMANT_KEEP", "REACTIVATE_EXECUTABLE_EXPERIENCE"):
                    n = entail_replay(i, ev, ol, orr, ok, "p3")
                    if n is None:
                        continue
                    if act != "REACTIVATE_EXECUTABLE_EXPERIENCE" and (act == "DORMANT_DELETE_NOW_SHORT") != (n <= short_steps):
                        fails.append((i, "p3_step_count"))
                        continue
                if act == "REACTIVATE_EXECUTABLE_EXPERIENCE":
                    exp["witnesses"] += 1
                    exp["reactivate"] += 1
                    exp["decision_keys"].add(ok)
                    if kind != "sr":
                        exp["witness_failures"] += 1
                        fails.append((i, "p3_experience_not_sr"))
                        continue
                    pc = p3_cov()
                    prio = pc.prio(*pair)
                    why = check_add_witness(pc.coverage(G), pair[0], pair[1], prio, ev.get("experience_witness"), gset)
                    if why != "ok":
                        exp["witness_failures"] += 1
                        fails.append((i, "p3_experience_witness:" + why))
                    elif pc.coverage(G).contrib_add(pair[0], pair[1], prio) is None:
                        exp["witness_failures"] += 1
                        fails.append((i, "p3_experience_no_own_contribution"))
                    alive_sr[ok] = pair
                    sr_order.append(ok)
                    cov["p3"] = None
                    react_keys.append(ok)
                    continue
                if entailed_sr_exp and act in ("DORMANT_DELETE_NOW_SHORT", "DORMANT_KEEP", "REACTIVATE_OBSERVED_SHORTCUT"):
                    pc = p3_cov()
                    exp["negative_checked"] += 1
                    g = pc.coverage(G).contrib_add(pair[0], pair[1], pc.prio(*pair))
                    if g is not None:
                        exp["negative_violations"] += 1
                        fails.append((i, f"p3_unreactivated_law_contributes_on_addition:{key(*G[g])}"))
                if act == "DORMANT_DELETE_NOW_SHORT":
                    deleted.add(ok)
                    removed_info[ok] = (act, rule_keys_of(list(ev["left_steps"]) + list(ev["right_steps"])))
                elif act == "DORMANT_KEEP":
                    (st["out_dsr"] if kind == "sr" else st["out_dbal"])[ok] = pair
                elif act == "REACTIVATE_OBSERVED_SHORTCUT":
                    if kind != "sr":
                        fails.append((i, "p3_shortcut_not_sr"))
                        continue
                    trig = T(ev["trigger_term"])
                    rw_d = own_rewrite_list(trig, [pair], 1)
                    srl = [alive_sr[k] for k in sr_order]
                    rw_a = own_rewrite_list(trig, srl, int(audit.get("max_rw_steps", rw))) if srl else trig
                    if size(rw_d) >= size(rw_a) or rw_d != T(ev["dormant_rewritten"]) or rw_a != T(ev["active_rewritten"]):
                        fails.append((i, "p3_shortcut_not_strictly_smaller"))
                        continue
                    alive_sr[ok] = pair
                    sr_order.append(ok)
                    cov["p3"] = None
                    react_keys.append(ok)
                else:
                    fails.append((i, f"unknown_p3_action:{act}"))
            else:
                fails.append((i, f"unknown_phase:{ph}"))
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            fails.append((i, f"malformed_event:{type(exc).__name__}:{exc}"))
    enter_p3()
    exact = (sorted(alive_sr) == sorted(audit["output_sr_keys"]) and sorted(alive_bal) == sorted(audit["output_bal_keys"])
             and sorted(st["out_dsr"]) == sorted(audit["output_dorm_sr_keys"])
             and sorted(st["out_dbal"]) == sorted(audit["output_dorm_bal_keys"]) and not in_dsr and not in_dbal)
    final_op = set(alive_sr) | set(alive_bal) | set(st["out_dsr"]) | set(st["out_dbal"])
    leaked = sorted((deleted | set(audit["deleted_keys"])) & final_op)
    counts_match = all(int(audit["action_counts"].get(a, 0)) == n for a, n in log_counts.items()) and \
        all(a in log_counts or a == "MODIFY_UNPROVED_SKIP" for a in audit["action_counts"])
    out_active = set(alive_sr) | set(alive_bal)
    return {
        "recheck": recheck, "maint_keys": maint_keys, "react_keys": react_keys, "p2_candidates": list(p2["cands"]),
        "exam_expected": sorted((examined_in | maint_keys) & out_active), "failures": fails, "exact": bool(exact),
        "leaked": leaked, "bad_epistemic": bad_epi, "deleted_match": deleted == set(audit["deleted_keys"]),
        "action_counts_match": bool(counts_match), "mods": mods, "removed_info": removed_info,
        "events": len(audit["decision_log"]), "log_counts": dict(log_counts), "exp": exp,
        "phase2": {"examined": len(p2["cands"]), "deferred_budget": p2["deferred"], "skipped_previously_examined": p2["skipped"]},
    }


def label_violations(audit, arm, study):
    v = []
    mode = audit["entailment_mode"]
    two = mode == "2_valued_bounded_no_cm"
    if mode not in ("2_valued_bounded_no_cm", "3_valued_with_cm"):
        v.append("unknown_entailment_mode:" + str(mode))
    for i, ev in enumerate(audit["decision_log"]):
        a = ev.get("action")
        if a not in KNOWN_ACTIONS:
            v.append(f"{i}:unknown_or_stale_action:{a}")
        if a in EXP_ACTIONS and not arm["experience"]:
            v.append(f"{i}:experience_action_in_logical_arm:{a}")
        if ev.get("epistemic_status") in ("REFUTED", "INVALID_EVIDENCE"):
            v.append(f"{i}:epistemic:{ev['epistemic_status']}")
        if two and (a in ("MAINTAIN_INDEPENDENT_CM", "MAINTAIN_UNESTABLISHED_3VAL")
                    or ev.get("entailment_status") == "NOT_ENTAILED_ESTABLISHED" or "countermodel" in ev):
            v.append(f"{i}:3valued_label_in_2valued_cycle:{a}")
        if (not two) and a == "MAINTAIN_NOT_PROVED_ENTAILED_2VAL":
            v.append(f"{i}:2valued_label_in_3valued_cycle")
        if ev.get("entailment_mode") not in (None, mode) and ev.get("phase") == "phase2_entailment":
            v.append(f"{i}:event_mode_differs")
        if study == "e2" and a == "MAINTAIN_ENTAILED_SHORTCUT":
            v.append(f"{i}:shortcut_maintained_without_law_feedback")
    r5 = audit["revision_5key"]
    if r5["tested"] != r5["proved"] + r5["refuted"] + r5["invalid"] + r5["unresolved"] or r5["refuted"] or r5["invalid"]:
        v.append("revision_5key_not_conserved_or_refuted_or_invalid")
    return v


# ----------------------------------------------------------------------------------------------
# registry-derived configuration
# ----------------------------------------------------------------------------------------------
def arm_cfg(P, arm):
    ad = P["arms"][arm]
    mode = ad["online_theory_mode"]
    coh = mode == "coherent"
    return {"name": arm, "mode": mode, "gate": coh and bool(ad["coherent_gate"]), "delta": coh and bool(ad["coherent_delta"]),
            "schedule": coh and bool(ad["coherent_schedule"]), "base_reconsider": coh and bool(ad["coherent_base_reconsider"]),
            "experience": coh and ad["coherent_retention"] == "experience", "order": ad["online_revision_phase2_order"],
            "phase2": bool(ad["online_revision_enable_phase2"]), "revision": mode in REVISION_MODES}


def acc_of(P):
    cf = P["core_config_fixed"]
    return {"rw_steps": cf["online_revision_rw_steps"], "max_nodes": cf["online_revision_phase2_max_nodes"],
            "max_term_size": cf["online_revision_phase2_max_term_size"], "short_steps": cf["online_revision_phase2_short_steps"],
            "max_cands": cf["online_revision_phase2_max_cands"],
            "max_rules_touching_sk_reinterp": P["function_defaults"]["ProtoMindCore.revise_knowledge_state"]["max_rules_touching_sk_reinterp"]}


schedule_of = V44.schedule_of


def make_core_config(P, seed, scale, arm, feedback):
    periods, allocs, refresh, _, cyc = schedule_of(P, scale)
    ad = P["arms"][arm]
    kw = dict(P["core_config_fixed"])
    kw.update(seed=int(seed), periods=periods, allocs_per_period=allocs, law_refresh_periods=list(cyc),
              online_law_feedback=bool(feedback), law_feedback_source="endogenous_unified" if feedback else "none",
              online_theory_mode=ad["online_theory_mode"], coherent_gate=bool(ad["coherent_gate"]),
              coherent_delta=bool(ad["coherent_delta"]), coherent_schedule=bool(ad["coherent_schedule"]),
              coherent_base_reconsider=bool(ad["coherent_base_reconsider"]), coherent_retention=ad["coherent_retention"],
              online_revision_phase2_order=ad["online_revision_phase2_order"],
              online_revision_enable_phase2=bool(ad["online_revision_enable_phase2"]))
    return C.CoreConfig(**kw)


def experience_ok(rep, exp_list, teids, max_pat, loc):
    """Experience relations: ground, oriented, no primitive K/S, within size, sorted unique in the D1 order."""
    rel = []
    bad = 0
    for x in exp_list:
        try:
            a, b = T(x[0]), T(x[1])
        except (ValueError, TypeError, IndexError):
            bad += 1
            continue
        ori = orient(a, b)
        if tvars(a) or tvars(b) or ori is None or (ori[0], ori[1]) != (a, b) or has_prim_ks(a, teids) or has_prim_ks(b, teids) \
                or size(a) > max_pat or size(b) > max_pat:
            bad += 1
        rel.append((a, b))
    rep.check("experience_relations_ground_oriented_within_bounds", bad == 0, loc, bad, 0)
    srt = sorted(set(rel), key=exp_sort_key)
    rep.check("experience_sorted_unique_d1_order", srt == rel, loc)
    return rel


# ----------------------------------------------------------------------------------------------
# per-arm recomputation from archived cycle/revision/final members
# ----------------------------------------------------------------------------------------------
def analyze_arm(rep, P, arch, prefix, seed, study, arm, periods, ldb_fn, proof_cache, freeze=None, need_final=True, audit_ledger=None):
    loc0 = f"seed={seed}/{study}/{arm['name']}"
    acc = acc_of(P)
    rw = int(acc["rw_steps"])
    max_pat = int(P["core_config_fixed"]["endo_max_pat_size"])
    sample_cap = P["core_config_fixed"]["coherent_gate_witness_sample"]
    has_rev = arm["revision"]
    D = arch.data
    cyc, rev, cyc_bytes = {}, {}, 0
    for p in periods:
        cn, rn = f"{prefix}P{p:02d}_cycle.json", f"{prefix}P{p:02d}_revision.json"
        if rep.check("cycle_audit_present", cn in D, loc0, None, cn):
            cyc[p] = D[cn]
            cyc_bytes += len(arch.raw[cn])
        if has_rev:
            if rep.check("revision_audit_present", rn in D, loc0, None, rn):
                rev[p] = D[rn]
                cyc_bytes += len(arch.raw[rn])
        else:
            rep.check("no_revision_audit_for_raw_arm", rn not in D, loc0, rn, None)
    final = D.get(f"{prefix}final.json")
    if need_final:
        rep.check("final_present", final is not None, loc0)
    res = {"cycles_found": len(cyc), "revision_found": len(rev)}
    if (final is None and need_final) or len(cyc) != len(periods) or (has_rev and len(rev) != len(periods)):
        return res
    prev, removed = None, {}
    churn = {k: 0 for k in ("new_materialised", "rematerialised_base", "rematerialised_derived", "same_cycle_removed_new",
                            "witness_intact", "witness_broken", "witness_unrecorded")}
    churn["per_cycle"] = []
    exp_split = {"experience_new": 0, "experience_old": 0}
    vops = 0
    gate_w = {"base": 0, "expansion": 0}
    base_gate_decisions = base_gate_nm = exp_gate_checks = exp_gate_nm = exp_gate_pass = 0
    exp_calls = exp_steps = exp_ops = rev_calls = rev_steps = rev_ops = touched_total = 0
    th5, rv5 = dict.fromkeys(FIVE, 0), dict.fromkeys(FIVE, 0)
    peak_rev_in = peak_active = 0
    revcheck = {"cycles": 0, "failures": 0, "mod_total": 0, "mod_dag_ok": 0, "mod_dag_fail": 0, "mod_replay_sound": 0,
                "events": 0, "final_state_mismatch": 0}
    p2tot = {"deferred_budget": 0, "examined": 0, "skipped_previously_examined": 0, "maintain_executable_experience": 0,
             "reactivate_executable_experience": 0}
    expw = {"witnesses": 0, "witness_failures": 0, "negative_checked": 0, "negative_violations": 0, "decisions": 0,
            "u_records": 0}
    labels = metadata = deleted_in_op = law_viol = 0
    base_sets, per_cycle, ledgers, tool_prev = [], [], [], []
    recheck_tot = {"p2": 0, "p3": 0}
    exp_keys_by_cycle = {}
    justified = {}
    downstream = downstream_all = 0
    p2_cands_all = {}
    for p in periods:
        a = cyc[p]
        loc = f"{loc0}/P{p:02d}"
        rep.eq("cycle_period", a["period"], p, loc)
        rep.eq("cycle_mode", a["mode"], arm["mode"], loc)
        rep.eq("cycle_flags", a["flags"], {"gate": arm["gate"], "delta": arm["delta"], "schedule": arm["schedule"],
                                           "base_reconsider": arm["base_reconsider"], "experience": arm["experience"]}, loc)
        t = [int(e) for e in a["tool_eids"]]
        rep.check("tool_eids_extend_prefix", t[:len(tool_prev)] == tool_prev and len(t) >= len(tool_prev), loc)
        tool_prev = t
        for lk in ("base_keys", "carried_in_keys", "dormant_in_keys", "expansion_input_keys", "revision_input_keys",
                   "active_out_keys", "dormant_out_keys", "processed_keys_out", "examined_keys_out", "touched_reset_keys"):
            rep.check("key_lists_sorted_unique", a[lk] == sorted(set(a[lk])), f"{loc}/{lk}")
        carried, dorm_in = a["carried_in_keys"], a["dormant_in_keys"]
        if prev is None:
            rep.check("first_cycle_has_empty_carry", carried == [] and dorm_in == [], loc)
        else:
            rep.eq("carried_equals_previous_active_out", carried, prev["active_out_keys"], loc)
            rep.eq("dormant_in_equals_previous_dormant_out", dorm_in, prev["dormant_out_keys"], loc)
        bset, cset = set(a["base_keys"]), set(carried)
        # experience (DESIGN D1) and the gate pools
        G = gx = None
        if arm["experience"]:
            if rep.check("experience_recorded", isinstance(a.get("experience"), list), loc):
                G = experience_ok(rep, a["experience"], t, max_pat, loc)
                gx = {"list": G, "set": set(G)}
                exp_keys_by_cycle[p] = {key(x, y) for x, y in G}
        else:
            rep.check("logical_arm_has_no_experience_fields",
                      a.get("experience") is None and a.get("base_gate_pool_red") is None and a.get("expansion_pool_red") is None, loc)
        base_pool = Pool.from_keys(carried, bset, rw)
        exp_pool = Pool.from_keys(a["expansion_input_keys"], bset, rw)
        if G is not None:
            rep.eq("base_gate_pool_red_is_canonical_carried_reducing", a["base_gate_pool_red"], [[J(x), J(y)] for x, y in base_pool.red_list], loc)
            rep.eq("expansion_pool_red_is_canonical_expansion_reducing", a["expansion_pool_red"], [[J(x), J(y)] for x, y in exp_pool.red_list], loc)
        cyc_just = set()
        # base gate
        bg = a["base_gate"]
        gated_out = set()
        if not arm["gate"]:
            rep.check("gate_off_has_no_base_gate_records", bg == [], loc)
        for rec in bg:
            l, r = T(rec["lhs"]), T(rec["rhs"])
            k = key(l, r)
            rep.check("base_gate_record_is_uncarried_base_key", k in bset and k not in cset, f"{loc}/{k}")
            ok, why = replay_gate_witness(l, r, rec["class"], rec["witness"], base_pool, dorm_in, acc, gx)
            rep.check("base_gate_witness_replay", ok, f"{loc}/{k}", why, "ok")
            if rec["class"] == "U":
                expw["witnesses"] += 1
                expw["u_records"] += 1
                expw["witness_failures"] += int(not ok)
                cyc_just.add(k)
            elif rec["class"] != "NONE":
                gate_w["base"] += 1
                rep.check("base_gate_non_none_record_has_witness", rec["witness"] is not None, f"{loc}/{k}")
            if rec["class"] == "S" and gx is not None and size(r) < size(l):
                expw["negative_checked"] += 1
                g = base_pool.coverage(G).contrib_add(l, r, base_pool.prio(l, r))
                if not rep.check("gate_s_reducing_does_not_contribute_on_addition", g is None, f"{loc}/base/{k}",
                                 None if g is None else key(*G[g]), None):
                    expw["negative_violations"] += 1
            if rec["class"] in GATE_NM:
                gated_out.add(k)
        base_gate_decisions += len(bg)
        base_gate_nm += len(gated_out)
        if arm["gate"]:
            rep.eq("base_gate_decisions_cover_uncarried_keys",
                   sorted(key(T(d["lhs"]), T(d["rhs"])) for d in bg), sorted(bset - cset), loc)
        rep.eq("expansion_input_algebra", a["expansion_input_keys"], sorted((bset - gated_out) | cset), loc)
        # expansion gate
        ex = a["expansion"]
        g_ = ex["gate"]
        cbo = g_["counts_by_op"]
        tot = Counter()
        for op, cc in cbo.items():
            for c, n in cc.items():
                rep.check("gate_class_known", c in GATE_CLASSES and (c != "U" or arm["experience"]), f"{loc}/{op}/{c}")
                tot[c] += n
        nm, ps = sum(tot[c] for c in GATE_NM), sum(tot[c] for c in GATE_MAT)
        rep.eq("gate_enabled_flag", g_["enabled"], arm["gate"], loc)
        if arm["gate"]:
            rep.eq("gate_not_materialised_total", g_["not_materialised_total"], nm, loc)
            rep.eq("gate_passed_total", g_["passed_to_verification_total"], ps, loc)
            rep.eq("gate_checks_total", ex["cost_ledger"]["gate_checks_total"], nm + ps, loc)
            rep.eq("tested_equals_gate_passed", ex["status_5key"]["tested"], ps, loc)
            rep.check("expansion_witness_samples_nonvacuous_per_cycle", nm == 0 or len(g_["witness_samples"]) > 0, loc,
                      len(g_["witness_samples"]), ">0 when the gate removed candidates")
        else:
            rep.check("gate_off_counts_zero", nm == 0 and ps == 0 and not g_["witness_samples"], loc)
        exp_gate_checks += int(ex["cost_ledger"]["gate_checks_total"])
        exp_gate_nm += int(g_["not_materialised_total"])
        exp_gate_pass += int(g_["passed_to_verification_total"])
        rep.eq("expansion_witness_sample_coverage", len(g_["witness_samples"]), min(nm, sample_cap), loc)
        sample_ids = [gate_record_identity(w) for w in g_["witness_samples"]]
        rep.check("expansion_witness_keys_unique", len({k for _, _, k in sample_ids}) == len(sample_ids), loc)
        for (op, cls), n in Counter((w["op"], w["class"]) for w in g_["witness_samples"]).items():
            rep.check("expansion_sample_count_within_gate_count", n <= cbo.get(op, {}).get(cls, 0), f"{loc}/{op}/{cls}")
        for w in g_["witness_samples"]:
            l, r = T(w["lhs"]), T(w["rhs"])
            k = key(l, r)
            rep.check("expansion_witness_round_supported", w["round"] == 1, f"{loc}/{k}", w["round"], 1)
            rep.check("expansion_witness_class_counted", w["class"] in GATE_NM and cbo.get(w["op"], {}).get(w["class"], 0) > 0, f"{loc}/{k}")
            ok, why = replay_gate_witness(l, r, w["class"], w["witness"], exp_pool, dorm_in, acc, gx)
            rep.check("expansion_witness_replay", ok and w["witness"] is not None, f"{loc}/{k}", why, "ok")
            gate_w["expansion"] += 1
        # experience decisions of the expansion gate: every S/U reducing candidate
        edec = g_.get("experience_decisions")
        if not arm["experience"]:
            rep.check("logical_arm_has_no_experience_decisions", not edec, loc)
            edec = []
        u_by_op = Counter()
        for d in edec:
            l, r = T(d["lhs"]), T(d["rhs"])
            k = key(l, r)
            dl = f"{loc}/expansion/{k}"
            expw["decisions"] += 1
            rep.check("experience_decision_round_and_reducing",
                      d["op"] in cbo and d["round"] == 1 and size(r) < size(l) and d["class"] in ("S", "U"), dl)
            if d["class"] == "U":
                u_by_op[d["op"]] += 1
                expw["witnesses"] += 1
                expw["u_records"] += 1
                ok, why = replay_gate_witness(l, r, "U", d["witness"], exp_pool, dorm_in, acc, gx)
                expw["witness_failures"] += int(not ok)
                rep.check("expansion_gate_u_witness_replay", ok, dl, why, "ok")
                cyc_just.add(k)
            elif d["class"] == "S":
                rep.check("experience_s_record_has_no_witness", d["witness"] is None, dl)
                if gx is not None:
                    immediate = exp_pool.immediate_class(l, r, dorm_in)
                    actual = immediate or exp_pool.bounded_class(l, r, acc)
                    rep.eq("experience_s_record_has_class_S", actual, "S", dl)
                    expw["negative_checked"] += 1
                    gg = exp_pool.coverage(G).contrib_add(l, r, exp_pool.prio(l, r))
                    if not rep.check("gate_s_reducing_does_not_contribute_on_addition", gg is None, dl,
                                     None if gg is None else key(*G[gg]), None):
                        expw["negative_violations"] += 1
        for op, cc in cbo.items():
            rep.eq("experience_decisions_cover_every_U", u_by_op.get(op, 0), cc.get("U", 0), f"{loc}/{op}")
        if arm["experience"]:
            rep.eq("experience_gate_operator_coverage", sorted(cbo), sorted(ex["by_operator"]), loc)
            check_experience_decision_coverage(rep, g_, loc)
        bo = Counter()
        for opn, st5 in ex["by_operator"].items():
            rep.eq("by_operator_5key_conserved", st5["tested"], sum(st5[f] for f in FIVE[1:]), f"{loc}/{opn}")
            for f in FIVE:
                bo[f] += st5[f]
        rep.eq("by_operator_sums_to_status_5key", dict(bo), ex["status_5key"], loc)
        rep.eq("expansion_5key_conserved", ex["status_5key"]["tested"], sum(ex["status_5key"][f] for f in FIVE[1:]), loc)
        for f in FIVE:
            th5[f] += ex["status_5key"][f]
        ecl = ex["cost_ledger"]
        exp_calls += ecl["verifier_calls_total"]
        exp_steps += ecl["verifier_db_steps_total"]
        exp_ops += ecl["verifier_db_ops_total"]
        vops += ecl["verifier_db_ops_total"]
        # every law operational in this cycle re-proved against this cycle's tool DAG
        ldb_c = ldb_fn(t)
        cyc_keys = set(a["expansion_input_keys"]) | set(a["revision_input_keys"]) | set(a["active_out_keys"]) \
            | set(a["dormant_out_keys"]) | set(carried) | set(dorm_in) | {key(T(w["lhs"]), T(w["rhs"])) for w in ex["new_min"]}
        for k in sorted(cyc_keys):
            ck = (k, len(t))
            if ck not in proof_cache:
                proof_cache[ck] = V44.reprove_law(k, t, ldb_c)
            okl, whyl = proof_cache[ck]
            rep.check("operational_law_reproved_against_tool_dag", okl, f"{loc}/{k}", whyl, "PROVED_well_formed")
            law_viol += int(not okl)
        base_sets.append(sorted(a["base_keys"]))
        X = a["revision_input_keys"]
        peak_rev_in = max(peak_rev_in, len(X))
        peak_active = max(peak_active, len(a["active_out_keys"]))
        aout, dout = set(a["active_out_keys"]), set(a["dormant_out_keys"])
        removed_info = {}
        if has_rev:
            ra = rev[p]
            rl = a["revision_ledger"]
            rep.check("revision_ledger_present", isinstance(rl, dict), loc)
            ins = {key(T(l), T(r)) for l, r in ra["input_sr"] + ra["input_bal"]}
            rep.check("revision_audit_input_within_revision_input_keys", ins <= set(X), loc)
            rep.eq("revision_audit_input_dormant_equals_dormant_in",
                   sorted({key(T(l), T(r)) for l, r in ra["input_dorm_sr"] + ra["input_dorm_bal"]}), dorm_in, loc)
            rep.eq("revision_output_equals_active_out", sorted(ra["output_sr_keys"] + ra["output_bal_keys"]), a["active_out_keys"], loc)
            rep.eq("revision_dormant_output_equals_dormant_out", sorted(ra["output_dorm_sr_keys"] + ra["output_dorm_bal_keys"]), a["dormant_out_keys"], loc)
            rep.eq("revision_tool_eids_equal_cycle", ra["tool_eids"], a["tool_eids"], loc)
            for kk in ("summary_counts", "action_counts", "revision_5key"):
                rep.eq("cycle_revision_ledger_" + kk, rl[kk], ra[kk], loc)
            rep.eq("cycle_revision_ledger_deleted_count", rl["deleted_count"], len(ra["deleted_keys"]), loc)
            for f in ("verifier_calls_total", "verifier_db_steps_total", "verifier_db_ops_total"):
                rep.eq("cycle_revision_ledger_" + f, rl[f], ra["cost_ledger"][f], loc)
            rev_calls += ra["cost_ledger"]["verifier_calls_total"]
            rev_steps += ra["cost_ledger"]["verifier_db_steps_total"]
            rev_ops += ra["cost_ledger"]["verifier_db_ops_total"]
            vops += ra["cost_ledger"]["verifier_db_ops_total"]
            for f in FIVE:
                rv5[f] += ra["revision_5key"][f]
            # registered switches recorded in the revision audit
            rep.eq("revision_phase2_order_registered", ra["phase2_order"], arm["order"], loc)
            rep.eq("revision_examined_memory_registered", ra["phase2_examined_memory"], arm["schedule"], loc)
            rep.eq("revision_exclude_base_registered", ra["phase2_exclude_base"], not arm["base_reconsider"], loc)
            rep.eq("max_rw_steps_registered", ra["max_rw_steps"], rw, loc)
            rep.eq("revision_experience_count", ra["experience_count"], None if G is None else len(G), loc)
            rep.eq("revision_base_keys_equal_cycle_base", ra["revision_base_keys"], a["base_keys"] if arm["experience"] else None, loc)
            rep.eq("revision_base_keys_count", ra["base_keys_count"], len(a["base_keys"]), loc)
            if arm["schedule"]:
                rep.eq("examined_out_equals_revision_examined_minus_touched", a["examined_keys_out"],
                       sorted(set(ra["examined_keys_out"]) - set(a["touched_reset_keys"])), loc)
                rep.check("touched_within_revision_examined", set(a["touched_reset_keys"]) <= set(ra["examined_keys_out"]), loc)
                rep.eq("examined_in_equals_previous_examined_out", ra["examined_keys_in"], prev["examined_keys_out"] if prev else [], loc)
            else:
                rep.check("no_schedule_no_examined_or_touched", a["examined_keys_out"] == [] and a["touched_reset_keys"] == []
                          and ra["examined_keys_in"] == [], loc)
            sc = ra["summary_counts"]
            rep.check("phase2_examined_within_registered_budget", sc["phase2_examined"] <= acc["max_cands"], loc,
                      sc["phase2_examined"], acc["max_cands"])
            ctx = {"acc": acc, "base": bset, "arm": arm, "experience": G, "ldb": ldb_c, "teids": t,
                   "hit_free": study == "e2", "max_cands": acc["max_cands"]}
            rr = replay_revision(ra, ctx)
            p2_cands_all[p] = rr["p2_candidates"]
            for kx in ("deferred_budget", "examined", "skipped_previously_examined"):
                p2tot[kx] += rr["phase2"][kx]
            p2tot["maintain_executable_experience"] += rr["exp"]["maintain"]
            p2tot["reactivate_executable_experience"] += rr["exp"]["reactivate"]
            rep.eq("summary_phase2_experience_counts",
                   [sc.get("phase2_maintain_executable_experience"), sc.get("phase3_reactivate_executable_experience")],
                   [rr["exp"]["maintain"], rr["exp"]["reactivate"]], loc)
            for kx in ("witnesses", "witness_failures", "negative_checked", "negative_violations"):
                expw[kx] += rr["exp"][kx]
            cyc_just |= rr["exp"]["decision_keys"]
            for kx in recheck_tot:
                recheck_tot[kx] += rr["recheck"][kx]
            rep.eq("revision_examined_keys_out_recomputed", ra["examined_keys_out"], rr["exam_expected"], loc)
            rep.eq("revision_ledger_reactivated_keys_equal_events", sorted(rl["reactivated_keys"]), sorted(rr["react_keys"]), loc)
            if arm["schedule"]:
                aout_laws = [(k,) + parse_key(k) for k in a["active_out_keys"]]
                entering = [(J(l), J(r)) for k, l, r in aout_laws if k not in cset]
                reactivated = [(J(l), J(r)) for k, l, r in aout_laws if k in set(rr["react_keys"])]
                exam_rev = set(rr["exam_expected"])
                prev_ex = set(prev["examined_keys_out"]) if prev else set()
                ex_earlier = [(k, J(l), J(r)) for k, l, r in aout_laws if k in exam_rev and k in prev_ex]
                ex_now = [(k, J(l), J(r)) for k, l, r in aout_laws if k in exam_rev and k not in prev_ex]
                touched_mine = V44.touched_by(ex_earlier, entering) | V44.touched_by(ex_now, reactivated)
                rep.eq("touched_reset_keys_recomputed_d8", a["touched_reset_keys"], sorted(touched_mine), loc)
                rep.eq("cycle_examined_keys_out_recomputed_d7", a["examined_keys_out"], sorted(exam_rev - touched_mine), loc)
            revcheck["cycles"] += 1
            revcheck["final_state_mismatch"] += int(not rr["exact"])
            revcheck["events"] += rr["events"]
            for kx in ("total", "dag_ok", "dag_fail", "replay_sound"):
                revcheck["mod_" + kx] += rr["mods"][kx]
            nfail = len(rr["failures"]) + (0 if rr["exact"] else 1) + len(rr["leaked"]) + rr["bad_epistemic"] \
                + (0 if rr["deleted_match"] else 1) + (0 if rr["action_counts_match"] else 1)
            revcheck["failures"] += nfail
            rep.check("revision_replay_witnesses", not rr["failures"], loc, rr["failures"][:6], [])
            rep.check("revision_replay_exact_final_state", rr["exact"], loc)
            rep.check("revision_deleted_keys_absent_from_output", not rr["leaked"], loc, rr["leaked"][:5], [])
            rep.check("revision_deleted_keys_field_matches_replay", rr["deleted_match"], loc)
            rep.check("revision_action_counts_match_log", rr["action_counts_match"], loc)
            deleted_in_op += len(rr["leaked"])
            core_ok = C.verify_revision_audit_sequence(ra, ldb_c, t, verify_modified=True)
            rep.check("core_sequence_verifier_agrees", bool(core_ok["ok"]) == (nfail == 0), loc, core_ok["ok"], nfail == 0)
            lv = label_violations(ra, arm, study)
            labels += len(lv)
            rep.check("revision_labels", not lv, loc, lv[:5], [])
            removed_info = rr["removed_info"]
        else:
            rep.eq("raw_active_out_equals_revision_input", a["active_out_keys"], X, loc)
            rep.eq("raw_no_dormant", a["dormant_out_keys"], [], loc)
            rep.check("non_revision_cycle_has_no_revision_ledger", a["revision_ledger"] is None, loc)
        # metadata coherence
        mv = int(a["flags"].get("experience") != arm["experience"])
        pk, ek = set(a["processed_keys_out"]), set(a["examined_keys_out"])
        if arm["mode"] == "coherent":
            mv += int(not pk <= aout) + int(not pk <= set(a["expansion_input_keys"])) + int(not ek <= aout)
            mv += int(bool(pk)) if not arm["delta"] else 0
            mv += int(bool(ek)) if not arm["schedule"] else 0
        else:
            mv += int(bool(pk)) + int(bool(ek))
        rep.check("metadata_coherent", mv == 0, loc, mv, 0)
        metadata += mv
        touched_total += len(a["touched_reset_keys"])
        # churn (PROTOCOL measurement_definitions) and the experience_readmission split
        u_wit = {}
        for rec in a["base_gate"]:
            if rec["class"] == "U" and isinstance(rec["witness"], dict):
                u_wit[key(T(rec["lhs"]), T(rec["rhs"]))] = rec["witness"]
        for d in (g_.get("experience_decisions") or []):
            if d["class"] == "U" and isinstance(d["witness"], dict):
                u_wit[key(T(d["lhs"]), T(d["rhs"]))] = d["witness"]
        Xs, Cs = set(X), set(carried)
        ev_base = ev_der = ints = brk = unr = 0
        for k in sorted(Xs - Cs):
            if k in removed:
                s_cyc, info = removed[k]
                if k in bset:
                    ev_base += 1
                else:
                    ev_der += 1
                if info is None:
                    unr += 1
                elif info <= set(a["expansion_input_keys"]):
                    ints += 1
                else:
                    brk += 1
                if k in u_wit:
                    wk = key(T(u_wit[k]["relation_lhs"]), T(u_wit[k]["relation_rhs"]))
                    exp_split["experience_old" if wk in exp_keys_by_cycle.get(s_cyc, set()) else "experience_new"] += 1
        new_mat = len(Xs - Cs)
        same_cycle = len([k for k in (Xs - Cs) if k not in aout and k not in dout])
        for k in Cs | Xs | set(dorm_in):
            if k not in aout and k not in dout:
                info = removed_info.get(k)
                removed[k] = (p, None if info is None else info[1])
            else:
                removed.pop(k, None)
        for k in aout | dout:
            removed.pop(k, None)
        for kx, v in (("new_materialised", new_mat), ("rematerialised_base", ev_base), ("rematerialised_derived", ev_der),
                      ("same_cycle_removed_new", same_cycle), ("witness_intact", ints), ("witness_broken", brk),
                      ("witness_unrecorded", unr)):
            churn[kx] += v
        churn["per_cycle"].append({"period": p, "base": ev_base, "derived": ev_der, "new_materialised": new_mat,
                                   "same_cycle_removed_new": same_cycle, "witness_intact": ints,
                                   "witness_broken": brk, "witness_unrecorded": unr})
        # experience_justified / downstream_of_experience (cycles at or before the freeze)
        for k in cyc_just:
            justified.setdefault(k, p)
        for w in ex["new_min"]:
            if any(pk_ in justified for pk_ in w["parent_keys"]):
                downstream_all += 1
                downstream += int(freeze is not None and p <= freeze)
        n_red = sum(1 for k in aout if size(parse_key(k)[0]) > size(parse_key(k)[1]))
        per_cycle.append({"period": p, "revision_input": len(X), "active": len(aout), "active_red": n_red,
                          "active_bal": len(aout) - n_red, "dormant": len(dout), "inventory": len(aout) + len(dout),
                          "theory_vops_cum": vops, "base_gate_not_materialised": len(gated_out),
                          "gate_not_materialised": int(g_["not_materialised_total"]),
                          "examined_keys": len(a["examined_keys_out"]), "processed_keys": len(a["processed_keys_out"])})
        ledgers.append((f"{loc}/cycle", a))
        if has_rev:
            ledgers.append((f"{loc}/revision", rev[p]))
        prev = a
    churn["rematerialised_total"] = churn["rematerialised_base"] + churn["rematerialised_derived"]
    laws, op_bytes, L = [], None, None
    if final is not None:
        last = cyc[periods[-1]]
        rep.eq("final_teids_equal_last_cycle", final["teids"], last["tool_eids"], loc0)
        laws = final["active_red"] + final["active_bal"] + final["dormant_red"] + final["dormant_bal"]
        rep.eq("final_active_keys_equal_last_cycle", sorted(key(T(x["lhs"]), T(x["rhs"])) for x in final["active_red"] + final["active_bal"]),
               last["active_out_keys"], loc0)
        rep.eq("final_dormant_keys_equal_last_cycle", sorted(key(T(x["lhs"]), T(x["rhs"])) for x in final["dormant_red"] + final["dormant_bal"]),
               last["dormant_out_keys"], loc0)
        lv = law_object_violations(final, final["teids"])
        rep.check("final_operational_laws_proved_no_primitive_ks_well_formed", lv == 0, loc0, lv, 0)
        law_viol += lv
        rep.eq("final_mode", final["mode"], arm["mode"], loc0)
        rep.eq("final_processed_keys_equal_last_cycle", final["processed_keys"], last["processed_keys_out"], loc0)
        rep.eq("final_examined_keys_equal_last_cycle", final["examined_keys"], last["examined_keys_out"], loc0)
        if arm["mode"] == "coherent" and arm["delta"]:
            rep.eq("final_processed_n_tools", final["processed_n_tools"], len(final["teids"]), loc0)
            rep.check("final_processed_ground_keys_nonempty", len(final["processed_ground_keys"]) > 0, loc0)
        else:
            rep.check("final_delta_metadata_empty", not final["processed_ground_keys"] and not final["processed_ref_keys"]
                      and final["processed_n_tools"] == 0 and not final["processed_keys"], loc0)
        op_bytes = len(canon({k: v for k, v in final.items() if k != "ledger"}).encode("utf-8"))
        L = final["ledger"]
        lc = [("cycles", len(periods)), ("expansion_verifier_calls", exp_calls), ("expansion_verifier_db_steps", exp_steps),
              ("expansion_verifier_db_ops", exp_ops), ("expansion_gate_checks", exp_gate_checks),
              ("gate_not_materialised", exp_gate_nm), ("gate_passed_to_verification", exp_gate_pass),
              ("base_gate_checks", base_gate_decisions), ("base_gate_not_materialised", base_gate_nm),
              ("revision_verifier_calls", rev_calls), ("revision_verifier_db_steps", rev_steps),
              ("revision_verifier_db_ops", rev_ops), ("touched_resets", touched_total),
              ("peak_revision_input", peak_rev_in), ("peak_active", peak_active)] \
            + [("theory_" + f, th5[f]) for f in FIVE] + [("revision_" + f, rv5[f]) for f in FIVE]
        for name, want in lc:
            if rep.check("final_ledger_key_present", name in L, f"{loc0}/final.ledger.{name}"):
                rep.eq("final_ledger_vs_audits:" + name, L[name], want, f"{loc0}/final.ledger.{name}")
        al = audit_ledger if audit_ledger is not None else {}
        rep.check("audit_ledger_present", "audit_bytes_total" in al and "audit_emit_wall_sec" in al, loc0, sorted(al), "audit_bytes_total,audit_emit_wall_sec")
        rep.eq("final_ledger_vs_audits:audit_bytes_total", al.get("audit_bytes_total"), cyc_bytes, loc0)
        emit = float(al.get("audit_emit_wall_sec", 0.0))
        rep.check("wall_ledger_internally_consistent",
                  0 <= emit <= L["refresh_wall_sec"] and L["revision_internal_wall_sec"] <= L["revision_call_wall_sec"] + 1e-3
                  and L["expansion_gate_wall_sec"] + L["base_gate_wall_sec"] <= L["refresh_wall_sec"] + 1e-6
                  and all(L[k] >= 0 for k in L), loc0)
        res["theory_wall_sec"] = round(L["refresh_wall_sec"] - emit, 6)
    if arm["gate"]:
        rep.check("expansion_witness_samples_nonvacuous_per_arm", gate_w["expansion"] > 0, loc0, gate_w["expansion"], ">0")
        rep.check("base_gate_witnesses_nonvacuous_per_arm", gate_w["base"] > 0, loc0, gate_w["base"], ">0")
    if arm["experience"]:
        rep.check("experience_witnesses_nonvacuous_per_arm", expw["witnesses"] > 0, loc0, expw["witnesses"], ">0")
        rep.check("experience_negative_side_nonvacuous_per_arm", expw["negative_checked"] > 0, loc0, expw["negative_checked"], ">0")
    found = missing = 0
    for lp, obj in ledgers:
        cl = []
        V44.walk_cost_ledgers(obj, lp, cl)
        for cp, cd in cl:
            found += 1
            ab = cd.get("accounting_boundary")
            good = (isinstance(ab, dict) and ab.get("rollout_cap_includes") == ["exec_allocs"]
                    and "theory_allocs" in ab.get("rollout_cap_excludes", ()) and ab.get("compute_mode") == P["compute_mode"])
            missing += int(not good)
            rep.check("accounting_boundary_present_and_registered", good, cp, ab, "registered boundary")
    rep.eq("accounting_ledgers_found_structural", found, len(periods) * (2 if has_rev else 1), loc0)
    exp_metrics = None
    if arm["experience"] and freeze is not None:
        fz_keys = set(cyc[freeze]["active_out_keys"]) if freeze in cyc else set()
        exp_metrics = {"experience_justified_at_freeze": sum(1 for k in fz_keys if justified.get(k, 10 ** 9) <= freeze),
                       "downstream_of_experience": downstream, **exp_split}
    res.update({
        "peak_revision_input": peak_rev_in, "peak_active": peak_active, "theory_vops": vops, "churn": churn,
        "phase2": p2tot if has_rev else {}, "revision": revcheck, "gate_witnesses": dict(gate_w),
        "base_gate_decisions": base_gate_decisions, "accounting_found": found, "accounting_missing": missing,
        "label_violations": labels, "metadata_violations": metadata, "deleted_in_operational": deleted_in_op,
        "law_violations": law_viol, "per_cycle": per_cycle, "recheck": recheck_tot, "base_sets": base_sets,
        "experience": expw, "experience_metrics": exp_metrics, "p2_candidates": p2_cands_all,
        "experience_decisions_total": expw["decisions"], "justified_keys": justified, "downstream_all": downstream_all,
        "experience_split": exp_split,
    })
    if final is not None:
        res.update({"final_inventory": len(laws), "final_active": len(final["active_red"]) + len(final["active_bal"]),
                    "final_dormant": len(final["dormant_red"]) + len(final["dormant_bal"]), "final_op_bytes": op_bytes, "ledger": L})
    return res


def law_object_violations(th, teids):
    """PROVED, no primitive K/S, reducing/balanced shape (own) over a serialised OnlineTheory."""
    v = 0
    for lst, red in (("active_red", True), ("dormant_red", True), ("active_bal", False), ("dormant_bal", False)):
        for lw in th[lst]:
            l, r = T(lw["lhs"]), T(lw["rhs"])
            good = lw.get("status") == "PROVED" and not has_prim_ks(l, teids) and not has_prim_ks(r, teids) \
                and ((size(l) > size(r) and tvars(r) <= tvars(l)) if red else (size(l) == size(r) and tvars(l) == tvars(r)))
            v += int(not good)
    return v


def law_shape(laws):
    """PROTOCOL measurement_definitions.law_shape_final (own)."""
    if not laws:
        return {"n": 0, "mean_size": None, "nvars_hist": {}, "multivar_share": None}
    sizes = [size(T(x["lhs"])) + size(T(x["rhs"])) for x in laws]
    nv = Counter(len(tvars(T(x["lhs"])) | tvars(T(x["rhs"]))) for x in laws)
    return {"n": len(laws), "mean_size": round(sum(sizes) / len(sizes), 6), "nvars_hist": {str(k): v for k, v in sorted(nv.items())},
            "multivar_share": round(sum(v for k, v in nv.items() if k >= 2) / len(laws), 6)}


# ----------------------------------------------------------------------------------------------
# deterministic re-execution with the Core under test (PROTOCOL e2.design / e3.design / call-site arguments)
# ----------------------------------------------------------------------------------------------
def mask_wall(o):
    if isinstance(o, dict):
        return {k: (None if "wall" in str(k) else mask_wall(v)) for k, v in o.items()}
    if isinstance(o, list):
        return [mask_wall(x) for x in o]
    return o


def masked(obj):
    """Order-preserving compact serialisation with every wall-clock value (key containing 'wall') masked."""
    return json.dumps(mask_wall(obj), separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _call_args(P, name):
    return {k: v for k, v in P["core_call_site_arguments"][name].items() if k != "sites"}


def _endo_state(P, cfg):
    return C.PersistentEndoState(
        max_tree_leaves=int(cfg.endo_max_tree_leaves), max_pat_size=int(cfg.endo_max_pat_size),
        min_shared_support=int(cfg.endo_min_shared_support), min_erase_support=int(cfg.endo_min_erase_support),
        lgg_bucket_cap=int(cfg.endo_lgg_bucket_cap), min_lgg_support=int(cfg.endo_min_lgg_support),
        max_lift_vars=int(cfg.endo_max_lift_vars), subsumption_max_steps=int(cfg.endo_subsumption_max_steps),
        **_call_args(P, "PersistentEndoState.__init__"))


def theory_wall_of(th):
    return round(float(th.ledger["refresh_wall_sec"]) - float(th.audit_ledger["audit_emit_wall_sec"]), 6)


def _tool_db(core, teids):
    dbm, ref, inv, unr = verify_sk_dag_nodes(core.export_minimal_dag(teids), **BUDGETS["tool_dag"])
    return {int(e): dbm[int(e)] for e in teids}, not (ref or inv or unr)


def _theory_row(th):
    od = th.operational_dict()
    c = th.counts()
    return {"op_bytes": len(canon(od).encode("utf-8")), "processed_ground_keys": c["processed_ground_keys"],
            "processed_ref_keys": c["processed_ref_keys"], "active_red": c["active_red"], "active_bal": c["active_bal"],
            "dormant": c["dormant"], "theory_wall_cum": theory_wall_of(th)}


def reproduce_e2(P, seed, scale):
    periods, allocs, refresh, freeze, cyc = schedule_of(P, scale)
    arms = list(P["e2"]["arms"])
    stream = C.ProtoMindCore(make_core_config(P, seed, scale, "STREAM", False))
    endo = _endo_state(P, stream.cfg)
    theories = {a: C.OnlineTheory(make_core_config(P, seed, scale, a, False)) for a in arms}
    members, non_bytes = {}, [0]

    def sink_for(arm):
        def _sink(kind, period, blob):
            if type(blob) is not bytes:
                non_bytes[0] += 1
                blob = bytes(blob)
            members[f"e2/{arm}/P{int(period):02d}_{kind}.json"] = masked(loads_strict(blob, kind))
        return _sink

    sinks = {a: sink_for(a) for a in arms}
    refreshed, frozen_raw, pin, rows, active_g = [], {}, {}, {a: [] for a in arms}, []
    with V44.EvalCounter() as ec:
        for p in range(1, periods + 1):
            stream.step_period()
            if p in cyc and len(stream.promoted_tool_eids) >= 4:
                eres = endo.update(stream, **_call_args(P, "PersistentEndoState.update"))
                refreshed.append(p)
                active_g.append(len(endo.active_tier1_sorted()))
                for a in arms:
                    ec.active = True
                    try:
                        theories[a].refresh(stream, endo, eres, p, audit_sink=sinks[a])
                    finally:
                        ec.active = False
                    rows[a].append(_theory_row(theories[a]))
                if p == freeze:
                    for a in arms:
                        frozen_raw[a] = canon(theories[a].operational_dict()).encode("utf-8")
                    pin.update({
                        "old_edges": [[int(x), int(y), int(e)] for (x, y), e in sorted(stream.app_cache.items()) if e is not None],
                        "old_rep": {str(k): v for k, v in endo.rep_tree.items()},
                        "old_teids": [int(e) for e in stream.promoted_tool_eids],
                        "core_ground_keys_at_freeze": sorted(f"{a}=={b}" for a, b in set(endo.gk_pair) | set(endo.gk_refcount)),
                    })
    teids = [int(e) for e in stream.promoted_tool_eids]
    pin.update({"freeze_period": freeze,
                "new_edges": [[int(x), int(y), int(e)] for (x, y), e in sorted(stream.app_cache.items()) if e is not None],
                "new_rep": {str(k): v for k, v in endo.rep_tree.items()}, "new_teids": teids,
                "max_pat_size": int(stream.cfg.endo_max_pat_size)})
    for a in arms:
        members[f"e2/{a}/final.json"] = masked(theories[a].to_dict())
    dbm, dag_ok = _tool_db(stream, teids)
    return {"members": members, "frozen_raw": frozen_raw, "pin": pin, "refreshed": refreshed, "teids": teids,
            "dbm": dbm, "dag_ok": dag_ok, "discovered": len(stream.discovered), "eval_calls": ec.calls,
            "non_bytes": non_bytes[0], "cycles": {a: int(theories[a].ledger["cycles"]) for a in arms},
            "theory_wall": {a: theory_wall_of(theories[a]) for a in arms}, "rows": rows, "active_ground": active_g,
            "endo_state_bytes": len(canon(endo.to_dict()).encode("utf-8"))}


def reproduce_e3(P, seed, scale, arm):
    core = C.ProtoMindCore(make_core_config(P, seed, scale, arm, True))
    members, snaps, non_bytes = {}, [], [0]

    def _sink(kind, period, blob):
        if type(blob) is not bytes:
            non_bytes[0] += 1
            blob = bytes(blob)
        obj = loads_strict(blob, kind)
        members[f"e3/{arm}/P{int(period):02d}_{kind}.json"] = masked(obj)
        if kind == "snapshot":
            snaps.append({"period": obj["period"], "laws": len(obj["laws"]), "carried_out": obj["carried_laws_out_count"],
                          "dormant_out": obj["dormant_laws_out_count"]})

    core.audit_sink = _sink
    core.run_all_periods()
    th = core.online_theory
    held = {key(T(x["lhs"]), T(x["rhs"])) for x in th.active_red + th.active_bal + th.dormant_red + th.dormant_bal}
    members[f"e3/{arm}/final.json"] = masked(th.to_dict())
    members[f"e3/{arm}/period_logs.json"] = masked(core.period_logs)
    teids = [int(e) for e in core.promoted_tool_eids]
    dbm, dag_ok = _tool_db(core, teids)
    op = {"online_theory": th.operational_dict(), "online_law_hit_counts": core.online_law_hit_counts,
          "online_law_snapshot": core.online_law_snapshot}
    endo_b = len(canon(core._online_endo_state.to_dict()).encode("utf-8")) if core._online_endo_state is not None else 0
    op_b = len(canon(op).encode("utf-8"))
    return {
        "members": members, "teids": teids, "dbm": dbm, "dag_ok": dag_ok,
        "refreshed": sorted(int(n.split("/P")[1][:2]) for n in members if n.endswith("_cycle.json")),
        "discovered": len(core.discovered), "online_law_hits": int(core.online_law_hits),
        "online_law_evals_saved": int(core.online_law_evals_saved),
        "hits_by_source": {str(k): int(v) for k, v in sorted(core.online_law_hits_by_source.items())},
        "op_bytes": op_b, "endo_state_bytes": endo_b, "total_op_bytes": op_b + endo_b,
        "hit_counts": {str(k): int(v) for k, v in core.online_law_hit_counts.items()},
        "hit_count_keys": len(core.online_law_hit_counts), "hit_keys_outside": sum(1 for k in core.online_law_hit_counts if k not in held),
        "state_digest": core.state_digest(), "dangling": int(core.dangling_or_cyclic_errors),
        "overshoot": sum(1 for r in core.period_logs if int(r["exec_allocs_cum"]) > int(r["period_target_cap"])),
        "snapshots": snaps, "non_bytes": non_bytes[0], "cycles": int(th.ledger["cycles"]), "theory_wall": theory_wall_of(th),
    }


CORE_BLOB = re.compile(r".*/P\d\d_(cycle|revision|snapshot|trace)\.json")


def compare_members(rep, A, members, expected_names, loc):
    """Core-emitted blobs keep the Core's key order; runner-serialised members (final, period_logs) are canonical."""
    for n, m in sorted(members.items()):
        if n in A.data:
            ok = masked(A.data[n]) == m if CORE_BLOB.fullmatch(n) else \
                canon(V44._strip_wall(A.data[n])) == canon(V44._strip_wall(json.loads(m)))
        else:
            ok = False
        rep.check("reproduced_member_equals_archive", ok, f"{loc}/{n}", None if n in A.data else "absent",
                  "equal after masking wall-clock values")
    rep.eq("reproduced_members_equal_archived_set", sorted(members), sorted(expected_names), loc)


# ----------------------------------------------------------------------------------------------
# prospective evaluation (PROTOCOL e2.evaluation)
# ----------------------------------------------------------------------------------------------
def ground_relations(edges, rep_tree, tool_eids, max_pat):
    """gk -> [supporting edges] and gk -> pair, for ground relations of raw app edges (own orientation)."""
    mp, pr = {}, {}
    for fi, ai, eid in edges:
        rf, ra, re_ = rep_tree.get(int(fi)), rep_tree.get(int(ai)), rep_tree.get(int(eid))
        if rf is None or ra is None or re_ is None:
            continue
        lt, rt = (T(rf), T(ra)), T(re_)
        if lt == rt or size(lt) > max_pat or size(rt) > max_pat:
            continue
        ori = orient(lt, rt)
        if ori is None or ori[2] != 0 or has_prim_ks(ori[0], tool_eids) or has_prim_ks(ori[1], tool_eids):
            continue
        gk = key(ori[0], ori[1])
        mp.setdefault(gk, []).append((int(fi), int(ai), int(eid)))
        pr.setdefault(gk, (ori[0], ori[1]))
    return mp, pr


def verify_prospective(rep, P, A, seed, scale, arms, freeze_teids, ldb_all, ere_exp_keys):
    loc = f"seed={seed}/e2/prospective"
    pin = A.data.get("e2/prospective_inputs.json")
    if not rep.check("prospective_inputs_present", pin is not None, loc):
        return None
    periods, allocs, refresh, freeze, cyc = schedule_of(P, scale)
    max_pat = int(P["core_config_fixed"]["endo_max_pat_size"])
    acc = acc_of(P)
    rep.eq("prospective_freeze_period", pin["freeze_period"], freeze, loc)
    rep.eq("prospective_max_pat_size", pin["max_pat_size"], max_pat, loc)
    new_edges = {(int(a), int(b), int(c)) for a, b, c in pin["new_edges"]}
    old_edges = {(int(a), int(b), int(c)) for a, b, c in pin["old_edges"]}
    new_rep = {int(k): v for k, v in pin["new_rep"].items()}
    old_rep = {int(k): v for k, v in pin["old_rep"].items()}
    rep.check("old_edges_subset_of_new_edges", old_edges <= new_edges, loc)
    new_teids = [int(e) for e in pin["new_teids"]]
    rep.check("freeze_teids_prefix_of_final", new_teids[:len(freeze_teids)] == freeze_teids, loc)
    m16, _ = ground_relations(sorted(old_edges), old_rep, freeze_teids, max_pat)
    m20, p20 = ground_relations(sorted(new_edges), new_rep, new_teids, max_pat)
    aen, mix, old = {}, {}, {}
    for gk, el in sorted(m20.items()):
        if gk in m16:
            continue
        uniq = sorted(set(el))
        in_o = [e for e in uniq if e in old_edges]
        (aen if not in_o else old if len(in_o) == len(uniq) else mix)[gk] = uniq
    ek = list(pin["eval_keys"])
    rep.nonempty("evaluation_set_nonempty", ek, loc)
    rep.eq("evaluation_set_equals_rebuilt_all_edges_new", ek, sorted(aen), loc)
    core_gk = set(pin["core_ground_keys_at_freeze"])
    rep.nonempty("core_ground_keys_at_freeze_nonempty", core_gk, loc)
    ev_pairs = {k: p20[k] for k in ek if k in p20}
    rep.check("evaluation_keys_supported_by_raw_edges", len(ev_pairs) == len(ek), loc, len(ek) - len(ev_pairs), 0)
    out = {"n_eval": len(ek), "all_edges_new": len(aen), "mixed_edges": len(mix), "old_edges_only": len(old),
           "key_leakage": sum(1 for k in ek if k in core_gk), "core_ground_keys_at_freeze": len(core_gk),
           "core_ground_keys_in_evaluator_old_map": sum(1 for k in core_gk if k in m16),
           "experience_keys_at_or_before_freeze": len(ere_exp_keys),
           "experience_leakage": sum(1 for k in ek if k in ere_exp_keys)}
    rep.check("experience_keys_within_core_ground_keys", ere_exp_keys <= core_gk, loc, len(ere_exp_keys - core_gk), 0)
    if ek and len(ev_pairs) == len(ek):
        ns = min(int(P["e2"]["evaluation"]["reproof_sample_size"]), len(ek))
        ldb_n = ldb_all(new_teids)
        idx = sorted(random.Random(int(seed) + int(P["e2"]["evaluation"]["reproof_sample_seed_offset"])).sample(range(len(ek)), ns))
        rep.eq("reproof_sample_indices_equal_registered_draw", pin["reproof_sample_indices"], idx, loc)
        status = {}
        escalated, falsified, unresolved = 0, 0, []
        for k in ek:
            l, r = J(ev_pairs[k][0]), J(ev_pairs[k][1])
            s, _ = verify_open_equiv_db(l, r, ldb_n, **BUDGETS["prospective_reproof"])
            if s != VerifyStatus.PROVED:
                escalated += 1
                s, _ = verify_open_equiv_db(l, r, ldb_n, **BUDGETS["tool_dag"])
            status[k] = s
            if s in (VerifyStatus.REFUTED, VerifyStatus.INVALID_EVIDENCE):
                falsified += 1
                rep.check("evaluation_relation_not_refuted_or_invalid", False, f"{loc}/{k}", s.value, "PROVED or UNRESOLVED")
            elif s != VerifyStatus.PROVED:
                unresolved.append(k)
        out["reproof_sampled"] = ns
        out["reproof_failures"] = sum(1 for i in idx if status[ek[i]] != VerifyStatus.PROVED)
        out["full_set_reproof"] = {"relations": len(ek), "budget_escalations": escalated, "refuted_or_invalid": falsified,
                                   "unresolved_within_budget": unresolved}
        rep.check("evaluation_set_has_no_refuted_or_invalid_relation", falsified == 0, loc, falsified, 0)
    out["arms"] = {}
    n = len(ek)
    for arm in arms:
        fz = A.data.get(f"e2/{arm}/frozen_P{freeze:02d}.json")
        pr = A.data.get(f"e2/{arm}/prospective.json")
        aloc = f"{loc}/{arm}"
        if not rep.check("frozen_and_prospective_present", fz is not None and pr is not None, aloc) or len(ev_pairs) != len(ek):
            continue
        red = [(T(x["lhs"]), T(x["rhs"])) for x in fz["active_red"]]
        bal = [(T(x["lhs"]), T(x["rhs"])) for x in fz["active_bal"]]
        pj = Pool(red, [], set(), acc["rw_steps"])
        pa = Pool(red, bal, set(), acc["rw_steps"])
        gate_a = C.AccessibilityGate(fz["active_red"], fz["active_bal"], base_keys=(), dormant_keys=(),
                                     **{k: acc[k] for k in ("rw_steps", "max_nodes", "max_term_size", "short_steps")})
        cls_j, cls_a = {}, {}
        for k in ek:
            l, r = ev_pairs[k]
            # own: MEMBER / J (join_r fully independent), EQ; S / L / NONE need the Core's bounded entailment search
            nl, nr = pj.nf.path(l)[0], pj.nf.path(r)[0]
            cls_j[k] = "MEMBER" if k in pj.keys else "J" if nl == nr else "OTHER"
            if k in pa.keys:
                own = "MEMBER"
            elif nl == nr:
                own = "J"
            else:
                ori = orient(nl, nr)
                own = "EQ" if ori is not None and key(ori[0], ori[1]) in pa.keys else None
            core_cls = gate_a.classify(J(l), J(r), with_witness=False)[0]
            rep.check("prospective_acc_class_own_vs_core", own is None and core_cls in ("S", "L", "NONE") or own == core_cls,
                      f"{aloc}/{k}", own, core_cls)
            cls_a[k] = own if own is not None else core_cls
        a_set = {k for k, c in cls_a.items() if c in ("MEMBER", "J", "EQ", "S", "L")}
        j_set = {k for k, c in cls_j.items() if c in ("MEMBER", "J")}
        by_class = dict(Counter(cls_a.values()))
        rate = lambda m: round(m / n, 8) if n else 0.0  # noqa: E731
        rep.eq("prospective_n_eval", pr["n_eval"], n, aloc)
        rep.eq("prospective_acc_count", pr["acc_count"], len(a_set), aloc)
        rep.eq("prospective_join_r_count", pr["join_r_count"], len(j_set), aloc)
        rep.eq("prospective_acc_by_class", pr["acc_by_class"], by_class, aloc)
        rep.eq("prospective_acc_explained_keys", sorted(x["key"] for x in pr["acc_explained"]), sorted(a_set), aloc)
        rep.eq("prospective_join_r_explained_keys", sorted(x["key"] for x in pr["join_r_explained"]), sorted(j_set), aloc)
        rep.eq("prospective_acc_rate", pr["acc_rate"], rate(len(a_set)), aloc)
        rep.eq("prospective_join_r_rate", pr["join_r_rate"], rate(len(j_set)), aloc)
        wfail = 0
        for lst, pool, name, cmap in ((pr["acc_explained"], pa, "acc", cls_a), (pr["join_r_explained"], pj, "join_r", cls_j)):
            for x in lst:
                lr = ev_pairs.get(x["key"])
                ok = lr is not None and x["class"] == cmap.get(x["key"])
                why = "class_or_key_mismatch"
                if ok:
                    ok, why = replay_gate_witness(lr[0], lr[1], x["class"], x["witness"], pool, [], acc)
                wfail += int(not ok)
                rep.check(f"prospective_{name}_witness_replay", ok, f"{aloc}/{x['key']}", why, "ok")
        out["arms"][arm] = {"acc_count": len(a_set), "join_r_count": len(j_set), "acc_by_class": by_class, "witness_failures": wfail,
                            "acc_rate": rate(len(a_set)), "join_r_rate": rate(len(j_set)), "acc_frac": [len(a_set), n],
                            "join_frac": [len(j_set), n]}
    return out


# ----------------------------------------------------------------------------------------------
# E2 (one seed)
# ----------------------------------------------------------------------------------------------
AUDIT_P = re.compile(r"/P(\d\d)_")
TRACE_MEMBER = re.compile(r"e3/(\w+)/P(\d\d)_trace\.json")


def integrity_keys(arm, e3):
    ks = {"accounting_boundary_found", "accounting_boundary_missing", "audit_coverage_violations", "operational_law_violations"}
    if arm["revision"]:
        ks |= {"deleted_keys_in_operational", "experience_witness_failures", "revision_bad_epistemic", "revision_cycles",
               "revision_final_state_mismatch", "revision_modified_reproof_failures", "revision_witness_failures"}
    if arm["gate"]:
        ks |= {"base_gate_decisions", "base_gate_witnesses", "expansion_gate_witnesses"}
    if arm["experience"]:
        ks |= {"experience_decisions", "experience_witnesses"}
    if e3:
        ks |= {"budget_overshoot", "dangling_or_cyclic_errors", "hit_count_keys_outside_theory", "snapshot_coverage_violations"}
    return sorted(ks)


def integrity_mine(res, cov, extra=None):
    m = {"accounting_boundary_found": res["accounting_found"], "accounting_boundary_missing": res["accounting_missing"],
         "base_gate_decisions": res["base_gate_decisions"], "base_gate_witnesses": res["gate_witnesses"]["base"],
         "expansion_gate_witnesses": res["gate_witnesses"]["expansion"], "deleted_keys_in_operational": res["deleted_in_operational"],
         "operational_law_violations": res["law_violations"], "audit_coverage_violations": cov,
         "revision_cycles": res["revision"]["cycles"], "revision_witness_failures": res["revision"]["failures"],
         "revision_final_state_mismatch": res["revision"]["final_state_mismatch"],
         "revision_modified_reproof_failures": res["revision"]["mod_dag_fail"], "revision_bad_epistemic": res["label_violations"],
         "experience_witness_failures": res["experience"]["witness_failures"], "experience_witnesses": res["experience"]["witnesses"],
         "experience_decisions": res["experience_decisions_total"]}
    m.update(extra or {})
    return m


def check_seed_result_arm(rep, res, ra, arm, A, prefix, aloc, cov, extra=None):
    for k in ("final_inventory", "final_active", "final_dormant", "peak_revision_input", "peak_active", "theory_vops"):
        rep.eq("runner_vs_recomputed:" + k, res.get(k), ra.get(k), aloc)
    for k in ("new_materialised", "rematerialised_base", "rematerialised_derived", "rematerialised_total", "same_cycle_removed_new",
              "witness_intact", "witness_broken", "witness_unrecorded", "per_cycle"):
        rep.eq("runner_vs_recomputed:churn." + k, res["churn"][k], ra["churn"][k], aloc)
    rep.eq("runner_vs_recomputed:phase2", res["phase2"], ra["phase2"], aloc)
    rep.near("runner_vs_recomputed:theory_wall_sec", res.get("theory_wall_sec"), ra["theory_wall_sec"], aloc, 1e-9)
    rep.check("seed_result_ledger_equals_final_ledger", ra["ledger"] == res.get("ledger"), aloc)
    rep.eq("runner_vs_recomputed:audit_counts", V44.audit_counts_of(A, prefix), ra["audit_counts"], aloc)
    fin = A.data[f"{prefix}final.json"]
    rep.eq("runner_vs_recomputed:law_shape_final", law_shape(fin["active_red"] + fin["active_bal"]), ra["law_shape_final"], aloc)
    ig = ra["integrity"]
    need = integrity_keys(arm, extra is not None)
    if not arm["revision"] and "experience_witness_failures" in ig:
        need = sorted([*need, "experience_witness_failures"])
    rep.eq("integrity_fields_exact", sorted(ig), need, aloc)
    mine = integrity_mine(res, cov, extra)
    for k in need:
        rep.eq("runner_vs_recomputed:integrity." + k, mine.get(k), ig.get(k), aloc)
    if arm["experience"]:
        rep.eq("runner_vs_recomputed:experience", res["experience_metrics"], ra.get("experience"), aloc)
    else:
        rep.check("logical_arm_has_no_experience_metrics", ra.get("experience") is None, aloc)
    mods = set()
    if arm["revision"]:
        for n in A.order:
            if n.startswith(prefix) and n.endswith("_revision.json"):
                for ev in A.data[n]["decision_log"]:
                    if ev["action"].startswith("MODIFY_"):
                        mods.add((ev["action"], canon([[ev["orig_lhs"], ev["orig_rhs"]], [ev["new_lhs"], ev["new_rhs"]]])))
    for ex in ra.get("modification_examples", []):
        rep.check("modification_example_in_decision_log", (ex["action"], canon([ex["orig"], ex["new"]])) in mods, aloc, ex["action"], "present")


def verify_e2(rep, P, S, rdir, seed, scale, timing):
    zp = Path(rdir) / f"seed_{seed}.zip"
    loc = f"seed={seed}"
    if not rep.check("seed_zip_present", zp.exists(), loc, str(zp)):
        return None
    A = V44.Arch(zp)
    rep.check("seed_zip_strict_json_and_integrity", not A.errors, loc, A.errors[:3], [])
    periods, allocs, refresh, freeze, cyc = schedule_of(P, scale)
    e2_arms, e3_arms = P["e2"]["arms"], P["e3"]["arms"]
    arms = {a: arm_cfg(P, a) for a in set(e2_arms) | set(e3_arms)}
    fixed = {"seed_result.json", "e2/prospective_inputs.json"}
    for a in e2_arms:
        for p in cyc:
            fixed.add(f"e2/{a}/P{p:02d}_cycle.json")
            if arms[a]["revision"]:
                fixed.add(f"e2/{a}/P{p:02d}_revision.json")
        fixed |= {f"e2/{a}/frozen_P{freeze:02d}.json", f"e2/{a}/prospective.json", f"e2/{a}/final.json"}
    for a in e3_arms:
        for p in cyc:
            fixed |= {f"e3/{a}/P{p:02d}_cycle.json", f"e3/{a}/P{p:02d}_snapshot.json"}
            if arms[a]["revision"]:
                fixed.add(f"e3/{a}/P{p:02d}_revision.json")
        fixed |= {f"e3/{a}/final.json", f"e3/{a}/period_logs.json"}
    have = set(A.order)
    rep.eq("seed_members_missing", sorted(fixed - have), [], loc)
    rep.eq("seed_members_unexpected", sorted(n for n in have - fixed if not (TRACE_MEMBER.fullmatch(n) and TRACE_MEMBER.fullmatch(n).group(1) in e3_arms)), [], loc)
    if fixed - have:
        return None
    sr = A.data["seed_result.json"]
    sidx = [x for x in (S.get("seeds") or []) if x.get("seed") == seed]
    rep.eq("summary_has_seed_once", len(sidx), 1, loc)
    if sidx:
        rep.check("summary_seed_entry_equals_archived_seed_result", canon(sidx[0]) == canon(sr), loc)
    for a in e2_arms:
        fi = A.index[f"e2/{a}/frozen_P{freeze:02d}.json"]
        later = [A.index[n] for n in A.order if re.match(r"e[23]/", n) and (
            (AUDIT_P.search(n) and int(AUDIT_P.search(n).group(1)) > freeze)
            or n.endswith(("prospective.json", "final.json", "prospective_inputs.json", "period_logs.json")))]
        rep.check("frozen_written_before_any_later_member", bool(later) and all(fi < j for j in later), f"{loc}/{a}", fi, min(later) if later else None)
        rep.check("frozen_after_its_freeze_cycle_audit", A.index[f"e2/{a}/P{freeze:02d}_cycle.json"] < fi, f"{loc}/{a}")
    t0 = time.time()
    R = reproduce_e2(P, seed, scale)
    timing[f"reproduce_e2_{seed}"] = round(time.time() - t0, 2)
    rep.eq("reproduced_refresh_periods", R["refreshed"], list(cyc), loc)
    rep.check("tool_dag_proved_cleanly", R["dag_ok"], loc)
    rep.eq("reproduced_non_bytes_blobs", R["non_bytes"], 0, loc)
    rep.eq("reproduced_refresh_counts_per_arm", R["cycles"], {a: len(cyc) for a in e2_arms}, loc)
    arch_names = [n for n in A.order if n.startswith("e2/") and re.search(r"/(P\d\d_(cycle|revision)|final)\.json$", n)]
    compare_members(rep, A, R["members"], arch_names, loc)
    for a in e2_arms:
        rep.check("frozen_bytes_equal_reproduction", A.raw[f"e2/{a}/frozen_P{freeze:02d}.json"] == R["frozen_raw"].get(a), f"{loc}/{a}")
    pin = A.data["e2/prospective_inputs.json"]
    for k in ("freeze_period", "max_pat_size", "new_teids", "old_teids", "new_rep", "old_rep"):
        rep.eq("prospective_input_equals_reproduction:" + k, pin[k], R["pin"][k], loc)
    for k in ("old_edges", "new_edges"):
        rep.eq("prospective_input_equals_reproduction:" + k, sorted(map(list, pin[k])), sorted(map(list, R["pin"][k])), loc)
    rep.eq("prospective_input_equals_reproduction:core_ground_keys_at_freeze", sorted(pin["core_ground_keys_at_freeze"]), R["pin"]["core_ground_keys_at_freeze"], loc)
    e2r = sr["e2"]
    rep.eq("runner_vs_recomputed:stream_discovered_unique", R["discovered"], e2r["stream_discovered_unique"], loc)
    rep.eq("runner_vs_recomputed:e2_theory_eval_demand_calls", R["eval_calls"], e2r["theory_eval_demand_calls"], loc)
    rep.eq("runner_vs_recomputed:e2_endo_state_bytes", R["endo_state_bytes"], e2r["endo_state_bytes"], loc)
    rep.eq("e2_periods", e2r["periods"], periods, loc)
    rep.eq("e2_freeze_period", e2r["freeze_period"], freeze, loc)
    rep.eq("e2_seed", e2r["seed"], seed, loc)
    dbm = R["dbm"]
    ldb_fn = lambda t: [dbm[int(e)] for e in t]  # noqa: E731
    rl = []
    for i, p in enumerate(cyc):
        c = A.data[f"e2/RAW/P{p:02d}_cycle.json"]
        bk = [parse_key(k) for k in c["base_keys"]]
        rl.append({"active_ground_relations": R["active_ground"][i] if i < len(R["active_ground"]) else None,
                   "base_balanced": sum(1 for l, r in bk if size(l) == size(r)), "base_reducing": sum(1 for l, r in bk if size(l) > size(r)),
                   "n_tools": len(c["tool_eids"]), "period": p})
        ce = A.data.get(f"e2/ERE/P{p:02d}_cycle.json")
        if ce is not None and isinstance(ce.get("experience"), list):
            rep.eq("ere_experience_length_equals_active_ground_relations", len(ce["experience"]), rl[-1]["active_ground_relations"], f"{loc}/P{p:02d}")
    rep.eq("runner_vs_recomputed:refresh_log", e2r["refresh_log"], rl, loc)
    sres = {"e2": {}}
    proof_cache = {}
    for a in e2_arms:
        arm = arms[a]
        ra = e2r["arms"][a]
        aloc = f"{loc}/e2/{a}"
        res = analyze_arm(rep, P, A, f"e2/{a}/", seed, "e2", arm, cyc, ldb_fn, proof_cache, freeze=freeze, audit_ledger=ra["audit_ledger"])
        if "final_inventory" not in res:
            sres["e2"][a] = res
            continue
        cov, _ = V44.coverage_violations(A, f"e2/{a}/", R["refreshed"], arm["revision"], False)
        res["audit_coverage_violations"] = cov
        res["reproduced_theory_wall_sec"] = R["theory_wall"][a]
        check_seed_result_arm(rep, res, ra, arm, A, f"e2/{a}/", aloc, cov)
        rep.eq("runner_vs_recomputed:final_op_bytes", res["final_op_bytes"], ra["final_op_bytes"], aloc)
        fz = A.data[f"e2/{a}/frozen_P{freeze:02d}.json"]
        cf = A.data[f"e2/{a}/P{freeze:02d}_cycle.json"]
        floc = f"{aloc}/frozen"
        rep.eq("frozen_active_keys_equal_freeze_cycle", sorted(key(T(x["lhs"]), T(x["rhs"])) for x in fz["active_red"] + fz["active_bal"]), cf["active_out_keys"], floc)
        rep.eq("frozen_dormant_keys_equal_freeze_cycle", sorted(key(T(x["lhs"]), T(x["rhs"])) for x in fz["dormant_red"] + fz["dormant_bal"]), cf["dormant_out_keys"], floc)
        rep.eq("frozen_teids_equal_freeze_cycle", fz["teids"], cf["tool_eids"], floc)
        rep.eq("frozen_processed_equal_freeze_cycle", fz["processed_keys"], cf["processed_keys_out"], floc)
        rep.eq("frozen_examined_equal_freeze_cycle", fz["examined_keys"], cf["examined_keys_out"], floc)
        rep.eq("frozen_law_objects_proved_well_formed", law_object_violations(fz, fz["teids"]), 0, floc)
        fraw = A.raw[f"e2/{a}/frozen_P{freeze:02d}.json"]
        rep.check("frozen_serialisation_is_canonical", canon(fz).encode("utf-8") == fraw, floc)
        fz_inv = sum(len(fz[k]) for k in ("active_red", "active_bal", "dormant_red", "dormant_bal"))
        res["frozen_active"] = len(fz["active_red"]) + len(fz["active_bal"])
        rep.eq("runner_vs_recomputed:frozen_sha256", sha_b(fraw), ra["frozen_sha256"], floc)
        rep.eq("runner_vs_recomputed:frozen_active", len(fz["active_red"]) + len(fz["active_bal"]), ra["frozen_active"], floc)
        rep.eq("runner_vs_recomputed:freeze_inventory", fz_inv, ra["freeze_inventory"], floc)
        rep.eq("runner_vs_recomputed:late_growth", res["final_inventory"] - fz_inv, ra["late_growth"], floc)
        rows = ra["cycles"]
        rep.eq("runner_cycle_rows_count", len(rows), len(cyc), aloc)
        for i, p in enumerate(cyc[:len(rows)]):
            row, mine, rr_ = rows[i], res["per_cycle"][i], R["rows"][a][i]
            rloc = f"{aloc}/P{p:02d}"
            want = {"period": p, "revision_input": mine["revision_input"], "active": mine["active"], "active_red": mine["active_red"],
                    "active_bal": mine["active_bal"], "dormant": mine["dormant"], "inventory": mine["inventory"],
                    "theory_vops_cum": mine["theory_vops_cum"], "base_gate_not_materialised": mine["base_gate_not_materialised"],
                    "gate_not_materialised": mine["gate_not_materialised"], "op_bytes": rr_["op_bytes"],
                    "metadata_counts": {"active_bal": rr_["active_bal"], "active_red": rr_["active_red"], "dormant": rr_["dormant"],
                                        "examined_keys": mine["examined_keys"], "processed_ground_keys": rr_["processed_ground_keys"],
                                        "processed_keys": mine["processed_keys"], "processed_ref_keys": rr_["processed_ref_keys"]}}
            rep.eq("runner_cycle_row_fields", sorted(row), sorted(list(want) + ["theory_wall_cum"]), rloc)
            for k, v in want.items():
                rep.eq("runner_cycle_row:" + k, row.get(k), v, rloc)
            rep.eq("reproduced_counts_equal_audit", [rr_["active_red"], rr_["active_bal"], rr_["dormant"]],
                   [mine["active_red"], mine["active_bal"], mine["dormant"]], rloc)
        wc = [r["theory_wall_cum"] for r in rows]
        rep.check("theory_wall_cum_monotone_and_final", bool(wc) and all(x <= y for x, y in zip(wc, wc[1:])) and abs(wc[-1] - ra["theory_wall_sec"]) < 1e-5, aloc)
        sres["e2"][a] = res
    for p_i, p in enumerate(cyc):
        for a in e2_arms:
            bs = sres["e2"][a].get("base_sets")
            if bs and sres["e2"]["RAW"].get("base_sets"):
                rep.eq("e2_arms_receive_identical_base_laws", bs[p_i], sres["e2"]["RAW"]["base_sets"][p_i], f"{loc}/{a}/P{p:02d}")
            rep.eq("e2_arms_receive_identical_tool_prefix", A.data[f"e2/{a}/P{p:02d}_cycle.json"]["tool_eids"],
                   A.data[f"e2/RAW/P{p:02d}_cycle.json"]["tool_eids"], f"{loc}/{a}/P{p:02d}")
    for a in e2_arms:
        sres["e2"][a].pop("base_sets", None)
    ere_keys = set()
    for a in e2_arms:
        if arms[a]["experience"]:
            for p in cyc:
                if p <= freeze:
                    ere_keys |= {key(T(x[0]), T(x[1])) for x in (A.data[f"e2/{a}/P{p:02d}_cycle.json"].get("experience") or [])}
    pros = verify_prospective(rep, P, A, seed, scale, e2_arms, [int(e) for e in A.data[f"e2/RAW/P{freeze:02d}_cycle.json"]["tool_eids"]], ldb_fn, ere_keys)
    if pros is not None:
        ev = e2r["eval_set"]
        keys_ = ("all_edges_new", "core_ground_keys_at_freeze", "core_ground_keys_in_evaluator_old_map", "experience_keys_at_or_before_freeze",
                 "experience_leakage", "key_leakage", "mixed_edges", "old_edges_only", "reproof_failures", "reproof_sampled")
        rep.eq("runner_vs_recomputed:eval_set.fields", sorted(ev), sorted(keys_), loc)
        for k in keys_:
            rep.eq("runner_vs_recomputed:eval_set." + k, pros.get(k), ev.get(k), loc)
        for a, o in pros["arms"].items():
            ra = e2r["arms"][a]["prospective"]
            rep.eq("runner_vs_recomputed:prospective", [o["acc_count"], o["join_r_count"], o["acc_rate"], o["join_r_rate"], o["acc_by_class"], o["acc_frac"][1]],
                   [ra["acc_count"], ra["join_r_count"], ra["acc_rate"], ra["join_r_rate"], ra["acc_by_class"], ra["n_eval"]], f"{loc}/e2/{a}")
    sres["pros"] = pros
    sres["eval_calls_e2"] = R["eval_calls"]
    sres["seed"] = seed
    sres["endo_state_bytes"] = R["endo_state_bytes"]
    return sres


# ----------------------------------------------------------------------------------------------
# E3 (one seed, one arm)
# ----------------------------------------------------------------------------------------------
def verify_e3(rep, P, S, rdir, seed, scale, arm_name, timing):
    zp = Path(rdir) / f"seed_{seed}.zip"
    loc = f"seed={seed}/e3/{arm_name}"
    if not rep.check("seed_zip_present", zp.exists(), loc, str(zp)):
        return None
    A = V44.Arch(zp)
    periods, allocs, refresh, freeze, cyc = schedule_of(P, scale)
    arm = arm_cfg(P, arm_name)
    sr = A.data.get("seed_result.json")
    if not rep.check("seed_result_present", sr is not None and arm_name in sr.get("e3", {}).get("arms", {}), loc):
        return None
    ra = sr["e3"]["arms"][arm_name]
    t0 = time.time()
    R = reproduce_e3(P, seed, scale, arm_name)
    timing[f"reproduce_e3_{seed}_{arm_name}"] = round(time.time() - t0, 2)
    rep.eq("reproduced_refresh_periods", R["refreshed"], list(cyc), loc)
    rep.check("tool_dag_proved_cleanly", R["dag_ok"], loc)
    rep.eq("reproduced_non_bytes_blobs", R["non_bytes"], 0, loc)
    compare_members(rep, A, R["members"], [n for n in A.order if n.startswith(f"e3/{arm_name}/")], loc)
    dbm = R["dbm"]
    ldb_fn = lambda t: [dbm[int(e)] for e in t]  # noqa: E731
    pc = {}
    res = analyze_arm(rep, P, A, f"e3/{arm_name}/", seed, "e3", arm, cyc, ldb_fn, pc, freeze=freeze, audit_ledger=ra["audit_ledger"])
    if "final_inventory" not in res:
        return None
    res["snapshot_laws_checked"], res["snapshot_violations"] = V44.verify_snapshots(rep, A, f"e3/{arm_name}/", R["refreshed"], ldb_fn, pc, loc)
    acov, scov = V44.coverage_violations(A, f"e3/{arm_name}/", R["refreshed"], arm["revision"], True)
    res["audit_coverage_violations"] = acov
    hko = R["hit_keys_outside"] if arm["mode"] == "coherent" else 0
    extra = {"snapshot_coverage_violations": scov, "budget_overshoot": R["overshoot"], "dangling_or_cyclic_errors": R["dangling"],
             "hit_count_keys_outside_theory": hko}
    if arm["experience"]:
        just, hcs = res["justified_keys"], R["hit_counts"]
        fin_keys = set(A.data[f"e3/{arm_name}/P{cyc[-1]:02d}_cycle.json"]["active_out_keys"])
        res["experience_metrics"] = {
            "experience_justified_final": sum(1 for k in fin_keys if k in just),
            "downstream_of_experience": res["downstream_all"], **res["experience_split"],
            "experience_justified_hits": sum(hcs.get(k, 0) for k in just),
            "experience_justified_laws_with_hits": sum(1 for k in just if hcs.get(k, 0) > 0)}
    check_seed_result_arm(rep, res, ra, arm, A, f"e3/{arm_name}/", loc, acov, extra)
    res["reproduced_theory_wall_sec"] = R["theory_wall"]
    pl = A.data[f"e3/{arm_name}/period_logs.json"]
    rep.eq("period_logs_periods", [x["period"] for x in pl], list(range(1, periods + 1)), loc)
    rep.eq("e3_discovered_equals_final_period_log", int(pl[-1]["discovered_unique_cum"]), R["discovered"], loc)
    for k, mine in (("final_op_bytes", R["op_bytes"]), ("endo_state_bytes", R["endo_state_bytes"]), ("total_op_bytes", R["total_op_bytes"]),
                    ("discovered_unique", R["discovered"]), ("discovered_nonprimitive", R["discovered"] - 2),
                    ("online_law_hits", R["online_law_hits"]), ("online_law_evals_saved", R["online_law_evals_saved"]),
                    ("online_law_hits_by_source", R["hits_by_source"]), ("online_law_hit_count_keys", R["hit_count_keys"]),
                    ("state_digest", R["state_digest"]), ("snapshots", R["snapshots"])):
        rep.eq("runner_vs_recomputed:" + k, mine, ra.get(k), loc)
    res.update({"discovered_unique": R["discovered"], "online_law_hits": R["online_law_hits"], "online_law_evals_saved": R["online_law_evals_saved"],
                "final_op_bytes": R["op_bytes"], "total_op_bytes": R["total_op_bytes"], "budget_overshoot": R["overshoot"],
                "dangling": R["dangling"], "hit_keys_outside": hko, "snapshot_coverage_violations": scov,
                "run_process_sec": ra.get("run_process_sec")})
    res.pop("base_sets", None)
    return res


# ----------------------------------------------------------------------------------------------
# E1: static pins, live fixture, coverage reference, v1.8.0 equivalence
# ----------------------------------------------------------------------------------------------
PER_RUN_FIELDS = {"seed", "periods", "allocs_per_period", "law_refresh_periods", "online_law_feedback", "law_feedback_source",
                  "online_theory_mode", "coherent_gate", "coherent_delta", "coherent_schedule", "coherent_base_reconsider",
                  "coherent_retention", "online_revision_phase2_order", "online_revision_enable_phase2"}


def static_pins(P, manifest):
    pm_dir = REPO_ROOT / "protomind_core"
    out = {"core_version_ok": pm.__version__ == C.ProtoMindCore.VERSION == P["core_version_target"] == manifest.get("core_version"),
           "sk_engine_pinned_ok": sha_f(pm_dir / "sk_engine.py") == P["e1"]["pinned_sha256"]["sk_engine.py"],
           "verifier_pinned_ok": sha_f(pm_dir / "verifier.py") == P["e1"]["pinned_sha256"]["verifier.py"]}
    n = 0
    for f in sorted(pm_dir.glob("*.py")):
        for nd in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(nd, ast.Import):
                n += sum(1 for a in nd.names if a.name.split(".")[0].startswith("fkc"))
            elif isinstance(nd, ast.ImportFrom) and nd.module and nd.module.split(".")[0].startswith("fkc"):
                n += 1
    out["core_fkc_imports_eq"] = n
    code = "import sys, protomind_core.verifier; print('protomind_core.core' in sys.modules, 'protomind_core.sk_engine' in sys.modules)"
    r = subprocess.run([sys.executable, "-B", "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True)
    out["verifier_lazy_import_ok"] = r.stdout.strip() == "False False"
    bat = run_control_battery()
    exp_vs = {"ipc_valid_non_principal_instance_m4": ("PROVED", "proved_instance"),
              "infer_witness_forged_proved_law_rejected_m1": ("UNRESOLVED", "no_single_step_witness_found"),
              "deep_dag_node_resolved_high_max_depth_d1": ("PROVED", "proved_within_depth")}
    passed = (sum(1 for v in bat["semantic_refuted"].values() if v.get("status") == "REFUTED")
              + sum(1 for v in bat["invalid_evidence"].values() if v.get("status") == "INVALID_EVIDENCE")
              + sum(1 for k, (es, er) in exp_vs.items() if bat["valid_soundness"].get(k) == {"status": es, "reason": er})
              + sum(1 for v in bat["divergence_boundary"].values() if v.get("status") == "UNRESOLVED")
              + sum(1 for v in bat["diverging_context_rewrites"].values()
                    if v.get("nf_status") == "UNRESOLVED" and v.get("structural_status") == "PROVED" and v.get("structural_reason") == "proved_structural_weak"))
    total = sum(len(bat[k]) for k in ("semantic_refuted", "invalid_evidence", "valid_soundness", "divergence_boundary", "diverging_context_rewrites"))
    out["control_battery_failures_eq"] = int(total - passed)
    out["control_battery_total_ge"] = int(total)
    dbm, *_ = verify_sk_dag_nodes({0: "K", 1: "S"})

    class _Forged(VerifyCache):
        pass

    s1, _, _ = verify_rewrite_trace(0, 0, [], [], n_tools=1, lemma_db=[dbm[0]], cache={})
    s2, _, _ = verify_rewrite_trace(0, 0, [], [], n_tools=1, lemma_db=[dbm[0]], cache=_Forged())
    out["verifycache_forgery_rejected"] = s1 == VerifyStatus.INVALID_EVIDENCE and s2 == VerifyStatus.INVALID_EVIDENCE
    fields = {f.name for f in dataclasses.fields(C.CoreConfig)}
    fixed = set(P["core_config_fixed"])
    cfg_m = sorted((fields - fixed - PER_RUN_FIELDS) | (fixed - fields) | (PER_RUN_FIELDS - fields) | (fixed & PER_RUN_FIELDS))
    d = C.CoreConfig().to_dict()
    cfg_m += sorted(f"to_dict_missing:{k}" for k in fields if k not in d)
    out["config_registration_mismatches_eq"] = len(cfg_m)
    fd_m = []
    norm = lambda v: list(v) if isinstance(v, (tuple, list)) else v  # noqa: E731
    for name, spec in P["function_defaults"].items():
        fn = getattr(getattr(C, name.split(".")[0]), name.split(".")[1]) if "." in name else getattr(C, name)
        sig = inspect.signature(fn)
        for k, v in spec.items():
            if k not in sig.parameters or norm(sig.parameters[k].default) != norm(v):
                fd_m.append(f"{name}.{k}")
        for k, p in sig.parameters.items():
            if p.default is not inspect.Parameter.empty and k not in spec:
                fd_m.append(f"{name}.{k}:unregistered_default")
    out["function_default_mismatches_eq"] = len(fd_m)
    return out, cfg_m, fd_m


def live_fixture(P, seed, scale, timing):
    """Independent closed-loop fixture runs: ERE with sink + metadata/eval probes (A), ERE without sink and with a
    checkpoint (B), restore (C), REVISE_V17 with sink (D)."""
    out = {}
    ckpt_period = int(P["e1"]["checkpoint_period"])

    def build(arm, sink):
        core = C.ProtoMindCore(make_core_config(P, seed, scale, arm, True))
        core.audit_sink = sink
        return core

    t0 = time.time()
    blobs, non_bytes = [], [0]

    def sink(kind, period, blob):
        if not isinstance(blob, (bytes, bytearray)) or type(blob) is not bytes:
            non_bytes[0] += 1
            return
        blobs.append((kind, int(period), bytes(blob)))

    core_a = build("ERE", sink)
    ot = core_a.online_theory
    orig_refresh = ot.refresh
    depth, ecalls, pos_ctl = [0], [0], [0]
    meta = {"checked": 0, "violations": 0, "detail": []}

    def refresh_w(core, endo_state, eres, period_num, audit_sink=None):
        depth[0] += 1
        try:
            res = orig_refresh(core, endo_state, eres, period_num, audit_sink=audit_sink)
        finally:
            depth[0] -= 1
        act = {key(T(x["lhs"]), T(x["rhs"])) for x in ot.active_red + ot.active_bal}
        dm = [(T(l), T(r)) for l, r in endo_state.active_tier1_sorted()]
        dm = [(l, r) for l, r in dm if type(r) is int and is_app(l) and type(l[0]) is int and type(l[1]) is int]
        gk = {key(l, r) for l, r in dm}
        refc = [c for c in endo_state.refuted_candidates_list()
                if int(c["nvars"]) == 1 and int(c["support"]) >= 4 and size(T(c["lhs"])) + size(T(c["rhs"])) <= 5]
        refc.sort(key=lambda c: (-c["support"], (fmt(T(c["lhs"])), fmt(T(c["rhs"])))))
        rk = {key(T(c["lhs"]), T(c["rhs"])) for c in refc[:40]}
        v = []
        if not ot.processed_keys <= act:
            v.append("processed_not_in_active")
        if not ot.examined_keys <= act:
            v.append("examined_not_in_active")
        if ot.processed_n_tools != len(eres["tool_eids"]):
            v.append("processed_n_tools")
        if ot.processed_ground_keys != gk:
            v.append("processed_ground_keys_differ")
        if ot.processed_ref_keys != rk:
            v.append("processed_ref_keys_differ")
        meta["checked"] += 1
        meta["violations"] += len(v)
        if v:
            meta["detail"].append((int(period_num), v))
        return res

    ot.refresh = refresh_w
    oc, os_ = C.eval_demand, V44.sk_engine.eval_demand

    def wrapped(*a, **kw):
        if depth[0] > 0:
            ecalls[0] += 1
        else:
            pos_ctl[0] += 1
        return os_(*a, **kw)

    C.eval_demand = wrapped
    V44.sk_engine.eval_demand = wrapped
    try:
        for _ in range(core_a.cfg.periods):
            core_a.step_period()
        wrapped(("K", "S"))
    finally:
        C.eval_demand, V44.sk_engine.eval_demand = oc, os_
    out["A"] = {"core": core_a, "blobs": blobs, "non_bytes": non_bytes[0], "meta": meta, "eval_calls_in_refresh": ecalls[0],
                "eval_calls_outside_positive_control": pos_ctl[0], "digest": core_a.state_digest(),
                "ledger": dict(core_a.online_theory.ledger), "audit_ledger": dict(core_a.online_theory.audit_ledger)}
    timing["e1_live_A"] = round(time.time() - t0, 2)
    t1 = time.time()
    core_b = build("ERE", None)
    ck = None
    for p in range(1, core_b.cfg.periods + 1):
        core_b.step_period()
        if p == ckpt_period:
            ck = loads_strict(dumps_strict_json(core_b.checkpoint()), "checkpoint")
    out["B"] = {"digest": core_b.state_digest()}
    core_c = C.ProtoMindCore.from_checkpoint(ck)
    for _ in range(core_c.cfg.periods - ckpt_period):
        core_c.step_period()
    out["C"] = {"digest": core_c.state_digest()}
    audit_keys = []

    def scan(o, path):
        if isinstance(o, dict):
            for k, v in o.items():
                kl = str(k).lower()
                if "audit" in kl or "trace_record" in kl or kl == "online_law_snapshots":
                    audit_keys.append(path + "/" + str(k))
                scan(v, path + "/" + str(k))
        elif isinstance(o, list):
            for i, v in enumerate(o):
                scan(v, f"{path}[{i}]")

    scan(ck, "checkpoint")
    out["checkpoint_audit_keys"] = audit_keys
    timing["e1_live_B_C"] = round(time.time() - t1, 2)
    t2 = time.time()
    blobs_d = []
    core_d = build("REVISE_V17", lambda kind, period, blob: blobs_d.append((kind, int(period), bytes(blob))))
    for _ in range(core_d.cfg.periods):
        core_d.step_period()
    out["D"] = {"core": core_d, "blobs": blobs_d}
    timing["e1_live_D"] = round(time.time() - t2, 2)
    return out


def coverage_reference(P, seed, core_a, last_cycle):
    """PROTOCOL e1.coverage_reference: the Core's _ExperienceCoverage against this verifier's fresh-normaliser
    reference (and against this verifier's own incremental coverage)."""
    rw = int(P["core_config_fixed"]["online_revision_rw_steps"])
    base = set(last_cycle["base_keys"])
    th = core_a.online_theory
    R = sorted([(T(x["lhs"]), T(x["rhs"])) for x in th.active_red], key=lambda p: sort_key(p[0], p[1], base))
    G = [(T(a), T(b)) for a, b in core_a._online_endo_state.active_tier1_sorted()]
    Rj, Gj = [[J(l), J(r)] for l, r in R], [[J(a), J(b)] for a, b in G]
    ex_R = naive_executable(R, G, rw)
    mism, own_mism, probes, details = 0, 0, 0, []
    core_cov = C._ExperienceCoverage([tuple(x) for x in Rj], Gj, rw)
    own_cov = Coverage(R, G, rw)
    for i, (l, r) in enumerate(R):
        Rm = R[:i] + R[i + 1:]
        ex_m = naive_executable(Rm, G, rw)
        ref = bool(ex_R - ex_m)
        c_rem = core_cov.contributes_remove(i) is not None
        core_m = C._ExperienceCoverage([tuple(x) for x in Rj[:i] + Rj[i + 1:]], Gj, rw)
        c_add = core_m.contributes_add(J(l), J(r), i) is not None
        ref_add = bool(ex_R - ex_m)
        o_rem = own_cov.contrib_remove(i) is not None
        o_add = Coverage(Rm, G, rw).contrib_add(l, r, i) is not None
        probes += 2
        for tag, c, rf in (("remove", c_rem, ref), ("add", c_add, ref_add)):
            if c != rf:
                mism += 1
                details.append({"probe": tag, "law": key(l, r), "core": c, "reference": rf})
        own_mism += int(o_rem != ref) + int(o_add != ref_add)
    decs = [d for d in (last_cycle["expansion"]["gate"].get("experience_decisions") or [])]
    n_rand = min(int(P["e1"]["coverage_reference_random_add_probes"]), len(decs))
    rng = random.Random(int(seed) + int(P["e1"]["coverage_reference_seed_offset"]))
    sorts = [sort_key(l, r, base) for l, r in R]
    for d in rng.sample(decs, n_rand):
        l, r = T(d["lhs"]), T(d["rhs"])
        prio = bisect.bisect_left(sorts, sort_key(l, r, base))
        Ra = R[:prio] + [(l, r)] + R[prio:]
        ref = bool(naive_executable(Ra, G, rw) - ex_R)
        c = core_cov.contributes_add(J(l), J(r), prio) is not None
        o = own_cov.contrib_add(l, r, prio) is not None
        probes += 1
        if c != ref:
            mism += 1
            details.append({"probe": "random_add", "law": key(l, r), "core": c, "reference": ref})
        own_mism += int(o != ref)
    return {"mismatches": mism, "probes": probes, "random_add_probes": n_rand, "relations": len(G), "theory_reducing": len(R),
            "own_incremental_vs_reference_mismatches": own_mism, "mismatch_records": details}


V18_ARMS = ("RAW", "REVISE_V17", "COHERENT", "COHERENT_NO_GATE", "COHERENT_NO_DELTA", "COHERENT_NO_SCHEDULE")


def v18_equivalence(rep, P, seed, scale, timing):
    t0 = time.time()
    tmp = Path(tempfile.mkdtemp(prefix="fkc045_verify_v18_"))
    zp = tmp / "parent.zip"
    r = subprocess.run(["git", "-c", "core.autocrlf=false", "-C", str(REPO_ROOT), "archive", "--format=zip", "-o", str(zp), P["parent_commit"]],
                       capture_output=True, text=True)
    if not rep.check("parent_commit_archive_created", r.returncode == 0 and zp.exists(), "e1/v18", r.stderr[:200], "ok"):
        return None
    root_old = tmp / "old"
    with zipfile.ZipFile(zp) as z:
        z.extractall(root_old)
    script = FKC_DIR / "diagnostics" / "equiv_digest.py"
    res = {}
    for arm in V18_ARMS:
        outs = {}
        for tag, root in (("v18", root_old), ("v19", REPO_ROOT)):
            of = tmp / f"{tag}_{arm}.json"
            rr = subprocess.run([sys.executable, "-B", str(script), str(root), arm, str(seed), str(scale), str(of)],
                                capture_output=True, text=True, cwd=str(tmp))
            if rr.returncode != 0 or not of.exists():
                rep.check("v18_equivalence_run", False, f"e1/v18/{arm}/{tag}", rr.stderr[-300:], "exit 0")
                outs[tag] = None
            else:
                outs[tag] = loads_strict(of.read_bytes(), str(of))
        if outs["v18"] is None or outs["v19"] is None:
            continue
        a, b = outs["v18"], outs["v19"]
        diff = sorted(k for k in set(a) | set(b) if k not in ("core_version", "process_sec") and canon(a.get(k)) != canon(b.get(k)))
        res[arm] = {"diff_fields": diff, "revision_cycles": len(b.get("revision_sha", [])), "v18_version": a.get("core_version"),
                    "v19_version": b.get("core_version")}
        rep.check("v18_equivalence_identical_fields", not diff, f"e1/v18/{arm}", diff, [])
    timing["e1_v18_equivalence"] = round(time.time() - t0, 2)
    shutil.rmtree(tmp, ignore_errors=True)
    return res


def count_fail(rep, prefix, names):
    return sum(1 for m in rep.mismatches if m["location"].startswith(prefix) and m["check"] in names)


GATE_CHECKS = ("base_gate_witness_replay", "expansion_witness_replay", "base_gate_record_is_uncarried_base_key",
               "expansion_witness_class_counted", "expansion_witness_round_supported")


def verify_e1(rep, P, S, rdir, manifest, timing):
    seed, scale = int(P["seeds"]["e1_fixture"]), float(P["e1"]["scale"])
    cyc = schedule_of(P, scale)[4]
    obs = {}
    pins, cfg_list, fd_list = static_pins(P, manifest)
    obs.update(pins)
    zp = Path(rdir) / "e1_fixture.zip"
    if not rep.check("e1_fixture_zip_present", zp.exists(), "e1", str(zp)):
        return obs
    F = V44.Arch(zp)
    rep.check("e1_zip_strict_json_and_integrity", not F.errors, "e1", F.errors[:3], [])
    exp = {"scoped_knowledge.json", "coverage_reference.json"}
    for pre in ("ere/", "revise_v17/"):
        for p in cyc:
            exp |= {f"{pre}P{p:02d}_cycle.json", f"{pre}P{p:02d}_revision.json", f"{pre}P{p:02d}_snapshot.json"}
    live = live_fixture(P, seed, scale, timing)
    A, B, Cc, D = live["A"], live["B"], live["C"], live["D"]
    traces = {f"{pre}P{p:02d}_trace.json" for pre, bl in (("ere/", A["blobs"]), ("revise_v17/", D["blobs"])) for k, p, _ in bl if k == "trace"}
    rep.eq("e1_members_missing", sorted(exp - set(F.order)), [], "e1")
    rep.eq("e1_members_unexpected", sorted(set(F.order) - exp - traces), [], "e1")
    if exp - set(F.order):
        return obs
    for pre, blobs in (("ere/", A["blobs"]), ("revise_v17/", D["blobs"])):
        got = {f"{pre}P{p:02d}_{k}.json": b for k, p, b in blobs}
        rep.eq("e1_live_audit_members_equal_archive", sorted(got), sorted(n for n in F.order if n.startswith(pre)), "e1/" + pre)
        for n, b in got.items():
            if n in F.data:
                rep.check("e1_archived_audit_equals_independent_rerun", masked(F.data[n]) == masked(loads_strict(b, n)), "e1/" + n)
    teids_a = [int(e) for e in A["core"].promoted_tool_eids]
    teids_d = [int(e) for e in D["core"].promoted_tool_eids]
    dbm_a = verify_sk_dag_nodes(A["core"].export_minimal_dag(teids_a), **BUDGETS["tool_dag"])[0]
    dbm_d = verify_sk_dag_nodes(D["core"].export_minimal_dag(teids_d), **BUDGETS["tool_dag"])[0]
    arms = {}
    for pre, name, dbm in (("ere/", "ERE", dbm_a), ("revise_v17/", "REVISE_V17", dbm_d)):
        arms[name] = analyze_arm(rep, P, F, pre, "e1", "e1", arm_cfg(P, name), cyc,
                                 (lambda m: (lambda t: [m[int(e)] for e in t]))(dbm), {}, need_final=False)
    if any("revision" not in a for a in arms.values()):
        rep.check("e1_fixture_audits_complete", False, "e1")
        return obs
    ere, r17 = arms["ERE"], arms["REVISE_V17"]
    obs["gate_witnesses_checked_ge"] = sum(sum(a["gate_witnesses"].values()) for a in arms.values())
    obs["gate_witness_failures_eq"] = count_fail(rep, "seed=e1/", GATE_CHECKS)
    obs["experience_witness_failures_eq"] = ere["experience"]["witness_failures"] + ere["experience"]["negative_violations"]
    obs["experience_witnesses_checked_ge"] = ere["experience"]["witnesses"]
    obs["revision_witness_failures_eq"] = sum(a["revision"]["failures"] for a in arms.values())
    obs["revision_cycles_checked_ge"] = sum(a["revision"]["cycles"] for a in arms.values())
    obs["deleted_keys_in_operational_eq"] = sum(a["deleted_in_operational"] for a in arms.values())
    obs["label_violations_eq"] = sum(a["label_violations"] for a in arms.values())
    obs["accounting_boundary_missing_eq"] = sum(a["accounting_missing"] for a in arms.values())
    obs["accounting_boundary_found_ge"] = sum(a["accounting_found"] for a in arms.values())
    obs["metadata_invariant_violations_eq"] = A["meta"]["violations"] + sum(a["metadata_violations"] for a in arms.values())
    obs["metadata_checked_cycles_ge"] = A["meta"]["checked"]
    obs["theory_eval_demand_calls_eq"] = A["eval_calls_in_refresh"]
    rep.check("eval_demand_positive_control_observed", A["eval_calls_outside_positive_control"] > 0, "e1")
    rep.check("coherent_metadata_live_detail", not A["meta"]["detail"], "e1", A["meta"]["detail"][:3], [])
    obs["audit_blobs_received_ge"] = len(A["blobs"])
    th = A["core"].online_theory
    held = {key(T(x["lhs"]), T(x["rhs"])) for x in th.active_red + th.active_bal + th.dormant_red + th.dormant_bal}
    obs["hit_count_keys_outside_theory_eq"] = sum(1 for k in A["core"].online_law_hit_counts if k not in held)
    ca, cd = V44.coverage_violations(F, "ere/", cyc, True, True), V44.coverage_violations(F, "revise_v17/", cyc, True, True)
    obs["audit_coverage_violations_eq"] = ca[0] + ca[1] + cd[0] + cd[1]
    obs["audit_non_bytes_blobs_eq"] = A["non_bytes"]
    obs["audit_isolation_digest_equal"] = A["digest"] == B["digest"]
    obs["checkpoint_record_fields_eq"] = len(live["checkpoint_audit_keys"])
    obs["checkpoint_roundtrip_digest_equal"] = Cc["digest"] == B["digest"]
    lg = A["ledger"]
    rep.eq("e1_live_ledger_vs_audits:peak_revision_input", lg["peak_revision_input"], ere["peak_revision_input"], "e1")
    rep.eq("e1_live_ledger_vs_audits:theory_vops", lg["expansion_verifier_db_ops"] + lg["revision_verifier_db_ops"], ere["theory_vops"], "e1")
    rep.eq("e1_live_audit_bytes_total", A["audit_ledger"]["audit_bytes_total"], sum(len(b) for k, _, b in A["blobs"] if k in ("cycle", "revision")), "e1")
    # scoped knowledge
    sk = F.data["scoped_knowledge.json"]
    live_sk = A["core"].discover_scoped_knowledge(A["core"]._online_endo_state.refuted_candidates_list())
    before = len(rep.mismatches)
    st = V44.verify_scoped(rep, sk, [dbm_a[e] for e in teids_a], teids_a, live_sk, "e1/scoped")
    obs["scoped_certificate_failures_eq"] = len(rep.mismatches) - before
    cnt_m = 0
    for k, kc in (("bounded_domain", "bounded_domain_count"), ("conditional_horn", "conditional_horn_count"),
                  ("image_guarded_universal", "image_guarded_universal_count")):
        cnt_m += int(sk[kc] != live_sk[kc]) + int(sk[kc] != len(sk[k])) + int(live_sk[kc] != len(live_sk[k]))
    obs["scoped_archive_count_mismatch_eq"] = cnt_m
    obs["conditional_horn_certificates_ge"] = st["horn"]
    fa = [(f"{pre}P{p:02d}", F.data[f"{pre}P{p:02d}_revision.json"]) for pre in ("ere/", "revise_v17/") for p in cyc]
    ep = V44.entailment_index_probe(rep, fa, int(P["e1"]["index_equivalence_seed_offset"]) + seed, int(P["e1"]["index_equivalence_random_queries"]), {})
    obs["entailment_index_mismatches_eq"], obs["entailment_index_queries_ge"], obs["entailment_index_mismatch_raises"] = \
        ep["mismatches"], ep["queries"], ep["mismatch_raises"]
    # coverage reference
    t0 = time.time()
    cr = coverage_reference(P, seed, A["core"], F.data[f"ere/P{cyc[-1]:02d}_cycle.json"])
    timing["e1_coverage_reference"] = round(time.time() - t0, 2)
    rep.eq("coverage_reference_relations_equal_last_cycle_experience", cr["relations"], len(F.data[f"ere/P{cyc[-1]:02d}_cycle.json"]["experience"] or []), "e1")
    rep.eq("own_incremental_coverage_equals_fresh_reference", cr["own_incremental_vs_reference_mismatches"], 0, "e1/coverage")
    obs["coverage_reference_mismatches_eq"], obs["coverage_reference_probes_ge"] = cr["mismatches"], cr["probes"]
    arc = F.data["coverage_reference.json"]
    for k in ("mismatches", "probes", "random_add_probes", "relations", "theory_reducing"):
        rep.eq("runner_vs_recomputed:e1.coverage_reference." + k, arc.get(k), cr[k], "e1")
    rep.eq("coverage_reference_mismatch_records_empty", arc.get("mismatch_records"), [], "e1")
    # v1.8.0 equivalence
    v18 = v18_equivalence(rep, P, seed, scale, timing)
    if v18 is not None and set(v18) == set(V18_ARMS):
        obs["v18_equivalence_diff_fields_eq"] = sum(len(v["diff_fields"]) for v in v18.values())
        obs["v18_equivalence_revision_cycles_ge"] = min(v["revision_cycles"] for a, v in v18.items() if a != "RAW")
    else:
        obs["v18_equivalence_diff_fields_eq"] = obs["v18_equivalence_revision_cycles_ge"] = None
        rep.check("v18_equivalence_complete", False, "e1/v18", None, list(V18_ARMS))
    # runner records
    e1s = S.get("e1") or {}
    rec = e1s.get("records", {})
    rep.eq("runner_vs_recomputed:e1.config_registration_mismatches", rec.get("config_registration_mismatches"), cfg_list, "e1")
    rep.eq("runner_vs_recomputed:e1.function_default_mismatches", rec.get("function_default_mismatches"), fd_list, "e1")
    rep.eq("runner_vs_recomputed:e1.scoped_counts", rec.get("scoped_counts"),
           {k: live_sk[k] for k in ("bounded_domain_count", "conditional_horn_count", "image_guarded_universal_count")}, "e1")
    for k in ("mismatches", "probes", "random_add_probes", "relations", "theory_reducing"):
        rep.eq("runner_vs_recomputed:e1.records.coverage_reference." + k, (rec.get("coverage_reference") or {}).get(k), cr[k], "e1")
    if v18:
        for arm, v in v18.items():
            rep.eq("runner_vs_recomputed:e1.v18_equivalence." + arm, (rec.get("v18_equivalence") or {}).get(arm), v, "e1")
    fx = rec.get("fixture", {})
    for tag, res, arm in (("ere", ere, arm_cfg(P, "ERE")), ("revise_v17", r17, arm_cfg(P, "REVISE_V17"))):
        ig = fx.get(tag + "_integrity", {})
        need = [k for k in integrity_keys(arm, False) if k not in ("audit_coverage_violations", "operational_law_violations")]
        rep.eq(f"runner_vs_recomputed:e1.{tag}_integrity.fields", sorted(ig), need, "e1")
        mine = integrity_mine(res, 0)
        for k in need:
            rep.eq(f"runner_vs_recomputed:e1.{tag}_integrity.{k}", ig.get(k), mine.get(k), "e1")
    for tag, core, blobs, pre in (("ere", A["core"], A["blobs"], "ere/"), ("revise_v17", D["core"], D["blobs"], "revise_v17/")):
        led, rl = dict(core.online_theory.ledger), fx.get(tag + "_ledger", {})
        for k, v in led.items():
            if "wall" not in k:
                rep.eq(f"runner_vs_recomputed:e1.{tag}_ledger.{k}", rl.get(k), v, "e1")
        sn = [loads_strict(b, "snapshot") for k, _p, b in blobs if k == "snapshot"]
        mine = [{"carried_out": s["carried_laws_out_count"], "dormant_out": s["dormant_laws_out_count"], "laws": len(s["laws"]),
                 "period": s["period"]} for s in sn]
        rep.eq(f"runner_vs_recomputed:e1.{tag}_snapshots", fx.get(tag + "_snapshots"), mine, "e1")
    rep.eq("runner_vs_recomputed:e1.ere_state_digest", fx.get("ere_state_digest"), A["digest"], "e1")
    rep.eq("runner_vs_recomputed:e1.ere_no_sink_state_digest", fx.get("ere_no_sink_state_digest"), B["digest"], "e1")
    rep.eq("runner_vs_recomputed:e1.ere_checkpoint_roundtrip_digest", fx.get("ere_checkpoint_roundtrip_digest"), Cc["digest"], "e1")
    rep.eq("runner_vs_recomputed:e1.revise_v17_state_digest", fx.get("revise_v17_state_digest"), D["core"].state_digest(), "e1")
    sub = e1s.get("v18_equivalence_subprocess_sec")
    rep.check("e1_process_sec_includes_v18_subprocess_sec", isinstance(sub, (int, float)) and 0 <= sub <= float(e1s.get("process_sec", -1)),
              "e1", sub, "0 <= v18_equivalence_subprocess_sec <= process_sec")
    return obs


# ----------------------------------------------------------------------------------------------
# hypotheses (own statistics; registry HYPOTHESES.json)
# ----------------------------------------------------------------------------------------------
TEST_DEFS = {
    "A1_coh18_no_gate_minus_coh18_join_r": ("e2", "join_r_rate", "COH18_NO_GATE", "COH18", None),
    "A2_coh18_base_exempt_minus_coh18_join_r": ("e2", "join_r_rate", "COH18_BASE_EXEMPT", "COH18", None),
    "A3_coh18_no_memory_minus_coh18_join_r": ("e2", "join_r_rate", "COH18_NO_MEMORY", "COH18", None),
    "A4_coh18_no_phase2_minus_coh18_join_r": ("e2", "join_r_rate", "COH18_NO_PHASE2", "COH18", None),
    "A5_coh18_minus_coh18_smallest_first_join_r": ("e2", "join_r_rate", "COH18", "COH18_SMALLEST_FIRST", None),
    "H2_v17_minus_ere_witness_intact": ("e2", "churn.witness_intact", "REVISE_V17", "ERE", None),
    "H3_ere_minus_coh18_join_r": ("e2", "join_r_rate", "ERE", "COH18", None),
    "H3_ere_minus_coh18_acc_ni": ("e2", "acc_rate", "ERE", "COH18", "rate"),
    "H4_join_r_rate_vs_raw_ni": ("e2", "join_r_rate", "ERE", "RAW", "rate"),
    "H4_join_r_rate_vs_revise_v17_ni": ("e2", "join_r_rate", "ERE", "REVISE_V17", "rate"),
    "H4_acc_rate_vs_raw_ni": ("e2", "acc_rate", "ERE", "RAW", "rate"),
    "H4_acc_rate_vs_revise_v17_ni": ("e2", "acc_rate", "ERE", "REVISE_V17", "rate"),
    "H5_e2_raw_minus_ere_inventory": ("e2", "final_inventory", "RAW", "ERE", None),
    "H5_e2_revise_v17_minus_ere_inventory": ("e2", "final_inventory", "REVISE_V17", "ERE", None),
    "H5_e3_raw_minus_ere_inventory": ("e3", "final_inventory", "RAW", "ERE", None),
    "H5_e3_revise_v17_minus_ere_inventory": ("e3", "final_inventory", "REVISE_V17", "ERE", None),
    "H6_discovery_ni_vs_coh18": ("e3", "discovered_unique", "ERE", "COH18", "relative"),
    "H6_discovery_ni_vs_revise_v17": ("e3", "discovered_unique", "ERE", "REVISE_V17", "relative"),
    "H7_ere_minus_coh18_evals_saved": ("e3", "online_law_evals_saved", "ERE", "COH18", None),
    "H8_ere_minus_no_phase2_join_r": ("e2", "join_r_rate", "ERE", "COH18_NO_PHASE2", None),
    "H8_no_phase2_minus_ere_frozen_active": ("e2", "frozen_active", "COH18_NO_PHASE2", "ERE", None),
}
OBS_MAP = {
    "H2": {"fewer_witness_intact_than_v17": "H2_v17_minus_ere_witness_intact"},
    "H3": {"higher_join_r_than_coh18": "H3_ere_minus_coh18_join_r", "acc_ni_vs_coh18": "H3_ere_minus_coh18_acc_ni"},
    "H4": {"join_r_rate_vs_raw_ni": "H4_join_r_rate_vs_raw_ni", "join_r_rate_vs_revise_v17_ni": "H4_join_r_rate_vs_revise_v17_ni",
           "acc_rate_vs_raw_ni": "H4_acc_rate_vs_raw_ni", "acc_rate_vs_revise_v17_ni": "H4_acc_rate_vs_revise_v17_ni"},
    "H5": {"e2_smaller_inventory_than_revise_v17": "H5_e2_revise_v17_minus_ere_inventory", "e2_smaller_inventory_than_raw": "H5_e2_raw_minus_ere_inventory",
           "e3_smaller_inventory_than_revise_v17": "H5_e3_revise_v17_minus_ere_inventory", "e3_smaller_inventory_than_raw": "H5_e3_raw_minus_ere_inventory"},
    "H6": {"discovery_ni_vs_coh18": "H6_discovery_ni_vs_coh18", "discovery_ni_vs_revise_v17": "H6_discovery_ni_vs_revise_v17"},
    "H7": {"more_evals_saved_than_coh18": "H7_ere_minus_coh18_evals_saved"},
    "H8": {"higher_join_r_than_no_phase2": "H8_ere_minus_no_phase2_join_r", "fewer_frozen_active_than_no_phase2": "H8_no_phase2_minus_ere_frozen_active"},
    "A1": {"no_gate_higher_join_r": "A1_coh18_no_gate_minus_coh18_join_r"},
    "A2": {"base_exempt_higher_join_r": "A2_coh18_base_exempt_minus_coh18_join_r"},
    "A3": {"no_memory_higher_join_r": "A3_coh18_no_memory_minus_coh18_join_r"},
    "A4": {"no_phase2_higher_join_r": "A4_coh18_no_phase2_minus_coh18_join_r"},
    "A5": {"largest_first_higher_join_r": "A5_coh18_minus_coh18_smallest_first_join_r"},
}


def metric_value(sr, study, arm, metric):
    if study == "e2":
        if metric in ("join_r_rate", "acc_rate", "prospective.join_r_rate", "prospective.acc_rate"):
            f = sr["pros"]["arms"][arm]["join_frac" if "join_r" in metric else "acc_frac"]
            return Fraction(f[0], f[1]) if f[1] else Fraction(0)
        a = sr["e2"][arm]
    else:
        a = sr["e3"][arm]
    if metric.startswith("churn."):
        return V44.fr(a["churn"][metric[6:]])
    return V44.fr(a[metric])


def stat_cell(diffs):
    return V44.cell_from_diffs(diffs)


def cells_match(mine, reported):
    return ("n" not in reported or type(reported["n"]) is int and reported["n"] == mine["n"]) \
        and reported.get("p") == mine["p"] and V44.stat_cells_match(Report(), mine, reported, "")


def compute_hypotheses(rep, P, H, summary, sres, obs1, studies_ok):
    out = {"tests": {}, "observed": {"H1": obs1}, "details": {}, "criteria_outcomes": {}}
    out["details"]["H1"] = V44.eval_criteria(H["hypotheses"]["H1"]["pass_criteria"], obs1)
    out["criteria_outcomes"]["H1"] = V44.verdict_of(out["details"]["H1"])
    if studies_ok:
        for name, (st, metric, plus, minus, margin) in TEST_DEFS.items():
            a = [metric_value(sr, st, plus, metric) for sr in sres]
            b = [metric_value(sr, st, minus, metric) for sr in sres]
            if margin == "rate":
                m = V44.fr(P["statistics"]["non_inferiority"]["prospective_rate_margin"])
                d = [x - y + m for x, y in zip(a, b)]
            elif margin == "relative":
                m = V44.fr(P["statistics"]["non_inferiority"]["discovery_relative_margin"])
                d = [x - y + m * y for x, y in zip(a, b)]
            else:
                d = [x - y for x, y in zip(a, b)]
            c = stat_cell(d)
            out["tests"][name] = c
            rc = summary["hypotheses"]["tests"].get(name)
            if rep.check("reported_test_present", rc is not None, name):
                rep.check("statistics_cell", cells_match(c, rc), name, {k: c[k] for k in ("p", "positive", "ties", "negative", "mean_diff")},
                          {k: rc.get(k) for k in ("p", "positive", "ties", "negative", "mean_diff")})
        for h, mp in OBS_MAP.items():
            ob = {}
            for crit, tn in mp.items():
                ob[crit + "_seeds_ge"] = out["tests"][tn]["positive"]
                ob[crit + "_p_lt"] = out["tests"][tn]["p"]
            out["observed"][h] = ob
            out["details"][h] = V44.eval_criteria(H["hypotheses"][h]["pass_criteria"], ob)
            out["criteria_outcomes"][h] = V44.verdict_of(out["details"][h])
    else:
        for h in OBS_MAP:
            out["details"][h], out["criteria_outcomes"][h] = {}, "NOT_SUPPORTED"
    pol = H["prerequisite_policy"]
    h1_ok = out["criteria_outcomes"][pol["hypothesis"]] == "SUPPORTED"
    out["verdicts"] = {h: (v if h == pol["hypothesis"] or h1_ok else pol["withheld_label"]) for h, v in out["criteria_outcomes"].items()}
    kinds = {}
    for h, hd in H["hypotheses"].items():
        kinds.setdefault(hd["kind"], {})[h] = out["verdicts"].get(h)
    out["verdicts_by_kind"] = kinds
    return out


def pairwise_check(rep, P, summary, sres):
    n = 0
    for st, metrics in (("e2", P["e2"]["pairwise_metrics"]), ("e3", P["e3"]["pairwise_metrics"])):
        arms = P[st]["arms"]
        rep.eq("pairwise_registered_metrics", sorted((summary["hypotheses"].get("pairwise") or {}).get(st.upper(), {})),
               sorted(metrics), st)
        for metric in metrics:
            rm = (summary["hypotheses"].get("pairwise") or {}).get(st.upper(), {}).get(metric)
            if not rep.check("pairwise_metric_present", isinstance(rm, dict), f"{st}/{metric}"):
                continue
            vals = {a: [metric_value(sr, st, a, metric) for sr in sres] for a in arms}
            for A_ in arms:
                rep.eq("pairwise_row_comparators", sorted(rm.get(A_, {})), sorted(set(arms) - {A_}), f"{st}/{metric}/{A_}")
                for B_ in arms:
                    if A_ == B_:
                        continue
                    d = [x - y for x, y in zip(vals[A_], vals[B_])]
                    c = stat_cell(d)
                    rc = (rm.get(A_) or {}).get(B_)
                    rep.check("pairwise_cell", rc is not None and cells_match(c, rc), f"{st}/{metric}/{A_}-{B_}",
                              {k: c[k] for k in ("p", "positive", "ties", "negative", "mean_diff")}, rc and {k: rc.get(k) for k in ("p", "positive", "negative")})
                    n += 1
            rep.eq("pairwise_matrix_arms", sorted(rm), sorted(arms), f"{st}/{metric}")
    return n


def same_value(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and round(float(a), 8) == round(float(b), 8)
    return a == b


PROBE_DESIGN_KEYS = ("entailment_index_queries_ge",)
EVAL_MIN_KEY = "studies_eval_set_min_per_seed_ge"
PRE_EVAL_MIN_PILOT_HYPOTHESES_SHA = "be707bcf4a6d8a5885a198e0c04d867061213eeeacc8ac6603fbc425aeca538d"


def cmp_observed(rep, mine, theirs, loc):
    rep.eq("runner_vs_recomputed:observed_keys", sorted(mine), sorted(theirs or {}), loc)
    for k in sorted(set(mine) & set(theirs or {})):
        if k in PROBE_DESIGN_KEYS:
            continue
        rep.check("runner_vs_recomputed:observed:" + k, same_value(mine[k], theirs[k]), f"{loc}.{k}", mine[k], theirs[k])


# ----------------------------------------------------------------------------------------------
# provenance and byte stability
# ----------------------------------------------------------------------------------------------
SUMS_LINE = re.compile(rb"([0-9a-f]{64})  ([A-Za-z0-9_.\-]+)")
LATER_FILES = ("verify_report.json", "loss_anatomy.json")
REGISTRY_FILES = frozenset({"PROTOCOL.json", "HYPOTHESES.json"})
LOCK_NAME = "REGISTRATION_SHA256SUMS"
FROZEN_VERIFIER = "fkc044/verify.py"
FROZEN_VERIFIER_SHA = "3a91fd058ee75dd1d18f56f714dc5e2df0ba846c1e7eed862b627dd737b0109e"
CONFIRMATORY_CODE = frozenset({
    *(f"protomind_core/{name}.py" for name in ("__init__", "__main__", "core", "sk_engine", "verifier")),
    "fkc044/run.py", "fkc044/registry/PROTOCOL.json", FROZEN_VERIFIER,
    *(f"fkc045/{name}.py" for name in ("__init__", "run", "verify", "anatomy")),
    "fkc045/diagnostics/equiv_digest.py",
})


def check_live_revision(rep, manifest):
    def git(*args):
        return subprocess.run(["git", "--no-optional-locks", "-C", str(REPO_ROOT), *args],
                              capture_output=True, text=True, encoding="utf-8")

    revision = manifest.get("git_head")
    head = git("rev-parse", "--verify", "HEAD^{commit}")
    rep.check("manifest_git_head_matches_revision", isinstance(revision, str)
              and re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", revision) is not None
              and head.returncode == 0 and revision == head.stdout.strip(), "manifest", head.stdout.strip(), revision)
    state = git("status", "--porcelain=v1", "--untracked-files=no", "--ignore-submodules=none")
    rep.check("live_tracked_tree_clean", state.returncode == 0 and not state.stdout, "git",
              state.stderr.strip() if state.returncode else state.stdout.splitlines(), [])
    required = CONFIRMATORY_CODE | {f"fkc045/registry/{n}" for n in REGISTRY_FILES | {LOCK_NAME}}
    tracked = git("ls-tree", "-r", "HEAD", "--", *sorted(required))
    blobs = {path: fields.split()[2] for line in tracked.stdout.splitlines()
             for fields, _, path in [line.partition("\t")] if fields.split()[1:2] == ["blob"]}
    if rep.check("provenance_files_tracked_at_head", tracked.returncode == 0 and set(blobs) == required,
                 "git", sorted(required - set(blobs)), []):
        paths = sorted(required)
        live = git("hash-object", "--no-filters", "--", *paths)
        rep.check("live_provenance_files_match_head_blobs",
                  live.returncode == 0 and live.stdout.splitlines() == [blobs[p] for p in paths],
                  "git", live.stderr.strip() if live.returncode else
                  [p for p, oid in zip(paths, live.stdout.splitlines()) if oid != blobs[p]], [])


def verify_provenance(rep, P, rdir, summary, manifest, require_clean, report, report_file):
    rdir = Path(rdir)
    drift = []
    registry_hashes = manifest.get("registry_sha256", {})
    code_hashes = manifest.get("code_sha256", {})
    for fn, dig in registry_hashes.items():
        if fn not in REGISTRY_FILES | {LOCK_NAME}:
            drift.append({"kind": "unexpected_registry_entry", "file": fn})
            continue
        fp = REG_DIR / fn
        if not fp.exists() or sha_f(fp) != dig:
            drift.append({"kind": "registry", "file": fn, "manifest": dig, "current": sha_f(fp) if fp.exists() else None})
    for fn in sorted(REGISTRY_FILES):
        rep.check("manifest_lists_registry_file", fn in registry_hashes, "manifest", fn, "listed")
    rs = REG_DIR / LOCK_NAME
    if rs.exists():
        rows = rs.read_bytes().splitlines()
        entries = [SUMS_LINE.fullmatch(row) for row in rows]
        names = [m[2].decode("ascii") for m in entries if m is not None]
        if require_clean:
            rep.check("registration_lock_coverage", len(rows) == len(REGISTRY_FILES) and sorted(names) == sorted(REGISTRY_FILES),
                      LOCK_NAME, names, sorted(REGISTRY_FILES))
            rep.check("manifest_lock_digest", registry_hashes.get(LOCK_NAME) == sha_f(rs), "manifest")
        for m in entries:
            if m is not None and m[2].decode("ascii") in REGISTRY_FILES:
                dig, fn = m[1].decode("ascii"), m[2].decode("ascii")
                fp = REG_DIR / fn
                if not fp.is_file() or sha_f(fp) != dig:
                    drift.append({"kind": "registration_lock", "file": fn, "manifest": dig})
    elif require_clean:
        rep.check("registration_sums_present", False, "registry", None, "REGISTRATION_SHA256SUMS")
    else:
        rep.limit("REGISTRATION_SHA256SUMS absent (registry not locked); allowed only without --require-clean")
    for rel, dig in code_hashes.items():
        if rel not in CONFIRMATORY_CODE:
            drift.append({"kind": "unexpected_code_entry", "file": rel})
            continue
        fp = REPO_ROOT / rel
        # byte hash only: the content of fkc045/run.py and fkc045/anatomy.py is never parsed or imported
        if not fp.exists() or sha_f(fp) != dig:
            drift.append({"kind": "code", "file": rel, "manifest": dig, "current": sha_f(fp) if fp.exists() else None})
    report["provenance_drift"] = {"count": len(drift), "items": drift}
    if require_clean:
        rep.eq("manifest_code_hash_coverage", sorted(code_hashes), sorted(CONFIRMATORY_CODE), "manifest")
        rep.eq("manifest_registry_hash_coverage", sorted(registry_hashes), sorted(REGISTRY_FILES | {LOCK_NAME}), "manifest")
        rep.eq("frozen_verifier_pin", code_hashes.get(FROZEN_VERIFIER), FROZEN_VERIFIER_SHA, "manifest")
        for d in drift:
            rep.check("provenance_hash_drift", False, d["file"], d.get("current"), d.get("manifest"))
        rep.eq("manifest_run_mode_confirmatory", manifest.get("run_mode"), "CONFIRMATORY", "manifest")
        rep.check("manifest_clean_tree", manifest.get("code_or_registry_dirty") is False and manifest.get("dirty_files") == [], "manifest",
                  manifest.get("dirty_files"), [])
        rep.check("manifest_registration_locked", manifest.get("registration_locked") is True, "manifest")
        rep.eq("manifest_seeds_are_registered_confirmatory", list(manifest.get("seeds", [])), list(P["seeds"]["confirmatory"]), "manifest")
        scale = manifest.get("scale")
        rep.check("manifest_scale_is_registered", type(scale) in (int, float) and scale == P["scale"]["confirmatory"],
                  "manifest", scale, P["scale"]["confirmatory"])
        rep.eq("manifest_studies_are_registered", sorted(manifest.get("studies", [])), ["E1", "E2", "E3"], "manifest")
        check_live_revision(rep, manifest)
    studies = list(manifest.get("studies", []))
    seeds = [int(s) for s in manifest.get("seeds", [])]
    expected = {"summary.json"} | ({"e1_fixture.zip"} if "E1" in studies else set()) \
        | ({f"seed_{s}.zip" for s in seeds} if ("E2" in studies or "E3" in studies) else set())
    cs = rdir / "SHA256SUMS"
    listed = {}
    if rep.check("sha256sums_present", cs.exists(), "SHA256SUMS"):
        raw = cs.read_bytes()
        rep.check("sha256sums_no_cr", b"\r" not in raw, "SHA256SUMS")
        rep.check("sha256sums_ends_with_lf", raw.endswith(b"\n"), "SHA256SUMS")
        for line in raw.split(b"\n")[:-1] if raw.endswith(b"\n") else raw.split(b"\n"):
            m = SUMS_LINE.fullmatch(line)
            if not rep.check("sha256sums_line_format", m is not None, "SHA256SUMS", line[:120].decode("utf-8", "replace"), "<sha256>  <name>"):
                continue
            nm = m.group(2).decode()
            rep.check("sha256sums_no_duplicate_entry", nm not in listed, "SHA256SUMS", nm)
            listed[nm] = m.group(1).decode()
        rep.eq("sha256sums_lists_exactly_runner_files", sorted(listed), sorted(expected), "SHA256SUMS")
        for fn, dig in listed.items():
            fp = rdir / fn
            rep.check("sha256sums_digest", fp.is_file() and sha_f(fp) == dig, fn)
    present = sorted(p.name for p in rdir.iterdir() if p.resolve() != report_file)
    unexpected = [n for n in present if n not in expected and n != "SHA256SUMS" and n not in LATER_FILES]
    rep.eq("results_dir_has_no_unexpected_entries", unexpected, [], "results_dir")
    rep.check("attempt_not_cancelled", not (rdir / "ATTEMPT_CANCELLED.json").exists() and not (rdir / "progress").exists(), "results_dir")
    sraw = (rdir / "summary.json").read_bytes()
    rep.check("summary_no_cr", b"\r" not in sraw, "summary.json")
    for zn in sorted(n for n in expected if n.endswith(".zip")):
        zp = rdir / zn
        if not zp.exists():
            continue
        with zipfile.ZipFile(zp) as zf:
            bad_dt, bad_ct, bad_fmt = [], [], []
            for info in zf.infolist():
                if info.date_time != (1980, 1, 1, 0, 0, 0):
                    bad_dt.append(info.filename)
                if info.compress_type != zipfile.ZIP_DEFLATED:
                    bad_ct.append(info.filename)
                b = zf.read(info.filename)
                try:
                    o = loads_strict(b, info.filename)
                    fmt_ok = b"\r" not in b and b in (json.dumps(o, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8"),
                                                       canon(o).encode("utf-8"))
                except ValueError:
                    fmt_ok = False
                if not fmt_ok:
                    bad_fmt.append(info.filename)
        rep.eq("zip_members_fixed_date", bad_dt[:5], [], zn)
        rep.eq("zip_members_deflated", bad_ct[:5], [], zn)
        rep.eq("zip_members_compact_strict_json_lf", bad_fmt[:5], [], zn)
    # CPU accounting (PROTOCOL execution)
    e1 = summary.get("e1") or {}
    total = sum(float(x.get("seed_process_sec", 0.0)) for x in (summary.get("seeds") or [])) + float(e1.get("process_sec", 0.0))
    rep.near("manifest_process_sec_total_equals_accounting", manifest.get("process_sec_total"), round(total, 3), "manifest", 0.01)
    if "seed_process_limit_sec" in manifest and seeds:
        lim = (float(P["execution"]["cpu_budget_ceiling_sec"]) - float(e1.get("process_sec", 0.0))) / len(seeds)
        rep.near("manifest_seed_process_limit_registered", manifest["seed_process_limit_sec"], round(lim, 3), "manifest", 0.01)
        for x in (summary.get("seeds") or []):
            rep.check("seed_process_sec_within_limit", float(x.get("seed_process_sec", 0.0)) <= float(manifest["seed_process_limit_sec"]),
                      f"seed={x.get('seed')}", x.get("seed_process_sec"), manifest["seed_process_limit_sec"])
    elif seeds and ("E2" in studies or "E3" in studies):
        rep.check("manifest_seed_process_limit_present", False, "manifest")
    return listed


# ----------------------------------------------------------------------------------------------
# orchestration
# ----------------------------------------------------------------------------------------------
def _task(spec):
    kind, seed, arm, rdir, scale = spec
    P = loads_strict((REG_DIR / "PROTOCOL.json").read_bytes(), "PROTOCOL.json")
    configure(P)
    S = loads_strict((Path(rdir) / "summary.json").read_bytes(), "summary.json")
    rep = Report()
    t0 = time.time()
    try:
        if kind == "e1":
            res = verify_e1(rep, P, S, rdir, S["manifest"], rep.timing)
        elif kind == "e2":
            res = verify_e2(rep, P, S, rdir, seed, scale, rep.timing)
        else:
            res = verify_e3(rep, P, S, rdir, seed, scale, arm, rep.timing)
    except Exception:  # noqa: BLE001
        import traceback
        rep.check("verification_task_completed", False, f"{kind}/{seed}/{arm}", traceback.format_exc()[-2000:], "no exception")
        res = None
    rep.timing[f"task_{kind}_{seed}_{arm}"] = round(time.time() - t0, 2)
    return kind, seed, arm, rep, res


def run_tasks(specs, rdir, scale, workers):
    full = [(k, s, a, str(rdir), scale) for k, s, a in specs]
    if workers <= 1:
        for sp in full:
            yield _task(sp)
        return
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as ex:
        yield from ex.map(_task, full)


def merge_report(dst, src):
    for k, v in src.checks.items():
        c = dst.checks.setdefault(k, {"n": 0, "failed": 0})
        c["n"] += v["n"]
        c["failed"] += v["failed"]
    dst.mismatches.extend(src.mismatches)
    for text in src.limitations:
        dst.limit(text)
    dst.timing.update(src.timing)


INDEPENDENCE = {
    "independent_of_protomind_core": [
        "term algebra, keys, orientation, primitive-K/S test, matching, substitution, step replay (own code)",
        "DESIGN D2 canonical rule order and D3 leftmost-outermost bounded normaliser (class NF)",
        "D4 executability and D5 contribution on removal and on addition (class Coverage; fresh-normaliser reference naive_executable)",
        "gate witness replay of every base-gate record, every expansion witness sample and every class-U record, incl. the U record's class-S entailment proof; J/EQ traces equal the own normaliser's",
        "immediate gate classes MEMBER/DORMANT_MEMBER/J/EQ; per-operator reducing-S ledger counts reconcile with all S and balanced S counts, and sampled reducing-S identities match by operator, round and equation key",
        "experience witnesses (gate U, MAINTAIN_EXECUTABLE_EXPERIENCE, REACTIVATE_EXECUTABLE_EXPERIENCE): relation among the cycle's experience, traces and all recorded normal forms with/without the law equal the own normaliser's, law used, contribution exists",
        "negative side: every Phase-2 reducing DELETE/DEACTIVATE with hit count 0 did not contribute on removal at its decision point; every Phase-3 entailed dormant reducing law not reactivated did not contribute on addition; every gate class-S reducing record (base gate and expansion experience_decisions) did not contribute on addition",
        "archived base_gate_pool_red / expansion_pool_red equal the canonical order of the carried / expansion-input reducing laws; experience lists ground, oriented, sorted in the D1 order",
        "sequential revision replay of every decision (Phase 1, Phase 2, Phase 3) to the exact output state, incl. the Phase-2 candidate list (order, base exemption, examined memory, budget) and summary counts",
        "examined/touched metadata (D7/D8, via the frozen FKC-044 verifier's own matcher), churn, witness status, experience_readmission, experience_justified_*, downstream_of_experience",
        "prospective evaluation set rebuilt from archived edges and representation trees; join_r (MEMBER/J) of every frozen theory; acc classes MEMBER/J/EQ; leakage and experience_leakage",
        "every statistic (exact one-sided Wilcoxon on exact rationals), criterion, criteria outcome, prerequisite-withheld verdict, kind tally and pairwise cell",
        "SHA256SUMS coverage and digests, CR-free LF encoding, strict JSON, fixed zip dates, compact member serialisation, CPU accounting identities",
    ],
    "relies_on_protomind_core": [
        "deterministic re-execution of the E2 stream, every E2/E3 arm and the E1 fixture (the Core under test), and the comparison of every archived member with it (wall-clock values masked)",
        "acc classes S/L/NONE of the prospective evaluation (bounded entailment search of AccessibilityGate); their explanation witnesses are replayed by own code, NONE completeness is Core-only",
        "bounded-search rechecks of recorded gate NONE and reducing S decisions after excluding immediate classes independently",
        "bounded label/length re-checks MAINTAIN_NOT_PROVED_ENTAILED_2VAL, REACTIVATE_NOT_PROVED_ENTAILED_2VAL, and REACTIVATE_OBSERVED_SHORTCUT (check_equational_entailment)",
        "semantic re-proofs: tool DAGs, operational laws, MODIFY results, prospective sample and full-set re-proof (protomind_core.verifier, pinned)",
        "E1 probes: control battery, VerifyCache forgery, entailment-index equivalence, scoped knowledge, checkpoint round trip, the Core's _ExperienceCoverage side of the coverage reference, v1.8.0 equivalence (equiv_digest.py on both Cores)",
        "verify_revision_audit_sequence is run as an agreement cross-check only",
    ],
}


def run_verification(rdir, require_clean, workers=1):
    t_start = time.time()
    rdir = Path(rdir)
    rep, report = Report(), {}
    P = loads_strict((REG_DIR / "PROTOCOL.json").read_bytes(), "PROTOCOL.json")
    H = loads_strict((REG_DIR / "HYPOTHESES.json").read_bytes(), "HYPOTHESES.json")
    configure(P)
    for nd in ast.walk(ast.parse(Path(__file__).read_text(encoding="utf-8"))):
        mods = [a.name for a in nd.names] if isinstance(nd, ast.Import) else [nd.module or ""] if isinstance(nd, ast.ImportFrom) else []
        for m in mods:
            rep.check("verifier_does_not_import_runner_or_anatomy", not m.startswith(("fkc045.run", "fkc045.anatomy")), "verify.py", m)
    report_file = (rdir / "verify_report.json").resolve()
    seeds = []
    try:
        summary = loads_strict((rdir / "summary.json").read_bytes(), "summary.json")
        manifest = summary["manifest"]
        seeds = [int(s) for s in manifest["seeds"]]
        studies = list(manifest.get("studies", []))
        confirmatory = set(P["seeds"]["confirmatory"])
        strict = (require_clean or manifest.get("run_mode") != "PILOT_NON_CONFIRMATORY"
                  or bool(set(seeds) & confirmatory)
                  or ("E1" in studies and P["seeds"]["e1_fixture"] in confirmatory))
        rep.check("manifest_seeds_unique_and_registered",
                  all(type(s) is int for s in manifest["seeds"]) and len(set(seeds)) == len(seeds)
                  and set(seeds) <= confirmatory | set(P["seeds"]["pilot"]), "manifest", seeds, "registered")
        rep.eq("manifest_core_version", manifest.get("core_version"), P["core_version_target"], "manifest")
        rep.eq("manifest_phase", manifest.get("phase"), P["phase"], "manifest")
        verify_provenance(rep, P, rdir, summary, manifest, strict, report, report_file)
        scale = float(manifest["scale"])
        periods, allocs, refresh, freeze, cyc = schedule_of(P, scale)
        do_studies = "E2" in studies or "E3" in studies
        rep.eq("summary_seed_entries", sorted(x["seed"] for x in (summary.get("seeds") or [])),
               sorted(seeds) if do_studies else [], "summary")
        if do_studies:
            rep.check("manifest_studies_e2_e3_together", "E2" in studies and "E3" in studies, "manifest", studies)
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        rep.check("archive_preflight_readable", False, "results_dir", f"{type(exc).__name__}: {exc}", "readable archive")
    if rep.mismatches:
        policy = H["prerequisite_policy"]
        verdicts = {h: "NOT_SUPPORTED" if h == policy["hypothesis"] else policy["withheld_label"]
                    for h in H["hypotheses"]}
        kinds = {k: {h: verdicts[h] for h, spec in H["hypotheses"].items() if spec["kind"] == k} for k in H["kinds"]}
        report.update({"results_dir": str(rdir), "require_clean": bool(require_clean), "seeds": seeds, "result": "FAIL",
                       "replay_dispatched": False, "failed_checks": len(rep.mismatches),
                       "total_checks": sum(c["n"] for c in rep.checks.values()), "mismatches": rep.mismatches,
                       "failed_check_names": sorted({m["check"] for m in rep.mismatches}), "check_counts": rep.checks,
                       "recomputed_h1_observed": {"registration_locked_and_clean": False},
                       "recomputed_hypotheses": {"verdicts": verdicts, "verdicts_by_kind": kinds},
                       "independence": INDEPENDENCE, "timing": {"total_sec": round(time.time() - t_start, 2)}})
        report.setdefault("provenance_drift", {"count": 0, "items": []})
        write_report(report_file, report)
        return rep, report
    specs = [("e1", None, None)] if "E1" in studies else []
    if do_studies:
        for s in seeds:
            specs.append(("e2", s, None))
            specs += [("e3", s, a) for a in P["e3"]["arms"]]
    out = {}
    for kind, s, arm, r, res in run_tasks(specs, rdir, scale, workers):
        merge_report(rep, r)
        out[(kind, s, arm)] = res
    e1 = out.get(("e1", None, None)) or {}
    if "E1" in studies:
        cmp_observed(rep, e1, (summary.get("e1") or {}).get("observed"), "e1.observed")
    else:
        rep.check("summary_e1_absent_when_not_run", summary.get("e1") is None, "summary")
    sres = []
    for s in seeds if do_studies else []:
        r2 = out.get(("e2", s, None))
        r3 = {a: out.get(("e3", s, a)) for a in P["e3"]["arms"]}
        if r2 is None or any(v is None for v in r3.values()) or r2.get("pros") is None:
            rep.check("seed_verified", False, f"seed={s}")
        else:
            r2["e3"] = r3
            sres.append(r2)
    studies_ok = do_studies and len(sres) == len(seeds) and len(seeds) > 0
    obs1 = dict(e1)
    recomputed = None
    if do_studies:
        arms_all = [sr[st][a] for sr in sres for st in ("e2", "e3") for a in P[st]["arms"]]
        pre = tuple(f"seed={s}/" for s in seeds)
        obs1.update({
            "studies_gate_witness_failures_eq": sum(1 for m in rep.mismatches if m["location"].startswith(pre) and m["check"] in GATE_CHECKS + (
                "prospective_acc_witness_replay", "prospective_join_r_witness_replay")),
            "studies_gate_witnesses_checked_ge": sum(sum(a["gate_witnesses"].values()) for a in arms_all),
            "studies_experience_witness_failures_eq": sum(a["experience"]["witness_failures"] + a["experience"]["negative_violations"] for a in arms_all),
            "studies_experience_witnesses_checked_ge": sum(a["experience"]["witnesses"] for a in arms_all),
            "studies_revision_failures_eq": sum(a["revision"]["failures"] for a in arms_all),
            "studies_revision_cycles_checked_ge": sum(a["revision"]["cycles"] for a in arms_all),
            "studies_deleted_keys_in_operational_eq": sum(a["deleted_in_operational"] for a in arms_all),
            "studies_label_violations_eq": sum(a["label_violations"] for a in arms_all),
            "studies_metadata_violations_eq": sum(a["metadata_violations"] for a in arms_all),
            "studies_law_violations_eq": sum(a["law_violations"] for a in arms_all) + sum(sr["e3"][a]["snapshot_violations"] for sr in sres for a in P["e3"]["arms"]),
            "studies_audit_coverage_violations_eq": sum(a["audit_coverage_violations"] for a in arms_all)
            + sum(sr["e3"][a]["snapshot_coverage_violations"] for sr in sres for a in P["e3"]["arms"]),
            "studies_hit_count_keys_outside_theory_eq": sum(sr["e3"][a]["hit_keys_outside"] for sr in sres for a in P["e3"]["arms"]),
            "studies_runtime_violations_eq": sum(sr["eval_calls_e2"] for sr in sres)
            + sum(sr["e3"][a]["budget_overshoot"] + sr["e3"][a]["dangling"] for sr in sres for a in P["e3"]["arms"]),
            "studies_prospective_leakage_eq": sum(sr["pros"]["key_leakage"] + sr["pros"].get("reproof_failures", 0) for sr in sres),
            "studies_experience_leakage_eq": sum(sr["pros"]["experience_leakage"] for sr in sres),
            EVAL_MIN_KEY: min((sr["pros"]["n_eval"] for sr in sres), default=0),
            "studies_accounting_boundary_missing_eq": sum(a["accounting_missing"] for a in arms_all),
            "studies_accounting_boundary_found_min_per_seed_ge": min((sum(sr[st][a]["accounting_found"] for st in ("e2", "e3") for a in P[st]["arms"]) for sr in sres), default=0),
        })
        exp_struct = sum(len(cyc) * (2 if arm_cfg(P, a)["revision"] else 1) for st in ("e2", "e3") for a in P[st]["arms"])
        rep.check("accounting_found_per_seed_meets_structure", obs1["studies_accounting_boundary_found_min_per_seed_ge"] >= exp_struct, "H1",
                  obs1["studies_accounting_boundary_found_min_per_seed_ge"], exp_struct)
    obs1["registered_seeds_and_scale_ok"] = sorted(seeds) == sorted(P["seeds"]["confirmatory"]) and scale == float(P["scale"]["confirmatory"])
    obs1["registration_locked_and_clean"] = strict or (
        manifest.get("registration_locked") is True and manifest.get("code_or_registry_dirty") is False)
    crit1 = H["hypotheses"]["H1"]["pass_criteria"]
    for k, v in obs1.items():
        if k.endswith("_ge") and k in crit1:
            rep.check("registered_minimum_nonvacuous:" + k, v is not None and v >= crit1[k] and v > 0, "H1", v, crit1[k])
    if summary.get("hypotheses") is not None:
        rep.check("hypotheses_reported_only_with_studies", do_studies, "summary")
        recomputed = compute_hypotheses(rep, P, H, summary, sres, obs1, studies_ok)
        hs = summary["hypotheses"]
        legacy_eval_min = (not require_clean and manifest.get("run_mode") == "PILOT_NON_CONFIRMATORY"
                           and manifest.get("registry_sha256", {}).get("HYPOTHESES.json") == PRE_EVAL_MIN_PILOT_HYPOTHESES_SHA
                           and EVAL_MIN_KEY not in hs["observed"]["H1"] and EVAL_MIN_KEY not in hs["details"]["H1"])
        if legacy_eval_min:
            rep.limit(f"The pre-criterion pilot did not record {EVAL_MIN_KEY}; this verifier independently recomputes and requires it.")
        rep.eq("summary_hypotheses_fields", sorted(hs), ["criteria_outcomes", "details", "observed", "pairwise", "tests", "verdicts", "verdicts_by_kind"], "summary")
        rep.eq("summary_tests_names", sorted(hs.get("tests", {})), sorted(TEST_DEFS), "summary")
        for h in recomputed["criteria_outcomes"]:
            rep.eq("runner_vs_recomputed:criteria_outcome." + h, (hs.get("criteria_outcomes") or {}).get(h), recomputed["criteria_outcomes"][h], "criteria_outcomes")
            rep.eq("runner_vs_recomputed:verdict." + h, (hs.get("verdicts") or {}).get(h), recomputed["verdicts"][h], "verdicts")
            observations = recomputed["observed"].get(h, {})
            details = recomputed["details"][h]
            if h == "H1" and legacy_eval_min:
                observations = {k: v for k, v in observations.items() if k != EVAL_MIN_KEY}
                details = {k: v for k, v in details.items() if k != EVAL_MIN_KEY}
            cmp_observed(rep, observations, (hs.get("observed") or {}).get(h), f"observed.{h}")
            rd = (hs.get("details") or {}).get(h, {})
            rep.eq("runner_vs_recomputed:criterion_fields." + h, sorted(rd), sorted(details), h)
            for k, v in details.items():
                r_ = rd.get(k)
                rep.check("runner_vs_recomputed:criterion." + h, isinstance(r_, dict) and r_.get("ok") == v["ok"] and r_.get("expected") == v["expected"]
                          and (k in PROBE_DESIGN_KEYS or same_value(r_.get("observed"), v["observed"])), f"{h}.{k}", v, r_)
        rep.eq("runner_vs_recomputed:verdicts_by_kind", hs.get("verdicts_by_kind"), recomputed["verdicts_by_kind"], "verdicts_by_kind")
        if studies_ok:
            report["pairwise_cells_checked"] = pairwise_check(rep, P, summary, sres)
    else:
        rep.check("hypotheses_absent_only_without_studies", not do_studies, "summary")
    report["wall_clock_reproduction"] = wall_reproduction(P, sres) if studies_ok else {}
    rep.limit("Wall-clock and process-time values (theory_wall_sec, refresh/emit seconds, run_process_sec, seed_process_sec) cannot be "
              "recomputed; internal consistency is checked, statistics use the archived values, and wall_clock_reproduction reports the sign "
              "agreement of archived and re-executed theory-wall differences (reported, not failed).")
    rep.limit("Archived members are compared with the deterministic re-execution after masking the values of keys containing 'wall'; "
              "the archived members' serialisation itself is checked to be compact strict JSON.")
    rep.limit("UNRESOLVED relations of the full-set re-proof are listed per seed (full_set_reproof), not failed.")
    rep.limit("Archive member order evidences, but cannot prove, that frozen_P## was written before later stream periods.")
    rep.limit("fkc045/run.py and fkc045/anatomy.py were never read or imported; only their byte hashes are compared with the manifest.")
    rep.limit("E1 probe counts that depend on probe design (entailment_index_queries) are checked against the registered minimum only.")
    rep.limit("The archived balanced-S counts and all-S totals establish ledger cardinality per operator, not unsampled candidate "
              "identities. Live Core re-execution still compares the entire archived decision list.")
    n_checks = sum(c["n"] for c in rep.checks.values())
    n_fail = sum(c["failed"] for c in rep.checks.values())
    rep.timing["total_sec"] = round(time.time() - t_start, 2)
    report.update({
        "results_dir": str(rdir), "require_clean": bool(require_clean), "workers": int(workers), "scale": scale, "seeds": seeds,
        "studies": studies, "schedule": {"periods": periods, "allocs_per_period": allocs, "refresh_every": refresh, "freeze_period": freeze, "cycle_periods": cyc},
        "result": "PASS" if n_fail == 0 else "FAIL", "total_checks": n_checks, "failed_checks": n_fail,
        "failed_check_names": sorted(k for k, c in rep.checks.items() if c["failed"]),
        "mismatches": rep.mismatches[:2000], "mismatch_count": len(rep.mismatches), "check_counts": rep.checks,
        "recomputed_h1_observed": obs1, "recomputed_hypotheses": recomputed,
        "recomputed_per_seed": [{"seed": sr["seed"], "prospective": {k: v for k, v in sr["pros"].items() if k != "arms"},
                                 "prospective_arms": sr["pros"]["arms"],
                                 "e2": {a: {k: sr["e2"][a].get(k) for k in ("final_inventory", "final_active", "frozen_active", "churn", "phase2", "experience", "experience_metrics")} for a in P["e2"]["arms"]},
                                 "e3": {a: {k: sr["e3"][a].get(k) for k in ("final_inventory", "discovered_unique", "online_law_evals_saved", "churn", "experience", "experience_metrics")} for a in P["e3"]["arms"]}}
                                for sr in sres],
        "independence": INDEPENDENCE, "limitations": rep.limitations, "timing": rep.timing,
    })
    write_report(report_file, report)
    return rep, report


def write_report(path, report):
    blob = json.dumps(report, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      default=lambda o: sorted(o) if isinstance(o, set) else str(o))
    path.write_bytes(blob.encode("utf-8") + b"\n")


def wall_reproduction(P, seeds):
    out = {}
    for study in ("e2", "e3"):
        if "theory_wall_sec" not in P[study]["pairwise_metrics"]:
            continue
        for plus, minus in itertools.permutations(P[study]["arms"], 2):
            rows = []
            for seed in seeds:
                a, b = seed[study][plus], seed[study][minus]
                archived = V44.fr(a["theory_wall_sec"]) - V44.fr(b["theory_wall_sec"])
                replayed = V44.fr(a["reproduced_theory_wall_sec"]) - V44.fr(b["reproduced_theory_wall_sec"])
                rows.append({"seed": seed["seed"], "archived_diff": float(archived), "reproduced_diff": float(replayed),
                             "sign_agrees": ((archived > 0) - (archived < 0)) == ((replayed > 0) - (replayed < 0))})
            out[f"{study}:{plus}-{minus}"] = rows
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Independent verifier for FKC-045")
    ap.add_argument("results_dir")
    ap.add_argument("--require-clean", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    rep, report = run_verification(a.results_dir, a.require_clean, max(1, a.workers))
    print(f"FKC-045 verify: {report['result']} checks={report['total_checks']} failed={report['failed_checks']} "
          f"failed_names={report['failed_check_names'][:12]} drift={report['provenance_drift']['count']} time={report['timing']['total_sec']}s")
    return 0 if report["failed_checks"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
