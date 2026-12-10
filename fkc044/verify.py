"""Standalone independent verifier for FKC-044 (ProtoMind Core v1.8.0).

Independence: this file never reads or imports `fkc044/run.py`. It imports only the
system under test (`protomind_core`) and uses its helpers for term utilities
(`_orient_law`, `_psize`, `pat_has_primitive_ks`, `verify_open_equiv_db`, `AccessibilityGate` for
reproduction only). All replay, classification, counting, statistics and verdict logic below is
this file's own code. Every decisive measurement and every registered pass criterion is recomputed
from archived raw evidence; missing or empty evidence fails closed (a check over an empty
collection is itself a failure unless the registry minimum is zero).
"""

import argparse
import ast
import hashlib
import json
import math
import random
import re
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

import protomind_core as pm  # noqa: E402
import protomind_core.core as C  # noqa: E402
import protomind_core.sk_engine as sk_engine  # noqa: E402
from protomind_core.verifier import (  # noqa: E402
    VerifyCache,
    VerifyStatus,
    dumps_strict_json,
    pat_has_primitive_ks,
    pat_vars,
    run_control_battery,
    verify_open_equiv_db,
    verify_rewrite_trace,
    verify_sk_dag_nodes,
)

FKC_DIR = Path(__file__).resolve().parent
REG_DIR = FKC_DIR / "registry"
GATE_NM = ("MEMBER", "DORMANT_MEMBER", "J", "EQ", "S")
GATE_CLASSES = GATE_NM + ("L", "NONE")
REMOVAL_ACTIONS = ("DELETE_JOINABLE", "DELETE_EQUIVALENT", "DELETE_ENTAILED_SHORT", "DORMANT_DELETE_NOW_SHORT")
KNOWN_ACTIONS = {
    "DELETE_JOINABLE", "DELETE_EQUIVALENT", "MODIFY_SR_TO_SR", "MODIFY_SR_TO_BAL", "MODIFY_BAL_TO_SR",
    "MODIFY_BAL_TO_BAL", "DELETE_ENTAILED_SHORT", "DEACTIVATE_ENTAILED_COSTLY", "MAINTAIN_ENTAILED_SHORTCUT",
    "MAINTAIN_INDEPENDENT_CM", "MAINTAIN_UNESTABLISHED_3VAL", "MAINTAIN_NOT_PROVED_ENTAILED_2VAL",
    "DORMANT_ALREADY_PRESENT", "DORMANT_SUPERSEDED_BY_SAME_CYCLE_DELETE", "DORMANT_DELETE_NOW_SHORT",
    "DORMANT_KEEP", "REACTIVATE_NOT_PROVED_ENTAILED_2VAL", "REACTIVATE_OBSERVED_SHORTCUT",
}
PHASE_RANK = {"phase1_inter_reduce_sr": 0, "phase1_inter_reduce_bal": 1, "phase2_entailment": 2, "phase3_dormant_review": 3}
REVISION_MODES = ("revise_v17", "coherent")
BUDGETS = {}
P_ARMS = {}


def configure(P):
    """Registry-derived module settings; called in the main process and in every worker."""
    BUDGETS.clear()
    BUDGETS.update(P["evaluator_budgets"])
    P_ARMS["e2"], P_ARMS["e3"] = P["e2"]["arms"], P["e3"]["arms"]


# ----------------------------------------------------------------------------------------------
# generic helpers
# ----------------------------------------------------------------------------------------------
def sha_b(data):
    return hashlib.sha256(data).hexdigest()


def sha_f(path):
    return sha_b(Path(path).read_bytes())


def loads_strict(raw, label):
    def _bad(tok):
        raise ValueError(f"non-finite JSON constant {tok!r} in {label}")

    def _fl(s):
        v = float(s)
        if math.isinf(v) or math.isnan(v):
            raise ValueError(f"non-finite float {s!r} in {label}")
        return v

    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    return json.loads(raw, parse_constant=_bad, parse_float=_fl)


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


class Report:
    def __init__(self):
        self.mismatches = []
        self.checks = {}
        self.values = {}
        self.limitations = []
        self.timing = {}

    def check(self, name, cond, loc, got=None, want=None):
        c = self.checks.setdefault(name, {"n": 0, "failed": 0})
        c["n"] += 1
        if not cond:
            c["failed"] += 1
            self.mismatches.append({"check": name, "location": loc, "recomputed": got, "expected": want})
        return bool(cond)

    def eq(self, name, got, want, loc):
        if name.startswith("runner_vs_recomputed:e1.") and not name.startswith("runner_vs_recomputed:e1.observed"):
            got, want = want, got  # these call sites pass (runner, recomputed); report as (recomputed, expected=runner)
        return self.check(name, got == want, loc, got, want)

    def near(self, name, got, want, loc, tol=1e-9):
        ok = got is not None and want is not None and abs(float(got) - float(want)) <= tol
        return self.check(name, ok, loc, got, want)

    def nonempty(self, name, coll, loc):
        return self.check(name, len(coll) > 0, loc, len(coll), ">0")

    def limit(self, text):
        if text not in self.limitations:
            self.limitations.append(text)


# ----------------------------------------------------------------------------------------------
# term utilities (own implementation)
# ----------------------------------------------------------------------------------------------
def is_var(t):
    return isinstance(t, list) and len(t) == 2 and t[0] == "V"


def is_app(t):
    return isinstance(t, list) and len(t) == 2 and t[0] != "V"


def fmt(t):
    if is_var(t):
        return f"v{t[1]}"
    if is_app(t):
        return f"({fmt(t[0])},{fmt(t[1])})"
    return str(t)


def ekey(lhs, rhs):
    return f"{fmt(lhs)}=={fmt(rhs)}"


def parse_term(s):
    pos = 0

    def rd():
        nonlocal pos
        if s[pos] == "(":
            pos += 1
            a = rd()
            if s[pos] != ",":
                raise ValueError("bad key")
            pos += 1
            b = rd()
            if s[pos] != ")":
                raise ValueError("bad key")
            pos += 1
            return [a, b]
        if s[pos] == "v":
            pos += 1
            j = pos
            while pos < len(s) and s[pos].isdigit():
                pos += 1
            return ["V", int(s[j:pos])]
        j = pos
        while pos < len(s) and s[pos].isdigit():
            pos += 1
        return int(s[j:pos])

    t = rd()
    if pos != len(s):
        raise ValueError("trailing key text")
    return t


def parse_key(k):
    a, b = k.split("==")
    return parse_term(a), parse_term(b)


def tsize(t):
    return C._psize(t)


def match(p, t, env):
    if is_var(p):
        v = p[1]
        if v in env:
            return env[v] == t
        env[v] = t
        return True
    if is_app(p):
        return is_app(t) and match(p[0], t[0], env) and match(p[1], t[1], env)
    return type(p) is int and type(t) is int and p == t


def subst(p, env):
    if is_var(p):
        return env[p[1]]
    if is_app(p):
        return [subst(p[0], env), subst(p[1], env)]
    return p


def get_at(t, path):
    cur = t
    for b in path:
        if not is_app(cur) or b not in (0, 1):
            return None
        cur = cur[b]
    return cur


def put_at(t, path, v):
    if not path:
        return v
    b = path[0]
    if not is_app(t) or b not in (0, 1):
        return None
    sub = put_at(t[b], path[1:], v)
    if sub is None:
        return None
    return [sub, t[1]] if b == 0 else [t[0], sub]


def apply_step(term, st):
    d = st.get("direction", "fwd")
    if d == "fwd":
        src, dst = st["rule_lhs"], st["rule_rhs"]
    elif d == "bwd":
        src, dst = st["rule_rhs"], st["rule_lhs"]
    else:
        return None
    sub = get_at(term, st["path"])
    if sub is None:
        return None
    env = {}
    if not match(src, sub, env):
        return None
    try:
        new = put_at(term, st["path"], subst(dst, env))
    except KeyError:
        return None
    if new is None or ("to" in st and new != st["to"]):
        return None
    return new


def replay(start, steps, red, bal=None, forbid=None, bwd_ok=True):
    """Apply `steps` to `start`. Reducing rules only forward; balanced rules in both directions
    (when `bal` is not None). `red`/`bal` map eq-key -> (lhs, rhs). Returns (term, reason)."""
    cur = start
    for st in steps:
        rk = ekey(st["rule_lhs"], st["rule_rhs"])
        if forbid is not None and rk == forbid:
            return None, "self_rule"
        d = st.get("direction", "fwd")
        in_red = rk in red
        in_bal = bal is not None and rk in bal
        if d == "fwd":
            if not (in_red or in_bal):
                return None, "rule_absent:" + rk
        elif d == "bwd":
            if not (bwd_ok and in_bal):
                return None, "bwd_rule_absent:" + rk
        else:
            return None, "bad_direction"
        if in_red and not in_bal and not tsize(st["rule_lhs"]) > tsize(st["rule_rhs"]):
            return None, "non_reducing_rule_in_reducing_pool:" + rk
        if in_bal and not in_red and tsize(st["rule_lhs"]) != tsize(st["rule_rhs"]):
            return None, "non_balanced_rule_in_balanced_pool:" + rk
        nxt = apply_step(cur, st)
        if nxt is None:
            return None, "step_not_applicable"
        cur = nxt
    return cur, "ok"


def rule_keys_of(steps):
    return {ekey(s["rule_lhs"], s["rule_rhs"]) for s in steps}


# ----------------------------------------------------------------------------------------------
# statistics (own): exact one-sided Wilcoxon signed-rank, zero-drop, exact mid-ranks, full enumeration
# ----------------------------------------------------------------------------------------------
def wilcoxon_gt(diffs):
    nz = [d if isinstance(d, Fraction) else Fraction(d) for d in diffs]
    nz = [d for d in nz if d != 0]
    n = len(nz)
    if n == 0:
        return Fraction(1)
    order = sorted(range(n), key=lambda i: abs(nz[i]))
    ranks = [Fraction(0)] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(nz[order[j + 1]]) == abs(nz[order[i]]):
            j += 1
        mid = Fraction((i + 1) + (j + 1), 2)
        for k in range(i, j + 1):
            ranks[order[k]] = mid
        i = j + 1
    pos_ranks = [ranks[k] for k in range(n) if nz[k] > 0]
    obs = sum(pos_ranks, Fraction(0))
    # full enumeration of the 2^n sign assignments via dynamic distribution of subset sums
    dist = {Fraction(0): 1}
    for rk in ranks:
        nd = dict(dist)
        for s, c in dist.items():
            nd[s + rk] = nd.get(s + rk, 0) + c
        dist = nd
    ge = sum(c for s, c in dist.items() if s >= obs)
    return Fraction(ge, 1 << n)


def fr(x):
    """Exact Fraction of a number as printed (decimal string) -- avoids binary float artefacts."""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    return Fraction(repr(float(x)))


def test_stats(diffs):
    d = [fr(x) for x in diffs]
    p = wilcoxon_gt(d)
    n = len(d)
    return {
        "p": float(p),
        "positive": sum(1 for x in d if x > 0),
        "ties": sum(1 for x in d if x == 0),
        "negative": sum(1 for x in d if x < 0),
        "mean_diff": float(sum(d, Fraction(0)) / n) if n else 0.0,
        "n": n,
    }


def eval_criteria(criteria, observed):
    """Own evaluation of registered pass criteria; suffix convention _eq/_ge/_le/_lt/_gt, bare bool."""
    res = {}
    for k, target in criteria.items():
        if k not in observed or observed[k] is None:
            res[k] = {"expected": target, "observed": None, "ok": False}
            continue
        v = observed[k]
        if k.endswith("_eq"):
            ok = v == target
        elif k.endswith("_ge"):
            ok = v >= target
        elif k.endswith("_le"):
            ok = v <= target
        elif k.endswith("_gt"):
            ok = v > target
        elif k.endswith("_lt"):
            ok = v < target
        elif isinstance(target, bool):
            ok = v is target
        else:
            ok = v == target
        res[k] = {"expected": target, "observed": v, "ok": bool(ok)}
    return res


def verdict_of(details):
    return "SUPPORTED" if details and all(d["ok"] for d in details.values()) else "NOT_SUPPORTED"


def pools_from_keys(keys, cache):
    """Parse eq-key strings into reducing / balanced pools {key: (lhs, rhs)} (cached per key list id)."""
    ck = id(keys)
    if ck in cache:
        return cache[ck]
    red, bal = {}, {}
    for k in keys:
        l, r = parse_key(k)
        if ekey(l, r) != k:
            raise ValueError(f"key not canonical under own formatter: {k}")
        (red if tsize(l) > tsize(r) else bal if tsize(l) == tsize(r) else red)[k] = (l, r)
    cache[ck] = (red, bal)
    return red, bal


def replay_gate_witness(lhs, rhs, cls, wit, keys, dorm_keys, acc, pcache):
    """Own replay of an AccessibilityGate witness against the pool `keys` (list of eq-key strings)."""
    if cls not in GATE_CLASSES:
        return False, "unknown_class"
    if cls == "NONE":
        return (wit is None), "none_with_witness"
    if not isinstance(wit, dict) or wit.get("kind") != cls:
        return False, "witness_kind_mismatch"
    k = ekey(lhs, rhs)
    kset = pcache.setdefault(("set", id(keys)), set(keys))
    if cls == "MEMBER":
        return (k in kset), "member_absent"
    if cls == "DORMANT_MEMBER":
        return (k in set(dorm_keys) and k not in kset), "dormant_member_absent"
    if k in kset:
        return False, "claimed_non_member_is_member"
    red, bal = pools_from_keys(keys, pcache)
    rw = int(acc["rw_steps"])
    if cls in ("J", "EQ"):
        lt, rt = wit["left_trace"], wit["right_trace"]
        if len(lt) > rw or len(rt) > rw:
            return False, "trace_longer_than_rw_steps"
        ln, m1 = replay(lhs, lt, red, None)
        rn, m2 = replay(rhs, rt, red, None)
        if ln is None or rn is None:
            return False, f"trace:{m1}/{m2}"
        if cls == "J":
            return (ln == rn == wit["meeting_term"]), "j_not_joined"
        if ln == rn or ln != wit["left_nf"] or rn != wit["right_nf"]:
            return False, "eq_nf_mismatch"
        ori = C._orient_law(ln, rn)
        if ori is None or ori[0] != wit["oriented_lhs"] or ori[1] != wit["oriented_rhs"]:
            return False, "eq_orientation_mismatch"
        return (ekey(ori[0], ori[1]) in kset), "eq_target_absent"
    # S / L
    ls, rs = wit["left_steps"], wit["right_steps"]
    n = len(ls) + len(rs)
    short = int(acc["short_steps"])
    if (cls == "S") != (n <= short) or n == 0:
        return False, f"step_count_{n}_vs_class_{cls}"
    ln, m1 = replay(lhs, ls, red, bal)
    rn, m2 = replay(rhs, rs, red, bal)
    if ln is None or rn is None:
        return False, f"steps:{m1}/{m2}"
    if not (ln == rn == wit["meeting_term"]):
        return False, "steps_not_meeting"
    mt = int(acc["max_term_size"])
    for st in list(ls) + list(rs):
        if tsize(st["to"]) > mt:
            return False, "term_size_bound_exceeded"
    return True, "ok"


# ----------------------------------------------------------------------------------------------
# sequential revision replay (own implementation of the FKC-043 semantics)
# ----------------------------------------------------------------------------------------------
def spine_sig(t):
    n = 0
    while is_app(t):
        t = t[0]
        n += 1
    return (None if is_var(t) else t), n


def nonvar_subterms(t, out):
    if is_var(t):
        return
    out.append(t)
    if is_app(t):
        nonvar_subterms(t[0], out)
        nonvar_subterms(t[1], out)


def touched_by(examined, entering):
    """Keys of `examined` ((key, lhs, rhs) triples) one of whose sides has a non-variable subterm that a
    law of `entering` ((lhs, rhs) pairs; balanced laws in both directions) rewrites in one step (DESIGN D8)."""
    rules = []
    for l, r in entering:
        rules.append(l)
        if tsize(l) == tsize(r):
            rules.append(r)
    idx, wild = {}, []
    for lp in rules:
        h, n = spine_sig(lp)
        if h is None:
            wild.append(lp)
        else:
            idx.setdefault((h, n), []).append(lp)
    hit = set()
    for k, l, r in examined:
        subs = []
        nonvar_subterms(l, subs)
        nonvar_subterms(r, subs)
        for s in subs:
            cands = idx.get(spine_sig(s), []) + wild
            if any(match(lp, s, {}) for lp in cands):
                hit.add(k)
                break
    return hit


def replay_revision(audit, ldb, tool_eids, acc, base_keys, hit_free):
    short_steps = int(acc["short_steps"])
    bset = set(base_keys)
    bpairs = {tuple(k.split("==")) for k in bset}
    examined_in = set(audit["examined_keys_in"])
    p2s = {"laws": None, "cands": [], "pos": 0, "deferred": 0, "skipped": 0, "p3_sr": None, "p3_bal": None}
    maint_keys = set()
    react_keys = []
    alive_sr = {ekey(l, r): (l, r) for l, r in audit["input_sr"]}
    alive_bal = {ekey(l, r): (l, r) for l, r in audit["input_bal"]}
    in_dsr = {ekey(l, r): (l, r) for l, r in audit["input_dorm_sr"]}
    in_dbal = {ekey(l, r): (l, r) for l, r in audit["input_dorm_bal"]}
    nd_sr, nd_bal = {}, {}
    sr_frozen = None
    promoted = {}
    st = {"p2": False, "p3": False, "out_dsr": None, "out_dbal": None}
    deleted = set()
    fails = []
    mod_total = mod_dag_ok = mod_dag_fail = 0
    mod_replay_sound = 0
    recheck = {"p2": 0, "p3": 0}
    bad_epi = 0
    removed_info = {}
    log_counts = Counter()
    last_rank = -1
    dag_cache = {}

    def enter_p2():
        if not st["p2"]:
            alive_sr.update(promoted)
            promoted.clear()
            st["p2"] = True
            laws = [("sr", k, l, r) for k, (l, r) in alive_sr.items()] + [("bal", k, l, r) for k, (l, r) in alive_bal.items()]
            laws.sort(key=lambda x: C._revision_law_sort_key({"lhs": x[2], "rhs": x[3]}, bpairs))
            cands = [laws[i][1] for i in range(len(laws) - 1, -1, -1)
                     if not (audit["phase2_exclude_base"] and laws[i][1] in bset)]
            n_all = len(cands)
            if audit["phase2_schedule"] == "unexamined_first":
                cands = [k for k in cands if k not in examined_in]
                p2s["skipped"] = n_all - len(cands)
            elif audit["phase2_schedule"] != "largest_first":
                fails.append((-1, "unknown_phase2_schedule"))
            mc = int(acc["max_cands"])
            p2s["deferred"] = max(0, len(cands) - mc)
            p2s["cands"] = cands[:mc]
            p2s["laws"] = laws

    def enter_p3():
        enter_p2()
        if not st["p3"]:
            st["out_dsr"], st["out_dbal"] = dict(nd_sr), dict(nd_bal)
            st["p3"] = True
            if p2s["pos"] != len(p2s["cands"]):
                fails.append((-1, f"p2_candidates_omitted:logged_{p2s['pos']}_expected_{len(p2s['cands'])}"))
            sc = audit["summary_counts"]
            for kk, mine in (("phase2_examined", len(p2s["cands"])), ("phase2_deferred_budget", p2s["deferred"]),
                             ("phase2_skipped_previously_examined", p2s["skipped"])):
                if sc[kk] != mine:
                    fails.append((-1, f"summary_{kk}:{sc[kk]}_vs_{mine}"))
            p2s["p3_sr"] = [(l, r) for kd, k, l, r in p2s["laws"] if kd == "sr" and k in alive_sr]
            p2s["p3_bal"] = [(l, r) for kd, k, l, r in p2s["laws"] if kd == "bal" and k in alive_bal]

    def reprove(nl, nr):
        if ldb is None:
            return None
        k = ekey(nl, nr)
        if k not in dag_cache:
            s, _ = verify_open_equiv_db(nl, nr, ldb, **BUDGETS["law_reproof"])
            dag_cache[k] = s == VerifyStatus.PROVED
        return dag_cache[k]

    def modify_checks(i, ev, ln, rn, pool_frozen_for_dup, dup_extra, kind_to_sr):
        nonlocal mod_total, mod_dag_ok, mod_dag_fail, mod_replay_sound
        mod_total += 1
        ori = C._orient_law(ln, rn)
        nl, nr = ev["new_lhs"], ev["new_rhs"]
        if ori is None or ori[0] != nl or ori[1] != nr:
            fails.append((i, "modify_orientation_mismatch"))
            return False
        if not ev.get("revision_parents") or pat_has_primitive_ks(nl, tool_eids) or pat_has_primitive_ks(nr, tool_eids):
            fails.append((i, "modify_parents_or_primitive_ks"))
            return False
        orig_pair = [ev["orig_lhs"], ev["orig_rhs"]]
        if ev["revision_parents"][0] != orig_pair:
            fails.append((i, "modify_first_parent_not_original"))
            return False
        used = rule_keys_of(list(ev["left_trace"]) + list(ev["right_trace"]))
        pk = {ekey(p[0], p[1]) for p in ev["revision_parents"]}
        if pk != used | {ekey(*orig_pair)}:
            fails.append((i, "modify_parents_do_not_match_trace_rules"))
            return False
        rp = reprove(nl, nr)
        if rp is None:
            mod_replay_sound += 1
        elif rp:
            mod_dag_ok += 1
        else:
            mod_dag_fail += 1
            fails.append((i, "modify_reproof_failed"))
            return False
        return True

    for i, ev in enumerate(audit["decision_log"]):
        ph, act = ev["phase"], ev["action"]
        log_counts[act] += 1
        if ev.get("epistemic_status") in ("REFUTED", "INVALID_EVIDENCE"):
            bad_epi += 1
        rank = PHASE_RANK.get(ph)
        if rank is None or rank < last_rank:
            fails.append((i, "phase_order"))
            continue
        last_rank = rank
        ol, orr = ev["orig_lhs"], ev["orig_rhs"]
        ok = ekey(ol, orr)
        if ph == "phase1_inter_reduce_sr":
            if ok not in alive_sr:
                fails.append((i, "orig_not_alive_sr"))
                continue
            ln, m1 = replay(ol, ev["left_trace"], alive_sr, None, forbid=ok)
            rn, m2 = replay(orr, ev["right_trace"], alive_sr, None, forbid=ok)
            if ln is None or rn is None or (not ev["left_trace"] and not ev["right_trace"]):
                fails.append((i, f"p1sr_trace:{m1}/{m2}"))
                continue
            rk = rule_keys_of(list(ev["left_trace"]) + list(ev["right_trace"]))
            if act == "DELETE_JOINABLE":
                if ln != rn:
                    fails.append((i, "p1sr_not_joinable"))
                    continue
                alive_sr.pop(ok)
                deleted.add(ok)
                removed_info[ok] = (act, rk)
            elif act == "DELETE_EQUIVALENT":
                ori = C._orient_law(ln, rn)
                if ori is None:
                    fails.append((i, "p1sr_equiv_orient_none"))
                    continue
                nk = ekey(ori[0], ori[1])
                if nk == ok or (nk not in alive_sr and nk not in alive_bal):
                    fails.append((i, "p1sr_equiv_target_absent"))
                    continue
                alive_sr.pop(ok)
                deleted.add(ok)
                removed_info[ok] = (act, rk | {nk})
            elif act in ("MODIFY_SR_TO_SR", "MODIFY_SR_TO_BAL"):
                if not modify_checks(i, ev, ln, rn, None, None, act == "MODIFY_SR_TO_SR"):
                    continue
                nl, nr = ev["new_lhs"], ev["new_rhs"]
                nk = ekey(nl, nr)
                if nk in alive_sr or nk in alive_bal:
                    fails.append((i, "p1sr_modify_duplicate"))
                    continue
                alive_sr.pop(ok)
                if act == "MODIFY_SR_TO_SR":
                    if not tsize(nr) < tsize(nl):
                        fails.append((i, "modify_not_reducing"))
                        continue
                    alive_sr[nk] = (nl, nr)
                else:
                    if tsize(nr) != tsize(nl):
                        fails.append((i, "modify_not_balanced"))
                        continue
                    alive_bal[nk] = (nl, nr)
                removed_info[ok] = (act, rk | {nk})
            else:
                fails.append((i, f"unknown_p1sr_action:{act}"))
        elif ph == "phase1_inter_reduce_bal":
            if sr_frozen is None:
                sr_frozen = dict(alive_sr)
            if ok not in alive_bal:
                fails.append((i, "orig_not_alive_bal"))
                continue
            ln, m1 = replay(ol, ev["left_trace"], sr_frozen, None)
            rn, m2 = replay(orr, ev["right_trace"], sr_frozen, None)
            if ln is None or rn is None or (not ev["left_trace"] and not ev["right_trace"]):
                fails.append((i, f"p1bal_trace:{m1}/{m2}"))
                continue
            rk = rule_keys_of(list(ev["left_trace"]) + list(ev["right_trace"]))
            if act == "DELETE_JOINABLE":
                if ln != rn:
                    fails.append((i, "p1bal_not_joinable"))
                    continue
                alive_bal.pop(ok)
                deleted.add(ok)
                removed_info[ok] = (act, rk)
            elif act == "DELETE_EQUIVALENT":
                ori = C._orient_law(ln, rn)
                if ori is None:
                    fails.append((i, "p1bal_equiv_orient_none"))
                    continue
                nk = ekey(ori[0], ori[1])
                if nk == ok or (nk not in sr_frozen and nk not in promoted and nk not in alive_bal):
                    fails.append((i, "p1bal_equiv_target_absent"))
                    continue
                alive_bal.pop(ok)
                deleted.add(ok)
                removed_info[ok] = (act, rk | {nk})
            elif act in ("MODIFY_BAL_TO_SR", "MODIFY_BAL_TO_BAL"):
                if not modify_checks(i, ev, ln, rn, None, None, act == "MODIFY_BAL_TO_SR"):
                    continue
                nl, nr = ev["new_lhs"], ev["new_rhs"]
                nk = ekey(nl, nr)
                if nk in sr_frozen or nk in promoted or nk in alive_bal:
                    fails.append((i, "p1bal_modify_duplicate"))
                    continue
                alive_bal.pop(ok)
                if act == "MODIFY_BAL_TO_SR":
                    if not tsize(nr) < tsize(nl):
                        fails.append((i, "modify_not_reducing"))
                        continue
                    promoted[nk] = (nl, nr)
                else:
                    if tsize(nr) != tsize(nl):
                        fails.append((i, "modify_not_balanced"))
                        continue
                    alive_bal[nk] = (nl, nr)
                removed_info[ok] = (act, rk | {nk})
            else:
                fails.append((i, f"unknown_p1bal_action:{act}"))
        elif ph == "phase2_entailment":
            enter_p2()
            kind = ev["kind"]
            pool = alive_sr if kind == "sr" else alive_bal if kind == "bal" else None
            if pool is None or ok not in pool:
                fails.append((i, "p2_orig_not_alive"))
                continue
            if p2s["pos"] >= len(p2s["cands"]) or p2s["cands"][p2s["pos"]] != ok:
                fails.append((i, "p2_event_not_next_candidate"))
            p2s["pos"] += 1
            hc = int(ev["online_hit_count"])
            if hit_free and hc != 0:
                fails.append((i, "p2_hit_count_without_feedback"))
            if act == "MAINTAIN_ENTAILED_SHORTCUT" and hc <= 0:
                fails.append((i, "p2_shortcut_without_hits"))
            if act in ("DELETE_ENTAILED_SHORT", "DEACTIVATE_ENTAILED_COSTLY") and hc != 0:
                fails.append((i, "p2_removal_with_hits"))
            if act.startswith("MAINTAIN"):
                maint_keys.add(ok)
            if act in ("DELETE_ENTAILED_SHORT", "DEACTIVATE_ENTAILED_COSTLY", "MAINTAIN_ENTAILED_SHORTCUT"):
                ln, m1 = replay(ol, ev["left_steps"], alive_sr, alive_bal, forbid=ok)
                rn, m2 = replay(orr, ev["right_steps"], alive_sr, alive_bal, forbid=ok)
                if ln is None or rn is None or ln != rn or ln != ev["meeting_term"]:
                    fails.append((i, f"p2_entail:{m1}/{m2}"))
                    continue
                n = len(ev["left_steps"]) + len(ev["right_steps"])
                if n == 0 or n != int(ev["entailment_steps"]):
                    fails.append((i, "p2_step_count_field"))
                    continue
                if (act == "DELETE_ENTAILED_SHORT" and n > short_steps) or (act == "DEACTIVATE_ENTAILED_COSTLY" and n <= short_steps):
                    fails.append((i, "p2_step_count_vs_action"))
                    continue
                rk = rule_keys_of(list(ev["left_steps"]) + list(ev["right_steps"]))
                if act == "DELETE_ENTAILED_SHORT":
                    pool.pop(ok)
                    deleted.add(ok)
                    removed_info[ok] = (act, rk)
                elif act == "DEACTIVATE_ENTAILED_COSTLY":
                    (nd_sr if kind == "sr" else nd_bal)[ok] = pool.pop(ok)
            elif act == "MAINTAIN_INDEPENDENT_CM":
                oth = [p for k, p in alive_sr.items() if k != ok] + [p for k, p in alive_bal.items() if k != ok]
                good, msg = C.verify_birkhoff_countermodel(ol, orr, oth, ev["countermodel"], lemma_db=ldb)
                if not good:
                    fails.append((i, "p2_countermodel:" + str(msg)))
            elif act == "MAINTAIN_NOT_PROVED_ENTAILED_2VAL":
                r_oth = [(l, r) for kd, k, l, r in p2s["laws"] if kd == "sr" and k in alive_sr and k != ok]
                b_oth = [(l, r) for kd, k, l, r in p2s["laws"] if kd == "bal" and k in alive_bal and k != ok]
                res2 = C.check_equational_entailment(
                    ol, orr, r_oth, b_oth, lemma_db=ldb, max_nodes=int(acc["max_nodes"]), max_term_size=int(acc["max_term_size"]),
                    fwd_rewrite_steps=int(acc["rw_steps"]), allow_expanding_steps=False, enable_countermodel=False,
                    max_rules_touching_sk_reinterp=int(acc["max_rules_touching_sk_reinterp"]), enable_finite_magma_2=False)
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
            elif act == "DORMANT_SUPERSEDED_BY_SAME_CYCLE_DELETE":
                if ok not in deleted:
                    fails.append((i, "p3_claimed_deleted_absent"))
            elif act in ("DORMANT_DELETE_NOW_SHORT", "DORMANT_KEEP"):
                ln, m1 = replay(ol, ev["left_steps"], alive_sr, alive_bal, forbid=ok)
                rn, m2 = replay(orr, ev["right_steps"], alive_sr, alive_bal, forbid=ok)
                if ln is None or rn is None or ln != rn or ln != ev["meeting_term"]:
                    fails.append((i, f"p3_entail:{m1}/{m2}"))
                    continue
                n = len(ev["left_steps"]) + len(ev["right_steps"])
                if n == 0 or n != int(ev["entailment_steps"]) or (act == "DORMANT_DELETE_NOW_SHORT") != (n <= short_steps):
                    fails.append((i, "p3_step_count"))
                    continue
                if act == "DORMANT_DELETE_NOW_SHORT":
                    deleted.add(ok)
                    removed_info[ok] = (act, rule_keys_of(list(ev["left_steps"]) + list(ev["right_steps"])))
                else:
                    (st["out_dsr"] if kind == "sr" else st["out_dbal"])[ok] = pair
            elif act == "REACTIVATE_NOT_PROVED_ENTAILED_2VAL":
                res3 = C.check_equational_entailment(
                    ol, orr, p2s["p3_sr"], p2s["p3_bal"], lemma_db=ldb, max_nodes=int(acc["max_nodes"]), max_term_size=int(acc["max_term_size"]),
                    fwd_rewrite_steps=int(acc["rw_steps"]), allow_expanding_steps=False, enable_countermodel=False)
                recheck["p3"] += 1
                if res3["status"] == "ENTAILED_VERIFIED":
                    fails.append((i, "p3_reactivated_but_entailed"))
                (alive_sr if kind == "sr" else alive_bal)[ok] = pair
                (p2s["p3_sr"] if kind == "sr" else p2s["p3_bal"]).append(pair)
                react_keys.append(ok)
            elif act == "REACTIVATE_OBSERVED_SHORTCUT":
                if kind != "sr":
                    fails.append((i, "p3_shortcut_not_sr"))
                    continue
                trig = ev["trigger_term"]
                rw_d, _ = C.rewrite_with_trace(trig, [pair], max_steps=1)
                srl = list(alive_sr.values())
                rw_a, _ = C.rewrite_with_trace(trig, srl, max_steps=int(audit.get("max_rw_steps", 6))) if srl else (trig, [])
                if tsize(rw_d) >= tsize(rw_a) or rw_d != ev["dormant_rewritten"] or rw_a != ev["active_rewritten"]:
                    fails.append((i, "p3_shortcut_not_strictly_smaller"))
                    continue
                alive_sr[ok] = pair
                p2s["p3_sr"].append(pair)
                react_keys.append(ok)
            else:
                fails.append((i, f"unknown_p3_action:{act}"))
        else:
            fails.append((i, f"unknown_phase:{ph}"))
    enter_p3()
    exact = (
        sorted(alive_sr) == sorted(audit["output_sr_keys"])
        and sorted(alive_bal) == sorted(audit["output_bal_keys"])
        and sorted(st["out_dsr"]) == sorted(audit["output_dorm_sr_keys"])
        and sorted(st["out_dbal"]) == sorted(audit["output_dorm_bal_keys"])
        and not in_dsr
        and not in_dbal
    )
    final_op = set(alive_sr) | set(alive_bal) | set(st["out_dsr"]) | set(st["out_dbal"])
    leaked = sorted((deleted | set(audit["deleted_keys"])) & final_op)
    deleted_match = deleted == set(audit["deleted_keys"])
    counts_match = all(
        int(audit["action_counts"].get(a, 0)) == n for a, n in log_counts.items()
    ) and all(a in log_counts or a == "MODIFY_UNPROVED_SKIP" for a in audit["action_counts"])
    out_active = set(alive_sr) | set(alive_bal)
    return {
        "recheck": recheck, "maint_keys": maint_keys, "react_keys": react_keys, "p2_candidates": len(p2s["cands"]),
        "exam_expected": sorted((examined_in | maint_keys) & out_active),
        "failures": fails, "exact": bool(exact), "leaked": leaked, "bad_epistemic": bad_epi,
        "deleted_match": bool(deleted_match), "action_counts_match": bool(counts_match),
        "mod_total": mod_total, "mod_dag_ok": mod_dag_ok, "mod_dag_fail": mod_dag_fail,
        "mod_replay_sound": mod_replay_sound, "removed_info": removed_info, "events": len(audit["decision_log"]),
        "log_counts": dict(log_counts),
    }


def label_violations(audit):
    """Registered label rules over one revision audit; returns a list of violation strings."""
    v = []
    mode = audit["entailment_mode"]
    two = mode == "2_valued_bounded_no_cm"
    if mode not in ("2_valued_bounded_no_cm", "3_valued_with_cm"):
        v.append("unknown_entailment_mode:" + str(mode))
    for i, ev in enumerate(audit["decision_log"]):
        a = ev["action"]
        if a == "REACTIVATE_NOT_ENTAILED" or a not in KNOWN_ACTIONS:
            v.append(f"{i}:unknown_or_stale_action:{a}")
        if ev.get("epistemic_status") in ("REFUTED", "INVALID_EVIDENCE"):
            v.append(f"{i}:epistemic:{ev['epistemic_status']}")
        if two and (a in ("MAINTAIN_INDEPENDENT_CM", "MAINTAIN_UNESTABLE_3VAL", "MAINTAIN_UNESTABLISHED_3VAL")
                    or ev.get("entailment_status") == "NOT_ENTAILED_ESTABLISHED" or "countermodel" in ev):
            v.append(f"{i}:3valued_label_in_2valued_cycle:{a}")
        if (not two) and a == "MAINTAIN_NOT_PROVED_ENTAILED_2VAL":
            v.append(f"{i}:2valued_label_in_3valued_cycle")
        if ev.get("entailment_mode") not in (None, mode) and ev["phase"] == "phase2_entailment":
            v.append(f"{i}:event_mode_differs")
    r5 = audit["revision_5key"]
    if r5["tested"] != r5["proved"] + r5["refuted"] + r5["invalid"] + r5["unresolved"] or r5["refuted"] or r5["invalid"]:
        v.append("revision_5key_not_conserved_or_refuted_or_invalid")
    return v


class Arch:
    """All members of one zip archive, strictly parsed, with archive order and raw bytes."""

    def __init__(self, path):
        self.path = Path(path)
        self.order, self.data, self.raw, self.errors = [], {}, {}, []
        with zipfile.ZipFile(self.path) as zf:
            infos = zf.infolist()
            names = [i.filename for i in infos]
            if len(set(names)) != len(names):
                self.errors.append("duplicate member names")
            bad = zf.testzip()
            if bad is not None:
                self.errors.append(f"corrupt member {bad}")
            for i in infos:
                b = zf.read(i.filename)
                self.order.append(i.filename)
                self.raw[i.filename] = b
                try:
                    self.data[i.filename] = loads_strict(b, f"{self.path.name}:{i.filename}")
                except Exception as exc:  # noqa: BLE001
                    self.errors.append(f"{i.filename}: {exc}")
        self.index = {n: k for k, n in enumerate(self.order)}


def walk_cost_ledgers(obj, path, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "cost_ledger" and isinstance(v, dict):
                out.append((path + "." + k, v))
            walk_cost_ledgers(v, path + "." + str(k), out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            walk_cost_ledgers(v, f"{path}[{i}]", out)


def sum5(rows):
    return {f: int(sum(r[f] for r in rows)) for f in ("tested", "proved", "refuted", "invalid", "unresolved")}


def reprove_law(k, teids, ldb):
    """Shape (reducing: rhs smaller, vars(rhs) within vars(lhs); balanced: equal size and variables), no primitive K/S,
    and an independent verify_open_equiv_db proof against the lemma database of the given tool prefix."""
    l, r = parse_key(k)
    if ekey(l, r) != k:
        return False, "non_canonical_key"
    sl, sr_ = tsize(l), tsize(r)
    vl, vr = pat_vars(l), pat_vars(r)
    if sl > sr_:
        if not vr <= vl:
            return False, "rhs_variables_not_within_lhs"
    elif sl == sr_:
        if vl != vr:
            return False, "balanced_variables_differ"
    else:
        return False, "lhs_smaller_than_rhs"
    if pat_has_primitive_ks(l, teids) or pat_has_primitive_ks(r, teids):
        return False, "primitive_ks"
    s, _ = verify_open_equiv_db(l, r, ldb, **BUDGETS["law_reproof"])
    return (s == VerifyStatus.PROVED), s.value if hasattr(s, "value") else str(s)


def analyze_arm(rep, P, arch, prefix, seed, study, arm, mode, flags_exp, periods, ldb_fn, proof_cache, need_final=True, audit_ledger=None):
    """Recompute every decisive measurement of one arm from its archived cycle/revision/final members."""
    loc0 = f"seed={seed}/{study}/{arm}"
    acc = {
        "rw_steps": P["core_config_fixed"]["online_revision_rw_steps"],
        "max_nodes": P["core_config_fixed"]["online_revision_phase2_max_nodes"],
        "max_term_size": P["core_config_fixed"]["online_revision_phase2_max_term_size"],
        "short_steps": P["core_config_fixed"]["online_revision_phase2_short_steps"],
        "max_cands": P["core_config_fixed"]["online_revision_phase2_max_cands"],
        "max_rules_touching_sk_reinterp": P["function_defaults"]["ProtoMindCore.revise_knowledge_state"]["max_rules_touching_sk_reinterp"],
    }
    sample_cap = P["core_config_fixed"]["coherent_gate_witness_sample"]
    has_rev = mode in REVISION_MODES
    D = arch.data
    cyc, rev, cyc_bytes = {}, {}, 0
    for p in periods:
        cn = f"{prefix}P{p:02d}_cycle.json"
        if rep.check("cycle_audit_present", cn in D, loc0, None, cn):
            cyc[p] = D[cn]
            cyc_bytes += len(arch.raw[cn])
        rn = f"{prefix}P{p:02d}_revision.json"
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
    pcache = {}
    prev = None
    removed = {}
    churn = {"new_materialised": 0, "rematerialised_base": 0, "rematerialised_derived": 0, "same_cycle_removed_new": 0,
             "witness_intact": 0, "witness_broken": 0, "witness_unrecorded": 0, "per_cycle": []}
    vops = 0
    gate_w = {"base": 0, "expansion": 0}
    base_gate_decisions = 0
    base_gate_nm = 0
    exp_gate_checks = exp_gate_nm = exp_gate_pass = 0
    exp_calls = exp_steps = exp_ops = 0
    rev_calls = rev_steps = rev_ops = 0
    touched_total = 0
    th5 = {f: 0 for f in ("tested", "proved", "refuted", "invalid", "unresolved")}
    rv5 = dict(th5)
    peak_rev_in = peak_active = 0
    revcheck = {"cycles": 0, "failures": 0, "mod_total": 0, "mod_dag_ok": 0, "mod_dag_fail": 0, "mod_replay_sound": 0,
                "unrecordable_exact": 0, "events": 0, "final_state_mismatch": 0}
    p2 = {"deferred_budget": 0, "examined": 0, "skipped_previously_examined": 0}
    gate_cycles_with_decisions = gate_cycles_with_samples = 0
    labels = metadata = deleted_in_op = law_viol = 0
    laws_reproved = [0]
    base_sets = []
    recheck_tot = {"p2": 0, "p3": 0}
    exp_witness_total = 0
    ledgers = []
    per_cycle = []
    cum_vops = 0
    tool_prev = []
    for p in periods:
        a = cyc[p]
        loc = f"{loc0}/P{p:02d}"
        rep.eq("cycle_period", a["period"], p, loc)
        rep.eq("cycle_mode", a["mode"], mode, loc)
        fl = a["flags"]
        rep.eq("cycle_flags", [fl["gate"], fl["delta"], fl["schedule"]], list(flags_exp), loc)
        t = a["tool_eids"]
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
        # base gate
        bg = a["base_gate"]
        bset, cset = set(a["base_keys"]), set(carried)
        gated_out = set()
        if not flags_exp[0]:
            rep.check("gate_off_has_no_base_gate_records", bg == [], loc)
        for rec in bg:
            k = ekey(rec["lhs"], rec["rhs"])
            rep.check("base_gate_record_is_uncarried_base_key", k in bset and k not in cset, f"{loc}/{k}")
            ok, why = replay_gate_witness(rec["lhs"], rec["rhs"], rec["class"], rec["witness"], carried, dorm_in, acc, pcache)
            rep.check("base_gate_witness_replay", ok, f"{loc}/{k}", why, "ok")
            if rec["class"] != "NONE":
                gate_w["base"] += 1
                rep.check("base_gate_non_none_record_has_witness", rec["witness"] is not None, f"{loc}/{k}")
            if rec["class"] in GATE_NM:
                gated_out.add(k)
        base_gate_decisions += len(bg)
        base_gate_nm += len(gated_out)
        if flags_exp[0]:
            rep.eq("base_gate_decision_count", len(bg), len(bset - cset), loc)
        rep.eq("expansion_input_algebra", a["expansion_input_keys"], sorted((bset - gated_out) | cset), loc)
        # expansion
        ex = a["expansion"]
        g = ex["gate"]
        cbo = g["counts_by_op"]
        tot = Counter()
        for op, cc in cbo.items():
            for c, n in cc.items():
                rep.check("gate_class_known", c in GATE_CLASSES, f"{loc}/{op}/{c}")
                tot[c] += n
        nm = sum(tot[c] for c in GATE_NM)
        ps = tot["L"] + tot["NONE"]
        rep.eq("gate_enabled_flag", g["enabled"], bool(flags_exp[0]), loc)
        if flags_exp[0]:
            rep.eq("gate_not_materialised_total", g["not_materialised_total"], nm, loc)
            rep.eq("gate_passed_total", g["passed_to_verification_total"], ps, loc)
            rep.eq("gate_checks_total", ex["cost_ledger"]["gate_checks_total"], nm + ps, loc)
            rep.eq("tested_equals_gate_passed", ex["status_5key"]["tested"], ps, loc)
        else:
            rep.check("gate_off_counts_zero", nm == 0 and ps == 0 and not g["witness_samples"], loc)
        exp_gate_checks += int(ex["cost_ledger"]["gate_checks_total"])
        exp_gate_nm += int(g["not_materialised_total"])
        exp_gate_pass += int(g["passed_to_verification_total"])
        rep.check("witness_sample_within_cap", len(g["witness_samples"]) <= sample_cap, loc)
        if flags_exp[0]:
            gate_cycles_with_decisions += int(nm > 0)
            gate_cycles_with_samples += int(len(g["witness_samples"]) > 0)
            rep.check("expansion_witness_samples_nonvacuous_per_cycle", nm == 0 or len(g["witness_samples"]) > 0, loc,
                      len(g["witness_samples"]), ">0 when the gate removed candidates")
        exp_keys = a["expansion_input_keys"]
        for w in g["witness_samples"]:
            k = ekey(w["lhs"], w["rhs"])
            rep.check("expansion_witness_round_supported", w["round"] == 1, f"{loc}/{k}", w["round"], 1)
            rep.check("expansion_witness_class_counted", tot[w["class"]] > 0 and cbo.get(w["op"], {}).get(w["class"], 0) > 0,
                      f"{loc}/{k}")
            ok, why = replay_gate_witness(w["lhs"], w["rhs"], w["class"], w["witness"], exp_keys, dorm_in, acc, pcache)
            rep.check("expansion_witness_replay", ok and w["witness"] is not None, f"{loc}/{k}", why, "ok")
            gate_w["expansion"] += 1
        bo = Counter()
        for opn, st5 in ex["by_operator"].items():
            rep.eq("by_operator_5key_conserved", st5["tested"], sum(st5[f] for f in ("proved", "refuted", "invalid", "unresolved")), f"{loc}/{opn}")
            for f in th5:
                bo[f] += st5[f]
        rep.eq("by_operator_sums_to_status_5key", dict(bo), ex["status_5key"], loc)
        rep.eq("expansion_5key_conserved", ex["status_5key"]["tested"],
               sum(ex["status_5key"][f] for f in ("proved", "refuted", "invalid", "unresolved")), loc)
        for f in th5:
            th5[f] += ex["status_5key"][f]
        ecl = ex["cost_ledger"]
        exp_calls += ecl["verifier_calls_total"]
        exp_steps += ecl["verifier_db_steps_total"]
        exp_ops += ecl["verifier_db_ops_total"]
        vops += ecl["verifier_db_ops_total"]
        # C1: every law that is operational in this cycle is re-proved against this cycle's tool DAG
        ldb_c = ldb_fn(t)
        cyc_keys = set(a["expansion_input_keys"]) | set(a["revision_input_keys"]) | set(a["active_out_keys"]) | set(a["dormant_out_keys"]) \
            | set(carried) | set(dorm_in) | {ekey(w["lhs"], w["rhs"]) for w in ex["new_min"]}
        for k in sorted(cyc_keys):
            ck = (k, len(t))
            if ck not in proof_cache:
                proof_cache[ck] = reprove_law(k, t, ldb_c)
            okl, whyl = proof_cache[ck]
            laws_reproved[0] += 1
            rep.check("operational_law_reproved_against_tool_dag", okl, f"{loc}/{k}", whyl, "PROVED_well_formed")
            if not okl:
                law_viol += 1
        base_sets.append(sorted(a["base_keys"]))
        # revision input / outputs
        X = a["revision_input_keys"]
        peak_rev_in = max(peak_rev_in, len(X))
        peak_active = max(peak_active, len(a["active_out_keys"]))
        aout, dout = set(a["active_out_keys"]), set(a["dormant_out_keys"])
        if has_rev:
            ra = rev[p]
            rl = a["revision_ledger"]
            rep.check("revision_ledger_present", isinstance(rl, dict), loc)
            ins = {ekey(l, r) for l, r in ra["input_sr"] + ra["input_bal"]}
            rep.check("revision_audit_input_within_revision_input_keys", ins <= set(X), loc)
            rep.eq("revision_audit_input_dormant_equals_dormant_in",
                   sorted({ekey(l, r) for l, r in ra["input_dorm_sr"] + ra["input_dorm_bal"]}), dorm_in, loc)
            rep.eq("revision_output_equals_active_out", sorted(ra["output_sr_keys"] + ra["output_bal_keys"]), a["active_out_keys"], loc)
            rep.eq("revision_dormant_output_equals_dormant_out", sorted(ra["output_dorm_sr_keys"] + ra["output_dorm_bal_keys"]), a["dormant_out_keys"], loc)
            rep.eq("revision_tool_eids_equal_cycle", ra["tool_eids"], t, loc)
            rep.eq("cycle_revision_ledger_summary_counts", rl["summary_counts"], ra["summary_counts"], loc)
            rep.eq("cycle_revision_ledger_action_counts", rl["action_counts"], ra["action_counts"], loc)
            rep.eq("cycle_revision_ledger_5key", rl["revision_5key"], ra["revision_5key"], loc)
            rep.eq("cycle_revision_ledger_deleted_count", rl["deleted_count"], len(ra["deleted_keys"]), loc)
            for f in ("verifier_calls_total", "verifier_db_steps_total", "verifier_db_ops_total"):
                rep.eq("cycle_revision_ledger_" + f, rl[f], ra["cost_ledger"][f], loc)
            rev_calls += ra["cost_ledger"]["verifier_calls_total"]
            rev_steps += ra["cost_ledger"]["verifier_db_steps_total"]
            rev_ops += ra["cost_ledger"]["verifier_db_ops_total"]
            vops += ra["cost_ledger"]["verifier_db_ops_total"]
            for f in rv5:
                rv5[f] += ra["revision_5key"][f]
            if flags_exp[2]:
                rep.eq("examined_out_equals_revision_examined_minus_touched", a["examined_keys_out"],
                       sorted(set(ra["examined_keys_out"]) - set(a["touched_reset_keys"])), loc)
                rep.check("touched_within_revision_examined", set(a["touched_reset_keys"]) <= set(ra["examined_keys_out"]), loc)
                rep.eq("examined_in_equals_previous_examined_out", ra["examined_keys_in"], prev["examined_keys_out"] if prev else [], loc)
            else:
                rep.check("no_schedule_no_examined_or_touched", a["examined_keys_out"] == [] and a["touched_reset_keys"] == [], loc)
            rep.eq("max_rw_steps_registered", ra["max_rw_steps"], acc["rw_steps"], loc)
            rep.eq("phase2_schedule_registered", ra["phase2_schedule"], "unexamined_first" if flags_exp[2] else "largest_first", loc)
            rep.eq("phase2_exclude_base_registered", ra["phase2_exclude_base"], not flags_exp[0], loc)
            sc = ra["summary_counts"]
            for kx, kk in (("deferred_budget", "phase2_deferred_budget"), ("examined", "phase2_examined"),
                           ("skipped_previously_examined", "phase2_skipped_previously_examined")):
                p2[kx] += sc[kk]
            rep.check("phase2_examined_within_registered_budget",
                      sc["phase2_examined"] <= P["core_config_fixed"]["online_revision_phase2_max_cands"], loc,
                      sc["phase2_examined"], P["core_config_fixed"]["online_revision_phase2_max_cands"])
            ldb = ldb_c
            rr = replay_revision(ra, ldb, t, acc, a["base_keys"], study == "e2")
            for kx in recheck_tot:
                recheck_tot[kx] += rr["recheck"][kx]
            rep.eq("revision_examined_keys_out_recomputed", ra["examined_keys_out"], rr["exam_expected"], loc)
            rep.eq("revision_ledger_reactivated_keys_equal_events", sorted(rl["reactivated_keys"]), sorted(rr["react_keys"]), loc)
            if flags_exp[2]:
                aout_laws = [(k,) + parse_key(k) for k in a["active_out_keys"]]
                entering = [(l, r) for k, l, r in aout_laws if k not in cset]
                reactivated = [(l, r) for k, l, r in aout_laws if k in set(rr["react_keys"])]
                exam_rev = set(rr["exam_expected"])
                prev_ex = set(prev["examined_keys_out"]) if prev else set()
                ex_earlier = [x for x in aout_laws if x[0] in exam_rev and x[0] in prev_ex]
                ex_now = [x for x in aout_laws if x[0] in exam_rev and x[0] not in prev_ex]
                touched_mine = touched_by(ex_earlier, entering) | touched_by(ex_now, reactivated)
                rep.eq("touched_reset_keys_recomputed_d8", a["touched_reset_keys"], sorted(touched_mine), loc)
                rep.eq("cycle_examined_keys_out_recomputed_d7", a["examined_keys_out"], sorted(exam_rev - touched_mine), loc)
            revcheck["cycles"] += 1
            revcheck["final_state_mismatch"] += int(not rr["exact"])
            revcheck["events"] += rr["events"]
            for kx in ("mod_total", "mod_dag_ok", "mod_dag_fail", "mod_replay_sound"):
                revcheck[kx] += rr[kx]
            nfail = len(rr["failures"]) + (0 if rr["exact"] else 1) + len(rr["leaked"]) + rr["bad_epistemic"] \
                + (0 if rr["deleted_match"] else 1) + (0 if rr["action_counts_match"] else 1)
            revcheck["failures"] += nfail
            rep.check("revision_replay_witnesses", not rr["failures"], loc, rr["failures"][:5], [])
            rep.check("revision_replay_exact_final_state", rr["exact"], loc)
            rep.check("revision_deleted_keys_absent_from_output", not rr["leaked"], loc, rr["leaked"][:5], [])
            rep.check("revision_deleted_keys_field_matches_replay", rr["deleted_match"], loc)
            rep.check("revision_action_counts_match_log", rr["action_counts_match"], loc)
            deleted_in_op += len(rr["leaked"])
            # Core's own sequence verifier as an agreement cross-check (never the primary result)
            core_ok = C.verify_revision_audit_sequence(ra, ldb, t, verify_modified=ldb is not None)
            rep.check("core_sequence_verifier_agrees", bool(core_ok["ok"]) == (nfail == 0), loc, core_ok["ok"], nfail == 0)
            lv = label_violations(ra)
            if study == "e2":
                lv += [f"{i}:shortcut_maintained_without_law_feedback" for i, ev in enumerate(ra["decision_log"])
                       if ev["action"] == "MAINTAIN_ENTAILED_SHORTCUT"]
            labels += len(lv)
            rep.check("revision_labels", not lv, loc, lv[:5], [])
            removed_info = rr["removed_info"]
        else:
            removed_info = {}
            rep.eq("raw_active_out_equals_revision_input", a["active_out_keys"], X, loc)
            rep.eq("raw_no_dormant", a["dormant_out_keys"], [], loc)
            rep.check("non_revision_cycle_has_no_revision_ledger", a["revision_ledger"] is None, loc)
        # metadata coherence
        mv = 0
        pk, ek = set(a["processed_keys_out"]), set(a["examined_keys_out"])
        if mode == "coherent":
            mv += int(not pk <= aout) + int(not pk <= set(a["expansion_input_keys"])) + int(not ek <= aout)
            if not flags_exp[1]:
                mv += int(bool(pk))
            if not flags_exp[2]:
                mv += int(bool(ek))
        else:
            mv += int(bool(pk)) + int(bool(ek))
        rep.check("metadata_coherent", mv == 0, loc, mv, 0)
        metadata += mv
        touched_total += len(a["touched_reset_keys"])
        # churn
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
        new_mat = len(Xs - Cs)
        same_cycle = len([k for k in (Xs - Cs) if k not in aout and k not in dout])
        universe = Cs | Xs | set(dorm_in)
        for k in universe:
            if k not in aout and k not in dout:
                info = removed_info.get(k)
                removed[k] = (p, None if info is None else info[1])
            else:
                removed.pop(k, None)
        for k in aout | dout:
            removed.pop(k, None)
        churn["new_materialised"] += new_mat
        churn["rematerialised_base"] += ev_base
        churn["rematerialised_derived"] += ev_der
        churn["same_cycle_removed_new"] += same_cycle
        churn["witness_intact"] += ints
        churn["witness_broken"] += brk
        churn["witness_unrecorded"] += unr
        churn["per_cycle"].append({"period": p, "base": ev_base, "derived": ev_der, "new_materialised": new_mat,
                                   "same_cycle_removed_new": same_cycle, "witness_intact": ints,
                                   "witness_broken": brk, "witness_unrecorded": unr})
        cum_vops = vops
        per_cycle.append({"period": p, "revision_input": len(X), "active": len(aout), "dormant": len(dout),
                          "theory_vops_cum": cum_vops, "base_gate_not_materialised": len(gated_out),
                          "gate_not_materialised": int(g["not_materialised_total"])})
        ledgers.append((f"{loc}/cycle", a))
        if has_rev:
            ledgers.append((f"{loc}/revision", rev[p]))
        prev = a
    churn["rematerialised_total"] = churn["rematerialised_base"] + churn["rematerialised_derived"]
    laws, op_bytes, L = [], None, None
    if final is not None:
        # final state
        last = cyc[periods[-1]]
        rep.eq("final_teids_equal_last_cycle", final["teids"], last["tool_eids"], loc0)
        laws = final["active_red"] + final["active_bal"] + final["dormant_red"] + final["dormant_bal"]
        fkeys_a = sorted(ekey(l["lhs"], l["rhs"]) for l in final["active_red"] + final["active_bal"])
        fkeys_d = sorted(ekey(l["lhs"], l["rhs"]) for l in final["dormant_red"] + final["dormant_bal"])
        rep.eq("final_active_keys_equal_last_cycle", fkeys_a, last["active_out_keys"], loc0)
        rep.eq("final_dormant_keys_equal_last_cycle", fkeys_d, last["dormant_out_keys"], loc0)
        lv = 0
        for l in laws:
            if l["status"] != "PROVED" or pat_has_primitive_ks(l["lhs"], final["teids"]) or pat_has_primitive_ks(l["rhs"], final["teids"]):
                lv += 1
        for l in final["active_red"] + final["dormant_red"]:
            lv += int(not tsize(l["lhs"]) > tsize(l["rhs"]))
        for l in final["active_bal"] + final["dormant_bal"]:
            lv += int(tsize(l["lhs"]) != tsize(l["rhs"]))
        rep.check("final_operational_laws_proved_no_primitive_ks_well_formed", lv == 0, loc0, lv, 0)
        law_viol += lv
        rep.eq("final_mode", final["mode"], mode, loc0)
        fp, fe = set(final["processed_keys"]), set(final["examined_keys"])
        rep.eq("final_processed_keys_equal_last_cycle", final["processed_keys"], last["processed_keys_out"], loc0)
        rep.eq("final_examined_keys_equal_last_cycle", final["examined_keys"], last["examined_keys_out"], loc0)
        if mode == "coherent" and flags_exp[1]:
            rep.eq("final_processed_n_tools", final["processed_n_tools"], len(final["teids"]), loc0)
            rep.check("final_processed_ground_keys_nonempty", len(final["processed_ground_keys"]) > 0, loc0)
        if mode != "coherent" or not flags_exp[1]:
            rep.check("final_delta_metadata_empty", not final["processed_ground_keys"] and not final["processed_ref_keys"]
                      and final["processed_n_tools"] == 0 and not final["processed_keys"], loc0)
        op = {k: v for k, v in final.items() if k != "ledger"}
        op_bytes = len(canon(op).encode("utf-8"))
        # final ledger cross-check against audits
        L = final["ledger"]
        lc = [
            ("cycles", len(periods)), ("expansion_verifier_calls", exp_calls), ("expansion_verifier_db_steps", exp_steps),
            ("expansion_verifier_db_ops", exp_ops), ("expansion_gate_checks", exp_gate_checks),
            ("gate_not_materialised", exp_gate_nm), ("gate_passed_to_verification", exp_gate_pass),
            ("base_gate_checks", base_gate_decisions), ("base_gate_not_materialised", base_gate_nm),
            ("revision_verifier_calls", rev_calls), ("revision_verifier_db_steps", rev_steps),
            ("revision_verifier_db_ops", rev_ops), ("touched_resets", touched_total),
            ("peak_revision_input", peak_rev_in), ("peak_active", peak_active),
        ] + [("theory_" + f, th5[f]) for f in th5] + [("revision_" + f, rv5[f]) for f in rv5]
        for name, want in lc:
            if rep.check("final_ledger_key_present", name in L, f"{loc0}/final.ledger.{name}"):
                rep.eq("final_ledger_vs_audits:" + name, L[name], want, f"{loc0}/final.ledger.{name}")
        al = audit_ledger if audit_ledger is not None else {k: L[k] for k in ("audit_bytes_total", "audit_emit_wall_sec") if k in L}
        rep.check("audit_ledger_present", "audit_bytes_total" in al and "audit_emit_wall_sec" in al, loc0, sorted(al), "audit_bytes_total,audit_emit_wall_sec")
        rep.eq("final_ledger_vs_audits:audit_bytes_total", al.get("audit_bytes_total"), cyc_bytes, loc0)
        emit = al.get("audit_emit_wall_sec", 0.0)
        rep.check("wall_ledger_internally_consistent",
                  0 <= emit <= L["refresh_wall_sec"] and L["revision_internal_wall_sec"] <= L["revision_call_wall_sec"] + 1e-3
                  and L["expansion_gate_wall_sec"] + L["base_gate_wall_sec"] <= L["refresh_wall_sec"] + 1e-6
                  and all(L[k] >= 0 for k in L), loc0)
    if flags_exp[0]:
        rep.check("expansion_witness_samples_nonvacuous_per_arm", gate_w["expansion"] > 0, loc0, gate_w["expansion"], ">0")
        rep.check("base_gate_witnesses_nonvacuous_per_arm", gate_w["base"] > 0, loc0, gate_w["base"], ">0")
    # accounting boundaries over every archived cost ledger of this arm
    found = missing = 0
    for lp, obj in ledgers:
        cl = []
        walk_cost_ledgers(obj, lp, cl)
        for cp, cd in cl:
            found += 1
            ab = cd.get("accounting_boundary")
            good = (isinstance(ab, dict) and ab.get("rollout_cap_includes") == ["exec_allocs"]
                    and "theory_allocs" in ab.get("rollout_cap_excludes", ())
                    and ab.get("compute_mode") == P["compute_mode"])
            if not good:
                missing += 1
                rep.check("accounting_boundary_present_and_registered", False, cp, ab, "registered boundary")
            else:
                rep.check("accounting_boundary_present_and_registered", True, cp)
    exp_found = len(periods) * (2 if has_rev else 1)
    rep.eq("accounting_ledgers_found_structural", found, exp_found, loc0)
    res.update({
        "peak_revision_input": peak_rev_in, "peak_active": peak_active, "theory_vops": vops, "churn": churn,
        "phase2": p2, "revision": revcheck, "gate_witnesses": dict(gate_w), "base_gate_decisions": base_gate_decisions,
        "accounting_found": found, "accounting_missing": missing, "label_violations": labels,
        "metadata_violations": metadata, "deleted_in_operational": deleted_in_op, "law_violations": law_viol,
        "per_cycle": per_cycle,
        "metadata_checked_cycles": len(periods) if mode == "coherent" else 0,
        "laws_reproved": laws_reproved[0], "recheck": recheck_tot, "base_sets": base_sets,
    })
    if final is not None:
        res.update({
            "final_inventory": len(laws), "final_active": len(final["active_red"]) + len(final["active_bal"]),
            "final_dormant": len(final["dormant_red"]) + len(final["dormant_bal"]), "final_op_bytes": op_bytes,
            "ledger": L, "theory_wall_sec": round(L["refresh_wall_sec"] - emit, 6),
        })
    return res


def schedule_of(P, scale):
    rc = P["rollout_config"]
    refresh = int(rc["law_refresh_every"])
    periods = max(2 * refresh, int(round(int(rc["periods"]) * scale)))
    periods = ((periods + refresh - 1) // refresh) * refresh
    allocs = max(15000, int(round(int(rc["allocs_per_period"]) * scale)))
    return periods, allocs, refresh, periods - refresh, list(range(refresh, periods + 1, refresh))


def arm_flags(P, arm):
    ad = P["arms"][arm]
    mode = ad["online_theory_mode"]
    if mode == "coherent":
        return mode, (bool(ad["coherent_gate"]), bool(ad["coherent_delta"]), bool(ad["coherent_schedule"]))
    return mode, (False, False, False)


def make_core_config(P, seed, scale, arm, feedback):
    periods, allocs, refresh, _, cyc = schedule_of(P, scale)
    kw = dict(P["core_config_fixed"])
    mode = P["arms"][arm]["online_theory_mode"]
    fl = (bool(P["arms"][arm]["coherent_gate"]), bool(P["arms"][arm]["coherent_delta"]), bool(P["arms"][arm]["coherent_schedule"]))
    kw.update(seed=int(seed), periods=periods, allocs_per_period=allocs, law_refresh_periods=list(cyc),
              online_law_feedback=bool(feedback), law_feedback_source="endogenous_unified" if feedback else "none",
              online_theory_mode=mode, coherent_gate=fl[0], coherent_delta=fl[1], coherent_schedule=fl[2])
    return C.CoreConfig(**kw)


# ----------------------------------------------------------------------------------------------
# deterministic reproduction: the system under test re-executed with the registered configuration
# (PROTOCOL e2.design / e3.design / core_call_site_arguments); archived members are compared with it
# ----------------------------------------------------------------------------------------------
def _call_args(P, name):
    return {k: v for k, v in P["core_call_site_arguments"][name].items() if k != "sites"}


def _endo_state(P, cfg):
    return C.PersistentEndoState(
        max_tree_leaves=int(cfg.endo_max_tree_leaves), max_pat_size=int(cfg.endo_max_pat_size),
        min_shared_support=int(cfg.endo_min_shared_support), min_erase_support=int(cfg.endo_min_erase_support),
        lgg_bucket_cap=int(cfg.endo_lgg_bucket_cap), min_lgg_support=int(cfg.endo_min_lgg_support),
        max_lift_vars=int(cfg.endo_max_lift_vars), subsumption_max_steps=int(cfg.endo_subsumption_max_steps),
        **_call_args(P, "PersistentEndoState.__init__"))


def digest_obj(obj):
    return sha_b(canon(_strip_wall(obj)).encode("utf-8"))


class EvalCounter:
    """Counts sk eval_demand calls (patched on core and sk_engine) while `active` is set."""

    def __init__(self):
        self.active = False
        self.calls = 0
        self.orig = (C.eval_demand, sk_engine.eval_demand)

    def __enter__(self):
        oc = self.orig[0]

        def _ev(*a, **k):
            if self.active:
                self.calls += 1
            return oc(*a, **k)

        C.eval_demand = _ev
        sk_engine.eval_demand = _ev
        return self

    def __exit__(self, *exc):
        C.eval_demand, sk_engine.eval_demand = self.orig
        return False


def _tool_db(core, teids):
    dbm, ref, inv, unr = verify_sk_dag_nodes(core.export_minimal_dag(teids), **BUDGETS["tool_dag"])
    return {int(e): dbm[int(e)] for e in teids}, not (ref or inv or unr)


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
            members[f"e2/{arm}/P{int(period):02d}_{kind}.json"] = digest_obj(loads_strict(blob, kind))
        return _sink

    sinks = {a: sink_for(a) for a in arms}
    refreshed, frozen_raw, pin = [], {}, {}
    with EvalCounter() as ec:
        for p in range(1, periods + 1):
            stream.step_period()
            if p in cyc and len(stream.promoted_tool_eids) >= 4:
                eres = endo.update(stream, **_call_args(P, "PersistentEndoState.update"))
                refreshed.append(p)
                for a in arms:
                    ec.active = True
                    try:
                        theories[a].refresh(stream, endo, eres, p, audit_sink=sinks[a])
                    finally:
                        ec.active = False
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
    pin.update({
        "freeze_period": freeze,
        "new_edges": [[int(x), int(y), int(e)] for (x, y), e in sorted(stream.app_cache.items()) if e is not None],
        "new_rep": {str(k): v for k, v in endo.rep_tree.items()},
        "new_teids": teids,
        "max_pat_size": int(stream.cfg.endo_max_pat_size),
    })
    for a in arms:
        members[f"e2/{a}/final.json"] = digest_obj(theories[a].to_dict())
    dbm, dag_ok = _tool_db(stream, teids)
    return {"members": members, "frozen_raw": frozen_raw, "pin": pin, "refreshed": refreshed, "teids": teids,
            "dbm": dbm, "dag_ok": dag_ok, "discovered": len(stream.discovered), "eval_calls": ec.calls,
            "non_bytes": non_bytes[0], "cycles": {a: int(theories[a].ledger["cycles"]) for a in arms},
            "theory_wall": {a: theory_wall_of(theories[a]) for a in arms}}


def theory_wall_of(th):
    """PROTOCOL measurement_definitions.theory_wall_sec, measured by this verifier's own re-execution."""
    return round(float(th.ledger["refresh_wall_sec"]) - float(th.audit_ledger["audit_emit_wall_sec"]), 6)


AUDIT_MEMBER = re.compile(r"P\d{2}_(cycle|revision|snapshot|trace)\.json")


def audit_counts_of(A, prefix):
    """PROTOCOL measurement_definitions.audit_counts, from the archived audit members of one arm."""
    out = Counter()
    for n in A.order:
        m = AUDIT_MEMBER.fullmatch(n[len(prefix):]) if n.startswith(prefix) else None
        if m is None:
            continue
        out[m.group(1)] += 1
        out["bytes"] += len(A.raw[n])
        if m.group(1) == "trace":
            out["trace_records"] += len(A.data[n])
    return dict(out)


def law_shape(laws):
    """PROTOCOL measurement_definitions.law_shape_final."""
    if not laws:
        return {"n": 0, "mean_size": None, "nvars_hist": {}, "multivar_share": None}
    sizes = [tsize(l["lhs"]) + tsize(l["rhs"]) for l in laws]
    nv = Counter(len(pat_vars(l["lhs"]) | pat_vars(l["rhs"])) for l in laws)
    return {"n": len(laws), "mean_size": round(sum(sizes) / len(sizes), 6),
            "nvars_hist": {str(k): v for k, v in sorted(nv.items())},
            "multivar_share": round(sum(v for k, v in nv.items() if k >= 2) / len(laws), 6)}


FIVE = ("tested", "proved", "refuted", "invalid", "unresolved")


def verify_snapshots(rep, A, prefix, refreshed, ldb_fn, proof_cache, loc):
    """H1 'snapshot laws PROVED without primitive K/S', from each archived E3 snapshot and the same period's audits."""
    th, rv = dict.fromkeys(FIVE, 0), dict.fromkeys(FIVE, 0)
    prev_th, prev_rv = dict(th), dict(rv)
    outside = checked = violations = 0
    for p in refreshed:
        s = A.data.get(f"{prefix}P{p:02d}_snapshot.json")
        c = A.data.get(f"{prefix}P{p:02d}_cycle.json")
        r = A.data.get(f"{prefix}P{p:02d}_revision.json")
        ploc = f"{loc}/P{p:02d}/snapshot"
        if not rep.check("snapshot_and_cycle_present", s is not None and c is not None, ploc):
            continue
        for f in FIVE:
            th[f] += c["expansion"]["status_5key"][f]
            rv[f] += r["revision_5key"][f] if r is not None else 0
        rep.eq("snapshot_period", s["period"], p, ploc)
        rep.eq("snapshot_tool_eids_equal_cycle", s["tool_eids"], c["tool_eids"], ploc)
        t = [int(e) for e in c["tool_eids"]]
        aout = set(c["active_out_keys"])
        for lw in s["laws"]:
            k = ekey(lw["lhs"], lw["rhs"])
            ck = (k, len(t))
            if ck not in proof_cache:
                proof_cache[ck] = reprove_law(k, t, ldb_fn(t))
            ok, why = proof_cache[ck]
            good = rep.check("snapshot_law_status_proved_and_reproved", ok and lw.get("status") == VerifyStatus.PROVED.value,
                             f"{ploc}/{k}", [why, lw.get("status")], "PROVED")
            violations += int(not good)
            outside += int(k not in aout)
            checked += 1
        rep.eq("snapshot_carried_out_count_equals_active_out", s["carried_laws_out_count"], len(c["active_out_keys"]), ploc)
        rep.eq("snapshot_dormant_out_count_equals_dormant_out", s["dormant_laws_out_count"], len(c["dormant_out_keys"]), ploc)
        for key in ("status_5key_cum", "theory_5key_cum", "revision_5key_cum"):
            v = s[key]
            good = rep.eq("snapshot_5key_conserved:" + key, v["tested"], v["proved"] + v["refuted"] + v["invalid"] + v["unresolved"], ploc)
            violations += int(not good and key != "revision_5key_cum")
        rep.eq("snapshot_theory_5key_cum_equals_audits", s["theory_5key_cum"], th, ploc)
        rep.eq("snapshot_revision_5key_cum_equals_audits", s["revision_5key_cum"], rv, ploc)
        rep.eq("snapshot_theory_5key_delta_equals_audits", s["theory_5key_delta"], {f: th[f] - prev_th[f] for f in FIVE}, ploc)
        rep.eq("snapshot_revision_5key_delta_equals_audits", s["revision_5key_delta"], {f: rv[f] - prev_rv[f] for f in FIVE}, ploc)
        prev_th, prev_rv = dict(th), dict(rv)
    rep.check("snapshot_laws_within_active_out", outside == 0, loc, outside, 0)
    rep.check("snapshot_laws_checked_nonvacuous", checked > 0, loc, checked, ">0")
    return checked, violations


def reproduce_e3(P, seed, scale, arm):
    core = C.ProtoMindCore(make_core_config(P, seed, scale, arm, True))
    members, snaps, non_bytes = {}, [], [0]

    def _sink(kind, period, blob):
        if type(blob) is not bytes:
            non_bytes[0] += 1
            blob = bytes(blob)
        obj = loads_strict(blob, kind)
        members[f"e3/{arm}/P{int(period):02d}_{kind}.json"] = digest_obj(obj)
        if kind == "snapshot":
            snaps.append({"period": obj["period"], "laws": len(obj["laws"]), "carried_out": obj["carried_laws_out_count"],
                          "dormant_out": obj["dormant_laws_out_count"]})

    core.audit_sink = _sink
    core.run_all_periods()
    th = core.online_theory
    held = {ekey(l["lhs"], l["rhs"]) for l in th.active_red + th.active_bal + th.dormant_red + th.dormant_bal}
    members[f"e3/{arm}/final.json"] = digest_obj(th.to_dict())
    members[f"e3/{arm}/period_logs.json"] = digest_obj(core.period_logs)
    teids = [int(e) for e in core.promoted_tool_eids]
    dbm, dag_ok = _tool_db(core, teids)
    op = {"online_theory": th.operational_dict(), "online_law_hit_counts": core.online_law_hit_counts,
          "online_law_snapshot": core.online_law_snapshot}
    return {
        "members": members, "teids": teids, "dbm": dbm, "dag_ok": dag_ok,
        "refreshed": sorted(int(n.split("/P")[1][:2]) for n in members if n.endswith("_cycle.json")),
        "discovered": len(core.discovered), "online_law_hits": int(core.online_law_hits),
        "online_law_evals_saved": int(core.online_law_evals_saved),
        "hits_by_source": {str(k): int(v) for k, v in sorted(core.online_law_hits_by_source.items())},
        "op_bytes": len(canon(op).encode("utf-8")), "hit_count_keys": len(core.online_law_hit_counts),
        "hit_keys_outside": sum(1 for k in core.online_law_hit_counts if k not in held),
        "state_digest": core.state_digest(), "dangling": int(core.dangling_or_cyclic_errors),
        "overshoot": sum(1 for r in core.period_logs if int(r["exec_allocs_cum"]) > int(r["period_target_cap"])),
        "snapshots": snaps, "non_bytes": non_bytes[0], "cycles": int(th.ledger["cycles"]), "theory_wall": theory_wall_of(th),
    }


def ground_relations(edges, rep_tree, tool_eids, max_pat):
    """gk -> (pair, [supporting edges]) for ground (no variable) relations of raw app edges."""
    mp, pr = {}, {}
    for fi, ai, eid in edges:
        rf, ra, re_ = rep_tree.get(int(fi)), rep_tree.get(int(ai)), rep_tree.get(int(eid))
        if rf is None or ra is None or re_ is None:
            continue
        lt = [rf, ra]
        if lt == re_ or tsize(lt) > max_pat or tsize(re_) > max_pat:
            continue
        ori = C._orient_law(lt, re_)
        if ori is None or ori[2] != 0:
            continue
        ol, orr = ori[0], ori[1]
        if pat_has_primitive_ks(ol, tool_eids) or pat_has_primitive_ks(orr, tool_eids):
            continue
        gk = ekey(ol, orr)
        mp.setdefault(gk, []).append((int(fi), int(ai), int(eid)))
        pr.setdefault(gk, (ol, orr))
    return mp, pr


def verify_prospective(rep, P, A, seed, scale, arms, freeze_cycle_teids, ldb_all):
    """Rebuild the evaluation set from raw edges and re-evaluate every frozen theory."""
    loc = f"seed={seed}/e2/prospective"
    pin = A.data.get("e2/prospective_inputs.json")
    if not rep.check("prospective_inputs_present", pin is not None, loc):
        return None
    periods, allocs, refresh, freeze, cyc = schedule_of(P, scale)
    max_pat = int(P["core_config_fixed"]["endo_max_pat_size"])
    rep.eq("prospective_freeze_period", pin["freeze_period"], freeze, loc)
    rep.eq("prospective_max_pat_size", pin["max_pat_size"], max_pat, loc)
    new_edges = {(int(a), int(b), int(c)) for a, b, c in pin["new_edges"]}
    old_edges = {(int(a), int(b), int(c)) for a, b, c in pin["old_edges"]}
    new_rep = {int(k): v for k, v in pin["new_rep"].items()}
    old_rep = {int(k): v for k, v in pin["old_rep"].items()}
    rep.check("old_edges_subset_of_new_edges", old_edges <= new_edges, loc)
    new_teids = [int(e) for e in pin["new_teids"]]
    rep.check("freeze_teids_prefix_of_final", new_teids[:len(freeze_cycle_teids)] == freeze_cycle_teids, loc)
    m16, _ = ground_relations(sorted(old_edges), old_rep, freeze_cycle_teids, max_pat)
    m20, p20 = ground_relations(sorted(new_edges), new_rep, new_teids, max_pat)
    aen, mix, old = {}, {}, {}
    for gk, el in sorted(m20.items()):
        if gk in m16:
            continue
        uniq = sorted(set(el))
        in_o = [e for e in uniq if e in old_edges]
        if not in_o:
            aen[gk] = uniq
        elif len(in_o) == len(uniq):
            old[gk] = uniq
        else:
            mix[gk] = uniq
    ek = list(pin["eval_keys"])
    rep.nonempty("evaluation_set_nonempty", ek, loc)
    rep.eq("evaluation_set_equals_rebuilt_all_edges_new", ek, sorted(aen), loc)
    rep.check("evaluation_keys_sorted_unique", ek == sorted(set(ek)), loc)
    core_gk = set(pin["core_ground_keys_at_freeze"])
    rep.nonempty("core_ground_keys_at_freeze_nonempty", core_gk, loc)
    key_leak = sum(1 for k in ek if k in core_gk)
    unsupported = sum(1 for k in ek if k not in m20)
    rep.check("evaluation_keys_supported_by_raw_edges", unsupported == 0, loc, unsupported, 0)
    ev_pairs = {k: p20[k] for k in ek if k in p20}
    out = {"n_eval": len(ek), "all_edges_new": len(aen), "mixed_edges": len(mix), "old_edges_only": len(old),
           "key_leakage": key_leak, "core_ground_keys_at_freeze": len(core_gk),
           "core_ground_keys_in_evaluator_old_map": sum(1 for k in core_gk if k in m16), "keys": ek}
    # independent re-proof sample
    if ek:
        ns = min(int(P["e2"]["evaluation"]["reproof_sample_size"]), len(ek))
        ldb_n = ldb_all(new_teids)
        idx = sorted(random.Random(int(seed) + int(P["e2"]["evaluation"]["reproof_sample_seed_offset"])).sample(range(len(ek)), ns))
        rep.eq("reproof_sample_indices_equal_registered_draw", pin["reproof_sample_indices"], idx, loc)
        bad = 0
        for i in idx:
            l, r = ev_pairs[ek[i]]
            s, _ = verify_open_equiv_db(l, r, ldb_n, **BUDGETS["prospective_reproof"])
            if s != VerifyStatus.PROVED:
                s, _ = verify_open_equiv_db(l, r, ldb_n, **BUDGETS["tool_dag"])
            bad += int(s != VerifyStatus.PROVED)
        out["reproof_sampled"], out["reproof_failures"] = ns, bad
        # PROTOCOL e2.evaluation.full_set_reproof_rule (verifier-only)
        escalated, falsified, unresolved = 0, 0, []
        for k in ek:
            l, r = ev_pairs[k]
            s, _ = verify_open_equiv_db(l, r, ldb_n, **BUDGETS["prospective_reproof"])
            if s != VerifyStatus.PROVED:
                escalated += 1
                s, _ = verify_open_equiv_db(l, r, ldb_n, **BUDGETS["tool_dag"])
            if s in (VerifyStatus.REFUTED, VerifyStatus.INVALID_EVIDENCE):
                falsified += 1
                rep.check("evaluation_relation_not_refuted_or_invalid", False, f"{loc}/{k}", s.value, "PROVED or UNRESOLVED")
            elif s != VerifyStatus.PROVED:
                unresolved.append(k)
        out["full_set_reproof"] = {"relations": len(ek), "budget_escalations": escalated, "refuted_or_invalid": falsified,
                                   "unresolved_within_budget": unresolved}
        rep.check("evaluation_set_has_no_refuted_or_invalid_relation", falsified == 0, loc, falsified, 0)
    acc = {k: P["core_config_fixed"][v] for k, v in (
        ("rw_steps", "online_revision_rw_steps"), ("max_nodes", "online_revision_phase2_max_nodes"),
        ("max_term_size", "online_revision_phase2_max_term_size"), ("short_steps", "online_revision_phase2_short_steps"))}
    out["arms"] = {}
    for arm in arms:
        fz = A.data.get(f"e2/{arm}/frozen_P{freeze:02d}.json")
        pr = A.data.get(f"e2/{arm}/prospective.json")
        aloc = f"{loc}/{arm}"
        if not rep.check("frozen_and_prospective_present", fz is not None and pr is not None, aloc):
            continue
        red, bal = fz["active_red"], fz["active_bal"]
        rkeys = sorted(ekey(l["lhs"], l["rhs"]) for l in red)
        akeys = sorted(ekey(l["lhs"], l["rhs"]) for l in red + bal)
        gate_a = C.AccessibilityGate(red, bal, base_keys=(), dormant_keys=(), **acc)
        gate_j = C.AccessibilityGate(red, [], base_keys=(), dormant_keys=(), **acc)
        cls_a, cls_j = {}, {}
        for k in ek:
            l, r = ev_pairs[k]
            cls_a[k] = gate_a.classify(l, r, with_witness=False)[0]
            cj = gate_j.classify(l, r, with_witness=False)[0]
            cls_j[k] = cj
        a_set = {k for k, c in cls_a.items() if c in ("MEMBER", "J", "EQ", "S", "L")}
        j_set = {k for k, c in cls_j.items() if c in ("MEMBER", "J")}
        rep.eq("prospective_n_eval", pr["n_eval"], len(ek), aloc)
        rep.eq("prospective_acc_count", pr["acc_count"], len(a_set), aloc)
        rep.eq("prospective_join_r_count", pr["join_r_count"], len(j_set), aloc)
        rep.eq("prospective_acc_by_class", pr["acc_by_class"], dict(Counter(cls_a.values())), aloc)
        rep.eq("prospective_acc_explained_keys", sorted(x["key"] for x in pr["acc_explained"]), sorted(a_set), aloc)
        rep.eq("prospective_join_r_explained_keys", sorted(x["key"] for x in pr["join_r_explained"]), sorted(j_set), aloc)
        rep.eq("prospective_acc_rate", pr["acc_rate"], round(len(a_set) / len(ek), 8) if ek else 0.0, aloc)
        rep.eq("prospective_join_r_rate", pr["join_r_rate"], round(len(j_set) / len(ek), 8) if ek else 0.0, aloc)
        pc = {}
        wfail = 0
        for lst, keys, name, allowed in ((pr["acc_explained"], akeys, "acc", ("MEMBER", "J", "EQ", "S", "L")),
                                         (pr["join_r_explained"], rkeys, "join_r", ("MEMBER", "J"))):
            for x in lst:
                l, r = ev_pairs.get(x["key"], (None, None))
                ok = l is not None and x["class"] in allowed and x["class"] == (cls_a if name == "acc" else cls_j)[x["key"]]
                if ok:
                    ok, why = replay_gate_witness(l, r, x["class"], x["witness"], keys, [], acc, pc)
                else:
                    why = "class_or_key_mismatch"
                if not ok:
                    wfail += 1
                    rep.check(f"prospective_{name}_witness_replay", False, f"{aloc}/{x['key']}", why, "ok")
                else:
                    rep.check(f"prospective_{name}_witness_replay", True, aloc)
        out["arms"][arm] = {"acc_count": len(a_set), "join_r_count": len(j_set), "acc_by_class": dict(Counter(cls_a.values())),
                            "witness_failures": wfail,
                            "acc_rate": round(len(a_set) / len(ek), 8) if ek else 0.0,
                            "join_r_rate": round(len(j_set) / len(ek), 8) if ek else 0.0,
                            "acc_frac": [len(a_set), len(ek)], "join_frac": [len(j_set), len(ek)]}
    return out


TRACE_MEMBER = re.compile(r"e3/(\w+)/P(\d\d)_trace\.json")


def coverage_violations(A, prefix, refreshed, has_rev, with_snapshot):
    """(audit, snapshot) violations: periods whose refresh did not leave exactly one cycle audit (and one revision audit
    in revision arms) and exactly one snapshot (E3)."""
    names = Counter(n for n in A.order)
    audit = snap = 0
    for p in refreshed:
        audit += int(names[f"{prefix}P{p:02d}_cycle.json"] != 1)
        if has_rev:
            audit += int(names[f"{prefix}P{p:02d}_revision.json"] != 1)
        if with_snapshot:
            snap += int(names[f"{prefix}P{p:02d}_snapshot.json"] != 1)
    return audit, snap


def compare_members(rep, A, members, expected_archive_names, loc):
    for n, dg in sorted(members.items()):
        rep.check("reproduced_member_equals_archive", n in A.data and digest_obj(A.data[n]) == dg, f"{loc}/{n}",
                  None if n in A.data else "absent", "equal after removing wall-clock fields")
    rep.eq("reproduced_members_equal_archived_set", sorted(members), sorted(expected_archive_names), loc)


def frozen_law_objects(rep, fz, teids, loc):
    for lst, red in (("active_red", True), ("dormant_red", True), ("active_bal", False), ("dormant_bal", False)):
        for lw in fz[lst]:
            k = ekey(lw["lhs"], lw["rhs"])
            good = lw["status"] == "PROVED" and (tsize(lw["lhs"]) > tsize(lw["rhs"]) if red else tsize(lw["lhs"]) == tsize(lw["rhs"])) \
                and not pat_has_primitive_ks(lw["lhs"], teids) and not pat_has_primitive_ks(lw["rhs"], teids)
            rep.check("frozen_law_object_proved_well_formed", good, f"{loc}/{k}")


def verify_e2(rep, P, S, rdir, seed, scale, timing):
    """One E2 seed: coverage, deterministic re-execution, member comparison, per-arm recomputation, prospective evaluation."""
    zp = Path(rdir) / f"seed_{seed}.zip"
    loc = f"seed={seed}"
    if not rep.check("seed_zip_present", zp.exists(), loc, str(zp)):
        return None
    A = Arch(zp)
    rep.check("seed_zip_strict_json_and_integrity", not A.errors, loc, A.errors[:3], [])
    periods, allocs, refresh, freeze, cyc = schedule_of(P, scale)
    e2_arms, e3_arms = P["e2"]["arms"], P["e3"]["arms"]
    fixed = {"seed_result.json", "e2/prospective_inputs.json"}
    for arm in e2_arms:
        mode, _ = arm_flags(P, arm)
        for p in cyc:
            fixed.add(f"e2/{arm}/P{p:02d}_cycle.json")
            if mode in REVISION_MODES:
                fixed.add(f"e2/{arm}/P{p:02d}_revision.json")
        fixed |= {f"e2/{arm}/frozen_P{freeze:02d}.json", f"e2/{arm}/prospective.json", f"e2/{arm}/final.json"}
    for arm in e3_arms:
        mode, _ = arm_flags(P, arm)
        for p in cyc:
            fixed.add(f"e3/{arm}/P{p:02d}_cycle.json")
            fixed.add(f"e3/{arm}/P{p:02d}_snapshot.json")
            if mode in REVISION_MODES:
                fixed.add(f"e3/{arm}/P{p:02d}_revision.json")
        fixed |= {f"e3/{arm}/final.json", f"e3/{arm}/period_logs.json"}
    have = set(A.order)
    rep.eq("seed_members_missing", sorted(fixed - have), [], loc)
    rep.eq("seed_members_unexpected", sorted(n for n in have - fixed if not (TRACE_MEMBER.fullmatch(n) and TRACE_MEMBER.fullmatch(n).group(1) in e3_arms)), [], loc)
    if fixed - have:
        return None
    sr = A.data["seed_result.json"]
    sidx = [x for x in S["seeds"] if x["seed"] == seed]
    rep.eq("summary_has_seed_once", len(sidx), 1, loc)
    if sidx:
        rep.check("summary_seed_entry_equals_archived_seed_result", canon(sidx[0]) == canon(sr), loc)
    for arm in e2_arms:
        fi = A.index[f"e2/{arm}/frozen_P{freeze:02d}.json"]
        later = [A.index[n] for n in A.order if re.match(r"e[23]/", n) and (
            (re.search(r"/P(\d\d)_", n) and int(re.search(r"/P(\d\d)_", n).group(1)) > freeze)
            or n.endswith(("prospective.json", "final.json", "prospective_inputs.json", "period_logs.json")))]
        rep.check("frozen_written_before_any_later_member", later and all(fi < j for j in later), f"{loc}/{arm}",
                  fi, min(later) if later else None)
        rep.check("frozen_after_its_freeze_cycle_audit", A.index[f"e2/{arm}/P{freeze:02d}_cycle.json"] < fi, f"{loc}/{arm}")
    # ---- deterministic re-execution of the registered configuration
    t0 = time.time()
    R = reproduce_e2(P, seed, scale)
    timing[f"reproduce_e2_{seed}"] = round(time.time() - t0, 2)
    rep.eq("reproduced_refresh_periods", R["refreshed"], list(cyc), loc)
    rep.check("tool_dag_proved_cleanly", R["dag_ok"], loc)
    rep.eq("reproduced_non_bytes_blobs", R["non_bytes"], 0, loc)
    rep.eq("reproduced_refresh_counts_per_arm", R["cycles"], {a: len(cyc) for a in e2_arms}, loc)
    arch_names = [n for n in A.order if n.startswith("e2/") and re.search(r"/(P\d\d_(cycle|revision)|final)\.json$", n)]
    compare_members(rep, A, R["members"], arch_names, loc)
    for arm in e2_arms:
        rep.check("frozen_bytes_equal_reproduction", A.raw[f"e2/{arm}/frozen_P{freeze:02d}.json"] == R["frozen_raw"][arm], f"{loc}/{arm}")
    pin = A.data["e2/prospective_inputs.json"]
    for k in ("freeze_period", "max_pat_size", "new_teids", "old_teids", "new_rep", "old_rep"):
        rep.eq("prospective_input_equals_reproduction:" + k, pin[k], R["pin"][k], loc)
    for k in ("old_edges", "new_edges"):
        rep.eq("prospective_input_equals_reproduction:" + k, sorted(map(list, pin[k])), sorted(map(list, R["pin"][k])), loc)
    rep.eq("prospective_input_equals_reproduction:core_ground_keys_at_freeze", sorted(pin["core_ground_keys_at_freeze"]), R["pin"]["core_ground_keys_at_freeze"], loc)
    rep.eq("stream_discovered_unique", R["discovered"], sr["e2"]["stream_discovered_unique"], loc)
    rep.eq("e2_theory_eval_demand_calls_in_refresh", R["eval_calls"], sr["e2"]["theory_eval_demand_calls"], loc)
    dbm = R["dbm"]
    ldb_fn = lambda t: [dbm[int(e)] for e in t]  # noqa: E731
    rep.eq("e2_periods", sr["e2"]["periods"], periods, loc)
    rep.eq("e2_freeze_period", sr["e2"]["freeze_period"], freeze, loc)
    rep.eq("e2_seed", sr["e2"]["seed"], seed, loc)
    # runner refresh log vs the shared base laws of the archived audits
    c0 = A.data[f"e2/RAW/P{cyc[0]:02d}_cycle.json"]
    rl = []
    for p in cyc:
        c = A.data[f"e2/RAW/P{p:02d}_cycle.json"]
        bk = [parse_key(k) for k in c["base_keys"]]
        rl.append({"period": p, "n_tools": len(c["tool_eids"]), "base_reducing": sum(1 for l, r in bk if tsize(l) > tsize(r)),
                   "base_balanced": sum(1 for l, r in bk if tsize(l) == tsize(r))})
    rep.eq("runner_vs_recomputed:refresh_log", sr["e2"]["refresh_log"], rl, loc)
    # ---- E2 arms
    sres = {"e2": {}}
    cmp_keys = ("final_inventory", "final_active", "final_dormant", "final_op_bytes", "peak_revision_input", "peak_active", "theory_vops")
    proof_cache = {}
    for arm in e2_arms:
        mode, fl = arm_flags(P, arm)
        res = analyze_arm(rep, P, A, f"e2/{arm}/", seed, "e2", arm, mode, fl, cyc, ldb_fn, proof_cache, audit_ledger=sr["e2"]["arms"][arm]["audit_ledger"])
        sres["e2"][arm] = res
        ra = sr["e2"]["arms"][arm]
        aloc = f"{loc}/e2/{arm}"
        for k in cmp_keys:
            rep.eq("runner_vs_recomputed:" + k, res.get(k), ra[k], aloc)
        for k in ("new_materialised", "rematerialised_base", "rematerialised_derived", "rematerialised_total",
                  "same_cycle_removed_new", "witness_intact", "witness_broken", "witness_unrecorded", "per_cycle"):
            rep.eq("runner_vs_recomputed:churn." + k, res["churn"][k], ra["churn"][k], aloc)
        rep.eq("runner_vs_recomputed:phase2", res["phase2"] if mode in REVISION_MODES else {}, ra["phase2"], aloc)
        rep.near("runner_vs_recomputed:theory_wall_sec", res["theory_wall_sec"], ra["theory_wall_sec"], aloc, 1e-9)
        rep.check("wall_theory_vs_ledger_consistent", ra["ledger"] == res["ledger"], aloc)
        rep.eq("audit_counts_structural", [ra["audit_counts"].get("cycle"), ra["audit_counts"].get("revision", 0)],
               [len(cyc), len(cyc) if mode in REVISION_MODES else 0], aloc)
        rep.eq("runner_vs_recomputed:audit_counts", audit_counts_of(A, f"e2/{arm}/"), ra["audit_counts"], aloc)
        fin = A.data[f"e2/{arm}/final.json"]
        rep.eq("runner_vs_recomputed:law_shape_final", law_shape(fin["active_red"] + fin["active_bal"]), ra["law_shape_final"], aloc)
        res["reproduced_theory_wall_sec"] = R["theory_wall"][arm]
        cov, _ = coverage_violations(A, f"e2/{arm}/", R["refreshed"], mode in REVISION_MODES, False)
        res["audit_coverage_violations"] = cov
        ig = ra["integrity"]
        need = integrity_keys(mode, fl, False)
        rep.check("integrity_fields_exact", sorted(ig) == sorted(need), aloc, sorted(ig), sorted(need))
        for rk, mine in (("accounting_boundary_found", res["accounting_found"]), ("accounting_boundary_missing", res["accounting_missing"]),
                         ("base_gate_decisions", res["base_gate_decisions"]), ("base_gate_witnesses", res["gate_witnesses"]["base"]),
                         ("expansion_gate_witnesses", res["gate_witnesses"]["expansion"]),
                         ("deleted_keys_in_operational", res["deleted_in_operational"]),
                         ("operational_law_violations", res["law_violations"]), ("audit_coverage_violations", cov),
                         ("revision_cycles", res["revision"]["cycles"]),
                         ("revision_witness_failures", res["revision"]["failures"]),
                         ("revision_final_state_mismatch", res["revision"]["final_state_mismatch"]),
                         ("revision_modified_reproof_failures", res["revision"]["mod_dag_fail"]),
                         ("revision_bad_epistemic", res["label_violations"])):
            if rk in need:
                rep.eq("runner_vs_recomputed:integrity." + rk, mine, ig.get(rk), aloc)
        mods = set()
        if mode in REVISION_MODES:
            for p in cyc:
                for ev in A.data[f"e2/{arm}/P{p:02d}_revision.json"]["decision_log"]:
                    if ev["action"].startswith("MODIFY_"):
                        mods.add((ev["action"], canon([[ev["orig_lhs"], ev["orig_rhs"]], [ev["new_lhs"], ev["new_rhs"]]])))
        for ex in ra["modification_examples"]:
            rep.check("modification_example_in_decision_log", (ex["action"], canon([ex["orig"], ex["new"]])) in mods, aloc, ex["action"], "present")
        sres["e2"][arm]["_ra"] = ra
    for p_i, p in enumerate(cyc):
        for arm in e2_arms:
            rep.eq("e2_arms_receive_identical_base_laws", sres["e2"][arm]["base_sets"][p_i], sres["e2"]["RAW"]["base_sets"][p_i], f"{loc}/{arm}/P{p:02d}")
            rep.eq("e2_arms_receive_identical_tool_prefix", A.data[f"e2/{arm}/P{p:02d}_cycle.json"]["tool_eids"], A.data[f"e2/RAW/P{p:02d}_cycle.json"]["tool_eids"], f"{loc}/{arm}/P{p:02d}")
    for arm in e2_arms:
        sres["e2"][arm].pop("base_sets", None)
        fz = A.data[f"e2/{arm}/frozen_P{freeze:02d}.json"]
        cf = A.data[f"e2/{arm}/P{freeze:02d}_cycle.json"]
        aloc = f"{loc}/e2/{arm}/frozen"
        rep.eq("frozen_active_keys_equal_freeze_cycle", sorted(ekey(l["lhs"], l["rhs"]) for l in fz["active_red"] + fz["active_bal"]), cf["active_out_keys"], aloc)
        rep.eq("frozen_dormant_keys_equal_freeze_cycle", sorted(ekey(l["lhs"], l["rhs"]) for l in fz["dormant_red"] + fz["dormant_bal"]), cf["dormant_out_keys"], aloc)
        rep.eq("frozen_teids_equal_freeze_cycle", fz["teids"], cf["tool_eids"], aloc)
        rep.eq("frozen_processed_equal_freeze_cycle", fz["processed_keys"], cf["processed_keys_out"], aloc)
        rep.eq("frozen_examined_equal_freeze_cycle", fz["examined_keys"], cf["examined_keys_out"], aloc)
        frozen_law_objects(rep, fz, fz["teids"], aloc)
        fraw = A.raw[f"e2/{arm}/frozen_P{freeze:02d}.json"]
        rep.eq("runner_vs_recomputed:frozen_sha256", sha_b(fraw), sres["e2"][arm]["_ra"]["frozen_sha256"], aloc)
        rep.eq("runner_vs_recomputed:frozen_op_bytes", len(canon(fz).encode("utf-8")), sr["e2"]["arms"][arm]["cycles"][cyc.index(freeze)]["op_bytes"], aloc)
        rep.eq("runner_vs_recomputed:frozen_active", len(fz["active_red"]) + len(fz["active_bal"]), sres["e2"][arm]["_ra"]["frozen_active"], aloc)
        rep.check("frozen_serialisation_is_canonical", canon(fz).encode("utf-8") == fraw, aloc)
        ra = sres["e2"][arm]["_ra"]
        for i, p in enumerate(cyc):
            row = ra["cycles"][i]
            mine = sres["e2"][arm]["per_cycle"][i]
            rloc = f"{loc}/e2/{arm}/P{p:02d}"
            rep.eq("runner_cycle_row:period", row["period"], p, rloc)
            for k in ("revision_input", "active", "dormant", "theory_vops_cum", "base_gate_not_materialised", "gate_not_materialised"):
                rep.eq("runner_cycle_row:" + k, row[k], mine[k], rloc)
            c = A.data[f"e2/{arm}/P{p:02d}_cycle.json"]
            md = row["metadata_counts"]
            rep.eq("runner_cycle_row:processed_keys", md["processed_keys"], len(c["processed_keys_out"]), rloc)
            rep.eq("runner_cycle_row:examined_keys", md["examined_keys"], len(c["examined_keys_out"]), rloc)
        wc = [r["theory_wall_cum"] for r in ra["cycles"]]
        rep.check("theory_wall_cum_monotone_and_final", all(a <= b for a, b in zip(wc, wc[1:])) and abs(wc[-1] - ra["theory_wall_sec"]) < 1e-5, f"{loc}/e2/{arm}")
    pros = verify_prospective(rep, P, A, seed, scale, e2_arms, A.data[f"e2/RAW/P{freeze:02d}_cycle.json"]["tool_eids"], ldb_fn)
    if pros is not None:
        ev = sr["e2"]["eval_set"]
        rep.eq("runner_vs_recomputed:eval_set.fields", sorted(ev), sorted(E2_EVAL_SET_KEYS), loc)
        for k in E2_EVAL_SET_KEYS:
            rep.eq("runner_vs_recomputed:eval_set." + k, pros.get(k), ev.get(k), loc)
        for arm, o in pros["arms"].items():
            ra = sr["e2"]["arms"][arm]["prospective"]
            rep.eq("runner_vs_recomputed:prospective", [o["acc_count"], o["join_r_count"], o["acc_rate"], o["join_r_rate"], o["acc_by_class"]],
                   [ra["acc_count"], ra["join_r_count"], ra["acc_rate"], ra["join_r_rate"], ra["acc_by_class"]], f"{loc}/e2/{arm}")
    sres["pros"] = pros
    sres["eval_calls_e2"] = R["eval_calls"]
    sres["seed_result"] = {"seed": seed}
    return sres


def integrity_keys(mode, flags, e3):
    """Integrity fields the runner records per arm (registered by arm kind)."""
    ks = {"accounting_boundary_found", "accounting_boundary_missing", "audit_coverage_violations", "operational_law_violations"}
    if mode in REVISION_MODES:
        ks |= {"deleted_keys_in_operational", "revision_bad_epistemic", "revision_cycles", "revision_final_state_mismatch",
               "revision_modified_reproof_failures", "revision_witness_failures"}
    if mode == "coherent" and flags[0]:
        ks |= {"base_gate_decisions", "base_gate_witnesses", "expansion_gate_witnesses"}
    if e3:
        ks |= {"budget_overshoot", "dangling_or_cyclic_errors", "hit_count_keys_outside_theory", "snapshot_coverage_violations"}
    return sorted(ks)


E2_INTEGRITY_KEYS = ("accounting_boundary_found", "accounting_boundary_missing", "audit_coverage_violations", "base_gate_decisions",
                     "base_gate_witnesses", "deleted_keys_in_operational", "expansion_gate_witnesses", "operational_law_violations",
                     "revision_bad_epistemic", "revision_cycles", "revision_final_state_mismatch", "revision_modified_reproof_failures",
                     "revision_witness_failures")
E2_EVAL_SET_KEYS = ("all_edges_new", "core_ground_keys_at_freeze", "core_ground_keys_in_evaluator_old_map", "key_leakage",
                    "mixed_edges", "old_edges_only", "reproof_failures", "reproof_sampled")


def verify_e3(rep, P, S, rdir, seed, scale, arm, timing):
    """One closed-loop E3 arm: deterministic re-execution, member comparison, recomputation, re-proof against the arm's own tool DAG."""
    zp = Path(rdir) / f"seed_{seed}.zip"
    loc = f"seed={seed}/e3/{arm}"
    if not rep.check("seed_zip_present", zp.exists(), loc, str(zp)):
        return None
    A = Arch(zp)
    periods, allocs, refresh, freeze, cyc = schedule_of(P, scale)
    mode, fl = arm_flags(P, arm)
    sr = A.data["seed_result.json"]
    ra = sr["e3"]["arms"][arm]
    t0 = time.time()
    R = reproduce_e3(P, seed, scale, arm)
    timing[f"reproduce_e3_{seed}_{arm}"] = round(time.time() - t0, 2)
    rep.eq("reproduced_refresh_periods", R["refreshed"], list(cyc), loc)
    rep.check("tool_dag_proved_cleanly", R["dag_ok"], loc)
    rep.eq("reproduced_non_bytes_blobs", R["non_bytes"], 0, loc)
    arch_names = [n for n in A.order if n.startswith(f"e3/{arm}/")]
    compare_members(rep, A, R["members"], arch_names, loc)
    rep.eq("reproduced_trace_members_equal_archive", sorted(n for n in R["members"] if n.endswith("_trace.json")),
           sorted(n for n in A.order if n.startswith(f"e3/{arm}/") and n.endswith("_trace.json")), loc)
    dbm = R["dbm"]
    ldb_fn = lambda t: [dbm[int(e)] for e in t]  # noqa: E731
    pc = {}
    res = analyze_arm(rep, P, A, f"e3/{arm}/", seed, "e3", arm, mode, fl, cyc, ldb_fn, pc, audit_ledger=ra["audit_ledger"])
    res["snapshot_laws_checked"], res["snapshot_violations"] = verify_snapshots(rep, A, f"e3/{arm}/", R["refreshed"], ldb_fn, pc, loc)
    fin = A.data[f"e3/{arm}/final.json"]
    rep.eq("runner_vs_recomputed:law_shape_final", law_shape(fin["active_red"] + fin["active_bal"]), ra["law_shape_final"], loc)
    rep.eq("runner_vs_recomputed:audit_counts", audit_counts_of(A, f"e3/{arm}/"), ra["audit_counts"], loc)
    res["reproduced_theory_wall_sec"] = R["theory_wall"]
    for k in ("final_inventory", "final_active", "final_dormant", "peak_revision_input", "peak_active", "theory_vops"):
        rep.eq("runner_vs_recomputed:" + k, res.get(k), ra[k], loc)
    rep.eq("runner_vs_recomputed:final_op_bytes", R["op_bytes"], ra["final_op_bytes"], loc)
    for k in ("new_materialised", "rematerialised_base", "rematerialised_derived", "rematerialised_total", "same_cycle_removed_new",
              "witness_intact", "witness_broken", "witness_unrecorded", "per_cycle"):
        rep.eq("runner_vs_recomputed:churn." + k, res["churn"][k], ra["churn"][k], loc)
    rep.eq("runner_vs_recomputed:phase2", res["phase2"] if mode in REVISION_MODES else {}, ra["phase2"], loc)
    rep.near("runner_vs_recomputed:theory_wall_sec", res["theory_wall_sec"], ra["theory_wall_sec"], loc, 1e-9)
    rep.check("wall_theory_vs_ledger_consistent", ra["ledger"] == res["ledger"], loc)
    pl = A.data[f"e3/{arm}/period_logs.json"]
    rep.eq("period_logs_length", len(pl), periods, loc)
    rep.eq("period_logs_periods", [x["period"] for x in pl], list(range(1, periods + 1)), loc)
    rep.eq("runner_vs_recomputed:discovered_unique", R["discovered"], ra["discovered_unique"], loc)
    rep.eq("runner_vs_recomputed:online_law_hits", R["online_law_hits"], ra["online_law_hits"], loc)
    rep.eq("runner_vs_recomputed:online_law_evals_saved", R["online_law_evals_saved"], ra["online_law_evals_saved"], loc)
    rep.eq("runner_vs_recomputed:online_law_hits_by_source", R["hits_by_source"], ra["online_law_hits_by_source"], loc)
    rep.eq("runner_vs_recomputed:online_law_hit_count_keys", R["hit_count_keys"], ra["online_law_hit_count_keys"], loc)
    rep.eq("runner_vs_recomputed:state_digest", R["state_digest"], ra["state_digest"], loc)
    rep.eq("runner_vs_recomputed:snapshots", R["snapshots"], ra["snapshots"], loc)
    rep.eq("e3_discovered_equals_final_period_log", int(pl[-1]["discovered_unique_cum"]), R["discovered"], loc)
    ig = ra["integrity"]
    acov, scov = coverage_violations(A, f"e3/{arm}/", R["refreshed"], mode in REVISION_MODES, True)
    res["audit_coverage_violations"] = acov
    need = integrity_keys(mode, fl, True)
    rep.check("integrity_fields_exact", sorted(ig) == sorted(need), loc, sorted(ig), sorted(need))
    for rk, mine in (("accounting_boundary_found", res["accounting_found"]), ("accounting_boundary_missing", res["accounting_missing"]),
                     ("base_gate_decisions", res["base_gate_decisions"]), ("base_gate_witnesses", res["gate_witnesses"]["base"]),
                     ("expansion_gate_witnesses", res["gate_witnesses"]["expansion"]),
                     ("deleted_keys_in_operational", res["deleted_in_operational"]),
                     ("operational_law_violations", res["law_violations"]), ("audit_coverage_violations", acov),
                     ("snapshot_coverage_violations", scov), ("budget_overshoot", R["overshoot"]),
                     ("dangling_or_cyclic_errors", R["dangling"]), ("revision_cycles", res["revision"]["cycles"]),
                     ("revision_witness_failures", res["revision"]["failures"]),
                     ("revision_final_state_mismatch", res["revision"]["final_state_mismatch"]),
                     ("revision_modified_reproof_failures", res["revision"]["mod_dag_fail"]),
                     ("revision_bad_epistemic", res["label_violations"]),
                     ("hit_count_keys_outside_theory", R["hit_keys_outside"] if mode == "coherent" else 0)):
        if rk in need:
            rep.eq("runner_vs_recomputed:integrity." + rk, mine, ig.get(rk), loc)
    res.update({"discovered_unique": R["discovered"], "online_law_hits": R["online_law_hits"], "budget_overshoot": R["overshoot"],
                "dangling": R["dangling"], "hit_keys_outside": R["hit_keys_outside"] if mode == "coherent" else 0,
                "hit_keys_outside_by_design_non_coherent": 0 if mode == "coherent" else R["hit_keys_outside"],
                "snapshot_coverage_violations": scov})
    res.pop("base_sets", None)
    return res


E3_INTEGRITY_KEYS = ("accounting_boundary_found", "accounting_boundary_missing", "audit_coverage_violations", "base_gate_decisions",
                     "base_gate_witnesses", "budget_overshoot", "dangling_or_cyclic_errors", "deleted_keys_in_operational",
                     "expansion_gate_witnesses", "operational_law_violations", "revision_bad_epistemic", "revision_cycles",
                     "revision_final_state_mismatch", "revision_modified_reproof_failures", "revision_witness_failures",
                     "snapshot_coverage_violations")


# ----------------------------------------------------------------------------------------------
# E1: scoped knowledge, live probes
# ----------------------------------------------------------------------------------------------
def V3(p1, p2, ldb):
    s, _ = verify_open_equiv_db(p1, p2, ldb, **BUDGETS["scoped_certificate"])
    return s


def verify_scoped(rep, sk, ldb, tool_eids, live, loc):
    """Own recomputation of every scoped-knowledge record (bounded domains, image-guarded laws, Horn certificates)."""
    n_tools = len(tool_eids)
    rep.eq("scoped_tool_eids_equal_run", sk["tool_eids"], tool_eids, loc)
    rep.eq("scoped_counts_bounded", sk["bounded_domain_count"], len(sk["bounded_domain"]), loc)
    rep.eq("scoped_counts_conditional_horn", sk["conditional_horn_count"], len(sk["conditional_horn"]), loc)
    rep.eq("scoped_counts_image_guarded", sk["image_guarded_universal_count"], len(sk["image_guarded_universal"]), loc)
    st5 = sk["status_5key"]
    rep.eq("scoped_5key_conserved", st5["tested"], st5["proved"] + st5["refuted"] + st5["invalid"] + st5["unresolved"], loc)
    if live is not None:
        for k in ("bounded_domain", "conditional_horn", "image_guarded_universal"):
            rep.check("scoped_archive_equals_core_discovery:" + k, canon(live[k]) == canon(sk[k]), loc)
        rep.eq("scoped_archive_5key_equals_core_discovery", st5, live["status_5key"], loc)
    for k in ("bounded_domain", "conditional_horn", "image_guarded_universal"):
        rep.nonempty("scoped_nonempty:" + k, sk[k], loc)
    # tool equivalence classes (own): tools f,g equivalent iff PROVED
    cls_cache = {}

    def same_tool(f, g):
        if f == g:
            return True
        key = (min(f, g), max(f, g))
        if key not in cls_cache:
            cls_cache[key] = V3(f, g, ldb) == VerifyStatus.PROVED
        return cls_cache[key]

    def distinct(ds):
        reps = []
        for f in ds:
            if not any(same_tool(f, r) for r in reps):
                reps.append(f)
        return len(reps)

    bd_by_key = {}
    stats = {"bounded": 0, "image": 0, "horn": 0, "horn_extends": 0}
    for i, bd in enumerate(sk["bounded_domain"]):
        l, r = bd["lhs"], bd["rhs"]
        bl = f"{loc}/bounded_domain[{i}]"
        rep.eq("bounded_domain_universal_refuted", V3(l, r, ldb).value, "REFUTED", bl)
        pro, ref, unr = [], [], []
        for f in range(n_tools):
            s = V3(subst(l, {0: f}), subst(r, {0: f}), ldb)
            (pro if s == VerifyStatus.PROVED else ref if s == VerifyStatus.REFUTED else unr).append(f)
        rep.eq("bounded_domain_proved_list", bd["domain_proved"], pro, bl)
        rep.eq("bounded_domain_proved_count", bd["domain_proved_count"], len(pro), bl)
        rep.eq("bounded_domain_refuted_count", bd["domain_refuted_count"], len(ref), bl)
        rep.eq("bounded_domain_unresolved_count", bd["domain_unresolved_count"], len(unr), bl)
        rep.eq("bounded_domain_distinct_count", bd["domain_proved_distinct_count"], distinct(pro), bl)
        rep.eq("bounded_domain_scope_label", [bd["validity_scope"], bd["universal_status"]], ["BOUNDED_FINITE_TOOL_DOMAIN", "REFUTED"], bl)
        bd_by_key[ekey(l, r)] = (bd, pro)
        stats["bounded"] += 1
    for i, ig in enumerate(sk["image_guarded_universal"]):
        bl = f"{loc}/image_guarded[{i}]"
        pl, pr_ = ig["parent_refuted"]
        w = [ig["wrapper_tool"], ["V", 0]] if ig["wrapper_side"] == "left" else [["V", 0], ig["wrapper_tool"]]
        cl, cr = subst(pl, {0: w}), subst(pr_, {0: w})
        ori = C._orient_law(cl, cr)
        rep.check("image_guard_orientation", ori is not None and ori[0] == ig["lhs"] and ori[1] == ig["rhs"] and ori[2] == ig["nvars"] and ori[2] > 0, bl)
        rep.eq("image_guard_proved", V3(ig["lhs"], ig["rhs"], ldb).value, "PROVED", bl)
        rep.eq("image_guard_parent_refuted", V3(pl, pr_, ldb).value, "REFUTED", bl)
        par = bd_by_key.get(ekey(pl, pr_))
        rep.check("image_guard_parent_is_bounded_domain_record", par is not None, bl)
        if par:
            rep.eq("image_guard_parent_support", ig["parent_support"], par[0]["support"], bl)
            rep.eq("image_guard_parent_distinct", ig["parent_domain_distinct_count"], par[0]["domain_proved_distinct_count"], bl)
        rep.check("image_guard_no_primitive_ks", not pat_has_primitive_ks(ig["lhs"], tool_eids) and not pat_has_primitive_ks(ig["rhs"], tool_eids), bl)
        rep.eq("image_guard_labels", [ig["status"], ig["validity_scope"], ig["source"]], ["PROVED", "UNIVERSAL_IMAGE_GUARDED", "image_guard_" + ig["wrapper_side"]], bl)
        rep.eq("image_guard_sizes", [ig["lhs_size"], ig["rhs_size"]], [tsize(ig["lhs"]), tsize(ig["rhs"])], bl)
        stats["image"] += 1
    for i, c in enumerate(sk["conditional_horn"]):
        bl = f"{loc}/conditional_horn[{i}]"
        ant, con, ctx = c["antecedent"], c["consequent"], c["context_pattern"]
        orient = c["antecedent_orientation"]
        ok = c["proof_rule"] == "SINGLE_CTX_SUBST" and orient in ("fwd", "bwd") and 1 in pat_vars(ctx)
        rep.check("horn_proof_rule_and_context", ok, bl)
        if not ok:
            continue
        al, ar = (ant[0], ant[1]) if orient == "fwd" else (ant[1], ant[0])
        cl, cr = con
        e_a, e_b = subst(ctx, {1: al}), subst(ctx, {1: ar})
        rep.eq("horn_bridge_left_field", c["bridge_left"], [cl, e_a], bl)
        rep.eq("horn_bridge_right_field", c["bridge_right"], [e_b, cr], bl)
        rep.eq("horn_bridge_syntactic_flags", [c["bridge_left_syntactic"], c["bridge_right_syntactic"]], [cl == e_a, e_b == cr], bl)
        rep.check("horn_not_trivial_congruence", not (cl == e_a and e_b == cr), bl)
        side, tool = c["wrapper_side"], c["wrapper_tool"]
        if side == "left" and isinstance(al, list) and ar == ["V", 0] and isinstance(al[0], int) and al[1] == ["V", 0] \
                and isinstance(ctx, list) and isinstance(ctx[0], int) and ctx[1] == ["V", 1]:
            rep.eq("horn_no_trivial_alias_left", V3(al[0], ctx[0], ldb).value, "REFUTED", bl)
        if side == "right" and isinstance(al, list) and ar == ["V", 0] and al[0] == ["V", 0] and isinstance(al[1], int) \
                and isinstance(ctx, list) and ctx[0] == ["V", 1] and isinstance(ctx[1], int):
            rep.eq("horn_no_trivial_alias_right", V3(al[1], ctx[1], ldb).value, "REFUTED", bl)
        rep.eq("horn_antecedent_refuted", V3(ant[0], ant[1], ldb).value, "REFUTED", bl)
        rep.eq("horn_consequent_refuted", V3(cl, cr, ldb).value, "REFUTED", bl)
        rep.check("horn_bridge_left_proved", cl == e_a or V3(cl, e_a, ldb) == VerifyStatus.PROVED, bl)
        rep.check("horn_bridge_right_proved", e_b == cr or V3(e_b, cr, ldb) == VerifyStatus.PROVED, bl)
        bdp = bd_by_key.get(ekey(ant[0], ant[1]))
        rep.check("horn_antecedent_is_bounded_domain_record", bdp is not None, bl)
        d_pro = bdp[1] if bdp else []
        rep.eq("horn_antecedent_domain_proved", c["antecedent_domain_proved"], d_pro, bl)
        if bdp:
            rep.eq("horn_antecedent_support_and_distinct", [c["antecedent_support"], c["antecedent_domain_distinct_count"]],
                   [bdp[0]["support"], bdp[0]["domain_proved_distinct_count"]], bl)
        rep.eq("horn_universal_labels", [c["antecedent_universal_status"], c["consequent_universal_status"], c["validity_scope"]],
               ["REFUTED", "REFUTED", "CONDITIONAL_HORN_VERIFIED"], bl)
        extends, wit = False, None
        if tool is not None and side in ("left", "right"):
            for d_el in d_pro[:6]:
                cand = [tool, d_el] if side == "left" else [d_el, tool]
                if all(V3(cand, f, ldb) == VerifyStatus.REFUTED for f in d_pro):
                    extends, wit = True, cand
                    break
        rep.eq("horn_wrapper_extends_finite_domain", c["wrapper_extends_finite_domain"], extends, bl)
        rep.eq("horn_domain_extension_witness", c["domain_extension_witness"], wit, bl)
        stats["horn"] += 1
        stats["horn_extends"] += int(extends)
    return stats


def entailment_index_probe(rep, fixture_audits, seed_off, n_random, defaults):
    """check_equational_entailment with vs without a prebuilt index over fixture rule sets and random queries."""
    mism = queries = 0
    raises_ok = None
    rng = random.Random(int(seed_off))
    allowed = dict(defaults)
    for name, aud in fixture_audits:
        red = [(l, r) for l, r in aud["input_sr"]]
        bal = [(l, r) for l, r in aud["input_bal"]]
        if not red and not bal:
            continue
        idx = C.build_entailment_index(red, bal)
        qs = [(l, r) for l, r in red + bal]
        terms = []
        for l, r in red + bal:
            terms += [l, r]
        for _ in range(n_random):
            a, b = rng.choice(terms), rng.choice(terms)
            qs.append((a, b))
            law = rng.choice(red + bal)
            qs.append((law[1], law[0]))
        qs = qs[: len(red + bal) + n_random]
        for l, r in qs:
            r1 = C.check_equational_entailment(l, r, red, bal, index=None)
            r2 = C.check_equational_entailment(l, r, red, bal, index=idx)
            queries += 1
            if canon(r1) != canon(r2):
                mism += 1
                rep.check("entailment_index_equivalence", False, f"{name}/{ekey(l, r)}")
        if raises_ok is None and len(red) >= 2:
            bad = C.build_entailment_index(red, bal, allow_expanding_steps=True)
            try:
                C.check_equational_entailment(red[0][0], red[0][1], red, bal, index=bad)
                raises_ok = False
            except ValueError:
                raises_ok = True
    rep.check("entailment_index_probe_ran", queries > 0, "e1/entailment_index", queries, ">0")
    return {"mismatches": mism, "queries": queries, "mismatch_raises": bool(raises_ok)}


def static_pins(rep, P, manifest):
    pm_dir = REPO_ROOT / "protomind_core"
    out = {}
    out["core_version_ok"] = (pm.__version__ == C.ProtoMindCore.VERSION == P["core_version_target"] == manifest.get("core_version"))
    out["sk_engine_pinned_ok"] = sha_f(pm_dir / "sk_engine.py") == P["e1"]["pinned_sha256"]["sk_engine.py"]
    out["verifier_pinned_ok"] = sha_f(pm_dir / "verifier.py") == P["e1"]["pinned_sha256"]["verifier.py"]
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
    lem = [dbm[0]]

    class _Forged(VerifyCache):
        pass

    s1, _, _ = verify_rewrite_trace(0, 0, [], [], n_tools=1, lemma_db=lem, cache={})
    s2, _, _ = verify_rewrite_trace(0, 0, [], [], n_tools=1, lemma_db=lem, cache=_Forged())
    out["verifycache_forgery_rejected"] = (s1 == VerifyStatus.INVALID_EVIDENCE and s2 == VerifyStatus.INVALID_EVIDENCE)
    import dataclasses
    fields = {f.name for f in dataclasses.fields(C.CoreConfig)}
    fixed = set(P["core_config_fixed"])
    per_run = {"seed", "periods", "allocs_per_period", "law_refresh_periods", "online_law_feedback", "law_feedback_source",
               "online_theory_mode", "coherent_gate", "coherent_delta", "coherent_schedule"}
    cfg_m = sorted((fields - fixed - per_run) | (fixed - fields) | (per_run - fields) | (fixed & per_run))
    d = C.CoreConfig().to_dict()
    cfg_m += sorted(f"to_dict_missing:{k}" for k in fields if k not in d)
    out["config_registration_mismatches_eq"] = len(cfg_m)
    out["_config_mismatch_list"] = cfg_m
    import inspect

    def norm(v):
        return list(v) if isinstance(v, (tuple, list)) else v

    fd_m = []
    for name, spec in P["function_defaults"].items():
        if "." in name:
            cn, mn = name.split(".")
            fn = getattr(getattr(C, cn), mn)
        else:
            fn = getattr(C, name)
        sig = inspect.signature(fn)
        for k, v in spec.items():
            if k not in sig.parameters or norm(sig.parameters[k].default) != norm(v):
                fd_m.append(f"{name}.{k}")
        for k, p in sig.parameters.items():
            if p.default is not inspect.Parameter.empty and k not in spec:
                fd_m.append(f"{name}.{k}:unregistered_default")
    out["function_default_mismatches_eq"] = len(fd_m)
    out["_function_default_list"] = fd_m
    return out


def _strip_wall(o):
    if isinstance(o, dict):
        return {k: _strip_wall(v) for k, v in o.items() if "wall" not in str(k)}
    if isinstance(o, list):
        return [_strip_wall(x) for x in o]
    return o


def live_fixture(rep, P, seed, scale, timing):
    """Independent closed-loop fixture runs: sink run (mutating sinks), plain run with checkpoint, restore run, v17 run."""
    out = {}
    cycles = schedule_of(P, scale)[4]
    ckpt_period = int(P["e1"]["checkpoint_period"])
    t0 = time.time()

    def build(arm, sink):
        core = C.ProtoMindCore(make_core_config(P, seed, scale, arm, True))
        core.audit_sink = sink
        return core

    # run A: COHERENT with a collecting sink; refresh wrapper checks metadata and counts eval_demand
    blobs, non_bytes = [], [0]

    def sink(kind, period, blob):
        if not isinstance(blob, (bytes, bytearray)):
            non_bytes[0] += 1
            return
        blobs.append((kind, int(period), bytes(blob)))

    core_a = build("COHERENT", sink)
    ot = core_a.online_theory
    orig_refresh = ot.refresh
    depth, ecalls = [0], [0]
    meta = {"checked": 0, "violations": 0, "detail": []}
    snaps = []

    def refresh_w(core, endo_state, eres, period_num, audit_sink=None):
        depth[0] += 1
        try:
            res = orig_refresh(core, endo_state, eres, period_num, audit_sink=audit_sink)
        finally:
            depth[0] -= 1
        act = {C.eq_key_str(l["lhs"], l["rhs"]) for l in ot.active_red + ot.active_bal}
        dm = [(l, r) for l, r in endo_state.active_tier1_sorted() if C._is_direct_mult(l, r)]
        gk = {f"{a}=={b}" for a, b in (C._eq_key_pair(l, r) for l, r in dm
                                      if isinstance(l, list) and C._pleaves(l) <= 2 and C._pleaves(r) <= 1 and C._leftmost_head(l) is not None)}
        refc = [c for c in endo_state.refuted_candidates_list()
                if int(c["nvars"]) == 1 and int(c["support"]) >= 4 and C._psize(c["lhs"]) + C._psize(c["rhs"]) <= 5]
        refc.sort(key=lambda c: (-c["support"], C._eq_key_pair(c["lhs"], c["rhs"])))
        rk = {f"{a}=={b}" for a, b in (C._eq_key_pair(c["lhs"], c["rhs"]) for c in refc[:40])}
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
        snaps.append(int(period_num))
        return res

    ot.refresh = refresh_w
    oc, os_ = C.eval_demand, sk_engine.eval_demand
    pos_ctl = [0]

    def wrapped(*a, **kw):
        if depth[0] > 0:
            ecalls[0] += 1
        else:
            pos_ctl[0] += 1
        return os_(*a, **kw)

    C.eval_demand = wrapped
    sk_engine.eval_demand = wrapped
    try:
        for _ in range(core_a.cfg.periods):
            core_a.step_period()
        wrapped(("K", "S"))
    finally:
        C.eval_demand, sk_engine.eval_demand = oc, os_
    out["A"] = {"core": core_a, "blobs": blobs, "non_bytes": non_bytes[0], "meta": meta,
                "eval_calls_in_refresh": ecalls[0], "eval_calls_outside_positive_control": pos_ctl[0],
                "digest": core_a.state_digest(), "ledger": dict(core_a.online_theory.ledger),
                "audit_ledger": dict(core_a.online_theory.audit_ledger)}
    timing["e1_live_A"] = round(time.time() - t0, 2)
    # run B: no sink, checkpoint at ckpt_period
    t1 = time.time()
    core_b = build("COHERENT", None)
    ck = None
    for p in range(1, core_b.cfg.periods + 1):
        core_b.step_period()
        if p == ckpt_period:
            ck = loads_strict(dumps_strict_json(core_b.checkpoint()), "checkpoint")
    out["B"] = {"core": core_b, "digest": core_b.state_digest(), "ckpt": ck}
    # run C: restore at checkpoint_period and continue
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
    # run D: REVISE_V17 with plain collecting sink
    t2 = time.time()
    blobs_d = []
    core_d = build("REVISE_V17", lambda kind, period, blob: blobs_d.append((kind, int(period), bytes(blob))))
    for _ in range(core_d.cfg.periods):
        core_d.step_period()
    out["D"] = {"core": core_d, "blobs": blobs_d}
    timing["e1_live_D"] = round(time.time() - t2, 2)
    return out


def v17_equivalence(rep, P, seed, scale, timing):
    t0 = time.time()
    parent = P["parent_commit"]
    tmp = Path(tempfile.mkdtemp(prefix="fkc044_v17_"))
    zp = tmp / "parent.zip"
    res = {}
    r = subprocess.run(["git", "-C", str(REPO_ROOT), "archive", "--format=zip", "-o", str(zp), parent], capture_output=True, text=True)
    if not rep.check("parent_commit_archive_created", r.returncode == 0 and zp.exists(), "e1/v17", r.stderr[:200], "ok"):
        return None
    root_old = tmp / "old"
    with zipfile.ZipFile(zp) as z:
        z.extractall(root_old)
    script = FKC_DIR / "diagnostics" / "equiv_digest.py"
    for arm in ("FRESH", "RAW", "REVISE"):
        outs = {}
        for tag, root in (("v17", root_old), ("v18", REPO_ROOT)):
            of = tmp / f"{tag}_{arm}.json"
            rr = subprocess.run([sys.executable, "-B", str(script), str(root), arm, str(seed), str(scale), str(of)],
                                capture_output=True, text=True, cwd=str(tmp))
            if rr.returncode != 0 or not of.exists():
                rep.check("v17_equivalence_run", False, f"e1/v17/{arm}/{tag}", rr.stderr[-300:], "exit 0")
                outs[tag] = None
            else:
                outs[tag] = loads_strict(of.read_bytes(), str(of))
        if outs["v17"] is None or outs["v18"] is None:
            continue
        diff = sorted(k for k in set(outs["v17"]) | set(outs["v18"]) if k != "core_version" and canon(outs["v17"].get(k)) != canon(outs["v18"].get(k)))
        res[arm] = {"diff_fields": diff, "revision_cycles": len(outs["v18"]["revision_cycles"]),
                    "v17_version": outs["v17"]["core_version"], "v18_version": outs["v18"]["core_version"]}
        rep.check("v17_equivalence_identical_fields", not diff, f"e1/v17/{arm}", diff, [])
    timing["e1_v17_equivalence"] = round(time.time() - t0, 2)
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    return res


def count_fail(rep, loc_prefixes, names=None):
    return sum(1 for m in rep.mismatches if m["location"].startswith(loc_prefixes) and (names is None or m["check"] in names))


def verify_e1(rep, P, S, rdir, manifest, timing, limits_seen):
    """E1: archived fixture verification plus independent live probes. Returns recomputed H1 E1 observations."""
    seed = int(P["seeds"]["e1_fixture"])
    scale = float(P["e1"]["scale"])
    cyc = schedule_of(P, scale)[4]
    obs = {}
    pins = static_pins(rep, P, manifest)
    cfg_list, fd_list = pins.pop("_config_mismatch_list"), pins.pop("_function_default_list")
    obs.update(pins)
    zp = Path(rdir) / "e1_fixture.zip"
    if not rep.check("e1_fixture_zip_present", zp.exists(), "e1", str(zp)):
        return obs
    F = Arch(zp)
    rep.check("e1_zip_strict_json_and_integrity", not F.errors, "e1", F.errors[:3], [])
    exp = {"scoped_knowledge.json"}
    for pre, arm in (("coherent/", "COHERENT"), ("revise_v17/", "REVISE_V17")):
        for p in cyc:
            exp |= {f"{pre}P{p:02d}_cycle.json", f"{pre}P{p:02d}_revision.json", f"{pre}P{p:02d}_snapshot.json"}
    live = live_fixture(rep, P, seed, scale, timing)
    A, B, Cc, D = live["A"], live["B"], live["C"], live["D"]
    traces = {f"{pre}P{p:02d}_trace.json" for pre, bl in (("coherent/", A["blobs"]), ("revise_v17/", D["blobs"])) for k, p, _ in bl if k == "trace"}
    rep.eq("e1_members_missing", sorted(exp - set(F.order)), [], "e1")
    rep.eq("e1_members_unexpected", sorted(set(F.order) - exp - traces), [], "e1")
    if exp - set(F.order):
        return obs
    # archived audits equal an independent deterministic re-execution (wall-clock fields excluded)
    for pre, blobs in (("coherent/", A["blobs"]), ("revise_v17/", D["blobs"])):
        got = {f"{pre}P{p:02d}_{k}.json": b for k, p, b in blobs}
        rep.eq("e1_live_audit_members_equal_archive", sorted(got), sorted(n for n in F.order if n.startswith(pre)), "e1/" + pre)
        for n, b in got.items():
            if n in F.data:
                rep.check("e1_archived_audit_equals_independent_rerun", canon(_strip_wall(F.data[n])) == canon(_strip_wall(loads_strict(b, n))), "e1/" + n)
    teids_a = [int(e) for e in A["core"].promoted_tool_eids]
    teids_d = [int(e) for e in D["core"].promoted_tool_eids]
    dbm_a = verify_sk_dag_nodes(A["core"].export_minimal_dag(teids_a), **BUDGETS["tool_dag"])[0]
    dbm_d = verify_sk_dag_nodes(D["core"].export_minimal_dag(teids_d), **BUDGETS["tool_dag"])[0]
    arms = {}
    for pre, arm, dbm in (("coherent/", "COHERENT", dbm_a), ("revise_v17/", "REVISE_V17", dbm_d)):
        mode, fl = arm_flags(P, arm)
        arms[arm] = analyze_arm(rep, P, F, pre, "e1", "e1", arm, mode, fl, cyc, (lambda m: (lambda t: [m[int(e)] for e in t]))(dbm), {}, need_final=False)
    gw = sum(arms["COHERENT"]["gate_witnesses"].values()) + sum(arms["REVISE_V17"]["gate_witnesses"].values())
    rc = sum(a["revision"]["cycles"] for a in arms.values())
    obs["gate_witnesses_checked_ge"] = gw
    obs["gate_witness_failures_eq"] = count_fail(rep, "seed=e1/", ("base_gate_witness_replay", "expansion_witness_replay",
                                                                  "base_gate_record_is_uncarried_base_key", "expansion_witness_class_counted",
                                                                  "expansion_witness_round_supported"))
    obs["revision_witness_failures_eq"] = sum(a["revision"]["failures"] for a in arms.values())
    obs["revision_cycles_checked_ge"] = rc
    obs["deleted_keys_in_operational_eq"] = sum(a["deleted_in_operational"] for a in arms.values())
    obs["label_violations_eq"] = sum(a["label_violations"] for a in arms.values())
    obs["accounting_boundary_missing_eq"] = sum(a["accounting_missing"] for a in arms.values())
    obs["accounting_boundary_found_ge"] = sum(a["accounting_found"] for a in arms.values())
    obs["metadata_invariant_violations_eq"] = A["meta"]["violations"] + arms["COHERENT"]["metadata_violations"] + arms["REVISE_V17"]["metadata_violations"]
    obs["metadata_checked_cycles_ge"] = A["meta"]["checked"]
    obs["theory_eval_demand_calls_eq"] = A["eval_calls_in_refresh"]
    rep.check("eval_demand_positive_control_observed", A["eval_calls_outside_positive_control"] > 0, "e1", A["eval_calls_outside_positive_control"], ">0")
    obs["audit_blobs_received_ge"] = len(A["blobs"])
    held_a = {ekey(l["lhs"], l["rhs"]) for l in (A["core"].online_theory.active_red + A["core"].online_theory.active_bal
                                                + A["core"].online_theory.dormant_red + A["core"].online_theory.dormant_bal)}
    obs["hit_count_keys_outside_theory_eq"] = sum(1 for k in A["core"].online_law_hit_counts if k not in held_a)
    cov_a = coverage_violations(F, "coherent/", cyc, True, True)
    cov_d = coverage_violations(F, "revise_v17/", cyc, True, True)
    obs["audit_coverage_violations_eq"] = cov_a[0] + cov_a[1] + cov_d[0] + cov_d[1]
    obs["audit_non_bytes_blobs_eq"] = A["non_bytes"]
    obs["audit_isolation_digest_equal"] = A["digest"] == B["digest"]
    obs["checkpoint_record_fields_eq"] = len(live["checkpoint_audit_keys"])
    obs["checkpoint_roundtrip_digest_equal"] = Cc["digest"] == B["digest"]
    rep.check("coherent_metadata_live_detail", not A["meta"]["detail"], "e1", A["meta"]["detail"][:3], [])
    # ledger of the sink run vs archived audits
    lg = A["ledger"]
    coh = arms["COHERENT"]
    rep.eq("e1_live_ledger_vs_audits:peak_revision_input", lg["peak_revision_input"], coh["peak_revision_input"], "e1")
    rep.eq("e1_live_ledger_vs_audits:peak_active", lg["peak_active"], coh["peak_active"], "e1")
    rep.eq("e1_live_ledger_vs_audits:theory_vops", lg["expansion_verifier_db_ops"] + lg["revision_verifier_db_ops"], coh["theory_vops"], "e1")
    rep.eq("e1_live_audit_bytes_total", A["audit_ledger"]["audit_bytes_total"], sum(len(b) for k, _, b in A["blobs"] if k in ("cycle", "revision")), "e1")
    # scoped knowledge
    sk = F.data["scoped_knowledge.json"]
    live_sk = A["core"].discover_scoped_knowledge(A["core"]._online_endo_state.refuted_candidates_list())
    ldb_a = [dbm_a[e] for e in teids_a]
    before = len(rep.mismatches)
    st = verify_scoped(rep, sk, ldb_a, teids_a, live_sk, "e1/scoped")
    obs["scoped_certificate_failures_eq"] = len(rep.mismatches) - before
    cnt_m = 0
    for k, kc in (("bounded_domain", "bounded_domain_count"), ("conditional_horn", "conditional_horn_count"),
                  ("image_guarded_universal", "image_guarded_universal_count")):
        cnt_m += int(sk[kc] != live_sk[kc]) + int(sk[kc] != len(sk[k])) + int(live_sk[kc] != len(live_sk[k]))
    obs["scoped_archive_count_mismatch_eq"] = cnt_m
    obs["conditional_horn_certificates_ge"] = st["horn"]
    # entailment index probe
    fa = [(f"{pre}P{p:02d}", F.data[f"{pre}P{p:02d}_revision.json"]) for pre in ("coherent/", "revise_v17/") for p in cyc]
    ep = entailment_index_probe(rep, fa, int(P["e1"]["index_equivalence_seed_offset"]) + seed, int(P["e1"]["index_equivalence_random_queries"]), {})
    obs["entailment_index_mismatches_eq"] = ep["mismatches"]
    obs["entailment_index_queries_ge"] = ep["queries"]
    obs["entailment_index_mismatch_raises"] = ep["mismatch_raises"]
    # v17 equivalence
    v17 = v17_equivalence(rep, P, seed, scale, timing)
    if v17 is not None and set(v17) == {"FRESH", "RAW", "REVISE"}:
        obs["v17_equivalence_diff_fields_eq"] = sum(len(v["diff_fields"]) for v in v17.values())
        obs["v17_equivalence_revision_cycles_ge"] = v17["REVISE"]["revision_cycles"]
    else:
        obs["v17_equivalence_diff_fields_eq"] = None
        obs["v17_equivalence_revision_cycles_ge"] = None
        rep.check("v17_equivalence_complete", False, "e1/v17", None, "FRESH,RAW,REVISE")
    # runner records (E1) vs recomputed
    rec = S["e1"]["records"]
    rep.eq("runner_vs_recomputed:e1.config_registration_mismatches", rec["config_registration_mismatches"], cfg_list, "e1")
    rep.eq("runner_vs_recomputed:e1.function_default_mismatches", rec["function_default_mismatches"], fd_list, "e1")
    rep.eq("runner_vs_recomputed:e1.scoped_counts", rec["scoped_counts"],
           {"bounded_domain_count": live_sk["bounded_domain_count"], "conditional_horn_count": live_sk["conditional_horn_count"],
            "image_guarded_universal_count": live_sk["image_guarded_universal_count"]}, "e1")
    if v17:
        for arm, v in v17.items():
            rep.eq("runner_vs_recomputed:e1.v17_equivalence." + arm, rec["v17_equivalence"].get(arm), v, "e1")
    fx = rec["fixture"]
    ci = fx["coherent_integrity"]
    for rk, mine in (("accounting_boundary_found", coh["accounting_found"]), ("accounting_boundary_missing", coh["accounting_missing"]),
                     ("base_gate_decisions", coh["base_gate_decisions"]), ("base_gate_witnesses", coh["gate_witnesses"]["base"]),
                     ("expansion_gate_witnesses", coh["gate_witnesses"]["expansion"]), ("revision_cycles", coh["revision"]["cycles"]),
                     ("deleted_keys_in_operational", coh["deleted_in_operational"]),
                     ):
        rep.eq("runner_vs_recomputed:e1.coherent_integrity." + rk, ci.get(rk), mine, "e1")
    ri = fx["revise_v17_integrity"]
    r17 = arms["REVISE_V17"]
    for rk, mine in (("accounting_boundary_found", r17["accounting_found"]), ("accounting_boundary_missing", r17["accounting_missing"]),
                     ("revision_cycles", r17["revision"]["cycles"]), ("deleted_keys_in_operational", r17["deleted_in_operational"])):
        rep.eq("runner_vs_recomputed:e1.revise_v17_integrity." + rk, ri.get(rk), mine, "e1")
    for tag, core in (("coherent", A["core"]), ("revise_v17", D["core"])):
        led = dict(core.online_theory.ledger)
        rl = fx[tag + "_ledger"]
        for k, v in led.items():
            if "wall" not in k:
                rep.eq(f"runner_vs_recomputed:e1.{tag}_ledger.{k}", rl[k], v, "e1")
    for tag, pre in (("coherent", "coherent/"), ("revise_v17", "revise_v17/")):
        if "audit_bytes_total" in fx[tag + "_ledger"]:
            rep.eq(f"runner_vs_recomputed:e1.{tag}_ledger.audit_bytes_total", fx[tag + "_ledger"]["audit_bytes_total"],
                   sum(len(F.raw[n]) for n in F.order if n.startswith(pre)), "e1")
    rep.eq("runner_vs_recomputed:e1.coherent_state_digest", fx["coherent_state_digest"], A["digest"], "e1")
    rep.eq("runner_vs_recomputed:e1.coherent_no_sink_state_digest", fx["coherent_no_sink_state_digest"], B["digest"], "e1")
    rep.eq("runner_vs_recomputed:e1.coherent_checkpoint_roundtrip_digest", fx["coherent_checkpoint_roundtrip_digest"], Cc["digest"], "e1")
    rep.eq("runner_vs_recomputed:e1.revise_v17_state_digest", fx["revise_v17_state_digest"], D["core"].state_digest(), "e1")
    for tag, bl in (("coherent", A["blobs"]), ("revise_v17", D["blobs"])):
        sn = fx[tag + "_snapshots"]
        mine = []
        for k, p, b in bl:
            if k == "snapshot":
                s = loads_strict(b, "snapshot")
                mine.append({"period": s["period"], "carried_out": s["carried_laws_out_count"], "laws": len(s["laws"])})
        rep.eq(f"runner_vs_recomputed:e1.{tag}_snapshots", [{k: x[k] for k in ("period", "carried_out", "laws")} for x in sn], mine, "e1")
    return obs


# ----------------------------------------------------------------------------------------------
# hypotheses
# ----------------------------------------------------------------------------------------------
TEST_DEFS = {
    # name: (study, metric, plus_arm, minus_arm, margin kind)
    "H2_v17_minus_coherent_witness_intact_rematerialised": ("e2", "witness_intact", "REVISE_V17", "COHERENT", None),
    "H3_v17_minus_coherent_inventory": ("e2", "final_inventory", "REVISE_V17", "COHERENT", None),
    "H3_raw_minus_coherent_inventory": ("e2", "final_inventory", "RAW", "COHERENT", None),
    "H3_v17_minus_coherent_theory_wall": ("e2", "theory_wall_sec", "REVISE_V17", "COHERENT", None),
    "H4_join_r_rate_vs_raw": ("e2", "join_r_rate", "COHERENT", "RAW", "rate"),
    "H4_join_r_rate_vs_revise_v17": ("e2", "join_r_rate", "COHERENT", "REVISE_V17", "rate"),
    "H4_acc_rate_vs_raw": ("e2", "acc_rate", "COHERENT", "RAW", "rate"),
    "H4_acc_rate_vs_revise_v17": ("e2", "acc_rate", "COHERENT", "REVISE_V17", "rate"),
    "H5_raw_minus_coherent_inventory": ("e3", "final_inventory", "RAW", "COHERENT", None),
    "H5_revise_v17_minus_coherent_inventory": ("e3", "final_inventory", "REVISE_V17", "COHERENT", None),
    "H5_discovery_ni_vs_raw": ("e3", "discovered_unique", "COHERENT", "RAW", "relative"),
    "H5_discovery_ni_vs_revise_v17": ("e3", "discovered_unique", "COHERENT", "REVISE_V17", "relative"),
}
OBS_MAP = {
    "H2": {"fewer_witness_intact_than_v17": "H2_v17_minus_coherent_witness_intact_rematerialised"},
    "H3": {"smaller_inventory_than_v17": "H3_v17_minus_coherent_inventory", "smaller_inventory_than_raw": "H3_raw_minus_coherent_inventory",
           "lower_theory_wall_than_v17": "H3_v17_minus_coherent_theory_wall"},
    "H4": {"join_r_rate_vs_raw_ni": "H4_join_r_rate_vs_raw", "join_r_rate_vs_revise_v17_ni": "H4_join_r_rate_vs_revise_v17",
           "acc_rate_vs_raw_ni": "H4_acc_rate_vs_raw", "acc_rate_vs_revise_v17_ni": "H4_acc_rate_vs_revise_v17"},
    "H5": {"smaller_inventory_than_revise_v17": "H5_revise_v17_minus_coherent_inventory", "smaller_inventory_than_raw": "H5_raw_minus_coherent_inventory",
           "discovery_ni_vs_raw": "H5_discovery_ni_vs_raw", "discovery_ni_vs_revise_v17": "H5_discovery_ni_vs_revise_v17"},
}


def metric_values(sres_by_seed, study, metric):
    """{arm: [exact per-seed values (Fraction)]} in seed order, from recomputed results only."""
    out = {}
    arms = P_ARMS[study]
    for arm in arms:
        vals = []
        for sr in sres_by_seed:
            if study == "e2":
                a = sr["e2"][arm]
                if metric == "rematerialised":
                    v = a["churn"]["rematerialised_total"]
                elif metric == "witness_intact":
                    v = a["churn"]["witness_intact"]
                elif metric in ("join_r_rate", "acc_rate"):
                    fr_ = sr["pros"]["arms"][arm]["join_frac" if metric == "join_r_rate" else "acc_frac"]
                    v = Fraction(fr_[0], fr_[1])
                else:
                    v = a[metric]
            else:
                a = sr["e3"][arm]
                v = a["churn"]["rematerialised_total"] if metric == "rematerialised" else a[metric]
            vals.append(fr(v))
        out[arm] = vals
    return out


def stat_cells_match(rep, mine, reported, loc):
    """Compare a recomputed test cell with the reported one (exact for counts, 1e-6 for rounded decimals)."""
    ok = all(mine[k] == reported[k] for k in ("positive", "ties", "negative"))
    ok = ok and abs(mine["p"] - reported["p"]) <= 1e-8 and abs(mine["mean_diff"] - reported["mean_diff"]) <= 1e-6
    ok = ok and len(mine["diffs"]) == len(reported["diffs"]) and all(abs(float(a) - float(b)) <= 1e-6 for a, b in zip(mine["diffs"], reported["diffs"]))
    return rep.check("statistics_cell", ok, loc, {k: mine[k] for k in ("p", "positive", "ties", "negative", "mean_diff")},
                     {k: reported[k] for k in ("p", "positive", "ties", "negative", "mean_diff")})


def cell_from_diffs(diffs):
    t = test_stats(diffs)
    t["diffs"] = [float(d) for d in diffs]
    return t


def verify_provenance(rep, P, rdir, summary, manifest, require_clean, report, report_file):
    drift = []
    for fn, dig in manifest["registry_sha256"].items():
        fp = REG_DIR / fn
        if not fp.exists() or sha_f(fp) != dig:
            drift.append({"kind": "registry", "file": fn, "manifest": dig, "current": sha_f(fp) if fp.exists() else None})
    for fn in ("PROTOCOL.json", "HYPOTHESES.json"):
        rep.check("manifest_lists_registry_file", fn in manifest["registry_sha256"], "manifest", fn, "listed")
    rs = REG_DIR / "REGISTRATION_SHA256SUMS"
    if rs.exists():
        for line in rs.read_text(encoding="utf-8").splitlines():
            if line.strip():
                dig, fn = line.split()
                if sha_f(REG_DIR / fn) != dig:
                    drift.append({"kind": "registration_lock", "file": fn, "manifest": dig, "current": sha_f(REG_DIR / fn)})
        if "REGISTRATION_SHA256SUMS" in manifest["registry_sha256"] and manifest["registry_sha256"]["REGISTRATION_SHA256SUMS"] != sha_f(rs):
            drift.append({"kind": "registration_lock_file", "file": "REGISTRATION_SHA256SUMS"})
    elif require_clean:
        rep.check("registration_sums_present", False, "registry", None, "REGISTRATION_SHA256SUMS")
    else:
        rep.limit("REGISTRATION_SHA256SUMS absent (registry not locked); allowed only without --require-clean")
    for rel, dig in manifest["code_sha256"].items():
        fp = REPO_ROOT / rel
        # byte hash only; the content of fkc044/run.py is never parsed or imported
        if not fp.exists() or sha_f(fp) != dig:
            drift.append({"kind": "code", "file": rel, "manifest": dig, "current": sha_f(fp) if fp.exists() else None})
    report["provenance_drift"] = {"count": len(drift), "items": drift}
    if require_clean:
        for d in drift:
            rep.check("provenance_hash_drift", False, d["file"], d.get("current"), d.get("manifest"))
        rep.check("manifest_clean_tree", not manifest.get("code_or_registry_dirty"), "manifest", manifest.get("dirty_files"), False)
        rep.check("manifest_registration_locked", bool(manifest.get("registration_locked")), "manifest")
        rep.eq("manifest_seeds_are_registered_confirmatory", list(manifest["seeds"]), list(P["seeds"]["confirmatory"]), "manifest")
        rep.eq("manifest_scale_is_registered", float(manifest["scale"]), float(P["scale"]["confirmatory"]), "manifest")
        r = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
        rep.eq("git_head_equals_manifest", r.stdout.strip(), manifest.get("git_head"), "git")
        st = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=all", "--", "protomind_core", "fkc044"],
                            capture_output=True, text=True)
        dirty_now = [ln[3:] for ln in st.stdout.splitlines() if ln.strip() and not ln[3:].startswith("fkc044/results/")]
        rep.check("working_tree_clean_outside_results", st.returncode == 0 and not dirty_now, "git", dirty_now[:10], [])
    # SHA256SUMS
    cs = Path(rdir) / "SHA256SUMS"
    if rep.check("sha256sums_present", cs.exists(), "SHA256SUMS"):
        listed = {}
        for line in cs.read_text(encoding="utf-8").splitlines():
            if line.strip():
                dig, fn = line.split(None, 1)
                listed[fn.strip().lstrip("*")] = dig
        files = {f.name for f in Path(rdir).iterdir() if f.is_file() and f.name != "SHA256SUMS" and f.resolve() != report_file}
        rep.eq("sha256sums_cover_every_file", sorted(listed), sorted(files), "SHA256SUMS")
        for fn, dig in listed.items():
            fp = Path(rdir) / fn
            rep.check("sha256sums_digest", fp.exists() and sha_f(fp) == dig, fn)


def same_value(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and round(float(a), 8) == round(float(b), 8)
    return a == b and type(a) is type(b)


PROBE_DESIGN_KEYS = ("entailment_index_queries_ge",)


def cmp_observed(rep, mine, theirs, loc):
    """Exact comparison of every observed value (same key set; floats compared at the runner's 8 decimals)."""
    rep.eq("runner_vs_recomputed:observed_keys", sorted(mine), sorted(theirs), loc)
    for k in sorted(set(mine) & set(theirs)):
        if k in PROBE_DESIGN_KEYS:
            continue
        rep.check("runner_vs_recomputed:observed:" + k, same_value(mine[k], theirs[k]), loc, mine[k], theirs[k])


def merge_report(dst, src):
    for k, v in src.checks.items():
        c = dst.checks.setdefault(k, {"n": 0, "failed": 0})
        c["n"] += v["n"]
        c["failed"] += v["failed"]
    dst.mismatches.extend(src.mismatches)
    for text in src.limitations:
        dst.limit(text)
    dst.timing.update(src.timing)


def _task(spec):
    kind, seed, arm, rdir, scale = spec
    P = loads_strict((REG_DIR / "PROTOCOL.json").read_bytes(), "PROTOCOL.json")
    configure(P)
    S = loads_strict((Path(rdir) / "summary.json").read_bytes(), "summary.json")
    rep = Report()
    t0 = time.time()
    try:
        if kind == "e1":
            res = verify_e1(rep, P, S, rdir, S["manifest"], rep.timing, [])
        elif kind == "e2":
            res = verify_e2(rep, P, S, rdir, seed, scale, rep.timing)
        else:
            res = verify_e3(rep, P, S, rdir, seed, scale, arm, rep.timing)
    except Exception as exc:  # noqa: BLE001
        import traceback
        rep.check("verification_task_completed", False, f"{kind}/{seed}/{arm}", traceback.format_exc()[-1500:], "no exception")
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
        for r in ex.map(_task, full):
            yield r


def run_verification(rdir, require_clean, workers=1, report_path=None):
    t_start = time.time()
    rep = Report()
    report = {}
    P = loads_strict((REG_DIR / "PROTOCOL.json").read_bytes(), "PROTOCOL.json")
    H = loads_strict((REG_DIR / "HYPOTHESES.json").read_bytes(), "HYPOTHESES.json")
    for nd in ast.walk(ast.parse(Path(__file__).read_text(encoding="utf-8"))):
        if isinstance(nd, ast.Import):
            rep.check("verifier_no_fkc_imports", not any(a.name.startswith("fkc") for a in nd.names), "verify.py")
        elif isinstance(nd, ast.ImportFrom):
            rep.check("verifier_no_fkc_imports", not (nd.module or "").startswith("fkc"), "verify.py")
    summary = loads_strict((Path(rdir) / "summary.json").read_bytes(), "summary.json")
    manifest = summary["manifest"]
    report_file = Path(report_path or (Path(rdir) / "verify_report.json")).resolve()
    verify_provenance(rep, P, rdir, summary, manifest, require_clean, report, report_file)
    scale = float(manifest["scale"])
    seeds = [int(s) for s in manifest["seeds"]]
    periods, allocs, refresh, freeze, cyc = schedule_of(P, scale)
    rep.nonempty("manifest_seeds_nonempty", seeds, "manifest")
    rep.check("manifest_seeds_unique_and_known", len(set(seeds)) == len(seeds) and all(
        s in P["seeds"]["confirmatory"] or s in P["seeds"]["pilot"] for s in seeds), "manifest", seeds, "registered")
    rep.eq("summary_seed_entries", sorted(x["seed"] for x in summary["seeds"]), sorted(seeds), "summary")
    rep.eq("manifest_core_version", manifest["core_version"], P["core_version_target"], "manifest")
    configure(P)
    timing = rep.timing
    specs = [("e1", None, None)]
    for s in sorted(seeds, key=lambda x: -(Path(rdir) / f"seed_{x}.zip").stat().st_size if (Path(rdir) / f"seed_{x}.zip").exists() else 0):
        specs.append(("e2", s, None))
        specs += [("e3", s, arm) for arm in P["e3"]["arms"]]
    out = {}
    for kind, s, arm, r, res in run_tasks(specs, rdir, scale, workers):
        merge_report(rep, r)
        out[(kind, s, arm)] = res
    sres = []
    for s in seeds:
        r2 = out.get(("e2", s, None))
        r3 = {arm: out.get(("e3", s, arm)) for arm in P["e3"]["arms"]}
        if r2 is None or any(v is None for v in r3.values()):
            rep.check("seed_verified", False, f"seed={s}")
        else:
            r2["e3"] = r3
            sres.append(r2)
    seed_cov_ok = len(sres) == len(seeds)
    e1 = out.get(("e1", None, None)) or {}
    # ---- aggregated H1 observations
    obs1 = dict(e1)
    arms_all = [(sr[st][arm], st) for sr in sres for st in ("e2", "e3") for arm in P[st]["arms"]]
    rev_arms = [a for a, st in arms_all if "revision" in a and a["revision"]["cycles"] > 0]
    obs1["studies_gate_witness_failures_eq"] = count_fail(rep, tuple(f"seed={s}/" for s in seeds), ("base_gate_witness_replay", "expansion_witness_replay",
                                                                         "prospective_acc_witness_replay", "prospective_join_r_witness_replay"))
    obs1["studies_gate_witnesses_checked_ge"] = sum(sum(a["gate_witnesses"].values()) for a, _ in arms_all)
    obs1["studies_revision_failures_eq"] = sum(a["revision"]["failures"] for a, _ in arms_all)
    obs1["studies_revision_cycles_checked_ge"] = sum(a["revision"]["cycles"] for a, _ in arms_all)
    obs1["studies_deleted_keys_in_operational_eq"] = sum(a["deleted_in_operational"] for a, _ in arms_all)
    obs1["studies_label_violations_eq"] = sum(a["label_violations"] for a, _ in arms_all)
    obs1["studies_metadata_violations_eq"] = sum(a["metadata_violations"] for a, _ in arms_all)
    obs1["studies_law_violations_eq"] = sum(a["law_violations"] for a, _ in arms_all) \
        + sum(sr["e3"][arm]["snapshot_violations"] for sr in sres for arm in P["e3"]["arms"])
    obs1["studies_audit_coverage_violations_eq"] = sum(a["audit_coverage_violations"] for a, _ in arms_all) \
        + sum(sr["e3"][arm]["snapshot_coverage_violations"] for sr in sres for arm in P["e3"]["arms"])
    obs1["studies_hit_count_keys_outside_theory_eq"] = sum(sr["e3"][arm]["hit_keys_outside"] for sr in sres for arm in P["e3"]["arms"])
    obs1["studies_runtime_violations_eq"] = (sum(sr["eval_calls_e2"] for sr in sres)
                                             + sum(sr["e3"][arm]["budget_overshoot"] + sr["e3"][arm]["dangling"]
                                                   for sr in sres for arm in P["e3"]["arms"]))
    rep.check("studies_pros_present", all(sr["pros"] is not None for sr in sres), "H1")
    obs1["studies_prospective_leakage_eq"] = sum((sr["pros"]["key_leakage"] + sr["pros"].get("reproof_failures", 0))
                                                 for sr in sres if sr["pros"])
    obs1["studies_accounting_boundary_missing_eq"] = sum(a["accounting_missing"] for a, _ in arms_all)
    obs1["studies_accounting_boundary_found_min_per_seed_ge"] = min(
        (sum(sr[st][arm]["accounting_found"] for st in ("e2", "e3") for arm in P[st]["arms"]) for sr in sres), default=0)
    obs1["registered_seeds_and_scale_ok"] = (sorted(seeds) == sorted(P["seeds"]["confirmatory"]) and scale == float(P["scale"]["confirmatory"]))
    obs1["registration_locked_and_clean"] = bool(manifest.get("registration_locked")) and not manifest.get("code_or_registry_dirty")
    # scaled minima: registered minima apply at full scale with all seeds; at reduced scale/seed count the structural expectation applies
    crit1 = H["hypotheses"]["H1"]["pass_criteria"]
    nrev_cycles_full = 6
    factor_cycles = Fraction(len(cyc), nrev_cycles_full)
    factor_seeds = Fraction(len(seeds), len(P["seeds"]["confirmatory"]))
    structural = {
        "studies_revision_cycles_checked_ge": 7 * len(seeds) * len(cyc),
        "studies_accounting_boundary_found_min_per_seed_ge": 96 * len(cyc) // 6 if len(cyc) % 1 == 0 else None,
    }
    rep.check("revision_cycles_cover_registered_structure",
              obs1["studies_revision_cycles_checked_ge"] >= structural["studies_revision_cycles_checked_ge"] and seed_cov_ok,
              "H1", obs1["studies_revision_cycles_checked_ge"], structural["studies_revision_cycles_checked_ge"])
    rep.check("accounting_found_per_seed_meets_structure",
              obs1["studies_accounting_boundary_found_min_per_seed_ge"] >= 16 * len(cyc), "H1",
              obs1["studies_accounting_boundary_found_min_per_seed_ge"], 16 * len(cyc))
    if scale == float(P["scale"]["confirmatory"]) and len(cyc) == 6:
        for k in ("studies_accounting_boundary_found_min_per_seed_ge",):
            rep.check("registered_minimum:" + k, obs1[k] >= crit1[k], "H1", obs1[k], crit1[k])
    if require_clean:
        rep.check("registered_minimum:studies_revision_cycles_checked_ge", obs1["studies_revision_cycles_checked_ge"] >= crit1["studies_revision_cycles_checked_ge"], "H1")
    for k in ("studies_gate_witnesses_checked_ge", "gate_witnesses_checked_ge", "conditional_horn_certificates_ge", "revision_cycles_checked_ge",
              "accounting_boundary_found_ge", "metadata_checked_cycles_ge", "audit_blobs_received_ge", "entailment_index_queries_ge",
              "v17_equivalence_revision_cycles_ge", "control_battery_total_ge"):
        v = obs1.get(k)
        rep.check("registered_minimum_nonvacuous:" + k, v is not None and v >= crit1[k] and v > 0, "H1", v, crit1[k])
    for k in ("core_version_ok", "sk_engine_pinned_ok", "verifier_pinned_ok", "verifier_lazy_import_ok", "verifycache_forgery_rejected",
              "audit_isolation_digest_equal", "checkpoint_roundtrip_digest_equal", "entailment_index_mismatch_raises"):
        rep.check("e1_probe_outcome:" + k, obs1.get(k) is True, "e1", obs1.get(k), True)
    for k, t in crit1.items():
        if k.endswith("_eq") and k in obs1:
            rep.check("integrity_zero:" + k, obs1[k] == t, "H1", obs1[k], t)
    details1 = eval_criteria(crit1, obs1)
    # ---- compare against the runner's e1 observed values
    ro = summary["e1"]["observed"]
    cmp_observed(rep, e1, ro, "e1.observed")
    # ---- statistics
    verdicts, details, observed, tests_mine = {"H1": verdict_of(details1)}, {"H1": details1}, {"H1": obs1}, {}
    if seed_cov_ok and sres:
        mv = {(st, m): metric_values(sres, st, m) for st, m in {(d[0], d[1]) for d in TEST_DEFS.values()}
              | {("e2", "final_active"), ("e2", "final_op_bytes"), ("e2", "peak_revision_input"), ("e2", "theory_vops"),
                 ("e2", "rematerialised"), ("e2", "witness_intact"), ("e2", "join_r_rate"), ("e2", "acc_rate"), ("e2", "theory_wall_sec"), ("e2", "final_inventory"),
                 ("e3", "discovered_unique"), ("e3", "final_inventory"), ("e3", "final_active"), ("e3", "peak_revision_input"),
                 ("e3", "theory_wall_sec"), ("e3", "theory_vops"), ("e3", "online_law_hits"), ("e3", "rematerialised")}}
        for name, (st, metric, plus, minus, margin) in TEST_DEFS.items():
            a, b = mv[(st, metric)][plus], mv[(st, metric)][minus]
            if margin == "rate":
                d = [x - y + Fraction(2, 100) for x, y in zip(a, b)]
            elif margin == "relative":
                d = [x - y + Fraction(2, 100) * y for x, y in zip(a, b)]
            else:
                d = [x - y for x, y in zip(a, b)]
            d6 = [fr(round(float(x), 6)) for x in d]
            cells = {"exact": cell_from_diffs(d), "rounded": cell_from_diffs(d6)}
            rep_cell = summary["hypotheses"]["tests"].get(name)
            if rep.check("reported_test_present", rep_cell is not None, name):
                good = None
                for tag, c in cells.items():
                    if stat_cells_match(Report(), c, rep_cell, name):
                        good = tag
                        break
                if good is None:
                    stat_cells_match(rep, cells["exact"], rep_cell, name)
                else:
                    rep.check("statistics_cell", True, name)
            tests_mine[name] = cells["exact"]
        for h, mp in OBS_MAP.items():
            ob = {}
            for crit, tn in mp.items():
                ob[crit + "_seeds_ge"] = tests_mine[tn]["positive"]
                ob[crit + "_p_lt"] = tests_mine[tn]["p"]
            observed[h] = ob
            details[h] = eval_criteria(H["hypotheses"][h]["pass_criteria"], ob)
            verdicts[h] = verdict_of(details[h])
        # pairwise matrices
        for st, metrics in (("e2", P["e2"]["pairwise_metrics"]), ("e3", P["e3"]["pairwise_metrics"])):
            for metric in metrics:
                key = metric
                short = {"churn.rematerialised_total": "rematerialised", "churn.witness_intact": "witness_intact", "prospective.join_r_rate": "join_r_rate",
                         "prospective.acc_rate": "acc_rate"}.get(metric, metric)
                vals = mv.get((st, short)) or metric_values(sres, st, short)
                rm = summary["hypotheses"]["pairwise"][st.upper()][metric]
                for A_, va in vals.items():
                    for B_, vb in vals.items():
                        if A_ == B_:
                            continue
                        d = [x - y for x, y in zip(va, vb)]
                        c1 = cell_from_diffs(d)
                        c2 = cell_from_diffs([fr(round(float(x), 6)) for x in d])
                        rc = rm[A_][B_]
                        okc = any(stat_cells_match(Report(), c, rc, "") for c in (c1, c2))
                        rep.check("pairwise_cell", okc, f"{st}/{metric}/{A_}-{B_}", {k: c1[k] for k in ("p", "positive", "ties", "negative", "mean_diff")},
                                  {k: rc[k] for k in ("p", "positive", "ties", "negative", "mean_diff")})
    else:
        for h in ("H2", "H3", "H4", "H5"):
            verdicts[h], details[h] = "NOT_SUPPORTED", {}
    rep.eq("summary_hypotheses_fields", sorted(summary["hypotheses"]), ["details", "observed", "pairwise", "tests", "verdicts"], "summary")
    rep.eq("summary_tests_names", sorted(summary["hypotheses"]["tests"]), sorted(tests_mine) if tests_mine else sorted(TEST_DEFS), "summary")
    for h in verdicts:
        rep.eq("runner_vs_recomputed:verdict." + h, verdicts[h], summary["hypotheses"]["verdicts"][h], "verdicts")
        cmp_observed(rep, observed[h], summary["hypotheses"]["observed"].get(h, {}), f"observed.{h}")
        rd = summary["hypotheses"]["details"][h]
        rep.eq("runner_vs_recomputed:criterion_fields." + h, sorted(details[h]), sorted(rd), f"{h}")
        for k, v in details[h].items():
            if k in rd:
                rep.check("runner_vs_recomputed:criterion." + h, rd[k]["ok"] == v["ok"] and rd[k]["expected"] == v["expected"]
                          and (k in PROBE_DESIGN_KEYS or same_value(rd[k]["observed"], v["observed"])), f"{h}.{k}", v, rd[k])
            else:
                rep.check("runner_vs_recomputed:criterion." + h, False, f"{h}.{k}", v, "missing in summary")
    wall_rep = {}
    if seed_cov_ok and sres:
        def sgn(x):
            return (x > 0) - (x < 0)
        for name, (st, metric, plus, minus, _m) in TEST_DEFS.items():
            if metric != "theory_wall_sec":
                continue
            arch = [float(sr[st][plus]["theory_wall_sec"]) - float(sr[st][minus]["theory_wall_sec"]) for sr in sres]
            mine = [float(sr[st][plus]["reproduced_theory_wall_sec"]) - float(sr[st][minus]["reproduced_theory_wall_sec"]) for sr in sres]
            wall_rep[name] = {"seeds": [sr["seed_result"]["seed"] for sr in sres], "archived_diffs": [round(x, 6) for x in arch],
                              "reproduced_diffs": [round(x, 6) for x in mine],
                              "sign_agreements": sum(1 for a, b in zip(arch, mine) if sgn(a) == sgn(b)), "n": len(sres)}
    report["wall_clock_reproduction"] = wall_rep
    rep.limit("Wall-clock values (theory_wall_sec, refresh/emit seconds, per-cycle wall) cannot be recomputed exactly; internal consistency "
              "(refresh-emit identity, monotone cumulative values, component bounds) and statistics over the archived values are checked, and "
              "for every registered wall-time comparison the sign of each seed's archived difference is compared with the sign measured by "
              "this verifier's own re-execution (wall_clock_reproduction; PROTOCOL measurement_definitions.theory_wall_reproduction). A sign "
              "disagreement is reported, not failed, because wall time depends on machine load.")
    rep.limit("Every evaluation relation beyond the registered sample is re-proved (PROTOCOL e2.evaluation.full_set_reproof_rule): "
              "REFUTED or INVALID_EVIDENCE fails; UNRESOLVED within the tool-DAG budget is listed per seed under full_set_reproof.")
    rep.limit("Prospective NONE classifications (unexplained relations) are produced by core AccessibilityGate and cannot be independently "
              "proved absent: every claimed explanation witness is replayed by this verifier, but completeness of the bounded search is core-only.")
    rep.limit("Every E2 seed and every E3 arm is re-executed deterministically with the registered configuration (the Core under test, "
              "not independent code); archived blobs are compared after removing wall-clock fields (any key containing 'wall'), so the "
              "claim 'byte-identical' holds modulo those fields. Tool DAGs for re-proofs come from these re-executions.")
    rep.limit("The Phase-2 candidate order uses protomind_core's _revision_law_sort_key and the 2-valued label re-checks use "
              "protomind_core.check_equational_entailment (deterministic reproduction of the bounded search, not independent code).")
    rep.limit("Archive zip member order evidences, but cannot prove, write-time ordering of frozen_P## relative to later stream periods.")
    rep.limit("Runner-measured values that are not derivable from the archive (per-cycle op_bytes except at the freeze period and final, "
              "per-cycle wall) are not recomputed. The E3 snapshots' endogenous status_5key counters are checked for conservation and by "
              "re-execution equality only; their theory and revision 5-key counters are recomputed from the cycle and revision audits.")
    rep.limit("fkc044/run.py was never read or imported; only its byte hash is compared with the manifest.")
    rep.limit("E1 probe counts that depend on probe design (entailment_index_queries) are checked against the registered minimum, not "
              "against the runner's count.")
    n_checks = sum(c["n"] for c in rep.checks.values())
    n_fail = sum(c["failed"] for c in rep.checks.values())
    rep.timing["total_sec"] = round(time.time() - t_start, 2)
    report.update({
        "results_dir": str(rdir), "require_clean": bool(require_clean), "scale": scale, "seeds": seeds,
        "schedule": {"periods": periods, "allocs_per_period": allocs, "refresh_every": refresh, "freeze_period": freeze, "cycle_periods": cyc},
        "check_counts": rep.checks, "total_checks": n_checks, "failed_checks": n_fail, "mismatches": rep.mismatches,
        "recomputed_h1_observed": obs1, "recomputed_observed": {k: v for k, v in observed.items() if k != "H1"},
        "recomputed_verdicts": verdicts, "recomputed_details": details, "recomputed_tests": tests_mine,
        "criteria_unmet_by_verdict": {h: [k for k, v in d.items() if not v["ok"]] for h, d in details.items()},
        "recomputed_per_seed": [{"seed": sr["seed_result"]["seed"] if "seed_result" in sr else None,
                                 "e2": {a: {k: v for k, v in sr["e2"][a].items() if k in (
                                     "final_inventory", "final_active", "final_op_bytes", "peak_revision_input", "theory_vops", "theory_wall_sec", "churn", "revision", "gate_witnesses")}
                                        for a in P["e2"]["arms"]},
                                 "e3": {a: {k: v for k, v in sr["e3"][a].items() if k in (
                                     "final_inventory", "final_active", "discovered_unique", "online_law_hits", "theory_vops", "churn", "revision", "gate_witnesses")}
                                        for a in P["e3"]["arms"]},
                                 "prospective": {k: v for k, v in (sr["pros"] or {}).items() if k not in ("keys",)}}
                                for sr in sres],
        "limitations": rep.limitations, "timing": rep.timing,
    })
    report["workers"] = int(workers)
    Path(report_path or (Path(rdir) / "verify_report.json")).write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    return rep, report


def main(argv=None):
    ap = argparse.ArgumentParser(description="Standalone independent verifier for FKC-044")
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--require-clean", action="store_true")
    ap.add_argument("--workers", type=int, default=1, help="processes for per-seed / per-arm re-execution")
    ap.add_argument("--report", default=None, help="report path (default <results-dir>/verify_report.json)")
    a = ap.parse_args(argv)
    rep, report = run_verification(a.results_dir, a.require_clean, max(1, a.workers), a.report)
    n_fail = report["failed_checks"]
    print(f"FKC-044 verify: {'PASS' if n_fail == 0 else 'FAIL'} checks={report['total_checks']} failed={n_fail} "
          f"mismatches={len(rep.mismatches)} provenance_drift={report['provenance_drift']['count']} "
          f"verdicts={report['recomputed_verdicts']} workers={a.workers} time={report['timing']['total_sec']}s")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
