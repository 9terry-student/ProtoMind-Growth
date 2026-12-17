"""EVALUATOR_ONLY scoring for PGC lifetimes. Runs strictly after Core.run() returns.

Correctness uses the independent de Bruijn normaliser in protomind_core.verifier on
the Core's construction trees expanded to pure {S, K}; only inputs it cannot resolve are
retried with the Core's reducer under larger limits, and those are counted. Necessity
analysis re-enumerates the library an atom was first constructed with, minus one parent,
inside the finished lifetime's memo.
"""

import itertools
import sys

from protomind_core.sk_engine import eval_demand
from protomind_core.verifier import DB_K, DB_S, VerifyStatus, db_normalize

from .core import church_term, decode_key
from .world import EVAL_BINARY, EVAL_CAP, EVAL_UNARY, HIER_LEVEL_HORIZON, UNARY_DOMAIN, BINARY_DOMAIN

sys.setrecursionlimit(20000)
MAX_LEAVES = 60000
DB_LIMITS = dict(max_steps=200000, max_depth=4000, max_ops=40000000)
FALLBACK_LIMITS = dict(max_steps=300000, max_allocs=3000000, max_visits=12000000,
                       max_arity=6, max_lambda_depth=12, max_canon_tree=4000)


def expand_sk(atoms, tree, memo=None):
    memo = {} if memo is None else memo

    def go(t):
        if isinstance(t, int):
            if t in memo:
                return memo[t]
            m = atoms[str(t)]
            if m["source"] == "primitive":
                memo[t] = (m["label"], 1)
            else:
                memo[t] = go(m["tree"])
            return memo[t]
        if t is None:
            raise ValueError("incomplete construction tree")
        lt, lc = go(t[0])
        rt, rc = go(t[1])
        if lt is None or rt is None or lc + rc > MAX_LEAVES:
            return (None, MAX_LEAVES + 1)
        return ((lt, rt), lc + rc)

    return go(tree)


def db_of_sk(t):
    stack = [(0, t)]
    out = []
    while stack:
        mode, cur = stack.pop()
        if mode == 1:
            r = out.pop()
            l = out.pop()
            out.append(("a", l, r))
        elif cur == "K":
            out.append(DB_K)
        elif cur == "S":
            out.append(DB_S)
        else:
            stack.append((1, None))
            stack.append((0, cur[1]))
            stack.append((0, cur[0]))
    return out[0]


def db_numeral(n):
    body = ("v", 0)
    for _ in range(n):
        body = ("a", ("v", 1), body)
    if n == 1:
        return ("l", ("v", 0))
    return ("l", ("l", body))


def db_decode(nf):
    if nf == ("l", ("v", 0)):
        return 1
    if nf[0] != "l" or nf[1][0] != "l":
        return None
    body = nf[1][1]
    n = 0
    while body[0] == "a" and body[1] == ("v", 1):
        n += 1
        body = body[2]
    if body == ("v", 0) and n != 1:
        return n
    return None


def _sk_fallback(sk, inp, arity):
    if arity == 1:
        term = (sk, church_term(inp))
    else:
        term = ((sk, church_term(inp[0])), church_term(inp[1]))
    ok, _rsn, ca, _raw, cb, *_ = eval_demand(term, rules=None, need_raw=False, **FALLBACK_LIMITS)
    return ok, (decode_key((ca, cb)) if ok else None)


def check_explanation(phen, sk, inputs=None):
    """Independent normaliser first; an input it cannot resolve is retried once with the
    Core's reducer under much larger limits and counted as a fallback route. `inputs`
    defaults to the evaluation inputs of the flat domains."""
    db_term = db_of_sk(sk)
    if inputs is None:
        inputs = EVAL_UNARY if phen.arity == 1 else EVAL_BINARY
    checked = mismatched = unresolved = fallback = 0
    for inp in inputs:
        truth = phen.truth(inp) if phen.arity == 1 else phen.truth(*inp)
        if truth > EVAL_CAP:
            continue
        if phen.arity == 1:
            term = ("a", db_term, db_numeral(inp))
        else:
            term = ("a", ("a", db_term, db_numeral(inp[0])), db_numeral(inp[1]))
        st, nf = db_normalize(term, **DB_LIMITS)
        checked += 1
        if st == VerifyStatus.PROVED:
            value = db_decode(nf)
        else:
            resolved, value = _sk_fallback(sk, inp, phen.arity)
            if not resolved:
                unresolved += 1
                continue
            fallback += 1
        if value != truth:
            mismatched += 1
    return {"checked": checked, "mismatched": mismatched, "unresolved": unresolved, "fallback": fallback,
            "correct": checked > 0 and mismatched == 0 and unresolved == 0}


class Scorer:
    def __init__(self, world, rec):
        self.world = world
        self.atoms = rec["atoms"]
        self._memo = {}
        self._cache = {}

    def score_tree(self, pid, tree):
        k = (pid, repr(tree))
        if k not in self._cache:
            sk, leaves = expand_sk(self.atoms, tree, self._memo)
            if sk is None:
                self._cache[k] = {"correct": False, "too_large": True, "leaves": leaves,
                                  "checked": 0, "mismatched": 0, "unresolved": 1, "fallback": 0}
            else:
                res = check_explanation(self.world.phenomena[pid], sk)
                res["leaves"] = leaves
                self._cache[k] = res
        return self._cache[k]


def score_lifetime(world, rec):
    sc = Scorer(world, rec)
    final = []
    for p in rec["phenomena"]:
        if p["status"] == "established":
            r = sc.score_tree(p["pid"], p["explanation_tree"])
            final.append({"pid": p["pid"], **r})
    establish_events = []
    for ev in rec["events"]:
        if ev["type"] == "establish":
            r = sc.score_tree(ev["pid"], ev["tree"])
            establish_events.append({"pid": ev["pid"], "eid": ev["eid"], "period": ev["period"],
                                     "correct": r["correct"], "false": r["mismatched"] > 0})
    correct_final = sorted(f["pid"] for f in final if f["correct"])
    wrong_final = sorted(f["pid"] for f in final if f["mismatched"] > 0)
    unresolved_final = sorted(f["pid"] for f in final if not f["correct"] and f["mismatched"] == 0)
    levels = {p.pid: p.level for p in world.phenomena}
    return {
        "correct_final": correct_final,
        "n_correct_final": len(correct_final),
        "wrong_final": wrong_final,
        "n_wrong_final": len(wrong_final),
        "unresolved_final": unresolved_final,
        "n_fallback_inputs_final": sum(f.get("fallback", 0) for f in final),
        "n_establish_events": len(establish_events),
        "n_false_establish_events": sum(1 for e in establish_events if e["false"]),
        "n_unresolved_establish_events": sum(1 for e in establish_events if not e["correct"] and not e["false"]),
        "n_retractions": sum(1 for e in rec["events"] if e["type"] == "retract"),
        "final_detail": final,
        "establish_events": establish_events,
        "correct_levels": sorted(levels[p] if levels[p] is not None else 99 for p in correct_final),
        "atom_correct": {
            k: any(sc.score_tree(pid, m["tree"])["correct"] for pid in m["pids"])
            for k, m in rec["atoms"].items() if m["source"] == "explanation"
        },
    }


def parent_links(world, core):
    """Experimenter-side (uses the evaluator-only derivation graph): for each open derived
    phenomenon, the acquired library atoms that currently explain its established parents;
    phenomena with none are omitted."""
    lib = set(core.library)
    by_parent = {q: core.expl[q] for q in range(core.n)
                 if core.status[q] == "established" and core.expl[q] in lib
                 and core.atom_meta[core.expl[q]]["source"] == "explanation"}
    links = {}
    for p in world.phenomena:
        if not p.parents or core.status[p.pid] == "established":
            continue
        hit = {by_parent[q.pid] for q in p.parents if q.pid in by_parent}
        if hit:
            links[p.pid] = hit
    return links


def parent_atoms(world, core):
    """PGC-004 selection: open derived phenomena with a parent link ("eligible") and all their
    parent atoms."""
    links = parent_links(world, core)
    return sorted(links), set().union(*links.values())


SPLIT_TOLERANCE = 0.35


def tree_depth(t):
    return 1 + max(tree_depth(x) for x in t) if isinstance(t, list) else 0


def _rel(x, y):
    m = max(x, y)
    return abs(x - y) / m if m else 0.0


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def parent_split(world, core, tolerance=SPLIT_TOLERANCE):
    """PGC-005 experimenter-side split (uses the evaluator-only derivation graph and levels).
    Every parent atom goes to half A, half B or neither; targets_A (targets_B) are the open
    derived phenomena all of whose parent links lie in A (B). Among assignments with both target
    groups non-empty, take the most targets whose largest relative imbalance over eight measures
    is at most `tolerance`; if none is, the smallest largest imbalance ("fallback"). Remaining
    ties go to the smaller (A, B) in sorted atom order; A always holds the smallest atom of A | B."""
    links = parent_links(world, core)
    parents = sorted(set().union(*links.values()))
    idx = {a: i for i, a in enumerate(parents)}
    link_mask = {p: sum(1 << idx[a] for a in s) for p, s in links.items()}
    expl = {e for e in core.expl if e is not None}
    hyps = []
    for e in sorted({e for c in core.cands for e in c} - expl):
        m = sum(1 << idx[a] for a in parents if core.built_on(e, {a}, 1 << core.atom_bit[a]))
        if m:
            hyps.append((m, core.size_now[e], tree_depth(core.tree(e))))
    size = [core.atom_meta[a]["size_at_promotion"] for a in parents]

    def level(p):
        ph = world.phenomena[p]
        return ph.level if ph.level is not None else HIER_LEVEL_HORIZON[ph.arity] + 1

    best = None
    for assign in itertools.product((0, 1, 2), repeat=len(parents)):
        am = sum(1 << i for i, g in enumerate(assign) if g == 1)
        bm = sum(1 << i for i, g in enumerate(assign) if g == 2)
        if not am or not bm or (am & -am) > (bm & -bm):
            continue
        ta = sorted(p for p, m in link_mask.items() if m & ~am == 0)
        tb = sorted(p for p, m in link_mask.items() if m & ~bm == 0)
        if not ta or not tb:
            continue
        a_atoms = [parents[i] for i in range(len(parents)) if am >> i & 1]
        b_atoms = [parents[i] for i in range(len(parents)) if bm >> i & 1]
        ha = [h for h in hyps if h[0] & am]
        hb = [h for h in hyps if h[0] & bm]
        imbalance = {
            "atoms": _rel(len(a_atoms), len(b_atoms)),
            "atom_size": _rel(sum(size[idx[a]] for a in a_atoms), sum(size[idx[a]] for a in b_atoms)),
            "hypotheses": _rel(len(ha), len(hb)),
            "hypothesis_size": _rel(_mean([h[1] for h in ha]), _mean([h[1] for h in hb])),
            "hypothesis_depth": _rel(_mean([h[2] for h in ha]), _mean([h[2] for h in hb])),
            "targets": _rel(len(ta), len(tb)),
            "target_level": _rel(_mean([level(p) for p in ta]), _mean([level(p) for p in tb])),
            "target_depth": _rel(_mean([world.phenomena[p].depth for p in ta]),
                                 _mean([world.phenomena[p].depth for p in tb])),
        }
        worst = max(imbalance.values())
        n = len(ta) + len(tb)
        key = ((0, -n, worst) if worst <= tolerance else (1, worst, -n)) + (a_atoms, b_atoms)
        if best is None or key < best[0]:
            best = (key, {"A": a_atoms, "B": b_atoms, "targets_A": ta, "targets_B": tb,
                          "hypotheses_A": len(ha), "hypotheses_B": len(hb), "imbalance": imbalance,
                          "fallback": worst > tolerance})
    split = best[1] if best else {"A": [], "B": [], "targets_A": [], "targets_B": [],
                                  "hypotheses_A": 0, "hypotheses_B": 0, "imbalance": None, "fallback": None}
    scored = set(split["targets_A"]) | set(split["targets_B"])
    return {"tolerance": tolerance, "parent_links": {str(p): sorted(s) for p, s in sorted(links.items())},
            "parent_atoms": parents, "kept": [a for a in parents if a not in split["A"] and a not in split["B"]],
            "unscored": sorted(set(links) - scored), "no_split": best is None, **split}


def _truth_table(phen):
    dom = UNARY_DOMAIN if phen.arity == 1 else BINARY_DOMAIN
    return {inp: (phen.truth(inp) if phen.arity == 1 else phen.truth(*inp)) for inp in dom}


def necessity_analysis(world, core, eval_cap=60000):
    """For each explanation atom a, first constructed in period q with size k from acquired
    parents P, and each b in P: search library(q) minus b, with the Core's own screening rule,
    for any construction correct on the full probe domain. DL-necessity: none of size <= k.
    Frontier-necessity: none of size <= period q's started enumeration size. A search that
    exhausts eval_cap is undetermined, never necessary. Defined for size order only."""
    if core.cfg.order != "size":
        raise ValueError("necessity analysis is defined for size order")
    rec_atoms = core.atom_meta
    prim = {e for e, m in rec_atoms.items() if m["source"] == "primitive"}
    logs = {lg["period"]: lg for lg in core.period_logs}
    order = list(core.library)
    sub = core.sub
    analysis_start = sub.evals
    results = {}
    for a in order:
        m = rec_atoms[a]
        if m["source"] != "explanation":
            continue
        q = m["first_period"]
        lib_q = [e for e in order if e in prim or rec_atoms[e]["period"] < q]
        acquired_parents = list(m["first_parents"])
        kappa = m["first_size"]
        frontier = max(logs[q]["started_cost"], kappa)
        phen = world.phenomena[m["pid"]]
        table = _truth_table(phen)
        per_parent = {}
        for b in acquired_parents:
            lib = [e for e in lib_q if e != b]
            found, size, hit = _search_correct(core, lib, kappa, table, phen.arity, eval_cap)
            entry = {"dl_found_size": size, "dl_necessary": not found and not hit, "dl_undetermined": hit}
            if found:
                entry.update(frontier_necessary=False, frontier_undetermined=False, frontier_found_size=size)
            elif hit:
                entry.update(frontier_necessary=False, frontier_undetermined=True, frontier_found_size=None)
            else:
                f_found, f_size, f_hit = _search_correct(core, lib, frontier, table, phen.arity, eval_cap)
                entry.update(frontier_necessary=not f_found and not f_hit,
                             frontier_undetermined=f_hit, frontier_found_size=f_size)
            per_parent[str(b)] = entry
        results[str(a)] = {"pid": m["pid"], "first_period": q, "promotion_period": m["period"],
                           "first_size": kappa, "frontier": frontier, "parents": per_parent}

    def depths(flag):
        memo = {}

        def d(a):
            if a not in memo:
                memo[a] = 1
                best = 1
                for b, v in results[a]["parents"].items():
                    if v[flag] and b in results:
                        best = max(best, 1 + d(b))
                memo[a] = best
            return memo[a]

        return {a: d(a) for a in results}

    dl_depth = depths("dl_necessary")
    fr_depth = depths("frontier_necessary")
    for a in results:
        results[a]["dl_depth"] = dl_depth[a]
        results[a]["frontier_depth"] = fr_depth[a]
    return {"atoms": results, "extra_evals": sub.evals - analysis_start}


def _search_correct(core, lib, frontier, table, arity, eval_cap):
    sub = core.sub
    start_evals = sub.evals
    pred = core.out_u if arity == 1 else core.out_b
    by_size = {1: list(dict.fromkeys(lib))}
    seen = set(by_size[1])
    screen_inp = core.battery[arity][0]
    rest = [(k, v) for k, v in table.items() if k != screen_inp]

    def ok(e):
        if pred(e, screen_inp, numeric=False) != table[screen_inp]:
            return False
        for inp, y in rest:
            if pred(e, inp) != y:
                return False
        return True

    for e in by_size[1]:
        if ok(e):
            return True, 1, False
    for s in range(2, frontier + 1):
        new = []
        for i in range(1, s):
            for f in by_size[i]:
                for a in by_size[s - i]:
                    if sub.evals - start_evals > eval_cap:
                        return False, None, True
                    r = sub.apply(f, a)
                    if r is None or r in seen:
                        continue
                    seen.add(r)
                    new.append(r)
                    if ok(r):
                        return True, s, False
        by_size[s] = new
    return False, None, False
