"""EXPLORATORY (post-hoc, not pre-registered) diagnostics of E1 snapshots.
D1 empty-theory baseline PC on the evaluation grid (same evaluation seeds).
D2 for semantically-equal pairs with different normal forms: does the agent's AXIOM set
   prove them (bounded e-graph)?  separates decision-procedure from deductive incompleteness.
D3 law statistics and theory growth over the E1 snapshots (memorisation regime indicators).
"""
import json
import os
from collections import defaultdict

import numpy as np

from fkc001.core.bank import Bank
from fkc001.core.egraph import derivable
from fkc001.core.instances import make_prims
from fkc001.core.world import Evaluator, World
from fkc001.evaluator import gt
from fkc001.evaluator.assess import GRID, eval_seed
from fkc001.experiments.common import ALIAS, INSTANCES
from fkc001.experiments.runner import RUNS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMPTY = dict(concepts=[], laws=[], levels={})


def d1():
    out = {}
    for w in INSTANCES:
        k, prims = make_prims(w)
        out[w] = {m: gt.canonicity(EMPTY, k, prims, m, 3000, 10, eval_seed(w, m))["PC"] for m in GRID[k]}
    return out


def failing_pairs(snap, k, prims, m, n_terms, seed, cap):
    bank, world, th = gt.rebuild(snap, k, prims)
    ev = Evaluator(World(k, prims), bank, m)
    rng = np.random.default_rng(seed)
    syms = [s for s, _, _ in World(k, prims).prims]
    groups = defaultdict(set)
    for _ in range(n_terms):
        t = gt.random_prim_term(bank, syms, rng, int(rng.integers(1, 11)), m)
        groups[ev.ev(t).tobytes()].add(th.nf(t))
    pairs = []
    for v in groups.values():
        v = sorted(v, key=lambda x: (bank.weight[x], x))
        for b in v[1:]:
            pairs.append((v[0], b))
    rng.shuffle(pairs)
    return bank, pairs[:cap], len(pairs)


def d2(cases):
    out = {}
    for w, m in cases:
        k, prims = make_prims(w)
        with open(os.path.join(RUNS, "e1", f"e1_{w}_s0.json"), encoding="utf-8") as f:
            snap = json.load(f)["snapshots"][-1]
        bank, pairs, n_all = failing_pairs(snap, k, prims, m, 1500, 1103990, 25)
        axioms = [(bank.from_nested(L["lhs"]), bank.from_nested(L["rhs"])) for L in snap["laws"]
                  if L["active"] and L.get("kind", "axiom") == "axiom"]
        proved = [bool(derivable(bank, axioms, a, b, 3000, 8, 200000)) for a, b in pairs]
        out[f"{w}|m{m}"] = dict(failing_pairs=n_all, tested=len(pairs), proved_by_axioms=sum(proved),
                                examples=[(bank.show(a), bank.show(b), p) for (a, b), p in list(zip(pairs, proved))[:4]])
    return out


def d3():
    out = {}
    for w in INSTANCES:
        p = os.path.join(RUNS, "e1", f"e1_{w}_s0.json")
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        k, prims = make_prims(w)
        growth = []
        for sn in r["snapshots"]:
            ax = [L for L in sn["laws"] if L["active"] and L.get("kind", "axiom") == "axiom" and L["origin"] != "def"]
            growth.append((sn["frac"], sn["t"], len(ax)))
        sn = r["snapshots"][-1]
        bank, world, th = gt.rebuild(sn, k, prims)
        nv, sz = [], []
        for L in sn["laws"]:
            if L["active"] and L.get("kind", "axiom") == "axiom" and L["origin"] != "def":
                l, rr = bank.from_nested(L["lhs"]), bank.from_nested(L["rhs"])
                nv.append(bin(bank.vmask[l] | bank.vmask[rr]).count("1"))
                sz.append(bank.size[l] + bank.size[rr])
        st = r["summary"]["stats"]
        out[w] = dict(growth=growth, axiom_vars_mean=float(np.mean(nv)) if nv else None,
                      axiom_vars_hist={int(v): int(c) for v, c in zip(*np.unique(nv, return_counts=True))} if nv else {},
                      axiom_size_mean=float(np.mean(sz)) if sz else None,
                      gen_accept_rate=st.get("gen_accept", 0) / max(st.get("gen_accept", 0) + st.get("gen_refuted", 0), 1),
                      first_axioms=r["axioms"][:12])
    return out


def main():
    res = dict(D1_empty_theory_PC=d1(),
               D2_failing_pairs=d2([("T3_021210102", 4), ("T3_010112022", 4), ("NAND", 3), ("IMP", 6), ("R3_11", 3)]),
               D3_law_statistics=d3())
    with open(os.path.join(ROOT, "results", "diagnostics_exploratory.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=str)
    print("ok")


if __name__ == "__main__":
    main()
