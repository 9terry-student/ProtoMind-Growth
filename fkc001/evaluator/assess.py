"""EVALUATOR_ONLY: assessment of one knowledge snapshot (called after a run ends;
nothing here is visible to the agent while it learns)."""
import time

import numpy as np

from fkc001.core.bank import Bank
from fkc001.core.egraph import derivable
from fkc001.core.instances import make_prims
from fkc001.evaluator import gt

GRID = {2: [3, 4, 5, 6, 7], 3: [2, 3, 4]}


def eval_seed(world, m, base=1103900):
    # fixed evaluation seeds from the registered range; identical across conditions
    h = sum((i + 1) * ord(c) for i, c in enumerate(world))
    return base + (h * 7 + m) % 97


def basis_deductive(snap, k, prims, world, node_limit=3000, iters=8):
    """Does the agent's AXIOM set prove each known basis identity (bounded e-graph)?"""
    ax = gt.KNOWN_BASES.get(world) or gt._bool_macros(world)
    if not ax:
        return None
    bank, w, th = gt.rebuild(snap, k, prims)
    symmap = {name: sym for sym, name, _ in w.prims}
    laws = [(bank.from_nested(L["lhs"]), bank.from_nested(L["rhs"]))
            for L in snap["laws"] if L["active"] and L.get("kind", "axiom") == "axiom"]
    res = []
    for l, r in ax:
        lt, rt = gt.parse(l, bank, symmap), gt.parse(r, bank, symmap)
        res.append(bool(derivable(bank, laws, lt, rt, node_limit, iters, 200000)))
    return dict(proved=sum(res), size=len(res))


def assess(snap, world, n_terms=3000, smax=10, full=True):
    t0 = time.process_time()
    k, prims = make_prims(world)
    out = dict(world=world, frac=snap["frac"], t=snap["t"])
    out["soundness"] = gt.soundness_audit(snap, k, prims)
    laws = snap["laws"]
    out["n_laws"] = sum(1 for L in laws if L["active"])
    out["n_axioms"] = sum(1 for L in laws if L["active"] and L.get("kind", "axiom") == "axiom")
    out["n_axioms_nondef"] = sum(1 for L in laws if L["active"] and L.get("kind", "axiom") == "axiom"
                                 and L["origin"] != "def")
    out["n_concepts"] = len(snap["concepts"])
    out["concept_names"] = [gt.name_concept(c, k) for c in snap["concepts"]]
    canon = {}
    for m in GRID[k]:
        canon[m] = gt.canonicity(snap, k, prims, m, n_terms, smax, eval_seed(world, m))
    out["canon"] = canon
    out["certified_levels"] = [int(m) for m, L in snap["levels"].items() if L["certified"]]
    # P0: a certified level must be canonical on the evaluation sample
    out["p0_cert_canonical"] = all(
        canon[int(m)]["PC"] in (None, 1.0) for m in out["certified_levels"] if int(m) in canon)
    if full:
        out["basis_nf"] = gt.basis_check(snap, k, prims, world)
        out["basis_deductive"] = basis_deductive(snap, k, prims, world)
        if k == 2:
            ms0 = gt.min_sizes(k, prims, [], 3, smax=12)
            ms1 = gt.min_sizes(k, prims, snap["concepts"], 3, smax=12)
            out["capability_m3"] = dict(
                reach_prim=len(ms0), reach_vocab=len(ms1),
                mean_size_prim=float(np.mean(list(ms0.values()))),
                mean_size_vocab=float(np.mean([ms1[t] for t in ms0 if t in ms1])) if ms1 else None,
                within4_prim=sum(1 for v in ms0.values() if v <= 4),
                within4_vocab=sum(1 for v in ms1.values() if v <= 4))
    out["eval_cpu"] = round(time.process_time() - t0, 2)
    return out
