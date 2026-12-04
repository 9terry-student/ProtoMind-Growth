"""Shared definitions of the FKC-002 experiments (pre-registered in fkc002/registry/)."""
import numpy as np

from fkc001.core.agent import Agent as Agent1
from fkc001.core.instances import make_prims
from fkc002.core.agent import Agent as Agent2
from fkc002.evaluator.assess import assess

TWO = ["AND", "XOR", "IMP", "NAND", "NOR", "IMPF"]
THREE = {"Z3": "T3_012120201", "SQUAG": "T3_021210102", "MIN3": "T3_000011012",
         "RPS": "T3_010112022", "R3_11": "R3_11", "R3_12": "R3_12",
         "MURSKII": "T3_000001022", "R3_21": "R3_21", "R3_22": "R3_22"}
INSTANCES = TWO + list(THREE.values())
ALIAS = {v: k for k, v in THREE.items()}
ALIAS.update({w: w for w in TWO})
PERM = (1, 2, 0)                     # relabelling used for isomorphic copies (E5)


def relabel(world):
    """Isomorphic copy of a 3-element table under PERM: T'[p(a)][p(b)] = p(T[a][b])."""
    k, prims = make_prims(world)
    t = np.array(prims[0][2])
    out = np.zeros((3, 3), dtype=int)
    for a in range(3):
        for b in range(3):
            out[PERM[a], PERM[b]] = PERM[t[a, b]]
    return "T3_" + "".join(str(x) for x in out.reshape(-1))


FKC2_CONDITIONS = {
    "FKC2": {},
    "QS": dict(generalize=False, certify_models=False, abstraction=False, schemas=False,
               diagnose=False, compact=False, curriculum="fixed"),
    "NO_MODELS": dict(certify_models=False),
    "NO_DEDUCE": dict(deduce=False),
    "NO_DIAG": dict(diagnose=False),
    "CONT": dict(stop_on_stagnation=False),
    "NO_RESTART": dict(restart_every_s=1e9, final_cmp_s=0.0),
    "FOLD": dict(concept_mode="fold"),
    "UNFOLD": dict(concept_mode="unfold"),
    "NO_CONCEPT": dict(abstraction=False),
}


def new_agent(cond, world, seed, cfg=None):
    k, prims = make_prims(world)
    c = dict(cfg or {})
    if cond == "FKC1":
        return Agent1(k, prims, seed=seed, cfg=c), "FKC1"
    c2 = dict(FKC2_CONDITIONS[cond])
    c2.update(c)
    return Agent2(k, prims, seed=seed, cfg=c2), "FKC2"


def develop(world, cond, seed, budget, cfg=None, snapshots=(0.5, 1.0), full_at=1.0):
    c = dict(cfg or {})
    c["snapshots"] = snapshots
    ag, kind = new_agent(cond, world, seed, c)
    summ = ag.run(budget)
    evals = [assess(sn, world, kind, full=True) for sn in ag.snaps if sn["frac"] == full_at]
    return dict(summary=summ, log=ag.log[-400:], snapshots=ag.snaps, evals=evals, agent=kind,
                gaplog=getattr(ag, "gaplog", [])[-2000:])
