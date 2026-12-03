"""Shared definitions for the FKC-001 experiments (pre-registered in registry/)."""
from fkc001.core.agent import Agent
from fkc001.core.instances import make_prims
from fkc001.evaluator.assess import assess

TWO = ["AND", "XOR", "IMP", "NAND", "NOR", "IMPF"]
THREE = {"Z3": "T3_012120201", "SQUAG": "T3_021210102", "MIN3": "T3_000011012",
         "RPS": "T3_010112022", "R3_11": "R3_11", "R3_12": "R3_12"}
INSTANCES = TWO + list(THREE.values())
ALIAS = {v: k for k, v in THREE.items()}
ALIAS.update({w: w for w in TWO})

CONDITIONS = {
    "FULL": {},
    "NO_GEN": dict(generalize=False),
    "NO_EGRAPH": dict(use_egraph=False),
    "NO_CONCEPT": dict(abstraction=False),
    "NO_SCHEMA": dict(schemas=False),
    "FIXED_CURR": dict(curriculum="fixed"),
    "NONNEG": dict(curriculum="nonneg"),
    "NO_INHERIT": dict(inherit_reps=False),
}


def develop(world, seed, budget, cfg=None, snapshots=(0.1, 0.25, 0.5, 1.0), eval_fracs=(0.25, 0.5, 1.0)):
    k, prims = make_prims(world)
    c = dict(cfg or {})
    c["snapshots"] = snapshots
    ag = Agent(k, prims, seed=seed, cfg=c)
    summ = ag.run(budget)
    evals = []
    for sn in ag.snaps:
        if sn["frac"] in eval_fracs:
            evals.append(assess(sn, world, n_terms=3000, full=(sn["frac"] == 1.0)))
    return dict(summary=summ, log=ag.log, snapshots=ag.snaps, evals=evals,
                concepts=[dict(name=c_["name"], arity=c_["arity"], body=ag.bank.show(ag.bank.from_nested(c_["body"])),
                               t=c_["t"]) for c_ in ag.concepts],
                axioms=[(ag.bank.show(l.lhs), ag.bank.show(l.rhs), l.origin, round(l.t, 2))
                        for l in ag.th.axioms()][:400])
