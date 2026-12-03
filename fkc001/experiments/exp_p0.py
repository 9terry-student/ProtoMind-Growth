"""P0: machine checks of the pipeline on short runs (soundness, certification theorem,
determinism of the evaluation)."""
from fkc001.core.agent import Agent
from fkc001.core.instances import make_prims
from fkc001.evaluator.assess import assess

WORLDS = ["AND", "XOR", "T3_012120201", "IMP", "NAND"]


def jobs():
    return [dict(id=f"p0_{w}", world=w, seed=1103001 + i, budget=20.0, cost=20)
            for i, w in enumerate(WORLDS)]


def run(job):
    k, prims = make_prims(job["world"])
    ag = Agent(k, prims, seed=job["seed"], cfg=dict(snapshots=(1.0,)))
    summ = ag.run(job["budget"])
    ev = assess(ag.snaps[-1], job["world"], n_terms=1500)
    return dict(summary=summ, eval=ev)
