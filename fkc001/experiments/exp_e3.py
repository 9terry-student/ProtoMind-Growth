"""E3: does accumulated knowledge make discovery in a NEW region cheaper?
Knowledge states K_t are E1 snapshots (t = fraction of the E1 budget) or the empty
state (cold).  Each state explores only the unexplored level m* for a fixed budget."""
import json
import os

from fkc001.core.agent import Agent
from fkc001.core.instances import make_prims
from fkc001.evaluator import gt
from fkc001.evaluator.assess import eval_seed
from fkc001.experiments.runner import RUNS

BUDGET = 40.0
WORLDS = ["IMP", "NAND", "T3_010112022", "R3_11", "T3_012120201"]
STATES = ["cold", 0.1, 0.25, 0.5, 1.0]


def jobs():
    out = []
    for i, w in enumerate(WORLDS):
        for s in range(3):
            for j, st in enumerate(STATES):
                out.append(dict(id=f"e3_{w}_s{s}_{st}", world=w, e1_seed_idx=s, state=st,
                                seed=1103401 + 15 * i + 5 * s + j, budget=BUDGET, cost=BUDGET))
    return out


def run(job):
    w = job["world"]
    k, prims = make_prims(w)
    mstar = 6 if k == 2 else 4
    if job["state"] == "cold":
        snap = dict(concepts=[], laws=[], frac=0.0, t=0.0, levels={})
    else:
        with open(os.path.join(RUNS, "e1", f"e1_{w}_s{job['e1_seed_idx']}.json"), encoding="utf-8") as f:
            r = json.load(f)
        snap = [s for s in r["snapshots"] if s["frac"] == job["state"]][0]
    ag = Agent.from_snapshot(k, prims, snap, seed=job["seed"], cfg=dict(m_max=mstar, closure_cap=400))
    n_ax0 = len(ag.th.axioms())
    before = gt.canonicity(snap, k, prims, mstar, 2000, 10, eval_seed(w, mstar))
    res = ag.probe_level(mstar, job["budget"])
    after_snap = ag.snapshot(1.0)
    after = gt.canonicity(after_snap, k, prims, mstar, 2000, 10, eval_seed(w, mstar))
    sound = gt.soundness_audit(after_snap, k, prims)
    return dict(mstar=mstar, axioms_before=n_ax0, before=before, after=after, probe=res, soundness=sound)
