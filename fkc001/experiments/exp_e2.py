"""E2: ablations at matched CPU budget."""
from fkc001.experiments.common import CONDITIONS, develop

BUDGET = 180.0
WORLDS = ["IMP", "NAND", "T3_010112022", "R3_11"]


def jobs():
    out = []
    for i, w in enumerate(WORLDS):
        for s in range(4):
            for cname in CONDITIONS:
                out.append(dict(id=f"e2_{w}_{cname}_s{s}", world=w, cond=cname,
                                seed=1103201 + 4 * i + s, budget=BUDGET, cost=BUDGET))
    return out


def run(job):
    return develop(job["world"], job["seed"], job["budget"], cfg=CONDITIONS[job["cond"]],
                   snapshots=(0.5, 1.0), eval_fracs=(1.0,))
