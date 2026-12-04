"""E1 development at matched CPU: FKC2 vs FKC1 (frozen FKC-001 agent) vs QS (QuickSpec-like
analogue: same completion machinery, raw gap equations, no generalisation, no imagined
worlds, no concepts, no diagnosis, round-robin levels).  15 instances x 3 seeds x 120 s."""
from fkc002.experiments.common import INSTANCES, develop

CONDS = ["FKC2", "FKC1", "QS"]
BUDGET = 120.0


def jobs():
    out = []
    for i, w in enumerate(INSTANCES):
        for s in range(3):
            seed = 1104100 + 10 * i + s
            for cond in CONDS:
                out.append(dict(id=f"e1_{w}_{cond}_s{s}", world=w, cond=cond, seed=seed,
                                budget=BUDGET, cost=BUDGET))
    return out


def run(job):
    return develop(job["world"], job["cond"], job["seed"], job["budget"])
