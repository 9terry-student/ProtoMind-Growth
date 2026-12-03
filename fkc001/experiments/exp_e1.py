"""E1: autonomous development on every pre-registered instance (FULL agent)."""
from fkc001.experiments.common import INSTANCES, develop

BUDGET = 300.0


def jobs():
    out = []
    for i, w in enumerate(INSTANCES):
        for s in range(3):
            out.append(dict(id=f"e1_{w}_s{s}", world=w, seed=1103101 + 3 * i + s, budget=BUDGET, cost=BUDGET))
    return out


def run(job):
    return develop(job["world"], job["seed"], job["budget"])
