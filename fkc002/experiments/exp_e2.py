"""E2 mechanism ablations of FKC2 (paired with the E1 FKC2 runs by seed; the E1 FKC2 runs
are the FULL condition).  5 instances x 7 conditions x 3 seeds x 120 s."""
from fkc002.experiments.common import INSTANCES, develop

WORLDS = ["IMP", "NAND", "T3_010112022", "R3_11", "T3_012120201"]
CONDS = ["NO_MODELS", "NO_DEDUCE", "NO_DIAG", "NO_RESTART", "FOLD", "UNFOLD", "NO_CONCEPT"]
BUDGET = 120.0


def jobs():
    out = []
    for w in WORLDS:
        i = INSTANCES.index(w)
        for s in range(3):
            seed = 1104100 + 10 * i + s          # same seed as the E1 FKC2 run (paired)
            for cond in CONDS:
                out.append(dict(id=f"e2_{w}_{cond}_s{s}", world=w, cond=cond, seed=seed,
                                budget=BUDGET, cost=BUDGET))
    return out


def run(job):
    return develop(job["world"], job["cond"], job["seed"], job["budget"])
