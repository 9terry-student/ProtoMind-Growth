"""R1 exploratory follow-up (registry/FKC002_FOLLOWUP_R1.json, registered after the
confirmatory results): FKC2 that keeps the diagnosis and its memory routing but does not
stop on STAGNATION_RECOGNIZED (CONT); it still stops when every level is certified or sampled.  Paired by seed with the E1 FKC2 (FULL) and QS
runs.  9 instances x 3 seeds x 120 s."""
from fkc002.experiments.common import INSTANCES, develop

RICH = ["IMP", "IMPF", "NAND", "NOR", "R3_11", "R3_12"]
NEW = ["T3_000001022", "R3_21", "R3_22"]
WORLDS = RICH + NEW
BUDGET = 120.0


def jobs():
    out = []
    for w in WORLDS:
        i = INSTANCES.index(w)
        for s in range(3):
            seed = 1104100 + 10 * i + s          # same seed as the E1 runs of this instance
            out.append(dict(id=f"r1_{w}_CONT_s{s}", world=w, cond="CONT", seed=seed,
                            budget=BUDGET, cost=BUDGET))
    return out


def run(job):
    return develop(job["world"], job["cond"], job["seed"], job["budget"])
