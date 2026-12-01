"""R13-MS (EXPLORATORY, post hoc, D13-11): the M hidden-atom chains (same roots 984101-984112, same data) with strict
confirmation (arm kal_strict); compared pairwise with M's kal / fresh / kal_rand runs (concept precision and accumulation)."""
from chain13 import run_chain
from exp_m import tasks, ROOTS, LIVES
from worlds13 import Universe13

ARMS = ("kal_strict",)


def run(job):
    return run_chain(job, LIVES, tasks, lambda root, g: Universe13(root))


def jobs():
    return [dict(id=f"ms_{arm}_{root}", root=root, arm=arm) for root in ROOTS for arm in ARMS]
