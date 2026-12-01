"""R13-RS (EXPLORATORY, post hoc, D13-11): the R chains (same roots 984401-984410, same lives, tasks, data and injection) with
STRICT confirmation (a used concept is confirmed only if its re-estimated value agrees; otherwise a counterexample).
Designed after seeing R (injected concepts were used in 38% of their lives and retired in 1/10 chains). Arms kal_strict,
kal_strict_inj; compared pairwise with R's kal / kal_inj / fresh / kal_norev runs."""
from chain13 import run_chain
from exp_r import tasks, uni, ROOTS, LIVES

ARMS = ("kal_strict", "kal_strict_inj")


def run(job):
    return run_chain(job, LIVES, tasks, uni, inj_life=1)


def jobs():
    return [dict(id=f"rs_{arm}_{root}", root=root, arm=arm) for root in ROOTS for arm in ARMS]
