"""S1-R (R013-R direct comparison, DEV data replay): chains 984401-984410, 7 lives x 2 episodes; lives 3-4 delta + 2
(partial change), lives 5-6 back (recovery). Injection arms: 3 corrupted borrowed cells at the start of life 1."""
from chainf import run_chain_lcn
from worlds_f014o import Universe13, hidden_tree
import numpy as np

ROOTS = list(range(984401, 984411)); LIVES = 7
ARMS = ("lcn", "lcn_fresh", "lcn_noctx", "lcn_inj", "lcn_nolineage_inj", "lcn_nocredit_inj")


def tasks(root, g):
    r = np.random.default_rng([root, 20, g]); return [hidden_tree(r) for _ in range(4)]


def uni(root, g):
    return Universe13(root, delta_shift=2 if g in (3, 4) else 0)


def run(job):
    return run_chain_lcn(job, LIVES, tasks, uni, inj_life=1)


def jobs():
    return [dict(id=f"s1r_{arm}_{root}", root=root, arm=arm, cap_s=700) for arm in ARMS for root in ROOTS]
