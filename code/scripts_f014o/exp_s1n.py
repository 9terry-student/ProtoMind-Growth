"""S1-N (R013-N direct comparison, DEV data replay): no common physics values; every life another universe
(phys_root = root*100+50+g), chains 984301-984308, 6 lives x 2 episodes."""
from chainf import run_chain_lcn
from worlds_f014o import Universe13, hidden_tree
import numpy as np

ROOTS = list(range(984301, 984309)); LIVES = 6
ARMS = ("lcn", "lcn_fresh", "lcn_noctx")


def tasks(root, g):
    r = np.random.default_rng([root, 20, g]); return [hidden_tree(r) for _ in range(4)]


def run(job):
    return run_chain_lcn(job, LIVES, tasks, lambda root, g: Universe13(root, phys_root=root * 100 + 50 + g))


def jobs():
    return [dict(id=f"s1n_{arm}_{root}", root=root, arm=arm, cap_s=600) for arm in ARMS for root in ROOTS]
