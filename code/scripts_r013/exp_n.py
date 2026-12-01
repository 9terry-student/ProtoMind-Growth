"""R13-N (pre-registered negative control): NO common structure. Every life is a different universe (physics drawn from
a derived stream root*100+50+g), hidden_tree tasks, 6 lives x 2 episodes, chains 984301-984308. A Core that forms shared
concepts here forms false common principles. Arms kal, fresh, rkl2."""
from chain13 import run_chain
from worlds13 import Universe13, hidden_tree
import numpy as np

ROOTS = list(range(984301, 984309)); LIVES = 6
ARMS = ("kal", "fresh", "rkl2")


def tasks(root, g):
    r = np.random.default_rng([root, 20, g]); return [hidden_tree(r) for _ in range(4)]


def run(job):
    return run_chain(job, LIVES, tasks, lambda root, g: Universe13(root, phys_root=root * 100 + 50 + g))


def jobs():
    return [dict(id=f"n_{arm}_{root}", root=root, arm=arm) for root in ROOTS for arm in ARMS]
