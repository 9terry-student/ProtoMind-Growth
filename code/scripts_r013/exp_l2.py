"""R13-L2 (pre-registered): R012-L style natural chains with new roots (984201-984212): random_tree depth 1-3 tasks
(primitives can appear), 6 lives x 2 episodes. Arms kal, fresh, fresh_n4, rkl2. Re-tests R012's open result
(carry/fresh 1.086 UNRESOLVED) with the knowledge-algebra learner."""
from chain13 import run_chain
from worlds13 import Universe13, random_tree
import numpy as np

ROOTS = list(range(984201, 984213)); LIVES = 6
ARMS = ("kal", "fresh", "fresh_n4", "rkl2")


def tasks(root, g):
    r = np.random.default_rng([root, 20, g]); return [random_tree(r, int(r.integers(1, 4))) for _ in range(4)]


def run(job):
    return run_chain(job, LIVES, tasks, lambda root, g: Universe13(root))


def jobs():
    return [dict(id=f"l2_{arm}_{root}", root=root, arm=arm) for root in ROOTS for arm in ARMS]
