"""R13-R (pre-registered): revision, falsification propagation and trust. Chains 984401-984410, 7 lives x 2 episodes,
hidden_tree tasks. Lives 0-2 in the chain's universe U; lives 3-4 in U with delta + 2 (partial change: only the transport
delay changes); lives 5-6 back in U (temporary inapplicability -> recovery). Injection arms: corrupted knowledge
(conf 0) injected at the start of life 1. Arms kal, kal_norev, fresh, rkl2, kal_inj, rkl2_inj."""
from chain13 import run_chain
from worlds13 import Universe13, hidden_tree
import numpy as np

ROOTS = list(range(984401, 984411)); LIVES = 7
ARMS = ("kal", "kal_norev", "fresh", "rkl2", "kal_inj", "rkl2_inj")


def tasks(root, g):
    r = np.random.default_rng([root, 20, g]); return [hidden_tree(r) for _ in range(4)]


def uni(root, g):
    return Universe13(root, delta_shift=2 if g in (3, 4) else 0)


def run(job):
    return run_chain(job, LIVES, tasks, uni, inj_life=1)


def jobs():
    return [dict(id=f"r_{arm}_{root}", root=root, arm=arm) for root in ROOTS for arm in ARMS]
