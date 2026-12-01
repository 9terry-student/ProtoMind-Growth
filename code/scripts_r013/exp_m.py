"""R13-M (main, pre-registered): hidden-atom natural chains. Do knowledge-about-knowledge (factorisation into concepts,
generative schema, revisions) let a Core accumulate learning ability when primitive factors are never observed directly?
Chains 984101-984112, one universe each (worlds13 physics), 6 lives x 2 episodes, 4 tasks per life from hidden_tree
(depth 2-3 compositions, latches with delayed gates; no curriculum). Arms: kal, kal_flat, kal_norev, kal_rand, fresh,
fresh_n4, rkl2 (see chain13). Metrics per life: NMSE_y, formation, CPU (formation + consolidation), novelty of each task
(EVALUATOR_ONLY), concept audit (EVALUATOR_ONLY), consolidation events and library code length."""
from chain13 import run_chain
from worlds13 import Universe13, hidden_tree
import numpy as np

ROOTS = list(range(984101, 984113)); LIVES = 6
ARMS = ("kal", "kal_flat", "kal_norev", "kal_rand", "fresh", "fresh_n4", "rkl2")


def tasks(root, g):
    r = np.random.default_rng([root, 20, g]); return [hidden_tree(r) for _ in range(4)]


def run(job):
    return run_chain(job, LIVES, tasks, lambda root, g: Universe13(root))


def jobs():
    return [dict(id=f"m_{arm}_{root}", root=root, arm=arm) for root in ROOTS for arm in ARMS]
