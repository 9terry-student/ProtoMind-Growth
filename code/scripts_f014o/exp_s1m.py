"""S1-M (R013-M direct comparison, DEV data replay): hidden-atom natural chains, chains 984101-984112, 6 lives x 2 episodes,
4 hidden_tree tasks per life (identical worlds / tasks / episodes to R13-M). LCN-0 arms (chainf). R013 RKL-3 results are
read from runs_r013 (read-only) for the cross-learner comparison."""
from chainf import run_chain_lcn
from worlds_f014o import Universe13, hidden_tree
import numpy as np

ROOTS = list(range(984101, 984113)); LIVES = 6
ARMS = ("lcn", "lcn_fresh", "lcn_rand", "lcn_nojoint", "lcn_noctx", "lcn_nolineage", "lcn_nocredit")


def tasks(root, g):
    r = np.random.default_rng([root, 20, g]); return [hidden_tree(r) for _ in range(4)]


def run(job):
    return run_chain_lcn(job, LIVES, tasks, lambda root, g: Universe13(root))


def jobs():
    return [dict(id=f"s1m_{arm}_{root}", root=root, arm=arm, cap_s=600) for arm in ARMS for root in ROOTS]
