"""DEV calibration chains on dev seeds 988001-988030 (excluded from reported results): M-like, R-like (+inj), N-like."""
from chainf import run_chain_lcn
from worlds_f014o import Universe13, hidden_tree
import numpy as np


def tasks(root, g):
    r = np.random.default_rng([root, 20, g]); return [hidden_tree(r) for _ in range(4)]


def run(job):
    k = job["kind"]
    if k == "m":
        return run_chain_lcn(job, 6, tasks, lambda root, g: Universe13(root))
    if k == "r":
        return run_chain_lcn(job, 7, tasks, lambda root, g: Universe13(root, delta_shift=2 if g in (3, 4) else 0), inj_life=1)
    return run_chain_lcn(job, 6, tasks, lambda root, g: Universe13(root, phys_root=root * 100 + 50 + g))


def jobs():
    out = [dict(id=f"dev_m_{a}_{r}", root=r, arm=a, kind="m", cap_s=600) for r in (988001, 988002, 988003, 988004) for a in ("lcn", "lcn_fresh", "lcn_rand")]
    out += [dict(id=f"dev_r_{a}_{r}", root=r, arm=a, kind="r", cap_s=700) for r in (988011, 988012, 988013) for a in ("lcn", "lcn_inj")]
    out += [dict(id=f"dev_n_{a}_{r}", root=r, arm=a, kind="n", cap_s=600) for r in (988021, 988022) for a in ("lcn",)]
    return out
