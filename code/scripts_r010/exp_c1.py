"""R10-C life 1: CPS-0 formation on CompWorld8 (64 episodes, roots 975401-975408) -> admitted structures ->
R009 units (top-2 rule) and the full positive-gain template pool (for the cost-aware choice in life 2)."""
import time
import numpy as np
from common10 import episodes, code_hash
from rkl.core import RKL, Config
from rkl.expr import Evaluator, Registry
from rkl.units10 import all_units
from cps.units import discover
import budget10 as B


def ser(u):
    return dict(tmpl=repr(u[0]), poles=list(map(float, u[1])), info=u[2])


def run(job):
    from kcg.worlds8 import CompWorld8
    t0 = time.process_time()
    rng = np.random.default_rng(job["root"]); W = CompWorld8(rng)
    O, A = episodes(W, rng, 64)
    reg = Registry(); core = RKL(8, 4, Config(latent=False, seed=job["root"], check=B.check), reg).form(Evaluator(O, A, 4, reg), born=64)
    feats = core.all_structures()
    r009 = discover([f for f in feats if f[0] != "act"], top=2)
    pool = all_units(feats)
    return dict(id=job["id"], root=job["root"], structures=[repr(f) for f in feats], r009_units=[ser(u) for u in r009],
                pool=[ser(u) for u in pool], max_r009_size=max([u[2]["size"] for u in r009] or [0]), life1_cpu_s=time.process_time() - t0,
                code_sha=code_hash(["rkl/core.py", "rkl/units10.py", "scripts_r010/exp_c1.py"]))


def jobs():
    return [dict(id=f"c1_{975401 + i}", root=975401 + i) for i in range(8)]
