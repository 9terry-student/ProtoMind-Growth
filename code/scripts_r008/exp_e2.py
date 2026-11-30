"""R8-E2 - parent knowledge value in a large candidate space (CompWorld8). Roots 960601-960610 (10 per world).
Passive (uniform) life of 64 episodes x 50 steps, rounds every 4 episodes (4..60), max depth 5, per round a pool of
<= 240 candidates (cheap residual score, Core-side) and 30 FWL screens; the same screen and prequential ledger judge
every candidate. Worlds: comp8 (intermediates have targets) and comp8h (gen1 has no target of its own).
Arms
  generators   enum_resid, random_resid, beam (direct search on the previous round's top screened candidates,
               no knowledge), knowledge (R007 rule), kfunc, kfunc_gkc, kfunc_shadow
  parent ctrl  kfunc_gkc with parents = none | wrongbind | unrelated | random_deep
Metrics: EVALUATOR_ONLY NMSE at 16/32/48/64; prequential loss; first birth / admission of gen1..gen4 and of the
side branch; lineage; screens; pool and screen CPU per round."""
import time
import numpy as np
from loom0.envs import collect_episode
from kcloom.worlds import make_eval, rngs
from kcg.worlds8 import WORLDS8
from kcg.gcore import GCore
from kcg.life import life

ROOTS = range(960601, 960611)
ARMS = [(g, "normal") for g in ("enum_resid", "random_resid", "beam", "knowledge", "kfunc", "kfunc_cpred", "kfunc_gkc", "kfunc_shadow")] + \
       [("kfunc_gkc", c) for c in ("none", "wrongbind", "unrelated", "random_deep")]
COST = dict(kfunc_cpred=4, enum_resid=4, random_resid=5, beam=4, knowledge=3, kfunc=4, kfunc_gkc=4, kfunc_shadow=4)


def jobs():
    return [dict(id=f"E2_{w}_{r}_{g}_{c}", world=w, root=r, gen=g, ctrl=c, cost=COST[g]) for w in ("comp8", "comp8h") for r in ROOTS for g, c in ARMS]


def run(job):
    rw, rx, re_, cseed, rb = rngs(job["root"])
    w = WORLDS8[job["world"]](rw); eps = [collect_episode(w, rx) for _ in range(64)]; ev = make_eval(w, re_)
    kc = GCore(w.d_o, w.m, cseed, gen=job["gen"], parent_ctrl=job["ctrl"], max_depth=5)
    res = life(kc, eps, ev, w.true_structures(), snap_at=(32, 64))
    res["knowledge"]["log"] = res["knowledge"]["log"][-30:]
    return res
