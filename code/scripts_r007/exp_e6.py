"""R7-E6 — does the knowledge itself drive the next formation? Parent controls. Roots 958001-958008.

ChainWorld v3, one passive life of 64 episodes, the knowledge generator with the SAME budget (30), screen, ledger
and schedule as R7-E4; only the parents that new trees are built from differ:
  all          every admitted tree (KC-LOOM-D)
  none         no parents (depth-1 trees only: the generator without knowledge)
  half         every second admitted tree (sorted by signature)
  wrongbind    the admitted trees with every observation leaf moved to another slot (same shapes, wrong variables)
  random_deep  random trees of the same depths as the admitted trees (depth without knowledge)
Metrics as R7-E4 plus the formation lineage: which admitted parent led to which admitted child, generation depth
reached, prequential H-step loss, EVALUATOR_ONLY NMSE and generating-structure formation."""
import time
from hcd.worlds import make_eval, rngs
from loom0.envs import collect_episode
from exp_e4 import WORLDS, N_EP, life

MODES = ("all", "none", "half", "wrongbind", "random_deep")


def jobs():
    return [dict(id=f"E6_chain_{r}_{p}", world="chain", root=r, parents=p, cost=4) for r in range(958001, 958009) for p in MODES]


def p1_jobs():
    return [dict(id=f"P1E6_chain_957161_{p}", world="chain", root=957161, parents=p, cost=4) for p in ("wrongbind", "random_deep")]


def run(job):
    rw, rx, re_, cseed, rb = rngs(job["root"])
    world = WORLDS[job["world"]](rw); eps = [collect_episode(world, rx) for _ in range(N_EP)]; ev = make_eval(world, re_)
    t0 = time.time()
    res = life(world, eps, ev, cseed, "knowledge", 4, parents=job["parents"])
    kc = res.pop("_kc")
    res["edges"] = [dict(parent=p, child=x["sig"], child_gen=x["gen"], child_live=x["live_since"]) for x in res["lineage"]
                    if x["live_since"] is not None for p in (x["parents"] or [])]
    res["wall"] = time.time() - t0
    return res
