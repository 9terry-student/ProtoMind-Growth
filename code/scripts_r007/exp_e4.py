"""R7-E4 — recursive hypothesis generation. Roots 957801-957808.

One passive (uniform) life of 64 episodes (D7-06; 40 in the first draft); grammar rounds every 4 episodes (4..60); screening budget 30 candidates per
round for every generator; the same FWL screen and prequential ledger judge all candidates.
Generators: enum (leaf-built trees, depth order), random (leaf-built, depth <= 4), enum_resid (residual-ranked
leaf-built pool), knowledge (admitted trees as subtrees), knowledge_resid, knowledge_d2 (depth limit 2).
Worlds: chain (needs depth 2 -> 3 -> 4 lineage), memsq (depth 2), poly (control, depth 1).
Metrics: prequential H-step log MSE (Core side), EVALUATOR_ONLY NMSE at 16/32/48/64, admitted trees by depth and
generation, whether and when the generating structures (EVALUATOR_ONLY signatures) were admitted, candidates screened,
wall time; the full lineage (birth, parents, admission) of every item."""
import time
import numpy as np
from hcd.worlds import WORLDS as W6, make_eval, score, rngs
from loom0.envs import collect_episode
from kcd.kcore import TKnowledgeCore
from kcd import trees as T
from kcd.worlds7 import WORLDS7, true_structures, structure_match
from hcd.experts import KCoreExpert, rollout, windows
from hcd.pool import mse_std

N_EP = 64
ROUNDS = tuple(range(4, 61, 4))
CK = (16, 32, 48, 64)
GENS = ("enum", "random", "enum_resid", "knowledge", "knowledge_resid", "knowledge_d2")
WORLDS = dict(W6); WORLDS.update(WORLDS7)


def jobs():
    cost = dict(enum=10, random=6, enum_resid=4, knowledge=3, knowledge_resid=3, knowledge_d2=2)       # packing only (D7-11)
    return [dict(id=f"E4_{w}_{r}_{g}", world=w, root=r, gen=g, cost=cost[g]) for w in ("chain", "memsq", "poly") for r in range(957801, 957809) for g in GENS]


def p1_jobs():
    return [dict(id=f"P1E4_chain_957111_{g}", world="chain", root=957111, gen=g, cost=3) for g in ("knowledge", "random")]


def life(world, eps, ev, seed, strategy, max_depth, parents="all", decoys=None, perm=(0, 1, 2, 3), budget=30, rounds=ROUNDS, ck=CK,
         kc=None, on_episode=None):
    kc = kc or TKnowledgeCore(world.d_o, world.m, seed, strategy=strategy, budget=budget, max_depth=max_depth, parents=parents, decoys=decoys)
    pq, out = [], {}
    targets = true_structures(perm) if world.name == "chain" else {}
    for i, ep in enumerate(eps):
        n = i + 1
        if kc.stats is not None:
            e = KCoreExpert("K", kc); its = windows(ep)
            pq.append((n, float(np.log(np.mean([mse_std(rollout(e, it["ctxO"], it["ctxA"], it["futA"]), it["futO"], kc.sd) for it in its]) + 1e-12))))
        kc.observe(ep)
        if on_episode is not None:
            on_episode(kc, n)
        if n in rounds:
            kc.grammar_round()
        if n > 4:
            kc.evaluate_open()
        if n in ck:
            out[n] = dict(score(kc.predict(ev), ev), lift=kc.lift.sigs())
    lin = kc.lineage()
    formed = {}
    for name, tgt in targets.items():
        hit = [x for x in lin if x["live_since"] is not None and structure_match(T.from_list(next(c for c in kc.ledger.items if c.sig == x["sig"]).payload.args[0]), tgt)]
        formed[name] = dict(formed=bool(hit), first_live=min([x["live_since"] for x in hit]) if hit else None,
                            sigs=[x["sig"] for x in hit], gens=[x["gen"] for x in hit])
    admitted = [x for x in lin if x["live_since"] is not None]
    return dict(prequential=pq, checkpoints=out, lineage=lin, formed_EVALUATOR_ONLY=formed,
                n_admitted=len(admitted), max_depth_admitted=max([x["depth"] for x in admitted] or [0]),
                max_gen_admitted=max([x["gen"] for x in admitted] or [0]), n_screened=kc.n_screen,
                knowledge=dict(lift=kc.lift.sigs(), log=kc.log), _kc=kc)


def run(job):
    rw, rx, re_, cseed, rb = rngs(job["root"])
    world = WORLDS[job["world"]](rw); eps = [collect_episode(world, rx) for _ in range(N_EP)]; ev = make_eval(world, re_)
    g = job["gen"]; strat = {"knowledge_d2": "knowledge"}.get(g, g); md = 2 if g == "knowledge_d2" else 4
    t0 = time.time()
    res = life(world, eps, ev, cseed, strat, md)
    res.pop("_kc"); res["wall"] = time.time() - t0
    return res
