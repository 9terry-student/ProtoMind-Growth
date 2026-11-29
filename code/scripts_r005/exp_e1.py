"""E1 / E1b — competing architectures on prediction (R005 Phase 3).

E1   uniform behaviour, worlds poly/pend/hidden/mode/noncomm/gate, checkpoints 20 and 80 episodes (1000/4000
     transitions), roots 951501-951508. Eval sets (EVALUATOR_ONLY): 'u' uniform ctx + uniform future,
     'shift' blocked ctx (persistence 0.9, reaches other states) + alternating future.
E1b  biased experience (blocked policy 0.9), worlds noncomm/hidden/mode/pend, checkpoint 40, roots 951601-951608.
     Eval 'alt': uniform ctx + alternating future (unexperienced action orders), 'u'.
Models: LOOM_full, ESN_L (R003 code, imported); GRU (R004 B-3 port); J (R004 NousH-J port: z + GRU h, cf head);
        KCaf0 (z + action-factored h, no grammar); KC (grammar L + z + af h, scope-gated); KCgru (grammar + z + GRU h).
Budget: 1500 optimizer steps per checkpoint cycle for every gradient model (warm continuation)."""
import numpy as np
from kcloom.worlds import WORLDS, make_eval, score, collect, rngs
from kcloom.core import kc_life
from kcloom.baselines import GRUWM

E1_WORLDS = ("poly", "pend", "hidden", "mode", "noncomm", "gate")
E1B_WORLDS = ("noncomm", "hidden", "mode", "pend")
MODELS = ("LOOM_full", "ESN_L", "GRU", "J", "KCaf0", "KC", "KCgru")
KCFG = dict(J=dict(use_lift=False, rec="gru"), KCaf0=dict(use_lift=False, rec="af"),
            KC=dict(use_lift=True, rec="af"), KCgru=dict(use_lift=True, rec="gru"))
COST = dict(LOOM_full=2, ESN_L=1, GRU=3, J=4, KCaf0=4, KC=5, KCgru=5)


def jobs():
    J = []
    for w in E1_WORLDS:
        for r in range(951501, 951509):
            for m in MODELS:
                J.append(dict(id=f"E1_{w}_{r}_{m}", world=w, root=r, model=m, policy="uniform", ck=[20, 80], cost=COST[m]))
    for w in E1B_WORLDS:
        for r in range(951601, 951609):
            for m in MODELS:
                J.append(dict(id=f"E1b_{w}_{r}_{m}", world=w, root=r, model=m, policy="blocked", ck=[40], cost=COST[m]))
    return J


def build(job):
    rw, rx, re_, cseed, rb = rngs(job["root"])
    world = WORLDS[job["world"]](rw)
    eps = collect(world, rx, max(job["ck"]), policy=job["policy"])
    if job["policy"] == "uniform":
        evs = dict(u=make_eval(world, re_, ctx_policy="uniform", seq="uniform"),
                   shift=make_eval(world, re_, ctx_policy="blocked", seq="alternating"))
        if job["world"] == "gate":
            evs["charge"] = make_eval(world, re_, ctx_policy="charge", seq="charge")
    else:
        evs = dict(alt=make_eval(world, re_, ctx_policy="uniform", seq="alternating"),
                   u=make_eval(world, re_, ctx_policy="uniform", seq="uniform"))
    return world, eps, evs, cseed, rb


def run(job):
    world, eps, evs, cseed, rb = build(job)
    m, ck = job["model"], job["ck"]
    res = {}; states = {}
    if m == "LOOM_full":
        from loom0.core import LoomCore
        core = LoomCore(world.d_o, world.m, cseed, cfg={})
        for i, ep in enumerate(eps[: max(ck)]):
            core.observe_episode(ep)
            if i + 1 in ck:
                pred = core.checkpoint()
                res[i + 1] = dict(coords=[c.sig for c in core.lift.coords], **{f"full_{k}": score(core.predict(pred, ev), ev) for k, ev in evs.items()})
    elif m == "ESN_L":
        from loom0.baselines import ESN
        for n in ck:
            mdl = ESN(world.d_o, world.m, rb, N=400); mdl.fit(eps[:n])
            res[n] = {f"full_{k}": score(mdl.predict(ev), ev) for k, ev in evs.items()}
    elif m == "GRU":
        mdl = GRUWM(world.d_o, world.m, cseed)
        for n in ck:
            info = mdl.train(eps[:n], steps=1500)
            res[n] = dict(train_info=info, n_params=mdl.n_params(), **{f"full_{k}": score(mdl.predict(ev), ev) for k, ev in evs.items()})
        states["GRU"] = mdl.state()
    else:
        E = {k: dict(ev=ev, score=lambda p, ev=ev: score(p, ev)) for k, ev in evs.items()}
        out, kc, mdl, cyc = kc_life(world.d_o, world.m, cseed, eps, ck, KCFG[m], E, steps=1500)
        res = out
        states[m] = mdl.state(); res["knowledge"] = kc.to_json() if KCFG[m]["use_lift"] else None
        res["val_hist"] = mdl.hist
        if job["world"] == "gate" and KCFG[m]["use_lift"]:
            pass
    return dict(results=res, states=states)
