"""R6-E1 — prequential expert learning (KC-LOOM-P) vs R005 sel / bma and strong baselines.

Life of 80 Core episodes (uniform) or 40 (biased, blocked 0.9). Experts (closed-form readouts updated after
every episode; learned coordinates retrained at cycles 10/20/40/60 with 1500 Adam steps, KC v2 = core.KC_MAIN):
  K     knowledge-only system (LIVE grammar lift, KnowledgeCore online OperatorStats)
  RPI   fixed long-memory bank (OMEGA RPI decay states + action integrators), closed form   [EXTERNAL_DESIGN bank]
  LIN   per-action linear [1, x]
  Mfull KC v2 learned coordinates [1, x, L, z, h], per-action closed form
  Mind  same model, knowledge coordinates removed [1, x, z, h]
  GRU   GRU world model (same cycles and steps) — member of pool 'all' only (2x gradient budget, labelled)
Pools: 'kc' (K, RPI, LIN, Mfull, Mind) and 'all' (+ GRU). Rules: ftl, hedge, recent, fs, mpp (+ *_hard), pa.
Comparators: R005 KC2 'sel' and 'bma' (as designed: readouts refit at training cycles), GRU alone, LOOM_full
(R003), ESN_L. Metrics: prequential cumulative log-loss on the Core's own future episodes (honest by time order)
and EVALUATOR_ONLY NMSE at checkpoints 20/40/80 (u, shift) or 40 (alt, u).
Roots: uniform 954511-954518 (poly, pend, hidden, mode, gate); biased 954611? no -> 954521-954528 (noncomm, pend)."""
import time
import numpy as np
from kcloom.worlds import WORLDS, make_eval, score, collect, rngs
from kcloom.knowledge import KnowledgeCore
from kcloom.core import make_model, ROUNDS
from kcloom import core
from kcloom.baselines import GRUWM
from hcd.experts import LinStats, KCExpert, GRUExpert, KCoreExpert, rpi_bank
from hcd.pool import PrequentialPool

CYCLES = (10, 20, 40, 60)
STEPS = 1500


def jobs():
    J = []
    for w in ("poly", "pend", "hidden", "mode", "gate"):
        for r in range(954511, 954519):
            J.append(dict(id=f"E1_{w}_{r}", world=w, root=r, policy="uniform", n=80, ck=[20, 40, 80], cost=20))
    for w in ("noncomm", "pend"):
        for r in range(954521, 954529):
            J.append(dict(id=f"E1b_{w}_{r}", world=w, root=r, policy="blocked", n=40, ck=[40], cost=12))
    return J


def p1_jobs():
    return [dict(id=f"P1E1_{w}_{r}", world=w, root=r, policy="uniform", n=40, ck=[20, 40], cost=10)
            for w in ("pend", "poly") for r in (954111,)]


def build(job):
    rw, rx, re_, cseed, rb = rngs(job["root"])
    world = WORLDS[job["world"]](rw)
    eps = collect(world, rx, job["n"], policy=job["policy"])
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
    d_o, m = world.d_o, world.m
    kc = KnowledgeCore(d_o, m, cseed)
    pools = {}; mdl = None; g = None; cyc = []; res = {}; prequential = []
    t0 = time.time()

    def r005_fn(mode):
        return lambda it: mdl.predict(it, mode)

    for i, ep in enumerate(eps):
        n = i + 1
        # ---- prequential scoring BEFORE the episode enters any statistics
        if pools:
            extra = {}
            if mdl is not None:
                extra = {"R005_sel": r005_fn("sel"), "R005_bma": r005_fn("bma")}
            rec = dict(n=n)
            for pn, pool in pools.items():
                out = pool.score_episode(ep, extra_preds=extra if pn == "kc" else None)
                rec[pn] = out
            prequential.append(rec)
        kc.observe(ep)
        for pool in pools.values():
            pool.observe(ep)
        if n in ROUNDS:
            kc.grammar_round()
        if n > 4:
            kc.evaluate_open()
        if n == 4:
            for pn in ("kc", "all"):
                P = PrequentialPool(kc.sd)
                P.add(KCoreExpert("K", kc), now=n)
                rpi = LinStats("RPI", d_o, m, kc.mu, kc.sd, lift=rpi_bank(d_o, m)); rpi.set_Lnorm_from(eps[:n]); rpi.rebuild(eps[:n])
                lin = LinStats("LIN", d_o, m, kc.mu, kc.sd); lin.rebuild(eps[:n])
                P.add(rpi, now=n); P.add(lin, now=n)
                pools[pn] = P
        if n in CYCLES:
            tt = time.time()
            new = make_model(d_o, m, cseed + 17 * len(cyc), kc.lift, core.KC_MAIN, prev=mdl)
            if mdl is None or new.lift.sigs() != mdl.lift.sigs():
                tr = eps[: n - max(1, int(round(0.2 * n)))]
                new.set_norm(tr, keep_x=mdl is not None)
            else:
                new = mdl
            info = new.train(eps[:n], steps=STEPS); mdl = new
            if g is None:
                g = GRUWM(d_o, m, cseed)
            gi = g.train(eps[:n], steps=STEPS)
            for pn, pool in pools.items():
                for nm, cols in (("Mfull", list(range(mdl.d))), ("Mind", mdl.cols_ind)):
                    e = KCExpert(nm, mdl, cols); e.rebuild(eps[:n])
                    (pool.replace if nm in pool.experts else pool.add)(e, now=n)
                if pn == "all":
                    (pool.replace if "GRU" in pool.experts else pool.add)(GRUExpert("GRU", g), now=n)
            cyc.append(dict(n=n, kc=dict(steps=info["steps_used"], events=info["events"], lift=mdl.lift.sigs(), selected=mdl.selected),
                            gru=dict(steps=gi["steps_used"], events=gi["events"]), wall=time.time() - tt))
        if n in job["ck"]:
            r = {}
            for k, ev in evs.items():
                for pn, pool in pools.items():
                    names = list(pool.ready()) + list(pool.mix) + [rr + "_hard" for rr in pool.mix] + ["pa"]
                    for how in names:
                        if pn == "all" and how in pool.ready() and how != "GRU":
                            continue          # identical experts are scored once (pool 'kc')
                        try:
                            r[f"{pn}:{how}_{k}"] = score(pool.predict(ev["ctxO"], ev["ctxA"], ev["futA"], how), ev)
                        except Exception as ex:
                            r[f"{pn}:{how}_{k}"] = dict(error=repr(ex))
                if mdl is not None:
                    for md in ("sel", "bma"):
                        r[f"R005_{md}_{k}"] = score(mdl.predict(ev, md), ev)
                if g is not None:
                    r[f"GRU_{k}"] = score(g.predict(ev), ev)
            r["weights"] = {pn: {rr: dict(zip(mx.names, mx.w().round(4).tolist())) for rr, mx in pool.mix.items()} for pn, pool in pools.items()}
            r["pa_choice"] = {pn: pool.pa_choice() for pn, pool in pools.items()}
            r["lift"] = kc.lift.sigs()
            res[n] = r
    # ---- R003 / ESN baselines at checkpoints (no gradient)
    from loom0.core import LoomCore
    from loom0.baselines import ESN
    lc = LoomCore(d_o, m, cseed, cfg={})
    for i, ep in enumerate(eps):
        lc.observe_episode(ep)
        if i + 1 in job["ck"]:
            pred = lc.checkpoint()
            for k, ev in evs.items():
                res[i + 1][f"LOOM_full_{k}"] = score(lc.predict(pred, ev), ev)
            esn = ESN(d_o, m, rb, N=400); esn.fit(eps[:i + 1])
            for k, ev in evs.items():
                res[i + 1][f"ESN_L_{k}"] = score(esn.predict(ev), ev)
    return dict(checkpoints=res, prequential=prequential, cycles=cyc, pools={pn: p.to_json() for pn, p in pools.items()},
                knowledge=kc.to_json(), wall=time.time() - t0, states=dict(KC=mdl.state() if mdl else None, GRU=g.state() if g else None),
                kc_main=core.KC_MAIN)
