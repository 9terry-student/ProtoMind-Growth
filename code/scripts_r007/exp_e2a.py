"""R7-E2a — state-conditioned (local) expert credit for pendulum extrapolation. Roots 957601-957608.

Same life as R6-E1 (uniform policy, 40 Core episodes; KC v2 learned coordinates trained at cycles 10/20 with 1500
Adam steps = the registered gradient budget; GRU omitted). Experts: K (knowledge closed form), RPI, LIN, Mfull, Mind
(R006 pool 'kc') and pool 'kcl' = 'kc' + LOC (kcd.local.LocalResidual: shared RPI operator + local residual).
Combiners on the same prequential evidence:
  R006 rules       mpp (KC-LOOM-P default), hedge, ftl, mpp_hard
  R005             sel, bma (KC v2 model selection / averaging)
  local_win        per-item mixture by kernel-local 10-step credit at the item's start state
  local_win_hard   per-item argmax of the same credit
  local_step       state-conditioned switching: each rollout step uses the expert with the lowest local
                   one-step credit at the current predicted state (horizon NOT matched: one-step credit)
  support          radius-conditioned credit (P1 addition, D7-08): weights from the experts' 10-step credit on
                   the outermost shell of the Core's own windows at or beyond the item's start radius
Baseline ESN_L (R003/R006 reference that beat KC-LOOM-P on pend by 2.7x).
Worlds: pend (main), poly and hidden (controls: local credit must not hurt where global credit already works).
Metrics: prequential log MSE (Core side, before each episode is used); EVALUATOR_ONLY NMSE at 20/40 on the
uniform ('u') and shifted ('shift': blocked context, alternating future) evaluation sets, plus the 90th
percentile of per-item error (extrapolation blow-ups live in the tail)."""
import time
import numpy as np
from kcloom.worlds import WORLDS, make_eval, score, collect, rngs
from kcloom.knowledge import KnowledgeCore
from kcloom.core import make_model, ROUNDS
from kcloom import core
from hcd.experts import LinStats, KCExpert, KCoreExpert, rpi_bank, windows, rollout
from hcd.pool import PrequentialPool, mse_std
from kcd.local import LocalCredit, LocalResidual

N_EP = 40
CYCLES = (10, 20)
STEPS = 1500
CK = (20, 40)
LOCAL = ("local_win", "local_win_hard", "local_step", "support")
GLOBAL = ("mpp", "hedge", "ftl", "mpp_hard")


def jobs():
    return [dict(id=f"E2a_{w}_{r}", world=w, root=r, cost=10) for w in ("pend", "poly", "hidden") for r in range(957601, 957609)]


def p1_jobs():
    return [dict(id=f"P1E2a_pend_957131", world="pend", root=957131, cost=10)]


def local_pred(lc, E, how, ctxO, ctxA, futA):
    if how == "local_step":
        return lc.rollout_step(E, ctxO, ctxA, futA)
    return lc.predict_win(E, ctxO, ctxA, futA, hard=how.endswith("hard"), support=(how == "support"))


def run(job):
    rw, rx, re_, cseed, rb = rngs(job["root"])
    world = WORLDS[job["world"]](rw)
    eps = collect(world, rx, N_EP, policy="uniform")
    evs = dict(u=make_eval(world, re_, ctx_policy="uniform", seq="uniform"),
               shift=make_eval(world, re_, ctx_policy="blocked", seq="alternating"))
    d_o, m = world.d_o, world.m
    kc = KnowledgeCore(d_o, m, cseed)
    pools, lcs = {}, {}; mdl = None; cyc = []; res = {}; pq = []; t0 = time.time()
    for i, ep in enumerate(eps):
        n = i + 1
        if pools:
            rec = dict(n=n)
            for pn, pool in pools.items():
                E = pool.ready(); items = windows(ep, H=pool.H)
                loc = {}
                for how in LOCAL:
                    if items and E:
                        err = [mse_std(local_pred(lcs[pn], E, how, it["ctxO"], it["ctxA"], it["futA"]), it["futO"], pool.sd) for it in items]
                        loc[how] = float(np.log(np.mean(err) + 1e-12))
                extra = {"R005_sel": (lambda it: mdl.predict(it, "sel")), "R005_bma": (lambda it: mdl.predict(it, "bma"))} if (mdl is not None and pn == "kc") else None
                out = pool.score_episode(ep, extra_preds=extra)
                if out is not None:
                    out["rules"].update(loc)
                rec[pn] = out
                lcs[pn].add_windows(ep, E, pool.H, pool.sd); lcs[pn].add_steps(ep, E, pool.sd)
            pq.append(rec)
        kc.observe(ep)
        for pool in pools.values():
            pool.observe(ep)
        if n in ROUNDS:
            kc.grammar_round()
        if n > 4:
            kc.evaluate_open()
        if n == 4:
            for pn in ("kc", "kcl"):
                P = PrequentialPool(kc.sd); P.add(KCoreExpert("K", kc), now=n)
                rpi = LinStats("RPI", d_o, m, kc.mu, kc.sd, lift=rpi_bank(d_o, m)); rpi.set_Lnorm_from(eps[:n]); rpi.rebuild(eps[:n])
                lin = LinStats("LIN", d_o, m, kc.mu, kc.sd); lin.rebuild(eps[:n])
                P.add(rpi, now=n); P.add(lin, now=n)
                if pn == "kcl":
                    loc = LocalResidual("LOC", d_o, m, kc.mu, kc.sd, lift=rpi_bank(d_o, m)); loc.set_Lnorm_from(eps[:n]); loc.rebuild(eps[:n])
                    P.add(loc, now=n)
                pools[pn] = P; lcs[pn] = LocalCredit(kc.mu, kc.sd)
        if n in CYCLES:
            tt = time.time()
            new = make_model(d_o, m, cseed + 17 * len(cyc), kc.lift, core.KC_MAIN, prev=mdl)
            if mdl is None or new.lift.sigs() != mdl.lift.sigs():
                new.set_norm(eps[: n - max(1, int(round(0.2 * n)))], keep_x=mdl is not None)
            else:
                new = mdl
            info = new.train(eps[:n], steps=STEPS); mdl = new
            for pool in pools.values():
                for nm, cols in (("Mfull", list(range(mdl.d))), ("Mind", mdl.cols_ind)):
                    e = KCExpert(nm, mdl, cols); e.rebuild(eps[:n])
                    (pool.replace if nm in pool.experts else pool.add)(e, now=n)
            cyc.append(dict(n=n, steps=info["steps_used"], lift=mdl.lift.sigs(), wall=time.time() - tt))
        if n in CK:
            r = {}
            for k, ev in evs.items():
                for pn, pool in pools.items():
                    E = pool.ready()
                    for how in tuple(E) + GLOBAL + LOCAL:
                        if pn == "kcl" and how in E and how != "LOC":
                            continue
                        try:
                            pred = local_pred(lcs[pn], E, how, ev["ctxO"], ev["ctxA"], ev["futA"]) if how in LOCAL else pool.predict(ev["ctxO"], ev["ctxA"], ev["futA"], how)
                            s = score(pred, ev); s["p90"] = float(np.quantile(np.mean(((pred - ev["futO"]) / np.asarray(kc.sd)) ** 2, axis=(1, 2)), 0.9))
                            r[f"{pn}:{how}_{k}"] = s
                        except Exception as ex:
                            r[f"{pn}:{how}_{k}"] = dict(error=repr(ex))
                if mdl is not None:
                    for md in ("sel", "bma"):
                        pred = mdl.predict(ev, md); s = score(pred, ev)
                        s["p90"] = float(np.quantile(np.mean(((pred - ev["futO"]) / np.asarray(kc.sd)) ** 2, axis=(1, 2)), 0.9))
                        r[f"R005_{md}_{k}"] = s
            r["weights"] = {pn: {rr: dict(zip(mx.names, mx.w().round(4).tolist())) for rr, mx in pool.mix.items() if rr in ("mpp", "hedge")} for pn, pool in pools.items()}
            res[n] = r
    from loom0.baselines import ESN
    for n in CK:
        esn = ESN(d_o, m, rb, N=400); esn.fit(eps[:n])
        for k, ev in evs.items():
            pred = esn.predict(ev); s = score(pred, ev)
            s["p90"] = float(np.quantile(np.mean(((pred - ev["futO"]) / np.asarray(kc.sd)) ** 2, axis=(1, 2)), 0.9))
            res[n][f"ESN_L_{k}"] = s
    return dict(checkpoints=res, prequential=pq, cycles=cyc, pools={pn: p.to_json() for pn, p in pools.items()},
                local={pn: l.to_json() for pn, l in lcs.items()}, knowledge=kc.to_json(), wall=time.time() - t0,
                states=dict(KC=mdl.state() if mdl else None), kc_main=core.KC_MAIN)
