"""R6-E3 — context preservation and selective reactivation. Roots 954701-954708.

Scenarios (unannounced changes; the Core gets observations only): ABA, ABC (20 episodes per phase), drift (A 15,
linear A->B over 30, B 15). Worlds: noncomm, poly, hidden, pend. One experience stream per job; every structure
(hcd.contexts: pool1, restart, library, library_fs, window10) shares one KnowledgeCore (grammar knowledge,
same rounds) and updates its closed-form statistics after every episode (same update times, no gradient).
References: oracle_ctx (EVALUATOR_ONLY phase labels choose the statistics; upper reference, never Core),
GRU_all (GRU world model on all data, cycles 10/25/40/55, 1500 steps — strong baseline).
Metrics: prequential H-step log MSE per episode (Core-side, before the episode is used) and EVALUATOR_ONLY NMSE on
the current world at checkpoints."""
import time
import numpy as np
from hcd.worlds import WORLDS, scenario, make_eval, score, rngs
from loom0.envs import collect_episode
from kcloom.knowledge import KnowledgeCore
from kcloom.core import ROUNDS
from kcloom.baselines import GRUWM
from hcd.contexts import ContextSystem, MODES
from hcd.experts import LinStats, rollout, windows
from hcd.pool import mse_std

CK = (20, 21, 22, 25, 30, 40, 41, 42, 45, 50, 60)
GRU_CYCLES = (10, 25, 40, 55)


def jobs():
    return [dict(id=f"E3_{s}_{w}_{r}", scen=s, world=w, root=r, cost=6)
            for s in ("ABA", "ABC", "drift") for w in ("noncomm", "poly", "hidden", "pend") for r in range(954701, 954709)]


def p1_jobs():
    return [dict(id=f"P1E3_{s}_{w}_{r}", scen=s, world=w, root=r, cost=6) for s in ("ABA", "drift") for w in ("noncomm", "hidden") for r in (954121,)]


def run(job):
    rw, rx, re_, cseed, rb = rngs(job["root"])
    W, lab = scenario(job["scen"], WORLDS[job["world"]], rw)
    eps = [collect_episode(w, rx) for w in W]
    evcache = {}

    def ev_for(i):
        w = W[i]; key = id(w) if job["scen"] != "drift" else round(w.lam, 3)
        if key not in evcache:
            evcache[key] = make_eval(w, np.random.default_rng([job["root"], 7, len(evcache)]))
        return evcache[key]

    d_o, m = W[0].d_o, W[0].m
    kc = KnowledgeCore(d_o, m, cseed)
    systems = {}; oracle = {}; g = None; pq = []; res = {}; t0 = time.time()
    for i, ep in enumerate(eps):
        n = i + 1
        if systems:
            rec = dict(n=n, label=lab[i])
            for nm, s in systems.items():
                sc = s.score(ep); rec[nm] = None if sc is None else sc["sys"]
                if sc is not None and "sys_inf" in sc:
                    rec[nm + ":inf"] = sc["sys_inf"]
                s.observe(ep, sc, n, truth=lab[i])
            # oracle (EVALUATOR_ONLY labels): statistics per true phase label
            if job["scen"] != "drift":
                o = oracle.get(lab[i])
                if o is not None and o.ready():
                    items = windows(ep)
                    rec["oracle_ctx"] = float(np.mean([mse_std(rollout(o, it["ctxO"], it["ctxA"], it["futA"]), it["futO"], kc.sd) for it in items]))
            if g is not None:
                items = windows(ep)
                rec["GRU_all"] = float(np.mean([mse_std(g.predict(it), it["futO"], kc.sd) for it in items]))
            pq.append(rec)
        kc.observe(ep)
        if n in ROUNDS:
            kc.grammar_round()
        if n > 4:
            kc.evaluate_open()
        if n == 4:
            for nm in MODES:
                s = ContextSystem(nm, d_o, m, kc)
                for j in range(4):
                    s.observe(eps[j], None, j + 1, truth=lab[j])
                systems[nm] = s
        if job["scen"] != "drift" and kc.mu is not None:
            # oracle statistics rebuilt on each coordinate version (cheap at these sizes)
            if n == 4 or oracle.get("_v") != kc.version:
                oracle = {"_v": kc.version}
                for L in sorted(set(lab[:n])):
                    e = LinStats("o" + L, d_o, m, kc.mu, kc.sd, lift=kc.lift, rho=kc.rho, Lnorm=(kc.Lmu, kc.Lsd))
                    e.rebuild([eps[j] for j in range(n) if lab[j] == L]); oracle[L] = e
            elif n > 4:
                if lab[i] not in oracle:
                    oracle[lab[i]] = LinStats("o" + lab[i], d_o, m, kc.mu, kc.sd, lift=kc.lift, rho=kc.rho, Lnorm=(kc.Lmu, kc.Lsd))
                oracle[lab[i]].update(ep["O"], ep["A"])
        if n in GRU_CYCLES:
            if g is None:
                g = GRUWM(d_o, m, cseed)
            g.train(eps[:n], steps=1500)
        if n in CK and systems:
            ev = ev_for(i); r = dict(label=lab[i])
            for nm, s in systems.items():
                for how in (("mix", "inf", "hard") if nm.startswith("library") else ("active",)):
                    p = s.predict(ev, how)
                    if p is not None:
                        r[f"{nm}:{how}"] = score(p, ev)
            if job["scen"] != "drift" and oracle.get(lab[i]) is not None and oracle[lab[i]].ready():
                r["oracle_ctx"] = score(rollout(oracle[lab[i]], ev["ctxO"], ev["ctxA"], ev["futA"]), ev)
            if g is not None:
                r["GRU_all"] = score(g.predict(ev), ev)
            res[n] = r
    return dict(checkpoints=res, prequential=pq, systems={nm: s.to_json() for nm, s in systems.items()},
                knowledge=dict(lift=kc.lift.sigs(), log=kc.ledger.log), labels=lab, wall=time.time() - t0,
                states=dict(GRU=g.state() if g else None))
