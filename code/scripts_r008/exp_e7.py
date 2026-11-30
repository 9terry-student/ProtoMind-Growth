"""R8-E7 - discrete vs continuous context structure chosen by the Core. Roots 961101-961106.
Scenarios (unannounced, 60 episodes): ABA, ABC, drift, rdrift, partial (R7-E2b) + mixed (A 15, abrupt switch to B,
B 15, then linear drift B -> C over 30: a switch and a drift in one life).
Worlds: noncomm, poly. Structures on the same experience and knowledge core:
  library   R006 discrete context library, item-wise belief prediction (library:inf)
  embed     R007 parameterised operator K(theta) (continuous drift)
  forget    R007 adaptive forgetting
  select    KC-LOOM-G context selector: predicts with the structure whose discounted prequential H-step loss
            (Core-side, scored before each episode is learned; discount 0.8) is lowest; records which one it used
  mix       Bayesian mixture of the three with weights exp(-sum discounted log loss) (soft selection)
Metrics: EVALUATOR_ONLY NMSE at checkpoints (after-change average as R7-E2b), prequential loss, selected structure per
episode (does the Core pick library under switches and embed under drift?), CPU per structure."""
import time
import numpy as np
from hcd.worlds import WORLDS, scenario, make_eval, score, rngs, DriftWorld
from loom0.envs import collect_episode
from kcloom.knowledge import KnowledgeCore
from kcloom.core import ROUNDS
from hcd.contexts import ContextSystem
from kcd.ccontexts import ForgetSystem, EmbedSystem
from scripts_r007.exp_e2b import make_scenario as mk7

CK = (16, 17, 20, 21, 22, 25, 30, 40, 41, 42, 45, 50, 60)
SCEN = ("ABA", "ABC", "drift", "rdrift", "partial", "mixed")
GAMMA = 0.8


def jobs():
    return [dict(id=f"E7_{s}_{w}_{r}", scen=s, world=w, root=r, cost=4) for s in SCEN for w in ("noncomm", "poly") for r in range(961101, 961107)]


def p1_jobs():
    return [dict(id="P1E7_mixed_noncomm_960171", scen="mixed", world="noncomm", root=960171, cost=4)]


def make_scenario(name, cls, rw):
    if name != "mixed":
        return mk7(name, cls, rw)
    A, B, C = cls(rw), cls(rw), cls(rw)
    W = [A] * 15 + [B] * 15 + [DriftWorld(B, C, i / 29.0) for i in range(30)]
    return W, ["A"] * 15 + ["B"] * 15 + [f"lam={i / 29.0:.2f}" for i in range(30)]


def run(job):
    rw, rx, re_, cseed, rb = rngs(job["root"])
    W, lab = make_scenario(job["scen"], WORLDS[job["world"]], rw)
    eps = [collect_episode(w, rx) for w in W]; evcache = {}

    def ev_for(i):
        w = W[i]; key = round(w.lam, 3) if hasattr(w, "lam") and isinstance(w, DriftWorld) else id(w)
        if key not in evcache:
            evcache[key] = make_eval(w, np.random.default_rng([job["root"], 7, len(evcache)]))
        return evcache[key]
    d_o, m = W[0].d_o, W[0].m
    kc = KnowledgeCore(d_o, m, cseed); S = {}; disc = {}; pq = []; res = {}; used = []; cpu = {}; t0 = time.process_time()
    HOW = dict(library="inf", embed="active", forget="active")
    for i, ep in enumerate(eps):
        n = i + 1
        if S:
            rec = dict(n=n, label=lab[i])
            for nm, s in S.items():
                t1 = time.process_time(); sc = s.score(ep)
                v = None if sc is None else (sc.get("sys_inf", sc["sys"]) if nm == "library" else sc["sys"])
                rec[nm] = v; s.observe(ep, sc, n, truth=None); cpu[nm] = cpu.get(nm, 0.0) + time.process_time() - t1
            ok = {k: disc[k] for k in S if k in disc}
            if ok:
                ch = min(ok, key=ok.get); rec["select"] = rec.get(ch); used.append((n, ch))
                lw = {k: -v for k, v in ok.items()}; mx = max(lw.values()); w_ = {k: np.exp(v - mx) for k, v in lw.items()}; z = sum(w_.values())
                rec["mix_weights"] = {k: v / z for k, v in w_.items()}
            for nm in S:
                if rec.get(nm) is not None and np.isfinite(rec[nm]):
                    disc[nm] = GAMMA * disc.get(nm, 0.0) + np.log(rec[nm] + 1e-12)
            pq.append(rec)
        kc.observe(ep)
        if n in ROUNDS:
            kc.grammar_round()
        if n > 4:
            kc.evaluate_open()
        if n == 4:
            S = dict(library=ContextSystem("library", d_o, m, kc), embed=EmbedSystem(d_o, m, kc), forget=ForgetSystem(d_o, m, kc))
            for s in S.values():
                for j in range(4):
                    s.observe(eps[j], None, j + 1, truth=None)
        if n in CK and S:
            ev = ev_for(i); r = dict(label=lab[i]); preds = {}
            for nm, s in S.items():
                p = s.predict(ev, HOW[nm])
                if p is not None:
                    preds[nm] = p; r[nm] = score(p, ev)
            ok = {k: disc[k] for k in preds if k in disc}
            if ok:
                ch = min(ok, key=ok.get); r["select"] = dict(score(preds[ch], ev), chosen=ch)
                lw = {k: -v for k, v in ok.items()}; mx = max(lw.values()); w_ = {k: np.exp(v - mx) for k, v in lw.items()}; z = sum(w_.values())
                r["mix"] = score(sum(w_[k] / z * preds[k] for k in ok), ev)
            res[n] = r
    return dict(checkpoints=res, prequential=pq, used=used, cpu_per_structure=cpu, labels=lab, cpu=time.process_time() - t0)
