"""R7-E2b — continuous and partially shared contexts. Roots 957651-957656.

Scenarios (unannounced; the Core gets observations only; 60 episodes, the same experience and update schedule for
every structure): ABA, ABC (20 per phase), drift (A 15, linear A->B over 30, B 15), rdrift (repeated drift:
lam = 0.5 - 0.5 cos(2 pi i / 30), A -> B -> A -> B), partial (A 20, P 20, A 20; P = A except action 0, whose
dynamics come from a fresh draw: the other actions' knowledge stays valid).
Worlds: noncomm, poly, pend. One KnowledgeCore (shared grammar knowledge) per job.
Structures: R006 hcd.contexts (pool1, restart, library [mix / inf = probabilistic belief over contexts / hard],
library_fs, window10) and R007 kcd.ccontexts (forget, shared_resid [mix / inf / hard], branch [mix / inf / hard],
embed = parameterized operator with a per-item Gaussian belief over its 2-d embedding).
Reference oracle_ctx (EVALUATOR_ONLY phase labels; not for drift scenarios). No gradient-trained baseline
(registered gradient budget kept for E2a).
Metrics: prequential H-step MSE per episode (Core-side, before the episode is used); EVALUATOR_ONLY NMSE on the
current world at checkpoints (phase starts +0/+1/+2/+5 and ends)."""
import time
import numpy as np
from hcd.worlds import WORLDS, scenario, make_eval, score, rngs, DriftWorld
from loom0.envs import collect_episode, World
from kcloom.knowledge import KnowledgeCore
from kcloom.core import ROUNDS
from hcd.contexts import ContextSystem, MODES as M6
from hcd.experts import LinStats, rollout, windows
from hcd.pool import mse_std
from kcd.ccontexts import ForgetSystem, SharedResidSystem, BranchSystem, EmbedSystem

CK = (20, 21, 22, 25, 30, 40, 41, 42, 45, 50, 60)
SCEN = ("ABA", "ABC", "drift", "rdrift", "partial")
LIB = ("library", "library_fs", "shared_resid", "branch")


class PartialWorld(World):
    """EVALUATOR side: world A except the actions in `acts`, which follow world B."""

    def __init__(self, A, B, acts=(0,)):
        self.A, self.B, self.acts = A, B, set(acts); self.name = A.name + "_partial"; self.d_o, self.m = A.d_o, A.m
        self.sig_p, self.sig_o = A.sig_p, A.sig_o

    def init_state(self, rng):
        return self.A.init_state(rng)

    def f(self, s, a, rng, noise=True):
        return (self.B if int(a) in self.acts else self.A).f(s, a, rng, noise)

    def h(self, s):
        return self.A.h(s)

    def obs(self, s, rng, noise=True):
        return self.A.obs(s, rng, noise)


def make_scenario(name, cls, rw):
    if name in ("ABA", "ABC", "drift"):
        return scenario(name, cls, rw)
    A, B = cls(rw), cls(rw)
    if name == "rdrift":
        W = [DriftWorld(A, B, float(0.5 - 0.5 * np.cos(2 * np.pi * i / 30))) for i in range(60)]
        return W, [f"lam={w.lam:.2f}" for w in W]
    if name == "partial":
        P = PartialWorld(A, B)
        return [A] * 20 + [P] * 20 + [A] * 20, ["A"] * 20 + ["P"] * 20 + ["A"] * 20
    raise ValueError(name)


def jobs():
    return [dict(id=f"E2b_{s}_{w}_{r}", scen=s, world=w, root=r, cost=6) for s in SCEN for w in ("noncomm", "poly", "pend") for r in range(957651, 957657)]


def p1_jobs():
    return [dict(id=f"P1E2b_{s}_noncomm_957141", scen=s, world="noncomm", root=957141, cost=6) for s in ("partial", "rdrift")]


def systems_for(d_o, m, kc):
    S = {nm: ContextSystem(nm, d_o, m, kc) for nm in M6}
    S.update(forget=ForgetSystem(d_o, m, kc), shared_resid=SharedResidSystem(d_o, m, kc), branch=BranchSystem(d_o, m, kc),
             embed=EmbedSystem(d_o, m, kc))
    return S


def run(job):
    rw, rx, re_, cseed, rb = rngs(job["root"])
    W, lab = make_scenario(job["scen"], WORLDS[job["world"]], rw)
    eps = [collect_episode(w, rx) for w in W]
    drift = job["scen"] in ("drift", "rdrift"); evcache = {}

    def ev_for(i):
        w = W[i]; key = round(w.lam, 3) if drift else id(w)
        if key not in evcache:
            evcache[key] = make_eval(w, np.random.default_rng([job["root"], 7, len(evcache)]))
        return evcache[key]

    d_o, m = W[0].d_o, W[0].m
    kc = KnowledgeCore(d_o, m, cseed)
    systems = {}; oracle = {}; pq = []; res = {}; t0 = time.time()
    for i, ep in enumerate(eps):
        n = i + 1
        if systems:
            rec = dict(n=n, label=lab[i])
            for nm, s in systems.items():
                sc = s.score(ep); rec[nm] = None if sc is None else sc["sys"]
                if sc is not None and "sys_inf" in sc:
                    rec[nm + ":inf"] = sc["sys_inf"]
                s.observe(ep, sc, n, truth=lab[i])
            if not drift:
                o = oracle.get(lab[i])
                if o is not None and o.ready():
                    rec["oracle_ctx"] = float(np.mean([mse_std(rollout(o, it["ctxO"], it["ctxA"], it["futA"]), it["futO"], kc.sd) for it in windows(ep)]))
            pq.append(rec)
        kc.observe(ep)
        if n in ROUNDS:
            kc.grammar_round()
        if n > 4:
            kc.evaluate_open()
        if n == 4:
            systems = systems_for(d_o, m, kc)
            for s in systems.values():
                for j in range(4):
                    s.observe(eps[j], None, j + 1, truth=lab[j])
        if not drift and kc.mu is not None:
            if n == 4 or oracle.get("_v") != kc.version:
                oracle = {"_v": kc.version}
                for L in sorted(set(lab[:n])):
                    e = LinStats("o" + L, d_o, m, kc.mu, kc.sd, lift=kc.lift, rho=kc.rho, Lnorm=(kc.Lmu, kc.Lsd))
                    e.rebuild([eps[j] for j in range(n) if lab[j] == L]); oracle[L] = e
            elif n > 4:
                if lab[i] not in oracle:
                    oracle[lab[i]] = LinStats("o" + lab[i], d_o, m, kc.mu, kc.sd, lift=kc.lift, rho=kc.rho, Lnorm=(kc.Lmu, kc.Lsd))
                oracle[lab[i]].update(ep["O"], ep["A"])
        if n in CK and systems:
            ev = ev_for(i); r = dict(label=lab[i])
            for nm, s in systems.items():
                for how in (("mix", "inf", "hard") if nm in LIB else ("active",)):
                    p = s.predict(ev, how)
                    if p is not None:
                        r[f"{nm}:{how}"] = score(p, ev)
            if not drift and oracle.get(lab[i]) is not None and oracle[lab[i]].ready():
                r["oracle_ctx"] = score(rollout(oracle[lab[i]], ev["ctxO"], ev["ctxA"], ev["futA"]), ev)
            res[n] = r
    return dict(checkpoints=res, prequential=pq, systems={nm: s.to_json() for nm, s in systems.items()},
                knowledge=dict(lift=kc.lift.sigs(), log=kc.ledger.log), labels=lab, wall=time.time() - t0)
