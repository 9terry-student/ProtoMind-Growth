"""R6-E4 — selective functional knowledge reuse across lives. Lifelines 954801-954808.

Families (4 lives of one family + 1 probe life of a different structure, 20 episodes per life):
  pendfam   pendulum family (gravity / damping / torque redrawn per life); probe = poly
  polyfam   poly world redrawn per life (same x^2 relation, new coefficients); probe = pendfam
  permpoly  poly world whose ACTIONS ARE RELABELED in every life (same coefficients up to 0.01 jitter); probe = pendfam
  permcomm  noncomm world whose ACTIONS ARE RELABELED in every life (same relations, new labels; small parameter
            jitter); probe = a fresh unrelated noncomm draw
Modes (same experience, closed form; every mode has its own KnowledgeCore, normalisation after 2 episodes,
grammar rounds 4/8/12/16):
  fresh | replay (previous life's episodes added to the statistics) | template (previous LIVE coordinates
  re-proposed as SHADOW items) | functional (template + old operator function as EB pseudo-data prior +
  action correspondence) | functional_noperm (no action correspondence)
Metrics: prequential H-step log MSE per episode (before the episode is used); EVALUATOR_ONLY NMSE at 2/3/5/10/20;
time to the first LIVE coordinate; chosen lambda and permutation; probe-life negative transfer."""
import time
import numpy as np
from hcd.worlds import WORLDS, make_eval, score
from loom0.envs import collect_episode, World
from nous_h.worlds_ext import PendFamWorld
from kcloom.knowledge import KnowledgeCore
from kcloom.grammar import Coord
from kcloom.ledger import Item, LIVE, CERTIFIED
from hcd.experts import LinStats, KCoreExpert, rollout, windows
from hcd.pool import mse_std
from hcd.reuse import OldFunction, FunctionalPrior, estimate_perm

N_LIFE, N_EP = 5, 20
ROUNDS = (4, 8, 12, 16)
CK = (2, 3, 5, 10, 20)
MODES = ("fresh", "replay", "template", "functional", "functional_noperm")


class PermWorld(World):
    """EVALUATOR side: base world with relabeled actions a -> perm[a]."""

    def __init__(self, base, perm):
        self.base, self.perm = base, list(perm); self.name = base.name + "_perm"; self.d_o, self.m = base.d_o, base.m
        self.sig_p, self.sig_o = base.sig_p, base.sig_o

    def init_state(self, rng):
        return self.base.init_state(rng)

    def f(self, s, a, rng, noise=True):
        return self.base.f(s, self.perm[int(a)], rng, noise)

    def h(self, s):
        return self.base.h(s)


def lifeline(fam, rng):
    if fam == "pendfam":
        return [PendFamWorld(rng) for _ in range(4)] + [WORLDS["poly"](rng)]
    if fam == "polyfam":
        return [WORLDS["poly"](rng) for _ in range(4)] + [PendFamWorld(rng)]
    if fam == "permpoly":
        base = WORLDS["poly"](rng); out = []
        for i in range(4):
            b = WORLDS["poly"](rng)
            b.lam, b.u, b.mu, b.c = (base.lam + rng.normal(0, 0.01, 3), base.u + rng.normal(0, 0.01, 3), base.mu + rng.normal(0, 0.01, 3), base.c.copy())
            out.append(PermWorld(b, rng.permutation(b.m) if i else np.arange(b.m)))
        return out + [PendFamWorld(rng)]
    if fam == "permcomm":
        base = WORLDS["noncomm"](rng); out = []
        for i in range(4):
            b = WORLDS["noncomm"](rng); b.R = [R.copy() for R in base.R]; b.d = base.d + rng.normal(0, 0.01, base.d.shape)
            out.append(PermWorld(b, rng.permutation(b.m) if i else np.arange(b.m)))
        return out + [WORLDS["noncomm"](rng)]
    raise ValueError(fam)


def jobs():
    return [dict(id=f"E4_{f}_{r}", fam=f, root=r, cost=4) for f in ("pendfam", "polyfam", "permcomm", "permpoly") for r in range(954801, 954809)]


def p1_jobs():
    return [dict(id=f"P1E4_{f}_954141", fam=f, root=954141, cost=4) for f in ("pendfam", "permcomm")]


def snapshot(kc):
    e = LinStats("old", kc.d_o, kc.m, kc.mu, kc.sd, lift=kc.lift, rho=kc.rho, Lnorm=(kc.Lmu, kc.Lsd))
    import copy
    e.st = copy.deepcopy(kc.stats)
    return OldFunction(e)


def first_live(kc):
    t = [it.live_since for it in kc.ledger.items if it.kind == "grammar" and it.live_since is not None]
    return min(t) if t else None


def run(job):
    ss = np.random.SeedSequence(job["root"]).spawn(6)
    R = lambda i: np.random.default_rng(ss[i])
    worlds = lifeline(job["fam"], R(0)); rx, re_ = R(1), R(2)
    cseeds = [int(s.generate_state(1)[0]) for s in ss[3].spawn(16)]
    lives = [dict(eps=[collect_episode(w, rx) for _ in range(N_EP)], ev=make_eval(w, re_)) for w in worlds]
    d_o, m = worlds[0].d_o, worlds[0].m
    prev = {md: None for md in MODES}           # per mode: dict(kc=..., eps=..., coords=[...])
    out = []; t0 = time.time()
    for li, L in enumerate(lives):
        if L["eps"][0]["O"].shape[1] != d_o:
            raise ValueError("dimension mismatch inside a lifeline")
        cores = {md: KnowledgeCore(d_o, m, cseeds[li], norm_after=2) for md in MODES}
        extra = {}; rec = dict(world=worlds[li].name, prequential={md: [] for md in MODES}, ck={}, events={})
        for i, ep in enumerate(L["eps"]):
            n = i + 1
            # ---- prequential scores (before the episode is used)
            for md in MODES:
                pr = extra.get(md) if md in ("replay", "functional", "functional_noperm") else None
                e = pr if pr is not None else (KCoreExpert(md, cores[md]) if cores[md].stats is not None else None)
                if e is not None and e.ready():
                    its = windows(ep)
                    rec["prequential"][md].append((n, float(np.log(np.mean([mse_std(rollout(e, it["ctxO"], it["ctxA"], it["futA"]), it["futO"], cores[md].sd) for it in its]) + 1e-12))))
            # ---- observe
            for md, kc in cores.items():
                kc.observe(ep)
                if n == 2 and li > 0 and md in ("template", "functional", "functional_noperm") and prev[md] is not None:
                    for c in prev[md]["coords"]:
                        cc = Coord.from_json(c); cc.born = n
                        kc.ledger.add(Item("grammar", cc.sig, cc, n, provenance="CORE_GENERATED_REUSED", meta=dict(from_life=li - 1)), n)
                if n in ROUNDS:
                    kc.grammar_round()
                if n > 2:
                    kc.evaluate_open()
            # ---- reuse predictors: incremental update; full rebuild only when the coordinate version or the action
            #      correspondence changes (identical sums and lambda choices to a rebuild every episode)
            if li > 0 and cores["fresh"].mu is not None:
                kcf = cores["fresh"]
                if prev["replay"] is not None:
                    key = ("replay", kcf.version)
                    if extra.get("_key_replay") != key:
                        e = LinStats("replay", d_o, m, kcf.mu, kcf.sd, lift=kcf.lift, rho=kcf.rho, Lnorm=(kcf.Lmu, kcf.Lsd))
                        e.rebuild(prev["replay"]["eps"] + L["eps"][:n]); extra["replay"] = e; extra["_key_replay"] = key
                    else:
                        extra["replay"].update(ep["O"], ep["A"])
                for md in ("functional", "functional_noperm"):
                    if prev[md] is None:
                        continue
                    kc = cores[md]; old = prev[md]["fn"]
                    if md == "functional" and n in (1, 2, 4):
                        perm, perr = estimate_perm(old, L["eps"][:n], m); rec["events"].setdefault("perm", []).append(dict(n=n, perm=perm))
                        extra["_perm"] = perm
                    perm = extra.get("_perm", list(range(m))) if md == "functional" else list(range(m))
                    key = (md, kc.version, tuple(perm))
                    if extra.get("_key_" + md) != key:
                        e = FunctionalPrior(md, d_o, m, kc.mu, kc.sd, kc.lift, (kc.Lmu, kc.Lsd), old, perm, rho=kc.rho)
                        e.rebuild(L["eps"][:n]); extra[md] = e; extra["_key_" + md] = key
                    else:
                        extra[md].update(ep["O"], ep["A"])
            if n in CK:
                r = {}
                for md in MODES:
                    pr = extra.get(md) if md in ("replay", "functional", "functional_noperm") else None
                    e = pr if pr is not None else (KCoreExpert(md, cores[md]) if cores[md].stats is not None else None)
                    if e is not None and e.ready():
                        r[md] = score(rollout(e, L["ev"]["ctxO"], L["ev"]["ctxA"], L["ev"]["futA"]), L["ev"])
                    if md in ("functional", "functional_noperm") and md in extra:
                        r[md + "_lambda"] = extra[md].lam
                rec["ck"][n] = r
        for md in MODES:
            kc = cores[md]
            rec["events"][md] = dict(first_live=first_live(kc), lift=kc.lift.sigs(),
                                     reused=[dict(sig=it.sig, state=it.state, live_since=it.live_since) for it in kc.ledger.items if it.provenance == "CORE_GENERATED_REUSED"])
            prev[md] = dict(eps=L["eps"], coords=[c.to_json() for c in kc.lift.coords], fn=snapshot(kc))
        out.append(rec)
    return dict(lives=out, fam=job["fam"], wall=time.time() - t0)
