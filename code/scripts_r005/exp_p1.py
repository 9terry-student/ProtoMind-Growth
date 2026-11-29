"""P1 exploration (never used for verdicts). Roots 951111-951112 (J_gru = E1 J, not repeated).
Diagnosis after the first E1 results: (1) poly - learned coordinates on top of exact knowledge are worse than the
knowledge-only closed-form system; (2) hidden - the plain action-factored tanh recurrence is far weaker than GRU.
Candidates for KC v2: leaky action-factored recurrence ('afl', OMEGA-RPI-like time scales) and evidence-weighted
experts ('bma': ASTRA A-3 NIG evidence x OMEGA scope via local predictive variance)."""
import numpy as np
from kcloom.worlds import WORLDS, make_eval, score, collect, rngs
from kcloom.core import kc_life

CFG = {"v1_af": dict(use_lift=True, rec="af"), "v2_afl": dict(use_lift=True, rec="afl"),
       "v2_gru": dict(use_lift=True, rec="gru"), "J_gru": dict(use_lift=False, rec="gru"),
       "J_afl": dict(use_lift=False, rec="afl")}


def jobs():
    return [dict(id=f"P1_{w}_{r}_{c}", world=w, root=r, cfg=c, cost=5)
            for w in ("poly", "hidden", "pend", "mode", "gate") for r in range(951111, 951113) for c in CFG if c != "J_gru"]


def run(job):
    rw, rx, re_, cseed, rb = rngs(job["root"])
    world = WORLDS[job["world"]](rw)
    eps = collect(world, rx, 80)
    evs = dict(u=make_eval(world, re_), shift=make_eval(world, re_, ctx_policy="blocked", seq="alternating"))
    E = {k: dict(ev=ev, score=lambda p, ev=ev: score(p, ev)) for k, ev in evs.items()}
    extra = {}

    def onck(n, mdl, kc):
        r = {}
        for k, ev in evs.items():
            r[f"bma_{k}"] = score(mdl.predict(ev, "bma"), ev)
            if "cf" in mdl.experts:
                r[f"cfx_{k}"] = score(mdl.predict(ev, "cf"), ev)
        r["pi"] = mdl.pi.tolist(); r["experts"] = mdl.expert_names
        extra[n] = r
    out, kc, mdl, cyc = kc_life(world.d_o, world.m, cseed, eps, [20, 80], CFG[job["cfg"]], E, steps=1500, on_checkpoint=onck)
    for n in out:
        out[n].update(extra.get(n, {}))
    return dict(results=out)
