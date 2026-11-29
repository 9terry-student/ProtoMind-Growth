"""E3 — autonomous experience acquisition (Phase 2 loop) with Yoked separation. Roots 951701-951708.

Worlds gate (rare hidden regime), pend (state coverage), noncomm, mode (ASTRA W2-type stand-in), hidden.
Budget 16 episodes x 50 steps (800 transitions) per policy. Policies: uniform, blocked (habit), info (OMEGA
O-13 with online ASTRA-RLS OperatorStats), inquiry (question-driven plans: ID / DISC / SCOPE + deficit rounds).
Per (world, root, policy):
  KCon   the acting Core: KnowledgeCore built online during acquisition (+ deficit-triggered rounds), then the
         KC-LOOM model trained on its LIVE lift (1500 steps), gated prediction
  KCy    Yoked-KC: a fresh Core replays the SAME episodes passively (scheduled rounds only) and trains the same
         model -> separates the online loop from the experience itself
  GRUy   Yoked-GRU: GRU world model trained on the same episodes -> experience effect without KC structure
Eval (EVALUATOR_ONLY): u (uniform ctx/future), shift (blocked ctx / alternating), gate also 'charge'.
Main metric: geometric mean NMSE over the world's eval sets ('general competence')."""
import numpy as np
from kcloom.worlds import WORLDS, make_eval, score, rngs, Interface
from kcloom.knowledge import KnowledgeCore
from kcloom.inquiry import run_agent
from kcloom.core import make_model
from kcloom import core
from kcloom.baselines import GRUWM

E3_WORLDS = ("gate", "pend", "noncomm", "mode", "hidden")
POLICIES = ("uniform", "blocked", "info", "inquiry")
N_EPS = 16
ROUNDS = (4, 8, 12)


def jobs():
    return [dict(id=f"E3_{w}_{r}_{p}", world=w, root=r, policy=p, cost=6)
            for w in E3_WORLDS for r in range(951701, 951709) for p in POLICIES]


def evals_for(world, re_):
    ev = dict(u=make_eval(world, re_, ctx_policy="uniform", seq="uniform"),
              shift=make_eval(world, re_, ctx_policy="blocked", seq="alternating"))
    if world.name == "gate":
        ev["charge"] = make_eval(world, re_, ctx_policy="charge", seq="charge")
    return ev


def train_kc(world, kc, eps, seed, steps=1500):
    mdl = make_model(world.d_o, world.m, seed, kc.lift, core.KC_MAIN)
    info = mdl.train(eps, steps=steps)
    return mdl, info


def run(job):
    rw, rx, re_, cseed, rb = rngs(job["root"])
    world = WORLDS[job["world"]](rw)
    evs = evals_for(world, re_)
    kc = KnowledgeCore(world.d_o, world.m, cseed)
    eps, alog = run_agent(Interface(world, rx), kc, job["policy"], N_EPS, np.random.default_rng(cseed + 1),
                          rounds=ROUNDS, deficit_rounds=(job["policy"] == "inquiry"))
    res = dict(acq=alog, knowledge=kc.to_json())
    # coverage diagnostics computed by the evaluator from the Core's own observations only
    O = np.vstack([e["O"] for e in eps]); res["obs_range"] = dict(lo=O.min(0), hi=O.max(0), sd=O.std(0))
    res["action_counts"] = np.bincount(np.concatenate([e["A"] for e in eps]), minlength=world.m)
    if hasattr(world, "thr"):
        # EVALUATOR_ONLY: fraction of Core transitions inside the rare regime (re-simulated hidden charge)
        frac = []
        for e in eps:
            c = 0.0; k = 0
            for a in e["A"]:
                c = 0.75 * c + (1.0 if a == 2 else 0.0); k += c > world.thr
            frac.append(k / len(e["A"]))
        res["regime_frac"] = float(np.mean(frac))
    out = {}
    mdl, info = train_kc(world, kc, eps, cseed)
    out["KCon"] = dict(train=info, lift=mdl.lift.sigs(), gate=mdl.gate, selected=mdl.selected, sel_log=mdl.sel_log,
                       **{f"{md}_{k}": score(mdl.predict(ev, md), ev) for k, ev in evs.items() for md in (("sel", "gated", "full", "ind", "bma") if mdl.lift.k else ("sel", "full", "bma"))},
                       **{f"cf_{k}": score(kc.predict(ev), ev) for k, ev in evs.items()})
    kcy = KnowledgeCore(world.d_o, world.m, cseed)
    for i, ep in enumerate(eps):
        kcy.observe(ep)
        if i + 1 in ROUNDS:
            kcy.grammar_round()
        if i + 1 > 4:
            kcy.evaluate_open()
    my, iy = train_kc(world, kcy, eps, cseed)
    out["KCy"] = dict(train=iy, lift=my.lift.sigs(),
                      **{f"{md}_{k}": score(my.predict(ev, md), ev) for k, ev in evs.items() for md in (("sel", "gated", "bma") if my.lift.k else ("sel", "full", "bma"))},
                      **{f"cf_{k}": score(kcy.predict(ev), ev) for k, ev in evs.items()})
    g = GRUWM(world.d_o, world.m, cseed); ig = g.train(eps, steps=1500)
    out["GRUy"] = dict(train=ig, **{f"full_{k}": score(g.predict(ev), ev) for k, ev in evs.items()})
    res["models"] = out; res["kc_main"] = core.KC_MAIN; res["kc_mode"] = core.KC_MODE
    res["states"] = dict(KCon=mdl.state(), KCy=my.state())
    return res
