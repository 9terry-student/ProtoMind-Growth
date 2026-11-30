"""E6 — adaptive learning schedule under an unannounced world change. Roots 952201-952206.

Life of 80 episodes; at episode 40 the world's parameters are redrawn (same class; the Core is not told).
Worlds: noncomm, poly, hidden. Every 8 episodes all schedules refresh the closed-form readouts on their data
(no gradient) and are evaluated on the CURRENT world (EVALUATOR_ONLY).
Schedules (same KC-LOOM configuration; knowledge core identical across schedules):
  fixed      gradient cycles at 16, 32, 64 (1500 steps)                         (R004 schedule)
  frequent   gradient cycle every 8 episodes (1500 steps)                      (more updates)
  adaptive   the Core decides: first cycle at 8; afterwards a cycle opens when the newest episode's one-step
             error under the current model exceeds 1.5x the model's own held-out error (deficit), or the LIVE
             lift changed; on a strong deficit (> 3x) a new context starts and training/readout use only
             episodes since the alarm (once >= 6 are available). Budget cap 6000 steps.
  adaptive_all  same decisions, but always all data (separates timing from context windowing)
Metrics: NMSE per eval point, mean pre/post change, steps used, cycles opened and their triggers."""
import numpy as np
from kcloom.worlds import WORLDS, make_eval, score, rngs
from loom0.envs import collect_episode
from kcloom.knowledge import KnowledgeCore
from kcloom.core import make_model, ROUNDS
from kcloom import core

E6_WORLDS = ("noncomm", "poly", "hidden")
SCHED = ("fixed", "frequent", "adaptive", "adaptive_all")
N, SWITCH, EVERY, STEPS, CAP = 80, 40, 8, 1500, 6000


def jobs():
    return [dict(id=f"E6_{w}_{r}_{s}", world=w, root=r, sched=s, cost=12 if s == "frequent" else 6)
            for w in E6_WORLDS for r in range(952201, 952207) for s in SCHED]


def run(job):
    rw, rx, re_, cseed, rb = rngs(job["root"])
    W = WORLDS[job["world"]]
    w1 = W(rw); w2 = W(rw)
    eps = [collect_episode(w1 if i < SWITCH else w2, rx) for i in range(N)]
    ev1 = make_eval(w1, re_); ev2 = make_eval(w2, re_)
    kc = KnowledgeCore(w1.d_o, w1.m, cseed)
    sched = job["sched"]
    mdl = None; ctx0 = 0; used = 0; cycles = []; evals = {}; last_lift = None
    for i, ep in enumerate(eps):
        kc.observe(ep); n = i + 1
        if n in ROUNDS:
            kc.grammar_round()
        if n > 4:
            kc.evaluate_open()
        trigger = None
        if sched == "fixed" and n in (16, 32, 64):
            trigger = "schedule"
        elif sched == "frequent" and n % EVERY == 0:
            trigger = "schedule"
        elif sched.startswith("adaptive"):
            if mdl is None and n >= 8:
                trigger = "first"
            elif mdl is not None:
                e_new = mdl.one_step_errors([ep]).mean()
                ref = getattr(mdl, "_own_err", None)
                ratio = e_new / ref if ref else 1.0
                if ratio > 3.0 and sched == "adaptive" and n - ctx0 > 6:
                    ctx0 = n - 1; trigger = "deficit_strong"
                elif ratio > 1.5:
                    trigger = "deficit"
                elif kc.lift.sigs() != last_lift:
                    trigger = "lift_changed"
                cycles.append(dict(n=n, deficit_ratio=float(ratio))) if trigger is None and n % EVERY == 0 else None
        data = eps[ctx0:n]
        if trigger and used < CAP and len(data) >= 6:
            steps = min(STEPS, CAP - used)
            if mdl is None or mdl.lift.sigs() != kc.lift.sigs():
                new = make_model(w1.d_o, w1.m, cseed, kc.lift, core.KC_MAIN, prev=mdl)
                new.set_norm(data[: len(data) - max(1, round(0.2 * len(data)))], keep_x=mdl is not None)
                mdl = new
            info = mdl.train(data, steps=steps); used += info["steps_used"]
            # own held-out one-step error reference (Core side)
            nv = max(1, round(0.2 * len(data)))
            mdl._own_err = float(mdl.one_step_errors(data[-nv:]).mean())
            last_lift = kc.lift.sigs()
            cycles.append(dict(n=n, trigger=trigger, steps=info["steps_used"], ctx0=ctx0, events=info["events"]))
        elif trigger and len(data) < 6:
            cycles.append(dict(n=n, trigger=trigger, deferred="insufficient_context_data"))
        if n % EVERY == 0 and mdl is not None:
            fin = eps[ctx0:n] if sched == "adaptive" else eps[:n]
            if len(fin) >= 2:          # F-R5-9: a context of < 2 episodes cannot be split; keep the current readout
                mdl.finalize(fin)
            if not hasattr(mdl, "_own_err") or sched.startswith("adaptive"):
                nv = max(1, round(0.2 * max(len(eps[ctx0:n]), 1)))
                mdl._own_err = float(mdl.one_step_errors(eps[ctx0:n][-nv:]).mean())
            ev = ev1 if n <= SWITCH else ev2
            evals[n] = dict(gated=score(mdl.predict(ev, core.KC_MODE), ev), ctx0=ctx0, steps_used=used)
    return dict(kc_main=core.KC_MAIN, kc_mode=core.KC_MODE, evals=evals, cycles=cycles, steps_used=used, knowledge=dict(lift=kc.lift.sigs(), log=kc.ledger.log))
