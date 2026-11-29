"""E1v2 — KC-LOOM v2 (after P1 exploration) against the strong baselines on FRESH roots.
Uniform: worlds poly/pend/hidden/mode/gate, checkpoints 20/80, roots 951511-951518.
Biased experience (blocked 0.9, H-L4 design): worlds noncomm/hidden/mode/pend, checkpoint 40, roots 951611-951618.
Models: LOOM_full, ESN_L, GRU, J (as E1) and KC2 (core.KC_MAIN with prediction mode core.KC_MODE; 'gated' and
the individual experts are recorded too). Same budget: 1500 steps per cycle."""
import exp_e1
from kcloom import core
from kcloom.worlds import score

MODELS = ("LOOM_full", "ESN_L", "GRU", "J", "KC2")


def jobs():
    J = []
    for w in ("poly", "pend", "hidden", "mode", "gate"):
        for r in range(951511, 951519):
            for m in MODELS:
                J.append(dict(id=f"E1v2_{w}_{r}_{m}", world=w, root=r, model=m, policy="uniform", ck=[20, 80], cost=exp_e1.COST.get(m, 5)))
    for w in ("noncomm", "hidden", "mode", "pend"):
        for r in range(951611, 951619):
            for m in MODELS:
                J.append(dict(id=f"E1v2b_{w}_{r}_{m}", world=w, root=r, model=m, policy="blocked", ck=[40], cost=exp_e1.COST.get(m, 5)))
    return J


def run(job):
    if job["model"] != "KC2":
        return exp_e1.run(job)
    world, eps, evs, cseed, rb = exp_e1.build(job)
    E = {k: dict(ev=ev, score=lambda p, ev=ev: score(p, ev)) for k, ev in evs.items()}
    extra = {}

    def onck(n, mdl, kc):
        r = {}
        for k, ev in evs.items():
            for md in ("sel", "bma", "cf"):
                if md == "cf" and "cf" not in mdl.experts:
                    continue
                r[f"{md}_{k}"] = score(mdl.predict(ev, md), ev)
        r["pi"] = mdl.pi.tolist(); r["experts"] = mdl.expert_names; r["main_mode"] = core.KC_MODE
        r["selected"] = mdl.selected; r["sel_log"] = mdl.sel_log
        extra[n] = r
    out, kc, mdl, cyc = core.kc_life(world.d_o, world.m, cseed, eps, job["ck"], core.KC_MAIN, E, steps=1500, on_checkpoint=onck)
    for n in out:
        out[n].update(extra.get(n, {}))
    out["knowledge"] = kc.to_json(); out["val_hist"] = mdl.hist
    return dict(results=out, states={"KC2": mdl.state()}, kc_main=core.KC_MAIN, kc_mode=core.KC_MODE)
