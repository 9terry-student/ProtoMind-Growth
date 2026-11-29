"""E5 — knowledge reuse across a lifetime (recursive learning, negative transfer). Lifelines 952001-952010.

Lifeline: 4 worlds of the R003 FamilyWorld family. Worlds 1-3 'square' (s_j' = mu s_j + c s_i(t-delay)^2 with
fresh i, j, k, delay, operators), world 4 'cross' (needs s_i s_k: negative-transfer probe).
Each world: 20 Core episodes, checkpoints 6 and 20 (KC-LOOM trained 1000 steps at each checkpoint, warm within world).
Reuse modes (same experience, same step budget per checkpoint):
  fresh    nothing carried over
  warm     gradient weights of the previous world's final KC model (weight reuse)
  lib      functional knowledge reuse: the previous worlds' LIVE grammar coordinates are abstracted into templates
           (index-free signatures) and re-bound to every index of the new world; offered as SHADOW items at
           episode 2 and admitted ONLY through the ledger's prospective test on the new world's data
  libwarm  lib + warm
  tested   lib + at each checkpoint BOTH a fresh and a warm model are trained; the warm model is used only if
           its relative credit on the Core's held-out episodes is positive (ledger LIVE), otherwise fresh
           (DEFER/RETIRED = evidence for reuse is lacking -> do not reuse). Twice the steps (recorded).
Metrics: NMSE (uniform eval) per world at 6/20; episodes until the first LIVE knowledge coordinate (formation
latency); optimizer steps; negative transfer on world 4."""
import numpy as np
from loom0.envs import FamilyWorld
from kcloom.worlds import make_eval, score, collect, rngs
from kcloom.knowledge import KnowledgeCore
from kcloom.grammar import Coord
from kcloom.ledger import Item, Ledger, LIVE, CERTIFIED
from kcloom.core import make_model
from kcloom import core

MODES = ("fresh", "warm", "lib", "libwarm", "tested")
FAM = ("prod", "tanh", "gate", "mem", "amem", "lagprod")
CK = (6, 20)
STEPS = 1000


def jobs():
    return [dict(id=f"E5_{r}_{m}", root=r, mode=m, cost=10 if m == "tested" else 6)
            for r in range(952001, 952011) for m in MODES]


def template(c):
    if c.kind in ("prod", "lagprod"):
        return (c.kind, "same" if c.args[0] == c.args[1] else "cross")
    if c.kind in ("mem", "amem"):
        return (c.kind, float(c.args[0]))
    return None


def bind(tpl, d_o, m, born):
    kind, a = tpl; out = []
    if kind in ("prod", "lagprod"):
        for i in range(d_o):
            for j in range(i, d_o):
                if (a == "same") == (i == j):
                    out.append(Coord(kind, (i, j), f"{kind}({i},{j})", born, provenance="CORE_GENERATED_REUSED"))
    elif kind == "mem":
        out = [Coord("mem", (a, i), f"mem{a}({i})", born, provenance="CORE_GENERATED_REUSED") for i in range(d_o)]
    elif kind == "amem":
        out = [Coord("amem", (a, b), f"amem{a}(a{b})", born, provenance="CORE_GENERATED_REUSED") for b in range(m)]
    return out


def heldout_credit(m_new, m_ref, eps):
    """Per-episode paired credit log(err_ref / err_new) on the Core's held-out tail (last 20%)."""
    nv = max(2, int(round(0.2 * len(eps)))); va = eps[-nv:]
    d = []
    for e in va:
        en = m_new.one_step_errors([e]).mean(); er = m_ref.one_step_errors([e]).mean()
        d.append(np.log((er + 1e-12) / (en + 1e-12)))
    return np.array(d)


def run(job):
    root, mode = job["root"], job["mode"]
    ss = np.random.SeedSequence(root)
    wseeds = ss.spawn(4)
    lib = []               # templates (Core-generated knowledge from earlier worlds)
    prev = None; out = []
    for k in range(4):
        rw, rx, re_, cseed, rb = rngs(int(wseeds[k].generate_state(1)[0]) % (2 ** 31))
        world = FamilyWorld(rw, variant="square" if k < 3 else "cross")
        eps = collect(world, rx, max(CK))
        ev = make_eval(world, re_)
        kc = KnowledgeCore(world.d_o, world.m, cseed, families=FAM)
        rec = dict(world=k, variant=world.variant, delay=world.delay, i=world.i, j=world.j, kk=world.k, ck={})
        offered = []
        mdl = None; mdl_f = None; mdl_w = None
        for t, ep in enumerate(eps):
            kc.observe(ep); n = t + 1
            if n == 4 and mode in ("lib", "libwarm", "tested") and lib:
                for tpl in lib:
                    for c in bind(tpl, world.d_o, world.m, born=n):
                        if c.sig not in [i.sig for i in kc.ledger.items]:
                            kc.ledger.add(Item("grammar", c.sig, c, n, provenance="CORE_GENERATED_REUSED", meta=dict(template=list(map(str, tpl)))), n)
                            offered.append(c.sig)
            if n in (6, 12, 18):
                kc.grammar_round()
            if n > 4:
                kc.evaluate_open()
            if n in CK:
                info = {}

                def upd(cur, cross_world_src):
                    """Within a world the model is warm-continued; at a world's first checkpoint the source is
                    cross_world_src (None = fresh init). A lift change rebuilds the readout coordinates."""
                    if cur is None:
                        new = make_model(world.d_o, world.m, cseed, kc.lift, core.KC_MAIN, prev=cross_world_src)
                        new.set_norm(eps[: n - max(1, round(0.2 * n))])      # new world: own normalisation
                        return new
                    if cur.lift.sigs() != kc.lift.sigs():
                        new = make_model(world.d_o, world.m, cseed, kc.lift, core.KC_MAIN, prev=cur)
                        new.set_norm(eps[: n - max(1, round(0.2 * n))], keep_x=True)
                        return new
                    return cur
                if mode in ("fresh", "lib"):
                    mdl = upd(mdl, None)
                    info["train"] = mdl.train(eps[:n], steps=STEPS)
                elif mode in ("warm", "libwarm"):
                    mdl = upd(mdl, prev)
                    info["train"] = mdl.train(eps[:n], steps=STEPS)
                else:   # tested
                    mdl_f = upd(mdl_f, None); mdl_w = upd(mdl_w, prev)
                    info["train_fresh"] = mdl_f.train(eps[:n], steps=STEPS)
                    info["train_warm"] = mdl_w.train(eps[:n], steps=STEPS)
                    d = heldout_credit(mdl_w, mdl_f, eps[:n])
                    it = Item("reuse", f"warm@w{k}n{n}", None, n)
                    led = Ledger(n_min=2)
                    st = led.judge(it, d, n)
                    info["reuse_credit"] = it.evals[-1]; info["reuse_state"] = st
                    mdl = mdl_w if st in (LIVE, CERTIFIED) else mdl_f
                    info["used"] = "warm" if st in (LIVE, CERTIFIED) else "fresh"
                    info["score_fresh"] = score(mdl_f.predict(ev, core.KC_MODE), ev); info["score_warm"] = score(mdl_w.predict(ev, core.KC_MODE), ev)
                rec["ck"][n] = dict(score=score(mdl.predict(ev, core.KC_MODE), ev), cf=score(kc.predict(ev), ev), lift=kc.lift.sigs(),
                                    steps_done=mdl.steps_done if mode != "tested" else mdl_f.steps_done + mdl_w.steps_done, **info)
        first_live = [i for i in kc.ledger.items if i.state in (LIVE, CERTIFIED)]
        rec["first_live_ep"] = min([i.live_since for i in first_live], default=None)
        rec["offered"] = offered
        rec["reused_admitted"] = [i.sig for i in kc.ledger.items if i.provenance == "CORE_GENERATED_REUSED" and i.state in (LIVE, CERTIFIED)]
        rec["ledger"] = kc.ledger.to_json()
        out.append(rec)
        for c in kc.lift.coords:
            tpl = template(c)
            if tpl is not None and tpl not in lib:
                lib.append(tpl)
        prev = mdl
    return dict(worlds=out, library=[list(map(str, t)) for t in lib], kc_main=core.KC_MAIN, kc_mode=core.KC_MODE)
