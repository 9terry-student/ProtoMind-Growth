"""B-6: does knowledge formed in earlier lives accelerate later learning? (learned representations vs R003 templates)
Usage: exp_reuse.py TAG ROOT0 N_SEQ [spc] [workers]
Sequence: 4 lives of the pendulum family (gravity/damping/torque redrawn per life) + 1 probe life in a world of a
different structure (poly, same d_o and m) to measure negative transfer. Life length 20 episodes; checkpoints 5/10/20.
Conditions (all from the Core's own previous lives; no evaluator information crosses lives):
  LOOM_none        R003 LOOM, no library                LOOM_tmpl   R003 LOOM + template library (template_open)
  H_none           NOUS-LOOM-H, learned blocks at episodes 4/8/16, fresh each life
  H_lib            NOUS-LOOM-H + representation library: the previous life's final encoder is offered to LOOM at
                   episode 2 as a frozen block (prospective admission), and every learning cycle warm-starts from it
  J_none / J_warm  NousH alone, fresh vs warm-started from the previous life's final model (equal optimizer steps)
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from concurrent.futures import ProcessPoolExecutor
from loom0.util import new_run_dir, jdump, utc

CK = (5, 10, 20); CYC = (4, 8, 16)


def run_seq(root, spc):
    from nous_h.life import ALL_WORLDS, NCFG, score, _warm
    from nous_h.model import NousH
    from nous_h import loom_bridge as LB
    from loom0.envs import collect_episode, make_eval_set
    from loom0.core import LoomCore, Library
    ss = np.random.SeedSequence(root).spawn(12)
    R = lambda i: np.random.default_rng(ss[i])
    worlds = [ALL_WORLDS["pendfam"](R(0)) for _ in range(4)] + [ALL_WORLDS["poly"](R(1))]
    rx, re_ = R(2), R(3)
    cseeds = [int(s.generate_state(1)[0]) for s in ss[4].spawn(64)]
    lives = []
    for W in worlds:
        lives.append(dict(world=W.name, eps=[collect_episode(W, rx) for _ in range(max(CK))], ev=make_eval_set(W, re_),
                          params={k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in W.__dict__.items() if not k.startswith("_")}))
    out = dict(root=root, spc=spc, lives=[dict(world=l["world"], params_EVALUATOR_ONLY=l["params"]) for l in lives], res={}, events={})
    # ---- R003 LOOM with / without templates
    for cond, cfg in (("LOOM_none", dict()), ("LOOM_tmpl", dict(lib_mode="template", lib_first=False))):
        lib = Library(); rr = []
        for li, L in enumerate(lives):
            core = LoomCore(2, 3, cseeds[li], cfg=cfg, library=lib); r = {}
            for i, ep in enumerate(L["eps"]):
                core.observe_episode(ep)
                if i + 1 in CK:
                    pred = core.checkpoint(); r[i + 1] = dict(nmse=score(core.predict(pred, L["ev"]), L["ev"])["mean"], n_full=core.n_full)
            core.end_life(); rr.append(r)
        out["res"][cond] = rr
    # ---- NOUS-LOOM-H with / without representation library
    for cond in ("H_none", "H_lib"):
        libm = None; rr = []; evs = []
        for li, L in enumerate(lives):
            core = LB.LoomH(2, 3, cseeds[10 + li]); prev = None; r = {}; steps = 0
            for i, ep in enumerate(L["eps"]):
                core.observe_episode(ep); n = i + 1
                if cond == "H_lib" and libm is not None and n == 2:
                    LB.offer(core, LB.enc_block(libm, f"lib{li}"), "enc", note="library block from previous life")
                if n in CYC:
                    m = NousH(2, 3, cseeds[20 + li] + n, kz=16, kh=0, **NCFG)
                    src = prev if prev is not None else (libm if cond == "H_lib" else None)
                    if src is not None:
                        _warm(m, src)
                    eps_tr = [dict(O=e["O"], A=e["A"], prop=e["prop"], PsiL=e["Psi"]) for e in core.eps]
                    m.train(eps_tr, steps=spc); steps += spc
                    LB.offer(core, LB.enc_block(m, f"{li}_{n}"), "enc", note=f"cycle@{n}")
                    prev = m
                if n in CK:
                    pred = core.checkpoint()
                    r[n] = dict(nmse=score(core.predict(pred, L["ev"]), L["ev"])["mean"], learned_live=core.learned_live(), steps=steps)
            libm = prev; rr.append(r)
            evs.append([e for e in core.log if e.get("fam") == "enc" and e.get("ev") in ("PROMOTE", "REJECT")])
        out["res"][cond] = rr; out["events"][cond] = evs
    # ---- NousH alone, fresh vs warm
    for cond in ("J_none", "J_warm"):
        libm = None; rr = []
        for li, L in enumerate(lives):
            m = NousH(2, 3, cseeds[40 + li], kz=16, kh=0, **NCFG); r = {}
            if cond == "J_warm" and libm is not None:
                _warm(m, libm)
            for n in CK:
                m.train(L["eps"][:n], steps=spc)
                r[n] = dict(nmse=score(m.predict(L["ev"]), L["ev"])["mean"], steps=m.steps_done)
            libm = m; rr.append(r)
        out["res"][cond] = rr
    return out


def _job(a):
    root, spc = a; t = time.time()
    try:
        o = run_seq(root, spc); o["status"] = "OK"
    except Exception as ex:
        import traceback
        o = dict(root=root, status="ERROR", error=repr(ex), tb=traceback.format_exc())
    o["wall_s"] = time.time() - t
    return o


if __name__ == "__main__":
    tag, r0, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    spc = int(sys.argv[4]) if len(sys.argv) > 4 else 800
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    rid, path = new_run_dir(tag)
    jdump(dict(run_id=rid, utc_start=utc(), roots=[r0, r0 + n - 1], spc=spc, checkpoints=CK, cycles=CYC, argv=sys.argv), os.path.join(path, "RUN_META.json"))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for o in ex.map(_job, [(r0 + i, spc) for i in range(n)]):
            jdump(o, os.path.join(path, f"raw_seq__{o['root']}.json"))
            if o["status"] == "OK":
                print(o["root"], round(o["wall_s"]), {c: [round(l[5]["nmse"], 4) for l in v] for c, v in o["res"].items()}, flush=True)
            else:
                print(o["root"], "ERROR", o["error"], o["tb"][-800:], flush=True)
    print(rid)
