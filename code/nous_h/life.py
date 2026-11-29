"""One life of experience for every learner (R004 integrated suite; reuses R003 evaluate.rngs/worlds/evaluator).

Learners
  LOOM_full / LOOM_R           R003 closed-form LOOM (unchanged code)
  ESN_L                        R003 recurrent baseline (closed form)
  GRU                          gradient GRU world model (B-3), trained at every checkpoint on all data so far (warm start)
  J                            NousH alone (Koopman-JEPA, closed-form operator head, learned Markov + recurrent coords),
                               trained like GRU (same optimizer steps)
  H*                           NOUS-LOOM-H: LOOM life + learned blocks trained at cycle episodes, offered to LOOM
                               (SHADOW -> prospective admission). Feedback options:
                                 cond   F1 knowledge-conditioned coordinates (encoder learns the complement of LOOM's
                                        LIVE lift; LIVE coordinates enter the gradient model as fixed coordinates)
                                 struct F5 LOOM's structural evidence chooses history vs Markov block
                                 defect F2 windows weighted by LOOM's k-step closure defect
                                 warm   subsequent cycles start from the previous learned block (continual)
Budget parity: the number of optimizer steps of J/GRU equals that of each H variant (cycles x steps_per_cycle).
J/GRU also see MORE recent data (they train at the checkpoint itself), a deliberate handicap for H.
"""
import time
import numpy as np
from loom0.envs import WORLDS, collect_episode, make_eval_set
from loom0.evaluate import rngs, nmse_h
from loom0.evaluate import summarize as _summ


def item_median(pred, ev):
    sd = ev["futO"].reshape(-1, ev["futO"].shape[-1]).std(0) + 1e-9
    return float(np.median(np.minimum(((pred - ev["futO"]) / sd) ** 2, 1e6).mean(axis=(1, 2))))


def score(pred, ev):
    s = _summ(nmse_h(pred, ev)); s["item_median"] = item_median(pred, ev)
    return s
from loom0.core import LoomCore
from loom0.baselines import ESN, WindowRidge
from .model import NousH, GRUWM
from .worlds_ext import EXT_WORLDS
from .lift_ad import LiftAD
from . import loom_bridge as LB

LB.install()
ALL_WORLDS = {**WORLDS, **EXT_WORLDS}
ARCH_B = dict(kz=8, kh=16)
ARCH_A = dict(kz=16, kh=0)
NCFG = dict(hid=64, head="cf", ridge=1e-3, train_modes=("relift",))


def _warm(new, old):
    if old is None:
        return
    for k in list(new.p):
        if k in old.p and old.p[k].v.shape == new.p[k].v.shape and k not in ("K", "G"):
            new.p[k].v = old.p[k].v.copy()
    new.mu, new.sd = old.mu.copy(), old.sd.copy()
    new.steps_done = 1      # keep the inherited normalisation (fx_scale is recomputed below if needed)


def _train_block(core, cfg, prev, seed, spc, n):
    st = LB.loom_structure(core) if cfg.get("struct") else None
    arch = dict(ARCH_B)
    if st is not None:
        arch = dict(ARCH_B) if st["history"] else dict(ARCH_A)
    arch.update(cfg.get("arch", {}))
    fixed = LiftAD(core.lift.copy()) if cfg.get("cond") else None
    if fixed is not None and cfg.get("guard"):
        fixed.set_guard(np.vstack([e["O"] for e in core.eps]))
    eps_tr = [dict(O=e["O"], A=e["A"], prop=e["prop"], PsiL=e["Psi"]) for e in core.eps]
    wfn = None
    if cfg.get("defect"):
        mdef = LB.defect_table(core)
        for e, ec in zip(eps_tr, core.eps):
            e["defect"] = ec["defect"]
        ctx = 10 if arch["kh"] else 0
        wfn = lambda e, s: float(np.clip((e["defect"][s + ctx] / mdef) ** 0.5, 0.3, 3.0))
    mdl = NousH(core.d_o, core.m, seed, fixed=fixed, **arch, **{k: v for k, v in NCFG.items()}, **cfg.get("ncfg", {}))
    if cfg.get("warm", True) and prev is not None and prev.kz == mdl.kz and prev.kh == mdl.kh:
        _warm(mdl, prev)
        if mdl.ne:
            Eall = np.vstack([e["PsiL"][:, mdl.fx.extra] for e in eps_tr[:-max(1, len(eps_tr) // 5)]])
            mdl.fx_scale = 1.0 / (Eall.std(0) + 1e-3)
    t = time.time()
    bv = mdl.train(eps_tr, steps=spc, weights_fn=wfn)
    info = dict(ep=n, arch=arch, struct=st, cond=bool(fixed), n_fixed=mdl.ne, best_val=bv, wall=time.time() - t,
                steps=spc, mode=mdl.mode, floats=mdl.floats(), min_proj_var=None)
    bid = f"{n}"
    gains = {}
    if mdl.kz:
        gains["enc"] = LB.offer(core, LB.enc_block(mdl, bid), "enc", note=f"cycle@{n}")
    if mdl.kh:
        gains["rec"] = LB.offer(core, LB.rec_block(mdl, bid), "rec", note=f"cycle@{n}")
    info["sel_gain"] = gains
    return mdl, info


def own_eval_items(eps, H=10, ctx=10, stride=4):
    """Evaluator-shaped items from the Core's OWN episodes (noisy observations as targets) for Core-side selection."""
    cO, cA, fA, fO = [], [], [], []
    for e in eps:
        T = len(e["A"])
        for t in range(ctx, T - H + 1, stride):
            cO.append(e["O"][t - ctx:t + 1]); cA.append(e["A"][t - ctx:t]); fA.append(e["A"][t:t + H]); fO.append(e["O"][t + 1:t + H + 1])
    return dict(ctxO=np.array(cO), ctxA=np.array(cA, int), futA=np.array(fA, int), futO=np.array(fO))


def refit_model(mdl, core_eps):
    """Closed-form operators of a learned model refit on all experience so far (no gradient step)."""
    eps_all = [dict(O=e["O"], A=e["A"], prop=e["prop"],
                    PsiL=(mdl.fx.lift.eval_episode(e["O"], e["A"]) if mdl.ne else None)) for e in core_eps]
    mdl.Kcf = mdl._K_np(eps_all)
    return mdl


def system_select(core, pred, mdl, frac=0.2):
    """Competing explanatory systems (LOOM grammar+admitted coords vs learned model with LOOM coords as fixed
    knowledge): pick the one with lower 10-step error on the Core's most recent episodes (not used to train the
    learned model's encoder)."""
    nv = max(2, int(round(frac * len(core.eps))))
    own = own_eval_items(core.eps[-nv:])
    sd = np.vstack([e["O"] for e in core.eps]).std(0) + 1e-6
    eL = float(np.mean(np.minimum(((core.predict(pred, own) - own["futO"]) / sd) ** 2, 1e6)))
    eM = float(np.mean(np.minimum(((mdl.predict(own) - own["futO"]) / sd) ** 2, 1e6)))
    return ("model" if eM < eL else "loom"), dict(own_err_loom=eL, own_err_model=eM)


def run_life(env, root, variants, checkpoints=(20, 40, 80), cycles=(16, 32, 64), spc=1500, policy="uniform",
             eval_seqs=("uniform",), world_kwargs=None):
    rw, rx, re_, cseed, rb = rngs(root)
    world = ALL_WORLDS[env](rw, **(world_kwargs or {}))
    eps = [collect_episode(world, rx, policy=policy) for _ in range(max(checkpoints))]
    evs = {s: make_eval_set(world, re_, seq=s) for s in eval_seqs}
    seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(cseed).spawn(16)]
    out = dict(env=env, root=int(root), policy=policy, checkpoints=list(checkpoints), cycles=list(cycles), spc=spc,
               results={}, cycles_info={}, loom_events={})
    for vi, (vname, cfg) in enumerate(variants.items()):
        kind = cfg["kind"]; res = {}; t0 = time.time()
        if kind == "loom":
            core = LoomCore(world.d_o, world.m, cseed, cfg=cfg.get("loom", {}))
            for i, ep in enumerate(eps):
                core.observe_episode(ep)
                if i + 1 in checkpoints:
                    pred = core.checkpoint()
                    if cfg.get("guard"):
                        Oa = np.vstack([e["O"] for e in core.eps]); lo, hi = Oa.min(0), Oa.max(0); sp = hi - lo
                        pred.guard = (lo - 0.05 * sp, hi + 0.05 * sp)
                    r = dict(mode=pred.mode, d=core.lift.d, floats=core.model_floats(), cpu=core.cpu.t)
                    for s, ev in evs.items():
                        r[f"auto_{s}"] = score(core.predict(pred, ev), ev)
                    res[i + 1] = r
        elif kind in ("esn", "wr"):
            for n in checkpoints:
                mdl = (ESN(world.d_o, world.m, rb, N=400) if kind == "esn" else WindowRidge(world.d_o, world.m, rb)).fit(eps[:n])
                r = dict(floats=mdl.floats())
                for s, ev in evs.items():
                    r[f"auto_{s}"] = score(mdl.predict(ev), ev)
                res[n] = r
        elif kind in ("gru", "nous"):
            mdl = None
            for n in checkpoints:
                if mdl is None:
                    mdl = GRUWM(world.d_o, world.m, seeds[vi], kh=cfg.get("kh", 32)) if kind == "gru" else \
                        NousH(world.d_o, world.m, seeds[vi], **cfg.get("arch", ARCH_B), **NCFG)
                steps = cfg.get("steps", spc) * cfg.get("steps_mult", 1)
                tt = time.time(); bv = mdl.train(eps[:n], steps=steps)
                r = dict(floats=mdl.floats(), best_val=bv, wall=time.time() - tt, steps_total=mdl.steps_done,
                         mode=getattr(mdl, "mode", None))
                for s, ev in evs.items():
                    r[f"auto_{s}"] = score(mdl.predict(ev), ev)
                res[n] = r
        elif kind == "loomh":
            core = LB.LoomH(world.d_o, world.m, cseed, cfg=cfg.get("loom", {}))
            prev = None; cinfo = []
            for i, ep in enumerate(eps):
                core.observe_episode(ep); n = i + 1
                if n in cycles:
                    prev, info = _train_block(core, cfg, prev if cfg.get("warm", True) else None, seeds[vi] + n, cfg.get("spc", spc), n)
                    cinfo.append(info)
                if n in checkpoints:
                    pred = core.checkpoint()
                    if cfg.get("guard"):
                        Oa = np.vstack([e["O"] for e in core.eps]); lo, hi = Oa.min(0), Oa.max(0); sp = hi - lo
                        pred.guard = (lo - 0.05 * sp, hi + 0.05 * sp)
                    r = dict(mode=pred.mode, d=core.lift.d, floats=core.model_floats(), learned_live=core.learned_live(),
                             coords=[c.sig for c in core.lift.coords if c.origin != "nous_h"], cpu=core.cpu.t)
                    for s, ev in evs.items():
                        r[f"auto_{s}"] = score(core.predict(pred, ev), ev)
                    if prev is not None:
                        refit_model(prev, core.eps)
                        sel, se = system_select(core, pred, prev)
                        r["sel"] = sel; r["sel_info"] = se
                        for s, ev in evs.items():
                            pm = prev.predict(ev)
                            r[f"model_{s}"] = score(pm, ev)
                            r[f"sel_{s}"] = r[f"model_{s}"] if sel == "model" else r[f"auto_{s}"]
                    res[n] = r
            out["cycles_info"][vname] = cinfo
            out["loom_events"][vname] = [e for e in core.log if e.get("ev") in ("OFFER_LEARNED", "PROMOTE", "REJECT", "shadow_dropped")
                                         and ("enc" in str(e.get("sig")) or "rec" in str(e.get("sig")) or e.get("fam") in ("enc", "rec"))]
        out["results"][vname] = res
        out.setdefault("wall", {})[vname] = time.time() - t0
    return out
