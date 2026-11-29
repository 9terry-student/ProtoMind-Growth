"""P1 exploration (seeds 944101-944499): standalone learned models vs R003 baselines on one root.
Usage: explore.py TAG ENV ROOT N_EPS STEPS CFGS(comma) [policy] [eval_seq]"""
import os, sys, time, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from loom0.envs import WORLDS, collect_episode, make_eval_set
from loom0.evaluate import rngs, nmse_h, summarize
from loom0.core import LoomCore
from loom0.baselines import ESN, WindowRidge
from nous_h.model import NousH, GRUWM
from nous_h.worlds_ext import EXT_WORLDS
from loom0.util import new_run_dir, jdump, utc

def action_generator_spectrum(Ks):
    """Common-generator test on per-action operators (list of (d, q) arrays restricted to observation targets):
    singular values of the stacked, mean-removed action operators. s2/s1 << 1 means every action is the same
    operator moved along ONE generator direction (a one-parameter action family)."""
    M = np.stack([K.ravel() for K in Ks]); M = M - M.mean(0)
    sv = np.linalg.svd(M, compute_uv=False)
    return dict(sv=(sv / (sv[0] + 1e-12)).tolist(), s2_over_s1=float(sv[1] / (sv[0] + 1e-12)) if len(sv) > 1 else 0.0)


CFG = {
    "A_param16": dict(kz=16, head="param"), "A_cf16": dict(kz=16, head="cf"), "A_param8": dict(kz=8, head="param"),
    "A_cf8": dict(kz=8, head="cf"),
    "B_param": dict(kz=8, kh=16, head="param"), "B_cf": dict(kz=8, kh=16, head="cf"),
    "C_local3": dict(kz=8, head="param", local=3), "D_resid": dict(kz=8, head="param", resid=True),
    "Acf": dict(kz=16, hid=64, head="cf", ridge=1e-3, train_modes=("relift",)),
    "Acf_lin01": dict(kz=16, hid=64, head="cf", ridge=1e-3, w_lin=0.1, beta=0.1),
    "Acf_jepa": dict(kz=16, hid=64, head="cf", ridge=1e-3, w_lin=0.5, beta=0.5),
    "Apar": dict(kz=16, hid=64, head="param", train_modes=("relift",)),
    "Bcf": dict(kz=8, kh=16, hid=64, head="cf", ridge=1e-3, train_modes=("relift",)),
    "Bres": dict(kz=8, kh=16, hid=64, head="param", resid=True, train_modes=("relift",)),
    "Bpar": dict(kz=8, kh=16, hid=64, head="param", train_modes=("relift",)),
    "Cpar": dict(kz=16, hid=64, head="param", local=3, train_modes=("relift",)),
    "Dres": dict(kz=16, hid=64, head="param", resid=True, train_modes=("relift",)),
    "A_param16_relonly": dict(kz=16, head="param", train_modes=("relift",)),
    "A_param16_linonly": dict(kz=16, head="param", train_modes=("linear",), w_lin=1.0),
}

if __name__ == "__main__":
    tag, env, root, n_eps, steps, cfgs = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6].split(",")
    policy = sys.argv[7] if len(sys.argv) > 7 else "uniform"; seq = sys.argv[8] if len(sys.argv) > 8 else "uniform"
    rw, rx, re_, cseed, rb = rngs(root)
    W = {**WORLDS, **EXT_WORLDS}[env](rw)
    eps = [collect_episode(W, rx, policy=policy) for _ in range(n_eps)]
    ev = make_eval_set(W, re_, seq=seq)
    out = dict(env=env, root=root, n_eps=n_eps, steps=steps, policy=policy, seq=seq, res={})
    rid, path = new_run_dir(tag)
    ss = np.random.SeedSequence(cseed).spawn(8)
    for name in cfgs:
        t = time.time()
        if name == "LOOM_full":
            core = LoomCore(W.d_o, W.m, cseed)
            for e in eps: core.observe_episode(e)
            pred = core.checkpoint(); p = core.predict(pred, ev); fl = core.model_floats(); extra = dict(mode=pred.mode, coords=[c.sig for c in core.lift.coords])
            extra["action_generators"] = action_generator_spectrum([K[:, pred.obs_pos] for K in pred.K])
        elif name.startswith("ESN"):
            mdl = ESN(W.d_o, W.m, rb, N=400 if name == "ESN_L" else 100).fit(eps); p = mdl.predict(ev); fl = mdl.floats(); extra = {}
        elif name == "WindowRidge":
            mdl = WindowRidge(W.d_o, W.m, rb).fit(eps); p = mdl.predict(ev); fl = mdl.floats(); extra = {}
        elif name.startswith("GRU"):
            kh = int(name[3:]) if len(name) > 3 else 32
            mdl = GRUWM(W.d_o, W.m, int(ss[1].generate_state(1)[0]), kh=kh); bv = mdl.train(eps, steps=steps)
            p = mdl.predict(ev); fl = mdl.floats(); extra = dict(best_val=bv)
        else:
            mdl = NousH(W.d_o, W.m, int(ss[2].generate_state(1)[0]), **CFG[name]); bv = mdl.train(eps, steps=steps)
            p = mdl.predict(ev); fl = mdl.floats(); extra = dict(best_val=bv, mode=mdl.mode, mode_errs=mdl.mode_errs)
            pl = {md: summarize(nmse_h(mdl.predict(ev, md), ev))["mean"] for md in ("relift", "linear")}
            extra["by_mode"] = pl
            Kf = mdl.Kcf if mdl.head == "cf" else mdl.p["K"].v
            if mdl.J == 1:
                Kx = [Kf[:, b * mdl.q:b * mdl.q + mdl.d_o] for b in range(W.m)]
                extra["action_generators"] = action_generator_spectrum(Kx)
        s = summarize(nmse_h(p, ev))
        out["res"][name] = dict(nmse=s, floats=fl, wall=time.time() - t, **extra)
        if name.startswith("GRU") or name in CFG:      # model checkpoint (weights + normalisation + closed-form operators)
            st = {f"p_{k}": v.v for k, v in mdl.p.items()}
            st.update(mu=mdl.mu, sd=mdl.sd)
            if getattr(mdl, "Kcf", None) is not None:
                st["Kcf"] = mdl.Kcf
            np.savez_compressed(os.path.join(path, f"ckpt_{env}__{root}__{name}.npz"), **st)
        print(f"{env} {root} {name:18s} nmse_mean={s['mean']:.5f} k1={s['k1']:.5f} k10={s['k10']:.5f} floats={fl} wall={time.time()-t:.1f}s {extra.get('mode','')} {extra.get('by_mode','')}", flush=True)
    jdump(out, os.path.join(path, f"{env}__{root}.json"))
    print(rid)
