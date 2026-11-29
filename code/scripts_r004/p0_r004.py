"""R004 P0 machine checks (run before any optimizer step):
 C1 finite-difference gradient check of every NousH variant / GRUWM / law seeker loss built with nous_h.ad
 C2 forward + gradient correspondence with R003's hand-written KJEPA (stageB/koopman_jepa_np.py) at identical
    parameters and batch (the R003 objective re-expressed in nous_h.ad)
 C3 information boundary: training/learner modules do not import the evaluator or world internals
Seeds 944001-944099 (P0 range)."""
import os, sys, json, ast
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "stageB"))
from nous_h import ad
from nous_h.ad import V
from nous_h.model import NousH, GRUWM, sample_windows
from loom0.envs import PendWorld, ModeWorld, collect_episode
from loom0.util import new_run_dir, jdump, utc

res = {}


def fd_check(lossf, params, n_probe=40, eps=1e-6, seed=0):
    r = np.random.default_rng(seed)
    for p in params.values():
        p.g = None
    L = lossf(); ad.backward(L)
    an = {k: (p.g.copy() if p.g is not None else np.zeros_like(p.v)) for k, p in params.items()}
    errs = []
    keys = list(params.keys())
    for _ in range(n_probe):
        k = keys[r.integers(len(keys))]; p = params[k]
        idx = tuple(r.integers(s) for s in p.v.shape)
        old = p.v[idx]
        p.v[idx] = old + eps; lp = float(lossf().v)
        p.v[idx] = old - eps; lm = float(lossf().v)
        p.v[idx] = old
        fd = (lp - lm) / (2 * eps); a = an[k][idx]
        errs.append(abs(fd - a) / max(1e-7, abs(fd) + abs(a)))
    return float(np.max(errs)), float(np.median(errs))


rng = np.random.default_rng(944001)
wp = PendWorld(rng); eps_p = [collect_episode(wp, rng) for _ in range(12)]
wm = ModeWorld(rng); eps_m = [collect_episode(wm, rng) for _ in range(12)]
configs = {
    "A_param_markov": dict(kz=6, kh=0, head="param"),
    "A_cf_markov": dict(kz=6, kh=0, head="cf"),
    "B_param_recurrent": dict(kz=4, kh=5, head="param"),
    "B_cf_recurrent": dict(kz=4, kh=5, head="cf"),
    "C_local3": dict(kz=6, kh=0, head="param", local=3),
    "D_resid": dict(kz=6, kh=0, head="param", resid=True),
    "law_eta": dict(kz=6, kh=0, head="param", eta=0.5),
}
for name, cfg in configs.items():
    eps = eps_m if cfg.get("kh") else eps_p
    d_o = eps[0]["O"].shape[1]
    mdl = NousH(d_o, 3, 944002, hid=12, H=3, ctx=(4 if cfg.get("kh") else 0), **cfg)
    mdl.set_norm(eps)
    for p in mdl.p.values():   # move off the init so every term is active
        p.v = p.v + np.random.default_rng(944003).normal(0, 0.05, p.v.shape)
    Ow, Aw, idx = sample_windows(eps, 16, mdl.ctx + mdl.H, np.random.default_rng(944004))
    w = np.random.default_rng(944005).uniform(0.5, 1.5, 16)
    q = (Ow[:, mdl.ctx] ** 2).sum(1) if cfg.get("eta") else None
    fitb = mdl.fit_batch(eps, n=300) if cfg["head"] == "cf" else None
    mdl.sg_frozen = {}      # stop-gradient targets fixed at the unperturbed parameters (as in training)
    mx, md = fd_check(lambda: mdl.loss(Ow, Aw, w, q, fitb)[0], mdl.p, n_probe=60)
    res[f"C1_{name}"] = dict(max_rel_err=mx, median_rel_err=md, PASS=bool(mx < 1e-5))

# F1 knowledge-conditioned model: gradient through a frozen LOOM LIVE lift (LiftAD), incl. memory + gate + tanh + prod
import nous_h.loom_bridge as LB; LB.install()
from nous_h.lift_ad import LiftAD
from loom0.core import LoomCore, Coord
for wname, epsx in (("pend", eps_p), ("mode", eps_m)):
    core = LoomCore(epsx[0]["O"].shape[1], 3, 944012)
    for e in epsx: core.observe_episode(e)
    L = core.lift
    L.coords.append(Coord("prod", (1, 1), "prod(o0,o0)")); L.coords.append(Coord("mem", (0.8, ("coord", 1)), "mem0.8(o0)"))
    L.coords.append(Coord("mem", (0.5, ("act", 1)), "mem0.5(act1)"))
    epsL = [dict(O=e["O"], A=e["A"], prop=e["prop"], PsiL=L.eval_episode(e["O"], e["A"])) for e in epsx]
    fx = LiftAD(L.copy())
    mdl = NousH(epsx[0]["O"].shape[1], 3, 944013, hid=10, kz=4, kh=(3 if wname == "mode" else 0), H=3, ctx=(3 if wname == "mode" else 0), head="cf", fixed=fx)
    mdl.set_norm(epsL); mdl.fx_scale = 1.0 / (np.vstack([e["PsiL"][:, fx.extra] for e in epsL]).std(0) + 1e-3)
    for p in mdl.p.values():
        p.v = p.v + np.random.default_rng(944014).normal(0, 0.05, p.v.shape)
    Ow, Aw, idx = sample_windows(epsL, 16, mdl.ctx + mdl.H, np.random.default_rng(944015))
    PL0 = np.array([epsL[i]["PsiL"][s0 + mdl.ctx] for i, s0 in idx])
    fitb = mdl.fit_batch(epsL, n=300); mdl.sg_frozen = {}
    mx, md = fd_check(lambda: mdl.loss(Ow, Aw, None, None, fitb, PL0)[0], mdl.p, n_probe=60)
    res[f"C1_F1_cond_{wname}"] = dict(n_fixed=fx.ne, live=[c.sig for c in L.coords], max_rel_err=mx, median_rel_err=md, PASS=bool(mx < 1e-5))

g = GRUWM(1, 3, 944006, kh=6, H=3, ctx=4); g.set_norm(eps_m)
for p in g.p.values():
    p.v = p.v + np.random.default_rng(944007).normal(0, 0.1, p.v.shape)
Ow, Aw, _ = sample_windows(eps_m, 16, 7, np.random.default_rng(944008))
mx, md = fd_check(lambda: g.loss(Ow, Aw)[0], g.p, n_probe=60)
res["C1_GRUWM"] = dict(max_rel_err=mx, median_rel_err=md, PASS=bool(mx < 1e-5))

from nous_h.laws import LawSeeker
ls = LawSeeker(2, 944009, hid=10); ls.set_norm(eps_p)
X0, X1, G = ls.pairs(eps_p, 400)
mx, md = fd_check(lambda: ls.loss(X0, X1, G), ls.p, n_probe=40)
res["C1_LawSeeker"] = dict(max_rel_err=mx, median_rel_err=md, PASS=bool(mx < 1e-5))

# ---------------- C2: R003 KJEPA correspondence
from koopman_jepa_np import KJEPA, make_batch
from nous_h.ad import P as Pp, concat, tanh, mean, square, sum_
for H, eta in ((1, 0.0), (2, 0.0), (3, 0.5)):
    kj = KJEPA(2, 3, k=6, hidden=16, H=H, eta_law=eta, seed=944010)
    O = np.vstack([e["O"] for e in eps_p]); kj.set_norm(O)
    rb = np.random.default_rng(944011)
    law = (lambda o: o[0] ** 2) if eta > 0 else None
    b = make_batch(eps_p, H, rb, B=64, law=law, weights=lambda e, t: 1.0 + 0.5 * (t % 2))
    Zt, _ = kj.encode(b["O"].reshape(-1, 2)); b["Ztgt"] = Zt.reshape(64, H + 1, 6)
    L_ref, g_ref = kj.loss_and_grad(b)
    pp = {k: Pp(v.copy()) for k, v in kj.p.items()}

    def r003_loss_ad():
        Bn = b["O"].shape[0]; w = V(b["w"][:, None])
        X0 = V((b["O"][:, 0] - kj.mu) / kj.sd)
        z0 = tanh(X0 @ pp["W1"].T + pp["b1"]) @ pp["W2"].T + pp["b2"]
        pred = z0; L = V(0.0)
        for h in range(H):
            a = b["A"][:, h]; oh = np.eye(3)[a]
            nxt = 0.0
            for bb in range(3):
                nxt = nxt + (pred @ pp["A"][bb].T + pp["c"][bb]) * V(oh[:, bb:bb + 1])
            pred = nxt
            L = L + mean(sum_(square(pred - V(b["Ztgt"][:, h + 1])) * w, axis=1))
        Pz = z0 @ V(kj.U); mu_r = mean(Pz, axis=0); v_r = mean(square(Pz - mu_r), axis=0)
        L = L + sum_(square(mu_r) + square(v_r - 1.0)) * kj.lam_reg
        Z1 = concat([V(np.ones((Bn, 1))), z0], -1)
        L = L + mean(sum_(square(Z1 @ pp["C"] - X0), axis=1)) * kj.gamma
        if eta > 0:
            L = L + mean(square(Z1 @ pp["D"] - V(b["q"]))) * kj.eta_law
        return L

    for p in pp.values():
        p.g = None
    La = r003_loss_ad(); ad.backward(La)
    rel = {k: float(np.max(np.abs(pp[k].g - g_ref[k])) / (np.max(np.abs(g_ref[k])) + 1e-12)) for k in g_ref if np.max(np.abs(g_ref[k])) > 0}
    res[f"C2_R003_KJEPA_H{H}_eta{eta}"] = dict(loss_r003=float(L_ref), loss_ad=float(La.v), loss_abs_diff=abs(float(L_ref) - float(La.v)),
                                               max_grad_rel_diff=max(rel.values()), per_param=rel,
                                               PASS=bool(abs(float(L_ref) - float(La.v)) < 1e-10 and max(rel.values()) < 1e-8))

# ---------------- C3: information boundary (static import check)
bad = []
for fn in ("model.py", "ad.py", "laws.py", "loom_bridge.py"):
    path = os.path.join(HERE, "..", "nous_h", fn)
    if not os.path.exists(path):
        continue
    tree = ast.parse(open(path).read())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = getattr(node, "module", None) or ""
            names = [a.name for a in node.names]
            if "evaluate" in mod or any("evaluate" in n for n in names) or "make_eval_set" in names:
                bad.append((fn, mod, names))
res["C3_information_boundary"] = dict(evaluator_imports_in_learner_modules=bad, PASS=not bad)
res["optimizer_steps_executed"] = 0
res["ALL_PASS"] = all(v["PASS"] for v in res.values() if isinstance(v, dict))
rid, path = new_run_dir("R004_P0_checks")
jdump(dict(run_id=rid, utc=utc(), results=res), os.path.join(path, "P0_R004.json"))
print(rid)
for k, v in res.items():
    if isinstance(v, dict):
        print(k, {kk: (round(vv, 12) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != "per_param"})
print("ALL_PASS", res["ALL_PASS"])
