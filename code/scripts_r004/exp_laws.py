"""B-4: law discovery with learned coordinates, and law -> prediction feedback.
Usage: exp_laws.py TAG ENVS ROOT0 N [steps]
Per root: 40 training episodes (uniform policy), 8 prospective test episodes that arrive after extraction.
Methods (support rule R003: within/across-episode variance ratio on the prospective episodes < 0.05):
  R003  LAW_LIFT  (degree-2 analysis lift, operator invariance)        TLX (tensor laws of LIVE operators)
  R004  SFA_deg2  (LAW-SFA on the same degree-2 lift)
        SFA_pred  (LAW-SFA on [o, z] of a prediction-trained encoder: does a learned predictive rep carry the law?)
        SEEKER    (law branch q_phi trained for slowness on own transitions)
        SFA_joint (LAW-SFA on [o, z] of an encoder trained for prediction + eta_sfa slowness: one shared rep)
  feedback: law-projected rollout of the prediction model with the supported law (H=10 and H=30)
EVALUATOR_ONLY: Spearman rank correlation of the found law with the true invariant (if the world has one).
"""
import os, sys, time
import numpy as np
from scipy.stats import spearmanr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from concurrent.futures import ProcessPoolExecutor
from loom0.util import new_run_dir, jdump, utc

TAU = 0.05


def true_invariant(world, O):
    if hasattr(world, "invariant") and getattr(world, "conserving", True):
        return world.invariant(O)
    if world.name == "conserve":
        return (O ** 2).sum(1)
    return None


def run_root(env, root, steps):
    from nous_h.life import ALL_WORLDS, NCFG
    from nous_h.model import NousH
    from nous_h.laws import sfa_law, law_ratio, deg2_lift, LawSeeker
    from loom0.envs import collect_episode, make_eval_set
    from loom0.evaluate import rngs, nmse_h
    from loom0.core import LoomCore
    rw, rx, re_, cseed, rb = rngs(root)
    W = ALL_WORLDS[env](rw)
    eps = [collect_episode(W, rx) for _ in range(48)]
    tr, te = eps[:40], eps[40:]
    seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(cseed).spawn(8)]
    out = dict(env=env, root=root, laws={}, pred={})
    Ote = [e["O"] for e in te]

    def rec(name, vals_te, extra=None, qfun=None):
        r = law_ratio(vals_te)
        d = dict(ratio=r, supported=bool(r < TAU))
        if qfun is not None:
            Oall = np.vstack(Ote); ti = true_invariant(W, Oall)
            if ti is not None:
                d["spearman_true_EVALUATOR_ONLY"] = float(abs(spearmanr(qfun(Oall), ti).correlation))
        d.update(extra or {})
        out["laws"][name] = d

    # ---- R003 methods on a LOOM life
    core = LoomCore(W.d_o, W.m, cseed)
    for e in tr:
        core.observe_episode(e)
    pred = core.checkpoint()
    for L in core.extract_laws(pred):
        nm = "LIVE_inv" if L["source"] == "LIVE" else "LAW_LIFT"
        r = core.test_law(L, te); out["laws"][nm] = dict(ratio=r, supported=bool(r < TAU), sv_min=L["sv_min"])
    tl = core.tensor_laws(pred); r = core.test_tensor_law(tl, te)
    out["laws"]["TLX"] = dict(ratio=r, supported=bool(r < TAU), sv_min=tl["sv_min"])
    # ---- LAW-SFA on the degree-2 lift
    w, lam, mu = sfa_law([deg2_lift(e["O"]) for e in tr])
    rec("SFA_deg2", [deg2_lift(O) @ w for O in Ote], dict(lam=lam[:3].tolist()), qfun=lambda O: deg2_lift(O) @ w)
    # ---- prediction-trained encoder (J, Markov) and SFA on its coordinates
    ev = make_eval_set(W, re_)
    ev30 = make_eval_set(W, np.random.default_rng(re_.integers(1 << 31)), n_items=100, H=30)
    t = time.time()
    J = NousH(W.d_o, W.m, seeds[1], kz=16, kh=0, **NCFG); J.train(tr, steps=steps)
    out["pred"]["J"] = dict(nmse10=float(nmse_h(J.predict(ev), ev).mean()), nmse30=float(nmse_h(J.predict(ev30), ev30).mean()), wall=time.time() - t)
    feat = lambda mdl: (lambda O: np.hstack([O, mdl.encode_np(O)]))
    fJ = feat(J); w, lam, mu = sfa_law([fJ(e["O"]) for e in tr])
    rec("SFA_pred", [fJ(O) @ w for O in Ote], dict(lam=lam[:3].tolist()), qfun=lambda O: fJ(O) @ w)
    # ---- joint encoder: prediction + slowness branch
    t = time.time()
    Jq = NousH(W.d_o, W.m, seeds[2], kz=16, kh=0, eta_sfa=0.5, **NCFG); Jq.train(tr, steps=steps)
    out["pred"]["J_joint"] = dict(nmse10=float(nmse_h(Jq.predict(ev), ev).mean()), nmse30=float(nmse_h(Jq.predict(ev30), ev30).mean()), wall=time.time() - t)
    fq = feat(Jq); w, lam, mu = sfa_law([fq(e["O"]) for e in tr])
    rec("SFA_joint", [fq(O) @ w for O in Ote], dict(lam=lam[:3].tolist()), qfun=lambda O: fq(O) @ w)
    # ---- law seeker
    t = time.time()
    S = LawSeeker(W.d_o, seeds[3], hid=32); vs = S.train(tr, steps=steps)
    rec("SEEKER", [S.q_np(O) for O in Ote], dict(val_slowness=vs, wall=time.time() - t), qfun=S.q_np)
    # ---- EVALUATOR_ONLY floor: the true invariant's own prospective ratio
    ti0 = true_invariant(W, Ote[0])
    if ti0 is not None:
        out["laws_ref_EVALUATOR_ONLY"] = dict(true_invariant_ratio=law_ratio([true_invariant(W, O) for O in Ote]))
    # ---- law -> prediction: choose the most exact supported law (smallest prospective ratio on the Core's own later
    #      episodes), adopt projection only if it lowers 10-step error on those same own episodes (Core-side test)
    cands = {"SEEKER": lambda: S.q_np, "SFA_joint": lambda: _lin(fq, tr), "SFA_pred": lambda: _lin(fJ, tr), "SFA_deg2": lambda: _lin(deg2_lift, tr)}
    sup = sorted([k for k in cands if out["laws"][k]["supported"]], key=lambda k: out["laws"][k]["ratio"])
    if sup:
        k = sup[0]; qf = cands[k]()
        own = own_eval_items(te, H=10)
        e_base = float(np.mean((J.predict(own) - own["futO"]) ** 2)); e_proj = float(np.mean((law_project_rollout(J, own, qf) - own["futO"]) ** 2))
        adopt = e_proj < e_base
        out["pred"]["law_feedback"] = dict(law=k, own_err_base=e_base, own_err_proj=e_proj, adopted=bool(adopt))
        for H, evx in ((10, ev), (30, ev30)):
            base = J.predict(evx); proj = law_project_rollout(J, evx, qf)
            out["pred"][f"J_lawproj_H{H}"] = dict(law=k, nmse_proj=float(nmse_h(proj, evx).mean()), nmse_base=float(nmse_h(base, evx).mean()),
                                                  nmse_deployed=float(nmse_h(proj if adopt else base, evx).mean()))
    out["supported_methods"] = [k for k, v in out["laws"].items() if v["supported"]]
    return out


def _lin(fz, tr):
    from nous_h.laws import sfa_law
    ww = sfa_law([fz(e["O"]) for e in tr])[0]
    return lambda O: fz(O) @ ww


def own_eval_items(eps, H=10, ctx=10, stride=4):
    """Evaluator-shaped items built from the Core's OWN later episodes (noisy observations as targets)."""
    cO, cA, fA, fO = [], [], [], []
    for e in eps:
        T = len(e["A"])
        for t in range(ctx, T - H + 1, stride):
            cO.append(e["O"][t - ctx:t + 1]); cA.append(e["A"][t - ctx:t]); fA.append(e["A"][t:t + H]); fO.append(e["O"][t + 1:t + H + 1])
    return dict(ctxO=np.array(cO), ctxA=np.array(cA, int), futA=np.array(fA, int), futO=np.array(fO))


def law_project_rollout(J, ev, qf, eps_fd=1e-4):
    """Relift rollout of J where every predicted observation is moved (one Gauss-Newton step) onto the level set
    q(o) = q0, q0 = mean of q over the last 10 context observations (the Core's own estimate)."""
    K = J.Kcf; X = J.nx(ev["ctxO"]); N = len(X)
    q0 = np.array([qf(O[-10:]).mean() for O in ev["ctxO"]])
    x = X[:, -1]; Psi = J._psi_np(x)
    out = np.zeros((N, ev["futA"].shape[1], J.d_o))
    for j in range(ev["futA"].shape[1]):
        a = ev["futA"][:, j]
        Y = np.clip(np.nan_to_num(J.np_op(Psi, a, K)), -1e3, 1e3)
        xh = Y[:, :J.d_o] + x
        o = xh * J.sd + J.mu
        g = np.zeros_like(o); q = qf(o)
        for i in range(J.d_o):
            dd = np.zeros(J.d_o); dd[i] = eps_fd
            g[:, i] = (qf(o + dd) - qf(o - dd)) / (2 * eps_fd)
        o = o - ((q - q0) / ((g ** 2).sum(1) + 1e-9))[:, None] * g
        out[:, j] = o
        x = (o - J.mu) / J.sd; Psi = J._psi_np(x)
    return out


def _job(a):
    env, root, steps = a
    t = time.time()
    try:
        o = run_root(env, root, steps); o["status"] = "OK"
    except Exception as ex:
        import traceback
        o = dict(env=env, root=root, status="ERROR", error=repr(ex), tb=traceback.format_exc())
    o["wall_s"] = time.time() - t
    return o


if __name__ == "__main__":
    tag, envs, r0, n = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3]), int(sys.argv[4])
    steps = int(sys.argv[5]) if len(sys.argv) > 5 else 1500
    workers = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    rid, path = new_run_dir(tag)
    jdump(dict(run_id=rid, utc_start=utc(), envs=envs, roots=[r0, r0 + n - 1], steps=steps, tau=TAU, argv=sys.argv), os.path.join(path, "RUN_META.json"))
    jobs = [(e, r0 + i, steps) for e in envs for i in range(n)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for o in ex.map(_job, jobs):
            jdump(o, os.path.join(path, f"raw_{o['env']}__{o['root']}.json"))
            if o["status"] == "OK":
                print(o["env"], o["root"], "supported:", o["supported_methods"],
                      {k: round(v["ratio"], 4) for k, v in o["laws"].items()},
                      {k: round(v.get("spearman_true_EVALUATOR_ONLY", -1), 3) for k, v in o["laws"].items() if "spearman_true_EVALUATOR_ONLY" in v},
                      {k: {kk: round(vv, 4) for kk, vv in v.items() if isinstance(vv, float)} for k, v in o["pred"].items()}, flush=True)
            else:
                print(o["env"], o["root"], "ERROR", o["error"], o.get("tb", "")[-600:], flush=True)
    print(rid)
