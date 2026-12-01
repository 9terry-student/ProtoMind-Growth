"""P3 / P4 / P5 — closed-form checks of three design principles.  python proto_p345.py OUT.json
P3 (identity): same VALUE vs same CAUSE. Two cells a, b; contexts c = 1..C. 'same' : a_c = b_c = phi_c (one cause that
   moves with the context); 'coincident': a_1 = b_1 but a_c, b_c independent for c >= 2. Estimates with sd 0.01.
   Methods: value-BF in one context (RKL-3 sharing test) vs tied-vs-free hierarchical BF across contexts.
   Seeds 987401-987600 (one per trial).
P4 (knowledge -> representation): 8 mixed sensors o = Q [s1, s2, d, f, n1..n4]; s1 action-driven AR(0.8), s2 PASSIVE
   AR(0.55) (not action-driven), d slow distractor AR(0.985), f fast AR(0.2). Latent direction found by: passive linear JEPA
   (max predictability), action-excess covariance (QJEPA Delta Sigma_act), and a CELL-conditioned latent given the cell's
   known pole (0.8 -> s1, 0.55 -> s2), a wrong cell (0.9), and the bidirectional loop (latent <-> cell pole) from rough
   starts. R^2 of the found latent with each source. Seeds 987601-987640.
P5 (knowledge as a LEARNER): tasks theta = U alpha + eps (d 40, rank 3), new task with n = 8 samples; T earlier tasks
   learned with 40 samples each. Learners for the new task: fresh ridge (evidence), stored-function reuse (+ ridge
   correction), stored functions as KSE prior directions (RKL-2/3), hierarchical learner formed from knowledge (low-rank
   Gaussian prior estimated from the stored functions), oracle prior. Excess error vs T: knowledge-as-learner vs
   knowledge-as-functions, and saturation; an open-ended variant adds a new structure direction every 8 tasks.
   Seeds 987701-987740."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from lcn.cells import log_bf_tied_vs_free, passive_latent, cell_latent, refine_pole, _geig


# ------------------------------------------------------------------ P3
def p3(trials=200, sd=0.01, spread=(0.6, 0.9)):
    var_u = (spread[1] - spread[0]) ** 2 / 12; out = {}
    for C in (1, 2, 3, 5):
        res = {"same": [], "coincident": []}
        for t in range(trials):
            r = np.random.default_rng([987401 + t, C])
            for sc in res:
                phi = r.uniform(*spread, C)
                a = phi.copy(); b = phi.copy() if sc == "same" else np.r_[phi[0], r.uniform(*spread, C - 1)]
                ae = a + r.normal(0, sd, C); be = b + r.normal(0, sd, C)
                v1 = [sd ** 2] * C
                bf_value = log_bf_tied_vs_free(ae[:1], v1[:1], be[:1], v1[:1], var_u)       # one context only: value equality
                bf_ctx = log_bf_tied_vs_free(ae, v1, be, v1, var_u)                          # covariation across contexts
                res[sc].append((bf_value > 0, bf_ctx > 0))
        out[str(C)] = {sc: dict(value_test_says_same=float(np.mean([x[0] for x in v])), context_test_says_same=float(np.mean([x[1] for x in v])))
                       for sc, v in res.items()}
    return out


# ------------------------------------------------------------------ P4
def gen_p4(seed, E=8, T=200, D=8):
    r = np.random.default_rng([seed, 4]); Q = r.normal(size=(D, D))
    A = np.zeros((E, T), int); S = np.zeros((E, T + 1, D)); g = np.array([-1.0, 0.0, 1.2])
    for e in range(E):
        a = int(r.integers(3))
        for t in range(T):
            if r.random() < 0.2:
                a = int(r.integers(3))
            A[e, t] = a; s = S[e, t]; nxt = np.zeros(D)
            nxt[0] = 0.8 * s[0] + 0.5 * g[a] + 0.3 * r.normal()             # s1: action-driven, pole 0.8
            nxt[1] = 0.55 * s[1] + 0.6 * r.normal()                          # s2: passive, pole 0.55
            nxt[2] = 0.985 * s[2] + 0.25 * r.normal()                        # d : slow distractor
            nxt[3] = 0.2 * s[3] + 0.6 * r.normal()                           # f : fast
            nxt[4:] = 0.6 * r.normal(size=D - 4)
            S[e, t + 1] = nxt
    O = S @ Q.T + 0.05 * r.normal(size=S.shape)
    return O, A, S


def r2(z, s):
    z = z.reshape(-1); s = s.reshape(-1); return float(np.corrcoef(z, s)[0, 1] ** 2)


def action_excess(O, A):
    D = O.shape[2]; X0 = O[:, :-1].reshape(-1, D); X1 = O[:, 1:].reshape(-1, D); a = A.reshape(-1)
    G = np.stack([(a == j).astype(float) for j in range(3)], 1); Z = np.c_[X0, G]
    B = np.linalg.lstsq(Z, X1, rcond=None)[0]; eff = G @ B[D:]; eff = eff - eff.mean(0)
    Dlt = eff.T @ eff / len(eff); X0c = X0 - X0.mean(0); C0 = X0c.T @ X0c / len(X0c)
    ev, V = _geig(Dlt, C0 + 1e-9 * np.eye(D)); return V[:, [int(np.argmax(ev))]]


def p4(seeds=range(987601, 987641)):
    rows = []
    for sd in seeds:
        O, A, S = gen_p4(sd); src = {"s1": S[:, :, 0], "s2": S[:, :, 1], "d": S[:, :, 2]}
        found = {"passive": passive_latent(O), "action_excess": action_excess(O, A), "cell_0.80": cell_latent(O, A, 0.80),
                 "cell_0.55": cell_latent(O, A, 0.55), "cell_wrong_0.90": cell_latent(O, A, 0.90)}
        rec = {k: {n: r2(O @ w, s) for n, s in src.items()} for k, w in found.items()}
        p_hat = {k: refine_pole(O, A, found[k][:, 0])[0] for k in ("cell_0.80", "cell_0.55", "cell_wrong_0.90")}
        loops = {}
        for p0 in (0.3, 0.6, 0.7, 0.95):
            p = p0
            for it in range(12):
                w = cell_latent(O, A, p); p = refine_pole(O, A, w[:, 0])[0]
            loops[str(p0)] = dict(p_final=p, **{n: r2(O @ w, s) for n, s in src.items()})
        rows.append(dict(seed=sd, r2=rec, cell_pole_refit=p_hat, loops=loops))
    agg = {k: {n: float(np.mean([x["r2"][k][n] for x in rows])) for n in ("s1", "s2", "d")} for k in rows[0]["r2"]}
    loop_agg = {p0: dict(p_final_mean=float(np.mean([x["loops"][p0]["p_final"] for x in rows])),
                         **{n: float(np.mean([x["loops"][p0][n] for x in rows])) for n in ("s1", "s2", "d")}) for p0 in rows[0]["loops"]}
    refit = {k: float(np.mean([x["cell_pole_refit"][k] for x in rows])) for k in rows[0]["cell_pole_refit"]}
    return dict(mean_r2=agg, loops=loop_agg, cell_pole_refit_mean=refit, rows=rows)


# ------------------------------------------------------------------ P5
def ridge_ev(X, y, prior_cov, s2=None):
    """posterior mean under N(0, scale*prior_cov) with scale chosen by evidence over a grid (noise var profiled)."""
    best = None
    for sc in np.logspace(-3, 2, 16):
        C = sc * X @ prior_cov @ X.T + np.eye(len(y)); _, ld = np.linalg.slogdet(C); q = y @ np.linalg.solve(C, y)
        lev = -0.5 * len(y) * np.log(q / len(y)) - 0.5 * ld
        if best is None or lev > best[0]:
            best = (lev, sc)
    sc = best[1]; C = sc * X @ prior_cov @ X.T + np.eye(len(y))
    return sc * prior_cov @ X.T @ np.linalg.solve(C, y)


def sbl_dirs(X, y, H):
    """stored functions as KSE prior directions: Sigma = t0 I + sum tau_k h_k h_k', tau_k by evidence (coordinate grid)."""
    d = X.shape[1]; tau = np.zeros(H.shape[1]); t0 = 0.1
    def lev(t0, tau):
        Sg = t0 * np.eye(d) + (H * tau) @ H.T; C = X @ Sg @ X.T + 0.09 * np.eye(len(y)); _, ld = np.linalg.slogdet(C)
        return -0.5 * y @ np.linalg.solve(C, y) - 0.5 * ld
    grid = np.r_[0, np.logspace(-2, 1.5, 8)]
    for sweep in range(2):
        t0 = max(np.logspace(-3, 0, 7), key=lambda v: lev(v, tau))
        for k in range(H.shape[1]):
            best = max(grid, key=lambda v: lev(t0, np.r_[tau[:k], v, tau[k + 1:]])); tau[k] = best
    Sg = t0 * np.eye(d) + (H * tau) @ H.T
    return Sg @ X.T @ np.linalg.solve(X @ Sg @ X.T + 0.09 * np.eye(len(y)), y)


def hier_prior(Th, k_max=6, noise_var=None):
    """learner formed from knowledge: low-rank Gaussian prior from stored function estimates (PPCA, rank by BIC)."""
    T, d = Th.shape; mu = Th.mean(0) if T > 1 else np.zeros(d); C = (Th - mu).T @ (Th - mu) / max(T, 1)
    ev, V = np.linalg.eigh(C); ev, V = ev[::-1], V[:, ::-1]
    nv = noise_var if noise_var is not None else 0.0
    keep = [i for i in range(min(k_max, T)) if ev[i] > 4 * (nv + 1e-4)]
    Sg = (V[:, keep] * np.maximum(ev[keep] - nv, 1e-6)) @ V[:, keep].T + 1e-3 * np.eye(d)
    return mu, Sg


def p5(seeds=range(987701, 987741), d=40, k=3, n=8, n_past=40, Ts=(1, 2, 4, 8, 16, 32, 64), sig=0.3):
    res = {"stationary": {}, "open_ended": {}}
    for mode in res:
        for T in Ts:
            errs = {m: [] for m in ("fresh", "reuse", "kse_dirs", "hier_learner", "oracle")}
            for sd in seeds:
                r = np.random.default_rng([sd, T, 1 if mode == "open_ended" else 0])
                kk = k if mode == "stationary" else k + (T + 1) // 8           # open-ended: structure keeps arriving
                U = np.linalg.qr(r.normal(size=(d, max(kk, k) + 8)))[0][:, :max(kk, k)]
                def task(idx):
                    dims = U if mode == "stationary" else U[:, :min(kk, k + idx // 8)]
                    return dims @ r.normal(size=dims.shape[1]) + 0.01 * r.normal(size=d)
                Th = []
                for t in range(T):
                    th = task(t); X = r.normal(size=(n_past, d)); y = X @ th + sig * r.normal(size=n_past)
                    Th.append(ridge_ev(X, y, np.eye(d)))
                Th = np.array(Th); th = task(T); X = r.normal(size=(n, d)); y = X @ th + sig * r.normal(size=n)
                est = {"fresh": ridge_ev(X, y, np.eye(d))}
                j = int(np.argmin([np.sum((y - X @ h) ** 2) for h in Th])); res_ = y - X @ Th[j]
                est["reuse"] = Th[j] + ridge_ev(X, res_, 0.1 * np.eye(d))
                Hn = (Th / (np.linalg.norm(Th, axis=1, keepdims=True) + 1e-12)).T
                est["kse_dirs"] = sbl_dirs(X, y, Hn)
                mu, Sg = hier_prior(Th, noise_var=sig ** 2 / n_past)
                est["hier_learner"] = mu + ridge_ev(X, y - X @ mu, Sg)
                dims = U if mode == "stationary" else U[:, :min(kk, k + T // 8)]
                est["oracle"] = ridge_ev(X, y, dims @ dims.T + 1e-4 * np.eye(d))
                for m, e in est.items():
                    errs[m].append(float(np.sum((e - th) ** 2) / np.sum(th ** 2)))
            res[mode][str(T)] = {m: float(np.exp(np.mean(np.log(v)))) for m, v in errs.items()}
    return res


def p5_open_v2(seeds=range(987701, 987741), d=40, n=8, n_past=40, sig=0.3, era=8,
               Ts=(1, 4, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32, 33, 48, 63, 64)):
    """D-PR3-02 (post hoc correction of the open-ended variant): constant per-task complexity. A base subspace B (2 dims)
    is shared by every task; every `era` tasks a NEW 2-dim subspace E_e appears; task t uses B and E_{t // era}.
    The new task at index T is the next one; T = era multiples are first tasks of a new era (its subspace never seen)."""
    res = {}
    for T in Ts:
        errs = {m: [] for m in ("fresh", "kse_dirs", "hier_learner", "oracle_current")}
        for sd in seeds:
            r = np.random.default_rng([sd, T, 2]); n_era = T // era + 1
            Q = np.linalg.qr(r.normal(size=(d, 2 + 2 * n_era)))[0]; Bs = Q[:, :2]; Es = [Q[:, 2 + 2 * e: 4 + 2 * e] for e in range(n_era)]
            def task(t):
                return Bs @ r.normal(size=2) + Es[t // era] @ r.normal(size=2) + 0.01 * r.normal(size=d)
            Th = []
            for t in range(T):
                th = task(t); X = r.normal(size=(n_past, d)); y = X @ th + sig * r.normal(size=n_past); Th.append(ridge_ev(X, y, np.eye(d)))
            Th = np.array(Th); th = task(T); X = r.normal(size=(n, d)); y = X @ th + sig * r.normal(size=n)
            est = {"fresh": ridge_ev(X, y, np.eye(d))}
            Hn = (Th / (np.linalg.norm(Th, axis=1, keepdims=True) + 1e-12)).T; est["kse_dirs"] = sbl_dirs(X, y, Hn)
            mu, Sg = hier_prior(Th, k_max=12, noise_var=sig ** 2 / n_past); est["hier_learner"] = mu + ridge_ev(X, y - X @ mu, Sg)
            U = np.c_[Bs, Es[T // era]]; est["oracle_current"] = ridge_ev(X, y, U @ U.T + 1e-4 * np.eye(d))
            for m, e in est.items():
                errs[m].append(float(np.sum((e - th) ** 2) / np.sum(th ** 2)))
        res[str(T)] = {m: float(np.exp(np.mean(np.log(v)))) for m, v in errs.items()}
    return res


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "p5v2":
    out = dict(P5_open_v2=p5_open_v2()); json.dump(out, open(sys.argv[1], "w"), indent=1, default=float)
    for T, v in out["P5_open_v2"].items():
        print(T, " ".join(f"{k} {x:.3f}" for k, x in v.items()))
elif __name__ == "__main__":
    out = dict(P3=p3(), P4=p4(), P5=p5())
    json.dump(out, open(sys.argv[1], "w"), indent=1, default=float)
    print(json.dumps(dict(P3=out["P3"], P4={k: v for k, v in out["P4"].items() if k != "rows"}, P5=out["P5"]), indent=0)[:6000])
