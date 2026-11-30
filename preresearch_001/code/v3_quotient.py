"""V3: functional identity of a latent representation = its class in the task-relevant quotient.

Linear predictive-state system  s' = A_a s + w,  y = C s + v  (k=4 latent, p=2 observed, 3 actions).
All test predictions E[y_{t+j} | s_t, a_{t:t+j}] = C A_{a_j}...A_{a_1} s_t depend on s only through
its class modulo the unobservable subspace N = {u : C A_w u = 0 for every action word w}.

Checks
 (a) z = T s (any invertible T): identical test predictions, but linear CKA(s, z) < 1 for non-orthogonal T
     -> geometry similarity is not necessary for functional identity.
 (b) z = s + large noise along N (unobservable direction): identical predictions, low CKA.
 (c) z = s with one observable direction replaced by noise of equal variance: high CKA, broken predictions
     -> geometry similarity is not sufficient.
 (d) witness alignment: least-squares map on test-response signatures recovers function across (a),(b);
     orthogonal Procrustes does not.
 (e) nonlinear readout g(z) = tanh(W z): pull-back pseudo-metric G = J^T J; path integral
     g(z1)-g(z0) = int J(z0 + t d) d dt; edits in ker J move the latent but not the function (first order).
Seeds 970301-970320 (exploratory).
"""
import itertools, time
import numpy as np
from common import lower_priority, save

lower_priority()
K, P, NA = 4, 2, 3


def cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    hsic = np.linalg.norm(X.T @ Y, "fro") ** 2
    return float(hsic / (np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro")))


def system(rng):
    # unobservable direction u: C u = 0 and A_a u = lam_a u (invariant), so u never reaches y
    A = []
    Q, _ = np.linalg.qr(rng.standard_normal((K, K)))
    u = Q[:, 3]
    Cobs = rng.standard_normal((P, 3)) @ Q[:, :3].T            # C u = 0
    for a in range(NA):
        B = Q[:, :3] @ (0.8 * np.linalg.qr(rng.standard_normal((3, 3)))[0]) @ Q[:, :3].T
        B = B + rng.uniform(-0.9, 0.9) * np.outer(u, u) + 0.3 * np.outer(u, rng.standard_normal(3) @ Q[:, :3].T)
        A.append(B)
    return np.array(A), Cobs, u


def test_responses(Z, A, C, words):
    """Stacked predictions C A_w z for all action words w (the test signature of each latent)."""
    out = []
    for w in words:
        M = np.eye(A.shape[1])
        for a in w: M = A[a] @ M
        out.append(Z @ (C @ M).T)
    return np.hstack(out)


def transport(A, C, T):
    Ti = np.linalg.inv(T)
    return np.array([T @ a @ Ti for a in A]), C @ Ti


def run(seeds):
    words = [w for L in range(1, 4) for w in itertools.product(range(NA), repeat=L)]
    rows = []
    for s in seeds:
        rng = np.random.default_rng(s)
        A, C, u = system(rng)
        S = rng.standard_normal((2000, K))
        R0 = test_responses(S, A, C, words)
        rec = {"seed": s}
        for kappa in [1, 3, 10, 30]:
            U, _ = np.linalg.qr(rng.standard_normal((K, K))); V, _ = np.linalg.qr(rng.standard_normal((K, K)))
            T = U @ np.diag(np.geomspace(1, kappa, K)) @ V.T
            Z = S @ T.T
            A2, C2 = transport(A, C, T)
            rec[f"a_kappa{kappa}_cka"] = cka(S, Z)
            rec[f"a_kappa{kappa}_maxpreddiff"] = float(np.abs(test_responses(Z, A2, C2, words) - R0).max())
            # (d) alignment from a 64-history witness set using only test-response signatures
            Wi = rng.choice(2000, 64, replace=False)
            M_ls = np.linalg.lstsq(Z[Wi], S[Wi], rcond=None)[0]            # needs paired witnesses
            U2, _, V2 = np.linalg.svd(Z[Wi].T @ S[Wi]); M_pr = U2 @ V2       # orthogonal Procrustes
            for nm, M in [("ls", M_ls), ("procrustes", M_pr)]:
                Sh = Z @ M
                rec[f"d_kappa{kappa}_{nm}_relerr"] = float(np.linalg.norm(test_responses(Sh, A, C, words) - R0) / np.linalg.norm(R0))
        # (b) noise along the unobservable direction
        Zb = S + 5.0 * rng.standard_normal((2000, 1)) * u
        rec["b_unobs_noise_cka"] = cka(S, Zb)
        rec["b_unobs_noise_maxpreddiff"] = float(np.abs(test_responses(Zb, A, C, words) - R0).max())
        # (c) replace one observable direction by independent noise of equal variance
        Qobs = np.linalg.qr(np.linalg.pinv(C) )[0][:, :1]                   # a direction C sees
        coef = S @ Qobs
        Zc = S - coef @ Qobs.T + rng.standard_normal(coef.shape) * coef.std() @ Qobs.T
        rec["c_obsdir_replaced_cka"] = cka(S, Zc)
        rec["c_obsdir_replaced_relerr"] = float(np.linalg.norm(test_responses(Zc, A, C, words) - R0) / np.linalg.norm(R0))
        # (e) nonlinear readout, pull-back metric, path integral
        W = rng.standard_normal((6, K))
        g = lambda z: np.tanh(z @ W.T)
        J = lambda z: (1 - np.tanh(W @ z) ** 2)[:, None] * W
        z0 = rng.standard_normal(K) * 0.5
        d = rng.standard_normal(K); d /= np.linalg.norm(d)
        ts = np.linspace(0, 1, 401)
        pint = np.trapezoid(np.stack([J(z0 + t * d) @ d for t in ts]), ts, axis=0)
        rec["e_pathintegral_abs_err"] = float(np.abs(pint - (g(z0 + d) - g(z0))).max())
        # first-order: edit inside ker J(z0) vs random edit of equal norm (W is 6xK so ker is empty;
        # use the least-sensitive pull-back eigen-direction instead)
        Gm = J(z0).T @ J(z0); ev, evec = np.linalg.eigh(Gm)
        eps = 0.05
        weak, strong = evec[:, 0], evec[:, -1]
        rec["e_metric_eig_ratio"] = float(ev[0] / ev[-1])
        rec["e_change_weakdir"] = float(np.linalg.norm(g(z0 + eps * weak) - g(z0)))
        rec["e_change_strongdir"] = float(np.linalg.norm(g(z0 + eps * strong) - g(z0)))
        rows.append(rec)
    keys = [k for k in rows[0] if k != "seed"]
    summ = {k: {"median": float(np.median([r[k] for r in rows])), "min": float(np.min([r[k] for r in rows])),
                "max": float(np.max([r[k] for r in rows]))} for k in keys}
    return summ, rows


if __name__ == "__main__":
    t0 = time.time()
    summ, rows = run(list(range(970301, 970321)))
    print("sha", save("V3_QUOTIENT_RESULTS.json", {"script": "v3_quotient.py", "summary": summ, "rows": rows,
                                                   "elapsed_s": time.time() - t0}))
    for k, v in summ.items(): print(k, {a: round(b, 4) for a, b in v.items()})
