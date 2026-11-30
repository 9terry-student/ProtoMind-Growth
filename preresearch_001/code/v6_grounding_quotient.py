"""V6 (rev1). Two checks on what a learned latent state identifies.

V6a  Self-predictive (JEPA-style: stop-gradient EMA target, latent loss, orthonormal encoder)
     vs grounded predictive-state regression (reduced-rank regression on future task tests).
     World: task latent s1 (eig 0.8, rotation) and a persistent distractor s2 that never
     affects the task target, both mixed into 6-d observations.
     Prediction: self-prediction ranks directions by persistence, so it captures s2 when
     s2 is slower than s1; grounded regression ranks by task predictiveness.

V6b  Two-sided quotient (Kalman decomposition). Two exactly equivalent non-minimal
     realizations differ in a reachable-unobservable part and an unreachable part.
     Alignment attempts: ambient operator GL(n) fit, reachable (trajectory) GL fit,
     observable signature (future-output map). Mirrors the ContraMamba M8a / task-reachable
     quotient pattern (partial suppression by reachability, full collapse only downstream).

Exploratory, numpy, seeds 971101-971120 (V6a) and 971151-971170 (V6b).
"""
import numpy as np
from common import lower_priority, tci, label, save

lower_priority()


# ---------------------------------------------------------------- V6a
def simulate(rng, T, eig2, th, R, c):
    A1 = 0.8 * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    A2 = eig2 * np.array([[np.cos(0.05), -np.sin(0.05)], [np.sin(0.05), np.cos(0.05)]])
    s1, s2 = np.zeros(2), np.zeros(2)
    S1, S2 = np.zeros((T, 2)), np.zeros((T, 2))
    q1, q2 = np.sqrt(1 - 0.64), np.sqrt(1 - eig2 ** 2)
    for t in range(T):
        s1 = A1 @ s1 + q1 * rng.normal(size=2)
        s2 = A2 @ s2 + q2 * rng.normal(size=2)
        S1[t], S2[t] = s1, s2
    O = np.hstack([S1, S2]) @ R.T + 0.1 * rng.normal(size=(T, R.shape[0]))
    y = S1 @ c + 0.1 * rng.normal(size=T)
    return O, y, S1, S2


def design(O, y, H=3):
    # history h_t = [o_t, o_{t-1}], grounded tests psi_t = [y_{t+1..t+H}]
    T = len(y)
    h = np.hstack([O[1:T - H], O[0:T - H - 1]])
    psi = np.stack([y[1 + k:T - H + k] for k in range(1, H + 1)], 1)
    return h, psi


def orth(W):
    q, _ = np.linalg.qr(W.T)
    return q.T


def jepa(C0, C1, Cpsi, k, rng, beta=0.0, iters=3000, lr=0.05, ema=0.99):
    """Linear self-predictive learning on whitened history.
    loss = E||P W h_t - Wbar h_{t+1}||^2 (+ beta * E||psi - B W h||^2), predictor P (and B)
    solved in closed form each step (two-timescale), W kept orthonormal, Wbar = EMA(W)."""
    d = C0.shape[0]
    W = orth(rng.normal(size=(k, d)))
    Wb = W.copy()
    for _ in range(iters):
        P = (Wb @ C1 @ W.T) @ np.linalg.inv(W @ C0 @ W.T)
        g = 2 * P.T @ (P @ W @ C0 - Wb @ C1)
        if beta > 0:
            B = Cpsi @ W.T @ np.linalg.inv(W @ C0 @ W.T)
            g += beta * 2 * B.T @ (B @ W @ C0 - Cpsi)
        W = orth(W - lr * g)
        Wb = ema * Wb + (1 - ema) * W
    return W


def r2(Z, X):
    """fraction of variance of X explained linearly by Z."""
    Zc, Xc = Z - Z.mean(0), X - X.mean(0)
    beta, *_ = np.linalg.lstsq(Zc, Xc, rcond=None)
    return float(1 - ((Xc - Zc @ beta) ** 2).sum() / (Xc ** 2).sum())


def probe_nmse(Ztr, Ptr, Zte, Pte):
    A = np.hstack([Ztr, np.ones((len(Ztr), 1))])
    beta, *_ = np.linalg.lstsq(A, Ptr, rcond=None)
    pred = np.hstack([Zte, np.ones((len(Zte), 1))]) @ beta
    return float(((pred - Pte) ** 2).mean() / Pte.var(0).mean())


def v6a(seed, eig2):
    rng = np.random.default_rng(seed)
    th = rng.uniform(0.3, 0.8)
    R = rng.normal(size=(6, 4))
    c = rng.normal(size=2)
    Otr, ytr, S1tr, S2tr = simulate(rng, 6000, eig2, th, R, c)
    Ote, yte, S1te, S2te = simulate(rng, 6000, eig2, th, R, c)
    htr, ptr = design(Otr, ytr)
    hte, pte = design(Ote, yte)
    mu, sd = htr.mean(0), htr.std(0)
    Cov = np.cov(((htr - mu) / sd).T)
    ev, U = np.linalg.eigh(Cov)
    Wh = U @ np.diag(ev ** -0.5) @ U.T            # whitening
    Xtr, Xte = ((htr - mu) / sd) @ Wh, ((hte - mu) / sd) @ Wh
    C0 = np.eye(Xtr.shape[1])
    C1 = Xtr[1:].T @ Xtr[:-1] / (len(Xtr) - 1)    # E[h_{t+1} h_t^T]
    pc = ptr - ptr.mean(0)
    Cpsi = pc.T @ Xtr / len(Xtr)                  # E[psi h^T]
    out = {}
    k = 2
    # grounded reduced-rank regression: top right singular vectors of Cpsi (whitened inputs)
    _, _, Vt = np.linalg.svd(Cpsi)
    W_g = Vt[:k]
    W_j = jepa(C0, C1, Cpsi, k, rng)
    W_jg = jepa(C0, C1, Cpsi, k, rng, beta=1.0)
    s1_te, s2_te = S1te[1:len(Xte) + 1], S2te[1:len(Xte) + 1]
    for name, W in (("grounded_rrr", W_g), ("jepa_selfpred", W_j), ("jepa_plus_grounded", W_jg)):
        Ztr, Zte = Xtr @ W.T, Xte @ W.T
        out[name] = {"task_nmse": probe_nmse(Ztr, ptr, Zte, pte),
                     "r2_task_latent": r2(Zte, s1_te), "r2_distractor": r2(Zte, s2_te)}
    # full-rank oracle reference (all 12 whitened inputs)
    out["full_inputs"] = {"task_nmse": probe_nmse(Xtr, ptr, Xte, pte)}
    return out


# ---------------------------------------------------------------- V6b
def realization(rng, Am, Bm, Cm, nuo=2, nur=2):
    k, m = Bm.shape
    p = Cm.shape[0]
    n = k + nuo + nur
    A = np.zeros((n, n))
    A[:k, :k] = Am
    A[k:k + nuo, :k] = rng.normal(size=(nuo, k)) * 0.5            # driven by reachable state
    A[k:k + nuo, k:k + nuo] = np.diag(rng.uniform(-0.8, 0.8, nuo))
    A[k + nuo:, k + nuo:] = np.diag(rng.uniform(-0.8, 0.8, nur))   # unreachable block
    B = np.vstack([Bm, rng.normal(size=(nuo, m)), np.zeros((nur, m))])
    C = np.hstack([Cm, np.zeros((p, nuo)), rng.normal(size=(p, nur))])  # unreachable but observable
    T = rng.normal(size=(n, n)) + 2 * np.eye(n)
    Ti = np.linalg.inv(T)
    return T @ A @ Ti, T @ B, C @ Ti


def run_states(A, B, U):
    x = np.zeros(A.shape[0])
    X = []
    for u in U:
        x = A @ x + B @ u
        X.append(x.copy())
    return np.array(X)


def signature(A, C, X, L=6):
    O = np.vstack([C @ np.linalg.matrix_power(A, j) for j in range(1, L + 1)])
    return X @ O.T


def operator_alignment(A1, B1, C1, A2, B2, C2):
    """min_T ||T A1 - A2 T|| + ||T B1 - B2|| + ||C2 T - C1|| (linear least squares in vec T)."""
    n = A1.shape[0]
    I = np.eye(n)
    rows = [np.kron(A1.T, I) - np.kron(I, A2), np.kron(B1.T, I), np.kron(I, C2)]
    rhs = [np.zeros(n * n), B2.reshape(-1, order="F"), C1.reshape(-1, order="F")]
    M = np.vstack(rows)
    r = np.concatenate(rhs)
    v, *_ = np.linalg.lstsq(M, r, rcond=None)
    res = np.linalg.norm(M @ v - r) / np.linalg.norm(r)
    return float(res)


def lin_cka(X, Y):
    X, Y = X - X.mean(0), Y - Y.mean(0)
    return float(np.linalg.norm(Y.T @ X) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def v6b(seed):
    rng = np.random.default_rng(seed)
    k, m, p = 2, 2, 2
    th = rng.uniform(0.3, 1.0)
    Am = 0.85 * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    Bm, Cm = rng.normal(size=(k, m)), rng.normal(size=(p, k))
    r1 = realization(rng, Am, Bm, Cm)
    r2_ = realization(rng, Am, Bm, Cm)
    U = rng.normal(size=(3000, m))
    X1, X2 = run_states(r1[0], r1[1], U), run_states(r2_[0], r2_[1], U)
    Y1, Y2 = X1 @ r1[2].T, X2 @ r2_[2].T
    out = {"output_equivalence_maxabs": float(np.abs(Y1 - Y2).max())}
    out["ambient_operator_residual"] = operator_alignment(*r1, *r2_)
    T, *_ = np.linalg.lstsq(X1, X2, rcond=None)                # reachable (trajectory) GL fit
    out["reachable_state_residual"] = float(np.linalg.norm(X1 @ T - X2) / np.linalg.norm(X2))
    S1, S2 = signature(r1[0], r1[2], X1), signature(r2_[0], r2_[2], X2)
    out["signature_residual_no_fit"] = float(np.linalg.norm(S1 - S2) / np.linalg.norm(S2))
    out["cka_states"] = lin_cka(X1, X2)
    out["cka_signatures"] = lin_cka(S1, S2)
    return out


if __name__ == "__main__":
    res = {"V6a": {}, "V6b": []}
    for eig2, tag in ((0.98, "slow_distractor"), (0.3, "fast_distractor")):
        rows = [v6a(971101 + i, eig2) for i in range(20)]
        summ = {}
        for arm in ("grounded_rrr", "jepa_selfpred", "jepa_plus_grounded"):
            summ[arm] = {key: [float(np.min([r[arm][key] for r in rows])), float(np.median([r[arm][key] for r in rows])),
                               float(np.max([r[arm][key] for r in rows]))] for key in rows[0][arm]}
        c = tci([np.log(r["jepa_selfpred"]["task_nmse"] / r["grounded_rrr"]["task_nmse"]) for r in rows])
        c["label_for_grounded"] = label({"ratio": 1 / c["ratio"], "lo": 1 / c["hi"], "hi": 1 / c["lo"]})
        summ["jepa_over_grounded_task_nmse"] = c
        c2 = tci([np.log(r["jepa_plus_grounded"]["task_nmse"] / r["grounded_rrr"]["task_nmse"]) for r in rows])
        summ["jepa_plus_grounded_over_grounded"] = c2
        summ["full_inputs_task_nmse_median"] = float(np.median([r["full_inputs"]["task_nmse"] for r in rows]))
        res["V6a"][tag] = {"summary_min_median_max": summ, "rows": rows}
        print(tag, {a: summ[a]["task_nmse"] for a in ("grounded_rrr", "jepa_selfpred", "jepa_plus_grounded")},
              "r2dist", summ["jepa_selfpred"]["r2_distractor"], "ratio", c)
    rows = [v6b(971151 + i) for i in range(20)]
    res["V6b"] = {"rows": rows, "summary_min_median_max": {key: [float(np.min([r[key] for r in rows])),
                  float(np.median([r[key] for r in rows])), float(np.max([r[key] for r in rows]))] for key in rows[0]}}
    print("V6b", res["V6b"]["summary_min_median_max"])
    print("sha", save("V6_GROUNDING_QUOTIENT_RESULTS.json", res))
