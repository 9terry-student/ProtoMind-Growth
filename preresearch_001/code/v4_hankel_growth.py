"""V4: deficit-driven state growth as a Hankel-rank test (no human grammar).

For a partially observed linear system with logged random actions,
  E[y_{t+1:t+H} | h_t, a_{t+1:t+H}] = O s_t + (action terms),
so the history -> future cross-covariance (after removing the future-action part) has rank
dim(s). The Core grows its predictive state one dimension at a time while the next singular
value of the whitened history->future coefficient matrix exceeds a permutation null
(histories shuffled, future actions kept aligned). Re-selection from sufficient statistics,
no frozen earlier choice.

Worlds: hidden linear state k in {1,2,3,4} observed through p=1 sensor; 'noise' world (future
independent of history, rank 0); 'delay' world y_t = a_{t-3} (finite memory rank 3).
Seeds 970401-970420 (exploratory).
"""
import time
import numpy as np
from common import lower_priority, save

lower_priority()
L, H, NA = 8, 6, 2


def sim(kind, k, n, rng):
    T = n + L + H + 5
    a = rng.integers(0, NA, T).astype(float) * 2 - 1
    y = np.zeros(T)
    if kind == "linear":
        Q, _ = np.linalg.qr(rng.standard_normal((k, k)))
        lam = rng.uniform(0.6, 0.95, k) * rng.choice([-1, 1], k)
        A = Q @ np.diag(lam) @ Q.T
        B = rng.standard_normal(k); C = rng.standard_normal(k)
        s = np.zeros(k)
        for t in range(T):
            s = A @ s + B * a[t] + 0.3 * rng.standard_normal(k)
            y[t] = C @ s + 0.3 * rng.standard_normal()
    elif kind == "noise":
        y = rng.standard_normal(T)
    elif kind == "delay":
        y[3:] = a[:-3]; y += 0.3 * rng.standard_normal(T)
    return y, a


def design(y, a):
    T = len(y)
    idx = np.arange(L, T - H)
    Hh = np.stack([np.concatenate([y[t - L + 1:t + 1], a[t - L + 1:t + 1]]) for t in idx])
    Fa = np.stack([a[t + 1:t + H + 1] for t in idx])
    Fy = np.stack([y[t + 1:t + H + 1] for t in idx])
    return Hh, Fa, Fy


def hist_singular_values(Hh, Fa, Fy):
    # partial out future actions (FWL), whiten both sides, SVD of the cross-covariance (= CCA)
    def resid(M, X):
        X1 = np.hstack([np.ones((len(X), 1)), X])
        return M - X1 @ np.linalg.lstsq(X1, M, rcond=None)[0]
    Hr, Yr = resid(Hh, Fa), resid(Fy, Fa)
    def whiten(M):
        U, s, _ = np.linalg.svd(M, full_matrices=False)
        keep = s > 1e-8 * s[0]
        return U[:, keep]
    return np.linalg.svd(whiten(Hr).T @ whiten(Yr), compute_uv=False)


def choose_rank(Hh, Fa, Fy, rng, nperm=40, q=0.95):
    sv = hist_singular_values(Hh, Fa, Fy)
    # circular-shift null: keeps each series' serial correlation, breaks history<->future pairing
    n = len(Hh)
    shifts = rng.integers(L + H, n - L - H, nperm)
    null = np.array([hist_singular_values(np.roll(Hh, int(sh), axis=0), Fa, Fy) for sh in shifts])
    r = 0
    for j in range(len(sv)):
        if sv[j] > np.quantile(null[:, j], q):
            r += 1
        else:
            break
    return r, sv[:6].tolist()


def rrr_predict_err(Htr, Fatr, Fytr, Hte, Fate, Fyte, r):
    """Reduced-rank regression of future y on [history, future actions] with history block rank r."""
    X1 = np.hstack([np.ones((len(Fatr), 1)), Fatr])
    def res(M, X): return M - X @ np.linalg.lstsq(X, M, rcond=None)[0]
    Hr, Yr = res(Htr, X1), res(Fytr, X1)
    Bh = np.linalg.lstsq(Hr, Yr, rcond=None)[0]
    if r < Bh.shape[1]:
        U, s, Vt = np.linalg.svd(Hr @ Bh, full_matrices=False)
        Bh = np.linalg.lstsq(Hr, U[:, :r] * s[:r] @ Vt[:r], rcond=None)[0] if r > 0 else 0 * Bh
    Ba = np.linalg.lstsq(X1, Fytr - Htr @ Bh, rcond=None)[0]
    X1te = np.hstack([np.ones((len(Fate), 1)), Fate])
    pred = Hte @ Bh + X1te @ Ba
    return float(((pred - Fyte) ** 2).mean() / Fyte.var())


def run(seeds, ns):
    out = {}
    for kind, ks in [("linear", [1, 2, 3, 4]), ("noise", [0]), ("delay", [3])]:
        for k in ks:
            for n in ns:
                ranks, e_ch, e_true, e_full = [], [], [], []
                for s in seeds:
                    rng = np.random.default_rng(s + 1000 * k)
                    y, a = sim(kind, max(k, 1), n + 2000, rng)
                    Hh, Fa, Fy = design(y, a)
                    tr, te = slice(0, n), slice(n + L + H, None)
                    r, _ = choose_rank(Hh[tr], Fa[tr], Fy[tr], rng)
                    ranks.append(r)
                    args = (Hh[tr], Fa[tr], Fy[tr], Hh[te], Fa[te], Fy[te])
                    e_ch.append(rrr_predict_err(*args, r)); e_true.append(rrr_predict_err(*args, k))
                    e_full.append(rrr_predict_err(*args, Fy.shape[1]))
                key = f"{kind}_k{k}_n{n}"
                g = lambda v: float(np.exp(np.mean(np.log(v))))
                out[key] = {"true_rank": k, "chosen": ranks, "exact": sum(r == k for r in ranks),
                            "over": sum(r > k for r in ranks), "under": sum(r < k for r in ranks),
                            "nmse_chosen": g(e_ch), "nmse_truerank": g(e_true), "nmse_fullrank": g(e_full)}
                o = out[key]
                print(key, o["exact"], o["over"], o["under"], round(o["nmse_chosen"], 4), round(o["nmse_truerank"], 4), round(o["nmse_fullrank"], 4))
    return out


if __name__ == "__main__":
    t0 = time.time()
    res = run(list(range(970401, 970421)), [300, 1200])
    print("sha", save("V4_HANKEL_GROWTH_RESULTS.json", {"script": "v4_hankel_growth.py", "L": L, "H": H,
                                                        "results": res, "elapsed_s": time.time() - t0}))
