"""Residual-predictive latent growth (CORE). Closed form: group screening + ridge; no gradient.
A latent channel answers: what in my history predicts what my current knowledge cannot?
    r_j = y_j - P_D y_j                      (residual of target j given the current design D: base + structures)
    z   = sum_{s in S_K} (h * s) . w_s       (K sources, filter bank h, ridge weights)    -- ungated latent
    term = g . z                             (g = 1, a channel or an action indicator: selective readout)
Sources S: channels, actions, channel products  [raw lift]   (+ knowledge items and item x channel products [kc lift]).
Admission is decided on held-out episodes (2-fold cross-fitting, selection redone inside each fold):
    G_cf = (n/2) log(RSS_oof(D) / RSS_oof(D + term))  -  log|gates|  -  K log|S|
so the latent pays for its own selection, and its weights are paid by out-of-fold prediction (no in-sample fit credit)."""
import numpy as np
from .expr import BANK

B = len(BANK)


def _ridge(X, y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


def _lstsq(D, y):
    c, *_ = np.linalg.lstsq(D, y, rcond=None)
    return c


def _select_fit(blocks, gv, r, idx, K, lam_frac):
    """screen sources by single-block ridge score on residual r (rows idx), pick top K, joint ridge.
    returns (top indices, raw weights (K, B), scores)."""
    n = len(idx); lam = lam_frac * n
    g = gv[idx]
    scores = np.empty(len(blocks))
    stats = []
    for i, Bk in enumerate(blocks):
        X = g[:, None] * Bk[idx]
        mu = X.mean(0); sd = X.std(0) + 1e-9
        Xs = (X - mu) / sd
        xr = Xs.T @ r
        scores[i] = xr @ np.linalg.solve(Xs.T @ Xs + lam * np.eye(B), xr)
        stats.append((mu, sd))
    top = np.argsort(-scores)[:K]
    Xs = np.concatenate([(g[:, None] * blocks[i][idx] - stats[i][0]) / stats[i][1] for i in top], 1)
    w = _ridge(Xs, r - r.mean(), lam)
    W = np.stack([w[k * B:(k + 1) * B] / stats[i][1] for k, i in enumerate(top)])    # raw-scale weights
    return top, W, scores


def latent_values(blocks, top, W, gv):
    """gated latent term (n,) and ungated latent (n,) on all rows."""
    z = sum(blocks[i] @ W[k] for k, i in enumerate(top))
    return gv * z, z


def grow(ev, y, design, sources, gates, K=4, lam_frac=0.01, check=None):
    """best latent proposal for target y given design columns (list of (n,) arrays). Rows = all positions (E*T)."""
    n = len(y); T = ev.T
    ep = np.arange(n) // T
    folds = [np.where(ep % 2 == 0)[0], np.where(ep % 2 == 1)[0]]
    D = np.stack(design, 1)
    blocks = [ev.filtered(s).reshape(B, -1).T for s in sources]        # (n, B) each
    best = None
    cost = np.log(len(gates)) + K * np.log(max(len(sources), 2))
    for g in gates:
        if check:
            check()
        gv = np.ones(n) if g is None else ev.col(g)
        rss_b = rss_n = 0.0
        for f in (0, 1):
            tr, te = folds[f], folds[1 - f]
            c = _lstsq(D[tr], y[tr]); r = y[tr] - D[tr] @ c
            top, W, _ = _select_fit(blocks, gv, r, tr, K, lam_frac)
            term, _ = latent_values(blocks, top, W, gv)
            rss_b += float(((y[te] - D[te] @ c) ** 2).sum())
            D2 = np.c_[D, term]
            c2 = _lstsq(D2[tr], y[tr])
            rss_n += float(((y[te] - D2[te] @ c2) ** 2).sum())
        G = 0.5 * n * np.log(rss_b / max(rss_n, 1e-300)) - cost
        if best is None or G > best["G_cf"]:
            best = dict(gate=g, G_cf=float(G), rss_b=rss_b, rss_n=rss_n)
    g = best["gate"]; gv = np.ones(n) if g is None else ev.col(g)
    c = _lstsq(D, y); r = y - D @ c
    top, W, scores = _select_fit(blocks, gv, r, np.arange(n), K, lam_frac)
    best.update(sources=[sources[i] for i in top], W=W, cost=float(cost), n_sources=len(sources), n_gates=len(gates),
                screen_top=[float(scores[i]) for i in top])
    return best
