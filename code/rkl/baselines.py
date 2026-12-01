"""Strong direct-learning baseline (closed form, no structure): one ridge regression per target on the SAME lift the
latent mechanism uses (raw sources = channels, actions, channel products; filter bank BANK), ungated and gated by every
channel (selective readout), i.e. the union of everything a single raw-lift latent can express, learned jointly.
lambda chosen by 2-fold episode cross-validation (dual / kernel form). Provenance: EXTERNAL_RESEARCH_AGENT baseline."""
import itertools
import numpy as np
from .expr import BANK


def lift_matrix(ev, d, m, gated=True):
    ch = [("ch", i) for i in range(d)]
    src = ch + [("act", b) for b in range(m)] + [("prod", s, t) for s, t in itertools.combinations_with_replacement(ch, 2)]
    blocks = [ev.filtered(s).reshape(len(BANK), -1).T for s in src]
    X = np.concatenate(blocks, 1)
    if gated:
        X = np.concatenate([X] + [X * ev.col(c)[:, None] for c in ch], 1)
    return X


def _dual_fit(K, y, lam):
    e, V = K
    return V @ ((V.T @ y) / (e + lam))


def direct_ridge(ev_tr, ev_te, d, m, targets, lams=(0.1, 1.0, 10.0, 100.0, 1000.0, 1e4), gated=True):
    Xtr = lift_matrix(ev_tr, d, m, gated); Xte = lift_matrix(ev_te, d, m, gated)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    n = Xtr.shape[0]; T = ev_tr.T
    ep = np.arange(n) // T; folds = [np.where(ep % 2 == 0)[0], np.where(ep % 2 == 1)[0]]
    eig = []
    for f in (0, 1):
        tr = folds[f]; Kt = Xtr[tr] @ Xtr[tr].T
        e, V = np.linalg.eigh(Kt); eig.append((np.maximum(e, 0), V))
    Kfull = np.linalg.eigh(Xtr @ Xtr.T); Kfull = (np.maximum(Kfull[0], 0), Kfull[1])
    out, chosen = {}, {}
    for j in targets:
        y = ev_tr.O[:, 1:ev_tr.T + 1, j].reshape(-1); yte = ev_te.O[:, 1:ev_te.T + 1, j].reshape(-1)
        best = None
        for lam in lams:
            err = 0.0
            for f in (0, 1):
                tr, te = folds[f], folds[1 - f]
                ym = y[tr].mean(); a = _dual_fit(eig[f], y[tr] - ym, lam)
                p = Xtr[te] @ (Xtr[tr].T @ a) + ym
                err += float(((p - y[te]) ** 2).sum())
            if best is None or err < best[0]:
                best = (err, lam)
        ym = y.mean(); a = _dual_fit(Kfull, y - ym, best[1])
        p = Xte @ (Xtr.T @ a) + ym
        out[j] = float(((p - yte) ** 2).mean() / yte.var()); chosen[j] = best[1]
    return out, dict(n_features=int(Xtr.shape[1]), lam=chosen)
