"""R011 runner-side helpers (NOT Core): code hashes, geo-mean, the strong direct learner, statistics."""
import os, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)


def code_hash(files):
    h = hashlib.sha256()
    for f in files:
        h.update(open(os.path.join(CODE, f), "rb").read())
    return h.hexdigest()[:16]


def geo(v):
    v = np.asarray(list(v), float)
    return float(np.exp(np.mean(np.log(np.maximum(v, 1e-12)))))


DIRECT_F = [("lag", k) for k in range(24)] + [("exp", p) for p in (0.7, 0.85, 0.93, 0.97)]


def direct_big(O, A, Ot, At, m, targets, lams=(1e-4, 1e-3, 1e-2, 1e-1, 1.0)):
    """ridge on a large HUMAN lift (lags 0-23 + exp on channels / actions; all SEL columns for (channel | one) x
    (action | start)); lambda (relative to n) by 2-fold episode cross-validation. Returns NMSE per target and info."""
    from rkl1.expr1 import Library, episode_ev
    lib = Library(); ev, evt = episode_ev(O, A, m, lib), episode_ev(Ot, At, m, lib)
    d = O.shape[2]
    ch = [("ch", i) for i in range(d)]; acts = [("act", b) for b in range(m)]
    descs = [("L", s, tuple(DIRECT_F)) for s in ch + acts] + [("S", x, g) for x in ch + [("one",)] for g in acts + [("start",)]]
    Xtr = np.concatenate([ev.block(q) for q in descs], 1); Xte = np.concatenate([evt.block(q) for q in descs], 1)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    E, T = A.shape; ep = np.arange(E * T) // T; f0, f1 = ep % 2 == 0, ep % 2 == 1
    out, info = {}, {"n_cols": int(Xtr.shape[1]), "lam": {}}
    G = Xtr.T @ Xtr; n = Xtr.shape[0]
    G0, G1 = Xtr[f0].T @ Xtr[f0], Xtr[f1].T @ Xtr[f1]
    for j in targets:
        y = ev.ro(ev.Y[:, :, j]); yte = evt.ro(evt.Y[:, :, j]); ym = y.mean()
        best = None
        for lam in lams:
            err = 0.0
            for Gt, tr, te in ((G0, f0, f1), (G1, f1, f0)):
                w = np.linalg.solve(Gt + lam * tr.sum() * np.eye(G.shape[0]), Xtr[tr].T @ (y[tr] - y[tr].mean()))
                err += float(((y[te] - y[tr].mean() - Xtr[te] @ w) ** 2).sum())
            if best is None or err < best[0]:
                best = (err, lam)
        w = np.linalg.solve(G + best[1] * n * np.eye(G.shape[0]), Xtr.T @ (y - ym))
        p = ym + Xte @ w
        out[j] = float(((p - yte) ** 2).mean() / yte.var()); info["lam"][str(j)] = best[1]
    return out, info


def tci(x):
    """mean and 95% t-interval of x."""
    from scipy import stats
    x = np.asarray(x, float); n = len(x)
    if n < 2:
        return float(x.mean()), float("nan"), float("nan")
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def verdict(logr, margin=np.log(1.10)):
    """per-unit log ratios (arm / reference): SUPPORT (upper < 0), NONINFERIOR (upper < log margin),
    INFERIOR (lower > log margin ... or > 0), SUPERIOR_SMALL (mean < 0, upper < log margin), UNRESOLVED."""
    m, lo, hi = tci(logr)
    if hi < 0:
        lab = "SUPPORT"
    elif lo > 0:
        lab = "INFERIOR"
    elif m < 0 and hi < margin:
        lab = "SUPERIOR_SMALL"
    elif hi < margin:
        lab = "NONINFERIOR"
    else:
        lab = "UNRESOLVED"
    return dict(ratio=float(np.exp(m)), lo=float(np.exp(lo)), hi=float(np.exp(hi)), n=len(logr),
                wins=int(np.sum(np.asarray(logr) < 0)), label=lab)
