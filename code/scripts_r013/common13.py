"""R013 runner-side helpers (NOT Core): code hashes, geo-mean, the wide fixed direct learner, statistics."""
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


def direct_wide(O, A, Ot, At, m, targets, L=48):
    """the wide fixed model (EXTERNAL baseline, no structure learning): FIR taps 0..L-1 of EVERY channel and action jointly
    (+ intercept and own channel), standardised per source; generic prior iso or block-diagonal TC(b) and its scale chosen
    by evidence (rkl2.kse formulas). Same span as RKL-2 for LTI targets; cannot represent a latch."""
    from rkl2 import kse as KS
    from rkl2.core2 import Ev, Library
    lib = Library(); ev, et = Ev(O, A, m, lib, use_fwd=False), Ev(Ot, At, m, lib, use_fwd=False)
    srcs = [("ch", i) for i in range(ev.d)] + [("act", b) for b in range(m)]
    sd = [ev.fir(s, L)[:, 0].std() + 1e-12 for s in srcs]
    Phi = np.concatenate([ev.fir(s, L) / v for s, v in zip(srcs, sd)], 1); Pt = np.concatenate([et.fir(s, L) / v for s, v in zip(srcs, sd)], 1)
    out, info = {}, {}
    for j in targets:
        y = ev.Y[:, :, j].reshape(-1); yt = et.Y[:, :, j].reshape(-1)
        D = np.c_[np.ones(len(y)), ev.col(("ch", j))]; Dt = np.c_[np.ones(len(yt)), et.col(("ch", j))]
        st = (Phi.T @ Phi, Phi.T @ D, D.T @ D, Phi.T @ y, D.T @ y, float(y @ y), len(y))
        S, q, r2, mm, DDi = KS.residualise(st); best = None
        for gen in KS.GEN_ALL:
            if gen is None:
                R = None; S_, q_ = S, q
            else:
                Rb = KS.tc_factor(L, gen)[0]; R = np.kron(np.eye(len(srcs)), Rb); S_ = R.T @ S @ R; q_ = R.T @ q
            lam, Q = np.linalg.eigh(S_); lam = np.maximum(lam, 0); Qq = Q.T @ q_
            for t0 in KS.TAU0:
                d = 1 / (1 + t0 * lam); y0 = max(r2 - t0 * float((d * Qq ** 2).sum()), 1e-12 * r2)
                lev = -(mm / 2) * np.log(y0 / mm) - 0.5 * float(np.log1p(t0 * lam).sum())
                if best is None or lev > best[0]:
                    v = t0 * (Q @ (d * Qq)); best = (lev, gen, t0, v if R is None else R @ v)
        w = best[3]; beta = DDi @ (st[4] - st[1].T @ w)
        p = Dt @ beta + Pt @ w
        out[j] = float(((p - yt) ** 2).mean() / yt.var()); info[str(j)] = dict(gen=best[1], tau0=best[2])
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
