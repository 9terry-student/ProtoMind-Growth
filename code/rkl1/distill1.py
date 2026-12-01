"""Latent -> explicit knowledge for RKL-1 (CORE).

LTI blocks (source s, lift filters F, weights w): learned impulse response kappa = sum_f w_f h_f (h_f includes the
library kernels and their compositions, so kappa can reach lags / poles the base bank cannot). Candidates:
  reuse    the single lift filter that best matches kappa (a base filter -> primitive / lag operator, a library kernel
           or a composition -> that kernel)                       description: library prior of the referenced operator
  rational minimum-description rational kernel  sum_{d in D} b_d z^-d / (1 - a1 z^-1 - a2 z^-2), |D| <= 2 taps < LMAX,
           q <= 2 poles (equation-error fit, poles refined in data space)  description: R010 complexity(cls) -> NEW operator
SEL blocks (source s, gate g, weights over SEL_COLS): the two dominant (p_off, p_on, w) columns, poles refined in data
space -> a selective operator (new, or reuse of a library selective operator within 0.03).
All candidates are scored by the same forward-validated code gain (preq.col_gains) as every other move.
HUMAN_SPECIFIED_PRIOR: rational and selective families, tap / order limits."""
import itertools
import numpy as np
from scipy.signal import lfilter
from scipy.optimize import minimize
from .expr1 import impulse, SEL_COLS, BANK0

LMAX, H, FITJ = 40, 160, 64


def _impulse_a(a, H=H):
    d = np.zeros(H); d[0] = 1.0
    return lfilter([1.0], np.r_[1.0, -np.asarray(a, float)] if len(a) else [1.0], d)


def _stable(a):
    if len(a) == 0:
        return True
    return bool(np.all(np.abs(np.roots(np.r_[1.0, -np.asarray(a, float)])) <= 1.0 + 1e-9))


def fit_class(kappa, q, D):
    a = ()
    if q > 0:
        J = [j for j in range(q, FITJ) if j not in D and j - 1 not in D]
        X = np.array([[kappa[j - i] for i in range(1, q + 1)] for j in J]); yv = kappa[J]
        if len(J) < q or np.allclose(X, 0):
            return None
        a = tuple(np.linalg.lstsq(X, yv, rcond=None)[0])
        if not _stable(a):
            return None
    g = _impulse_a(a)
    cols = np.stack([np.r_[np.zeros(d), g[:H - d]] for d in D], 1)
    b, *_ = np.linalg.lstsq(cols, kappa, rcond=None)
    return dict(zip(D, b)), a, float(((kappa - cols @ b) ** 2).sum())


def class_best(kappa):
    out = {}
    ord_ = np.argsort(-np.abs(kappa[:LMAX]))[:8]                  # candidate tap positions: the 8 largest |kappa_d|
    taps1 = [(int(d),) for d in range(LMAX)]
    taps2 = sorted({tuple(sorted((int(i), int(j)))) for i in ord_ for j in range(LMAX) if i != j})
    for q in (0, 1, 2):
        for nd, sets in ((1, taps1), (2, taps2)):
            best = None
            for D in sets:
                r = fit_class(kappa, q, D)
                if r is not None and (best is None or r[2] < best[2]):
                    best = r
            if best is not None:
                out[(q, nd)] = best
    return out


def complexity(cls, n):
    q, nd = cls
    if q == 0 and nd == 1:
        return np.log(LMAX)
    return 0.5 * np.log(n) * (q + nd - 1) + nd * np.log(LMAX)


def filter_expr(lib, f, s, origin):
    """expression applying lift filter f to source s; returns (expr, kind, referenced op id or None)."""
    if f[0] == "lag":
        if f[1] == 0:
            return s, "identity", None
        kid = lib.add_kern({f[1]: 1.0}, (), origin=origin); return ("kern", kid, s), "lag_operator", kid
    if f[0] == "exp":
        return ("leak", f[1], s), "primitive_leak", None
    kid = f[1]
    return ("kern", kid, s), ("library_kernel" if lib.kern[kid].get("status") == "admitted" else "composed_kernel"), kid


def lti_candidates(lib, desc, W, gate, n, origin):
    s, F = desc[1], desc[2]
    Hm = np.stack([impulse(f, lib, H) for f in F])
    kappa = W @ Hm
    if np.abs(kappa).max() < 1e-12:
        return [], kappa
    out = []
    # reuse: best single lift filter
    nrm = (Hm ** 2).sum(1) + 1e-300
    c = Hm @ kappa / nrm; rel = ((kappa[None] - c[:, None] * Hm) ** 2).sum(1) / (kappa ** 2).sum()
    i = int(np.argmin(rel))
    e, kind, kid = filter_expr(lib, F[i], s, origin)
    out.append(dict(expr=e, kind="reuse_" + kind, ref=kid, rel_sse=float(rel[i]), cls=None, filt=repr(F[i])))
    # rational fit -> new operator (or primitive)
    for cls, (b, a, sse) in class_best(kappa).items():
        Dk = sorted(b)
        if len(a) == 0 and Dk == [0]:
            continue
        if len(a) == 1 and Dk == [0]:
            out.append(dict(expr=("leak", float(np.clip(a[0], 0.0, 1.0)), s), kind="primitive_leak", ref=None, rel_sse=sse / (kappa ** 2).sum(),
                            cls=cls, a=a, b=b, refine=True))
            continue
        bmax = max(b.values(), key=abs)
        if abs(bmax) < 1e-12:
            continue
        out.append(dict(expr=None, kind="new_operator", ref=None, rel_sse=sse / (kappa ** 2).sum(), cls=cls, a=a,
                        b={d: v / bmax for d, v in b.items()}, refine=len(a) > 0, src=s))
    return out, kappa


def gate_wrap(e, gate):
    return e if gate is None else ("prod", e, gate)


def realise(lib, cand, a, origin):
    """expression for a rational candidate with poles a."""
    if cand["kind"] == "primitive_leak":
        return ("leak", float(np.clip(a[0], 0.0, 1.0)), cand["expr"][2])
    kid = lib.add_kern(cand["b"], a, origin=origin)
    return ("kern", kid, cand["src"])


def refine_poles(score, a0):
    """Nelder-Mead on the poles (data-space score, stability enforced)."""
    a0 = tuple(a0)
    if not a0:
        return a0
    f = lambda v: -score(tuple(v)) if _stable(v) else 1e18
    res = minimize(f, np.asarray(a0, float), method="Nelder-Mead", options=dict(maxfev=25 * len(a0), xatol=1e-3, fatol=1e-3))
    return tuple(float(x) for x in res.x) if -res.fun > score(a0) else a0


def sel_candidates(ev, desc, W):
    """dominant selective columns of a SEL block."""
    Xf = ev.block(desc); sd = Xf.std(0) + 1e-12
    contrib = np.abs(W) * sd
    out = []
    for j in np.argsort(-contrib)[:2]:
        po, pn, w = SEL_COLS[j]
        out.append(dict(p_off=po, p_on=pn, w=w, share=float(contrib[j] / contrib.sum())))
    return out


def basis_lineage(ev, lat, lib):
    """share of the latent's contribution carried by knowledge-generated basis elements (library kernels / compositions,
    knowledge-derived gates or sources) vs base elements (BANK0, raw channels / actions / boundary)."""
    tot = 0.0; know = 0.0; parts = []
    for desc, W in zip(lat["descs"], lat["W"]):
        X = ev.block(desc); c = np.abs(W) * (X.std(0) + 1e-12)
        if desc[0] == "L":
            kf = np.array([f[0] == "kern" for f in desc[2]], float)
            k_src = _is_knowledge(desc[1])
            kn = float(c.sum()) if k_src else float((c * kf).sum())
        else:
            kn = float(c.sum()) if (_is_knowledge(desc[1]) or _is_knowledge(desc[2])) else 0.0
        tot += float(c.sum()); know += kn
        parts.append(dict(desc=repr(desc[:2]) if desc[0] == "L" else repr(desc), share_knowledge=kn / (float(c.sum()) + 1e-300)))
    return dict(share_knowledge=know / (tot + 1e-300), parts=parts)


def _is_knowledge(e):
    return e[0] not in ("ch", "act", "one", "start", "evt") or (e[0] == "evt" and _is_knowledge(e[1]))


def base_reachable(kappa_new, n_base=BANK0):
    """relative residual of the best fit of an impulse response by the BASE lift (BANK0) only (> 0.1: beyond base)."""
    from .expr1 import Library
    lib0 = Library()
    Hm = np.stack([impulse(f, lib0, H) for f in n_base])
    w, *_ = np.linalg.lstsq(Hm.T, kappa_new, rcond=None)
    return float(((kappa_new - Hm.T @ w) ** 2).sum() / ((kappa_new ** 2).sum() + 1e-300))
