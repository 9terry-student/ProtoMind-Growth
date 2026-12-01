"""Latent -> explicit knowledge (CORE). Rational-kernel distillation.
For each latent source s with learned impulse response  kappa_s = sum_f W[s, f] h_f  (h_f: lift filter responses),
find the minimum-description rational filter  K(z) = sum_{d in D} b_d z^-d / (1 - a1 z^-1 - a2 z^-2),
|D| <= 2 numerator taps (positions < LMAX), denominator order q <= 2 (equation-error fit of a on j not in D,
output-error least squares for b). The best member of each (q, |D|) class is refined in DATA space (Nelder-Mead on a,
maximising the code-length gain of gate * K(s) on the target) and becomes a candidate expression.
Class (q=0, D={0}) is the source itself; (q=1, D={0}) is the primitive leak(a1) -> no new operator. Any other class is a
NEW operator (kern) when admitted: CORE_GENERATED, it can then be applied to every source in the grammar.
Human-specified prior here: the rational-filter family and the tap/order limits (compression vocabulary)."""
import itertools
import numpy as np
from scipy.signal import lfilter
from scipy.optimize import minimize
from .expr import bank_impulse

LMAX, H, FITJ = 12, 48, 16


def kernels(W_s):
    return W_s @ bank_impulse(H)


def _impulse(a, H=H):
    d = np.zeros(H); d[0] = 1.0
    return lfilter([1.0], np.r_[1.0, -np.asarray(a, float)] if len(a) else [1.0], d)


def _stable(a):
    if len(a) == 0:
        return True
    r = np.roots(np.r_[1.0, -np.asarray(a, float)])
    return bool(np.all(np.abs(r) <= 1.0 + 1e-9))


def fit_class(kappa, q, D):
    """(b dict, a tuple, sse) for numerator taps D and denominator order q."""
    a = ()
    if q > 0:
        J = [j for j in range(q, FITJ) if j not in D]
        X = np.array([[kappa[j - i] for i in range(1, q + 1)] for j in J]); yv = kappa[J]
        if len(J) < q or np.allclose(X, 0):
            return None
        a = tuple(np.linalg.lstsq(X, yv, rcond=None)[0])
        if not _stable(a):
            return None
    g = _impulse(a)
    cols = np.stack([np.r_[np.zeros(d), g[:H - d]] for d in D], 1)
    b, *_ = np.linalg.lstsq(cols, kappa, rcond=None)
    sse = float(((kappa - cols @ b) ** 2).sum())
    return dict(zip(D, b)), a, sse


def class_best(kappa):
    """best (b, a, sse) per class (q, |D|)."""
    out = {}
    tapsets = {1: [(d,) for d in range(LMAX)], 2: list(itertools.combinations(range(LMAX), 2))}
    for q in (0, 1, 2):
        for nd, sets in tapsets.items():
            best = None
            for D in sets:
                r = fit_class(kappa, q, D)
                if r is not None and (best is None or r[2] < best[2]):
                    best = r
            if best is not None:
                out[(q, nd)] = best
    return out


def as_expr(reg, s, b, a, origin):
    """expression for kernel (b, a) on source s; primitive forms map to primitive nodes (no new operator)."""
    D = sorted(b)
    if len(a) == 0 and D == [0]:
        return s, "identity"
    if len(a) == 1 and D == [0]:
        return ("leak", float(np.clip(a[0], 0.0, 1.0)), s), "primitive_leak"
    bmax = max(b.values(), key=abs)
    kid = reg.add_kern({d: v / bmax for d, v in b.items()}, a, origin=origin)
    return ("kern", kid, s), "created_operator"


def complexity(cls, n):
    """description length of a kernel class beyond the source itself: q pole coefficients and |D|-1 relative numerator
    coefficients at 1/2 log n each, |D| tap positions at log LMAX each; identity (q=0, D={0}) is free."""
    q, nd = cls
    if q == 0 and nd == 1:
        return np.log(LMAX)            # one tap position (lag 0 for identity is re-checked by as_expr)
    return 0.5 * np.log(n) * (q + nd - 1) + nd * np.log(LMAX)


def distill(ev, reg, tg_gain, lat, origin, refine=True):
    """candidate expressions distilled from latent proposal `lat` (sources, W, gate).
    tg_gain(col) -> code-length gain of adding column col to the target design.
    returns list of dict(expr, kind, gain, cls)."""
    out = []
    g = lat["gate"]; n = ev.E * ev.T
    for s, W_s in zip(lat["sources"], lat["W"]):
        kappa = kernels(W_s)
        if np.abs(kappa).max() < 1e-12:
            continue
        for cls, (b, a, sse) in class_best(kappa).items():
            def build(a_, b=b):
                e, kind = as_expr(reg, s, b, a_, origin)
                return (e if g is None else ("prod", e, g)), kind

            def score(a_):
                if not _stable(a_):
                    return -1e18
                e, _ = build(tuple(a_))
                return tg_gain(ev.col(e))
            a_best = tuple(a)
            if refine and len(a) > 0:
                res = minimize(lambda v: -score(tuple(v)), np.asarray(a, float), method="Nelder-Mead",
                               options=dict(maxfev=30 * len(a), xatol=1e-3, fatol=1e-3))
                if -res.fun > score(a_best):
                    a_best = tuple(float(x) for x in res.x)
            e, kind = build(a_best)
            g_raw = float(tg_gain(ev.col(e)))
            out.append(dict(expr=e, kind=kind, gain=g_raw - complexity(cls, n), gain_raw=g_raw, cls=cls, source=s,
                            kernel_rel_sse=float(sse / (kappa ** 2).sum())))
    return out
