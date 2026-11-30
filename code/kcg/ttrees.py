"""Temporal expression trees (R8-E5, R008 §9): functions of a whole observation sequence, evaluated on every row and
read out at the last row. Core-side module (no evaluator import).

R007 operations (per step):  ("x", i)  ("prod", a, b)  ("mem", l, a) EMA  ("gate", a, j) = x_j * sigmoid(4 a)
R008 temporal operations:
  ("sum", a)       integrator  s_t = s_{t-1} + a_t                          (pole 1: what OMEGA integrator needs)
  ("first", a)     a at the first row of the sequence, held                (absolute time anchor)
  ("lag", k, a)    a_{t-k} (0 before the start)                             (delay / time shift)
  ("win", L, a)    sum of a over the last L rows                            (time-interval aggregation)
  ("rmax", a)      running maximum of |a| with its sign                     (extreme event memory)
These are generic temporal functionals (HUMAN_SPECIFIED_PRIOR); which ones, on which channels and in which
composition is selected by the Core (CORE_GENERATED). Any temporal tree can be a parent of a deeper one (knowledge
generator), e.g. ("sum", ("prod", ("x", 4), ("first", ("x", 0)))).
Representations:  r7 = R007 ops with POLES_T, last-row readout;  temporal = r7 ops + wide poles + temporal ops."""
import numpy as np

POLES_R7 = (0.78, 0.91, 0.97)
POLES_WIDE = (0.45, 0.78, 0.91, 0.97, 0.993)
LAGS = (1, 2, 4, 8)
WINS = (8, 32)


def sig(e):
    t = e[0]
    if t == "x":
        return f"x{e[1]}"
    if t == "prod":
        a, b = sorted((sig(e[1]), sig(e[2])))
        return f"prod({a},{b})"
    if t == "mem":
        return f"mem{e[1]}({sig(e[2])})"
    if t == "gate":
        return f"gate({sig(e[1])},{e[2]})"
    if t in ("lag", "win"):
        return f"{t}{e[1]}({sig(e[2])})"
    return f"{t}({sig(e[1])})"


def depth(e):
    t = e[0]
    if t == "x":
        return 0
    if t == "prod":
        return 1 + max(depth(e[1]), depth(e[2]))
    if t in ("mem", "lag", "win"):
        return 1 + depth(e[2])
    return 1 + depth(e[1])


def value(e, X, mask):
    """X: (B, T, d) padded at the START (left), mask (B, T) True on real rows. Returns (B, T) series."""
    t = e[0]
    if t == "x":
        return X[:, :, e[1]] * mask
    if t == "prod":
        return value(e[1], X, mask) * value(e[2], X, mask)
    if t == "gate":
        return X[:, :, e[2]] * (1 / (1 + np.exp(np.clip(-4 * value(e[1], X, mask), -50, 50)))) * mask
    if t == "mem":
        a = value(e[2], X, mask); out = np.zeros_like(a); m = np.zeros(a.shape[0]); l = e[1]
        for k in range(a.shape[1]):
            m = np.where(mask[:, k], l * m + (1 - l) * a[:, k], m); out[:, k] = m
        return out
    if t == "sum":
        return np.cumsum(value(e[1], X, mask), 1)
    if t == "first":
        a = value(e[1], X, mask); i0 = mask.argmax(1)
        return a[np.arange(len(a)), i0][:, None] * mask
    if t == "lag":
        a = value(e[2], X, mask); k = e[1]; out = np.zeros_like(a); out[:, k:] = a[:, :-k]
        return out * mask
    if t == "win":
        a = value(e[2], X, mask); c = np.cumsum(a, 1); L = e[1]; out = c.copy(); out[:, L:] = c[:, L:] - c[:, :-L]
        return out
    if t == "rmax":
        a = value(e[1], X, mask); out = np.zeros_like(a); cur = np.zeros(a.shape[0])
        for k in range(a.shape[1]):
            cur = np.where(np.abs(a[:, k]) > np.abs(cur), a[:, k], cur); out[:, k] = cur
        return out
    raise ValueError(t)


def pad(rows, mu, sd):
    T = max(len(r) for r in rows); d = rows[0].shape[1]
    X = np.zeros((len(rows), T, d)); M = np.zeros((len(rows), T), bool)
    for i, r in enumerate(rows):
        X[i, T - len(r):] = (np.asarray(r, float) - mu) / sd; M[i, T - len(r):] = True
    return X, M


def last_values(trees, X, M):
    return np.stack([value(e, X, M)[:, -1] for e in trees], 1) if trees else np.zeros((len(X), 0))


def unary(d, rep):
    out = []
    poles = POLES_WIDE if rep == "temporal" else POLES_R7
    return poles, out


def grow(e, d, rep, partners):
    """One operation on e."""
    poles = POLES_WIDE if rep == "temporal" else POLES_R7
    out = [("mem", l, e) for l in poles] + [("prod", e, p) for p in partners] + [("gate", e, j) for j in range(d)]
    if rep == "temporal":
        out += [("sum", e), ("first", e), ("rmax", e)] + [("lag", k, e) for k in LAGS] + [("win", L, e) for L in WINS]
    return out


def level1(d, rep):
    L = [("x", i) for i in range(d)]; out = []
    for e in L:
        out += grow(e, d, rep, [p for p in L if sig(p) >= sig(e)])
    seen, res = set(), []
    for e in out:
        s = sig(e)
        if s not in seen:
            seen.add(s); res.append(e)
    return res


def enum_iter(d, rep, max_depth=3):
    L = [("x", i) for i in range(d)]; lev = level1(d, rep); seen = set()
    for e in lev:
        seen.add(sig(e)); yield e
    k = 1
    while k < max_depth:
        nxt = []
        for e in lev:
            for c in grow(e, d, rep, L):
                s = sig(c)
                if s not in seen and depth(c) <= max_depth:
                    seen.add(s); nxt.append(c); yield c
        lev, k = nxt, k + 1


def knowledge_cands(chosen, d, rep, max_depth=3):
    """Depth-1 trees + one operation on each chosen (admitted) tree, partners = leaves and other chosen trees."""
    L = [("x", i) for i in range(d)]; out = list(level1(d, rep))
    for e in reversed(chosen):
        if depth(e) < max_depth:
            out = [c for c in grow(e, d, rep, L + list(chosen))] + out
    return out
