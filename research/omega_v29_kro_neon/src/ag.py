"""Minimal reverse-mode autodiff for the KRO NumPy port of the v2.6-v2.8 CRG learner.

PyTorch could not be installed in the v2.9 execution environment (package egress blocked), so the
CRG learner is re-implemented on NumPy float64 with explicit vector-Jacobian products. Semantics
follow torch: Linear y = x W^T + b, nn.GRU gate order (r, z, n), Adam(beta=(0.9,0.999), eps=1e-8),
clip_grad_norm_ with coefficient max_norm / (norm + 1e-6). verify_kro.py checks every op against
central finite differences.
"""
from __future__ import annotations

import numpy as np

DT = np.float64
_NOGRAD = [False]


class no_grad:
    def __enter__(self):
        self.prev = _NOGRAD[0]
        _NOGRAD[0] = True

    def __exit__(self, *a):
        _NOGRAD[0] = self.prev


def _unb(g, shape):
    """Sum a broadcast gradient back to `shape`."""
    if g.shape == shape:
        return g
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g


class V:
    __slots__ = ("data", "grad", "prev", "back", "req")

    def __init__(self, data, prev=(), back=None, req=False):
        self.data = np.asarray(data, dtype=DT)
        self.grad = None
        if _NOGRAD[0] and not req:
            prev, back = (), None
        self.prev = prev
        self.back = back
        self.req = req or any(p.req for p in prev)

    @property
    def shape(self):
        return self.data.shape

    # ---- arithmetic -------------------------------------------------------------------------
    def __add__(self, o):
        o = o if isinstance(o, V) else V(o)
        a, b = self, o

        def back(g):
            return (_unb(g, a.shape), _unb(g, b.shape))
        return V(a.data + b.data, (a, b), back)

    __radd__ = __add__

    def __neg__(self):
        return self * -1.0

    def __sub__(self, o):
        o = o if isinstance(o, V) else V(o)
        return self + (-o)

    def __rsub__(self, o):
        return V(o) - self

    def __mul__(self, o):
        o = o if isinstance(o, V) else V(o)
        a, b = self, o

        def back(g):
            return (_unb(g * b.data, a.shape), _unb(g * a.data, b.shape))
        return V(a.data * b.data, (a, b), back)

    __rmul__ = __mul__

    def __getitem__(self, idx):
        a = self

        def back(g):
            out = np.zeros_like(a.data)
            if _has_array(idx):
                np.add.at(out, idx, g)
            else:
                out[idx] += g
            return (out,)
        return V(a.data[idx], (a,), back)


def _has_array(idx):
    if isinstance(idx, tuple):
        return any(isinstance(i, np.ndarray) for i in idx)
    return isinstance(idx, np.ndarray)


def _assign(out, idx, g):
    out[idx] += g


def const(x):
    return x if isinstance(x, V) else V(x)


def param(x):
    return V(np.array(x, dtype=DT), req=True)


def detach(x):
    return V(x.data.copy())


def linear(x, W, b=None):
    """x (..., in) ; W (out, in); b (out,)"""
    xd = x.data
    y = xd @ W.data.T
    if b is not None:
        y = y + b.data

    def back(g):
        gx = g @ W.data
        g2 = g.reshape(-1, g.shape[-1])
        x2 = xd.reshape(-1, xd.shape[-1])
        gW = g2.T @ x2
        res = [gx, gW]
        if b is not None:
            res.append(g2.sum(axis=0))
        return tuple(res)
    prev = (x, W) if b is None else (x, W, b)
    return V(y, prev, back)


def _unary(x, f, df):
    y = f(x.data)

    def back(g):
        return (g * df(x.data, y),)
    return V(y, (x,), back)


def tanh(x):
    return _unary(x, np.tanh, lambda a, y: 1.0 - y * y)


def _sig(a):
    return 0.5 * (1.0 + np.tanh(0.5 * a))


def sigmoid(x):
    return _unary(x, _sig, lambda a, y: y * (1.0 - y))


def silu(x):
    def f(a):
        return a * _sig(a)

    def df(a, y):
        s = _sig(a)
        return s * (1.0 + a * (1.0 - s))
    return _unary(x, f, df)


def softplus(x):
    # torch softplus(beta=1, threshold=20)
    def f(a):
        return np.where(a > 20.0, a, np.log1p(np.exp(np.minimum(a, 20.0))))

    def df(a, y):
        return np.where(a > 20.0, 1.0, _sig(a))
    return _unary(x, f, df)


def exp(x):
    return _unary(x, np.exp, lambda a, y: y)


def log(x):
    return _unary(x, np.log, lambda a, y: 1.0 / a)


def relu(x):
    return _unary(x, lambda a: np.maximum(a, 0.0), lambda a, y: (a > 0).astype(DT))


def square(x):
    return _unary(x, np.square, lambda a, y: 2.0 * a)


def clamp(x, lo=None, hi=None):
    def f(a):
        return np.clip(a, lo, hi)

    def df(a, y):
        m = np.ones_like(a)
        if lo is not None:
            m = m * (a >= lo)
        if hi is not None:
            m = m * (a <= hi)
        return m
    return _unary(x, f, df)


def mean(x, axis=None, keepdims=False):
    y = x.data.mean(axis=axis, keepdims=keepdims)
    n = x.data.size / max(1, np.asarray(y).size)

    def back(g):
        gg = g if (keepdims or axis is None) else np.expand_dims(g, axis)
        return (np.broadcast_to(gg, x.shape) / n,)
    return V(y, (x,), back)


def vsum(x, axis=None, keepdims=False):
    y = x.data.sum(axis=axis, keepdims=keepdims)

    def back(g):
        gg = g if (keepdims or axis is None) else np.expand_dims(g, axis)
        return (np.broadcast_to(gg, x.shape).copy(),)
    return V(y, (x,), back)


def cat(xs, axis=-1):
    xs = [const(x) for x in xs]
    y = np.concatenate([x.data for x in xs], axis=axis)
    sizes = [x.shape[axis] for x in xs]

    def back(g):
        outs, s = [], 0
        for n in sizes:
            sl = [slice(None)] * g.ndim
            sl[axis] = slice(s, s + n)
            outs.append(g[tuple(sl)])
            s += n
        return tuple(outs)
    return V(y, tuple(xs), back)


def bce(p, y):
    """torch binary_cross_entropy (mean), p already clamped to (eps, 1-eps)."""
    yd = y.data if isinstance(y, V) else np.asarray(y, DT)
    pd = p.data
    out = -(yd * np.log(pd) + (1 - yd) * np.log(1 - pd)).mean()
    n = pd.size

    def back(g):
        return (g * (-(yd / pd) + (1 - yd) / (1 - pd)) / n,)
    return V(out, (p,), back)


def gru(X, W_ih, W_hh, b_ih, b_hh):
    """torch.nn.GRU(batch_first) single layer, h0 = 0. X is constant (B,T,I)."""
    B, T, _ = X.shape
    H = W_hh.shape[1]
    Wi, Wh, bi, bh = W_ih.data, W_hh.data, b_ih.data, b_hh.data
    gi_all = X @ Wi.T + bi  # (B,T,3H)
    h = np.zeros((B, H), DT)
    hs = np.zeros((B, T, H), DT)
    cache = []
    for t in range(T):
        gh = h @ Wh.T + bh
        gi = gi_all[:, t]
        r = _sig(gi[:, :H] + gh[:, :H])
        z = _sig(gi[:, H:2 * H] + gh[:, H:2 * H])
        hn = gh[:, 2 * H:]
        n = np.tanh(gi[:, 2 * H:] + r * hn)
        h_new = (1 - z) * n + z * h
        cache.append((h, r, z, n, hn))
        h = h_new
        hs[:, t] = h

    def back(G):
        gWi = np.zeros_like(Wi)
        gWh = np.zeros_like(Wh)
        gbi = np.zeros_like(bi)
        gbh = np.zeros_like(bh)
        dh = np.zeros((B, H), DT)
        for t in range(T - 1, -1, -1):
            dh = dh + G[:, t]
            hp, r, z, n, hn = cache[t]
            dn = dh * (1 - z)
            dz = dh * (hp - n)
            dhp = dh * z
            da_n = dn * (1 - n * n)
            dr = da_n * hn
            dhn = da_n * r
            da_r = dr * r * (1 - r)
            da_z = dz * z * (1 - z)
            dgi = np.concatenate([da_r, da_z, da_n], axis=1)
            dgh = np.concatenate([da_r, da_z, dhn], axis=1)
            gWi += dgi.T @ X[:, t]
            gbi += dgi.sum(0)
            gWh += dgh.T @ hp
            gbh += dgh.sum(0)
            dhp = dhp + dgh @ Wh
            dh = dhp
        return (gWi, gWh, gbi, gbh)
    return V(hs, (W_ih, W_hh, b_ih, b_hh), back)


def backward(loss):
    topo, seen = [], set()
    stack = [(loss, False)]
    while stack:
        node, done = stack.pop()
        if done:
            topo.append(node)
            continue
        if id(node) in seen or not node.req:
            continue
        seen.add(id(node))
        stack.append((node, True))
        for p in node.prev:
            if p.req and id(p) not in seen:
                stack.append((p, False))
    grads = {id(loss): np.ones_like(loss.data)}
    for node in reversed(topo):
        g = grads.pop(id(node), None)
        if g is None:
            continue
        if node.back is None:
            node.grad = g if node.grad is None else node.grad + g
            continue
        pg = node.back(g)
        for p, gp in zip(node.prev, pg):
            if not p.req:
                continue
            k = id(p)
            grads[k] = gp if k not in grads else grads[k] + gp


def clip_grad_norm(params, max_norm):
    gs = [p.grad for p in params if p.grad is not None]
    if not gs:
        return 0.0
    total = float(np.sqrt(sum(float((g * g).sum()) for g in gs)))
    coef = max_norm / (total + 1e-6)
    if coef < 1.0:
        for p in params:
            if p.grad is not None:
                p.grad = p.grad * coef
    return total


class Adam:
    """State is index-aligned with `params` so that copy.deepcopy of a model keeps it valid."""

    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8):
        self.params = list(params)
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.state = [[0, np.zeros_like(p.data), np.zeros_like(p.data)] for p in self.params]

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        for p, st in zip(self.params, self.state):
            if p.grad is None:
                continue
            st[0] += 1
            t = st[0]
            st[1] = self.b1 * st[1] + (1 - self.b1) * p.grad
            st[2] = self.b2 * st[2] + (1 - self.b2) * p.grad * p.grad
            bc1 = 1 - self.b1 ** t
            bc2 = 1 - self.b2 ** t
            denom = np.sqrt(st[2]) / np.sqrt(bc2) + self.eps
            p.data = p.data - (self.lr / bc1) * st[1] / denom
