"""Minimal reverse-mode automatic differentiation on numpy arrays (float64, CPU).

Why: the R004 workspace has no PyTorch and package installs are blocked. R003 stage-B used hand-written
backprop for one fixed model; R004 needs to explore several architectures (Candidates A-E), so a small
tape-free autodiff (graph built by operator overloading, topological backward) is used instead.
Correctness: finite-difference checks (scripts_r004/p0_r004.py) and forward/gradient correspondence with
R003's hand-written KJEPA at identical parameters and batch.
Provenance: EXTERNAL_RESEARCH_AGENT (NOUS-JEPA-FOUNDATION-004).
"""
import numpy as np


class V:
    """A node: value v, gradient g, parents and a backward closure."""
    __slots__ = ("v", "g", "par", "bk", "req", "name")

    def __init__(self, v, par=(), bk=None, req=False, name=None):
        self.v = np.asarray(v, dtype=float)
        self.g = None
        self.par = par
        self.bk = bk
        self.req = req or any(p.req for p in par)
        self.name = name

    # ---- operator sugar
    def __add__(self, o): return add(self, o)
    def __radd__(self, o): return add(o, self)
    def __sub__(self, o): return sub(self, o)
    def __rsub__(self, o): return sub(o, self)
    def __mul__(self, o): return mul(self, o)
    def __rmul__(self, o): return mul(o, self)
    def __matmul__(self, o): return matmul(self, o)
    def __neg__(self): return mul(self, -1.0)
    def __getitem__(self, idx): return index(self, idx)

    @property
    def shape(self):
        return self.v.shape

    @property
    def T(self):
        return transpose(self)


def P(v, name=None):
    """A trainable parameter."""
    return V(np.array(v, dtype=float), req=True, name=name)


def C(v):
    return v if isinstance(v, V) else V(v)


def _unb(g, shape):
    """Reduce a broadcast gradient back to `shape`."""
    if g.shape == shape:
        return g
    while g.ndim > len(shape):
        g = g.sum(0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1:
            g = g.sum(i, keepdims=True)
    return g


def _acc(node, g):
    if not node.req:
        return
    node.g = g.copy() if node.g is None else node.g + g


def add(a, b):
    a, b = C(a), C(b)
    out = V(a.v + b.v, (a, b))
    def bk(g):
        _acc(a, _unb(g, a.v.shape)); _acc(b, _unb(g, b.v.shape))
    out.bk = bk
    return out


def sub(a, b):
    a, b = C(a), C(b)
    out = V(a.v - b.v, (a, b))
    def bk(g):
        _acc(a, _unb(g, a.v.shape)); _acc(b, _unb(-g, b.v.shape))
    out.bk = bk
    return out


def mul(a, b):
    a, b = C(a), C(b)
    out = V(a.v * b.v, (a, b))
    def bk(g):
        _acc(a, _unb(g * b.v, a.v.shape)); _acc(b, _unb(g * a.v, b.v.shape))
    out.bk = bk
    return out


def div(a, b):
    a, b = C(a), C(b)
    out = V(a.v / b.v, (a, b))
    def bk(g):
        _acc(a, _unb(g / b.v, a.v.shape)); _acc(b, _unb(-g * a.v / b.v ** 2, b.v.shape))
    out.bk = bk
    return out


def matmul(a, b):
    a, b = C(a), C(b)
    out = V(a.v @ b.v, (a, b))
    def bk(g):
        if a.req:
            ga = g @ np.swapaxes(b.v, -1, -2)
            _acc(a, _unb(ga, a.v.shape))
        if b.req:
            if a.v.ndim == 1:
                gb = np.outer(a.v, g)
            else:
                gb = np.swapaxes(a.v, -1, -2) @ g
            _acc(b, _unb(gb, b.v.shape))
    out.bk = bk
    return out


def transpose(a):
    out = V(a.v.T, (a,))
    out.bk = lambda g: _acc(a, g.T)
    return out


def tanh(a):
    y = np.tanh(a.v)
    out = V(y, (a,))
    out.bk = lambda g: _acc(a, g * (1 - y * y))
    return out


def sigmoid(a):
    y = 0.5 * (1 + np.tanh(0.5 * a.v))
    out = V(y, (a,))
    out.bk = lambda g: _acc(a, g * y * (1 - y))
    return out


def exp(a):
    y = np.exp(a.v)
    out = V(y, (a,))
    out.bk = lambda g: _acc(a, g * y)
    return out


def log(a):
    out = V(np.log(a.v), (a,))
    out.bk = lambda g: _acc(a, g / a.v)
    return out


def square(a):
    out = V(a.v * a.v, (a,))
    out.bk = lambda g: _acc(a, 2 * g * a.v)
    return out


def sqrt(a):
    y = np.sqrt(a.v)
    out = V(y, (a,))
    out.bk = lambda g: _acc(a, g * 0.5 / y)
    return out


def sum_(a, axis=None, keepdims=False):
    out = V(a.v.sum(axis=axis, keepdims=keepdims), (a,))
    def bk(g):
        if axis is not None and not keepdims:
            g = np.expand_dims(g, axis)
        _acc(a, np.broadcast_to(g, a.v.shape).copy())
    out.bk = bk
    return out


def mean(a, axis=None, keepdims=False):
    n = a.v.size if axis is None else (np.prod([a.v.shape[i] for i in np.atleast_1d(axis)]))
    return mul(sum_(a, axis, keepdims), 1.0 / n)


def reshape(a, shape):
    out = V(a.v.reshape(shape), (a,))
    out.bk = lambda g: _acc(a, g.reshape(a.v.shape))
    return out


def index(a, idx):
    out = V(a.v[idx], (a,))
    def bk(g):
        z = np.zeros_like(a.v)
        np.add.at(z, idx, g)
        _acc(a, z)
    out.bk = bk
    return out


def concat(xs, axis=-1):
    xs = [C(x) for x in xs]
    out = V(np.concatenate([x.v for x in xs], axis=axis), tuple(xs))
    sizes = np.cumsum([x.v.shape[axis] for x in xs])[:-1]
    def bk(g):
        for x, gg in zip(xs, np.split(g, sizes, axis=axis)):
            _acc(x, gg)
    out.bk = bk
    return out


def stack(xs, axis=0):
    xs = [C(x) for x in xs]
    out = V(np.stack([x.v for x in xs], axis=axis), tuple(xs))
    def bk(g):
        for i, x in enumerate(xs):
            _acc(x, np.take(g, i, axis=axis))
    out.bk = bk
    return out


def softmax(a, axis=-1):
    z = a.v - a.v.max(axis=axis, keepdims=True)
    e = np.exp(z); y = e / e.sum(axis=axis, keepdims=True)
    out = V(y, (a,))
    def bk(g):
        _acc(a, y * (g - (g * y).sum(axis=axis, keepdims=True)))
    out.bk = bk
    return out


def clip(a, lo, hi):
    """Elementwise clamp; gradient passes only where the value is inside [lo, hi]."""
    y = np.clip(a.v, lo, hi)
    inside = ((a.v >= lo) & (a.v <= hi)).astype(float)
    out = V(y, (a,))
    out.bk = lambda g: _acc(a, g * inside)
    return out


def sg(a):
    """Stop-gradient (constant copy)."""
    return V(a.v.copy())


def solve(G, B):
    """X = G^{-1} B with gradients (G square, generally SPD here: ridge normal equations)."""
    X = np.linalg.solve(G.v, B.v)
    out = V(X, (G, B))
    def bk(g):
        gB = np.linalg.solve(np.swapaxes(G.v, -1, -2), g)
        _acc(B, gB)
        if G.req:
            _acc(G, -gB @ np.swapaxes(X, -1, -2))
    out.bk = bk
    return out


def backward(loss):
    """Topological backward pass from a scalar loss."""
    order, seen, stack_ = [], set(), [(loss, False)]
    while stack_:
        node, done = stack_.pop()
        if done:
            order.append(node); continue
        if id(node) in seen:
            continue
        seen.add(id(node))
        stack_.append((node, True))
        for p in node.par:
            if p.req and id(p) not in seen:
                stack_.append((p, False))
    loss.g = np.ones_like(loss.v)
    for node in reversed(order):
        if node.bk is not None and node.g is not None:
            node.bk(node.g)


class Adam:
    def __init__(self, params, lr=2e-3, b1=0.9, b2=0.999, eps=1e-8, clip=5.0, wd=0.0):
        self.params = params                       # dict name -> V
        self.lr, self.b1, self.b2, self.eps, self.clip, self.wd = lr, b1, b2, eps, clip, wd
        self.m = {k: np.zeros_like(p.v) for k, p in params.items()}
        self.s = {k: np.zeros_like(p.v) for k, p in params.items()}
        self.t = 0

    def zero(self):
        for p in self.params.values():
            p.g = None

    def step(self, lr=None):
        lr = self.lr if lr is None else lr
        self.t += 1
        gn = np.sqrt(sum(float((p.g ** 2).sum()) for p in self.params.values() if p.g is not None))
        sc = min(1.0, self.clip / (gn + 1e-12)) if self.clip else 1.0
        for k, p in self.params.items():
            if p.g is None:
                continue
            g = p.g * sc + self.wd * p.v
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.s[k] = self.b2 * self.s[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t); sh = self.s[k] / (1 - self.b2 ** self.t)
            p.v = p.v - lr * mh / (np.sqrt(sh) + self.eps)
        return gn
