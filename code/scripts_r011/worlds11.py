"""R011 evaluator-side worlds. EVALUATOR_ONLY (Core modules never import this file).

LongWorld11 ('lw'): structure OUTSIDE the base lift bank (lags 0-7, exp poles <= 0.97). 7 channels, 3 actions, T = 60.
Drivers x0..x2: action-moved AR with persistent lam in [0.75, 0.95]. Per root: roles (a, b, c), delay delta in {10..20},
window w in {9..14}, oscillator rho in [0.88, 0.95], theta in [0.25, 0.6] (period 10-25 steps).
  y0' = 0.3 y0 + k0 x_a(t - delta)          long pure delay
  y1' = 0.3 y1 + k1 mean_{i<w} x_b(t - i)    long moving window
  o'  = rho R(theta) o + (1 - rho) [x_c, 0]; y2' = 0.3 y2 + 3 k2 o'_0      slow 2-d oscillator
  y3' = 0.3 y3 + k3 x_c(t - delta)          SAME delay on another source (within-life operator reuse)
SelWorld11 ('sw'): input-dependent state (selective memory). Action roles (g1, g2, g3) = permutation of the actions.
  L' = x_c(t) if a = g1 else L               latch (event-time memory)        y0' = 0.3 y0 + k0 L'
  C' = C + 0.25 if a = g2 else 0.6 C         charge while repeated, decay      y1' = 0.3 y1 + k1 C'
  N' = 0 if a = g3 else N + 1                time since last event (reset)     y2' = 0.3 y2 + k2 N' / 4
  s' = -s if a = g2 else s  (s_0 = 1)        mode (sign) toggle                y3' = 0.3 y3 + k3 s' x_a(t)
Observation [x0, x1, x2, y0..y3] + N(0, 0.02^2). Hidden quantities for FUNCTIONAL formation (|corr| >= 0.95).
Provenance: EXTERNAL_RESEARCH_AGENT test beds (the sw family deliberately lies inside the HSP selective family; lw lies
outside the base bank but inside the rational family; OMEGA packets are the external, non-designed test)."""
import numpy as np
from loom0.envs import World, behavior_action


class LongWorld11(World):
    name = "lw"; d_o = 7; m = 3; T = 60; sig_p = 0.02; sig_o = 0.02; sig_x = 0.15
    NB = 24

    def __init__(self, rng):
        self.lam = rng.uniform(0.75, 0.95, (3, 3)); self.off = rng.uniform(-0.7, 0.7, (3, 3))
        r = rng.permutation(3); self.a_, self.b_, self.c_ = int(r[0]), int(r[1]), int(r[2])
        self.delta = int(rng.integers(10, 21)); self.w = int(rng.integers(9, 15))
        self.rho = rng.uniform(0.88, 0.95); self.theta = rng.uniform(0.25, 0.6)
        self.k = rng.uniform(0.9, 1.4, 4) * rng.choice([-1, 1], 4)
        c, s = np.cos(self.theta), np.sin(self.theta); self.R = self.rho * np.array([[c, -s], [s, c]])

    def init_state(self, rng):
        x = rng.normal(0, 1.0, 3); buf = np.zeros((self.NB, 3)); buf[0] = x
        return np.r_[x, rng.normal(0, 0.3, 4), buf.reshape(-1), 0.0, 0.0]

    def f(self, s, a, rng, noise=True):
        nb = self.NB
        x = s[:3]; y = s[3:7]; buf = s[7:7 + 3 * nb].reshape(nb, 3); o = s[7 + 3 * nb:9 + 3 * nb]
        on = self.R @ o + (1 - self.rho) * np.array([x[self.c_], 0.0])
        xn = self.lam[:, a] * x + self.off[:, a] + (rng.normal(0, self.sig_x, 3) + rng.normal(0, self.sig_p, 3) if noise else 0.0)
        yn = np.empty(4)
        yn[0] = 0.3 * y[0] + self.k[0] * buf[self.delta, self.a_]
        yn[1] = 0.3 * y[1] + self.k[1] * buf[:self.w, self.b_].mean()
        yn[2] = 0.3 * y[2] + 3.0 * self.k[2] * on[0]
        yn[3] = 0.3 * y[3] + self.k[3] * buf[self.delta, self.c_]
        if noise:
            yn += rng.normal(0, self.sig_p, 4)
        bn = np.empty_like(buf); bn[0] = xn; bn[1:] = buf[:-1]
        return np.r_[xn, yn, bn.reshape(-1), on]

    def h(self, s):
        return np.array(s[:7], float)

    def hidden(self, S, O):
        T = S.shape[1] - 1; X = S[:, :T, :3]
        def lag(i, d):
            out = np.zeros_like(X[..., 0]); out[:, d:] = X[:, :T - d, i]; return out
        win = sum(lag(self.b_, i) for i in range(self.w)) / self.w
        o0 = 7 + 3 * self.NB
        return dict(delay=lag(self.a_, self.delta), delay3=lag(self.c_, self.delta), window=win, osc=S[:, 1:, o0])


class SelWorld11(World):
    name = "sw"; d_o = 7; m = 3; T = 50; sig_p = 0.02; sig_o = 0.02; sig_x = 0.15

    def __init__(self, rng):
        self.lam = rng.uniform(0.45, 0.95, (3, 3)); self.off = rng.uniform(-0.7, 0.7, (3, 3))
        r = rng.permutation(3); self.a_, self.b_, self.c_ = int(r[0]), int(r[1]), int(r[2])
        g = rng.permutation(3); self.g1, self.g2, self.g3 = int(g[0]), int(g[1]), int(g[2])
        self.k = rng.uniform(0.9, 1.4, 4) * rng.choice([-1, 1], 4)

    def init_state(self, rng):
        x = rng.normal(0, 1.0, 3)
        return np.r_[x, rng.normal(0, 0.3, 4), 0.0, 0.0, 0.0, 1.0]

    def f(self, s, a, rng, noise=True):
        x = s[:3]; y = s[3:7]; L, C, N, sg = s[7], s[8], s[9], s[10]
        Ln = x[self.c_] if a == self.g1 else L
        Cn = C + 0.25 if a == self.g2 else 0.6 * C
        Nn = 0.0 if a == self.g3 else N + 1.0
        sn = -sg if a == self.g2 else sg
        xn = self.lam[:, a] * x + self.off[:, a] + (rng.normal(0, self.sig_x, 3) + rng.normal(0, self.sig_p, 3) if noise else 0.0)
        yn = np.array([0.3 * y[0] + self.k[0] * Ln, 0.3 * y[1] + self.k[1] * Cn, 0.3 * y[2] + self.k[2] * Nn / 4.0,
                       0.3 * y[3] + self.k[3] * sn * x[self.a_]])
        if noise:
            yn += rng.normal(0, self.sig_p, 4)
        return np.r_[xn, yn, Ln, Cn, Nn, sn]

    def h(self, s):
        return np.array(s[:7], float)

    def hidden(self, S, O):
        T = S.shape[1] - 1; X = S[:, :T, :3]
        return dict(latch=S[:, 1:, 7], charge=S[:, 1:, 8], count=S[:, 1:, 9], sign=S[:, 1:, 10], signx=S[:, 1:, 10] * X[..., self.a_])


class SelWorld11b(SelWorld11):
    """'sw2': like sw, but the latch (y0) and the reset of the counter (y2) fire on a DOUBLE PRESS (a_t = a_{t-1} = g).
    The gate is not an observed signal: it must be built as knowledge (lag-1 of an action times the action) before a
    selective state can use it (knowledge -> gate -> state)."""
    name = "sw2"

    def init_state(self, rng):
        return np.r_[super().init_state(rng), -1.0]

    def f(self, s, a, rng, noise=True):
        prev = s[11]
        dbl1 = (a == self.g1 and prev == self.g1); dbl3 = (a == self.g3 and prev == self.g3)
        x = s[:3]; y = s[3:7]; L, C, N, sg = s[7], s[8], s[9], s[10]
        Ln = x[self.c_] if dbl1 else L
        Cn = C + 0.25 if a == self.g2 else 0.6 * C
        Nn = 0.0 if dbl3 else N + 1.0
        sn = -sg if a == self.g2 else sg
        xn = self.lam[:, a] * x + self.off[:, a] + (rng.normal(0, self.sig_x, 3) + rng.normal(0, self.sig_p, 3) if noise else 0.0)
        yn = np.array([0.3 * y[0] + self.k[0] * Ln, 0.3 * y[1] + self.k[1] * Cn, 0.3 * y[2] + self.k[2] * min(Nn, 12.0) / 4.0,
                       0.3 * y[3] + self.k[3] * sn * x[self.a_]])
        if noise:
            yn += rng.normal(0, self.sig_p, 4)
        return np.r_[xn, yn, Ln, Cn, Nn, sn, float(a)]

    def hidden(self, S, O):
        h = super().hidden(S, O); h["count"] = np.minimum(S[:, 1:, 9], 12.0); return h


def make_world(name, rng):
    if name == "sw2":
        return SelWorld11b(rng)
    if name == "lw":
        return LongWorld11(rng)
    if name == "sw":
        return SelWorld11(rng)
    if name == "tw":
        from worlds10 import TempWorld10
        return TempWorld10(rng)
    raise ValueError(name)


def collect_with_state(world, rng, n, T=None, policy="uniform"):
    """identical RNG use to loom0.envs.collect_episode, also records the true states (EVALUATOR_ONLY)."""
    T = world.T if T is None else T
    Os, As, Ss = [], [], []
    for _ in range(n):
        s = world.init_state(rng); O = [world.obs(s, rng)]; A = []; S = [s]; a = None
        for _ in range(T):
            a, _p = behavior_action(rng, world.m, a, policy)
            s = world.f(s, a, rng); O.append(world.obs(s, rng)); A.append(a); S.append(s)
        Os.append(O); As.append(A); Ss.append(S)
    return np.array(Os), np.array(As, int), np.array(Ss)


def functional_formation(ev_te, structures, hid, thr=0.95):
    """max |corr| over admitted structures and their sub-structures (Core expressions on test data) per hidden quantity."""
    from rkl1.expr1 import subexprs, key
    pool = {}
    for f in structures:
        for s in [f] + subexprs(f):
            pool[key(s)] = s
    out = {}
    for name, h in hid.items():
        hv = h.reshape(-1); best = 0.0; arg = None
        if hv.std() < 1e-12:
            out[name] = dict(corr=0.0, formed=False, expr=None); continue
        for k, s in pool.items():
            v = ev_te.col(s)
            if v.std() < 1e-12:
                continue
            c = abs(float(np.corrcoef(v, hv)[0, 1]))
            if c > best:
                best, arg = c, s
        out[name] = dict(corr=best, formed=bool(best >= thr), expr=repr(arg))
    return out
