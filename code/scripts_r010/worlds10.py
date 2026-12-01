"""R010 evaluator-side worlds and state recorders. EVALUATOR_ONLY (Core modules never import this file).

TempWorld10 ('tw'): 7 observation channels, 3 actions. Drivers x0..x2 (action-moved AR operating points, as CompWorld8).
Per root: roles (a, b, c) = permutation of the drivers, delay delta in {3..6}, window w in {4..8}, oscillator
(rho in [0.85, 0.93], theta in [0.5, 1.1]), hidden leak pole p in [0.86, 0.94], gains k.
  y0' = 0.3 y0 + k0 x_a(t - delta)                     pure delay        (lag operator; leak can only approximate)
  y1' = 0.3 y1 + k1 mean_{i<w} x_b(t - i)               moving window     (box operator)
  o'  = rho R(theta) o + (1 - rho) [x_c, 0]             hidden 2-d oscillator
  y2' = 0.3 y2 + 3 k2 o'_0                               (second-order complex-pole kernel: no lag/win/leak form)
  h'  = p h + (1 - p) x_b x_c ;  y3' = 0.3 y3 + 3 k3 h' x_a   hidden intermediate gated by a channel (comp8h-like)
Observation: [x0, x1, x2, y0, y1, y2, y3] + N(0, 0.02^2).  T = 50.
Hidden quantities for FUNCTIONAL formation (|corr| >= 0.95 with any admitted (sub-)structure on test episodes):
  delay, window, osc, hid, hidprod.
Provenance: EXTERNAL_RESEARCH_AGENT (HUMAN_SPECIFIED test bed)."""
import numpy as np
from loom0.envs import World, behavior_action


class TempWorld10(World):
    name = "tw"; d_o = 7; m = 3; T = 50; sig_p = 0.02; sig_o = 0.02; sig_x = 0.15

    def __init__(self, rng):
        self.lam = rng.uniform(0.45, 0.95, (3, 3)); self.off = rng.uniform(-0.7, 0.7, (3, 3))
        r = rng.permutation(3); self.a_, self.b_, self.c_ = int(r[0]), int(r[1]), int(r[2])
        self.delta = int(rng.integers(3, 7)); self.w = int(rng.integers(4, 9))
        self.rho = rng.uniform(0.85, 0.93); self.theta = rng.uniform(0.5, 1.1); self.p = rng.uniform(0.86, 0.94)
        self.k = rng.uniform(0.9, 1.4, 4) * rng.choice([-1, 1], 4)
        c, s = np.cos(self.theta), np.sin(self.theta); self.R = self.rho * np.array([[c, -s], [s, c]])

    def init_state(self, rng):
        x = rng.normal(0, 1.0, 3); buf = np.zeros((8, 3)); buf[0] = x
        return np.r_[x, rng.normal(0, 0.3, 4), buf.reshape(-1), 0.0, 0.0, 0.0]

    def f(self, s, a, rng, noise=True):
        x = s[:3]; y = s[3:7]; buf = s[7:31].reshape(8, 3); o = s[31:33]; h = s[33]
        on = self.R @ o + (1 - self.rho) * np.array([x[self.c_], 0.0])
        hn = self.p * h + (1 - self.p) * x[self.b_] * x[self.c_]
        xn = self.lam[:, a] * x + self.off[:, a] + (rng.normal(0, self.sig_x, 3) + rng.normal(0, self.sig_p, 3) if noise else 0.0)
        yn = np.empty(4)
        yn[0] = 0.3 * y[0] + self.k[0] * buf[self.delta, self.a_]
        yn[1] = 0.3 * y[1] + self.k[1] * buf[:self.w, self.b_].mean()
        yn[2] = 0.3 * y[2] + 3.0 * self.k[2] * on[0]
        yn[3] = 0.3 * y[3] + 3.0 * self.k[3] * hn * x[self.a_]
        if noise:
            yn += rng.normal(0, self.sig_p, 4)
        bn = np.empty_like(buf); bn[0] = xn; bn[1:] = buf[:-1]
        return np.r_[xn, yn, bn.reshape(-1), on, hn]

    def h(self, s):
        return np.array(s[:7], float)

    def hidden(self, S, O):
        """EVALUATOR_ONLY hidden quantities at prediction positions t (S states (E, T+1, ds), O obs)."""
        T = S.shape[1] - 1
        X = S[:, :T, :3]
        lag = np.zeros_like(X[..., 0]); lag[:, self.delta:] = X[:, :T - self.delta, self.a_]
        win = np.zeros_like(lag)
        for i in range(self.w):
            win[:, i:] += X[:, :T - i if i else T, self.b_] / self.w
        return dict(delay=lag, window=win, osc=S[:, 1:, 31], hid=S[:, 1:, 33], hidprod=S[:, 1:, 33] * X[..., self.a_])


def collect_with_state(world, rng, n, T=None, policy="uniform"):
    """identical RNG use to loom0.envs.collect_episode, but also records the true states (EVALUATOR_ONLY)."""
    T = world.T if T is None else T
    Os, As, Ss = [], [], []
    for _ in range(n):
        s = world.init_state(rng); O = [world.obs(s, rng)]; A = []; S = [s]; a = None
        for _ in range(T):
            a, _p = behavior_action(rng, world.m, a, policy)
            s = world.f(s, a, rng); O.append(world.obs(s, rng)); A.append(a); S.append(s)
        Os.append(O); As.append(A); Ss.append(S)
    return np.array(Os), np.array(As, int), np.array(Ss)


def comp8_hidden(W, S, O):
    """EVALUATOR_ONLY CompWorld8 hidden quantities at prediction positions t."""
    T = S.shape[1] - 1
    X = S[:, :T, :4]
    h1, h2, h3 = S[:, 1:, 8], S[:, 1:, 9], S[:, 1:, 10]
    return dict(gen1=h1, gen2=h1 * X[..., W.c_], gen3=h2, gen4=h2 * X[..., W.d_], side=h3)


def make_world(name, rng):
    if name == "tw":
        return TempWorld10(rng)
    from kcg.worlds8 import CompWorld8
    return CompWorld8(rng, hidden=(name == "comp8h"))


def hidden_of(name, W, S, O):
    return W.hidden(S, O) if name == "tw" else comp8_hidden(W, S, O)


def functional_formation(ev_te, structures, hid, thr=0.95):
    """max |corr| over admitted structures and their sub-structures (Core expressions evaluated on test data)."""
    from rkl.expr import subexprs, key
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
