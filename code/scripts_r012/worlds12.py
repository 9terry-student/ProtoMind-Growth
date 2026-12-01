"""R012 evaluator-side worlds. EVALUATOR_ONLY (Core modules never import this file).

PhysWorld12: a UNIVERSE (root) has persistent physics that every life in it shares:
  transport delay delta in {9..14}, resonance (rho in [0.86, 0.92], theta in [0.35, 0.7]), leak p in [0.75, 0.9],
  latch semantics (state <- source when the gate fires).
A LIFE draws its own drivers (3 action-moved AR channels), role permutation and gains, and a TASK SET of 4 targets
  y_j(t+1) = 0.3 y_j(t) + k_j z_j(t) + noise,   z_j = mechanism tree over drivers / actions.
Task sets
  parent  D(x_a), R(x_b), K(x_c), latch(x_b, act_g)                        (depth 1: the physics itself)
  child   D(D(x_b)), R(D(x_c)), K(R(x_a)), latch(x_a, D(act_g))           (depth 2 compositions, NEW roles; the last
          one is knowledge -> gate -> state: the gate is the delayed press)
  child_irr   child trees with the physics of ANOTHER universe              (prior knowledge irrelevant)
  child_part  child trees with delta + 2                                    (partially shared physics)
  chain lives: random trees of depth 1-3 from the same grammar (exp L).
Every task is representable by a knowledge-free learner with the same span (FIR 48 on every source; latch with any
delayed-action gate), so prior knowledge can only change the cost (experience, computation), not the expressivity.
Observation [x0, x1, x2, y0..y3] + N(0, 0.02^2). Hidden mechanism signals z (functional formation, EVALUATOR_ONLY).
Provenance: EXTERNAL_RESEARCH_AGENT test bed."""
import numpy as np
from scipy.signal import lfilter

D_O, M_ACT, T_EP = 7, 3, 64


class Universe:
    def __init__(self, root, delta_shift=0):
        r = np.random.default_rng([root, 12, 0])
        self.root = root
        self.delta = int(r.integers(9, 15)) + delta_shift
        self.rho = float(r.uniform(0.86, 0.92)); self.theta = float(r.uniform(0.35, 0.7)); self.p = float(r.uniform(0.75, 0.9))

    def kernels(self, L=48):
        """true impulse responses of the LTI physics (EVALUATOR_ONLY)."""
        x = np.zeros(L); x[0] = 1.0
        return dict(D=_delay(x[None], self.delta)[0], R=self._res(x[None])[0], K=self._leak(x[None])[0])

    def _res(self, x):
        c = np.cos(self.theta); return lfilter(3 * (1 - self.rho) * np.array([1.0, -self.rho * c]), [1.0, -2 * self.rho * c, self.rho ** 2], x, axis=1)

    def _leak(self, x):
        return lfilter([2 * (1 - self.p)], [1.0, -self.p], x, axis=1)

    def ev(self, tree, X, A):
        t = tree[0]
        if t == "x":
            return X[:, :, tree[1]]
        if t == "a":
            return (A == tree[1]).astype(float)
        if t == "D":
            return _delay(self.ev(tree[1], X, A), self.delta)
        if t == "R":
            return self._res(self.ev(tree[1], X, A))
        if t == "K":
            return self._leak(self.ev(tree[1], X, A))
        if t == "G":                                   # smooth gamma-shaped kernel (outside the 1-2 pole rational family): Q
            x = np.arange(48.0); h = x ** 3 * np.exp(-x / 3.0); h /= h.sum()
            return lfilter(h, [1.0], self.ev(tree[1], X, A), axis=1)
        if t == "S":                                   # delay followed by a fast leak (exact structured: delay + 1 pole): Q
            return lfilter([0.5], [1.0, -0.5], _delay(self.ev(tree[1], X, A), self.delta), axis=1)
        if t == "latch":
            s, g = self.ev(tree[1], X, A), self.ev(tree[2], X, A); out = np.zeros_like(s); m = np.zeros(s.shape[0])
            for k in range(s.shape[1]):
                m = np.where(g[:, k] > 0.5, s[:, k], m); out[:, k] = m
            return out
        raise ValueError(tree)


def _delay(x, d):
    out = np.zeros_like(x)
    if d < x.shape[1]:
        out[:, d:] = x[:, :x.shape[1] - d]
    return out


def task_set(kind, rng):
    a, b, c = (int(i) for i in rng.permutation(3)); g = int(rng.integers(3))
    X = lambda i: ("x", i)
    if kind == "parent":
        return [("D", X(a)), ("R", X(b)), ("K", X(c)), ("latch", X(b), ("a", g))]
    if kind in ("child", "child_irr", "child_part"):
        return [("D", ("D", X(b))), ("R", ("D", X(c))), ("K", ("R", X(a))), ("latch", X(a), ("D", ("a", g)))]
    raise ValueError(kind)


def random_tree(rng, depth):
    """chain-life grammar: depth-d LTI composition of the physics, or a latch whose gate is a (delayed) press."""
    if rng.random() < 0.25:
        g = ("a", int(rng.integers(3)))
        if depth >= 2:
            g = ("D", g)
        src = ("x", int(rng.integers(3)))
        if depth >= 3:
            src = (str(rng.choice(["D", "R", "K"])), src)
        return ("latch", src, g)
    t = ("x", int(rng.integers(3)))
    for _ in range(depth):
        t = (str(rng.choice(["D", "R", "K"])), t)
    return t


class Life:
    def __init__(self, uni, tasks, life_seed, noise=(0.02, 0.02, 0.02, 0.02), lam=(0.6, 0.9)):
        r = np.random.default_rng([life_seed, 1])
        self.uni, self.tasks = uni, tasks; self.noise = np.asarray(noise, float)
        self.lam = r.uniform(lam[0], lam[1], (3, M_ACT)); self.off = r.uniform(-0.7, 0.7, (3, M_ACT))
        self.k = r.uniform(0.8, 1.3, 4) * r.choice([-1, 1], 4)
        self.seed = life_seed

    def collect(self, E, stream, policy=None):
        """E episodes. policy(E, T, rng) -> actions, default sticky uniform. Returns O (E, T+1, 7), A (E, T), Z (E, T, 4)."""
        r = np.random.default_rng([self.seed, 2, stream]); T = T_EP
        if policy is None:
            A = np.zeros((E, T), int); A[:, 0] = r.integers(M_ACT, size=E)
            for t in range(1, T):
                keep = r.random(E) < 0.5; A[:, t] = np.where(keep, A[:, t - 1], r.integers(M_ACT, size=E))
        else:
            A = policy(E, T, r)
        X = np.zeros((E, T + 1, 3)); X[:, 0] = r.normal(0, 1.0, (E, 3))
        for t in range(T):
            a = A[:, t]
            X[:, t + 1] = self.lam[:, a].T * X[:, t] + self.off[:, a].T + r.normal(0, 0.15, (E, 3)) + r.normal(0, 0.02, (E, 3))
        Z = np.stack([self.uni.ev(tr, X[:, :T], A) for tr in self.tasks], 2)        # mechanism at t (inputs <= t)
        Yv = np.zeros((E, T + 1, 4)); Yv[:, 0] = r.normal(0, 0.3, (E, 4))
        for t in range(T):
            Yv[:, t + 1] = 0.3 * Yv[:, t] + self.k * Z[:, t] + r.normal(0, 1.0, (E, 4)) * self.noise
        O = np.concatenate([X, Yv], 2) + r.normal(0, 0.02, (E, T + 1, D_O))
        return O, A, Z


def formation(core, O, A, Z, targets=(3, 4, 5, 6), thr=0.95):
    """EVALUATOR_ONLY: a target's mechanism is formed if one admitted structure column has |corr| >= thr with z."""
    out = {}
    for i, j in enumerate(targets):
        cols = core.columns(O, A, j); z = Z[:, :, i].reshape(-1); best = 0.0
        for v in cols.values():
            v = v.reshape(-1)
            if v.std() > 1e-12 and z.std() > 1e-12:
                best = max(best, abs(float(np.corrcoef(v, z)[0, 1])))
        out[str(j)] = dict(corr=best, formed=best >= thr)
    return out


def mechanism_modules(lib, uni, thr=0.95):
    """EVALUATOR_ONLY: which library operator implements which physics kernel (impulse corr >= thr); latch = SEL (1, 0, 1)."""
    K = uni.kernels(lib.L); out = {}
    for name, h in K.items():
        best = (0.0, None)
        for mid, M in lib.mods.items():
            if M["kind"] != "lti":
                continue
            g = lib.impulse(mid)
            c = abs(float(h @ g) / (np.linalg.norm(h) * np.linalg.norm(g) + 1e-300))
            if c > best[0]:
                best = (c, mid)
        out[name] = best[1] if best[0] >= thr else None
        out[name + "_corr"] = best[0]
    lat = [mid for mid, M in lib.mods.items() if M["kind"] == "sel" and M["sel"][2] == 1 and abs(M["sel"][0] - 1) < 0.05 and abs(M["sel"][1]) < 0.05]
    out["latch"] = lat[0] if lat else None
    return out
