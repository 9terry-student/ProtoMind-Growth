"""Synthetic CPU worlds for LOOM-0 stage A (new code; no ProtoMind official environment is used).

Information boundary: world parameters, latent states and noise-free targets live only here and in the
evaluator. The Core receives (observation, action) streams and nothing else.
Provenance: EXTERNAL_RESEARCH_AGENT; all worlds are HUMAN_SPECIFIED test beds (EVALUATOR_ONLY internals).
"""
import numpy as np


def rand_rot(rng, d, angle=None):
    A = rng.normal(size=(d, d))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    if angle is None:
        return Q
    # rotation by a given angle in a random plane
    u, v = Q[:, 0], Q[:, 1]
    G = np.eye(d) + (np.cos(angle) - 1) * (np.outer(u, u) + np.outer(v, v)) + np.sin(angle) * (np.outer(v, u) - np.outer(u, v))
    return G


class World:
    name = "base"
    d_o = 1
    m = 3
    T = 50
    sig_p = 0.02
    sig_o = 0.02

    def init_state(self, rng):
        raise NotImplementedError

    def f(self, s, a, rng, noise=True):
        raise NotImplementedError

    def obs(self, s, rng, noise=True):
        o = self.h(s)
        if noise:
            o = o + rng.normal(0, self.sig_o, size=o.shape)
        return o

    def h(self, s):
        return np.array(s[: self.d_o], float)


# ---------------------------------------------------------------- closable nonlinear (needs x^2 lift)
class PolyWorld(World):
    name = "poly"; d_o = 2; m = 3

    def __init__(self, rng):
        self.lam = rng.uniform(0.5, 0.8, self.m)
        self.u = rng.uniform(-0.4, 0.4, self.m)
        self.mu = rng.uniform(0.5, 0.8, self.m)
        self.c = rng.uniform(0.3, 0.6, self.m) * rng.choice([-1, 1], self.m)

    def init_state(self, rng):
        return rng.normal(0, 1.0, 2)

    def f(self, s, a, rng, noise=True):
        x, y = s
        n = rng.normal(0, self.sig_p, 2) if noise else 0.0
        return np.array([self.lam[a] * x + self.u[a], self.mu[a] * y + self.c[a] * x * x]) + n


# ---------------------------------------------------------------- nonlinear, not finitely closable
class PendWorld(World):
    name = "pend"; d_o = 2; m = 3; dt = 0.25; gam = 0.15

    def __init__(self, rng):
        k = rng.uniform(0.5, 0.9)
        self.tau = np.array([-k, 0.0, k])

    def init_state(self, rng):
        return np.array([rng.uniform(-2.5, 2.5), rng.normal(0, 0.5)])

    def f(self, s, a, rng, noise=True):
        th, om = s
        om2 = om + self.dt * (-np.sin(th) - self.gam * om + self.tau[a])
        if noise:
            om2 += rng.normal(0, self.sig_p)
        th2 = th + self.dt * om2
        return np.array([th2, om2])


# ---------------------------------------------------------------- partial observation (hidden velocity)
class HiddenWorld(World):
    name = "hidden"; d_o = 1; m = 3

    def __init__(self, rng):
        self.b = rng.uniform(-0.5, 0.5, self.m)
        self.rv = rng.uniform(0.75, 0.9)

    def init_state(self, rng):
        return np.array([rng.normal(0, 1), rng.normal(0, 0.5)])

    def f(self, s, a, rng, noise=True):
        p, v = s
        v2 = self.rv * v + self.b[a] + (rng.normal(0, self.sig_p) if noise else 0.0)
        p2 = 0.92 * p + 0.4 * v2
        return np.array([p2, v2])


# ---------------------------------------------------------------- hidden mode switching (W2-like)
class ModeWorld(World):
    name = "mode"; d_o = 1; m = 3; sig_p = 0.03; p_switch = 0.05

    def __init__(self, rng):
        k = rng.uniform(0.4, 0.8)
        self.b = np.array([-k, 0.15, k])

    def init_state(self, rng):
        return np.array([rng.normal(0, 1), rng.choice([-1.0, 1.0])])

    def f(self, s, a, rng, noise=True):
        x, z = s
        if noise and rng.random() < self.p_switch:
            z = -z
        x2 = 0.8 * x + z * self.b[a] + (rng.normal(0, self.sig_p) if noise else 0.0)
        return np.array([x2, z])


# ---------------------------------------------------------------- non-commutative linear actions
class NoncommWorld(World):
    name = "noncomm"; d_o = 3; m = 3; rho = 0.95

    def __init__(self, rng):
        self.R = [rand_rot(rng, 3, angle=rng.uniform(0.5, 1.0)) for _ in range(self.m)]
        self.d = rng.uniform(-0.15, 0.15, (self.m, 3))

    def init_state(self, rng):
        return rng.normal(0, 1, 3)

    def f(self, s, a, rng, noise=True):
        n = rng.normal(0, self.sig_p, 3) if noise else 0.0
        return self.rho * self.R[a] @ s + self.d[a] + n


# ---------------------------------------------------------------- chaotic (logistic family)
class ChaosWorld(World):
    name = "chaos"; d_o = 2; m = 3; sig_p = 0.003; sig_o = 0.005

    def __init__(self, rng):
        self.r = np.array([3.6, 3.8, 3.95]) + rng.uniform(-0.03, 0.03, 3)
        self.r = np.minimum(self.r, 3.99)

    def init_state(self, rng):
        return np.array([rng.uniform(0.1, 0.9), 0.5])

    def f(self, s, a, rng, noise=True):
        x, y = s
        x2 = self.r[a] * x * (1 - x)
        if noise:
            x2 += rng.normal(0, self.sig_p)
        x2 = float(np.clip(x2, 1e-3, 1 - 1e-3))
        return np.array([x2, 0.6 * y + 0.4 * x])


# ---------------------------------------------------------------- conservation (law discovery) and control
class ConserveWorld(World):
    name = "conserve"; d_o = 3; m = 4; sig_p = 0.005; sig_o = 0.01; conserving = True

    def __init__(self, rng):
        if self.conserving:
            self.M = [rand_rot(rng, 3) for _ in range(self.m)]
        else:
            self.M = [rand_rot(rng, 3) @ np.diag(rng.uniform(0.9, 1.1, 3)) for _ in range(self.m)]

    def init_state(self, rng):
        return rng.normal(0, 1, 3)

    def f(self, s, a, rng, noise=True):
        n = rng.normal(0, self.sig_p, 3) if noise else 0.0
        return self.M[a] @ s + n


class NonconserveWorld(ConserveWorld):
    name = "nonconserve"; conserving = False


# ---------------------------------------------------------------- law-transfer family (library / templates)
class FamilyWorld(World):
    """s_j' = mu s_j + c * (s_i at t-delay)^2 ; other coordinates linear, action driven.
    variant 'square' needs prod(o_i,o_i) (delay 0) or mem0(prod(o_i,o_i)) (delay 1);
    variant 'cross' needs prod(o_i,o_k) (negative-transfer probe)."""
    name = "family"; d_o = 3; m = 3

    def __init__(self, rng, variant="square", delay=None):
        self.variant = variant
        idx = rng.permutation(3)
        self.i, self.j, self.k = int(idx[0]), int(idx[1]), int(idx[2])
        self.delay = int(rng.integers(2)) if delay is None else int(delay)
        self.lam = rng.uniform(0.5, 0.8, (self.m, 3))
        self.u = rng.uniform(-0.4, 0.4, (self.m, 3))
        self.mu = rng.uniform(0.5, 0.75)
        self.c = rng.uniform(0.4, 0.7) * rng.choice([-1, 1])

    def init_state(self, rng):
        s = rng.normal(0, 1, 3)
        return np.concatenate([s, s[[self.i]], s[[self.k]]])  # last two: lagged copies (latent)

    def f(self, s, a, rng, noise=True):
        x = s[:3]
        lag_i, lag_k = s[3], s[4]
        src_i = x[self.i] if self.delay == 0 else lag_i
        src_k = x[self.k] if self.delay == 0 else lag_k
        drive = src_i * src_i if self.variant == "square" else src_i * src_k
        x2 = self.lam[a] * x + self.u[a]
        x2[self.j] = self.mu * x[self.j] + self.c * drive
        if noise:
            x2 = x2 + rng.normal(0, self.sig_p, 3)
        return np.concatenate([x2, x[[self.i]], x[[self.k]]])

    def h(self, s):
        return np.array(s[:3], float)


class SensorWrap(World):
    """Same dynamics, unknown non-orthogonal sensor mixing o' = Q h(s) + q."""
    def __init__(self, base, rng, law_change_rng=None):
        self.base = base
        if law_change_rng is not None:  # non-equivalent twin: new law parameters
            self.base = type(base)(law_change_rng)
        self.name = base.name + "_sensor"
        self.d_o, self.m, self.T = base.d_o, base.m, base.T
        self.sig_p, self.sig_o = base.sig_p, base.sig_o
        while True:
            Q = rng.normal(size=(self.d_o, self.d_o))
            if np.linalg.cond(Q) < 6:
                break
        self.Q = Q
        self.q = rng.uniform(-0.3, 0.3, self.d_o)

    def init_state(self, rng):
        return self.base.init_state(rng)

    def f(self, s, a, rng, noise=True):
        return self.base.f(s, a, rng, noise)

    def h(self, s):
        return self.Q @ self.base.h(s) + self.q


WORLDS = dict(poly=PolyWorld, pend=PendWorld, hidden=HiddenWorld, mode=ModeWorld, noncomm=NoncommWorld,
              chaos=ChaosWorld, conserve=ConserveWorld, nonconserve=NonconserveWorld)


# ---------------------------------------------------------------- data generation
def behavior_action(rng, m, a_prev, policy):
    if policy == "uniform" or a_prev is None:
        return int(rng.integers(m)), 1.0 / m
    if policy == "blocked":  # persistence 0.9 (logged propensity)
        a = int(a_prev) if rng.random() < 0.9 else int(rng.integers(m))
        return a, (0.9 + 0.1 / m) if a == a_prev else 0.1 / m
    raise ValueError(policy)


def collect_episode(world, rng, T=None, policy="uniform"):
    T = world.T if T is None else T
    s = world.init_state(rng)
    O = [world.obs(s, rng)]
    A, P = [], []
    a = None
    for _ in range(T):
        a, p = behavior_action(rng, world.m, a, policy)
        s = world.f(s, a, rng)
        O.append(world.obs(s, rng)); A.append(a); P.append(p)
    return dict(O=np.array(O), A=np.array(A, int), prop=np.array(P))


def make_eval_set(world, rng, n_items=200, ctx=20, H=10, seq="uniform"):
    """EVALUATOR_ONLY: context from the behavior distribution, then a test action sequence and the
    noise-free continuation of the latent state (target)."""
    cO, cA, fA, fO = [], [], [], []
    for _ in range(n_items):
        s = world.init_state(rng)
        O = [world.obs(s, rng)]; A = []
        for _ in range(ctx):
            a = int(rng.integers(world.m)); s = world.f(s, a, rng)
            O.append(world.obs(s, rng)); A.append(a)
        if seq == "uniform":
            fa = rng.integers(world.m, size=H)
        elif seq == "alternating":
            b = rng.permutation(world.m)[:2]
            fa = np.array([b[t % 2] for t in range(H)])
        else:
            raise ValueError(seq)
        fo = []
        for a in fa:
            s = world.f(s, int(a), rng, noise=False)
            fo.append(world.h(s))
        cO.append(O); cA.append(A); fA.append(fa); fO.append(fo)
    return dict(ctxO=np.array(cO), ctxA=np.array(cA, int), futA=np.array(fA, int), futO=np.array(fO))
