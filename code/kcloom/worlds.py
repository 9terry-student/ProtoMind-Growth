"""R005 world registry and evaluator-only eval sets (EVALUATOR side; Core modules never import this file).

Inherited worlds: loom0.envs (R003) and nous_h.worlds_ext (R004). New R005 worlds:
  GateWorld        rare hidden regime: hidden charge c' = 0.75 c + [a == 2]; when c > 2.2 the observed dynamics
                   switch from contraction to rotation. Under uniform actions the regime is rare (needs >= 4
                   consecutive a=2); a Core that chooses its own experience can discover it.
  CondConserveWorld actions 0,1 are rotations (conserve |s|^2), actions 2,3 rescale (break it): conditional law.
Eval sets add context policies ('uniform', 'blocked', 'charge') and future sequences ('uniform', 'alternating').
Provenance: EXTERNAL_RESEARCH_AGENT (HUMAN_SPECIFIED test beds, EVALUATOR_ONLY internals)."""
import numpy as np
from loom0.envs import World, WORLDS as W3, rand_rot, collect_episode as _collect
from loom0.evaluate import nmse_h, rngs
from nous_h.worlds_ext import EnergyWorld, EnergyNCWorld, EnergyWideWorld


class GateWorld(World):
    name = "gate"; d_o = 2; m = 3; sig_p = 0.02; sig_o = 0.02; thr = 2.2

    def __init__(self, rng):
        self.b = rng.uniform(-0.4, 0.4, (self.m, 2))
        th = rng.uniform(0.6, 1.0)
        self.Rm = 0.97 * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])

    def init_state(self, rng):
        return np.r_[rng.normal(0, 0.8, 2), 0.0]

    def f(self, s, a, rng, noise=True):
        x, c = s[:2], s[2]
        c2 = 0.75 * c + (1.0 if a == 2 else 0.0)
        x2 = (self.Rm @ x if c2 > self.thr else 0.7 * x) + self.b[a]
        if noise:
            x2 = x2 + rng.normal(0, self.sig_p, 2)
        return np.r_[x2, c2]

    def h(self, s):
        return np.array(s[:2], float)

    def regime(self, s):        # EVALUATOR_ONLY
        return float(s[2] > self.thr)


class CondConserveWorld(World):
    name = "condconserve"; d_o = 3; m = 4; sig_p = 0.005; sig_o = 0.01

    def __init__(self, rng):
        self.M = [rand_rot(rng, 3) for _ in range(2)] + \
                 [rand_rot(rng, 3) @ np.diag(rng.uniform(0.85, 1.12, 3)) for _ in range(2)]
        self.conserving_actions = [0, 1]

    def init_state(self, rng):
        return rng.normal(0, 1, 3)

    def f(self, s, a, rng, noise=True):
        s2 = self.M[a] @ s
        # keep the radius in a bounded band so long lives do not blow up (applies to non-conserving actions only)
        r = np.linalg.norm(s2)
        if a >= 2 and (r > 3.0 or r < 0.3):
            s2 = s2 * (1.5 / r)
        n = rng.normal(0, self.sig_p, 3) if noise else 0.0
        return s2 + n


WORLDS = dict(W3)
WORLDS.update(energy=EnergyWorld, energy_nc=EnergyNCWorld, energy_wide=EnergyWideWorld, gate=GateWorld,
              condconserve=CondConserveWorld)

# EVALUATOR_ONLY ground truth for law experiments: which actions conserve which invariant
def true_invariant(world, O):
    n = world.name
    if n in ("conserve", "condconserve", "nonconserve"):
        return (O ** 2).sum(1)
    if n.startswith("energy"):
        return 0.5 * O[:, 1] ** 2 - np.cos(O[:, 0])
    return None


def conserving_actions(world):
    n = world.name
    if n == "conserve":
        return list(range(world.m))
    if n == "condconserve":
        return [0, 1]
    if n == "energy":
        return list(range(world.m))
    return []


def ctx_action(rng, m, prev, policy, t):
    if policy == "uniform" or prev is None:
        return int(rng.integers(m))
    if policy == "blocked":
        return int(prev) if rng.random() < 0.9 else int(rng.integers(m))
    if policy == "charge":      # gate-world probing contexts: persistent action 2 runs
        return 2 if rng.random() < 0.8 else int(rng.integers(m))
    raise ValueError(policy)


def make_eval(world, rng, n_items=200, ctx=20, H=10, ctx_policy="uniform", seq="uniform"):
    """EVALUATOR_ONLY: contexts from a declared context policy, then a test action sequence and the noise-free
    continuation of the latent state."""
    cO, cA, fA, fO, reg = [], [], [], [], []
    for _ in range(n_items):
        s = world.init_state(rng)
        O = [world.obs(s, rng)]; A = []; a = None
        for t in range(ctx):
            a = ctx_action(rng, world.m, a, ctx_policy, t); s = world.f(s, a, rng)
            O.append(world.obs(s, rng)); A.append(a)
        if seq == "uniform":
            fa = rng.integers(world.m, size=H)
        elif seq == "alternating":
            b = rng.permutation(world.m)[:2]
            fa = np.array([b[t % 2] for t in range(H)])
        elif seq == "charge":
            fa = np.array([2 if rng.random() < 0.7 else int(rng.integers(world.m)) for _ in range(H)])
        else:
            raise ValueError(seq)
        fo = []; rr = []
        for a in fa:
            s = world.f(s, int(a), rng, noise=False)
            fo.append(world.h(s))
            if hasattr(world, "regime"):
                rr.append(world.regime(s))
        cO.append(O); cA.append(A); fA.append(fa); fO.append(fo); reg.append(np.mean(rr) if rr else 0.0)
    return dict(ctxO=np.array(cO), ctxA=np.array(cA, int), futA=np.array(fA, int), futO=np.array(fO),
                regime=np.array(reg), ctx_policy=ctx_policy, seq=seq)


def score(pred, ev):
    c = nmse_h(pred, ev)
    return dict(mean=float(c.mean()), k1=float(c[0]), k10=float(c[-1]))


def collect(world, rng, n, policy="uniform"):
    return [_collect(world, rng, policy=policy) for _ in range(n)]


class Interface:
    """Evaluator-side wrapper. The Core gets observations only."""

    def __init__(self, world, rng, T=50):
        self._w, self._r, self.T = world, rng, T
        self.d_o, self.m = world.d_o, world.m

    def reset(self):
        self._s = self._w.init_state(self._r)
        return self._w.obs(self._s, self._r)

    def step(self, a):
        self._s = self._w.f(self._s, int(a), self._r)
        return self._w.obs(self._s, self._r)


