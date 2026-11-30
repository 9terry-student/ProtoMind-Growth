"""R006 evaluator-side worlds and scenarios (Core modules never import this file).

DriftWorld   s' = (1-lam) f_A(s,a) + lam f_B(s,a) + noise : a smooth path between two parameter draws of the
             same world class (lam set by the scenario per episode). EVALUATOR_ONLY internals.
Scenarios    ABA  (A 20, B 20, A 20 episodes)    ABC (A, B, C new)    drift (A 15, linear A->B over 30, B 15)
ModeKWorld   hidden discrete mode z in {0..K-1} (sticky Markov), observation dynamics x' = r x + b[z, a]: the
             effect of each action depends on the unobserved mode; some actions reveal the mode more than others
             (b[:, 0] nearly equal across modes = uninformative 'safe' action; b[:, 1], b[:, 2] mode-specific).
Provenance: EXTERNAL_RESEARCH_AGENT (HUMAN_SPECIFIED test beds)."""
import numpy as np
from kcloom.worlds import WORLDS as W5, make_eval, score, rngs, Interface   # noqa: F401
from loom0.envs import World, collect_episode


class DriftWorld(World):
    def __init__(self, wA, wB, lam=0.0):
        self.wA, self.wB, self.lam = wA, wB, float(lam)
        self.name = wA.name + "_drift"; self.d_o, self.m = wA.d_o, wA.m
        self.sig_p, self.sig_o = wA.sig_p, wA.sig_o

    def init_state(self, rng):
        return self.wA.init_state(rng)

    def f(self, s, a, rng, noise=True):
        sA = self.wA.f(s, a, rng, noise=False); sB = self.wB.f(s, a, rng, noise=False)
        s2 = (1 - self.lam) * np.asarray(sA, float) + self.lam * np.asarray(sB, float)
        if noise:
            s2 = s2 + rng.normal(0, self.sig_p, s2.shape)
        return s2

    def h(self, s):
        return self.wA.h(s)

    def obs(self, s, rng, noise=True):
        return self.wA.obs(s, rng, noise)


class ModeKWorld(World):
    name = "modek"; d_o = 1; m = 3; sig_p = 0.03; sig_o = 0.02; K = 3; p_stay = 0.97

    def __init__(self, rng):
        self.r = rng.uniform(0.6, 0.8)
        base = rng.uniform(-0.1, 0.1)
        self.bz = np.zeros((self.K, self.m))
        self.bz[:, 0] = base + rng.normal(0, 0.02, self.K)                  # nearly mode-independent action
        self.bz[:, 1] = np.array([-0.6, 0.0, 0.6])[rng.permutation(3)] + rng.normal(0, 0.05, 3)
        self.bz[:, 2] = np.array([0.5, -0.5, 0.0])[rng.permutation(3)] + rng.normal(0, 0.05, 3)

    def init_state(self, rng):
        return np.array([rng.normal(0, 0.5), float(rng.integers(self.K))])

    def f(self, s, a, rng, noise=True):
        x, z = s[0], int(s[1])
        if noise and rng.random() > self.p_stay:
            z = int(rng.integers(self.K))
        x2 = self.r * x + self.bz[z, a] + (rng.normal(0, self.sig_p) if noise else 0.0)
        return np.array([x2, float(z)])

    def regime(self, s):        # EVALUATOR_ONLY
        return float(s[1])


WORLDS = dict(W5); WORLDS["modek"] = ModeKWorld


def scenario(name, cls, rw, n_phase=20):
    """Per-episode world list + phase labels (EVALUATOR_ONLY)."""
    A, B = cls(rw), cls(rw)
    if name == "ABA":
        return [A] * n_phase + [B] * n_phase + [A] * n_phase, ["A"] * n_phase + ["B"] * n_phase + ["A"] * n_phase
    if name == "ABC":
        C = cls(rw)
        return [A] * n_phase + [B] * n_phase + [C] * n_phase, ["A"] * n_phase + ["B"] * n_phase + ["C"] * n_phase
    if name == "drift":
        W, lab = [], []
        for i in range(3 * n_phase):
            lam = float(np.clip((i - 15) / 30.0, 0, 1))
            W.append(DriftWorld(A, B, lam)); lab.append(f"lam={lam:.2f}")
        return W, lab
    raise ValueError(name)


def make_eval_ctrl(world, rng, n_items=100, ctx=20, H=4):
    """EVALUATOR_ONLY decision task: after a uniform context, reach a target observation H steps later. The target is
    the noise-free observation reached by a random H-action sequence (so it is reachable). Also records the true
    latent state at the end of the context (state identification)."""
    cO, cA, S, tg, zend = [], [], [], [], []
    for _ in range(n_items):
        s = world.init_state(rng); O = [world.obs(s, rng)]; A = []
        for t in range(ctx):
            a = int(rng.integers(world.m)); s = world.f(s, a, rng); O.append(world.obs(s, rng)); A.append(a)
        s_end = np.array(s, float); s2 = s_end.copy()
        for a in rng.integers(world.m, size=H):
            s2 = world.f(s2, int(a), rng, noise=False)
        cO.append(O); cA.append(A); S.append(s_end); tg.append(world.h(s2))
        zend.append(world.regime(s_end) if hasattr(world, "regime") else np.nan)
    return dict(ctxO=np.array(cO), ctxA=np.array(cA, int), states=np.array(S), target=np.array(tg), z_end=np.array(zend), H=H)


def ctrl_score(world, task, seqs):
    """EVALUATOR_ONLY: execute the Core's chosen action sequences from the true states (noise-free) -> normalised
    squared distance to the target."""
    err = []
    sd = task["target"].std(0) + 1e-9
    for s, seq, t in zip(task["states"], seqs, task["target"]):
        s2 = np.array(s, float)
        for a in seq:
            s2 = world.f(s2, int(a), None, noise=False)
        err.append(float((((world.h(s2) - t) / sd) ** 2).mean()))
    return dict(mean=float(np.mean(err)), median=float(np.median(err)))


class CubicWorld(World):
    """y depends on x^2 * tanh(y) (a product OF grammar knowledge): needs a depth-2 composite."""
    name = "cubic"; d_o = 2; m = 3; sig_p = 0.02; sig_o = 0.02

    def __init__(self, rng):
        self.lam = rng.uniform(0.5, 0.8, self.m); self.u = rng.uniform(-0.5, 0.5, self.m)
        self.mu = rng.uniform(0.3, 0.6, self.m); self.c = rng.uniform(0.3, 0.6, self.m) * rng.choice([-1, 1], self.m)

    def init_state(self, rng):
        return rng.normal(0, 1.0, 2)

    def f(self, s, a, rng, noise=True):
        x, y = s
        n = rng.normal(0, self.sig_p, 2) if noise else 0.0
        return np.array([self.lam[a] * x + self.u[a], self.mu[a] * y + self.c[a] * x * x * np.tanh(y) + 0.3 * self.c[a]]) + n


class MemSqWorld(World):
    """A hidden accumulator of x^2 drives y: needs a memory OF a product (composite of two grammar families)."""
    name = "memsq"; d_o = 2; m = 3; sig_p = 0.02; sig_o = 0.02

    def __init__(self, rng):
        self.lam = rng.uniform(0.4, 0.8, self.m); self.u = rng.uniform(-0.6, 0.6, self.m)
        self.k = rng.uniform(0.4, 0.8, self.m) * rng.choice([-1, 1], self.m)

    def init_state(self, rng):
        return np.array([rng.normal(0, 1.0), rng.normal(0, 0.5), 1.0])

    def f(self, s, a, rng, noise=True):
        x, y, h = s
        h2 = 0.9 * h + 0.1 * x * x
        x2 = self.lam[a] * x + self.u[a]; y2 = 0.5 * y + self.k[a] * (h2 - 1.0)
        if noise:
            x2 += rng.normal(0, self.sig_p); y2 += rng.normal(0, self.sig_p)
        return np.array([x2, y2, h2])

    def h(self, s):
        return np.array(s[:2], float)


WORLDS["cubic"] = CubicWorld; WORLDS["memsq"] = MemSqWorld
