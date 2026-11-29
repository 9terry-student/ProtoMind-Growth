"""New synthetic worlds for R004 (EVALUATOR_ONLY internals; Core sees (O, A, prop) only).

EnergyWorld   undamped pendulum, every action conserves H = w^2/2 - cos(theta) (a NON-polynomial invariant):
              a0: flow for 0.2,  a1: flow for 0.45,  a2: time-reversal symmetry (theta,w)->(theta,-w) then flow 0.2.
              The degree-2 analysis lift of R003 (LAW-LIFT/TLX on [o, o x o]) cannot express cos(theta).
EnergyNCWorld control: same actions but each action uses its own gravity g_a (each action conserves its OWN
              H_a = w^2/2 - g_a cos(theta), but no quantity is conserved by all actions).
PendFamWorld  pendulum family for reuse tests (B-6): damping/torque/gravity drawn per life.
Provenance: EXTERNAL_RESEARCH_AGENT (HUMAN_SPECIFIED test beds).
"""
import numpy as np
from loom0.envs import World


def _rk4_pend(th, om, T, g=1.0, gam=0.0, tau=0.0, n=None):
    n = max(4, int(np.ceil(abs(T) / 0.02))) if n is None else n
    h = T / n
    f = lambda th, om: (om, -g * np.sin(th) - gam * om + tau)
    for _ in range(n):
        k1 = f(th, om); k2 = f(th + 0.5 * h * k1[0], om + 0.5 * h * k1[1])
        k3 = f(th + 0.5 * h * k2[0], om + 0.5 * h * k2[1]); k4 = f(th + h * k3[0], om + h * k3[1])
        th = th + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); om = om + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    return th, om


class EnergyWorld(World):
    name = "energy"; d_o = 2; m = 3; sig_p = 0.003; sig_o = 0.01; conserving = True
    durations = (0.2, 0.45, 0.2)

    def __init__(self, rng):
        self.g = np.ones(self.m) if self.conserving else rng.uniform(0.6, 1.6, self.m)

    def init_state(self, rng):
        while True:
            th = rng.uniform(-2.4, 2.4); om = rng.normal(0, 0.8)
            if 0.5 * om * om - np.cos(th) < 0.85:       # libration (below separatrix H=1)
                return np.array([th, om])

    def f(self, s, a, rng, noise=True):
        th, om = s
        if a == 2:
            om = -om
        th, om = _rk4_pend(th, om, self.durations[a], g=self.g[a])
        out = np.array([th, om])
        if noise:
            out = out + rng.normal(0, self.sig_p, 2)
        return out

    def invariant(self, O):        # EVALUATOR_ONLY reference
        return 0.5 * O[:, 1] ** 2 - np.cos(O[:, 0])


class EnergyNCWorld(EnergyWorld):
    name = "energy_nc"; conserving = False


class EnergyWideWorld(EnergyWorld):
    """v2 (added after the v1 smoke run showed degree-2 approximations pass the 0.05 test at moderate amplitude):
    orbits up to just below the separatrix, where w^2/2 - cos(theta) is far from any quadratic form."""
    name = "energy_wide"

    def init_state(self, rng):
        while True:
            th = rng.uniform(-3.0, 3.0); om = rng.normal(0, 1.0)
            if 0.5 * om * om - np.cos(th) < 0.97:
                return np.array([th, om])


class EnergyWideNCWorld(EnergyWideWorld):
    name = "energy_wide_nc"; conserving = False


class PendFamWorld(World):
    """Pendulum family for knowledge reuse: per-life gravity g, damping gam, torque k (actions -k, 0, +k)."""
    name = "pendfam"; d_o = 2; m = 3; dt = 0.25

    def __init__(self, rng):
        self.gr = rng.uniform(0.7, 1.4); self.gam = rng.uniform(0.05, 0.3); k = rng.uniform(0.4, 1.0)
        self.tau = np.array([-k, 0.0, k])

    def init_state(self, rng):
        return np.array([rng.uniform(-2.5, 2.5), rng.normal(0, 0.5)])

    def f(self, s, a, rng, noise=True):
        th, om = s
        om2 = om + self.dt * (-self.gr * np.sin(th) - self.gam * om + self.tau[a])
        if noise:
            om2 += rng.normal(0, self.sig_p)
        return np.array([th + self.dt * om2, om2])


EXT_WORLDS = dict(energy=EnergyWorld, energy_nc=EnergyNCWorld, energy_wide=EnergyWideWorld, energy_wide_nc=EnergyWideNCWorld,
                  pendfam=PendFamWorld)
