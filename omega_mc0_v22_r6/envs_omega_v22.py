"""OMEGA-MC-0 v2.2 Minimal-Prior Scalar Environment Suite.

Preserves all 8 frozen v2.1 families verbatim (identical law equations & RNG contracts):
  - 'mc_direct', 'mc_hidden'           (Env-A legacy discrete modular)
  - 'cont_direct', 'cont_hidden'       (Env-B continuous bounded non-modular)
  - 'coupled_e1', 'coupled_e2', 'coupled_e3' (Env-C nonlinear pendulum / energy / regime)
  - 'null'                             (Env-D i.i.d. uniform white noise)

Adds 5 diagnostic worlds for Priority 1 JARIC / deflation / filter / cross-episode audits:
  - 'linear_law':       pure 1D linear dynamics (tests whether base deflation erases linear laws)
  - 'nonlinear_law':    pure 1D smooth nonlinear dynamics
  - 'delayed_law':      lag-2 delayed dynamics depending on (q_t, q_{t-1}, a_t, a_{t-1})
  - 'episode_random':   per-episode random action sign flip s_ep in {-1, +1}
  - 'nuisance_coupled': 2D [q_task (cont_hidden), q_nuisance (4x high-variance orthogonal AR1+noise)]

Strict P05/P13/P18 separation:
- Core receives ONLY scalar observation vector o_t and scalar action a_t.
- Hidden states, law coefficients, and counterfactual forks exist ONLY in evaluator/oracle helpers.
"""
from __future__ import annotations
import math
import random
from typing import Dict, List, Tuple, Any


def wrap63(x: int) -> int:
    return (x + 31) % 63 - 31


CORE_FAMILIES = (
    'mc_direct', 'mc_hidden',
    'cont_direct', 'cont_hidden',
    'coupled_e1', 'coupled_e2', 'coupled_e3',
    'null',
)

DIAGNOSTIC_FAMILIES = (
    'linear_law', 'nonlinear_law', 'delayed_law',
    'episode_random', 'nuisance_coupled',
)

ALL_FAMILIES = CORE_FAMILIES + DIAGNOSTIC_FAMILIES


class ScalarWorld:
    """Unified scalar environment for OMEGA-MC-0 v2.2."""

    def __init__(self, family: str, root: int, stream: int = 0,
                 episode_len: int = 128, obs_dim_null: int = 1):
        assert family in ALL_FAMILIES, f"Unknown family: {family}"
        self.family = family
        self.root = int(root)
        self.stream = int(stream)
        self.episode_len = int(episode_len)
        self.obs_dim_null = int(obs_dim_null)

        # Law parameters (never exposed to Core) — IDENTICAL to frozen v2.1 for core families!
        law = random.Random(self.root + 9127)
        self.c_int = law.choice([-3, -2, -1, 1, 2, 3])
        self.b_int = law.randint(-2, 2)
        self.c_cont = law.choice([-0.22, -0.16, 0.16, 0.22])
        self.b_cont = law.uniform(-0.04, 0.04)
        self.mu_damp = 0.08
        self.omega0 = 1.25
        self.dt = 0.12
        self.kappa = 0.45
        self.h_crit = 1.25
        self.rho_u = 0.72
        self.beta1 = 0.28
        self.beta2 = 0.22

        # Separate state & action RNGs (preserving MC-001 & v2.1 exact determinism)
        self.rng = random.Random(self.root + 100003 * self.stream + 7229)
        self.arng = random.Random(self.root + 100003 * self.stream + 1531)

        self.clock = 0
        self.episode = -1
        self.local = 0
        self.resets = 0

        # Hidden state vars
        self.x_int = 0
        self.v_int = 0
        self.q = 0.0
        self.v = 0.0
        self.u = 0.0
        self.c_static = 0.0
        self.pulse_end = 4
        # Extra hidden vars for diagnostic worlds
        self.q_prev = 0.0
        self.a_prev_h = 0.0
        self.ep_sign = 1.0
        self.nuis = 0.0
        self._last_null: List[float] = [0.0] * self.obs_dim_null
        self.reset()

    @property
    def is_discrete(self) -> bool:
        return self.family in ('mc_direct', 'mc_hidden')

    @property
    def obs_dim(self) -> int:
        if self.family in ('coupled_e2', 'coupled_e3', 'nuisance_coupled'):
            return 2
        if self.family == 'null':
            return self.obs_dim_null
        return 1

    def _obs_vector(self) -> List[float]:
        if self.family in ('mc_direct', 'mc_hidden'):
            return [float(self.x_int) / 31.0]
        if self.family in ('cont_direct', 'cont_hidden', 'coupled_e1',
                           'linear_law', 'nonlinear_law', 'delayed_law', 'episode_random'):
            return [float(self.q)]
        if self.family == 'coupled_e2':
            return [float(self.q), float(self.c_static)]
        if self.family == 'coupled_e3':
            return [float(self.q), float(self.u)]
        if self.family == 'nuisance_coupled':
            return [float(self.q), float(self.nuis)]
        if self.family == 'null':
            return list(self._last_null)
        raise ValueError(f"Unknown family: {self.family}")

    def oracle_energy(self) -> float:
        """Evaluator-only true mechanical energy H(q, v)."""
        return 0.5 * (self.v ** 2) + (self.omega0 ** 2) * (1.0 - math.cos(self.q))

    def oracle_hidden_state(self) -> Dict[str, float]:
        """Evaluator-only inspection; NEVER passed to Core."""
        return {
            'x_int': float(self.x_int),
            'v_int': float(self.v_int),
            'q': float(self.q),
            'v': float(self.v),
            'u': float(self.u),
            'c_static': float(self.c_static),
            'energy': float(self.oracle_energy()),
            'ep_sign': float(self.ep_sign),
            'nuis': float(self.nuis),
        }

    def reset(self) -> Tuple[List[float], int]:
        self.local = 0
        self.episode += 1
        self.resets += 1

        if self.family in ('mc_direct', 'mc_hidden'):
            self.x_int = self.rng.randint(-31, 31)
            self.v_int = self.rng.randint(-31, 31)
        elif self.family == 'cont_direct':
            self.q = self.rng.uniform(-0.8, 0.8)
            self.v = 0.0
        elif self.family == 'cont_hidden':
            self.q = self.rng.uniform(-0.7, 0.7)
            self.v = self.rng.uniform(-0.6, 0.6)
        elif self.family == 'coupled_e1':
            self.q = self.rng.uniform(-1.2, 1.2)
            self.v = self.rng.uniform(-1.0, 1.0)
        elif self.family == 'coupled_e2':
            self.q = self.rng.uniform(-1.2, 1.2)
            self.v = self.rng.uniform(-1.1, 1.1)
            self.c_static = self.rng.uniform(-1.0, 1.0)
            self.pulse_end = 4
        elif self.family == 'coupled_e3':
            self.q = self.rng.uniform(-1.3, 1.3)
            self.v = self.rng.uniform(-1.3, 1.3)
            self.u = self.rng.uniform(-0.5, 0.5)
        elif self.family == 'null':
            self._last_null = [self.rng.uniform(-1.0, 1.0) for _ in range(self.obs_dim_null)]
        elif self.family == 'linear_law':
            self.q = self.rng.uniform(-0.8, 0.8)
            self.v = 0.0
        elif self.family == 'nonlinear_law':
            self.q = self.rng.uniform(-0.9, 0.9)
            self.v = 0.0
        elif self.family == 'delayed_law':
            self.q = self.rng.uniform(-0.7, 0.7)
            self.q_prev = self.rng.uniform(-0.7, 0.7)
            self.a_prev_h = 0.0
        elif self.family == 'episode_random':
            self.q = self.rng.uniform(-0.7, 0.7)
            self.ep_sign = self.rng.choice([-1.0, 1.0])
        elif self.family == 'nuisance_coupled':
            self.q = self.rng.uniform(-0.7, 0.7)
            self.v = self.rng.uniform(-0.6, 0.6)
            self.nuis = self.rng.uniform(-3.0, 3.0)
        else:
            raise ValueError(f"Unknown family: {self.family}")

        obs_vec = self._obs_vector()
        obs_int = self.x_int if self.is_discrete else 0
        return obs_vec, obs_int

    def act_exogenous(self) -> float:
        """Paired exogenous action stream."""
        if self.is_discrete:
            return float(self.arng.randint(-7, 7)) / 7.0
        if self.family == 'coupled_e2':
            if self.local < self.pulse_end:
                return self.arng.uniform(-1.0, 1.0)
            return 0.0
        return self.arng.uniform(-1.0, 1.0)

    def step(self, a_norm: float) -> Tuple[List[float], int]:
        assert self.local < self.episode_len, f"Episode exceeded {self.episode_len}"
        a_norm = float(max(-1.0, min(1.0, a_norm)))

        if self.family == 'mc_direct':
            a_int = int(round(a_norm * 7.0))
            self.x_int = wrap63(self.x_int + self.c_int * a_int + self.b_int)
        elif self.family == 'mc_hidden':
            a_int = int(round(a_norm * 7.0))
            self.v_int = wrap63(self.v_int + self.c_int * a_int + self.b_int)
            self.x_int = wrap63(self.x_int + self.v_int)
        elif self.family == 'cont_direct':
            self.q = max(-1.0, min(1.0, self.q + self.c_cont * a_norm + self.b_cont))
        elif self.family == 'cont_hidden':
            self.v = (1.0 - self.mu_damp) * self.v + self.c_cont * a_norm - 0.18 * math.tanh(self.q)
            self.v = max(-1.5, min(1.5, self.v))
            self.q = max(-1.5, min(1.5, self.q + 0.35 * self.v))
        elif self.family == 'coupled_e1':
            self.v = (1.0 - self.mu_damp * self.dt) * self.v - (self.omega0 ** 2) * self.dt * math.sin(self.q) + self.kappa * self.dt * a_norm
            self.q = self.q + self.dt * self.v
        elif self.family == 'coupled_e2':
            a_eff = a_norm if self.local < self.pulse_end else 0.0
            acc0 = -(self.omega0 ** 2) * math.sin(self.q) + self.kappa * a_eff
            v_half = self.v + 0.5 * self.dt * acc0
            self.q = self.q + self.dt * v_half
            acc1 = -(self.omega0 ** 2) * math.sin(self.q) + self.kappa * a_eff
            self.v = v_half + 0.5 * self.dt * acc1
        elif self.family == 'coupled_e3':
            acc0 = -(self.omega0 ** 2) * math.sin(self.q) + self.kappa * a_norm
            v_half = self.v + 0.5 * self.dt * acc0
            self.q = self.q + self.dt * v_half
            acc1 = -(self.omega0 ** 2) * math.sin(self.q) + self.kappa * a_norm
            self.v = v_half + 0.5 * self.dt * acc1
            H = self.oracle_energy()
            if H <= self.h_crit:
                self.u = self.rho_u * self.u + self.beta1 * H + 0.15 * a_norm
            else:
                self.u = self.rho_u * self.u + self.beta1 * self.h_crit - self.beta2 * ((H - self.h_crit) ** 2) + 0.15 * a_norm
            self.u = max(-3.0, min(3.0, self.u))
        elif self.family == 'null':
            self._last_null = [self.rng.uniform(-1.0, 1.0) for _ in range(self.obs_dim_null)]
        elif self.family == 'linear_law':
            self.q = max(-1.5, min(1.5, 0.82 * self.q + self.c_cont * a_norm + self.b_cont))
        elif self.family == 'nonlinear_law':
            self.q = max(-1.5, min(1.5, 0.65 * math.tanh(1.4 * self.q) + 0.35 * math.sin(2.5 * self.q) + self.c_cont * a_norm))
        elif self.family == 'delayed_law':
            q_new = max(-1.5, min(1.5, 0.40 * self.q + 0.48 * self.q_prev + 0.28 * self.a_prev_h + 0.12 * a_norm))
            self.q_prev = self.q
            self.q = q_new
            self.a_prev_h = a_norm
        elif self.family == 'episode_random':
            # Action sign reverses randomly across episodes!
            self.q = max(-1.5, min(1.5, 0.72 * self.q + 0.28 * self.ep_sign * a_norm))
        elif self.family == 'nuisance_coupled':
            # Channel 0: true cont_hidden law; Channel 1: high-variance action-independent nuisance!
            self.v = (1.0 - self.mu_damp) * self.v + self.c_cont * a_norm - 0.18 * math.tanh(self.q)
            self.v = max(-1.5, min(1.5, self.v))
            self.q = max(-1.5, min(1.5, self.q + 0.35 * self.v))
            self.nuis = max(-6.0, min(6.0, 0.35 * self.nuis + self.rng.uniform(-3.5, 3.5)))
        else:
            raise ValueError(f"Unknown family: {self.family}")

        self.clock += 1
        self.local += 1
        return self._obs_vector(), (self.x_int if self.is_discrete else 0)

    def is_episode_end(self) -> bool:
        return self.local >= self.episode_len

    def export(self) -> Dict[str, Any]:
        d = {k: v for k, v in vars(self).items() if k not in ('rng', 'arng')}
        if '_last_null' in d:
            d['_last_null'] = list(d['_last_null'])
        d['rng'] = self.rng.getstate()
        d['arng'] = self.arng.getstate()
        return d

    @classmethod
    def restore(cls, d: Dict[str, Any]) -> 'ScalarWorld':
        w = cls.__new__(cls)
        for k, v in d.items():
            if k not in ('rng', 'arng'):
                setattr(w, k, list(v) if k == '_last_null' else v)
        w.rng = random.Random()
        w.rng.setstate(d['rng'])
        w.arng = random.Random()
        w.arng.setstate(d['arng'])
        return w


def counterfactual_action_fork(world: ScalarWorld, a1: float, a2: float) -> Tuple[List[float], List[float], int, int]:
    """Evaluator-only counterfactual fork from exact same hidden environment state."""
    snap = world.export()
    w1 = ScalarWorld.restore(snap)
    w2 = ScalarWorld.restore(snap)
    o1, i1 = w1.step(a1)
    o2, i2 = w2.step(a2)
    return o1, o2, i1, i2
