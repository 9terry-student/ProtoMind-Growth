"""ProtoMind-OMEGA v2.3-RPC (RKG-002) Minimal-Prior Scalar Environment Suite.

Preserves all frozen v2.2 & RKG-001 environment families bit-identically while adding
explicit stage-separated evaluation worlds (`rkg_stage1_eval`, `rkg_stage2_eval`, `rkg_stage3_eval`)
to eliminate Stage-1 evaluation bias on `rkg_3stage_curriculum` (Phase A4 fix).

Strict P05 / P13 / P18 Cold-Start Epistemic Boundary:
  - Core receives ONLY raw scalar observation vector o_t in R^{d_x}, scalar action a_t in [-1, 1],
    and standard episode reset boundaries.
  - Confirmation-only world `novel_coupled_probe_B_confirm` is guarded against DEV usage.
"""
from __future__ import annotations
import math
import random
from typing import Any, Dict, List, Tuple


def wrap63(x: int) -> int:
    return (x + 31) % 63 - 31


LEGACY_V22_FAMILIES = (
    'mc_direct', 'mc_hidden',
    'cont_direct', 'cont_hidden',
    'coupled_e1', 'coupled_e2', 'coupled_e3',
    'null',
    'linear_law', 'nonlinear_law', 'delayed_law',
    'episode_random', 'nuisance_coupled',
)

RKG_V23_FAMILIES = (
    'rkg_3stage_curriculum',
    'rkg_stage1_eval',             # Unbiased Stage 1 eval world (obs_dim=2: [q, 0.0])
    'rkg_stage2_eval',             # Unbiased Stage 2 eval world (obs_dim=2: [q, 0.0], pulse conservation)
    'rkg_stage3_eval',             # Unbiased Stage 3 eval world (obs_dim=2: [q, u], full coupled_e3)
    'stage3_coldstart',
    'novel_coupled_probe_A',       # DEV probe ONLY
    'novel_coupled_probe_B_confirm',  # LOCKED for Independent Confirmation ONLY!
)

ALL_V23_FAMILIES = LEGACY_V22_FAMILIES + RKG_V23_FAMILIES


class ScalarWorldV23Next:
    """Unified scalar environment for ProtoMind-OMEGA v2.3-RPC (RKG-002)."""

    def __init__(
        self,
        family: str,
        root: int,
        stream: int = 0,
        episode_len: int = 128,
        obs_dim_null: int = 2,
    ):
        assert family in ALL_V23_FAMILIES, f"Unknown family: {family}"
        self.family = family
        self.root = int(root)
        self.stream = int(stream)
        self.episode_len = int(episode_len)
        self.obs_dim_null = int(obs_dim_null)

        # Law parameters — bit-identical to frozen v2.2 & RKG-001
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

        plaw = random.Random(self.root + 31337)
        self.probe_sign = plaw.choice([-1.0, 1.0])
        self.probe_alpha = plaw.uniform(0.26, 0.36)
        self.probe_gamma = plaw.uniform(0.16, 0.24)
        self.probe_h_shift = plaw.uniform(0.45, 0.75)

        self.rng = random.Random(self.root + 100003 * self.stream + 7229)
        self.arng = random.Random(self.root + 100003 * self.stream + 1531)

        self.clock = 0
        self.episode = -1
        self.local = 0
        self.resets = 0

        self.x_int = 0
        self.v_int = 0
        self.q = 0.0
        self.v = 0.0
        self.u = 0.0
        self.c_static = 0.0
        self.pulse_end = 4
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
        if self.family in (
            'coupled_e2', 'coupled_e3', 'nuisance_coupled',
            'rkg_3stage_curriculum', 'rkg_stage1_eval', 'rkg_stage2_eval', 'rkg_stage3_eval',
            'stage3_coldstart', 'novel_coupled_probe_A', 'novel_coupled_probe_B_confirm',
        ):
            return 2
        if self.family == 'null':
            return self.obs_dim_null
        return 1

    def _curriculum_stage(self) -> int:
        if self.family == 'rkg_stage1_eval':
            return 1
        if self.family == 'rkg_stage2_eval':
            return 2
        if self.family == 'rkg_stage3_eval':
            return 3
        if self.clock < 20 * 32:
            return 1
        if self.clock < 40 * 32:
            return 2
        return 3

    def _obs_vector(self) -> List[float]:
        if self.family in ('mc_direct', 'mc_hidden'):
            return [float(self.x_int) / 31.0]
        if self.family in (
            'cont_direct', 'cont_hidden', 'coupled_e1',
            'linear_law', 'nonlinear_law', 'delayed_law', 'episode_random',
        ):
            return [float(self.q)]
        if self.family == 'coupled_e2':
            return [float(self.q), float(self.c_static)]
        if self.family in ('coupled_e3', 'stage3_coldstart', 'rkg_stage3_eval', 'novel_coupled_probe_A', 'novel_coupled_probe_B_confirm'):
            return [float(self.q), float(self.u)]
        if self.family in ('rkg_3stage_curriculum', 'rkg_stage1_eval', 'rkg_stage2_eval'):
            stg = self._curriculum_stage()
            if stg < 3:
                return [float(self.q), 0.0]
            return [float(self.q), float(self.u)]
        if self.family == 'nuisance_coupled':
            return [float(self.q), float(self.nuis)]
        if self.family == 'null':
            return list(self._last_null)
        raise ValueError(f"Unknown family: {self.family}")

    def oracle_energy(self) -> float:
        return 0.5 * (self.v ** 2) + (self.omega0 ** 2) * (1.0 - math.cos(self.q))

    def oracle_hidden_state(self) -> Dict[str, float]:
        return {
            'x_int': float(self.x_int), 'v_int': float(self.v_int),
            'q': float(self.q), 'v': float(self.v), 'u': float(self.u),
            'c_static': float(self.c_static), 'energy': float(self.oracle_energy()),
            'ep_sign': float(self.ep_sign), 'nuis': float(self.nuis),
            'stage_internal': float(self._curriculum_stage()) if 'rkg_' in self.family else 0.0,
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
        elif self.family in ('coupled_e3', 'stage3_coldstart', 'rkg_stage3_eval'):
            self.q = self.rng.uniform(-1.3, 1.3)
            self.v = self.rng.uniform(-1.3, 1.3)
            self.u = self.rng.uniform(-0.5, 0.5)
        elif self.family in ('rkg_3stage_curriculum', 'rkg_stage1_eval', 'rkg_stage2_eval'):
            stg = self._curriculum_stage()
            if stg == 1:
                self.q = self.rng.uniform(-1.1, 1.1)
                self.v = self.rng.uniform(-1.0, 1.0)
                self.u = 0.0
            elif stg == 2:
                self.q = self.rng.uniform(-1.3, 1.3)
                self.v = self.rng.uniform(-1.2, 1.2)
                self.u = 0.0
                self.pulse_end = 6
            else:
                self.q = self.rng.uniform(-1.3, 1.3)
                self.v = self.rng.uniform(-1.3, 1.3)
                self.u = self.rng.uniform(-0.5, 0.5)
        elif self.family in ('novel_coupled_probe_A', 'novel_coupled_probe_B_confirm'):
            self.q = self.rng.uniform(-1.3, 1.3)
            self.v = self.rng.uniform(-1.3, 1.3)
            self.u = self.rng.uniform(-0.6, 0.6)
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

        return self._obs_vector(), (self.x_int if self.is_discrete else 0)

    def act_exogenous(self) -> float:
        if self.is_discrete:
            return float(self.arng.randint(-7, 7)) / 7.0
        if self.family == 'coupled_e2':
            return self.arng.uniform(-1.0, 1.0) if self.local < self.pulse_end else 0.0
        if self.family in ('rkg_3stage_curriculum', 'rkg_stage2_eval') and self._curriculum_stage() == 2:
            return self.arng.uniform(-1.0, 1.0) if (self.local % 32) < self.pulse_end else 0.0
        return self.arng.uniform(-1.0, 1.0)

    def _verlet_pendulum_step(self, a_eff: float, damp: float = 0.0):
        acc0 = -(self.omega0 ** 2) * math.sin(self.q) - damp * self.v + self.kappa * a_eff
        v_half = self.v + 0.5 * self.dt * acc0
        self.q = self.q + self.dt * v_half
        acc1 = -(self.omega0 ** 2) * math.sin(self.q) - damp * v_half + self.kappa * a_eff
        self.v = v_half + 0.5 * self.dt * acc1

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
            self._verlet_pendulum_step(a_eff, damp=0.0)
        elif self.family in ('coupled_e3', 'stage3_coldstart', 'rkg_stage3_eval'):
            self._verlet_pendulum_step(a_norm, damp=0.0)
            H = self.oracle_energy()
            if H <= self.h_crit:
                self.u = self.rho_u * self.u + self.beta1 * H + 0.15 * a_norm
            else:
                self.u = self.rho_u * self.u + self.beta1 * self.h_crit - self.beta2 * ((H - self.h_crit) ** 2) + 0.15 * a_norm
            self.u = max(-3.0, min(3.0, self.u))
        elif self.family in ('rkg_3stage_curriculum', 'rkg_stage1_eval', 'rkg_stage2_eval'):
            stg = self._curriculum_stage()
            if stg == 1:
                self.v = (1.0 - self.mu_damp * self.dt) * self.v - (self.omega0 ** 2) * self.dt * math.sin(self.q) + self.kappa * self.dt * a_norm
                self.q = self.q + self.dt * self.v
                self.u = 0.0
            elif stg == 2:
                a_eff = a_norm if (self.local % 32) < self.pulse_end else 0.0
                self._verlet_pendulum_step(a_eff, damp=0.02)
                self.u = 0.0
            else:
                self._verlet_pendulum_step(a_norm, damp=0.0)
                H = self.oracle_energy()
                if H <= self.h_crit:
                    self.u = self.rho_u * self.u + self.beta1 * H + 0.15 * a_norm
                else:
                    self.u = self.rho_u * self.u + self.beta1 * self.h_crit - self.beta2 * ((H - self.h_crit) ** 2) + 0.15 * a_norm
                self.u = max(-3.0, min(3.0, self.u))
        elif self.family == 'novel_coupled_probe_A':
            self._verlet_pendulum_step(a_norm, damp=0.03)
            H = self.oracle_energy()
            self.u = (
                0.65 * self.u
                + self.probe_sign * self.probe_alpha * math.tanh(H - self.probe_h_shift)
                + self.probe_gamma * self.v * math.sin(self.q)
                + 0.18 * a_norm
            )
            self.u = max(-3.0, min(3.0, self.u))
        elif self.family == 'novel_coupled_probe_B_confirm':
            drag = 0.08 * self.v * abs(self.v)
            acc0 = -(self.omega0 ** 2) * math.sin(self.q) - drag + 0.50 * a_norm
            v_half = self.v + 0.5 * self.dt * acc0
            self.q = self.q + self.dt * v_half
            drag1 = 0.08 * v_half * abs(v_half)
            acc1 = -(self.omega0 ** 2) * math.sin(self.q) - drag1 + 0.50 * a_norm
            self.v = v_half + 0.5 * self.dt * acc1
            H = self.oracle_energy()
            self.u = (
                0.60 * self.u
                + 0.30 * math.cos(H) * self.probe_sign
                - 0.20 * (self.v ** 2) * math.tanh(self.u)
                + 0.22 * a_norm
            )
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
            self.q = max(-1.5, min(1.5, 0.72 * self.q + 0.28 * self.ep_sign * a_norm))
        elif self.family == 'nuisance_coupled':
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
    def restore(cls, d: Dict[str, Any]) -> 'ScalarWorldV23Next':
        w = cls.__new__(cls)
        for k, v in d.items():
            if k not in ('rng', 'arng'):
                setattr(w, k, list(v) if k == '_last_null' else v)
        w.rng = random.Random()
        w.rng.setstate(d['rng'])
        w.arng = random.Random()
        w.arng.setstate(d['arng'])
        return w


def counterfactual_action_fork_v23(
    world: ScalarWorldV23Next, a1: float, a2: float
) -> Tuple[List[float], List[float], int, int]:
    snap = world.export()
    w1 = ScalarWorldV23Next.restore(snap)
    w2 = ScalarWorldV23Next.restore(snap)
    o1, i1 = w1.step(a1)
    o2, i2 = w2.step(a2)
    return o1, o2, i1, i2
