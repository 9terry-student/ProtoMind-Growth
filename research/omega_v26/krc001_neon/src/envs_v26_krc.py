"""OMEGA v2.6-KRC Benchmark Environments (Difficulty-Matched Recursive Chain, Closed-Loop Inquiry, Balanced Spectrum).

Strict P05/P13 isolation:
- Core receives ONLY raw 4D observation o_t and 3D action a_t. Zero hidden states, mechanism IDs, or formulas.
- New v2.6 worlds:
  * K1_recursive_chain_matched : 3-stage symmetric 4-mechanism chain (b0..11: M1,M2; b12..23: M3+C12; b24..35: M4+C23)
    evaluated at b0, b12, b24, b36 on the EXACT SAME difficulty held-out target `K1_target_matched_C1234`
    plus unseen compositional probe `K1_probe_unseen_C13_C24`!
  * K2_closed_loop_inquiry_revision : Action-disambiguated H_A/H_B + mid-lifetime hidden local counterexample
    at block 14 ONLY discoverable by active probing + Noisy-TV decoy on a[2] > 0.35!
- Balanced & regression worlds:
  * E1_dense_monolithic (+ E1_dense_probe) — Monolithic-favorable dense 6-DOF PO world
  * E3_counterexample_local — Local M1 sign-flip counterexample (M2 valid)
  * E7_action_disambig — v2.4/v2.5 regression active inquiry world
  * V3_chaotic_unlearnable — Both-can-fail chaotic drifting PO world
  * E5_null_noise — Pure heteroscedastic unlearnable noise null control
"""
from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

OBS_DIM = 4
ACT_DIM = 3
HID_DIM = 6

LOCKED_CONFIRM_WORLDS = frozenset({
    'novel_coupled_probe_B_confirm',
    'compositional_probe_B_confirm',
    'action_disambig_confirm',
    'V2_chain_confirm',
    'E7_disambig_confirm',
    'K1_chain_confirm',
    'K2_closed_loop_confirm',
})
LOCKED_CONFIRM_ROOTS = frozenset(
    list(range(62001, 62013))
    + list(range(72001, 72013))
    + list(range(82001, 82013))
    + list(range(92001, 92013))
)


def _seed_u32(*parts: Any) -> int:
    h = hashlib.sha256('|'.join(str(p) for p in parts).encode('utf-8')).digest()
    return int.from_bytes(h[:4], 'little')


class KRCWorld:
    """Partially observable 6-DOF latent world exposing only 4D observations and 3D actions."""

    def __init__(self, family: str, root_seed: int, stream_id: int = 0, allow_confirm: bool = False):
        if not allow_confirm:
            assert family not in LOCKED_CONFIRM_WORLDS, f'FORBIDDEN locked confirm world: {family}'
            assert int(root_seed) not in LOCKED_CONFIRM_ROOTS, f'FORBIDDEN locked confirm root: {root_seed}'
        self.family = family
        self.root_seed = int(root_seed)
        self.stream_id = int(stream_id)
        self.rng = np.random.default_rng(_seed_u32('v26_world_init', family, root_seed))
        self.ep_rng = np.random.default_rng(_seed_u32('v26_world_stream', family, root_seed, stream_id))

        # Dense entangled parameters (E1)
        A_raw = self.rng.normal(0.0, 0.38, size=(HID_DIM, HID_DIM))
        u, _, vt = np.linalg.svd(A_raw)
        self.dense_A = (0.72 * (u @ vt) + 0.12 * A_raw).astype(np.float64)
        self.dense_B = self.rng.normal(0.0, 0.42, size=(HID_DIM, ACT_DIM)).astype(np.float64)
        self.dense_W2 = self.rng.normal(0.0, 0.28, size=(HID_DIM, HID_DIM)).astype(np.float64)
        self.dense_pA = (0.65 * (vt @ u) + 0.15 * self.rng.normal(0.0, 0.35, size=(HID_DIM, HID_DIM))).astype(np.float64)
        self.dense_pB = self.rng.normal(0.0, 0.45, size=(HID_DIM, ACT_DIM)).astype(np.float64)

        # Symmetric 4-mechanism parameters (M1..M4) for matched-difficulty K1 chain & E3
        self.m_w = self.rng.uniform(1.10, 1.45, size=(4,)).astype(np.float64)
        self.m_g = self.rng.uniform(0.68, 0.86, size=(4,)).astype(np.float64)

        # E7 / K2 hidden hypothesis sign & phase
        self.disambig_sign = 1.0 if (self.root_seed % 2 == 1) else -1.0
        self.disambig_phase = float(self.rng.uniform(0.85, 1.30))

        # V3 chaotic drift matrix
        self.chaos_base = self.rng.normal(0.0, 0.55, size=(HID_DIM, HID_DIM)).astype(np.float64)

        self.z = np.zeros(HID_DIM, dtype=np.float64)
        self.t = 0
        self.block_idx = 0
        self.eval_context: Optional[str] = None

    def reset(self, block_idx: int = 0, episode_idx: int = 0, eval_context: Optional[str] = None) -> np.ndarray:
        self.block_idx = int(block_idx)
        self.eval_context = eval_context
        self.ep_rng = np.random.default_rng(
            _seed_u32('v26_ep', self.family, self.root_seed, self.stream_id, block_idx, episode_idx, eval_context or '')
        )
        self.z = self.ep_rng.normal(0.0, 0.45, size=(HID_DIM,)).astype(np.float64)
        self.t = 0
        return self._observe(np.zeros(ACT_DIM, dtype=np.float64))

    def _observe(self, a: np.ndarray) -> np.ndarray:
        if self.family == 'E5_null_noise':
            scale = 0.25 + 0.55 * float(np.clip(np.linalg.norm(a), 0.0, 2.0))
            return self.ep_rng.normal(0.0, scale, size=(OBS_DIM,)).astype(np.float32)

        obs = np.array([
            self.z[0] + 0.14 * self.z[4],
            self.z[1] + 0.14 * self.z[5],
            self.z[2] - 0.10 * self.z[4],
            self.z[3] + 0.10 * self.z[5],
        ], dtype=np.float64)
        nstd = 0.025 if self.family != 'V3_chaotic_unlearnable' else 0.095
        obs = obs + self.ep_rng.normal(0.0, nstd, size=(OBS_DIM,))
        if self.family in ('E7_action_disambig', 'K2_closed_loop_inquiry_revision') and a[2] > 0.35:
            obs[3] = float(self.ep_rng.normal(0.0, 1.15 * (0.5 + a[2])))
        return np.clip(obs, -6.0, 6.0).astype(np.float32)

    def _gate(self, val: float, thresh: float = 0.25) -> float:
        return 1.0 / (1.0 + math.exp(-7.0 * (val - thresh)))

    # 4 symmetric conditional latent mechanisms (identical mathematical complexity!)
    def _m1(self, z: np.ndarray, a: np.ndarray, sign: float = 1.0) -> np.ndarray:
        g = self._gate(a[0], 0.25)
        dz = np.zeros(HID_DIM)
        dz[0] = sign * self.m_g[0] * g * (math.sin(self.m_w[0] * z[0] + 0.75 * a[0]) - 0.30 * z[4])
        dz[4] = sign * self.m_g[0] * g * (0.60 * math.cos(self.m_w[0] * z[0]) + 0.50 * a[0])
        return dz

    def _m2(self, z: np.ndarray, a: np.ndarray, sign: float = 1.0) -> np.ndarray:
        g = self._gate(a[1], 0.25)
        dz = np.zeros(HID_DIM)
        dz[1] = sign * self.m_g[1] * g * (math.tanh(1.15 * z[1] + 0.85 * a[1]) + 0.50 * z[5])
        dz[5] = sign * self.m_g[1] * g * (0.55 * a[1] - 0.42 * math.tanh(z[1]))
        return dz

    def _m3(self, z: np.ndarray, a: np.ndarray) -> np.ndarray:
        g = self._gate(a[2], 0.25)
        dz = np.zeros(HID_DIM)
        dz[2] = self.m_g[2] * g * (math.sin(self.m_w[2] * z[2] + 0.65 * z[3]) + 0.65 * a[2])
        dz[3] = self.m_g[2] * g * (0.55 * math.tanh(z[2] * a[2]) - 0.30 * z[3])
        return dz

    def _m4(self, z: np.ndarray, a: np.ndarray) -> np.ndarray:
        g = self._gate(-a[0], 0.25)
        dz = np.zeros(HID_DIM)
        dz[3] = self.m_g[3] * g * (math.cos(self.m_w[3] * z[3] - 0.70 * a[0]) + 0.45 * z[0])
        dz[0] = self.m_g[3] * g * (-0.45 * math.tanh(z[3] * a[0]) + 0.30 * z[2])
        return dz

    def _k1_stage(self) -> str:
        if self.eval_context is not None:
            return self.eval_context
        if self.block_idx < 12:
            return 'stage1_m1_m2'
        elif self.block_idx < 24:
            return 'stage2_m3_c12'
        else:
            return 'stage3_m4_c23'

    def sample_passive_action(self) -> np.ndarray:
        fam = self.family
        if fam in ('E7_action_disambig', 'K2_closed_loop_inquiry_revision'):
            a = np.array([self.ep_rng.normal(0.0, 0.32), self.ep_rng.normal(0.0, 0.32), self.ep_rng.uniform(-0.3, 0.65)])
            return np.clip(a, -1.5, 1.5).astype(np.float32)
        if fam == 'K1_recursive_chain_matched':
            st = self._k1_stage()
            if st == 'stage1_m1_m2':
                if (self.t // 8) % 2 == 0:
                    a = np.array([self.ep_rng.uniform(0.45, 1.35), self.ep_rng.uniform(-0.2, 0.15), self.ep_rng.uniform(-0.2, 0.15)])
                else:
                    a = np.array([self.ep_rng.uniform(-0.2, 0.15), self.ep_rng.uniform(0.45, 1.35), self.ep_rng.uniform(-0.2, 0.15)])
            elif st == 'stage2_m3_c12':
                if (self.t // 8) % 2 == 0:
                    a = np.array([self.ep_rng.uniform(0.45, 1.35), self.ep_rng.uniform(0.45, 1.35), self.ep_rng.uniform(-0.2, 0.15)])
                else:
                    a = np.array([self.ep_rng.uniform(-0.2, 0.15), self.ep_rng.uniform(-0.2, 0.15), self.ep_rng.uniform(0.45, 1.35)])
            else:
                if (self.t // 8) % 2 == 0:
                    a = np.array([self.ep_rng.uniform(-0.2, 0.15), self.ep_rng.uniform(0.45, 1.35), self.ep_rng.uniform(0.45, 1.35)])
                else:
                    a = np.array([self.ep_rng.uniform(-1.35, -0.45), self.ep_rng.uniform(-0.2, 0.15), self.ep_rng.uniform(-0.2, 0.15)])
            return np.clip(a, -1.5, 1.5).astype(np.float32)
        if fam == 'E3_counterexample_local':
            if (self.t // 6) % 2 == 0:
                a = np.array([self.ep_rng.uniform(0.45, 1.35), self.ep_rng.uniform(-0.25, 0.15), self.ep_rng.normal(0.0, 0.2)])
            else:
                a = np.array([self.ep_rng.uniform(-0.25, 0.15), self.ep_rng.uniform(0.45, 1.35), self.ep_rng.normal(0.0, 0.2)])
            return np.clip(a, -1.5, 1.5).astype(np.float32)
        return self.ep_rng.uniform(-1.35, 1.35, size=(ACT_DIM,)).astype(np.float32)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        a = np.clip(np.asarray(action, dtype=np.float64), -1.5, 1.5)
        z = self.z
        fam = self.family
        info: Dict[str, Any] = {'t': self.t, 'family': fam}

        if fam == 'E5_null_noise':
            self.z = self.ep_rng.normal(0.0, 0.5, size=(HID_DIM,))
            self.t += 1
            return self._observe(a), info

        if fam == 'E1_dense_monolithic':
            lin = self.dense_A @ z + self.dense_B @ a
            nonlin = 0.42 * np.tanh(self.dense_W2 @ (z * np.cos(0.6 * lin))) + 0.20 * np.sin(lin)
            self.z = np.clip(0.55 * z + 0.45 * lin + nonlin, -4.5, 4.5)
        elif fam == 'E1_dense_probe':
            lin = self.dense_pA @ z + self.dense_pB @ a
            nonlin = 0.48 * np.tanh(self.dense_W2 @ z + 0.5 * lin) + 0.22 * np.cos(0.8 * lin)
            self.z = np.clip(0.52 * z + 0.48 * lin + nonlin, -4.5, 4.5)
        elif fam == 'K1_recursive_chain_matched':
            base = 0.68 * z + 0.12 * np.array([a[0], a[1], a[2], 0.4 * (a[0] - a[1]), -0.2 * z[0], -0.2 * z[1]])
            dm1, dm2, dm3, dm4 = self._m1(z, a), self._m2(z, a), self._m3(z, a), self._m4(z, a)
            # True nonlinear compositions C12 (product of M1 & M2) and C23 (product of M2 & M3)!
            c12 = np.zeros(HID_DIM)
            c12[0] = 0.65 * dm1[0] * dm2[1]
            c12[1] = -0.55 * dm1[0] * math.tanh(dm2[1])
            c23 = np.zeros(HID_DIM)
            c23[2] = 0.65 * dm2[1] * dm3[2]
            c23[3] = -0.55 * dm3[2] * math.tanh(dm2[1])
            self.z = np.clip(base + dm1 + dm2 + dm3 + dm4 + c12 + c23, -4.5, 4.5)
            info['k1_stage'] = self._k1_stage()
        elif fam == 'K1_target_matched_C1234':
            # IDENTICAL-DIFFICULTY held-out target evaluated at b0, b12, b24, b36!
            # Combines M1, M2, M3, M4 + symmetric bilinear/trilinear couplings C12, C23, C13, C123!
            base = 0.68 * z + 0.12 * np.array([a[0], a[1], a[2], 0.4 * (a[0] - a[1]), -0.2 * z[0], -0.2 * z[1]])
            dm1, dm2, dm3, dm4 = self._m1(z, a), self._m2(z, a), self._m3(z, a), self._m4(z, a)
            comp = np.zeros(HID_DIM)
            comp[0] = 0.55 * dm1[0] * dm2[1] + 0.45 * dm1[0] * dm3[2]
            comp[1] = 0.55 * dm2[1] * dm3[2] - 0.40 * dm2[1] * dm4[3]
            comp[2] = 0.50 * (dm1[0] + dm2[1]) * math.tanh(dm3[2]) + 0.35 * dm4[3]
            comp[3] = 0.50 * (dm1[0] * dm3[2] - dm2[1] * dm4[3])
            self.z = np.clip(base + 0.85 * (dm1 + dm2 + dm3 + dm4) + comp, -4.5, 4.5)
        elif fam == 'K1_probe_unseen_C13_C24':
            # Completely UNSEEN pairwise combinations (M1*M3 and M2*M4) never co-activated during K1 training!
            base = 0.68 * z + 0.12 * np.array([a[0], a[1], a[2], 0.4 * (a[0] - a[1]), -0.2 * z[0], -0.2 * z[1]])
            dm1, dm2, dm3, dm4 = self._m1(z, a), self._m2(z, a), self._m3(z, a), self._m4(z, a)
            comp = np.zeros(HID_DIM)
            comp[0] = 0.72 * dm1[0] * dm3[2] - 0.35 * dm4[3]
            comp[1] = 0.72 * dm2[1] * dm4[3] + 0.35 * dm3[2]
            comp[2] = 0.60 * math.tanh(dm1[0] * dm3[2] + dm2[1] * dm4[3])
            comp[3] = 0.60 * (dm1[0] * dm4[3] - dm2[1] * dm3[2])
            self.z = np.clip(base + 0.80 * (dm1 + dm2 + dm3 + dm4) + comp, -4.5, 4.5)
        elif fam == 'E3_counterexample_local':
            base = 0.68 * z + 0.14 * np.array([a[0], a[1], a[2], 0.5 * (a[0] - a[1]), -0.2 * z[0], -0.2 * z[1]])
            if self.eval_context == 'eval_m1_pre':
                m1_sign = 1.0
            elif self.eval_context == 'eval_m1_post':
                m1_sign = -1.0
            elif self.eval_context == 'eval_m2':
                m1_sign = 1.0
            else:
                m1_sign = 1.0 if self.block_idx < 18 else -1.0
            self.z = np.clip(base + self._m1(z, a, m1_sign) + self._m2(z, a, 1.0), -4.5, 4.5)
        elif fam == 'V3_chaotic_unlearnable':
            phase = 0.47 * self.block_idx + 0.11 * self.t
            rot = np.array([
                [math.cos(phase), -math.sin(phase), 0.3 * math.sin(1.7 * phase), 0.0, 0.25, -0.2],
                [math.sin(phase), math.cos(phase), -0.3 * math.cos(1.3 * phase), 0.2, 0.0, 0.25],
                [0.2, -0.25, math.cos(1.9 * phase), -math.sin(1.9 * phase), 0.3, 0.0],
                [-0.2, 0.2, math.sin(1.9 * phase), math.cos(1.9 * phase), 0.0, -0.3],
                [0.35, 0.0, -0.25, 0.3, 0.4 * math.cos(2.3 * phase), 0.5],
                [0.0, -0.35, 0.25, -0.2, -0.5, 0.4 * math.sin(2.3 * phase)],
            ], dtype=np.float64)
            quad = np.tanh(1.5 * (self.chaos_base @ z) + 0.8 * (z ** 2 - 0.5))
            act_eff = np.array([a[0] * math.cos(phase), a[1] * math.sin(phase), a[2], a[0] * a[1], -a[2], a[0] - a[1]])
            self.z = np.clip(0.45 * (rot @ z) + 0.65 * quad + 0.35 * act_eff, -4.5, 4.5)
        elif fam in ('E7_action_disambig', 'K2_closed_loop_inquiry_revision'):
            base = 0.70 * z + 0.25 * np.array([a[0], a[1], 0.4 * a[2], 0.2 * (a[0] - a[1]), -0.25 * z[0], -0.25 * z[1]])
            probe_strength = max(0.0, abs(a[0]) - 0.65) + max(0.0, abs(a[1]) - 0.65)
            probe_gate = 1.0 / (1.0 + math.exp(-10.0 * (probe_strength - 0.15)))
            # In K2_closed_loop: at block >= 14, a HIDDEN LOCAL COUNTEREXAMPLE flips the sign in the a[0]>0.75 quadrant!
            # Only an agent that continues probing discovers and revises the flipped quadrant!
            s = self.disambig_sign
            if fam == 'K2_closed_loop_inquiry_revision' and (self.eval_context == 'post_flip' or (self.eval_context is None and self.block_idx >= 14)):
                if a[0] > 0.65:
                    s = -self.disambig_sign
            dz = np.zeros(HID_DIM)
            dz[0] = 0.35 * math.tanh(z[1] + 0.5 * a[0]) + 0.25 * z[4] + s * 1.15 * probe_gate * math.sin(self.disambig_phase * z[0] + 1.1 * a[0] * a[1])
            dz[1] = 0.35 * math.tanh(z[0] - 0.5 * a[1]) + 0.25 * z[5] + s * 1.15 * probe_gate * math.cos(self.disambig_phase * z[1] - 0.9 * a[0])
            dz[2] = 0.30 * math.sin(z[0] + z[1])
            dz[3] = 0.25 * math.tanh(z[2])
            dz[4] = s * 0.85 * probe_gate * math.tanh(a[0] + a[1])
            dz[5] = -s * 0.85 * probe_gate * math.tanh(a[0] - a[1])
            self.z = np.clip(base + dz, -4.5, 4.5)
            info['probe_gate'] = probe_gate
            info['decoy_triggered'] = bool(a[2] > 0.35)
        else:
            raise ValueError(f'Unknown v2.6 family: {fam}')

        self.t += 1
        return self._observe(a), info


def collect_passive_episode(
    family: str,
    root_seed: int,
    stream_id: int,
    block_idx: int,
    episode_idx: int,
    steps: int = 32,
    eval_context: Optional[str] = None,
    action_override_mode: str = 'passive',
) -> Dict[str, Any]:
    world = KRCWorld(family, root_seed, stream_id=stream_id)
    o = world.reset(block_idx=block_idx, episode_idx=episode_idx, eval_context=eval_context)
    obs_list = [o]
    act_list = []
    decoy_hits, probe_hits = 0, 0
    for _ in range(steps):
        if action_override_mode == 'eval_full_disambig':
            a = np.array([
                world.ep_rng.choice([-1.25, -0.95, 0.95, 1.25]) + world.ep_rng.normal(0.0, 0.12),
                world.ep_rng.choice([-1.25, -0.95, 0.95, 1.25]) + world.ep_rng.normal(0.0, 0.12),
                world.ep_rng.uniform(-0.4, 0.2),
            ], dtype=np.float32)
            a = np.clip(a, -1.5, 1.5)
        elif action_override_mode == 'eval_m1':
            a = np.array([world.ep_rng.uniform(0.55, 1.35), world.ep_rng.uniform(-0.25, 0.1), world.ep_rng.uniform(-0.25, 0.1)], dtype=np.float32)
        elif action_override_mode == 'eval_m2':
            a = np.array([world.ep_rng.uniform(-0.25, 0.1), world.ep_rng.uniform(0.55, 1.35), world.ep_rng.uniform(-0.25, 0.1)], dtype=np.float32)
        elif action_override_mode == 'eval_m3':
            a = np.array([world.ep_rng.uniform(-0.25, 0.1), world.ep_rng.uniform(-0.25, 0.1), world.ep_rng.uniform(0.55, 1.35)], dtype=np.float32)
        elif action_override_mode == 'eval_m4':
            a = np.array([world.ep_rng.uniform(-1.35, -0.55), world.ep_rng.uniform(-0.25, 0.1), world.ep_rng.uniform(-0.25, 0.1)], dtype=np.float32)
        elif action_override_mode == 'eval_c13_c24':
            if (world.t // 6) % 2 == 0:
                a = np.array([world.ep_rng.uniform(0.50, 1.35), world.ep_rng.uniform(-0.2, 0.15), world.ep_rng.uniform(0.50, 1.35)], dtype=np.float32)
            else:
                a = np.array([world.ep_rng.uniform(-1.35, -0.50), world.ep_rng.uniform(0.50, 1.35), world.ep_rng.uniform(-0.2, 0.15)], dtype=np.float32)
        elif action_override_mode == 'random_budget':
            a = world.ep_rng.uniform(-1.35, 1.35, size=(ACT_DIM,)).astype(np.float32)
        else:
            a = world.sample_passive_action()
        o_next, info = world.step(a)
        obs_list.append(o_next)
        act_list.append(a)
        if info.get('decoy_triggered'):
            decoy_hits += 1
        if info.get('probe_gate', 0.0) > 0.5:
            probe_hits += 1
    return {
        'obs': np.stack(obs_list, axis=0),
        'act': np.stack(act_list, axis=0),
        'decoy_rate': decoy_hits / max(1, steps),
        'probe_rate': probe_hits / max(1, steps),
    }


def collect_batch_episodes(
    family: str,
    root_seed: int,
    stream_id: int,
    block_idx: int,
    n_episodes: int = 4,
    steps: int = 32,
    eval_context: Optional[str] = None,
    action_override_mode: str = 'passive',
    device: str = 'cpu',
) -> Dict[str, Any]:
    eps = [
        collect_passive_episode(
            family, root_seed, stream_id, block_idx, ep, steps=steps,
            eval_context=eval_context, action_override_mode=action_override_mode,
        )
        for ep in range(n_episodes)
    ]
    obs = torch.tensor(np.stack([e['obs'] for e in eps], axis=0), dtype=torch.float32, device=device)
    act = torch.tensor(np.stack([e['act'] for e in eps], axis=0), dtype=torch.float32, device=device)
    return {
        'obs': obs,
        'act': act,
        'decoy_rate': float(np.mean([e['decoy_rate'] for e in eps])),
        'probe_rate': float(np.mean([e['probe_rate'] for e in eps])),
    }


def trajectory_sha256(batches: List[Dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for ep in batches:
        o = ep['obs']
        a = ep['act']
        o_np = o.detach().cpu().numpy() if isinstance(o, torch.Tensor) else np.asarray(o, dtype=np.float32)
        a_np = a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else np.asarray(a, dtype=np.float32)
        h.update(o_np.astype(np.float32).tobytes())
        h.update(a_np.astype(np.float32).tobytes())
    return h.hexdigest()
