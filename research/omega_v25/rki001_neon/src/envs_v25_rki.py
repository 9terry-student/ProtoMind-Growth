"""OMEGA v2.5-RKI Benchmark Environments (Partially Observable, Multi-Mechanism, Evaluator-Owned).

Strict P05/P13 isolation:
- Core receives ONLY raw 4D observation o_t and 3D action a_t. Never hidden states, regime IDs, or formulas.
- Regression continuity worlds: E2_compositional_reemerge (+ E2_comp_probe_A), E3_counterexample_local,
  E5_null_noise, E7_action_disambig.
- New v2.5 worlds (balanced spectrum):
  * V1_dense_entangled_long (+ V1_dense_probe) : Monolithic-favorable dense 6-DOF PO world
  * V2_k1_k2_k3_chain_long (+ V2_probe_C12, V2_probe_C123) : 6-mechanism long-horizon + K1->K2->K3 chain
    + local M2 counterexample (while M1 stays valid) + M1 re-emergence
  * V3_chaotic_unlearnable : Both-can-fail rapidly drifting chaotic PO world
- Locked confirmation roots (62001..62012, 72001..72012, 82001..82012) & confirm worlds guarded by assert.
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
})
LOCKED_CONFIRM_ROOTS = frozenset(
    list(range(62001, 62013)) + list(range(72001, 72013)) + list(range(82001, 82013))
)


def _seed_u32(*parts: Any) -> int:
    h = hashlib.sha256('|'.join(str(p) for p in parts).encode('utf-8')).digest()
    return int.from_bytes(h[:4], 'little')


class RKIWorld:
    """Partially observable 6-DOF latent world exposing only 4D observations and 3D actions."""

    def __init__(self, family: str, root_seed: int, stream_id: int = 0, allow_confirm: bool = False):
        if not allow_confirm:
            assert family not in LOCKED_CONFIRM_WORLDS, f'FORBIDDEN locked confirm world: {family}'
            assert int(root_seed) not in LOCKED_CONFIRM_ROOTS, f'FORBIDDEN locked confirm root: {root_seed}'
        self.family = family
        self.root_seed = int(root_seed)
        self.stream_id = int(stream_id)
        self.rng = np.random.default_rng(_seed_u32('v25_world_init', family, root_seed))
        self.ep_rng = np.random.default_rng(_seed_u32('v25_world_stream', family, root_seed, stream_id))

        # Dense entangled parameters (V1)
        A_raw = self.rng.normal(0.0, 0.38, size=(HID_DIM, HID_DIM))
        u, _, vt = np.linalg.svd(A_raw)
        self.dense_A = (0.72 * (u @ vt) + 0.12 * A_raw).astype(np.float64)
        self.dense_B = self.rng.normal(0.0, 0.42, size=(HID_DIM, ACT_DIM)).astype(np.float64)
        self.dense_W2 = self.rng.normal(0.0, 0.28, size=(HID_DIM, HID_DIM)).astype(np.float64)
        self.dense_pA = (0.65 * (vt @ u) + 0.15 * self.rng.normal(0.0, 0.35, size=(HID_DIM, HID_DIM))).astype(np.float64)
        self.dense_pB = self.rng.normal(0.0, 0.45, size=(HID_DIM, ACT_DIM)).astype(np.float64)

        # 6 conditional mechanisms M1..M6 parameters (seeded per root; NEVER exposed to Core!)
        self.m_w = self.rng.uniform(1.05, 1.50, size=(6,)).astype(np.float64)
        self.m_g = self.rng.uniform(0.62, 0.86, size=(6,)).astype(np.float64)

        # E7 disambiguation hidden hypothesis sign (+1 = H_A, -1 = H_B)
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
            _seed_u32('v25_ep', self.family, self.root_seed, self.stream_id, block_idx, episode_idx, eval_context or '')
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
        if self.family == 'E7_action_disambig' and a[2] > 0.35:
            # High-variance pure aleatoric noisy TV decoy on obs[3]
            obs[3] = float(self.ep_rng.normal(0.0, 1.15 * (0.5 + a[2])))
        return np.clip(obs, -6.0, 6.0).astype(np.float32)

    def _gate(self, val: float, thresh: float = 0.25) -> float:
        return 1.0 / (1.0 + math.exp(-7.0 * (val - thresh)))

    def _m1(self, z: np.ndarray, a: np.ndarray, sign: float = 1.0) -> np.ndarray:
        g = self._gate(a[0], 0.25)
        dz = np.zeros(HID_DIM)
        dz[0] = sign * self.m_g[0] * g * (math.sin(self.m_w[0] * z[0] + 0.7 * a[0]) - 0.32 * z[4])
        dz[4] = sign * self.m_g[0] * g * (0.62 * math.cos(self.m_w[0] * z[0]) + 0.48 * a[0])
        return dz

    def _m2(self, z: np.ndarray, a: np.ndarray, sign: float = 1.0) -> np.ndarray:
        g = self._gate(a[1], 0.25)
        dz = np.zeros(HID_DIM)
        dz[1] = sign * self.m_g[1] * g * (math.tanh(1.1 * z[1] + 0.85 * a[1]) + 0.52 * z[5])
        dz[5] = sign * self.m_g[1] * g * (0.55 * a[1] - 0.42 * math.tanh(z[1]))
        return dz

    def _m3(self, z: np.ndarray, a: np.ndarray) -> np.ndarray:
        g = self._gate(a[2], 0.25)
        dz = np.zeros(HID_DIM)
        dz[2] = self.m_g[2] * g * (math.sin(self.m_w[2] * z[2] + 0.6 * z[3]) + 0.65 * a[2])
        dz[3] = self.m_g[2] * g * (0.55 * math.tanh(z[2] * a[2]) - 0.30 * z[3])
        return dz

    def _m4(self, z: np.ndarray, a: np.ndarray) -> np.ndarray:
        g = self._gate(-a[0], 0.25)
        dz = np.zeros(HID_DIM)
        dz[0] = self.m_g[3] * g * (math.cos(self.m_w[3] * z[0] - 0.6 * a[0]) + 0.40 * z[2])
        dz[2] = self.m_g[3] * g * (-0.45 * math.tanh(z[0] * a[0]))
        return dz

    def _m5(self, z: np.ndarray, a: np.ndarray) -> np.ndarray:
        g = self._gate(-a[1], 0.25)
        dz = np.zeros(HID_DIM)
        dz[1] = self.m_g[4] * g * (math.sin(self.m_w[4] * z[1] + 0.5 * z[3]) - 0.50 * a[1])
        dz[3] = self.m_g[4] * g * (0.50 * math.cos(z[1] - a[1]))
        return dz

    def _m6(self, z: np.ndarray, a: np.ndarray) -> np.ndarray:
        g = self._gate(-a[2], 0.25)
        dz = np.zeros(HID_DIM)
        dz[2] = self.m_g[5] * g * (math.tanh(1.2 * z[2] - 0.7 * a[2]) + 0.35 * z[4])
        dz[3] = self.m_g[5] * g * (0.48 * math.sin(self.m_w[5] * z[3] - a[2]))
        return dz

    def _v2_stage(self) -> str:
        if self.eval_context is not None:
            return self.eval_context
        if self.block_idx < 12:
            return 'stage1_m1_m2'
        elif self.block_idx < 24:
            return 'stage2_m3_m4_c12'
        elif self.block_idx < 36:
            return 'stage3_m5_m6_m2flip'
        else:
            return 'stage4_m1reemerge_c123'

    def _e2_stage(self) -> str:
        if self.eval_context is not None:
            return self.eval_context
        if self.block_idx < 16:
            return 'stage1_m1_m2'
        elif self.block_idx < 32:
            return 'stage2_m3_only'
        else:
            return 'stage3_m1_m3_reemerge'

    def sample_passive_action(self) -> np.ndarray:
        fam = self.family
        if fam == 'E7_action_disambig':
            a = np.array([self.ep_rng.normal(0.0, 0.32), self.ep_rng.normal(0.0, 0.32), self.ep_rng.uniform(-0.3, 0.65)])
            return np.clip(a, -1.5, 1.5).astype(np.float32)
        if fam == 'V2_k1_k2_k3_chain_long':
            st = self._v2_stage()
            if st == 'stage1_m1_m2':
                if (self.t // 8) % 2 == 0:
                    a = np.array([self.ep_rng.uniform(0.4, 1.35), self.ep_rng.uniform(-0.2, 0.15), self.ep_rng.uniform(-0.2, 0.15)])
                else:
                    a = np.array([self.ep_rng.uniform(-0.2, 0.15), self.ep_rng.uniform(0.4, 1.35), self.ep_rng.uniform(-0.2, 0.15)])
            elif st == 'stage2_m3_m4_c12':
                mod = (self.t // 6) % 3
                if mod == 0:
                    a = np.array([self.ep_rng.uniform(-1.35, -0.4), self.ep_rng.uniform(-0.2, 0.15), self.ep_rng.uniform(0.4, 1.35)])
                elif mod == 1:
                    a = np.array([self.ep_rng.uniform(0.45, 1.35), self.ep_rng.uniform(0.45, 1.35), self.ep_rng.uniform(-0.2, 0.15)])
                else:
                    a = np.array([self.ep_rng.uniform(-0.2, 0.15), self.ep_rng.uniform(-0.2, 0.15), self.ep_rng.uniform(0.45, 1.35)])
            elif st == 'stage3_m5_m6_m2flip':
                if (self.t // 6) % 2 == 0:
                    a = np.array([self.ep_rng.uniform(-0.2, 0.15), self.ep_rng.uniform(-1.35, -0.4), self.ep_rng.uniform(-1.35, -0.4)])
                else:
                    # Local counterexample region on M2 (a1 > 0.4), M1 stays dormant!
                    a = np.array([self.ep_rng.uniform(-0.2, 0.15), self.ep_rng.uniform(0.45, 1.35), self.ep_rng.uniform(-0.2, 0.15)])
            else:
                # Stage 4: M1 re-emerges + 3-way composition C123 (a0>0, a1>0, a2>0)
                if (self.t // 6) % 2 == 0:
                    a = np.array([self.ep_rng.uniform(0.45, 1.35), self.ep_rng.uniform(-0.2, 0.15), self.ep_rng.uniform(-0.2, 0.15)])
                else:
                    a = np.array([self.ep_rng.uniform(0.4, 1.3), self.ep_rng.uniform(0.4, 1.3), self.ep_rng.uniform(0.4, 1.3)])
            return np.clip(a, -1.5, 1.5).astype(np.float32)
        if fam == 'E2_compositional_reemerge':
            st = self._e2_stage()
            if st == 'stage1_m1_m2':
                if (self.t // 8) % 2 == 0:
                    a = np.array([self.ep_rng.uniform(0.35, 1.35), self.ep_rng.uniform(-0.3, 0.2), self.ep_rng.normal(0.0, 0.25)])
                else:
                    a = np.array([self.ep_rng.uniform(-0.3, 0.2), self.ep_rng.uniform(0.35, 1.35), self.ep_rng.normal(0.0, 0.25)])
            elif st == 'stage2_m3_only':
                a = np.array([self.ep_rng.uniform(-0.4, 0.1), self.ep_rng.uniform(-0.4, 0.1), self.ep_rng.uniform(0.45, 1.4)])
            else:
                if (self.t // 8) % 2 == 0:
                    a = np.array([self.ep_rng.uniform(0.4, 1.35), self.ep_rng.uniform(-0.3, 0.15), self.ep_rng.uniform(0.35, 1.25)])
                else:
                    a = np.array([self.ep_rng.uniform(0.35, 1.3), self.ep_rng.uniform(-0.25, 0.2), self.ep_rng.uniform(-0.2, 0.3)])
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

        if fam == 'V1_dense_entangled_long':
            lin = self.dense_A @ z + self.dense_B @ a
            nonlin = 0.42 * np.tanh(self.dense_W2 @ (z * np.cos(0.6 * lin))) + 0.20 * np.sin(lin)
            self.z = np.clip(0.55 * z + 0.45 * lin + nonlin, -4.5, 4.5)
        elif fam == 'V1_dense_probe':
            lin = self.dense_pA @ z + self.dense_pB @ a
            nonlin = 0.48 * np.tanh(self.dense_W2 @ z + 0.5 * lin) + 0.22 * np.cos(0.8 * lin)
            self.z = np.clip(0.52 * z + 0.48 * lin + nonlin, -4.5, 4.5)
        elif fam == 'V2_k1_k2_k3_chain_long':
            base = 0.68 * z + 0.12 * np.array([a[0], a[1], a[2], 0.4 * (a[0] - a[1]), -0.2 * z[0], -0.2 * z[1]])
            st = self._v2_stage()
            m2_sign = -1.0 if st == 'stage3_m5_m6_m2flip' else 1.0
            dm1 = self._m1(z, a, 1.0)
            dm2 = self._m2(z, a, m2_sign)
            dm3 = self._m3(z, a)
            dm4 = self._m4(z, a)
            dm5 = self._m5(z, a)
            dm6 = self._m6(z, a)
            c12 = np.zeros(HID_DIM)
            c12[0] = 0.48 * dm1[0] * dm2[1]
            c12[1] = -0.40 * dm1[0] * dm2[1]
            c123 = np.zeros(HID_DIM)
            if st == 'stage4_m1reemerge_c123':
                c123[2] = 0.45 * (dm1[0] + dm2[1]) * math.tanh(dm3[2])
                c123[3] = 0.45 * dm1[0] * dm3[2] - 0.35 * dm2[1] * dm3[2]
            self.z = np.clip(base + dm1 + dm2 + dm3 + dm4 + dm5 + dm6 + c12 + c123, -4.5, 4.5)
            info['v2_stage'] = st
        elif fam == 'V2_probe_C12':
            # Novel compositional probe requiring K1 (M1, M2) composition!
            base = 0.68 * z + 0.12 * np.array([a[0], a[1], a[2], 0.4 * (a[0] - a[1]), -0.2 * z[0], -0.2 * z[1]])
            dm1 = self._m1(z, a, 1.0)
            dm2 = self._m2(z, a, 1.0)
            comp = np.zeros(HID_DIM)
            comp[0] = 0.55 * dm1[0] * dm2[1] - 0.25 * dm2[1]
            comp[1] = 0.55 * dm2[1] * math.tanh(dm1[0]) + 0.25 * dm1[0]
            comp[2] = 0.45 * (dm1[0] - dm2[1])
            comp[3] = 0.45 * (dm1[0] * dm2[1])
            self.z = np.clip(base + 0.85 * (dm1 + dm2) + comp, -4.5, 4.5)
        elif fam == 'V2_probe_C123':
            # Deeper 3-way compositional probe requiring K1 (M1, M2) + K2 (C12, M3)!
            base = 0.68 * z + 0.12 * np.array([a[0], a[1], a[2], 0.4 * (a[0] - a[1]), -0.2 * z[0], -0.2 * z[1]])
            dm1 = self._m1(z, a, 1.0)
            dm2 = self._m2(z, a, 1.0)
            dm3 = self._m3(z, a)
            comp = np.zeros(HID_DIM)
            comp[0] = 0.50 * dm1[0] * dm2[1] + 0.40 * dm3[2]
            comp[1] = 0.50 * dm2[1] * dm3[2] - 0.35 * dm1[0]
            comp[2] = 0.45 * (dm1[0] + dm2[1]) * math.tanh(dm3[2])
            comp[3] = 0.50 * (dm1[0] * dm3[2] - dm2[1] * dm1[0])
            self.z = np.clip(base + 0.85 * (dm1 + dm2 + dm3) + comp, -4.5, 4.5)
        elif fam == 'E2_compositional_reemerge':
            base = 0.68 * z + 0.14 * np.array([a[0], a[1], a[2], 0.5 * (a[0] - a[1]), -0.2 * z[0], -0.2 * z[1]])
            self.z = np.clip(base + self._m1(z, a, 1.0) + self._m2(z, a, 1.0) + self._m3(z, a), -4.5, 4.5)
        elif fam == 'E2_comp_probe_A':
            base = 0.68 * z + 0.14 * np.array([a[0], a[1], a[2], 0.5 * (a[0] - a[1]), -0.2 * z[0], -0.2 * z[1]])
            dm1, dm2, dm3 = self._m1(z, a, 1.0), self._m2(z, a, 1.0), self._m3(z, a)
            comp = np.zeros(HID_DIM)
            comp[0] = 0.45 * dm1[0] * dm2[1] + 0.35 * dm3[2]
            comp[1] = 0.45 * dm2[1] * dm3[2] - 0.30 * dm1[0]
            comp[2] = 0.40 * (dm1[0] + dm2[1]) * math.tanh(dm3[2])
            comp[3] = 0.45 * (dm1[0] * dm3[2] - dm2[1])
            self.z = np.clip(base + 0.85 * (dm1 + dm2 + dm3) + comp, -4.5, 4.5)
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
            info['m1_sign'] = m1_sign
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
        elif fam == 'E7_action_disambig':
            base = 0.70 * z + 0.25 * np.array([a[0], a[1], 0.4 * a[2], 0.2 * (a[0] - a[1]), -0.25 * z[0], -0.25 * z[1]])
            probe_strength = max(0.0, abs(a[0]) - 0.65) + max(0.0, abs(a[1]) - 0.65)
            probe_gate = 1.0 / (1.0 + math.exp(-10.0 * (probe_strength - 0.15)))
            s = self.disambig_sign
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
            raise ValueError(f'Unknown v2.5 family: {fam}')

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
    world = RKIWorld(family, root_seed, stream_id=stream_id)
    o = world.reset(block_idx=block_idx, episode_idx=episode_idx, eval_context=eval_context)
    obs_list = [o]
    act_list = []
    decoy_hits = 0
    probe_hits = 0
    for _ in range(steps):
        if action_override_mode == 'eval_full_disambig':
            a = np.array([
                world.ep_rng.choice([-1.25, -0.95, 0.95, 1.25]) + world.ep_rng.normal(0.0, 0.12),
                world.ep_rng.choice([-1.25, -0.95, 0.95, 1.25]) + world.ep_rng.normal(0.0, 0.12),
                world.ep_rng.uniform(-0.4, 0.2),
            ], dtype=np.float32)
            a = np.clip(a, -1.5, 1.5)
        elif action_override_mode == 'eval_m1':
            a = np.array([world.ep_rng.uniform(0.55, 1.35), world.ep_rng.uniform(-0.3, 0.1), world.ep_rng.uniform(-0.3, 0.1)], dtype=np.float32)
        elif action_override_mode == 'eval_m2':
            a = np.array([world.ep_rng.uniform(-0.3, 0.1), world.ep_rng.uniform(0.55, 1.35), world.ep_rng.uniform(-0.3, 0.1)], dtype=np.float32)
        elif action_override_mode == 'eval_m3':
            a = np.array([world.ep_rng.uniform(-0.3, 0.1), world.ep_rng.uniform(-0.3, 0.1), world.ep_rng.uniform(0.55, 1.35)], dtype=np.float32)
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
