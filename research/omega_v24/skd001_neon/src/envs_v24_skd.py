"""OMEGA v2.4-SKD Benchmark Environments (Partially Observable, Multi-DOF, Evaluator-Owned).

Strict P05/P13 isolation:
- Core NEVER receives hidden latent states, regime IDs, mechanism IDs, or oracle formulas.
- Core ONLY observes raw observation vector o_t in R^4 and submits/observes action a_t in R^3.
- Includes:
  * E1_monolithic_dense       : Smooth globally entangled 6-DOF PO dynamics (Monolithic-favorable)
  * E1_dense_novel_probe      : Novel globally entangled probe for E1
  * E2_compositional_reemerge : 3-stage conditional mechanisms M1..M3 + Stage-1 re-emergence (SKD-favorable)
  * E2_comp_probe_A           : DEV unseen compositional probe combining M1, M2, M3 nonlinearly
  * compositional_probe_B_confirm : LOCKED confirmation unseen composition (guarded)
  * E3_counterexample_local   : M1 + M2 followed by LOCAL sign-flip counterexample ONLY in M1 context
  * E4_hard_chaotic_drift     : Rapidly drifting chaotic PO world (Both-can-fail stress test)
  * E5_null_noise             : Pure heteroscedastic unlearnable noise (Null control)
  * E6_reg_coupled_e3         : Regression continuity world (coupled_e3 embedded in 4D PO interface)
  * E7_action_disambig        : Action-disambiguated competing hypotheses H_A vs H_B + noisy TV decoy
  * action_disambig_confirm   : LOCKED confirmation variant (guarded)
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
})
LOCKED_CONFIRM_ROOTS = frozenset(list(range(62001, 62013)) + list(range(72001, 72013)))


def _seed_u32(*parts: Any) -> int:
    h = hashlib.sha256('|'.join(str(p) for p in parts).encode('utf-8')).digest()
    return int.from_bytes(h[:4], 'little')


class LatentMechanismWorld:
    """Partially observable 6-DOF latent world exposing only 4D observations and 3D actions."""

    def __init__(self, family: str, root_seed: int, stream_id: int = 0, allow_confirm: bool = False):
        if not allow_confirm:
            assert family not in LOCKED_CONFIRM_WORLDS, f'FORBIDDEN locked confirm world: {family}'
            assert int(root_seed) not in LOCKED_CONFIRM_ROOTS, f'FORBIDDEN locked confirm root: {root_seed}'
        self.family = family
        self.root_seed = int(root_seed)
        self.stream_id = int(stream_id)
        self.rng = np.random.default_rng(_seed_u32('world_init', family, root_seed))
        self.ep_rng = np.random.default_rng(_seed_u32('world_stream', family, root_seed, stream_id))

        # Generate per-root deterministic hidden parameters (NEVER exposed to Core)
        # Shared orthogonal mixing for E1 dense world
        A_raw = self.rng.normal(0.0, 0.38, size=(HID_DIM, HID_DIM))
        u, _, vt = np.linalg.svd(A_raw)
        self.dense_A = (0.72 * (u @ vt) + 0.12 * A_raw).astype(np.float64)
        self.dense_B = self.rng.normal(0.0, 0.42, size=(HID_DIM, ACT_DIM)).astype(np.float64)
        self.dense_W2 = self.rng.normal(0.0, 0.28, size=(HID_DIM, HID_DIM)).astype(np.float64)
        self.dense_probe_A = (0.65 * (vt @ u) + 0.15 * self.rng.normal(0.0, 0.35, size=(HID_DIM, HID_DIM))).astype(np.float64)
        self.dense_probe_B = self.rng.normal(0.0, 0.45, size=(HID_DIM, ACT_DIM)).astype(np.float64)

        # Compositional mechanisms M1, M2, M3, M4 parameters (root-seeded random frequencies/couplings)
        self.m1_w = float(self.rng.uniform(1.05, 1.45))
        self.m1_gain = float(self.rng.uniform(0.65, 0.85))
        self.m2_gain = float(self.rng.uniform(0.60, 0.82))
        self.m2_couple = float(self.rng.uniform(0.45, 0.65))
        self.m3_gain = float(self.rng.uniform(0.65, 0.88))
        self.m3_freq = float(self.rng.uniform(1.15, 1.55))
        self.m4_gain = float(self.rng.uniform(0.55, 0.78))

        # E7 Action-disambiguation hidden hypothesis sign (+1 = H_A, -1 = H_B)
        self.disambig_sign = 1.0 if (self.root_seed % 2 == 1) else -1.0
        self.disambig_phase = float(self.rng.uniform(0.8, 1.3))

        # E4 Chaotic drift base matrix
        self.chaos_base = self.rng.normal(0.0, 0.55, size=(HID_DIM, HID_DIM)).astype(np.float64)

        # Hidden state z in R^6
        self.z = np.zeros(HID_DIM, dtype=np.float64)
        self.t = 0
        self.block_idx = 0

    def reset(self, block_idx: int = 0, episode_idx: int = 0, eval_context: Optional[str] = None) -> np.ndarray:
        self.block_idx = int(block_idx)
        self.eval_context = eval_context
        self.ep_rng = np.random.default_rng(
            _seed_u32('ep', self.family, self.root_seed, self.stream_id, block_idx, episode_idx, eval_context or '')
        )
        self.z = self.ep_rng.normal(0.0, 0.45, size=(HID_DIM,)).astype(np.float64)
        self.t = 0
        return self._observe(np.zeros(ACT_DIM, dtype=np.float64))

    def _observe(self, action: np.ndarray) -> np.ndarray:
        """Partial observation: 4D noisy projection of 6D latent state (z[4], z[5] are hidden!)."""
        if self.family == 'E5_null_noise':
            scale = 0.25 + 0.55 * float(np.clip(np.linalg.norm(action), 0.0, 2.0))
            return self.ep_rng.normal(0.0, scale, size=(OBS_DIM,)).astype(np.float32)

        obs = np.array([
            self.z[0] + 0.15 * self.z[4],
            self.z[1] + 0.15 * self.z[5],
            self.z[2] - 0.10 * self.z[4],
            self.z[3] + 0.10 * self.z[5],
        ], dtype=np.float64)
        noise_std = 0.025 if self.family != 'E4_hard_chaotic_drift' else 0.09
        obs = obs + self.ep_rng.normal(0.0, noise_std, size=(OBS_DIM,))
        if self.family == 'E7_action_disambig':
            # Noisy TV decoy on obs[3] whenever action[2] > 0.35!
            if action[2] > 0.35:
                obs[3] = float(self.ep_rng.normal(0.0, 1.15 * (0.5 + action[2])))
        return np.clip(obs, -6.0, 6.0).astype(np.float32)

    def sample_passive_action(self) -> np.ndarray:
        """Exogenous passive action stream (never leaks regime IDs)."""
        if self.family == 'E7_action_disambig':
            # Passive actions stay mostly small in a0, a1 (hard to disambiguate H_A vs H_B)
            # and occasionally poke decoy a2.
            a = np.array([
                self.ep_rng.normal(0.0, 0.32),
                self.ep_rng.normal(0.0, 0.32),
                self.ep_rng.uniform(-0.3, 0.65),
            ], dtype=np.float64)
            return np.clip(a, -1.5, 1.5).astype(np.float32)
        if self.family == 'E2_compositional_reemerge':
            ctx = self._e2_active_context()
            if ctx == 'stage1_m1_m2':
                # Smoothly visits M1 (a0 > 0) and M2 (a1 > 0) regions
                if (self.t // 8) % 2 == 0:
                    a = np.array([self.ep_rng.uniform(0.35, 1.35), self.ep_rng.uniform(-0.3, 0.2), self.ep_rng.normal(0.0, 0.25)])
                else:
                    a = np.array([self.ep_rng.uniform(-0.3, 0.2), self.ep_rng.uniform(0.35, 1.35), self.ep_rng.normal(0.0, 0.25)])
                return np.clip(a, -1.5, 1.5).astype(np.float32)
            elif ctx == 'stage2_m3_only':
                # Visits M3 region (a2 > 0.35), M1/M2 context inactive!
                a = np.array([self.ep_rng.uniform(-0.4, 0.1), self.ep_rng.uniform(-0.4, 0.1), self.ep_rng.uniform(0.45, 1.4)])
                return np.clip(a, -1.5, 1.5).astype(np.float32)
            else:
                # Stage 3: M1 re-emerges alongside M3 (a0 > 0.35 and/or a2 > 0.35)
                if (self.t // 8) % 2 == 0:
                    a = np.array([self.ep_rng.uniform(0.4, 1.35), self.ep_rng.uniform(-0.3, 0.15), self.ep_rng.uniform(0.35, 1.25)])
                else:
                    a = np.array([self.ep_rng.uniform(0.35, 1.3), self.ep_rng.uniform(-0.25, 0.2), self.ep_rng.uniform(-0.2, 0.3)])
                return np.clip(a, -1.5, 1.5).astype(np.float32)
        if self.family == 'E3_counterexample_local':
            if (self.t // 6) % 2 == 0:
                a = np.array([self.ep_rng.uniform(0.4, 1.35), self.ep_rng.uniform(-0.25, 0.15), self.ep_rng.normal(0.0, 0.2)])
            else:
                a = np.array([self.ep_rng.uniform(-0.25, 0.15), self.ep_rng.uniform(0.4, 1.35), self.ep_rng.normal(0.0, 0.2)])
            return np.clip(a, -1.5, 1.5).astype(np.float32)
        # Default broad smooth action stream (including probes, E1, E4, E5, E6)
        a = self.ep_rng.uniform(-1.35, 1.35, size=(ACT_DIM,))
        return a.astype(np.float32)

    def _e2_active_context(self) -> str:
        if self.eval_context is not None:
            return self.eval_context
        if self.block_idx < 16:
            return 'stage1_m1_m2'
        elif self.block_idx < 32:
            return 'stage2_m3_only'
        else:
            return 'stage3_m1_m3_reemerge'

    def _mech_m1(self, z: np.ndarray, a: np.ndarray, sign: float = 1.0) -> np.ndarray:
        """Mechanism M1: Nonlinear rotational/oscillatory coupling active when a[0] > 0.25."""
        gate = 1.0 / (1.0 + math.exp(-7.0 * (a[0] - 0.25)))
        dz = np.zeros(HID_DIM, dtype=np.float64)
        dz[0] = sign * self.m1_gain * gate * (math.sin(self.m1_w * z[0] + 0.7 * a[0]) - 0.35 * z[4])
        dz[4] = sign * self.m1_gain * gate * (0.65 * math.cos(self.m1_w * z[0]) + 0.50 * a[0])
        return dz

    def _mech_m2(self, z: np.ndarray, a: np.ndarray) -> np.ndarray:
        """Mechanism M2: Saturating cross-channel spring active when a[1] > 0.25."""
        gate = 1.0 / (1.0 + math.exp(-7.0 * (a[1] - 0.25)))
        dz = np.zeros(HID_DIM, dtype=np.float64)
        dz[1] = self.m2_gain * gate * (math.tanh(1.1 * z[1] + 0.85 * a[1]) + self.m2_couple * z[5])
        dz[5] = self.m2_gain * gate * (0.55 * a[1] - 0.45 * math.tanh(z[1]))
        return dz

    def _mech_m3(self, z: np.ndarray, a: np.ndarray) -> np.ndarray:
        """Mechanism M3: Bilinear phase-modulated drift active when a[2] > 0.25."""
        gate = 1.0 / (1.0 + math.exp(-7.0 * (a[2] - 0.25)))
        dz = np.zeros(HID_DIM, dtype=np.float64)
        dz[2] = self.m3_gain * gate * (math.sin(self.m3_freq * z[2] + 0.6 * z[3]) + 0.65 * a[2])
        dz[3] = self.m3_gain * gate * (0.55 * math.tanh(z[2] * a[2]) - 0.30 * z[3])
        return dz

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        a = np.clip(np.asarray(action, dtype=np.float64), -1.5, 1.5)
        z = self.z
        fam = self.family
        info: Dict[str, Any] = {'t': self.t, 'family': fam}

        if fam == 'E5_null_noise':
            self.z = self.ep_rng.normal(0.0, 0.5, size=(HID_DIM,))
            self.t += 1
            return self._observe(a), info

        if fam == 'E1_monolithic_dense':
            # Globally entangled smooth nonlinear 6-DOF transition (every dim couples to every dim)
            lin = self.dense_A @ z + self.dense_B @ a
            nonlin = 0.42 * np.tanh(self.dense_W2 @ (z * np.cos(0.6 * lin))) + 0.20 * np.sin(lin)
            self.z = np.clip(0.55 * z + 0.45 * lin + nonlin, -4.5, 4.5)
        elif fam == 'E1_dense_novel_probe':
            lin = self.dense_probe_A @ z + self.dense_probe_B @ a
            nonlin = 0.48 * np.tanh(self.dense_W2 @ z + 0.5 * lin) + 0.22 * np.cos(0.8 * lin)
            self.z = np.clip(0.52 * z + 0.48 * lin + nonlin, -4.5, 4.5)
        elif fam == 'E2_compositional_reemerge':
            base = 0.68 * z + 0.14 * np.array([a[0], a[1], a[2], 0.5 * (a[0] - a[1]), -0.2 * z[0], -0.2 * z[1]])
            dz = self._mech_m1(z, a, sign=1.0) + self._mech_m2(z, a) + self._mech_m3(z, a)
            self.z = np.clip(base + dz, -4.5, 4.5)
            info['active_ctx'] = self._e2_active_context()
        elif fam == 'E2_comp_probe_A':
            # Unseen compositional probe: simultaneous M1 + M2 + M3 + nonlinear cross-coupling of M1*M2 and M2*M3!
            base = 0.68 * z + 0.14 * np.array([a[0], a[1], a[2], 0.5 * (a[0] - a[1]), -0.2 * z[0], -0.2 * z[1]])
            dm1 = self._mech_m1(z, a, sign=1.0)
            dm2 = self._mech_m2(z, a)
            dm3 = self._mech_m3(z, a)
            # True compositional interaction between the learned mechanisms (requires composing M1, M2, M3!)
            comp = np.zeros(HID_DIM, dtype=np.float64)
            comp[0] = 0.45 * dm1[0] * dm2[1] + 0.35 * dm3[2]
            comp[1] = 0.45 * dm2[1] * dm3[2] - 0.30 * dm1[0]
            comp[2] = 0.40 * (dm1[0] + dm2[1]) * math.tanh(dm3[2])
            comp[3] = 0.45 * (dm1[0] * dm3[2] - dm2[1])
            self.z = np.clip(base + 0.85 * (dm1 + dm2 + dm3) + comp, -4.5, 4.5)
        elif fam == 'E3_counterexample_local':
            # Blocks 0..17: normal M1 (+1) + M2. Blocks 18..35: LOCAL counterexample flips M1 -> -1, M2 UNCHANGED!
            base = 0.68 * z + 0.14 * np.array([a[0], a[1], a[2], 0.5 * (a[0] - a[1]), -0.2 * z[0], -0.2 * z[1]])
            if self.eval_context == 'eval_m1_pre':
                m1_sign = 1.0
            elif self.eval_context == 'eval_m1_post':
                m1_sign = -1.0
            elif self.eval_context == 'eval_m2':
                m1_sign = 1.0
            else:
                m1_sign = 1.0 if self.block_idx < 18 else -1.0
            dz = self._mech_m1(z, a, sign=m1_sign) + self._mech_m2(z, a)
            self.z = np.clip(base + dz, -4.5, 4.5)
            info['m1_sign'] = m1_sign
        elif fam == 'E4_hard_chaotic_drift':
            # Rapidly drifting chaotic map with non-repeating block-dependent regime shifts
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
        elif fam == 'E6_reg_coupled_e3':
            # Regression continuity: coupled nonlinear oscillator + hidden velocity + periodic supercritical pulse
            base = 0.72 * z
            pulse = 1.0 if (self.block_idx == 24) else 0.0
            dz = np.zeros(HID_DIM, dtype=np.float64)
            dz[0] = 0.55 * math.sin(z[1] + 0.8 * a[0]) + 0.35 * z[4]
            dz[1] = 0.55 * math.tanh(z[0] * z[2] + 0.7 * a[1]) + 0.30 * z[5]
            dz[2] = 0.50 * math.cos(z[0] - z[1]) + 0.45 * a[2]
            dz[3] = 0.45 * math.tanh(z[2] + 0.6 * (a[0] * a[1])) - 0.25 * z[3]
            dz[4] = 0.40 * (a[0] - 0.5 * z[0]) + pulse * 0.9 * math.sin(2.0 * z[0])
            dz[5] = 0.40 * (a[1] - 0.5 * z[1]) - pulse * 0.9 * math.cos(2.0 * z[1])
            self.z = np.clip(base + dz, -4.5, 4.5)
        elif fam == 'E7_action_disambig':
            # Under small |a[0]|, |a[1]| (< 0.65), H_A (+1) and H_B (-1) are IDENTICAL!
            # Only probing |a[0]| > 0.75 or |a[1]| > 0.75 activates the hypothesis-splitting nonlinear term!
            # Meanwhile a[2] > 0.35 triggers the high-variance pure-noise TV decoy on obs[3]!
            base = 0.70 * z + 0.25 * np.array([a[0], a[1], 0.4 * a[2], 0.2 * (a[0] - a[1]), -0.25 * z[0], -0.25 * z[1]])
            probe_strength = max(0.0, abs(a[0]) - 0.65) + max(0.0, abs(a[1]) - 0.65)
            probe_gate = 1.0 / (1.0 + math.exp(-10.0 * (probe_strength - 0.15)))
            s = self.disambig_sign
            dz = np.zeros(HID_DIM, dtype=np.float64)
            # Shared smooth dynamics visible under all actions
            dz[0] = 0.35 * math.tanh(z[1] + 0.5 * a[0]) + 0.25 * z[4]
            dz[1] = 0.35 * math.tanh(z[0] - 0.5 * a[1]) + 0.25 * z[5]
            dz[2] = 0.30 * math.sin(z[0] + z[1])
            dz[3] = 0.25 * math.tanh(z[2])
            # Hypothesis-specific dynamics ONLY revealed by strong targeted probes (|a0| or |a1| > 0.75)
            dz[0] += s * 1.15 * probe_gate * math.sin(self.disambig_phase * z[0] + 1.1 * a[0] * a[1])
            dz[1] += s * 1.15 * probe_gate * math.cos(self.disambig_phase * z[1] - 0.9 * a[0])
            dz[4] += s * 0.85 * probe_gate * math.tanh(a[0] + a[1])
            dz[5] += -s * 0.85 * probe_gate * math.tanh(a[0] - a[1])
            self.z = np.clip(base + dz, -4.5, 4.5)
            info['probe_gate'] = probe_gate
            info['decoy_triggered'] = bool(a[2] > 0.35)
        else:
            raise ValueError(f'Unknown environment family: {fam}')

        self.t += 1
        obs_next = self._observe(a)
        return obs_next, info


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
    """Collect a single episode (o_0..o_T, a_0..a_{T-1}) under passive or full-space eval actions."""
    world = LatentMechanismWorld(family, root_seed, stream_id=stream_id)
    o = world.reset(block_idx=block_idx, episode_idx=episode_idx, eval_context=eval_context)
    obs_list = [o]
    act_list = []
    decoy_hits = 0
    probe_hits = 0
    for t in range(steps):
        if action_override_mode == 'eval_full_disambig':
            # Held-out intervention eval covering strong probing actions (a2 kept <= 0.2 to test true dynamics)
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
    obs_arr = np.stack(obs_list, axis=0)  # (T+1, 4)
    act_arr = np.stack(act_list, axis=0)  # (T, 3)
    return {
        'obs': obs_arr,
        'act': act_arr,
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
    obs = torch.tensor(np.stack([e['obs'] for e in eps], axis=0), dtype=torch.float32, device=device)  # (B, T+1, 4)
    act = torch.tensor(np.stack([e['act'] for e in eps], axis=0), dtype=torch.float32, device=device)  # (B, T, 3)
    return {
        'obs': obs,
        'act': act,
        'decoy_rate': float(np.mean([e['decoy_rate'] for e in eps])),
        'probe_rate': float(np.mean([e['probe_rate'] for e in eps])),
    }


def trajectory_sha256(episodes: List[Dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for ep in episodes:
        o = ep['obs']
        a = ep['act']
        o_np = o.detach().cpu().numpy() if isinstance(o, torch.Tensor) else np.asarray(o, dtype=np.float32)
        a_np = a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else np.asarray(a, dtype=np.float32)
        h.update(o_np.astype(np.float32).tobytes())
        h.update(a_np.astype(np.float32).tobytes())
    return h.hexdigest()
