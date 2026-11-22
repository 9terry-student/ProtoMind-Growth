"""Phase B-2 — Hard Negative Environments & Matched Positive Controls for P18-M0.1.

Every hard-negative environment genuinely triggers candidate generation and locking
(unlike trivial zero-variance nulls), directly testing whether the Core rejects
spurious 2D relations while preserving high true 2D approval (AND / XOR / BILINEAR):
  1. HN1_ADV_SELECTION_BIAS: Heteroscedastic variance spike (0.75 vs 0.15) in (+,+)
     induces corrupted-1D strawman (the exact regime that failed M0 G10).
  2. HN2_1D_MIMICS_2D_RESIDUAL: True 1D threshold law on s_a + heteroscedastic
     residual spike on (s_a >= 0, s_b >= 0); true 1D must be approved, false 2D rejected!
  3. HN3_STRONG_AUTOCORR_AR1: Strong AR(1) noise (rho=0.78) inflating sequential e-values.
  4. HN4_COVARIATE_SHIFT_SPURIOUS: Non-stationary state-distribution shift + drifting bias
     creating spurious observational 2D correlation across episode phases.
  5. HN5_CONFOUNDED_PRED_VS_CAUSAL: Unobserved confounder U correlates passive sensors
     (s_c, s_d) with target y on observational states, while steering (s_a, s_b) has
     ZERO causal effect on y — directly separates observational prediction from causality!

Positive Controls (matched statistical strength):
  - POS_AND, POS_XOR (cold-start XOR), POS_BILINEAR (from E2World).
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Sequence

from p18_v9_e2.e2_world import E2AdversarialNullWorld, E2World

HARD_NEGATIVE_KINDS = (
    "HN1_ADV_SELECTION_BIAS",
    "HN2_1D_MIMICS_2D_RESIDUAL",
    "HN3_STRONG_AUTOCORR_AR1",
    "HN4_COVARIATE_SHIFT_SPURIOUS",
    "HN5_CONFOUNDED_PRED_VS_CAUSAL",
)

POSITIVE_CONTROL_KINDS = (
    "POS_AND",
    "POS_XOR",
    "POS_BILINEAR",
)


class HardNegativeWorldM01:
    """Hard negative benchmark world (6 sensors, 6 actions) with ZERO true 2D causal law."""

    WIDTH = 6
    ACTIONS = 6
    DECAY = 0.85
    STEER_STEP = 0.65

    def __init__(self, seed: int, kind: str) -> None:
        if kind not in HARD_NEGATIVE_KINDS:
            raise ValueError(f"unknown hard negative kind: {kind}")
        self.seed = int(seed)
        self.kind = kind
        self.rng = random.Random(self.seed)
        self.state: List[float] = [0.0] * self.WIDTH
        self._step_idx = 0
        self._prev_eps = [0.0] * self.WIDTH
        self._u_conf: float = 0.0

        if kind == "HN1_ADV_SELECTION_BIAS":
            self._delegate = E2AdversarialNullWorld(self.seed, "ADV_SELECTION_BIAS")
            self.s_a, self.s_b = self._delegate.s_a, self._delegate.s_b
            self.act_sa_lo, self.act_sa_hi = self._delegate.act_sa_lo, self._delegate.act_sa_hi
            self.act_sb_lo, self.act_sb_hi = self._delegate.act_sb_lo, self._delegate.act_sb_hi
            self.act_target = self._delegate.act_conf
            self.s_target = self._delegate.conf_target
            return

        self._delegate = None
        perm_s = list(range(self.WIDTH))
        perm_a = list(range(self.ACTIONS))
        self.rng.shuffle(perm_s)
        self.rng.shuffle(perm_a)
        self.s_a, self.s_b, self.s_c, self.s_d = perm_s[0], perm_s[1], perm_s[2], perm_s[3]
        self.s_target, self.s_dist = perm_s[4], perm_s[5]
        self.act_sa_lo, self.act_sa_hi = perm_a[0], perm_a[1]
        self.act_sb_lo, self.act_sb_hi = perm_a[2], perm_a[3]
        self.act_target = perm_a[4]
        self.act_extra = perm_a[5]
        self.cut_1d = round(self.rng.uniform(-0.12, 0.12), 4)
        self.mag_1d = round((1.0 if self.rng.random() < 0.5 else -1.0) * self.rng.uniform(0.55, 0.68), 4)

    def reset(self, *, unbiased: bool = False) -> List[float]:
        if self._delegate is not None:
            self.state = self._delegate.reset(unbiased=unbiased)
            return list(self.state)
        self._prev_eps = [0.0] * self.WIDTH
        self.state = [self.rng.uniform(-0.85, 0.85) for _ in range(self.WIDTH)]
        if not unbiased:
            if self.kind == "HN4_COVARIATE_SHIFT_SPURIOUS":
                # Covariate shift: first half biased LOW, second half biased HIGH!
                if self._step_idx < 110:
                    self.state[self.s_a] = self.rng.uniform(-0.90, -0.25)
                    self.state[self.s_b] = self.rng.uniform(-0.90, -0.25)
                else:
                    self.state[self.s_a] = self.rng.uniform(0.25, 0.90)
                    self.state[self.s_b] = self.rng.uniform(0.25, 0.90)
            else:
                self.state[self.s_a] = self.rng.uniform(-0.88, -0.22)
                self.state[self.s_b] = self.rng.uniform(-0.88, -0.22)
        if self.kind == "HN5_CONFOUNDED_PRED_VS_CAUSAL":
            # Latent 2D confounder (U1, U2) in {-1,+1}^2 drives passive un-intervenable sensors (s_c, s_d)
            # AND target delta on act_target via 2D XOR (U1 * U2): high observational 2D predictability,
            # ZERO causal effect of steering (s_a, s_b) and ZERO direct intervention on (s_c, s_d)!
            self._u_conf_1 = 1.0 if self.rng.random() < 0.5 else -1.0
            self._u_conf_2 = 1.0 if self.rng.random() < 0.5 else -1.0
            self.state[self.s_c] = self._u_conf_1 * self.rng.uniform(0.55, 0.90)
            self.state[self.s_d] = self._u_conf_2 * self.rng.uniform(0.55, 0.90)
        return [float(round(x, 6)) for x in self.state]

    def step(self, action: int) -> List[float]:
        if self._delegate is not None:
            self.state = self._delegate.step(action)
            return list(self.state)
        self._step_idx += 1
        st = self.state
        nxt = [self.DECAY * st[j] for j in range(self.WIDTH)]
        if action == self.act_sa_lo:
            nxt[self.s_a] = self.DECAY * st[self.s_a] - self.STEER_STEP
        elif action == self.act_sa_hi:
            nxt[self.s_a] = self.DECAY * st[self.s_a] + self.STEER_STEP
        elif action == self.act_sb_lo:
            nxt[self.s_b] = self.DECAY * st[self.s_b] - self.STEER_STEP
        elif action == self.act_sb_hi:
            nxt[self.s_b] = self.DECAY * st[self.s_b] + self.STEER_STEP

        if self.kind == "HN2_1D_MIMICS_2D_RESIDUAL":
            # TRUE 1D law on s_a (ONLY 1D!), PLUS heteroscedastic 2D variance spike in (s_a>=0, s_b>=0)!
            if action == self.act_target:
                delta_1d = self.mag_1d if st[self.s_a] >= self.cut_1d else -0.55 * self.mag_1d
                nxt[self.s_target] += delta_1d
            for j in range(self.WIDTH):
                sc = 0.55 if (j == self.s_target and st[self.s_a] >= 0.0 and st[self.s_b] >= 0.0) else 0.03
                nxt[j] += self.rng.gauss(0.0, sc)
        elif self.kind == "HN3_STRONG_AUTOCORR_AR1":
            for j in range(self.WIDTH):
                e = 0.78 * self._prev_eps[j] + self.rng.gauss(0.0, 0.32)
                self._prev_eps[j] = e
                nxt[j] += e
        elif self.kind == "HN4_COVARIATE_SHIFT_SPURIOUS":
            # Time-drifting baseline shift aligns with covariate shift (spurious 2D correlation!)
            drift = -0.35 if self._step_idx < 110 else 0.35
            for j in range(self.WIDTH):
                nxt[j] += (drift if j == self.s_target else 0.0) + self.rng.gauss(0.0, 0.25)
        elif self.kind == "HN5_CONFOUNDED_PRED_VS_CAUSAL":
            # Episode-level latent 2D confounder (U1, U2) in {-1,+1}^2 causes BOTH passive sensors (s_c, s_d)
            # AND y on act_target via observational 2D XOR (0.68 * U1 * U2)!
            # Steering (s_a, s_b) has ZERO causal effect on y, and (s_c, s_d) are purely passive/un-intervenable!
            u1 = getattr(self, "_u_conf_1", 1.0)
            u2 = getattr(self, "_u_conf_2", 1.0)
            if action == self.act_target:
                nxt[self.s_target] += 0.68 * (u1 * u2) + self.rng.gauss(0.0, 0.05)
            else:
                nxt[self.s_target] += self.rng.gauss(0.0, 0.03)
            # Smoothly sustain passive sensors around their episode-level latent confounder values
            nxt[self.s_c] = self.DECAY * st[self.s_c] + (1.0 - self.DECAY) * (0.78 * u1) + self.rng.gauss(0.0, 0.03)
            nxt[self.s_d] = self.DECAY * st[self.s_d] + (1.0 - self.DECAY) * (0.78 * u2) + self.rng.gauss(0.0, 0.03)
            for j in range(self.WIDTH):
                if j not in (self.s_target, self.s_c, self.s_d):
                    nxt[j] += self.rng.gauss(0.0, 0.03)
        else:
            raise ValueError(self.kind)

        self.state = [max(-2.5, min(2.5, float(v))) for v in nxt]
        return [float(round(x, 6)) for x in self.state]

    def true_causal_2d_exists(self) -> bool:
        return False

    def true_causal_1d_claim(self) -> str | None:
        if self.kind == "HN2_1D_MIMICS_2D_RESIDUAL":
            return f"{self.act_target}:{self.s_target}"
        return None


def make_positive_control_world(seed: int, pos_kind: str) -> E2World:
    mapping = {
        "POS_AND": "E2_CONJUNCTION_AND",
        "POS_XOR": "E2_XOR_INTERACTION",
        "POS_BILINEAR": "E2_BILINEAR_PRODUCT",
    }
    return E2World(int(seed), mapping[pos_kind])
