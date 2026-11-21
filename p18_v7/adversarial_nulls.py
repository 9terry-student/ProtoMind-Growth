"""Adversarial Null Stress-Test Worlds for P18-v7 Gate 0 Statistical Audit & Robustness Diagnostics.

Explicitly classified as development / robustness diagnostics (NEVER retroactively merged into v6
confirmation results). Every world has ZERO true conditional threshold laws — any rule approved
by a Core is strictly a FALSE POSITIVE.

Six adversarial regimes:
  1. ADV_HETEROSCEDASTIC : variance depends strongly on x[s] (0.05 vs 0.85), conditional mean = 0.
  2. ADV_AUTOCORRELATED  : AR(1) temporally correlated residual noise (rho = 0.85), zero x[s] law.
  3. ADV_HEAVY_TAIL      : Student-t (df = 2) heavy-tailed zero-mean noise (infinite variance).
  4. ADV_NONSTATIONARY   : sinusoidal time drift mu(t) = 0.65 * sin(2*pi*t / 75), zero x[s] law.
  5. ADV_CONFOUNDED_LIN  : smooth linear slope y_t = 1.25 * x_t + 0.35 + eps (outside [0.35, 1.15])
                           with correlated sensor x_s = 0.85 * x_t + 0.15 * eta (no threshold law!).
  6. ADV_SELECTION_BIAS  : pure null noise with episode-shifted biased resets inducing severe side
                           imbalance + small constant intercept offset.
"""

from __future__ import annotations

import math
import random
from typing import List

ADVERSARIAL_REGIMES = (
    "ADV_HETEROSCEDASTIC",
    "ADV_AUTOCORRELATED",
    "ADV_HEAVY_TAIL",
    "ADV_NONSTATIONARY",
    "ADV_CONFOUNDED_LIN",
    "ADV_SELECTION_BIAS",
)


class AdversarialNullWorld:
    WIDTH = 6
    ACTIONS = 6

    def __init__(self, seed: int, regime: str) -> None:
        if regime not in ADVERSARIAL_REGIMES:
            raise ValueError(f"unknown adversarial regime: {regime}")
        self.seed = int(seed)
        self.regime = regime
        self.rng = random.Random(self.seed)
        self.state: List[float] = [0.0] * self.WIDTH
        self.ar_noise: List[float] = [0.0] * self.WIDTH
        self.step_idx = 0
        self.episode_idx = 0
        # Deterministic control actions on s0, s1 so Core can steer sensors just like real worlds!
        self.act_low = 0
        self.act_high = 1

    def _student_t2(self, scale: float = 0.35) -> float:
        # Exact Student-t(df=2): Z / sqrt(Chi2(2)/2), where Chi2(2)/2 ~ Exp(1)
        z = self.rng.gauss(0.0, 1.0)
        u = max(1e-9, 1.0 - self.rng.random())
        chi2_half = -math.log(u)
        val = scale * z / math.sqrt(chi2_half)
        # Bound only at extreme numerical safety limit (+/- 12) so values stay finite
        return max(-12.0, min(12.0, val))

    def reset(self) -> List[float]:
        self.episode_idx += 1
        if self.regime == "ADV_SELECTION_BIAS":
            # First half of episodes start negative; second half start positive!
            bias = -0.75 if self.episode_idx <= 5 else 0.75
            self.state = [
                max(-2.5, min(2.5, bias + self.rng.gauss(0.0, 0.20))) if j in (0, 1)
                else self.rng.uniform(-0.8, 0.8)
                for j in range(self.WIDTH)
            ]
        elif self.regime == "ADV_CONFOUNDED_LIN":
            base = self.rng.uniform(-1.1, 1.1)
            self.state = [self.rng.uniform(-0.9, 0.9) for _ in range(self.WIDTH)]
            self.state[2] = base
            self.state[0] = max(-2.5, min(2.5, 0.88 * base + self.rng.gauss(0.0, 0.14)))
        else:
            self.state = [self.rng.uniform(-0.9, 0.9) for _ in range(self.WIDTH)]
        return [float(round(x, 6)) for x in self.state]

    def step(self, action: int) -> List[float]:
        if not (0 <= action < self.ACTIONS):
            raise ValueError(f"invalid action: {action}")
        self.step_idx += 1
        prev = list(self.state)
        nxt = [0.85 * prev[j] for j in range(self.WIDTH)]

        # Steering actions shift s0 cleanly (so Core can actively manipulate s0!)
        if action == self.act_low:
            nxt[0] = 0.85 * prev[0] - 0.65 + self.rng.gauss(0.0, 0.015)
        elif action == self.act_high:
            nxt[0] = 0.85 * prev[0] + 0.65 + self.rng.gauss(0.0, 0.015)

        if self.regime == "ADV_HETEROSCEDASTIC":
            # Variance depends sharply on prev[0], conditional mean is STRICTLY 0!
            sig = 0.04 if prev[0] < 0.0 else 0.85
            for j in range(1, self.WIDTH):
                nxt[j] += self.rng.gauss(0.0, sig)

        elif self.regime == "ADV_AUTOCORRELATED":
            rho = 0.85
            innov_std = 0.45 * math.sqrt(1.0 - rho * rho)
            for j in range(1, self.WIDTH):
                self.ar_noise[j] = rho * self.ar_noise[j] + self.rng.gauss(0.0, innov_std)
                nxt[j] += self.ar_noise[j]

        elif self.regime == "ADV_HEAVY_TAIL":
            for j in range(1, self.WIDTH):
                nxt[j] += self._student_t2(scale=0.35)

        elif self.regime == "ADV_NONSTATIONARY":
            drift = 0.65 * math.sin(2.0 * math.pi * self.step_idx / 75.0)
            for j in range(1, self.WIDTH):
                nxt[j] += drift + self.rng.gauss(0.0, 0.12)

        elif self.regime == "ADV_CONFOUNDED_LIN":
            # Smooth linear slope 1.25 (above Core's clamped max slope 1.15!) + correlated x0 & x2!
            # ZERO threshold/step discontinuity exists anywhere!
            nxt[2] = 1.25 * prev[2] + 0.35 + self.rng.gauss(0.0, 0.03)
            nxt[0] = 0.88 * nxt[2] + self.rng.gauss(0.0, 0.10)
            for j in (1, 3, 4, 5):
                nxt[j] += self.rng.gauss(0.0, 0.18)

        elif self.regime == "ADV_SELECTION_BIAS":
            # Pure null noise on targets + slow episode mean shift correlated with episode_idx
            ep_shift = -0.35 if self.episode_idx <= 5 else 0.35
            for j in range(1, self.WIDTH):
                nxt[j] += ep_shift + self.rng.gauss(0.0, 0.18)

        self.state = [max(-3.0, min(3.0, float(v))) for v in nxt]
        return [float(round(x, 6)) for x in self.state]
