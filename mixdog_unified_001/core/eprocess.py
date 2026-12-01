"""Anytime-valid predictable e-processes and alpha-spending for NOUS-OPERA.

Mathematical guarantees (Ville's inequality):
  For any non-negative supermartingale E_t with E_0 = 1 and E[E_t | F_{t-1}] <= E_{t-1} under H0,
      P_{H0}(sup_{t >= 1} E_t >= 1 / alpha) <= alpha.

Two exact, non-heuristic constructions are provided:
  1. DampedLikelihoodRatioEProcess:
       e_t = (1 - gamma_t) + gamma_t * q_t(y_t | F_{t-1}) / p_t(y_t | F_{t-1}),
       with predictable gamma_t in (0, 1). Exact E_{H0}[e_t | F_{t-1}] = 1 while bounding
       single-step downside at (1 - gamma_t) > 0 (immune to zeroing by a single outlier).
  2. SignBettingEProcess:
       e_t = 1 + eta_t * sign(L_0(y_t) - L_1(y_t)),  |eta_t| <= eta_max < 1,
       with predictable eta_t chosen strictly before observing y_t. Exact distribution-free
       supermartingale under median(L_0 - L_1 | F_{t-1}) <= 0; immune to explosive outliers
       and noise-model misspecification.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple
import math
import numpy as np


def basel_alpha_spend(index: int, total_alpha: float = 0.05) -> float:
    """Time-uniform alpha-spending over an unbounded stream of candidates: sum_{k>=1} 6/(pi^2 k^2) = 1."""
    if index < 1:
        raise ValueError(f"alpha-spending index must be >= 1, got {index}")
    return total_alpha * (6.0 / (math.pi ** 2 * float(index) ** 2))


@dataclass
class DampedLikelihoodRatioEProcess:
    """Predictable mixture-damped predictive likelihood-ratio e-process."""
    alpha: float = 0.05
    gamma: float = 0.5
    birth_step: int = 0
    log_wealth: float = 0.0
    max_log_wealth: float = 0.0
    n_updates: int = 0
    history: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha < 1.0):
            raise ValueError("alpha must be in (0, 1)")
        if not (0.0 < self.gamma < 1.0):
            raise ValueError("gamma must be in (0, 1)")

    @property
    def threshold_log(self) -> float:
        return math.log(1.0 / self.alpha)

    @property
    def wealth(self) -> float:
        return math.exp(min(self.log_wealth, 700.0))

    @property
    def rejected_null(self) -> bool:
        return self.max_log_wealth >= self.threshold_log

    def update(self, log_q: float, log_p: float, step: int, gamma_override: float | None = None) -> float:
        """Update using strictly post-birth predictive log-densities committed before observing y_t."""
        if step <= self.birth_step:
            return self.log_wealth
        g = self.gamma if gamma_override is None else float(gamma_override)
        if not (0.0 < g < 1.0):
            raise ValueError("gamma_override must be in (0, 1)")
        diff = float(np.clip(log_q - log_p, -50.0, 50.0))
        lr = math.exp(diff)
        factor = (1.0 - g) + g * lr
        self.log_wealth += math.log(max(factor, 1e-15))
        self.max_log_wealth = max(self.max_log_wealth, self.log_wealth)
        self.n_updates += 1
        self.history.append(self.log_wealth)
        return self.log_wealth


@dataclass
class SignBettingEProcess:
    """Distribution-free predictable sign-betting e-process for paired unclipped losses."""
    alpha: float = 0.05
    eta_max: float = 0.5
    birth_step: int = 0
    log_wealth: float = 0.0
    max_log_wealth: float = 0.0
    n_updates: int = 0
    n_pos: int = 0
    n_neg: int = 0
    history: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha < 1.0):
            raise ValueError("alpha must be in (0, 1)")
        if not (0.0 < self.eta_max < 1.0):
            raise ValueError("eta_max must be in (0, 1)")

    @property
    def threshold_log(self) -> float:
        return math.log(1.0 / self.alpha)

    @property
    def rejected_null(self) -> bool:
        return self.max_log_wealth >= self.threshold_log

    def _predictable_eta(self) -> float:
        """Predictable Kelly-shrinkage bet fraction computed strictly from past outcomes."""
        total = self.n_pos + self.n_neg
        if total == 0:
            return min(0.2, self.eta_max)
        # Shrink empirical edge toward 0 with Laplace smoothing to avoid early overbetting
        edge = (self.n_pos - self.n_neg) / float(total + 4)
        return float(np.clip(edge, 0.0, self.eta_max))

    def update(self, loss_null: float, loss_alt: float, step: int) -> float:
        """Update with paired unclipped losses on the SAME held-out target y_t (NSKE Thm 1).

        Ties (diff <= 0) map to sgn = -1 so E[sgn | F_{t-1}] = 2*P(diff > 0) - 1 <= 0
        holds strictly for ANY distribution with median(loss_null - loss_alt) <= 0, including point masses at 0.
        """
        if step <= self.birth_step:
            return self.log_wealth
        eta = self._predictable_eta()
        diff = float(loss_null) - float(loss_alt)
        if diff > 1e-12:
            sgn = 1.0
            self.n_pos += 1
        else:
            sgn = -1.0
            self.n_neg += 1
        factor = 1.0 + eta * sgn
        self.log_wealth += math.log(max(factor, 1e-15))
        self.max_log_wealth = max(self.max_log_wealth, self.log_wealth)
        self.n_updates += 1
        self.history.append(self.log_wealth)
        return self.log_wealth


def vovk_wang_merge(e_values: List[float], weights: List[float] | None = None) -> float:
    """Valid merging of arbitrarily dependent e-values via convex averaging (never assumes independence)."""
    if not e_values:
        return 1.0
    arr = np.asarray(e_values, dtype=float)
    if np.any(arr < 0.0):
        raise ValueError("e-values must be non-negative")
    if weights is None:
        return float(np.mean(arr))
    w = np.asarray(weights, dtype=float)
    if np.any(w < 0.0) or not np.isclose(np.sum(w), 1.0, atol=1e-6):
        raise ValueError("weights must be non-negative and sum to 1")
    return float(np.dot(w, arr))


def time_uniform_normal_ci_radius(n_eff: float, sigma: float, alpha: float = 0.05, rho: float = 1.0) -> float:
    """Robbins-Siegmund / Howard et al. (2021) mixture normal confidence-sequence half-width.

    Valid simultaneously for ALL n_eff >= 1 (defeats LIL repeated-checking counterexample):
      P(exists n >= 1 : |mean_n - mu| >= radius(n)) <= alpha
    for sub-Gaussian(sigma) martingale differences.
    """
    n_val = max(float(n_eff), 1.0)
    s2 = max(float(sigma) ** 2, 1e-12)
    num = (n_val * s2 + rho) * math.log((n_val * s2 + rho) / (rho * alpha * alpha))
    return math.sqrt(max(num, 0.0)) / n_val
