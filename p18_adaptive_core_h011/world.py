"""Private World Generators for P18 H011 (Adaptive Concept Core).

INFORMATION BOUNDARY (EVALUATOR_ONLY):
- MUST NEVER be imported by core.py or rivals.py.
- Holds all generative laws, shift times, hidden confounders, true dependencies, and oracles.
"""

from __future__ import annotations

from itertools import product
import math
from typing import Any, Dict, List, Tuple

import numpy as np


def _frame(rng: np.random.Generator, dim: int = 4) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    for i in range(dim):
        if q[0, i] < 0:
            q[:, i] *= -1.0
    return q


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))


# =============================================================================
# PHASE 1: REPRESENTATION LEARNING GATE (6 WORLD TYPES)
# =============================================================================


class Phase1World:
    FAMILIES = {
        "P1_POLY_MECH",
        "P1_NONPOLY_MECH",
        "P1_PERIODIC_APERIODIC",
        "P1_DISCONTINUOUS",
        "P1_NOISY_MISSING",
        "P1_SIMPLE_NO_CONCEPT",
    }

    def __init__(self, seed: int, family: str):
        if family not in self.FAMILIES:
            raise ValueError(family)
        self.seed = int(seed)
        self.family = str(family)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 11]))
        self.Q = _frame(rng, 4)
        self.force = rng.normal(0.0, 0.36, (3, 4))
        self.offset = rng.uniform(-0.25, 0.25, 3)
        self.lin_w = rng.normal(0.0, 0.35, (3, 4, 2))
        self.quad_w = rng.normal(0.0, 0.18, (3, 4, 2))
        self.miss_dim = int(seed % 4)

    def _latents(self, x: np.ndarray, a: int) -> Tuple[float, float, float, float, float]:
        p, q, r, s = np.asarray(x, dtype=float) @ self.Q
        a = int(a)
        if self.family == "P1_POLY_MECH":
            u = float(math.tanh(2.6 * p + self.offset[a]))
            v = float(math.sin(2.2 * q + 0.35 * (a - 1)))
            c = 0.80 * u * v + 0.50 * u - 0.28 * (v ** 2)
        elif self.family == "P1_NONPOLY_MECH":
            u = float(math.sin(2.5 * p + self.offset[a]))
            v = float(math.tanh(2.4 * q - 0.38 * (a - 1)))
            c = 0.68 * (u + v) + 0.58 * math.tanh(3.0 * (u - v))
        elif self.family == "P1_PERIODIC_APERIODIC":
            u = float(math.cos(2.7 * p + 0.4 * (a - 1)))
            v = float(math.exp(-1.8 * (q - 0.2) ** 2) - 0.45)
            c = 0.85 * u * v + 0.50 * math.sin(1.9 * u + 1.2 * v)
        elif self.family == "P1_DISCONTINUOUS":
            u = 1.0 if (p + 0.25 * (a - 1)) > 0.10 else -1.0
            v = float(math.tanh(2.2 * q))
            c = 0.90 * u * v + 0.45 * (1.0 if (q - p) > 0.0 else -1.0)
        elif self.family == "P1_NOISY_MISSING":
            u = float(math.sin(2.2 * p + self.offset[a]))
            v = float(math.tanh(2.1 * q - 0.3 * (a - 1)))
            c = 0.75 * u * v + 0.45 * u - 0.30 * v
        else:  # P1_SIMPLE_NO_CONCEPT
            u = float(0.6 * p + 0.2 * (a - 1))
            v = float(0.6 * q - 0.2 * (a - 1))
            c = 0.5 * p - 0.4 * q + 0.25 * (p ** 2)
        return u, v, c, float(r), float(s)

    def truth(self, stage: str, x: np.ndarray, a: int) -> np.ndarray:
        u, v, c, r, s = self._latents(x, a)
        a = int(a)
        if self.family == "P1_SIMPLE_NO_CONCEPT":
            base = np.asarray(x) @ self.lin_w[a] + (np.asarray(x) ** 2) @ self.quad_w[a]
            if stage == "A":
                return base + np.array([0.3 * u, 0.2 * r])
            if stage == "B":
                return base + np.array([0.3 * v, -0.2 * s])
            return base + np.array([0.35 * c, 0.25 * (r - 0.4 * s)])

        if stage == "A":
            return np.array([u, r - 0.4 * s])
        if stage == "B":
            return np.array([v, r - 0.4 * s])
        # Stage C
        if self.family == "P1_NONPOLY_MECH":
            y0 = math.sin(1.6 * c + 0.55 * (a - 1)) + 0.42 * c * (a - 1) + 0.14 * s
        elif self.family == "P1_DISCONTINUOUS":
            y0 = 0.95 * c + (0.55 if c > 0.0 else -0.45) + 0.25 * (a - 1)
        else:
            y0 = 0.90 * c + 0.45 * (c ** 2) + 0.35 * (a - 1) * (0.5 + c) + 0.15 * s
        return np.array([y0, 0.70 * v + 0.35 * r - 0.25 * s])

    def next_x(self, x: np.ndarray, a: int, innov: np.ndarray) -> np.ndarray:
        u, v, c, r, s = self._latents(x, a)
        nxt = 0.70 * np.asarray(x, dtype=float) + self.force[int(a)] + innov
        if self.family == "P1_DISCONTINUOUS":
            nxt = nxt + (0.28 if u > 0 else -0.28) * self.Q[:, 0]
        elif self.family != "P1_SIMPLE_NO_CONCEPT":
            nxt = nxt + 0.18 * u * self.Q[:, 0] + 0.14 * v * self.Q[:, 1]
        return np.clip(nxt, -1.6, 1.6)

    def _mask_obs(self, x: np.ndarray, rng: np.random.Generator, is_holdout: bool) -> np.ndarray:
        if self.family != "P1_NOISY_MISSING":
            return x
        out = np.copy(x)
        # Randomly drop 1 coordinate with 35% probability (replaced with 0.0)
        if (not is_holdout and rng.random() < 0.35) or (is_holdout and rng.random() < 0.25):
            out[self.miss_dim] = 0.0
        return out

    def generate(self, stage: str, n: int, key: int, holdout: bool = False, unseen_interv: bool = False) -> List[Dict[str, Any]]:
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, key]))
        noise = 0.14 if self.family == "P1_NOISY_MISSING" else 0.04
        rows = []
        attempts = 0
        while len(rows) < n and attempts < n * 30:
            attempts += 1
            x = rng.uniform(-1.15, 1.15, 4)
            if stage == "C" and not holdout:
                # Withhold (a==2 & p>0.45) for unseen intervention evaluation
                a = int(rng.integers(0, 3))
                p = float(np.dot(x, self.Q[:, 0]))
                if a == 2 and p > 0.45:
                    continue
            elif unseen_interv:
                a = 2
                p = float(np.dot(x, self.Q[:, 0]))
                if p <= 0.45:
                    continue
            else:
                a = int(rng.integers(0, 3))
            y = self.truth(stage, x, a)
            if not holdout:
                y = y + rng.normal(0.0, noise, 2)
            xn = self.next_x(x, a, rng.normal(0.0, 0.06, 4) if not holdout else np.zeros(4))
            x_pub = self._mask_obs(x, rng, holdout)
            rows.append({"x": x_pub.tolist(), "a": a, "y": y.tolist(), "x_next": xn.tolist()})
        return rows


# =============================================================================
# PHASE 2: MODULE GROWTH, SPARSE ROUTING & CAUSAL INTERVENTIONS
# =============================================================================


class Phase2World:
    FAMILIES = {"P2_COMP_REUSE", "P2_UNSEEN_COMBO", "P2_FALSE_REUSE_TRAP"}

    def __init__(self, seed: int, family: str):
        if family not in self.FAMILIES:
            raise ValueError(family)
        self.seed = int(seed)
        self.family = str(family)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 22]))
        self.Q = _frame(rng, 4)
        self.force = rng.normal(0.0, 0.35, (3, 4))
        self.offset = rng.uniform(-0.22, 0.22, 3)

    def latents(self, x: np.ndarray, a: int) -> Tuple[float, float, float, float, float]:
        p, q, r, s = np.asarray(x, dtype=float) @ self.Q
        a = int(a)
        u = float(math.sin(2.4 * p + self.offset[a]))
        v = float(math.tanh(2.5 * q - 0.36 * (a - 1)))
        c = 0.78 * u * v + 0.52 * math.tanh(2.6 * (u - v))
        return u, v, c, float(r), float(s)

    def in_unseen_quadrant(self, x: np.ndarray, a: int) -> bool:
        u, v, *_ = self.latents(x, a)
        return (u > 0.25) and (v > 0.25)

    def truth(self, stage: str, x: np.ndarray, a: int) -> np.ndarray:
        u, v, c, r, s = self.latents(x, a)
        a = int(a)
        if stage == "A":
            return np.array([u, 0.5 * r - 0.3 * s])
        if stage == "B":
            return np.array([v, 0.5 * r - 0.3 * s])
        if stage == "C":
            return np.array([c, 0.6 * v + 0.2 * r])
        # Stage D
        if self.family == "P2_FALSE_REUSE_TRAP":
            y0 = math.sin(2.3 * r + 0.45 * (a - 1)) + 0.55 * math.tanh(2.2 * s)
            y1 = 0.70 * r * s - 0.35 * s
            return np.array([y0, y1])
        # P2_COMP_REUSE & P2_UNSEEN_COMBO
        y0 = math.sin(1.65 * c + 0.50 * (a - 1)) + 0.45 * (c ** 2) + 0.22 * u * (a - 1) + 0.12 * s
        y1 = 0.72 * v + 0.35 * c - 0.20 * r
        return np.array([y0, y1])

    def generate(self, stage: str, n: int, key: int, holdout: bool = False) -> List[Dict[str, Any]]:
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, key]))
        rows = []
        attempts = 0
        while len(rows) < n and attempts < n * 40:
            attempts += 1
            x = rng.uniform(-1.15, 1.15, 4)
            a = int(rng.integers(0, 3))
            if self.family == "P2_UNSEEN_COMBO" and stage in ("C", "D"):
                in_q = self.in_unseen_quadrant(x, a)
                if not holdout and in_q:
                    continue
                if holdout and stage == "D" and not in_q:
                    continue
            y = self.truth(stage, x, a)
            if not holdout:
                y = y + rng.normal(0.0, 0.04, 2)
            xn = np.clip(0.72 * x + self.force[a] + (rng.normal(0.0, 0.06, 4) if not holdout else 0.0), -1.6, 1.6)
            rows.append({"x": x.tolist(), "a": a, "y": y.tolist(), "x_next": xn.tolist()})
        return rows


# =============================================================================
# PHASE 3: SELECTIVE REVISION & FUNCTIONAL KNOWLEDGE RETENTION (7 REGIMES)
# =============================================================================


class Phase3World:
    FAMILIES = {
        "P3_SHARED_MULTI_OUT",
        "P3_SINGLE_REP_MULTI_FN",
        "P3_PARTIAL_LINK_SHIFT",
        "P3_COMMON_CAUSE_SHIFT",
        "P3_NO_SHIFT",
        "P3_TRANSIENT_OUTLIER",
        "P3_LAW_RETURN",
    }

    def __init__(self, seed: int, family: str):
        if family not in self.FAMILIES:
            raise ValueError(family)
        self.seed = int(seed)
        self.family = str(family)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 33]))
        self.Q = _frame(rng, 4)
        self.force = rng.normal(0.0, 0.36, (3, 4))
        self.offset = rng.uniform(-0.22, 0.22, 3)

    def factors(self, x: np.ndarray, a: int, phase: str) -> Tuple[float, float, float, float]:
        p, q, r, s = np.asarray(x, dtype=float) @ self.Q
        a = int(a)
        f1 = float(math.sin(2.3 * p + self.offset[a]))
        f2 = float(math.tanh(2.4 * q - 0.35 * (a - 1)))
        if phase == "adapt" and self.family in ("P3_COMMON_CAUSE_SHIFT", "P3_LAW_RETURN"):
            # Upstream common cause f1 shifts strongly; f2 stays invariant!
            f1 = float(-0.95 * f1 + 0.55 * math.tanh(2.0 * r))
        return f1, f2, float(r), float(s)

    def truth(self, x: np.ndarray, a: int, phase: str = "init") -> np.ndarray:
        """3 outputs: y0 uses (f1, f2), y1 uses f1, y2 uses f2 (NO fixed independent channel hint!)."""
        f1, f2, r, s = self.factors(x, a, phase)
        a = int(a)
        # Base initial laws
        y0 = 0.85 * f1 + 0.65 * f2 + 0.45 * f1 * f2 + 0.20 * (a - 1)
        y1 = 0.95 * f1 + 0.35 * (f1 ** 2) - 0.25 * (a - 1)
        y2 = 0.95 * f2 - 0.30 * (f2 ** 2) + 0.15 * s

        if phase == "adapt":
            if self.family == "P3_SHARED_MULTI_OUT":
                # Only y0's readout changes; y1 and y2 remain invariant!
                y0 = -0.90 * f1 + 0.70 * f2 - 0.55 * f1 * f2 + 0.30 * (a - 1)
            elif self.family == "P3_SINGLE_REP_MULTI_FN":
                # f1 is reused by y0 and y1; only y1 changes!
                y1 = -0.95 * f1 + 0.50 * math.cos(1.8 * f1) + 0.35 * (a - 1)
            elif self.family == "P3_PARTIAL_LINK_SHIFT":
                # Only the f2 -> y0 link flips sign; f1->y0, y1, y2 unchanged!
                y0 = 0.85 * f1 - 0.85 * f2 - 0.45 * f1 * f2 + 0.20 * (a - 1)
            # P3_COMMON_CAUSE_SHIFT & P3_LAW_RETURN already shifted f1 -> changes y0 & y1, preserves y2!
            # P3_NO_SHIFT & P3_TRANSIENT_OUTLIER have unchanged truth!
        # phase == "return" restores original init law!
        return np.array([y0, y1, y2])

    def invariant_output_mask(self) -> List[bool]:
        """EVALUATOR_ONLY ground truth of which outputs remain unchanged during `adapt`."""
        if self.family == "P3_SHARED_MULTI_OUT":
            return [False, True, True]
        if self.family == "P3_SINGLE_REP_MULTI_FN":
            return [True, False, True]
        if self.family == "P3_PARTIAL_LINK_SHIFT":
            return [False, True, True]
        if self.family in ("P3_COMMON_CAUSE_SHIFT", "P3_LAW_RETURN"):
            return [False, False, True]
        return [True, True, True]  # P3_NO_SHIFT, P3_TRANSIENT_OUTLIER

    def generate(self, phase: str, n: int, key: int, holdout: bool = False) -> List[Dict[str, Any]]:
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, key]))
        rows = []
        for idx in range(n):
            x = rng.uniform(-1.15, 1.15, 4)
            a = int(rng.integers(0, 3))
            y = self.truth(x, a, phase=phase)
            if not holdout:
                y = y + rng.normal(0.0, 0.04, 3)
                if phase == "adapt" and self.family == "P3_TRANSIENT_OUTLIER" and (idx % 5 == 0):
                    # 20% transient outlier spikes
                    y = y + rng.choice([-1.0, 1.0], size=3) * 3.2
            xn = np.clip(0.72 * x + self.force[a] + (rng.normal(0.0, 0.06, 4) if not holdout else 0.0), -1.6, 1.6)
            rows.append({"x": x.tolist(), "a": a, "y": y.tolist(), "x_next": xn.tolist()})
        return rows

    def goal_spec(self, i: int) -> Tuple[np.ndarray, float, int, np.ndarray]:
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 900 + i]))
        # Focus prior-retention goals on an invariant channel!
        inv_chs = [c for c, ok in enumerate(self.invariant_output_mask()) if ok]
        ch = int(inv_chs[i % len(inv_chs)])
        return rng.uniform(-1.0, 1.0, 4), float(rng.choice([-0.6, -0.25, 0.25, 0.6])), ch, rng.normal(0.0, 0.10, (3, 4))

    def next_x_goal(self, x: np.ndarray, a: int, innov: np.ndarray) -> np.ndarray:
        return np.clip(0.72 * np.asarray(x, dtype=float) + self.force[int(a)] + innov, -1.6, 1.6)


# =============================================================================
# PHASE 4: ALEATORIC VS EPISTEMIC UNCERTAINTY & ACTIVE INQUIRY (5 REGIMES)
# =============================================================================


class Phase4World:
    FAMILIES = {
        "P4_IDENTIFIABLE",
        "P4_INTERVENTION_IDENT",
        "P4_UNIDENT_HIDDEN",
        "P4_ALREADY_LEARNED",
        "P4_NEWLY_REFUTED",
    }

    def __init__(self, seed: int, family: str):
        if family not in self.FAMILIES:
            raise ValueError(family)
        self.seed = int(seed)
        self.family = str(family)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 44]))
        self.Q = _frame(rng, 4)
        self.offset = rng.uniform(-0.22, 0.22, 3)

    def is_unidentifiable(self, x: np.ndarray) -> bool:
        if self.family != "P4_UNIDENT_HIDDEN":
            return False
        r = float(np.dot(np.asarray(x, dtype=float), self.Q[:, 2]))
        return abs(r) > 0.50

    def truth_mean(self, x: np.ndarray, a: int, post_shift: bool = False) -> np.ndarray:
        p, q, r, s = np.asarray(x, dtype=float) @ self.Q
        a = int(a)
        u = float(math.sin(2.3 * p + self.offset[a]))
        v = float(math.tanh(2.3 * q - 0.35 * (a - 1)))
        y0 = 0.85 * u + 0.60 * v + 0.50 * u * v + 0.30 * (a - 1)
        y1 = 0.70 * v - 0.35 * u + 0.15 * s
        if self.family == "P4_INTERVENTION_IDENT" and a == 2:
            # Distinct nonlinear effect only visible when action a==2 is intervened!
            y0 = -0.95 * u + 0.85 * (v ** 2) + 0.75 * math.cos(2.0 * p)
        if self.family == "P4_NEWLY_REFUTED" and post_shift and p > 0.30:
            y0 = -1.10 * u + 0.75 * math.tanh(2.5 * r)
        return np.array([y0, y1])

    def observe(self, x: np.ndarray, a: int, rng: np.random.Generator, post_shift: bool = False) -> np.ndarray:
        y = self.truth_mean(x, a, post_shift=post_shift)
        if self.is_unidentifiable(x):
            hidden = 1.0 if rng.random() < 0.5 else -1.0
            return y + hidden * np.array([1.25, -1.10]) + rng.normal(0.0, 0.04, 2)
        return y + rng.normal(0.0, 0.04, 2)

    def generate_init(self, n: int = 72) -> List[Dict[str, Any]]:
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 401]))
        if self.family == "P4_ALREADY_LEARNED":
            n = int(n * 1.5)
        rows = []
        attempts = 0
        while len(rows) < n and attempts < n * 25:
            attempts += 1
            x = rng.uniform(-1.15, 1.15, 4)
            if self.family == "P4_INTERVENTION_IDENT":
                a = int(rng.integers(0, 2))  # Withhold action a=2 initially!
            else:
                a = int(rng.integers(0, 3))
            y = self.observe(x, a, rng, post_shift=False)
            rows.append({"x": x.tolist(), "a": a, "y": y.tolist()})
        return rows

    def generate_menu(self, n: int = 36) -> List[Dict[str, Any]]:
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 402]))
        menu = []
        for idx in range(n):
            x = rng.uniform(-1.15, 1.15, 4)
            a = int(idx % 3)
            if self.family == "P4_NEWLY_REFUTED" and idx < n // 2:
                # Ensure half of menu probes the shifted region p > 0.30
                p = float(np.dot(x, self.Q[:, 0]))
                if p <= 0.30:
                    x = np.clip(x + (0.65 - p) * self.Q[:, 0], -1.15, 1.15)
            menu.append({"menu_id": idx, "x": x.tolist(), "a": a})
        return menu

    def generate_holdout(self, n: int = 120) -> List[Dict[str, Any]]:
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 403]))
        rows = []
        for idx in range(n):
            x = rng.uniform(-1.15, 1.15, 4)
            a = int(idx % 3)
            y_mean = self.truth_mean(x, a, post_shift=(self.family == "P4_NEWLY_REFUTED"))
            rows.append(
                {
                    "x": x.tolist(),
                    "a": a,
                    "y_true": y_mean.tolist(),
                    "is_unident": bool(self.is_unidentifiable(x)),
                }
            )
        return rows


# =============================================================================
# PHASE 5: SHARED PREDICTION-TRANSITION & CLOSED-LOOP ONLINE PLANNING
# =============================================================================


class Phase5World:
    FAMILIES = {"P5_SHARED_DYNAMICS", "P5_CONFLICT_DYNAMICS", "P5_PARTIAL_SHARED"}
    HORIZON = 3
    SUCCESS_MEAN_COST = 0.42
    ACTION_COST = 0.025

    def __init__(self, seed: int, family: str):
        if family not in self.FAMILIES:
            raise ValueError(family)
        self.seed = int(seed)
        self.family = str(family)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 55]))
        self.Q = _frame(rng, 4)
        self.force = rng.normal(0.0, 0.32, (3, 4))
        self.offset = rng.uniform(-0.22, 0.22, 3)

    def _latents(self, x: np.ndarray, a: int) -> Tuple[float, float, float, float]:
        p, q, r, s = np.asarray(x, dtype=float) @ self.Q
        a = int(a)
        u = float(math.sin(2.4 * p + self.offset[a]))
        v = float(math.tanh(2.4 * q - 0.35 * (a - 1)))
        w = float(math.sin(2.3 * r + 0.35 * (a - 1)))
        z = float(math.tanh(2.2 * s))
        return u, v, w, z

    def truth_y(self, x: np.ndarray, a: int) -> np.ndarray:
        u, v, w, z = self._latents(x, a)
        a = int(a)
        y0 = 0.85 * u + 0.65 * v + 0.55 * u * v + 0.25 * (a - 1)
        y1 = 0.65 * v - 0.35 * u
        return np.array([y0, y1])

    def next_x_det(self, x: np.ndarray, a: int) -> np.ndarray:
        u, v, w, z = self._latents(x, a)
        base = 0.68 * np.asarray(x, dtype=float) + self.force[int(a)]
        if self.family == "P5_SHARED_DYNAMICS":
            delta = 0.34 * u * self.Q[:, 0] + 0.30 * v * self.Q[:, 1] + 0.22 * (u * v) * self.Q[:, 2]
        elif self.family == "P5_CONFLICT_DYNAMICS":
            # Transition depends ONLY on orthogonal (w, z) -> negative transfer if forced to share!
            delta = 0.38 * w * self.Q[:, 2] + 0.34 * z * self.Q[:, 3] + 0.24 * (w * z) * self.Q[:, 0]
        else:  # P5_PARTIAL_SHARED
            delta = 0.36 * u * self.Q[:, 0] + 0.34 * w * self.Q[:, 2]
        return np.clip(base + delta, -1.6, 1.6)

    def generate(self, n: int, key: int, holdout: bool = False) -> List[Dict[str, Any]]:
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, key]))
        rows = []
        for _ in range(n):
            x = rng.uniform(-1.15, 1.15, 4)
            a = int(rng.integers(0, 3))
            y = self.truth_y(x, a) + (rng.normal(0.0, 0.04, 2) if not holdout else 0.0)
            xn = np.clip(self.next_x_det(x, a) + (rng.normal(0.0, 0.07, 4) if not holdout else 0.0), -1.6, 1.6)
            rows.append({"x": x.tolist(), "a": a, "y": y.tolist(), "x_next": xn.tolist()})
        return rows

    def goal_spec(self, i: int) -> Tuple[np.ndarray, float, np.ndarray]:
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 700 + i]))
        return rng.uniform(-1.05, 1.05, 4), float(rng.choice([-0.7, -0.3, 0.3, 0.7])), rng.normal(0.0, 0.14, (self.HORIZON, 4))

    def step_loss(self, y: np.ndarray, target: float, a: int) -> float:
        return float((float(y[0]) - target) ** 2 + self.ACTION_COST * (int(a) != 1))

    def oracles(self, i: int) -> Dict[str, float]:
        """Separates clairvoyant oracle (knows future noise) vs info-feasible upper bound (closed-loop w/ det truth)."""
        x0, target, innovs = self.goal_spec(i)
        # 1. Clairvoyant oracle (knows future innovations)
        best_clair = float("inf")
        for seq in product(range(3), repeat=self.HORIZON):
            cur = x0
            tot = 0.0
            for t, a in enumerate(seq):
                tot += self.step_loss(self.truth_y(cur, a), target, a)
                cur = np.clip(self.next_x_det(cur, a) + innovs[t], -1.6, 1.6)
            best_clair = min(best_clair, tot)

        # 2. Information-feasible upper bound: knows exact det truth, does NOT know future innovs, replans closed-loop!
        cur = x0
        info_tot = 0.0
        for t in range(self.HORIZON):
            rem = self.HORIZON - t
            best_a, best_l = 1, float("inf")
            for seq in product(range(3), repeat=rem):
                px = cur
                pl = 0.0
                for a in seq:
                    pl += self.step_loss(self.truth_y(px, a), target, a)
                    px = self.next_x_det(px, a)
                if pl < best_l:
                    best_l = pl
                    best_a = seq[0]
            info_tot += self.step_loss(self.truth_y(cur, best_a), target, best_a)
            cur = np.clip(self.next_x_det(cur, best_a) + innovs[t], -1.6, 1.6)

        return {
            "clairvoyant_cost": float(best_clair),
            "clairvoyant_success": float(best_clair / self.HORIZON <= self.SUCCESS_MEAN_COST),
            "info_feasible_cost": float(info_tot),
            "info_feasible_success": float(info_tot / self.HORIZON <= self.SUCCESS_MEAN_COST),
        }
