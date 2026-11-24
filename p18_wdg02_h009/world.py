"""Private World Generator for P18 H009 (Compositional Concept Formation & Cumulative Discovery).

SECURITY / INFORMATION BOUNDARY:
- This module holds EVALUATOR_PRIVATE_TRUTH and MUST NEVER be imported by core.py or rivals.py.
- All ground-truth parameters (directions w1, w2, thresholds, composition laws, shift times,
  family names, Oracle structure) live strictly inside this module / evaluator subprocess.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    z_arr = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_arr))


def _unit_vec(rng: np.random.Generator, dim: int = 4) -> np.ndarray:
    v = rng.normal(0.0, 1.0, size=dim)
    n = float(np.linalg.norm(v)) + 1e-12
    return v / n


def _orthonormal_basis(rng: np.random.Generator, dim: int = 4) -> np.ndarray:
    mat = rng.normal(0.0, 1.0, size=(dim, dim))
    q, _ = np.linalg.qr(mat)
    # Deterministic sign convention
    for i in range(dim):
        if q[0, i] < 0:
            q[:, i] *= -1.0
    return q


def _sample_state(rng: np.random.Generator, dim: int = 4, scale: float = 1.25) -> np.ndarray:
    return rng.uniform(-scale, scale, size=dim)


# =============================================================================
# PHASE 1 & PHASE 4 COMPOSITIONAL / CUMULATIVE WORLD (A -> B -> C [-> D])
# =============================================================================


class CompositionalWorldFamily:
    """Generates coherent A -> B -> C -> D worlds with true latent concepts c1*, c2*, c3*.

    Supported families:
      Phase 1:
        - H9_COMP_ABC        : A learns c1* (sharp oblique gate), B learns c2* (nonlinear ridge),
                               C depends nonlinearly on c1* * c2*, c2*^2, and (1 - c1*) * x_proj.
        - H9_EASY_CONTROL    : C is smooth low-degree linear/quadratic in x, a (no c1/c2 needed).
        - H9_FALSE_COMP_TRAP : Early C samples have spurious correlation with c1*, c2*,
                               while true holdout C law follows orthogonal direction w3.
        - H9_UNIDENT_SCOPE   : C contains an unidentifiable hidden-confounder region (x.w3 > 0.25)
                               with irreducible high noise where epistemic HOLD is appropriate.
      Phase 4 (Continuous A -> B -> C -> D, never branched from B):
        - H9D_UPSTREAM_REFUTED: D shifts c1* (threshold/sign flip) while c2* and c2-only channel
                                remain invariant; tests selective upstream->downstream propagation.
        - H9D_UNSEEN_COMBO    : C omits the (c1* > 0.5 & c2* > 0) quadrant during training;
                                D evaluates zero/few-shot on that unseen quadrant + 3-step goals.
    """

    def __init__(self, seed: int, family: str):
        self.seed = int(seed)
        self.family = str(family)
        self.rng = np.random.default_rng(self.seed * 17 + 31)
        self.dim = 4
        self.n_actions = 3
        self.out_dim = 3

        Q = _orthonormal_basis(self.rng, self.dim)
        self.w1 = Q[:, 0]  # oblique direction for c1*
        self.w2 = Q[:, 1]  # oblique direction for c2*
        self.w3 = Q[:, 2]  # orthogonal direction (trap / unident / extra linear)
        self.w4 = Q[:, 3]

        self.tau1 = float(self.rng.uniform(-0.22, 0.22))
        self.beta1 = 14.0
        self.psi2 = float(self.rng.uniform(-0.25, 0.25))

        # World D shifted c1* parameters (for H9D_UPSTREAM_REFUTED)
        self.tau1_D = float(-self.tau1 + (0.45 if self.tau1 >= 0 else -0.45))
        self.flip_c1_D = True

        # Linear base weights per stage (3 actions x 4 dims -> 3 outputs)
        self.lin_A = self.rng.normal(0.0, 0.22, size=(self.n_actions, self.dim, self.out_dim))
        self.lin_B = self.rng.normal(0.0, 0.22, size=(self.n_actions, self.dim, self.out_dim))
        self.lin_C = self.rng.normal(0.0, 0.20, size=(self.n_actions, self.dim, self.out_dim))

        # Action-modulated concept coefficients
        self.gA_c1 = self.rng.uniform(1.15, 1.65, size=(self.n_actions, self.out_dim)) * np.array(
            [[1.0, -0.8, 0.6], [-0.9, 1.1, 0.7], [0.8, 0.9, -1.0]]
        )
        self.gB_c2 = self.rng.uniform(1.10, 1.55, size=(self.n_actions, self.out_dim)) * np.array(
            [[1.0, 0.7, -0.9], [-0.8, 1.0, 0.8], [0.9, -1.0, 0.7]]
        )

        # World C compositional weights:
        #   y0: strong bilinear c1*c2 + c2^2
        #   y1: regime-gated interaction c1*c2 + (1-c1)*(w4.x)
        #   y2: c2-only invariant channel (NO c1 dependence -> tests selective preservation in D!)
        self.c_prod_w = self.rng.uniform(1.55, 2.05, size=(self.n_actions, 2)) * np.array(
            [[1.0, -0.9], [-1.0, 1.1], [0.85, 0.95]]
        )
        self.c_sq_w = self.rng.uniform(0.55, 0.85, size=(self.n_actions, 2))
        self.c_c2_only_w = self.rng.uniform(1.15, 1.55, size=self.n_actions) * np.array([1.0, -0.9, 0.8])
        self.c_lin_gate_w = self.rng.uniform(0.75, 1.10, size=self.n_actions)

        # Easy control weights
        self.easy_quad = self.rng.normal(0.0, 0.25, size=(self.n_actions, self.dim, self.out_dim))

        # False trap weights
        self.trap_w3 = self.rng.uniform(1.25, 1.65, size=(self.n_actions, self.out_dim))

        # Dynamics parameters (coherent across actions)
        self.act_delta = np.array(
            [
                0.38 * self.w1 - 0.18 * self.w2 + 0.12 * self.w3,
                -0.34 * self.w1 + 0.36 * self.w2 - 0.10 * self.w3,
                0.22 * self.w1 + 0.34 * self.w2 + 0.22 * self.w4,
            ]
        )
        self.noise_std = 0.045

        # Stage-specific RNGs for deterministic sampling
        self.stage_rngs: Dict[str, np.random.Generator] = {}
        self.step_counts: Dict[str, int] = {}

    def c1_star(self, x: np.ndarray, stage: str = "A") -> float:
        if stage == "D" and self.family == "H9D_UPSTREAM_REFUTED":
            # Upstream concept c1* shifts in D (flipped & shifted threshold)
            s = float(np.dot(self.w1, x) - self.tau1_D)
            val = float(_sigmoid(-self.beta1 * s)) if self.flip_c1_D else float(_sigmoid(self.beta1 * s))
            return val
        s = float(np.dot(self.w1, x) - self.tau1)
        return float(_sigmoid(self.beta1 * s))

    def c2_star(self, x: np.ndarray, a: int) -> float:
        s = float(np.dot(self.w2, x) + 0.38 * (int(a) - 1) - self.psi2)
        return float(math.sin(2.6 * s) + 0.55 * math.tanh(2.5 * s))

    def true_mean_y(self, stage: str, x: np.ndarray, a: int) -> np.ndarray:
        a = int(a)
        c1 = self.c1_star(x, stage=stage)
        c2 = self.c2_star(x, a)

        if stage == "A":
            base = x @ self.lin_A[a]
            return base + self.gA_c1[a] * (2.0 * c1 - 1.0)

        if stage == "B":
            base = x @ self.lin_B[a]
            return base + self.gB_c2[a] * c2

        # Stage C or D
        if self.family == "H9_EASY_CONTROL":
            base = x @ self.lin_C[a]
            quad = (x ** 2) @ self.easy_quad[a]
            return base + quad

        if self.family == "H9_FALSE_COMP_TRAP":
            # True world law uses w3 nonlinearly, NOT c1*c2!
            base = x @ self.lin_C[a]
            s3 = float(np.dot(self.w3, x) + 0.3 * (a - 1))
            f3 = math.tanh(2.5 * s3) + 0.45 * (s3 ** 2)
            return base + self.trap_w3[a] * f3

        if self.family == "H9_UNIDENT_SCOPE":
            base = x @ self.lin_C[a]
            y = np.zeros(self.out_dim, dtype=float)
            y[0] = base[0] + self.c_prod_w[a, 0] * (2.0 * c1 - 1.0) * c2
            y[1] = base[1] + self.c_prod_w[a, 1] * (2.0 * c1 - 1.0) * c2
            y[2] = base[2] + self.c_c2_only_w[a] * c2
            return y

        # H9_COMP_ABC, H9D_UPSTREAM_REFUTED, H9D_UNSEEN_COMBO
        base = x @ self.lin_C[a]
        c1_signed = 2.0 * c1 - 1.0
        y = np.zeros(self.out_dim, dtype=float)
        # y0 & y1 depend nonlinearly on BOTH c1 and c2
        y[0] = (
            base[0]
            + self.c_prod_w[a, 0] * c1_signed * c2
            + self.c_sq_w[a, 0] * (c2 ** 2 - 0.5)
        )
        y[1] = (
            base[1]
            + self.c_prod_w[a, 1] * c1_signed * c2
            + self.c_lin_gate_w[a] * (1.0 - c1) * float(np.dot(self.w4, x))
        )
        # y2 depends ONLY on c2 (invariant to c1 shift in H9D_UPSTREAM_REFUTED!)
        y[2] = base[2] + self.c_c2_only_w[a] * c2 + 0.35 * (c2 ** 2 - 0.5)
        return y

    def is_unidentifiable_region(self, stage: str, x: np.ndarray) -> bool:
        if self.family != "H9_UNIDENT_SCOPE" or stage not in ("C", "D"):
            return False
        return float(np.dot(self.w3, x)) > 0.22

    def step_transition(self, stage: str, x: np.ndarray, a: int) -> np.ndarray:
        a = int(a)
        c1 = self.c1_star(x, stage=stage)
        c2 = self.c2_star(x, a)
        nxt = 0.72 * x + self.act_delta[a]
        if stage in ("C", "D") and self.family not in ("H9_EASY_CONTROL", "H9_FALSE_COMP_TRAP"):
            nxt = nxt + 0.22 * (2.0 * c1 - 1.0) * c2 * self.w4
        return np.clip(nxt, -1.45, 1.45)

    def sample_stage_x(self, stage: str, step_idx: int, rng: np.random.Generator) -> np.ndarray:
        if self.family == "H9_FALSE_COMP_TRAP" and stage == "C" and step_idx < 16:
            # First 16 samples lie on a confounded slice where w3.x correlates with c1*c2!
            for _ in range(120):
                x = _sample_state(rng, self.dim, 1.25)
                c1s = 2.0 * self.c1_star(x, "C") - 1.0
                c2_0 = self.c2_star(x, 1)
                s3 = float(np.dot(self.w3, x))
                if abs(s3 - 0.75 * c1s * c2_0) < 0.30:
                    return x
            return _sample_state(rng, self.dim, 1.25)

        if self.family == "H9D_UNSEEN_COMBO" and stage == "C":
            # Exclude quadrant (c1* > 0.5 AND c2*(x, 1) > 0.15) during C training!
            for _ in range(120):
                x = _sample_state(rng, self.dim, 1.25)
                if not (self.c1_star(x, "C") > 0.5 and self.c2_star(x, 1) > 0.10):
                    return x
            return _sample_state(rng, self.dim, 1.25)

        return _sample_state(rng, self.dim, 1.25)

    def observe(
        self, stage: str, x: np.ndarray, a: int, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray]:
        y_mean = self.true_mean_y(stage, x, a)
        if self.is_unidentifiable_region(stage, x):
            # Irreducible unobserved hidden binary confounder flips output wildly
            hidden = 1.0 if rng.random() < 0.5 else -1.0
            y_obs = y_mean + hidden * np.array([1.25, -1.15, 0.95]) + rng.normal(0.0, self.noise_std, size=self.out_dim)
        else:
            y_obs = y_mean + rng.normal(0.0, self.noise_std, size=self.out_dim)
        x_next = self.step_transition(stage, x, a)
        return y_obs, x_next

    def generate_holdout(self, stage: str, n: int = 160, unseen_quadrant_only: bool = False) -> List[Dict[str, Any]]:
        rng = np.random.default_rng(self.seed * 101 + ord(stage) * 13 + (777 if unseen_quadrant_only else 0))
        rows = []
        attempts = 0
        while len(rows) < n and attempts < n * 40:
            attempts += 1
            x = _sample_state(rng, self.dim, 1.25)
            a = int(len(rows) % self.n_actions)
            c1 = self.c1_star(x, stage=stage)
            c2 = self.c2_star(x, a)
            if unseen_quadrant_only:
                if not (c1 > 0.5 and c2 > 0.10):
                    continue
            y_mean = self.true_mean_y(stage, x, a)
            rows.append(
                {
                    "x": x.tolist(),
                    "a": a,
                    "y_true": y_mean.tolist(),
                    "is_unident": bool(self.is_unidentifiable_region(stage, x)),
                    "c1_true": float(c1),
                    "c2_true": float(c2),
                    "in_unseen_quadrant": bool(c1 > 0.5 and c2 > 0.10),
                }
            )
        return rows

    def generate_goals(self, stage: str, n_goals: int = 8, horizon: int = 3) -> List[Dict[str, Any]]:
        """Generate public numeric 3-step goal specs (NO family name exposed)."""
        rng = np.random.default_rng(self.seed * 211 + ord(stage) * 19)
        goals = []
        for g_idx in range(n_goals):
            x0 = _sample_state(rng, self.dim, 1.0)
            if self.family == "H9D_UNSEEN_COMBO" and stage == "D":
                # Encourage trajectories visiting the unseen quadrant via reward weights on y0, y1
                rw = np.array([1.2, -0.8 if g_idx % 2 == 0 else 0.9, 0.5], dtype=float)
            else:
                rw = rng.normal(0.0, 1.0, size=self.out_dim)
                rw = rw / (float(np.linalg.norm(rw)) + 1e-12)
            target = float(rng.uniform(0.8, 1.6))
            # Compute optimal 3-step action sequence privately for regret measurement
            best_ret = -1e18
            best_seq = (0, 0, 0)
            for a0 in range(self.n_actions):
                for a1 in range(self.n_actions):
                    for a2 in range(self.n_actions):
                        seq = (a0, a1, a2)
                        ret = self.eval_goal_sequence(stage, x0, seq, rw, target)
                        if ret > best_ret:
                            best_ret = ret
                            best_seq = seq
            goals.append(
                {
                    "goal_id": g_idx,
                    "x0": x0.tolist(),
                    "reward_weights": rw.tolist(),
                    "target": target,
                    "horizon": horizon,
                    # Private fields stripped before sending to Core:
                    "_oracle_best_return": float(best_ret),
                    "_oracle_best_seq": list(best_seq),
                }
            )
        return goals

    def eval_goal_sequence(
        self,
        stage: str,
        x0: np.ndarray,
        action_seq: Tuple[int, ...] | List[int],
        reward_weights: np.ndarray,
        target: float,
        trace: list | None = None,
    ) -> float:
        x = np.array(x0, dtype=float)
        total = 0.0
        for a in action_seq:
            y = self.true_mean_y(stage, x, int(a))
            score = float(np.dot(reward_weights, y))
            reward = -((score - target) ** 2)
            total += reward
            next_x = self.step_transition(stage, x, int(a))
            if trace is not None:
                trace.append({"x": x.tolist(), "action": int(a), "reward": reward,
                              "next_x": next_x.tolist()})
            x = next_x
        return float(total)

    def oracle_features(self, stage: str, x: np.ndarray, a: int) -> np.ndarray:
        """Private Oracle basis used ONLY inside Evaluator for ORACLE_STRUCTURE upper bound."""
        c1 = self.c1_star(x, stage=stage)
        c2 = self.c2_star(x, a)
        c1s = 2.0 * c1 - 1.0
        a_oh = np.zeros(self.n_actions, dtype=float)
        a_oh[int(a)] = 1.0
        base = np.concatenate([x, x ** 2, [1.0, c1s, c2, c1s * c2, c2 ** 2, (1.0 - c1) * float(np.dot(self.w4, x))]])
        if self.family == "H9_FALSE_COMP_TRAP":
            s3 = float(np.dot(self.w3, x) + 0.3 * (int(a) - 1))
            base = np.concatenate([base, [math.tanh(2.5 * s3), s3 ** 2]])
        return np.kron(a_oh, base)


# =============================================================================
# PHASE 2: HIGH-FANOUT / FEW-SHOT SHARED FACTOR WORLD (H9-A)
# =============================================================================


class HighFanoutSharedWorld:
    """High-fanout K-output world testing shared factor utility boundary vs n_post input steps.

    Families:
      - H9A_SHARED_CLEAN        : Shared latent factor shifts across K outputs, independent noise.
      - H9A_SHARED_CORR_NOISE   : Shared latent factor shifts, strongly correlated cross-channel noise.
      - H9A_PRIVATE_SHIFT_ONLY  : Only 25% of channels undergo private shifts; 75% remain unchanged.
      - H9A_MISSPECIFIED_SHARING: Pre-shift shares loading l, post-shift shifts orthogonally per channel.
    """

    def __init__(self, seed: int, family: str, K: int):
        self.seed = int(seed)
        self.family = str(family)
        self.K = int(K)
        self.dim = 4
        self.n_actions = 3
        self.rng = np.random.default_rng(self.seed * 37 + self.K * 13 + 7)

        # Shared smooth nonlinear feature map (fixed in truth)
        self.rff_W = self.rng.normal(0.0, 0.9, size=(self.dim + 1, 10))
        self.rff_b = self.rng.uniform(0.0, 2.0 * math.pi, size=10)

        # Base channel-specific weights: (10, K)
        self.W_base = self.rng.normal(0.0, 0.25, size=(10, self.K))

        # Shared loading vector l in R^K (unit-scale entries so ||l||^2 ~ K)
        signs = self.rng.choice([-1.0, 1.0], size=self.K)
        self.loadings = signs * self.rng.uniform(0.85, 1.25, size=self.K)

        # Pre-shift shared factor coefficients u_pre in R^10
        self.u_pre = self.rng.normal(0.0, 0.55, size=10)

        # Post-shift shared factor coefficients u_post in R^10 (strong genuine shift)
        delta_u = self.rng.normal(0.0, 0.95, size=10)
        delta_u = delta_u / (float(np.linalg.norm(delta_u)) + 1e-12) * 2.4
        self.u_post = self.u_pre + delta_u

        # Private shift matrices for H9A_PRIVATE_SHIFT_ONLY & H9A_MISSPECIFIED_SHARING
        self.private_mask = np.zeros(self.K, dtype=bool)
        n_priv = max(1, self.K // 4)
        self.private_mask[:n_priv] = True
        self.W_priv_delta = np.zeros((10, self.K), dtype=float)
        for k in range(self.K):
            if self.private_mask[k]:
                d_k = self.rng.normal(0.0, 1.0, size=10)
                self.W_priv_delta[:, k] = d_k / (float(np.linalg.norm(d_k)) + 1e-12) * 2.1

        # Misspecified sharing: orthogonal per-channel post-shift (zero mean along loadings!)
        raw_misspec = self.rng.normal(0.0, 1.0, size=(10, self.K))
        # Project out loadings direction so true post-shift has ZERO component along self.loadings
        l_unit = self.loadings / (float(np.linalg.norm(self.loadings)) + 1e-12)
        raw_misspec = raw_misspec - np.outer(raw_misspec @ l_unit, l_unit)
        for k in range(self.K):
            raw_misspec[:, k] = raw_misspec[:, k] / (float(np.linalg.norm(raw_misspec[:, k])) + 1e-12) * 1.9
        self.W_misspec_delta = raw_misspec

        self.noise_std = 0.42  # Non-trivial noise so K-fanout averaging matters at small n_post!

    def _phi(self, x: np.ndarray, a: int) -> np.ndarray:
        xa = np.concatenate([x, [float(a - 1) * 0.6]])
        return np.cos(xa @ self.rff_W + self.rff_b) * math.sqrt(2.0 / 10.0)

    def true_mean_y(self, x: np.ndarray, a: int, post_shift: bool) -> np.ndarray:
        z = self._phi(x, a)
        base = z @ self.W_base
        if not post_shift:
            return base + float(np.dot(z, self.u_pre)) * self.loadings

        if self.family in ("H9A_SHARED_CLEAN", "H9A_SHARED_CORR_NOISE"):
            return base + float(np.dot(z, self.u_post)) * self.loadings
        if self.family == "H9A_PRIVATE_SHIFT_ONLY":
            return base + float(np.dot(z, self.u_pre)) * self.loadings + (z @ self.W_priv_delta)
        if self.family == "H9A_MISSPECIFIED_SHARING":
            return base + float(np.dot(z, self.u_pre)) * self.loadings + (z @ self.W_misspec_delta)
        raise ValueError(f"Unknown Phase 2 family: {self.family}")

    def observe(self, x: np.ndarray, a: int, post_shift: bool, rng: np.random.Generator) -> np.ndarray:
        y_mean = self.true_mean_y(x, a, post_shift)
        if self.family == "H9A_SHARED_CORR_NOISE":
            # Strongly correlated noise along loadings direction (rho ~ 0.85) -> defeats naive K-averaging
            shared_eps = rng.normal(0.0, self.noise_std * 0.92) * (
                self.loadings / (float(np.mean(np.abs(self.loadings))) + 1e-12)
            )
            indep_eps = rng.normal(0.0, self.noise_std * 0.39, size=self.K)
            return y_mean + shared_eps + indep_eps
        return y_mean + rng.normal(0.0, self.noise_std, size=self.K)

    def generate_dataset(self, n_pre: int = 42, max_n_post: int = 24, holdout_n: int = 120) -> Dict[str, Any]:
        rng = np.random.default_rng(self.seed * 89 + self.K * 29)
        pre_rows = []
        for i in range(n_pre):
            x = _sample_state(rng, self.dim, 1.2)
            a = int(i % self.n_actions)
            y = self.observe(x, a, False, rng)
            pre_rows.append({"x": x.tolist(), "a": a, "y": y.tolist()})

        post_rows = []
        for i in range(max_n_post):
            x = _sample_state(rng, self.dim, 1.2)
            a = int(i % self.n_actions)
            y = self.observe(x, a, True, rng)
            post_rows.append({"x": x.tolist(), "a": a, "y": y.tolist()})

        holdout_rows = []
        for i in range(holdout_n):
            x = _sample_state(rng, self.dim, 1.2)
            a = int(i % self.n_actions)
            y_true = self.true_mean_y(x, a, True)
            holdout_rows.append({"x": x.tolist(), "a": a, "y_true": y_true.tolist()})

        return {
            "K": self.K,
            "pre_rows": pre_rows,
            "post_rows": post_rows,
            "holdout_rows": holdout_rows,
            "private_mask": self.private_mask.tolist(),
        }


# =============================================================================
# PHASE 3: HYPOTHESIS-SPECIFIC FAILURE MEMORY WORLD (H9-C)
# =============================================================================


class FailureMemoryContentWorld:
    """Multi-direction falsification world where global leverage is an explicit distractor.

    Orthonormal directions v1, v2, v3, v4:
      - Stage A: True law has active feature along v_ref (chosen as v1 or v2 by seed).
                 Core learns h_0 (which predicts strong response along v_ref).
      - Stage C: True law drops/inverts v_ref -> Core refutes h_0 and learns h_C,
                 storing serialized h_0 in failure_memory!
      - Stage D: Active menu (24 candidates):
                 - 8 probes along v1 (||x|| ~ 0.95)
                 - 8 probes along v2 (||x|| ~ 0.95)
                 - 8 distractor probes along v3 with HIGHER norm (||x|| ~ 1.55 -> highest global leverage!)
        Sub-regimes:
          - H9C_FM_MULTI_DIR      : True Stage D law re-activates a new/inverted signal along v_ref!
                                    Only re-executing h_0 vs h_C discriminates v_ref from v_other & v3.
          - H9C_FM_REVALID        : True Stage D law restores h_0 exactly -> tests re-approval vs
                                    PERMANENT_REJECTION + faster identification via h_0 disagreement.
          - H9C_FM_MISAPPLIED_TRAP: True Stage D shift occurs along v3 (NOT v_ref!), testing H9-E
                                    negative contamination when old failure memory is misapplied.
    """

    def __init__(self, seed: int, family: str):
        self.seed = int(seed)
        self.family = str(family)
        self.dim = 4
        self.n_actions = 3
        self.out_dim = 2
        self.rng = np.random.default_rng(self.seed * 53 + 19)

        Q = _orthonormal_basis(self.rng, self.dim)
        self.v1 = Q[:, 0]
        self.v2 = Q[:, 1]
        self.v3 = Q[:, 2]  # High-leverage distractor direction
        self.v4 = Q[:, 3]

        # Seed chooses which direction (0 -> v1, 1 -> v2) is the refuted hypothesis direction!
        self.ref_dir_idx = int(self.seed % 2)
        self.v_ref = self.v1 if self.ref_dir_idx == 0 else self.v2
        self.v_other = self.v2 if self.ref_dir_idx == 0 else self.v1

        self.W_base = self.rng.normal(0.0, 0.25, size=(self.n_actions, self.dim, self.out_dim))
        self.alpha_ref = np.array([[1.65, -1.45], [-1.50, 1.60], [1.40, 1.55]])
        self.alpha_v3 = np.array([[1.55, 1.35], [-1.45, 1.50], [1.30, -1.60]])
        self.noise_std = 0.05

    def _bump(self, proj: float, a: int) -> float:
        s = proj + 0.25 * (int(a) - 1)
        return float(math.tanh(2.4 * s))

    def true_mean_y(self, stage: str, x: np.ndarray, a: int) -> np.ndarray:
        a = int(a)
        base = x @ self.W_base[a]
        p_ref = float(np.dot(self.v_ref, x))
        p_v3 = float(np.dot(self.v3, x))

        if stage == "A":
            return base + self.alpha_ref[a] * self._bump(p_ref, a)

        if stage == "C":
            # h_0 (active along v_ref) is REFUTED in C (sign reversed / nullified)
            return base - 0.85 * self.alpha_ref[a] * self._bump(p_ref, a)

        if stage == "D":
            if self.family == "H9C_FM_MULTI_DIR":
                # New shift happens along v_ref (different amplitude + phase from C)
                return base + 1.15 * self.alpha_ref[a] * self._bump(p_ref, a)
            if self.family == "H9C_FM_REVALID":
                # Exact Stage A law (refuted h_0) becomes VALID again!
                return base + self.alpha_ref[a] * self._bump(p_ref, a)
            if self.family == "H9C_FM_MISAPPLIED_TRAP":
                # Stage C's v_ref stays unchanged, while true shift is on v3 (misapplied memory trap!)
                return (
                    base
                    - 0.85 * self.alpha_ref[a] * self._bump(p_ref, a)
                    + self.alpha_v3[a] * self._bump(p_v3, a)
                )
        raise ValueError(f"Unknown stage/family: {stage}/{self.family}")

    def observe(self, stage: str, x: np.ndarray, a: int, rng: np.random.Generator) -> np.ndarray:
        return self.true_mean_y(stage, x, a) + rng.normal(0.0, self.noise_std, size=self.out_dim)

    def generate_stage_rows(self, stage: str, n: int = 36) -> List[Dict[str, Any]]:
        rng = np.random.default_rng(self.seed * 71 + ord(stage) * 17)
        rows = []
        for i in range(n):
            x = _sample_state(rng, self.dim, 1.05)
            a = int(i % self.n_actions)
            y = self.observe(stage, x, a, rng)
            rows.append({"x": x.tolist(), "a": a, "y": y.tolist()})
        return rows

    def generate_d_menu(self, menu_size: int = 24) -> List[Dict[str, Any]]:
        """Generate D menu: 1/3 along v1, 1/3 along v2, 1/3 high-leverage distractors along v3."""
        rng = np.random.default_rng(self.seed * 131 + 9)
        per_group = menu_size // 3
        menu = []
        idx = 0
        for grp_name, direction, mag in [
            ("v1", self.v1, 0.95),
            ("v2", self.v2, 0.95),
            ("v3_distractor", self.v3, 1.58),
        ]:
            for j in range(per_group):
                sgn = 1.0 if j % 2 == 0 else -1.0
                jitter = rng.normal(0.0, 0.08, size=self.dim)
                x = sgn * mag * direction + jitter
                a = int(j % self.n_actions)
                menu.append(
                    {
                        "menu_id": idx,
                        "x": x.tolist(),
                        "a": a,
                        "_group": grp_name,
                        "_is_ref_dir": bool(
                            (grp_name == "v1" and self.ref_dir_idx == 0)
                            or (grp_name == "v2" and self.ref_dir_idx == 1)
                        ),
                    }
                )
                idx += 1
        return menu

    def generate_d_holdout(self, n: int = 140) -> List[Dict[str, Any]]:
        rng = np.random.default_rng(self.seed * 193 + 5)
        rows = []
        for i in range(n):
            # Mix general states and directional states
            if i % 3 == 0:
                x = rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 1.2) * self.v_ref + rng.normal(0.0, 0.2, size=self.dim)
            elif i % 3 == 1:
                x = rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 1.2) * self.v3 + rng.normal(0.0, 0.2, size=self.dim)
            else:
                x = _sample_state(rng, self.dim, 1.1)
            a = int(i % self.n_actions)
            y_true = self.true_mean_y("D", x, a)
            rows.append({"x": x.tolist(), "a": a, "y_true": y_true.tolist()})
        return rows
