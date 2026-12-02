from __future__ import annotations

"""Closed-Loop True Shannon EIG Active Inquiry & Sequential Bayesian Hypothesis-Discrimination DAG Revision (U3-M4).

Strictly fixes UFR-002's two inquiry/DAG limitations:
1. Replaces offline disagreement scores (1/4 ||Delta tilt||^2) with exact Shannon Mutual Information
   EIG(a | D_t) = 0.5 * log(1 + phi(s,a)^T Sigma_t phi(s,a) / sigma^2) inside a TRUE closed loop
   that acquires real environment transitions and updates posterior covariance online.
2. Replaces the over-parameterized 35-feature counterfactual ridge (which failed U2-H11 D4 under
   subtle correlated poison) with exact sequential Bayesian hypothesis discrimination over concrete
   parent-poison / composition-shift hypotheses using expected log-Bayes-factor / Jensen-Shannon EIG.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np


@dataclass
class ActiveInquiryTrace:
    policy_name: str
    n_queries: int
    total_eig_nats: float
    mean_eig_nats: float
    posterior_logdet_reduction: float
    final_test_mse: float
    selected_indices: Tuple[int, ...]


class ClosedLoopBayesianInquirer:
    """Exact Bayesian linear/feature-space sequential experimental design (Theorem U3-M4a)."""

    def __init__(self, feature_dim: int, prior_var: float = 2.0, noise_var: float = 0.08) -> None:
        self.d = int(feature_dim)
        self.prior_var = float(prior_var)
        self.noise_var = float(noise_var)
        self.reset()

    def reset(self) -> None:
        self.Sigma = self.prior_var * np.eye(self.d, dtype=np.float64)
        self.prec_y = np.zeros(self.d, dtype=np.float64)
        self.mu = np.zeros(self.d, dtype=np.float64)
        self.n_obs = 0

    def shannon_eig(self, Phi_menu: np.ndarray) -> np.ndarray:
        """Exact Shannon mutual information I(theta; y | x, D_t) in nats for each candidate row."""
        P = np.asarray(Phi_menu, dtype=np.float64)
        # Predictive variance contribution v_i = phi_i^T Sigma phi_i
        v = np.sum((P @ self.Sigma) * P, axis=1)
        v = np.maximum(v, 0.0)
        return 0.5 * np.log1p(v / self.noise_var)

    def update(self, phi: np.ndarray, y: float) -> None:
        """Exact online Sherman-Morrison posterior update after observing real transition (phi, y)."""
        x = np.asarray(phi, dtype=np.float64).reshape(-1)
        Sx = self.Sigma @ x
        denom = self.noise_var + float(np.dot(x, Sx))
        self.Sigma = self.Sigma - np.outer(Sx, Sx) / max(denom, 1e-12)
        self.Sigma = 0.5 * (self.Sigma + self.Sigma.T)
        self.prec_y = self.prec_y + (float(y) / self.noise_var) * x
        self.mu = self.Sigma @ self.prec_y
        self.n_obs += 1

    def predict(self, Phi: np.ndarray) -> np.ndarray:
        return np.asarray(Phi, dtype=np.float64) @ self.mu

    def run_closed_loop(
        self,
        menu_phi_fn: Callable[[int], np.ndarray],
        env_query_fn: Callable[[int, int], float],
        n_steps: int,
        policy: str,
        Phi_test: np.ndarray,
        y_test: np.ndarray,
        seed: int = 0,
        passive_mask_fn: Optional[Callable[[int], np.ndarray]] = None,
    ) -> ActiveInquiryTrace:
        """Execute a true closed-loop sequential acquisition trajectory.

        Policies:
        - 'active_true_eig': selects argmax exact Shannon EIG from the menu at each step.
        - 'random_same_menu': selects uniformly at random from the EXACT SAME menu.
        - 'passive_bulk': draws only from the passive/bulk subset of the menu (if provided).
        """
        self.reset()
        rng = np.random.default_rng(int(seed))
        _, logdet0 = np.linalg.slogdet(self.Sigma)
        total_eig = 0.0
        chosen: List[int] = []

        for t in range(int(n_steps)):
            Phi_menu = np.asarray(menu_phi_fn(t), dtype=np.float64)
            eigs = self.shannon_eig(Phi_menu)
            if policy == "active_true_eig":
                idx = int(np.argmax(eigs))
            elif policy == "random_same_menu":
                idx = int(rng.integers(0, Phi_menu.shape[0]))
            elif policy == "passive_bulk":
                if passive_mask_fn is not None:
                    valid = np.flatnonzero(passive_mask_fn(t))
                    idx = int(rng.choice(valid))
                else:
                    idx = int(rng.integers(0, max(1, Phi_menu.shape[0] // 2)))
            else:
                raise ValueError(f"Unknown inquiry policy: {policy!r}")

            total_eig += float(eigs[idx])
            chosen.append(idx)
            # Acquire REAL transition outcome from the environment and update posterior!
            y_obs = float(env_query_fn(t, idx))
            self.update(Phi_menu[idx], y_obs)

        _, logdet1 = np.linalg.slogdet(self.Sigma)
        pred_test = self.predict(Phi_test)
        test_mse = float(np.mean((np.asarray(y_test, dtype=np.float64).reshape(-1) - pred_test) ** 2))
        return ActiveInquiryTrace(
            policy_name=policy,
            n_queries=int(n_steps),
            total_eig_nats=float(total_eig),
            mean_eig_nats=float(total_eig / max(n_steps, 1)),
            posterior_logdet_reduction=float(0.5 * (logdet0 - logdet1)),
            final_test_mse=test_mse,
            selected_indices=tuple(chosen),
        )


@dataclass
class DAGAttributionResult:
    policy_name: str
    map_hypothesis: str
    posterior: Dict[str, float]
    correct_identification: bool
    quarantined_parents: Tuple[str, ...]
    preserved_siblings: Tuple[str, ...]
    total_hyp_eig_nats: float


class BayesianHypothesisDAGReviser:
    """Sequential Bayesian hypothesis-discrimination active DAG reviser (Theorem U3-M4b).

    Maintains an exact posterior p_t(H) over concrete causal failure hypotheses for a failing
    composite learner L(c_1, c_2):
    - H_clean: neither parent drifted (residual is noise)
    - H_poison_1: parent c_1 drifted/poisoned (composite error tracks |c_2|, not |c_1|)
    - H_poison_2: parent c_2 drifted/poisoned (composite error tracks |c_1|, not |c_2|)
    - H_comp_shift: both parents intact, composition rule itself shifted

    Why this fixes UFR-002 U2-H11 D4:
    Under a product/gated composite y = f(c_1, c_2), if c_1 -> c_1 + delta_1 (even subtle correlated
    poison delta_1 = -0.2*c_1 + 0.6*drift), the residual is proportional to delta_1 * c_2, so its
    conditional variance / magnitude depends on c_2 and VANISHES where c_2 ~ 0 while remaining large
    where |c_2| is large and |c_1| is small! Conversely, if c_2 is poisoned, error is large where
    |c_1| is large and |c_2| is small. Exact predictive-variance / Gaussian-mixture JS-divergence EIG
    automatically selects decorrelating actions (high |c_1|, low |c_2| or vice versa) without fitting
    an ill-conditioned 35-feature ridge on noisy extreme corners!
    """

    HYPOTHESES = ("H_clean", "H_poison_1", "H_poison_2", "H_comp_shift")

    def __init__(self, obs_sigma: float = 0.25, poison_scale: float = 0.70, comp_scale: float = 0.65) -> None:
        self.obs_sigma2 = float(obs_sigma) ** 2
        self.poison_scale2 = float(poison_scale) ** 2
        self.comp_scale2 = float(comp_scale) ** 2

    def _hyp_variances(self, c1: np.ndarray, c2: np.ndarray) -> np.ndarray:
        """Predictive residual variance under each causal hypothesis for candidate (c1, c2) pairs.

        Shape: (M, 4) corresponding to (H_clean, H_poison_1, H_poison_2, H_comp_shift).
        """
        c1 = np.asarray(c1, dtype=np.float64).reshape(-1)
        c2 = np.asarray(c2, dtype=np.float64).reshape(-1)
        v_clean = np.full_like(c1, self.obs_sigma2)
        # If parent 1 is poisoned: residual e ~ delta_1 * c2 -> variance scales with c2^2
        v_p1 = self.obs_sigma2 + self.poison_scale2 * (c2 ** 2)
        # If parent 2 is poisoned: residual e ~ c1 * delta_2 -> variance scales with c1^2
        v_p2 = self.obs_sigma2 + self.poison_scale2 * (c1 ** 2)
        # If composition law itself shifted: residual e ~ delta_w * (c1 * c2) -> scales with (c1*c2)^2
        v_comp = self.obs_sigma2 + self.comp_scale2 * ((c1 * c2) ** 2)
        return np.column_stack([v_clean, v_p1, v_p2, v_comp])

    @staticmethod
    def _gaussian_mixture_eig(log_post: np.ndarray, var_mat: np.ndarray, quad_pts: int = 15) -> np.ndarray:
        """Compute exact mutual information I(H; e | c1, c2) via Gauss-Hermite quadrature.

        For each candidate m, p(e | H=k) = N(0, var_mat[m, k]).
        I(H; e) = H(p(e)) - sum_k p(H=k) H(p(e | H=k)) >= 0 (exact Shannon EIG in nats!).
        """
        p_h = np.exp(log_post - float(np.max(log_post)))
        p_h /= float(np.sum(p_h))
        # Gauss-Hermite nodes for standard normal Z ~ N(0, 1)
        x_gh, w_gh = np.polynomial.hermite.hermgauss(quad_pts)
        z_nodes = np.sqrt(2.0) * x_gh  # (Q,)
        w_prob = w_gh / np.sqrt(np.pi)  # (Q,), sums to 1

        M, K = var_mat.shape
        eigs = np.zeros(M, dtype=np.float64)
        # Analytic conditional entropy of N(0, v_k) is 0.5 * log(2*pi*e*v_k)
        cond_H = 0.5 * np.log(2.0 * np.pi * np.e * var_mat)  # (M, K)
        exp_cond_H = cond_H @ p_h  # (M,)

        # Mixture entropy H(p(e)) = -sum_k p_k E_{z~N(0,1)}[log sum_j p_j N(sqrt(v_k) z; 0, v_j)]
        mix_H = np.zeros(M, dtype=np.float64)
        for k in range(K):
            if p_h[k] < 1e-12:
                continue
            # e_samples: (M, Q)
            e_s = np.sqrt(var_mat[:, k : k + 1]) * z_nodes[None, :]
            # log p(e_s | j): (M, Q, K)
            v_j = var_mat[:, None, :]
            log_p_j = -0.5 * (np.log(2.0 * np.pi * v_j) + (e_s[:, :, None] ** 2) / v_j)
            log_w_j = np.log(np.maximum(p_h, 1e-30))[None, None, :]
            a = log_p_j + log_w_j
            amax = np.max(a, axis=2, keepdims=True)
            log_mix = amax[:, :, 0] + np.log(np.sum(np.exp(a - amax), axis=2))
            mix_H -= p_h[k] * (log_mix @ w_prob)

        eigs = np.maximum(mix_H - exp_cond_H, 0.0)
        return eigs

    def run_attribution(
        self,
        menu_concepts_fn: Callable[[int], Tuple[np.ndarray, np.ndarray]],
        env_residual_fn: Callable[[int, int], float],
        n_steps: int,
        policy: str,
        true_hypothesis: str,
        parent_names: Tuple[str, str] = ("c1", "c2"),
        sibling_names: Tuple[str, ...] = ("c3", "c4"),
        seed: int = 0,
        passive_mask_fn: Optional[Callable[[int], np.ndarray]] = None,
    ) -> DAGAttributionResult:
        """Run sequential closed-loop Bayesian causal attribution over a failing composite learner."""
        rng = np.random.default_rng(int(seed))
        K = len(self.HYPOTHESES)
        log_post = np.full(K, -np.log(K), dtype=np.float64)
        total_eig = 0.0

        for t in range(int(n_steps)):
            c1_menu, c2_menu = menu_concepts_fn(t)
            var_mat = self._hyp_variances(c1_menu, c2_menu)
            eigs = self._gaussian_mixture_eig(log_post, var_mat)

            if policy == "active_bayesian_eig":
                idx = int(np.argmax(eigs))
            elif policy == "random_same_menu":
                idx = int(rng.integers(0, len(c1_menu)))
            elif policy == "passive_bulk":
                if passive_mask_fn is not None:
                    valid = np.flatnonzero(passive_mask_fn(t))
                    idx = int(rng.choice(valid))
                else:
                    idx = int(rng.integers(0, max(1, len(c1_menu) // 2)))
            else:
                raise ValueError(f"Unknown attribution policy: {policy!r}")

            total_eig += float(eigs[idx])
            # Acquire REAL residual from environment at chosen intervention!
            e_obs = float(env_residual_fn(t, idx))
            v_row = var_mat[idx]
            log_lik = -0.5 * (np.log(2.0 * np.pi * v_row) + (e_obs ** 2) / v_row)
            log_post = log_post + log_lik
            log_post = log_post - float(np.max(log_post))
            log_post = log_post - float(np.log(np.sum(np.exp(log_post))))

        probs = np.exp(log_post)
        probs /= float(np.sum(probs))
        post_dict = {h: float(probs[i]) for i, h in enumerate(self.HYPOTHESES)}
        map_h = self.HYPOTHESES[int(np.argmax(probs))]

        if map_h == "H_poison_1":
            quarantined = (parent_names[0],)
        elif map_h == "H_poison_2":
            quarantined = (parent_names[1],)
        else:
            quarantined = ()

        # Independently valid siblings are NEVER quarantined by selective revision
        preserved = tuple(s for s in sibling_names if s not in quarantined)
        return DAGAttributionResult(
            policy_name=policy,
            map_hypothesis=map_h,
            posterior=post_dict,
            correct_identification=(map_h == true_hypothesis),
            quarantined_parents=quarantined,
            preserved_siblings=preserved,
            total_hyp_eig_nats=float(total_eig),
        )
