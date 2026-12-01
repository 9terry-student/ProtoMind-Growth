"""Identifiability-gated inquiry, open-set residual hypotheses and value-aware action selection.

Strict P0 boundary: core/ MUST NEVER import from eval/ or any external world/evaluator module.

Every hypothesis H exposes an interventional Gaussian predictive P(. | do(a), H) = N(mu_H(a), Sigma_H(a)).
For each ordered pair (H_i, H_j) the pre-check computes
    D_ij = max_{a in A} KL(P(. | do(a), H_i) || P(. | do(a), H_j)).
If any D_ij <= tau_id, no available intervention can separate the pair; the inquiry returns
DecisionZone.DEFER_IMPRECISE together with an UnidentifiabilityQuery naming the missing intervention
degree of freedom. It never emits a partial verdict for an unidentified pair.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .types import DecisionZone, Provenance

GaussianPredictive = Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class StructuralHypothesis:
    hypothesis_id: str
    predictive: GaussianPredictive
    provenance: Provenance = Provenance.PROTOMIND_CORE_GENERATED
    description: str = ""

    def moments(self, action: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mean, cov = self.predictive(np.asarray(action, dtype=float).reshape(-1))
        mu = np.asarray(mean, dtype=float).reshape(-1)
        sigma = np.atleast_2d(np.asarray(cov, dtype=float))
        if sigma.shape != (mu.shape[0], mu.shape[0]):
            raise ValueError(f"{self.hypothesis_id}: covariance shape {sigma.shape} does not match mean")
        return mu, 0.5 * (sigma + sigma.T)


def gaussian_kl(mu0: np.ndarray, cov0: np.ndarray, mu1: np.ndarray, cov1: np.ndarray) -> float:
    """Exact KL(N(mu0, cov0) || N(mu1, cov1))."""
    d = mu0.shape[0]
    l1 = np.linalg.cholesky(cov1)
    l0 = np.linalg.cholesky(cov0)
    inv_l1 = np.linalg.solve(l1, np.eye(d))
    m = inv_l1 @ l0
    diff = inv_l1 @ (mu1 - mu0)
    logdet = 2.0 * (np.sum(np.log(np.diag(l1))) - np.sum(np.log(np.diag(l0))))
    return float(0.5 * (np.sum(m * m) + diff @ diff - d + logdet))


def gaussian_logpdf(y: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> np.ndarray:
    yy = np.atleast_2d(y)
    chol = np.linalg.cholesky(cov)
    z = np.linalg.solve(chol, (yy - mu).T)
    return -0.5 * np.sum(z * z, axis=0) - np.sum(np.log(np.diag(chol))) - 0.5 * mu.shape[0] * math.log(2.0 * math.pi)


@dataclass(frozen=True)
class PairIdentifiability:
    hypothesis_i: str
    hypothesis_j: str
    kl_per_action: Tuple[float, ...]
    max_kl: float
    argmax_action: int
    identifiable: bool


@dataclass(frozen=True)
class UnidentifiabilityQuery:
    """Explicit request for the intervention degree of freedom needed to separate a hypothesis pair."""
    hypothesis_i: str
    hypothesis_j: str
    max_kl_under_menu: float
    tau_id: float
    menu_null_directions: np.ndarray        # (d_a, m): action directions never varied by the menu
    kl_ascent_direction: Optional[np.ndarray]  # (d_a,): local direction in which KL grows fastest
    kl_ascent_rate: float
    question: str


@dataclass(frozen=True)
class InquiryResult:
    zone: DecisionZone
    tau_id: float
    pairs: Tuple[PairIdentifiability, ...]
    queries: Tuple[UnidentifiabilityQuery, ...]
    unidentified_pairs: Tuple[Tuple[str, str], ...] = field(default_factory=tuple)

    @property
    def all_identifiable(self) -> bool:
        return not self.queries


@dataclass(frozen=True)
class ResidualDirection:
    direction: np.ndarray
    eigenvalue: float
    noise_variance: float
    noise_edge: float


@dataclass(frozen=True)
class ActionValue:
    action_index: int
    expected_decision_loss: float
    action_cost: float
    total: float


@dataclass(frozen=True)
class ActionChoice:
    action_index: Optional[int]
    action: Optional[np.ndarray]
    prior_bayes_risk: float
    values: Tuple[ActionValue, ...]
    expected_value_of_information: float


class IdentifiabilityInquiry:
    """Fisher/KL identifiability pre-check, open-set residual hypotheses and V-optimal action selection."""

    def __init__(
        self,
        tau_id: float = 1e-3,
        fd_step: float = 1e-3,
        menu_rank_tol: float = 1e-8,
        n_preposterior_samples: int = 256,
        seed: int = 0,
    ) -> None:
        if tau_id < 0.0:
            raise ValueError("tau_id must be >= 0")
        if fd_step <= 0.0:
            raise ValueError("fd_step must be > 0")
        if n_preposterior_samples < 1:
            raise ValueError("n_preposterior_samples must be >= 1")
        self.tau_id = float(tau_id)
        self.fd_step = float(fd_step)
        self.menu_rank_tol = float(menu_rank_tol)
        self.n_preposterior_samples = int(n_preposterior_samples)
        self.seed = int(seed)

    # ---- identifiability pre-check -------------------------------------------------------------

    @staticmethod
    def _menu(actions: Sequence[np.ndarray] | np.ndarray) -> np.ndarray:
        menu = np.asarray(actions, dtype=float)
        if menu.ndim == 1:
            menu = menu[:, None]
        if menu.ndim != 2 or menu.shape[0] == 0:
            raise ValueError("action menu must be a non-empty (n_actions, d_a) array")
        return menu

    def menu_null_directions(self, menu: np.ndarray) -> np.ndarray:
        """Orthonormal basis of action-space directions along which the menu never varies."""
        centered = menu - menu.mean(axis=0)
        d_a = menu.shape[1]
        if menu.shape[0] < 2:
            return np.eye(d_a)
        _, svals, vt = np.linalg.svd(centered, full_matrices=True)
        scale = svals[0] if svals.size and svals[0] > 0.0 else 1.0
        rank = int(np.sum(svals > self.menu_rank_tol * scale)) if svals.size and svals[0] > 0.0 else 0
        return vt[rank:].T.copy()

    def _kl_at(self, h_i: StructuralHypothesis, h_j: StructuralHypothesis, action: np.ndarray) -> float:
        mu_i, cov_i = h_i.moments(action)
        mu_j, cov_j = h_j.moments(action)
        return gaussian_kl(mu_i, cov_i, mu_j, cov_j)

    def _kl_gradient(self, h_i: StructuralHypothesis, h_j: StructuralHypothesis, action: np.ndarray) -> np.ndarray:
        grad = np.zeros(action.shape[0])
        for k in range(action.shape[0]):
            e = np.zeros_like(action)
            e[k] = self.fd_step
            grad[k] = (self._kl_at(h_i, h_j, action + e) - self._kl_at(h_i, h_j, action - e)) / (2.0 * self.fd_step)
        return grad

    def _kl_hessian(self, h_i: StructuralHypothesis, h_j: StructuralHypothesis, action: np.ndarray) -> np.ndarray:
        d = action.shape[0]
        hess = np.zeros((d, d))
        h = self.fd_step
        for p in range(d):
            ep = np.zeros(d)
            ep[p] = h
            for q in range(p, d):
                eq = np.zeros(d)
                eq[q] = h
                val = (
                    self._kl_at(h_i, h_j, action + ep + eq)
                    - self._kl_at(h_i, h_j, action + ep - eq)
                    - self._kl_at(h_i, h_j, action - ep + eq)
                    + self._kl_at(h_i, h_j, action - ep - eq)
                ) / (4.0 * h * h)
                hess[p, q] = hess[q, p] = val
        return hess

    def _build_query(
        self,
        pair: PairIdentifiability,
        h_i: StructuralHypothesis,
        h_j: StructuralHypothesis,
        menu: np.ndarray,
        null_dirs: np.ndarray,
    ) -> UnidentifiabilityQuery:
        a_star = menu[pair.argmax_action]
        grad = self._kl_gradient(h_i, h_j, a_star)
        rate = float(np.linalg.norm(grad))
        direction: Optional[np.ndarray]
        if rate > 1e-12:
            direction = grad / rate
        else:
            evals, evecs = np.linalg.eigh(self._kl_hessian(h_i, h_j, a_star))
            top = int(np.argmax(evals))
            if evals[top] > 1e-12:
                direction = evecs[:, top]
                rate = float(evals[top])
            else:
                direction = None
                rate = 0.0
        if direction is not None:
            question = (
                f"Hypotheses {pair.hypothesis_i} and {pair.hypothesis_j} are observationally equivalent under "
                f"every available action (max KL {pair.max_kl:.3g} <= tau_id {self.tau_id:.3g}). "
                f"Request an intervention moving the action along {np.round(direction, 4).tolist()} "
                f"from menu action #{pair.argmax_action}"
                + (f"; {null_dirs.shape[1]} action direction(s) are never varied by the menu." if null_dirs.shape[1] else ".")
            )
        else:
            question = (
                f"Hypotheses {pair.hypothesis_i} and {pair.hypothesis_j} are locally indistinguishable under every "
                f"action-space perturbation of the menu; a new intervention channel or observable is required."
            )
        return UnidentifiabilityQuery(
            hypothesis_i=pair.hypothesis_i,
            hypothesis_j=pair.hypothesis_j,
            max_kl_under_menu=pair.max_kl,
            tau_id=self.tau_id,
            menu_null_directions=null_dirs,
            kl_ascent_direction=direction,
            kl_ascent_rate=rate,
            question=question,
        )

    def precheck(
        self, hypotheses: Sequence[StructuralHypothesis], actions: Sequence[np.ndarray] | np.ndarray
    ) -> InquiryResult:
        ids = [h.hypothesis_id for h in hypotheses]
        if len(set(ids)) != len(ids):
            raise ValueError("hypothesis ids must be unique")
        menu = self._menu(actions)
        null_dirs = self.menu_null_directions(menu)
        pairs: List[PairIdentifiability] = []
        queries: List[UnidentifiabilityQuery] = []
        unidentified: List[Tuple[str, str]] = []
        for i, h_i in enumerate(hypotheses):
            for j, h_j in enumerate(hypotheses):
                if i == j:
                    continue
                kls = tuple(self._kl_at(h_i, h_j, a) for a in menu)
                k_star = int(np.argmax(kls))
                pair = PairIdentifiability(
                    hypothesis_i=h_i.hypothesis_id,
                    hypothesis_j=h_j.hypothesis_id,
                    kl_per_action=kls,
                    max_kl=float(kls[k_star]),
                    argmax_action=k_star,
                    identifiable=float(kls[k_star]) > self.tau_id,
                )
                pairs.append(pair)
                if not pair.identifiable:
                    unidentified.append((pair.hypothesis_i, pair.hypothesis_j))
                    queries.append(self._build_query(pair, h_i, h_j, menu, null_dirs))
        zone = DecisionZone.DEFER_IMPRECISE if queries else DecisionZone.REFINE
        return InquiryResult(
            zone=zone,
            tau_id=self.tau_id,
            pairs=tuple(pairs),
            queries=tuple(queries),
            unidentified_pairs=tuple(unidentified),
        )

    # ---- open-set residual hypotheses ------------------------------------------------------------

    @staticmethod
    def residual_directions(residuals: np.ndarray, max_directions: Optional[int] = None) -> List[ResidualDirection]:
        """Residual-covariance eigendirections above the Marchenko-Pastur noise edge.

        Noise variance is the median eigenvalue (robust to a few spiked directions); the edge is
        sigma2 * (1 + sqrt(d / n))^2.
        """
        r = np.asarray(residuals, dtype=float)
        if r.ndim != 2 or r.shape[0] < 2:
            raise ValueError("residuals must be (n >= 2, d)")
        n, d = r.shape
        rc = r - r.mean(axis=0)
        cov = rc.T @ rc / (n - 1)
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1]
        evals = evals[order]
        evecs = evecs[:, order]
        sigma2 = float(np.median(np.clip(evals, 0.0, None)))
        edge = sigma2 * (1.0 + math.sqrt(d / n)) ** 2
        out = [
            ResidualDirection(
                direction=evecs[:, k].copy(), eigenvalue=float(evals[k]), noise_variance=sigma2, noise_edge=edge
            )
            for k in range(d)
            if evals[k] > edge and evals[k] > 1e-12
        ]
        return out if max_directions is None else out[:max_directions]

    def generate_residual_hypotheses(
        self,
        base: StructuralHypothesis,
        actions_taken: np.ndarray,
        observations: np.ndarray,
        max_directions: Optional[int] = None,
        ridge: float = 1e-6,
    ) -> List[StructuralHypothesis]:
        """Open-set hypotheses: base + action-affine mean shift and variance inflation along residual spikes."""
        acts = self._menu(actions_taken)
        obs = np.atleast_2d(np.asarray(observations, dtype=float))
        if obs.shape[0] != acts.shape[0]:
            raise ValueError("actions_taken and observations must have equal length")
        means = np.stack([base.moments(a)[0] for a in acts])
        residuals = obs - means
        design = np.hstack([np.ones((acts.shape[0], 1)), acts])
        gram = design.T @ design + ridge * np.eye(design.shape[1])
        new: List[StructuralHypothesis] = []
        for k, rd in enumerate(self.residual_directions(residuals, max_directions)):
            v = rd.direction
            proj = residuals @ v
            beta = np.linalg.solve(gram, design.T @ proj)
            fitted = design @ beta
            extra_var = max(float(np.var(proj - fitted, ddof=1)) - rd.noise_variance, 0.0)
            new.append(
                StructuralHypothesis(
                    hypothesis_id=f"{base.hypothesis_id}+resid{k}",
                    predictive=_residual_tilted_predictive(base, v, beta, extra_var),
                    provenance=Provenance.PROTOMIND_CORE_GENERATED,
                    description=(
                        f"open-set residual direction {k} of {base.hypothesis_id}: eigenvalue {rd.eigenvalue:.4g} "
                        f"> noise edge {rd.noise_edge:.4g}"
                    ),
                )
            )
        return new

    # ---- value-aware action selection ----------------------------------------------------------

    def select_action(
        self,
        hypotheses: Sequence[StructuralHypothesis],
        prior: np.ndarray,
        decision_loss: np.ndarray,
        actions: Sequence[np.ndarray] | np.ndarray,
        action_cost: Optional[Callable[[np.ndarray], float]] = None,
    ) -> ActionChoice:
        """V-optimal action: argmin_a E_{y ~ P(.|do(a))}[min_d sum_h p(h | y, a) L(d, h)] + c(a).

        decision_loss has shape (n_decisions, n_hypotheses). The preposterior expectation uses a
        fixed-seed Monte Carlo sample of y from the prior predictive mixture (common random numbers
        across actions). Returns action_index None when no action lowers prior Bayes risk net of cost.
        """
        menu = self._menu(actions)
        w = np.asarray(prior, dtype=float).reshape(-1)
        loss = np.atleast_2d(np.asarray(decision_loss, dtype=float))
        n_h = len(hypotheses)
        if w.shape[0] != n_h or loss.shape[1] != n_h:
            raise ValueError("prior and decision_loss must match the number of hypotheses")
        if np.any(w < 0.0) or w.sum() <= 0.0:
            raise ValueError("prior must be non-negative with positive mass")
        w = w / w.sum()
        prior_risk = float(np.min(loss @ w))
        rng = np.random.default_rng(self.seed)
        m = self.n_preposterior_samples
        counts = rng.multinomial(m, w)
        # Draw ONE shared standard-normal array per hypothesis so all candidate actions share common random numbers
        obs_dim = hypotheses[0].moments(menu[0])[0].shape[0]
        base_normals = [rng.standard_normal(size=(int(c), obs_dim)) if c else None for c in counts]
        values: List[ActionValue] = []
        for idx, a in enumerate(menu):
            moments = [h.moments(a) for h in hypotheses]
            samples = []
            for h_idx, z_h in enumerate(base_normals):
                if z_h is not None:
                    mu, cov = moments[h_idx]
                    chol = np.linalg.cholesky(0.5 * (cov + cov.T) + 1e-12 * np.eye(obs_dim))
                    samples.append(mu[None, :] + z_h @ chol.T)
            ys = np.vstack(samples)
            loglik = np.stack([gaussian_logpdf(ys, mu, cov) for mu, cov in moments], axis=1)
            logpost = loglik + np.log(np.maximum(w, 1e-300))
            logpost -= logpost.max(axis=1, keepdims=True)
            post = np.exp(logpost)
            post /= post.sum(axis=1, keepdims=True)
            exp_loss = float(np.mean(np.min(post @ loss.T, axis=1)))
            cost = 0.0 if action_cost is None else float(action_cost(a))
            values.append(ActionValue(action_index=idx, expected_decision_loss=exp_loss, action_cost=cost, total=exp_loss + cost))
        best = min(values, key=lambda v: v.total)
        if best.total < prior_risk:
            return ActionChoice(
                action_index=best.action_index,
                action=menu[best.action_index].copy(),
                prior_bayes_risk=prior_risk,
                values=tuple(values),
                expected_value_of_information=prior_risk - best.expected_decision_loss,
            )
        return ActionChoice(
            action_index=None,
            action=None,
            prior_bayes_risk=prior_risk,
            values=tuple(values),
            expected_value_of_information=max(prior_risk - best.expected_decision_loss, 0.0),
        )


def _residual_tilted_predictive(
    base: StructuralHypothesis, direction: np.ndarray, beta: np.ndarray, extra_var: float
) -> GaussianPredictive:
    v = direction.copy()
    b = beta.copy()
    outer = extra_var * np.outer(v, v)

    def predictive(action: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mu, cov = base.moments(action)
        shift = float(b[0] + b[1:] @ np.asarray(action, dtype=float).reshape(-1))
        return mu + shift * v, cov + outer

    return predictive
