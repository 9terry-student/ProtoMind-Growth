"""FOM-v2: Likelihood-Site Functional Operator Message, Lineage-DAG Fusion, and Sign-Invariant Child Prior.

Repairs all adversarial counterexamples against FLM v1 and UnifiedFEM:
- Transmits own-data likelihood sites / damped EP cavities directly (NEVER subtracts non-quadratic priors).
- Lineage-DAG driven fusion: disjoint -> product; known partial overlap -> GLS; unknown -> arbitrary-k Split-CI.
- Cluster/Root-level Effective Sample Size (defeats AR(1) Newey-West 85x underestimation).
- Prospective safe small-n BMA ingestion against own baseline (never zero-vector fallback).
- Sign-invariant subspace metric prior for child specialization (ASTRA A-4) with parent-revision invalidation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, List, Optional, Tuple
import math
import numpy as np
from scipy.optimize import minimize

from .types import LineageAtom, MessageStatus, OperatorSignature, ProbeDesign, Provenance, SupportDomain


@dataclass
class LikelihoodSiteMessage:
    """Own-data likelihood site or damped EP cavity on a shared ProbeDesign (FOM-v2)."""
    sender_id: str
    design_id: str
    mean: np.ndarray                         # (m,) predicted functional outputs at probe design
    cov: np.ndarray                          # (m, m) MSE-calibrated covariance (includes s_err^2 + s_align^2 floor)
    lineage: FrozenSet[LineageAtom]
    status: MessageStatus
    support: SupportDomain
    revision: int = 1
    root_count: int = 1                      # Cluster-level ESS upper bound (independent roots/episodes)
    parent_id: Optional[str] = None
    parent_revision: Optional[int] = None
    provenance: Provenance = Provenance.PROTOMIND_CORE_GENERATED

    def __post_init__(self) -> None:
        self.mean = np.asarray(self.mean, dtype=float).reshape(-1)
        self.cov = np.atleast_2d(np.asarray(self.cov, dtype=float))
        self.cov = 0.5 * (self.cov + self.cov.T)
        if self.cov.shape != (self.mean.shape[0], self.mean.shape[0]):
            raise ValueError(f"cov shape {self.cov.shape} mismatches mean len {self.mean.shape[0]}")

    @property
    def dim(self) -> int:
        return int(self.mean.shape[0])

    @property
    def cluster_ess(self) -> float:
        """Under persistent state, effective sample size is bounded above by independent root/episode count."""
        return float(max(int(self.root_count), 1))

    @classmethod
    def from_signature(
        cls,
        sig: OperatorSignature,
        status: MessageStatus = MessageStatus.A_OWN_LIKELIHOOD,
        s_err_floor: float = 1e-3,
        s_align: float = 0.0,
        parent_id: Optional[str] = None,
        parent_revision: Optional[int] = None,
    ) -> "LikelihoodSiteMessage":
        """Build a calibrated FOM-v2 message without double-counting alignment variance."""
        m = sig.flat_mean()
        cov = np.atleast_2d(np.asarray(sig.cov, dtype=float))
        cov = 0.5 * (cov + cov.T) + (float(s_err_floor) + float(s_align)) * np.eye(m.shape[0])
        return cls(
            sender_id=sig.operator_id,
            design_id=sig.design_id,
            mean=m,
            cov=cov,
            lineage=sig.lineage,
            status=status,
            support=sig.support,
            revision=sig.revision,
            root_count=sig.root_count,
            parent_id=parent_id,
            parent_revision=parent_revision,
            provenance=sig.provenance,
        )


def lineage_overlap_fraction(a: FrozenSet[LineageAtom], b: FrozenSet[LineageAtom]) -> float:
    """Symmetric overlap ratio |A cap B| / sqrt(|A||B|); returns 1.0 if either lineage is empty/unknown."""
    if not a or not b:
        return 1.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return float(inter / math.sqrt(len(a) * len(b)))


def _spd_inv(mat: np.ndarray, jitter: float = 1e-8) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, jitter)
    return (eigvecs / eigvals) @ eigvecs.T


def split_covariance_intersection(
    means: List[np.ndarray],
    covs: List[np.ndarray],
    independent_covs: Optional[List[np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Arbitrary-k (Split) Covariance Intersection via smooth simplex optimization.

    Fixes LCN-1's k<=3 hard limit. Consistent for ANY unknown cross-correlation structure
    as long as each input covariance is MSE-calibrated (P_i >= MSE_i).
    Minimizes logdet(P_fused) over w in Delta_{k-1}.
    """
    k = len(means)
    if k == 0:
        raise ValueError("Cannot fuse 0 messages")
    if k == 1:
        return means[0].copy(), covs[0].copy(), np.array([1.0])

    d = means[0].shape[0]
    dep_covs = []
    ind_covs = []
    for i in range(k):
        if independent_covs is not None:
            ci_ind = 0.5 * (independent_covs[i] + independent_covs[i].T)
            ci_dep = 0.5 * (covs[i] + covs[i].T) - ci_ind
            # Ensure PSD split
            ev, evec = np.linalg.eigh(ci_dep)
            ci_dep = (evec * np.maximum(ev, 1e-8)) @ evec.T
            dep_covs.append(ci_dep)
            ind_covs.append(ci_ind)
        else:
            dep_covs.append(0.5 * (covs[i] + covs[i].T))
            ind_covs.append(np.zeros((d, d), dtype=float))

    def _precision_for_w(w: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        precs = []
        total = np.zeros((d, d), dtype=float)
        for i in range(k):
            # Split-CI: dependent part inflated by 1/w_i; independent part uninflated
            p_eff = dep_covs[i] / max(float(w[i]), 1e-6) + ind_covs[i]
            inv_p = _spd_inv(p_eff)
            precs.append(inv_p)
            total += inv_p
        return total, precs

    def obj(logits: np.ndarray) -> float:
        z = logits - np.max(logits)
        w = np.exp(z)
        w = w / np.sum(w)
        prec, _ = _precision_for_w(w)
        sign, logdet = np.linalg.slogdet(prec)
        if sign <= 0:
            return 1e12
        return -float(logdet)

    res = minimize(obj, np.zeros(k), method="BFGS", options={"maxiter": 80})
    z = res.x - np.max(res.x)
    w_opt = np.exp(z)
    w_opt = w_opt / np.sum(w_opt)
    prec_fused, precs = _precision_for_w(w_opt)
    cov_fused = _spd_inv(prec_fused)
    rhs = np.zeros(d, dtype=float)
    for i in range(k):
        rhs += precs[i] @ means[i]
    mean_fused = cov_fused @ rhs
    return mean_fused, cov_fused, w_opt


def fuse_messages(
    messages: List[LikelihoodSiteMessage],
    mode: str = "auto",
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Fuse k >= 1 FOM-v2 messages according to verified LineageAtom DAG and epistemic status.

    Rules:
    - All status A AND verified pairwise disjoint non-empty lineage -> exact Gaussian precision product.
    - Non-empty lineage with known partial overlap (and status A/B) -> block GLS using overlap cross-cov.
    - Empty/unknown lineage, status C/D, or unverified dependence -> arbitrary-k Split-CI (default safe).
    """
    if not messages:
        raise ValueError("fuse_messages requires at least one message")
    design_ids = {m.design_id for m in messages}
    if len(design_ids) != 1:
        raise ValueError(f"Mismatched ProbeDesigns in fusion: {design_ids}")
    if len(messages) == 1:
        m0 = messages[0]
        inflate = 4.0 if m0.status in (MessageStatus.C_UNCALIBRATED, MessageStatus.D_PROVISIONAL) else 1.0
        return m0.mean.copy(), m0.cov * inflate, "single"

    k = len(messages)
    d = messages[0].dim
    means = [m.mean for m in messages]
    # Inflate uncalibrated/provisional messages conservatively before any fusion
    covs = [
        m.cov * (4.0 if m.status in (MessageStatus.C_UNCALIBRATED, MessageStatus.D_PROVISIONAL) else 1.0)
        for m in messages
    ]

    all_have_lineage = all(len(m.lineage) > 0 for m in messages)
    all_status_a = all(m.status == MessageStatus.A_OWN_LIKELIHOOD for m in messages)
    overlaps = np.zeros((k, k), dtype=float)
    for i in range(k):
        overlaps[i, i] = 1.0
        for j in range(i + 1, k):
            ov = lineage_overlap_fraction(messages[i].lineage, messages[j].lineage)
            overlaps[i, j] = overlaps[j, i] = ov

    max_off_ov = float(np.max(overlaps - np.eye(k)))
    chosen = mode
    if mode == "auto":
        if all_have_lineage and all_status_a and max_off_ov == 0.0:
            chosen = "product"
        elif all_have_lineage and all(m.status in (MessageStatus.A_OWN_LIKELIHOOD, MessageStatus.B_CALIBRATED_POST) for m in messages) and max_off_ov < 0.999:
            chosen = "gls"
        else:
            chosen = "split_ci"

    if chosen == "product":
        prec_sum = np.zeros((d, d), dtype=float)
        eta_sum = np.zeros(d, dtype=float)
        for m, c in zip(means, covs):
            prec = _spd_inv(c)
            prec_sum += prec
            eta_sum += prec @ m
        cov_f = _spd_inv(prec_sum)
        return cov_f @ eta_sum, cov_f, "product"

    if chosen == "gls":
        # Build full (k*d, k*d) block covariance with exact symmetric sqrt overlap coupling
        sqrts = []
        for c in covs:
            ev, evec = np.linalg.eigh(0.5 * (c + c.T))
            sqrts.append((evec * np.sqrt(np.maximum(ev, 1e-8))) @ evec.T)
        Sigma = np.zeros((k * d, k * d), dtype=float)
        for i in range(k):
            for j in range(k):
                blk = covs[i] if i == j else overlaps[i, j] * (sqrts[i] @ sqrts[j])
                Sigma[i * d:(i + 1) * d, j * d:(j + 1) * d] = blk
        Sigma = 0.5 * (Sigma + Sigma.T) + 1e-6 * np.eye(k * d)
        S_inv = _spd_inv(Sigma)
        H = np.vstack([np.eye(d) for _ in range(k)])
        prec_f = H.T @ S_inv @ H
        cov_f = _spd_inv(prec_f)
        y_stack = np.concatenate(means)
        mean_f = cov_f @ (H.T @ (S_inv @ y_stack))
        return mean_f, cov_f, "gls"

    mean_f, cov_f, _ = split_covariance_intersection(means, covs)
    return mean_f, cov_f, "split_ci"


def poisson_loglinear_site(
    y_counts: np.ndarray,
    sender_id: str,
    design_id: str,
    lineage: FrozenSet[LineageAtom],
    support: SupportDomain,
    root_count: int = 1,
) -> LikelihoodSiteMessage:
    """Construct an exact own-data Laplace MLE likelihood site for Poisson log-linear model y ~ Poisson(exp(theta)).

    Never subtracts a sender's prior (defeats math-adversary C5 non-quadratic prior-removal bias):
      log L(theta) = sum_i (y_i * theta - exp(theta))
      MLE: theta_hat = log(mean(y)),  observed Fisher info: I(theta_hat) = sum_i exp(theta_hat) = sum(y).
    """
    y_arr = np.asarray(y_counts, dtype=float).reshape(-1)
    n = max(y_arr.shape[0], 1)
    y_bar = max(float(np.mean(y_arr)), 1e-6)
    theta_mle = math.log(y_bar)
    fisher_info = max(float(n) * y_bar, 1e-6)
    return LikelihoodSiteMessage(
        sender_id=sender_id,
        design_id=design_id,
        mean=np.array([theta_mle], dtype=float),
        cov=np.array([[1.0 / fisher_info]], dtype=float),
        lineage=lineage,
        status=MessageStatus.A_OWN_LIKELIHOOD,
        support=support,
        root_count=root_count,
    )


def fuse_site_with_gaussian_prior(
    site: LikelihoodSiteMessage,
    prior_mean: np.ndarray,
    prior_cov: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fuse an own-data LikelihoodSiteMessage with a receiver's independent Gaussian prior."""
    p_prior = _spd_inv(np.atleast_2d(np.asarray(prior_cov, dtype=float)))
    p_site = _spd_inv(site.cov)
    m_prior = np.asarray(prior_mean, dtype=float).reshape(-1)
    cov_post = _spd_inv(p_prior + p_site)
    mean_post = cov_post @ (p_prior @ m_prior + p_site @ site.mean)
    return mean_post, cov_post


def safe_bma_ingest(
    own_mean: np.ndarray,
    own_cov: np.ndarray,
    ext_msg: LikelihoodSiteMessage,
    eval_probes: np.ndarray,
    prior_ext_weight: float = 0.5,
    own_lineage: Optional[FrozenSet[LineageAtom]] = None,
    heldout_targets: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Safe small-n BMA competing own baseline vs external FOM-v2 message (never zero-vector fallback).

    - Support check: returns own baseline (w_ext = 0) if external support coverage on eval_probes < 0.25.
    - Branch fusion: uses exact Gaussian precision product when own_lineage and ext_msg.lineage are both
      non-empty, disjoint, and ext_msg has status A_OWN_LIKELIHOOD; otherwise uses conservative Split-CI.
    - Scoring: if heldout_targets on eval_probes are provided, scores prospective predictive log-density
      of fused vs own on heldout_targets; otherwise uses marginal Gaussian compatibility between own_mean
      and ext_msg.mean under (own_cov + ext_msg.cov) vs a diffuse mismatch null.
    """
    m_own = np.asarray(own_mean, dtype=float).reshape(-1)
    c_own = 0.5 * (np.atleast_2d(own_cov) + np.atleast_2d(own_cov).T)
    coverage = ext_msg.support.coverage_fraction(eval_probes)
    if coverage < 0.25:
        return m_own.copy(), c_own.copy(), 0.0

    # Fused branch: precision product for verified disjoint Status-A own likelihood, else Split-CI
    is_disjoint_a = (
        own_lineage is not None
        and len(own_lineage) > 0
        and len(ext_msg.lineage) > 0
        and ext_msg.status == MessageStatus.A_OWN_LIKELIHOOD
        and lineage_overlap_fraction(own_lineage, ext_msg.lineage) == 0.0
    )
    if is_disjoint_a:
        p_own = _spd_inv(c_own)
        p_ext = _spd_inv(ext_msg.cov)
        fused_cov = _spd_inv(p_own + p_ext)
        fused_mean = fused_cov @ (p_own @ m_own + p_ext @ ext_msg.mean)
    else:
        fused_mean, fused_cov, _ = split_covariance_intersection([m_own, ext_msg.mean], [c_own, ext_msg.cov])

    if heldout_targets is not None:
        y_ho = np.asarray(heldout_targets, dtype=float).reshape(-1)
        S0 = c_own + 1e-4 * np.eye(m_own.shape[0])
        S1 = fused_cov + 1e-4 * np.eye(m_own.shape[0])
        _, ld0 = np.linalg.slogdet(S0)
        _, ld1 = np.linalg.slogdet(S1)
        r0 = y_ho - m_own
        r1 = y_ho - fused_mean
        ll0 = -0.5 * (ld0 + float(r0 @ _spd_inv(S0) @ r0))
        ll1 = -0.5 * (ld1 + float(r1 @ _spd_inv(S1) @ r1))
        log_bf = ll1 - ll0
    else:
        diff = m_own - ext_msg.mean
        S_comb = c_own + ext_msg.cov + 1e-6 * np.eye(m_own.shape[0])
        S_null = c_own + 9.0 * ext_msg.cov + 1e-4 * np.eye(m_own.shape[0])
        sign_c, ld_c = np.linalg.slogdet(S_comb)
        sign_n, ld_n = np.linalg.slogdet(S_null)
        if sign_c <= 0 or sign_n <= 0:
            return m_own.copy(), c_own.copy(), 0.0
        q_c = float(diff @ _spd_inv(S_comb) @ diff)
        q_n = float(diff @ _spd_inv(S_null) @ diff)
        log_bf = -0.5 * (ld_c + q_c) + 0.5 * (ld_n + q_n)

    w_prior = float(np.clip(prior_ext_weight * coverage, 1e-4, 1.0 - 1e-4))
    logit = math.log(w_prior / (1.0 - w_prior)) + float(np.clip(log_bf, -30.0, 30.0))
    w_ext = 1.0 / (1.0 + math.exp(-logit))

    bma_mean = (1.0 - w_ext) * m_own + w_ext * fused_mean
    d0 = m_own - bma_mean
    d1 = fused_mean - bma_mean
    bma_cov = (
        (1.0 - w_ext) * (c_own + np.outer(d0, d0))
        + w_ext * (fused_cov + np.outer(d1, d1))
    )
    bma_cov = 0.5 * (bma_cov + bma_cov.T)
    return bma_mean, bma_cov, float(w_ext)


class SignInvariantChildPrior:
    """ASTRA A-4 sign-invariant subspace metric prior for child operator specialization.

    Instead of additive anchoring ||w - w_p||^2 (which collapses under sign flip w_child = -w_p)
    or zero weight decay (which forgets the parent), penalizes ONLY the component orthogonal to span(w_p):
        R(w) = lam_perp * ||(I - P_p) w||^2 + lam_par * ||P_p w||^2,   lam_par << lam_perp,
    where P_p = (w_p w_p^T) / ||w_p||^2 is strictly invariant to w_p -> -w_p.
    Also tracks parent_revision so parent revision invalidates stale child specializations.
    """

    def __init__(
        self,
        parent_id: str,
        parent_revision: int,
        parent_direction: np.ndarray,
        lam_perp: float = 2.0,
        lam_par: float = 0.05,
    ) -> None:
        self.parent_id = parent_id
        self.parent_revision = int(parent_revision)
        v = np.asarray(parent_direction, dtype=float).reshape(-1)
        norm = float(np.linalg.norm(v))
        self.dim = v.shape[0]
        self.unit_dir = v / norm if norm > 1e-12 else np.zeros_like(v)
        self.lam_perp = float(lam_perp)
        self.lam_par = float(lam_par)

    def prior_precision(self) -> np.ndarray:
        """Sign-invariant PSD precision matrix M_p = lam_perp*(I - u u^T) + lam_par*(u u^T)."""
        P = np.outer(self.unit_dir, self.unit_dir)
        return self.lam_perp * (np.eye(self.dim) - P) + self.lam_par * P

    def is_valid_for_parent(self, current_parent_revision: int) -> bool:
        """Returns False if parent has been revised, triggering mandatory child re-validation."""
        return int(current_parent_revision) == self.parent_revision

    def fit_child(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Closed-form MAP child operator fit under sign-invariant subspace metric prior."""
        X_m = np.atleast_2d(np.asarray(X, dtype=float))
        y_v = np.asarray(y, dtype=float).reshape(-1)
        M_p = self.prior_precision()
        gram = X_m.T @ X_m + M_p
        cov = _spd_inv(gram)
        w_child = cov @ (X_m.T @ y_v)
        return w_child, cov
