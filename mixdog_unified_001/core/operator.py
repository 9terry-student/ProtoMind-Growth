"""Gauge-invariant Functional Operators and Real-Schur Law-Conditioned Belief Filter.

Design guarantees:
- Functional identity is defined strictly via observable probe signatures (ContraMamba M8a GL-invariance).
- Persistent state uses Real Schur decomposition (handling non-normal operators A without false orthogonal decoupling)
  and full covariance propagation (ASTRA Thm 3-4, OMEGA P9).
- Strict P0 boundary: zero imports from eval/.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, FrozenSet, Optional, Tuple
import numpy as np
from scipy.linalg import schur

from .types import LineageAtom, OperatorSignature, ProbeDesign, Provenance, SupportDomain


@dataclass
class FunctionalOperator:
    """Observable-grounded functional operator emitting GL-invariant signatures on a ProbeDesign."""
    operator_id: str
    weights: np.ndarray                     # (d_feat,) or (d_feat, d_out)
    cov_weights: np.ndarray                 # (d_feat, d_feat) calibrated parameter covariance
    noise_var: float
    support: SupportDomain
    lineage: FrozenSet[LineageAtom]
    feature_map: Callable[[np.ndarray], np.ndarray] = field(default=lambda x: np.atleast_2d(np.asarray(x, dtype=float)))
    revision: int = 1
    provenance: Provenance = Provenance.PROTOMIND_CORE_GENERATED
    root_count: int = 1
    feature_lipschitz: float = 1.0

    @property
    def lipschitz_upper(self) -> float:
        """Formal upper bound on operator Lipschitz constant: ||W||_2 * L_phi."""
        w = np.atleast_2d(self.weights)
        op_norm = float(np.linalg.norm(w, ord=2))
        return op_norm * float(self.feature_lipschitz)

    def predict(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict mean and predictive covariance on input batch x (n, d_in)."""
        phi = self.feature_map(x)
        w = np.asarray(self.weights, dtype=float)
        mean = phi @ w
        cov = phi @ self.cov_weights @ phi.T + float(self.noise_var) * np.eye(phi.shape[0])
        return mean, cov

    def signature(self, design: ProbeDesign) -> OperatorSignature:
        """Evaluate gauge-invariant signature on a shared reference ProbeDesign."""
        mean, cov = self.predict(design.probe_inputs)
        return OperatorSignature(
            operator_id=self.operator_id,
            revision=self.revision,
            design_id=design.design_id,
            mean=mean,
            cov=cov,
            support=self.support,
            lineage=self.lineage,
            provenance=self.provenance,
            lipschitz_upper=self.lipschitz_upper,
            root_count=self.root_count,
        )

    @classmethod
    def fit_ridge(
        cls,
        operator_id: str,
        x: np.ndarray,
        y: np.ndarray,
        lineage: FrozenSet[LineageAtom],
        ridge: float = 1e-2,
        feature_map: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        feature_lipschitz: float = 1.0,
        root_count: int = 1,
        revision: int = 1,
        provenance: Provenance = Provenance.PROTOMIND_CORE_GENERATED,
    ) -> "FunctionalOperator":
        fmap = feature_map if feature_map is not None else (lambda arr: np.atleast_2d(np.asarray(arr, dtype=float)))
        phi = fmap(x)
        y_arr = np.asarray(y, dtype=float)
        n, d = phi.shape
        gram = phi.T @ phi + float(ridge) * np.eye(d)
        gram_inv = np.linalg.pinv(gram)
        weights = gram_inv @ (phi.T @ y_arr)
        resid = y_arr - phi @ weights
        dof = max(n - d, 1)
        noise_var = float(np.sum(resid ** 2) / dof)
        # HC2-style leverage-adjusted sandwich covariance for robustness against mild misspecification
        h_diag = np.clip(np.einsum("ni,ij,nj->n", phi, gram_inv, phi), 0.0, 0.95)
        r_vec = resid if resid.ndim == 1 else np.mean(resid, axis=1)
        meat = (phi.T * (r_vec ** 2 / np.maximum(1.0 - h_diag, 0.05))) @ phi
        cov_sand = gram_inv @ meat @ gram_inv
        cov_model = max(noise_var, 1e-6) * gram_inv
        # Conservative PSD envelope guarding against small-sample sandwich under-coverage
        cov_w = 0.5 * (cov_sand + cov_sand.T) + 0.25 * cov_model + 1e-6 * np.eye(d)
        support = SupportDomain.from_samples(np.atleast_2d(np.asarray(x, dtype=float)))
        return cls(
            operator_id=operator_id,
            weights=weights,
            cov_weights=cov_w,
            noise_var=max(noise_var, 1e-6),
            support=support,
            lineage=lineage,
            feature_map=fmap,
            revision=revision,
            provenance=provenance,
            root_count=max(int(root_count), 1),
            feature_lipschitz=feature_lipschitz,
        )


def markov_hankel_signature(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    horizon: int = 8,
    D: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute exact GL(d)-invariant Markov parameters [D, CB, CAB, ..., CA^{H-1}B].

    Invariant under arbitrary invertible state reparameterizations (A, B, C) -> (S A S^-1, S B, C S^-1).
    """
    A_m = np.atleast_2d(np.asarray(A, dtype=float))
    B_m = np.atleast_2d(np.asarray(B, dtype=float))
    C_m = np.atleast_2d(np.asarray(C, dtype=float))
    blocks = []
    if D is not None:
        blocks.append(np.asarray(D, dtype=float).reshape(-1))
    Ak = np.eye(A_m.shape[0])
    for _ in range(horizon):
        blocks.append((C_m @ Ak @ B_m).reshape(-1))
        Ak = Ak @ A_m
    return np.concatenate(blocks)


def functional_distance(sig_a: OperatorSignature, sig_b: OperatorSignature) -> float:
    """Gauge-invariant normalized L2 probe-space distance on a shared ProbeDesign."""
    if sig_a.design_id != sig_b.design_id:
        raise ValueError(f"Cannot compare signatures on different ProbeDesigns: {sig_a.design_id} vs {sig_b.design_id}")
    ma = sig_a.flat_mean()
    mb = sig_b.flat_mean()
    denom = max(float(np.linalg.norm(ma)), float(np.linalg.norm(mb)), 1e-8)
    return float(np.linalg.norm(ma - mb) / denom)


def invariance_residual_free_init(
    A1: np.ndarray,
    C1: np.ndarray,
    A2: np.ndarray,
    C2: np.ndarray,
    horizon: int = 8,
    b0_1: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray]:
    """Cross-environment identity test with free initial state b0_2 (P10(b)).

    Given observability matrices O1, O2 over horizon H, checks whether O1 @ b0_1 lies in col(O2).
    """
    A1_m, C1_m = np.atleast_2d(A1), np.atleast_2d(C1)
    A2_m, C2_m = np.atleast_2d(A2), np.atleast_2d(C2)
    O1 = np.vstack([C1_m @ np.linalg.matrix_power(A1_m, k) for k in range(horizon)])
    O2 = np.vstack([C2_m @ np.linalg.matrix_power(A2_m, k) for k in range(horizon)])
    init1 = np.ones(A1_m.shape[0]) / np.sqrt(A1_m.shape[0]) if b0_1 is None else np.asarray(b0_1, dtype=float)
    y1 = O1 @ init1
    b0_2, *_ = np.linalg.lstsq(O2, y1, rcond=None)
    resid = float(np.linalg.norm(y1 - O2 @ b0_2) / max(float(np.linalg.norm(y1)), 1e-8))
    return resid, b0_2


class RealSchurBeliefFilter:
    """Law-conditioned persistent state filter in Real Schur form (handles non-normal A cleanly).

    Transforms state x -> u = Q^T x where A = Q T Q^T is quasi-upper-triangular (real Schur),
    preserving exact coupling blocks (T_12) instead of assuming orthogonal decoupling.
    """

    def __init__(
        self,
        A: np.ndarray,
        B: np.ndarray,
        C: np.ndarray,
        Q_proc: np.ndarray,
        R_obs: np.ndarray,
    ) -> None:
        self.A = np.atleast_2d(np.asarray(A, dtype=float))
        self.B = np.atleast_2d(np.asarray(B, dtype=float))
        self.C = np.atleast_2d(np.asarray(C, dtype=float))
        self.Q_proc = np.atleast_2d(np.asarray(Q_proc, dtype=float))
        self.R_obs = np.atleast_2d(np.asarray(R_obs, dtype=float))
        # Real Schur form: A = Z T Z^T with Z orthogonal, T quasi-upper-triangular
        self.T, self.Z = schur(self.A, output="real")
        self.B_schur = self.Z.T @ self.B
        self.C_schur = self.C @ self.Z
        self.Q_schur = self.Z.T @ self.Q_proc @ self.Z
        self.dim = self.A.shape[0]
        self.mean = np.zeros(self.dim, dtype=float)
        self.cov = np.eye(self.dim, dtype=float)

    def reset(self, mean: Optional[np.ndarray] = None, cov: Optional[np.ndarray] = None) -> None:
        self.mean = np.zeros(self.dim, dtype=float) if mean is None else self.Z.T @ np.asarray(mean, dtype=float)
        self.cov = np.eye(self.dim, dtype=float) if cov is None else self.Z.T @ np.asarray(cov, dtype=float) @ self.Z

    def spectral_gap(self, split_idx: int) -> float:
        """Minimum eigenvalue separation across a proposed Schur block split."""
        if not (0 < split_idx < self.dim):
            return 0.0
        eig1 = np.linalg.eigvals(self.T[:split_idx, :split_idx])
        eig2 = np.linalg.eigvals(self.T[split_idx:, split_idx:])
        return float(np.min(np.abs(eig1[:, None] - eig2[None, :])))

    def coupling_norm(self, split_idx: int) -> float:
        """Frobenius norm of off-diagonal non-normal coupling block T[:k, k:]."""
        if not (0 < split_idx < self.dim):
            return 0.0
        return float(np.linalg.norm(self.T[:split_idx, split_idx:], ord="fro"))

    def can_split_safely(self, split_idx: int, min_gap: float = 0.05) -> bool:
        """Allow invariant-subspace split only when spectral gap exceeds threshold."""
        return self.spectral_gap(split_idx) >= min_gap

    def step(self, action: np.ndarray, obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact Kalman predict + update in Real Schur coordinates; returns (obs_pred, mean_orig, cov_orig)."""
        u = np.asarray(action, dtype=float).reshape(-1)
        y = np.asarray(obs, dtype=float).reshape(-1)
        m_pred = self.T @ self.mean + self.B_schur @ u
        P_pred = self.T @ self.cov @ self.T.T + self.Q_schur
        P_pred = 0.5 * (P_pred + P_pred.T)

        y_pred = self.C_schur @ m_pred
        S = self.C_schur @ P_pred @ self.C_schur.T + self.R_obs
        S = 0.5 * (S + S.T) + 1e-9 * np.eye(S.shape[0])
        K = P_pred @ self.C_schur.T @ np.linalg.pinv(S)

        innov = y - y_pred
        self.mean = m_pred + K @ innov
        I_KC = np.eye(self.dim) - K @ self.C_schur
        # Joseph stabilized covariance update preserves exact PSD
        self.cov = I_KC @ P_pred @ I_KC.T + K @ self.R_obs @ K.T
        self.cov = 0.5 * (self.cov + self.cov.T)
        return y_pred, self.Z @ self.mean, self.Z @ self.cov @ self.Z.T
