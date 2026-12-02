from __future__ import annotations

import math
from typing import Tuple
import numpy as np
from scipy import linalg

from .types import DeficitAction, DeficitDiagnosis


def betting_e_value(
    diffs: np.ndarray,
    scale: float | Tuple[float, ...],
    eta_grid: Tuple[float, ...] = (0.10, 0.25, 0.45, 0.65, 0.80),
) -> float:
    """Exact finite-sample odd-monotone betting e-value for testing H0: symmetric zero-mean noise.

    For loss differences d_i = ||e_i||^2 - ||e_i - f(x_i)||^2 = 2 e_i^T f(x_i) - ||f(x_i)||^2,
    under H0 with symmetric noise e_i | (cal, x_i), since tanh is odd and strictly increasing,
    E[tanh(d_i / s) | cal, x_i] <= E[tanh(2 e_i^T f(x_i) / s) | cal, x_i] = 0 for EVERY cal-measurable
    scale s > 0 (zero moment/boundedness assumption). Thus prod_i (1 + eta * tanh(d_i / s)) is an
    exact non-negative supermartingale for any eta in (0, 1), and any fixed mixture over (eta, scale)
    remains an exact finite-sample Ville-valid e-variable.
    """
    d = np.asarray(diffs, dtype=np.float64).reshape(-1)
    if d.size == 0:
        return 1.0
    scales = (scale,) if isinstance(scale, (int, float, np.floating)) else tuple(scale)
    log_es = []
    for raw_s in scales:
        s = max(float(raw_s), 1e-12)
        z = np.tanh(d / s)
        for eta in eta_grid:
            terms = 1.0 + eta * z
            if np.any(terms <= 0.0):
                log_es.append(-1e9)
            else:
                log_es.append(float(np.sum(np.log(terms))))
    m = max(log_es)
    avg_log = m + math.log(sum(math.exp(le - m) for le in log_es) / len(log_es))
    return float(math.exp(min(avg_log, 700.0)))


def _ridge_fit(X: np.ndarray, Y: np.ndarray, lam: float = 1e-4) -> np.ndarray:
    p = X.shape[1]
    A = X.T @ X + lam * np.eye(p)
    return linalg.solve(A, X.T @ Y, assume_a="pos")


def _add_bias(X: np.ndarray) -> np.ndarray:
    return np.hstack([X, np.ones((X.shape[0], 1), dtype=np.float64)])


def build_nonlinear_witness_features(Z: np.ndarray, max_cols: int = 8) -> np.ndarray:
    """Construct domain-agnostic nonlinear tangent-orthogonal probe features (pairwise products + squares).

    Takes the top principal directions of Z strictly from calibration data (caller projects) to keep
    witness dimensionality bounded and avoid high-dimensional overfitting.
    """
    Z = np.asarray(Z, dtype=np.float64)
    k = min(Z.shape[1], max_cols)
    Zk = Z[:, :k]
    feats = [Zk * Zk, np.tanh(Zk)]
    for i in range(k):
        for j in range(i + 1, k):
            feats.append((Zk[:, i] * Zk[:, j])[:, None])
    return np.hstack(feats)


def diagnose_structural_deficit(
    Phi_B_cal: np.ndarray,
    e_cal: np.ndarray,
    Phi_B_val: np.ndarray,
    e_val: np.ndarray,
    *,
    alpha: float = 0.01,
    refine_rel_gain: float = 0.05,
    min_orth_rel_gain: float = 0.03,
    witness_rank: int = 6,
) -> DeficitDiagnosis:
    """Distinguish optimization/regularization failure (REFINE_EXISTING) from structural novelty (SYNTHESIZE_NEW).

    Implements Theorem U2-M2:
      1. Fit linear tangent projection of e_cal onto span(Phi_B_cal) and check held-out MSE gain on e_val.
      2. Form tangent-orthogonal residuals e_orth = e - Pi_{T_B}(e) on BOTH cal and val using the cal fit.
      3. Project domain-agnostic nonlinear witness features onto T_B^perp (fit on cal, applied to val)
         and test held-out predictability of e_orth_val via a Ville-valid betting e-process.
    """
    Phi_cal = _add_bias(np.asarray(Phi_B_cal, dtype=np.float64))
    Phi_val = _add_bias(np.asarray(Phi_B_val, dtype=np.float64))
    E_cal = np.asarray(e_cal, dtype=np.float64)
    E_val = np.asarray(e_val, dtype=np.float64)
    if E_cal.ndim == 1:
        E_cal = E_cal[:, None]
        E_val = E_val[:, None]

    total_mse = float(np.mean(np.sum(E_val * E_val, axis=1)))
    if total_mse < 1e-12:
        return DeficitDiagnosis(
            action=DeficitAction.SUFFICIENT,
            total_residual_mse=total_mse,
            tangent_recoverable_gain=0.0,
            orthogonal_witness_gain=0.0,
            orthogonal_e_value=1.0,
            alpha_threshold=1.0 / alpha,
            reason="Residual energy near zero",
        )

    # 1. Tangent-space projection (in-class optimization/regularization deficit check)
    W_tan = _ridge_fit(Phi_cal, E_cal, lam=1e-4)
    e_orth_cal = E_cal - Phi_cal @ W_tan
    e_orth_val = E_val - Phi_val @ W_tan

    orth_mse = float(np.mean(np.sum(e_orth_val * e_orth_val, axis=1)))
    tan_gain = (total_mse - orth_mse) / max(total_mse, 1e-12)

    # 2. Construct nonlinear witness directions strictly on cal via GL-equivariant Stein Principal Hessian (PHD)
    #    combined with Residual-Energy SAVE covariance:
    #      H_PHD^{(k)} = E[r_k (x_w x_w^T - I)]  (exact expected Hessian of k-th top residual singular mode)
    #      M_SAVE      = E[(||e||^2 - E||e||^2) x_w x_w^T]  (captures odd nonlinearities where E[Hess]=0)
    #    Under H0 (independent noise), both have zero population signal; under any bilinear/gated/quadratic/odd
    #    nonlinearity, top eigenvectors of sum_k (H_PHD^{(k)})^2 + 0.25 M_SAVE^2 recover the nonlinear subspace.
    X_cal_raw = Phi_cal[:, :-1]
    X_val_raw = Phi_val[:, :-1]
    mu = X_cal_raw.mean(axis=0)
    Xc = X_cal_raw - mu
    Xv = X_val_raw - mu
    d_x = Xc.shape[1]
    n_c = max(Xc.shape[0], 1)

    cov_x = 0.5 * ((Xc.T @ Xc) / max(n_c - 1, 1) + ((Xc.T @ Xc) / max(n_c - 1, 1)).T)
    tr_scale = float(np.trace(cov_x)) / max(d_x, 1)
    L_x = linalg.cholesky(cov_x + (1e-4 * max(tr_scale, 1e-8)) * np.eye(d_x), lower=True)
    Xw_cal = linalg.solve_triangular(L_x, Xc.T, lower=True).T
    Xw_val = linalg.solve_triangular(L_x, Xv.T, lower=True).T

    # Top-k residual principal projections (suppresses pure-noise output coordinates)
    ec_centered = e_orth_cal - e_orth_cal.mean(axis=0, keepdims=True)
    _, s_e, Vt_e = linalg.svd(ec_centered, full_matrices=False)
    k_out = min(3, Vt_e.shape[0])
    score_mat = np.zeros((d_x, d_x), dtype=np.float64)
    for j in range(k_out):
        rj = ec_centered @ Vt_e[j]
        rj_std = float(np.std(rj))
        if rj_std < 1e-10:
            continue
        rj_n = rj / rj_std
        H_j = (Xw_cal.T * rj_n[None, :]) @ Xw_cal / max(n_c - 1, 1)
        H_j = 0.5 * (H_j + H_j.T)
        weight_j = float(s_e[j] ** 2) / max(float(np.sum(s_e[:k_out] ** 2)), 1e-12)
        score_mat += weight_j * (H_j @ H_j)

    # Add SAVE residual-energy covariance for odd nonlinearities where expected Hessian vanishes
    res_en = np.sum(ec_centered ** 2, axis=1)
    en_cap = float(np.percentile(res_en, 95)) if res_en.size > 4 else float(np.max(res_en))
    w_en = np.minimum(res_en, max(en_cap, 1e-8))
    w_en = (w_en - float(np.mean(w_en))) / max(float(np.std(w_en)), 1e-8)
    M_save = (Xw_cal.T * w_en[None, :]) @ Xw_cal / max(n_c - 1, 1)
    M_save = 0.5 * (M_save + M_save.T)
    score_mat += 0.25 * (M_save @ M_save)
    score_mat = 0.5 * (score_mat + score_mat.T)

    eigvals_nl, eigvecs_nl = linalg.eigh(score_mat)
    ord_nl = np.argsort(eigvals_nl)[::-1]
    r = min(witness_rank, d_x)
    U_top = eigvecs_nl[:, ord_nl[:r]]
    Zc_cal = Xw_cal @ U_top
    Zc_val = Xw_val @ U_top

    W_feat_cal = build_nonlinear_witness_features(Zc_cal, max_cols=r)
    W_feat_val = build_nonlinear_witness_features(Zc_val, max_cols=r)

    # Residualize witness features against Phi_B (strictly orthogonal complement T_B^perp)
    P_w = _ridge_fit(Phi_cal, W_feat_cal, lam=1e-4)
    W_orth_cal = W_feat_cal - Phi_cal @ P_w
    W_orth_val = W_feat_val - Phi_val @ P_w

    # Project residuals onto cal-estimated top signal output subspace (suppresses pure-noise output dims,
    # while remaining 100% cal-measurable so e_val_proj is strictly zero-mean symmetric noise under H0)
    k_proj = min(2, Vt_e.shape[0])
    P_out = Vt_e[:k_proj].T
    e_cal_p = e_orth_cal @ P_out
    e_val_p = e_orth_val @ P_out

    # Split cal internally into cal_fit / cal_scale to calibrate witness ridge & betting scales with zero val leakage
    n_cal = W_orth_cal.shape[0]
    mid = max(n_cal // 2, 10)
    best_lam = 1.0
    best_cal_mse = float("inf")
    for lam in (0.1, 1.0, 5.0, 20.0, 100.0):
        B_w = _ridge_fit(W_orth_cal[:mid], e_cal_p[:mid], lam=lam)
        pred_h = W_orth_cal[mid:] @ B_w
        m_h = float(np.mean(np.sum((e_cal_p[mid:] - pred_h) ** 2, axis=1)))
        if m_h < best_cal_mse:
            best_cal_mse = m_h
            best_lam = lam

    # Calibrate multi-scale betting scales strictly on cal holdout
    B_cal = _ridge_fit(W_orth_cal[:mid], e_cal_p[:mid], lam=best_lam)
    base_cal_sq = np.sum(e_cal_p[mid:] ** 2, axis=1)
    pred_cal_sq = np.sum((e_cal_p[mid:] - W_orth_cal[mid:] @ B_cal) ** 2, axis=1)
    cal_diffs = base_cal_sq - pred_cal_sq
    s_med = float(max(np.median(np.abs(cal_diffs)), 0.15 * np.mean(base_cal_sq), 1e-6))
    s_std = float(max(np.std(cal_diffs) * 1.5, np.mean(base_cal_sq), 1e-6))

    # Fit final witness predictor on full cal and evaluate strictly on disjoint val
    B_full = _ridge_fit(W_orth_cal, e_cal_p, lam=best_lam)
    base_val_sq = np.sum(e_val_p ** 2, axis=1)
    pred_val_sq = np.sum((e_val_p - W_orth_val @ B_full) ** 2, axis=1)
    val_diffs = base_val_sq - pred_val_sq

    orth_gain = float(np.mean(val_diffs)) / max(float(np.mean(base_val_sq)), 1e-12)
    e_val_score = betting_e_value(val_diffs, scale=(s_med, s_std))
    thresh = 1.0 / alpha

    if e_val_score >= thresh and orth_gain >= min_orth_rel_gain:
        return DeficitDiagnosis(
            action=DeficitAction.SYNTHESIZE_NEW,
            total_residual_mse=total_mse,
            tangent_recoverable_gain=tan_gain,
            orthogonal_witness_gain=orth_gain,
            orthogonal_e_value=e_val_score,
            alpha_threshold=thresh,
            reason=f"Orthogonal structural witness exceeded threshold (E={e_val_score:.2f}>={thresh:.1f}, gain={orth_gain:.3f})",
        )
    if tan_gain >= refine_rel_gain:
        return DeficitDiagnosis(
            action=DeficitAction.REFINE_EXISTING,
            total_residual_mse=total_mse,
            tangent_recoverable_gain=tan_gain,
            orthogonal_witness_gain=orth_gain,
            orthogonal_e_value=e_val_score,
            alpha_threshold=thresh,
            reason=f"Residual lies inside existing tangent space T_B (tan_gain={tan_gain:.3f}, orth_E={e_val_score:.2f})",
        )
    return DeficitDiagnosis(
        action=DeficitAction.SUFFICIENT,
        total_residual_mse=total_mse,
        tangent_recoverable_gain=tan_gain,
        orthogonal_witness_gain=orth_gain,
        orthogonal_e_value=e_val_score,
        alpha_threshold=thresh,
        reason=f"No statistically significant tangent or orthogonal deficit (tan_gain={tan_gain:.3f}, orth_E={e_val_score:.2f})",
    )
