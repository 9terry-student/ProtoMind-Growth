from __future__ import annotations

"""Structural Cooperation Operator (Theorem U3-M2).

Distinguishes:
1. Complementary sub-functions -> unshrunk regularized additive composition (fixes UFR-002 D5 convex FFL +557.4% shrinkage).
2. Competing/redundant hypotheses -> Bayesian log-evidence softmax (zero double-counting of shared evidence).
3. Poisoned/harmful learners -> finite-sample odd-monotone tanh e-process quarantine + DAG descendant revalidation.
"""

from typing import Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np

from .types import CooperationResult


def odd_monotone_tanh_evalue(
    d_val: np.ndarray,
    scales: Sequence[float] = (0.25, 1.0, 4.0),
    etas: Sequence[float] = (0.15, 0.35, 0.65),
    cal_scale: Optional[float] = None,
) -> float:
    """Exact finite-sample odd-monotone multi-scale betting e-value (U2-M2).

    Under null conditional symmetry E[d_i] <= 0 with symmetric noise component, E[tanh(d_i / s)] <= 0
    for any fixed D_cal-measurable positive scale s > 0, giving exact E[E_n] <= 1.
    """
    d = np.asarray(d_val, dtype=np.float64).reshape(-1)
    if d.size == 0:
        return 1.0
    if cal_scale is None or not np.isfinite(cal_scale) or cal_scale <= 1e-12:
        base_scale = max(float(np.std(d)), float(np.median(np.abs(d))), 1e-6)
    else:
        base_scale = float(cal_scale)

    log_es: List[float] = []
    for s_mult in scales:
        s = max(base_scale * float(s_mult), 1e-8)
        z = np.tanh(d / s)
        for eta in etas:
            terms = np.clip(1.0 + float(eta) * z, 1e-12, None)
            log_es.append(float(np.sum(np.log(terms))))
    m = max(log_es)
    avg_log = m + float(np.log(np.mean(np.exp(np.array(log_es) - m))))
    return float(np.exp(min(avg_log, 60.0)))


def _fit_ridge(X: np.ndarray, y: np.ndarray, ridge: float = 1e-3) -> Tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    squeeze = y.ndim == 1
    if squeeze:
        y = y[:, None]
    xm = X.mean(axis=0)
    ym = y.mean(axis=0)
    Xc = X - xm
    yc = y - ym
    d = Xc.shape[1]
    w = np.linalg.solve(Xc.T @ Xc + float(ridge) * np.eye(d), Xc.T @ yc)
    b = ym - xm @ w
    if squeeze:
        return w[:, 0], b[0:1]
    return w, b


class StructuralCooperator:
    """Orthogonal-residual structural cooperator with quarantine and DAG revalidation."""

    def __init__(
        self,
        alpha_admit: float = 0.02,
        alpha_quarantine: float = 0.02,
        ridge: float = 1e-3,
        competing_corr_threshold: float = 0.85,
    ) -> None:
        self.alpha_admit = float(alpha_admit)
        self.alpha_quarantine = float(alpha_quarantine)
        self.ridge = float(ridge)
        self.competing_corr_threshold = float(competing_corr_threshold)
        self._result: Optional[CooperationResult] = None

    def fit(
        self,
        preds_cal: Mapping[str, np.ndarray],
        y_cal: np.ndarray,
        preds_val: Mapping[str, np.ndarray],
        y_val: np.ndarray,
        parent_map: Optional[Mapping[str, Tuple[str, ...]]] = None,
    ) -> CooperationResult:
        """Select structural cooperation regime, weights, and quarantines using disjoint cal/val."""
        ids = list(preds_cal.keys())
        if not ids:
            raise ValueError("preds_cal must contain at least one learner")
        yc = np.asarray(y_cal, dtype=np.float64).reshape(-1)
        yv = np.asarray(y_val, dtype=np.float64).reshape(-1)
        K = len(ids)
        P_cal = {k: np.asarray(preds_cal[k], dtype=np.float64).reshape(-1) for k in ids}
        P_val = {k: np.asarray(preds_val[k], dtype=np.float64).reshape(-1) for k in ids}

        # Step 1: Screen individual learners on cal & check for active poisoning (worse than mean baseline)
        y_mean_cal = float(np.mean(yc))
        base_val_sq = (yv - y_mean_cal) ** 2
        val_mses: Dict[str, float] = {}
        cal_mses: Dict[str, float] = {}
        harm_e: Dict[str, float] = {}
        quarantined: List[str] = []

        for k in ids:
            # Fit 1D affine calibration on cal so scale mismatches don't distort single-learner screening
            w1, b1 = _fit_ridge(P_cal[k][:, None], yc, ridge=self.ridge)
            pred_c = P_cal[k] * w1[0] + b1[0]
            pred_v = P_val[k] * w1[0] + b1[0]
            cal_mses[k] = float(np.mean((yc - pred_c) ** 2))
            val_mses[k] = float(np.mean((yv - pred_v) ** 2))
            # Direct raw harm check (if raw learner output itself is poisoned vs zero/mean)
            raw_cal_sq = (yc - P_cal[k]) ** 2
            raw_val_sq = (yv - P_val[k]) ** 2
            d_harm_cal = raw_cal_sq - (yc - y_mean_cal) ** 2
            d_harm_val = raw_val_sq - base_val_sq
            cal_s = max(float(np.std(d_harm_cal)), 1e-4)
            eh = odd_monotone_tanh_evalue(d_harm_val, cal_scale=cal_s)
            harm_e[k] = eh
            # Quarantine if raw prediction is severely harmful AND calibrated prediction fails to beat mean on val
            if eh >= (K / self.alpha_quarantine) and val_mses[k] >= float(np.mean(base_val_sq)) * 0.98:
                quarantined.append(k)

        eligible = [k for k in ids if k not in quarantined]
        if not eligible:
            # Fallback to single lowest-cal-MSE learner if all were noisy
            best_k = min(ids, key=lambda k: cal_mses[k])
            eligible = [best_k]
            quarantined = [k for k in quarantined if k != best_k]

        # Step 2: Greedy orthogonal-residual forward admission on cal, verified by Bonferroni tanh e-process on val
        best_first = min(eligible, key=lambda k: cal_mses[k])
        selected: List[str] = [best_first]
        remaining = [k for k in eligible if k != best_first]
        orth_e_values: Dict[str, float] = {best_first: float("inf")}

        def _fit_and_eval(sel_ids: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            Xc = np.column_stack([P_cal[k] for k in sel_ids])
            Xv = np.column_stack([P_val[k] for k in sel_ids])
            w, b = _fit_ridge(Xc, yc, ridge=self.ridge)
            return w, b, Xc @ w + b[0], Xv @ w + b[0]

        w_cur, b_cur, pred_c_cur, pred_v_cur = _fit_and_eval(selected)
        thresh_admit = max(K, 1) / self.alpha_admit

        while remaining:
            best_cand = None
            best_cand_cal_mse = float("inf")
            best_cand_eval = 0.0
            for cand in remaining:
                trial = selected + [cand]
                _, _, pc_tr, pv_tr = _fit_and_eval(trial)
                mse_c = float(np.mean((yc - pc_tr) ** 2))
                if mse_c < best_cand_cal_mse:
                    d_cal = (yc - pred_c_cur) ** 2 - (yc - pc_tr) ** 2
                    d_val = (yv - pred_v_cur) ** 2 - (yv - pv_tr) ** 2
                    cal_s = max(float(np.std(d_cal)), 1e-4)
                    ev = odd_monotone_tanh_evalue(d_val, cal_scale=cal_s)
                    best_cand = cand
                    best_cand_cal_mse = mse_c
                    best_cand_eval = ev
            if best_cand is not None:
                orth_e_values[best_cand] = best_cand_eval
            if best_cand is not None and best_cand_eval >= thresh_admit:
                selected.append(best_cand)
                remaining.remove(best_cand)
                w_cur, b_cur, pred_c_cur, pred_v_cur = _fit_and_eval(selected)
            else:
                # Record e-values for remaining candidates too
                for cand in remaining:
                    if cand not in orth_e_values:
                        _, _, pc_tr, pv_tr = _fit_and_eval(selected + [cand])
                        d_cal = (yc - pred_c_cur) ** 2 - (yc - pc_tr) ** 2
                        d_val = (yv - pred_v_cur) ** 2 - (yv - pv_tr) ** 2
                        orth_e_values[cand] = odd_monotone_tanh_evalue(d_val, cal_scale=max(float(np.std(d_cal)), 1e-4))
                break

        # Step 3: Leave-one-out harm check among unselected vs selected & competing BMA detection
        regime = "complementary_additive" if len(selected) >= 2 else "single"
        final_ids = tuple(selected)
        final_w = w_cur
        final_b = b_cur

        # If only 1 learner was admitted additively, check whether other eligible learners are genuine
        # competing hypotheses (correlated & comparable val accuracy) -> Bayesian log-evidence softmax (no double counting)
        if len(selected) == 1 and len(eligible) >= 2:
            lead = selected[0]
            competing = [lead]
            lead_v = P_val[lead] - np.mean(P_val[lead])
            lead_norm = float(np.linalg.norm(lead_v)) + 1e-12
            for other in eligible:
                if other == lead:
                    continue
                ov = P_val[other] - np.mean(P_val[other])
                corr = abs(float(np.dot(lead_v, ov)) / (lead_norm * (float(np.linalg.norm(ov)) + 1e-12)))
                if corr >= self.competing_corr_threshold and val_mses[other] <= val_mses[lead] * 1.25:
                    competing.append(other)
            if len(competing) >= 2:
                # Bayesian log-evidence softmax over competing hypotheses on cal (validated against single)
                n_cal = yc.size
                raw_cal_mses = np.array([float(np.mean((yc - P_cal[k]) ** 2)) for k in competing], dtype=np.float64)
                sig2_hat = max(float(np.min(raw_cal_mses)), 1e-4)
                log_ev = -0.5 * n_cal * raw_cal_mses / sig2_hat
                log_ev -= float(np.max(log_ev))
                bma_w = np.exp(log_ev)
                bma_w /= float(np.sum(bma_w))
                # Verify BMA beats or ties single calibrated learner on val
                bma_val_pred = sum(bma_w[i] * P_val[k] for i, k in enumerate(competing))
                if float(np.mean((yv - bma_val_pred) ** 2)) <= float(np.mean((yv - pred_v_cur) ** 2)) * 1.02:
                    regime = "competing_bma"
                    final_ids = tuple(competing)
                    final_w = bma_w
                    final_b = np.zeros(1, dtype=np.float64)

        # Also flag any rejected learner whose inclusion strictly worsens val MSE under harm e-process
        for k in eligible:
            if k in final_ids:
                continue
            # Test direct poison relative to active predictor
            d_cal_harm = (yc - P_cal[k]) ** 2 - (yc - pred_c_cur) ** 2
            d_val_harm = (yv - P_val[k]) ** 2 - (yv - pred_v_cur) ** 2
            eh = odd_monotone_tanh_evalue(d_val_harm, cal_scale=max(float(np.std(d_cal_harm)), 1e-4))
            harm_e[k] = max(harm_e.get(k, 1.0), eh)
            if eh >= (K / self.alpha_quarantine) and float(np.mean((yv - P_val[k]) ** 2)) > 1.5 * float(np.mean((yv - pred_v_cur) ** 2)):
                quarantined.append(k)

        # Step 4: Propagate DAG revalidation triggers to any downstream learner depending on a quarantined parent
        revalidated: List[str] = []
        if parent_map and quarantined:
            q_set = set(quarantined)
            changed = True
            while changed:
                changed = False
                for lid, parents in parent_map.items():
                    if lid not in q_set and lid not in revalidated and any(p in q_set or p in revalidated for p in parents):
                        revalidated.append(lid)
                        changed = True

        self._result = CooperationResult(
            regime=regime,
            active_ids=final_ids,
            weights=np.asarray(final_w, dtype=np.float64),
            intercept=np.asarray(final_b, dtype=np.float64),
            quarantined_ids=tuple(sorted(set(quarantined))),
            revalidated_ids=tuple(sorted(set(revalidated))),
            orth_e_values=orth_e_values,
            harm_e_values=harm_e,
        )
        return self._result

    def predict(self, preds_test: Mapping[str, np.ndarray]) -> np.ndarray:
        if self._result is None:
            raise RuntimeError("StructuralCooperator.fit must be called before predict")
        X = np.column_stack([np.asarray(preds_test[k], dtype=np.float64).reshape(-1) for k in self._result.active_ids])
        return X @ self._result.weights + float(self._result.intercept[0])


class ConvexFFLBaseline:
    """UFR-002 convex-weighted FFL baseline (w >= 0, sum(w) = 1) for matched comparison (U3-C2)."""

    def __init__(self, temp: float = 0.5) -> None:
        self.temp = float(temp)
        self.ids: Tuple[str, ...] = ()
        self.weights: np.ndarray = np.array([])

    def fit(self, preds_cal: Mapping[str, np.ndarray], y_cal: np.ndarray) -> "ConvexFFLBaseline":
        self.ids = tuple(preds_cal.keys())
        yc = np.asarray(y_cal, dtype=np.float64).reshape(-1)
        P = np.column_stack([np.asarray(preds_cal[k], dtype=np.float64).reshape(-1) for k in self.ids])
        # Projected gradient on simplex to minimize ||P w - y||^2
        K = P.shape[1]
        w = np.ones(K, dtype=np.float64) / K
        L = max(float(np.linalg.norm(P.T @ P, 2)) / max(yc.size, 1), 1e-4)
        lr = 0.5 / L
        for _ in range(250):
            grad = (P.T @ (P @ w - yc)) / max(yc.size, 1)
            w = _project_simplex(w - lr * grad)
        self.weights = w
        return self

    def predict(self, preds_test: Mapping[str, np.ndarray]) -> np.ndarray:
        P = np.column_stack([np.asarray(preds_test[k], dtype=np.float64).reshape(-1) for k in self.ids])
        return P @ self.weights


def _project_simplex(v: np.ndarray) -> np.ndarray:
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, v.size + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)
