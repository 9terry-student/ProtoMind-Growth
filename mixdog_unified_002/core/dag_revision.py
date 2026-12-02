from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .learner_synthesis import ConceptCellLibrary
from .types import CellStatus, ConceptCell, RevisionOutcome


class HeterogeneousFFL:
    """Observable-space precision-weighted cooperative fusion across heterogeneous learner cells.

    Cells of different functional families (linear, bilinear, gated) cooperate exclusively via their
    observable predictions and held-out precision weights, with e-process/median-ratio poison quarantine.
    """

    def __init__(self, temp: float = 6.0, quarantine_ratio: float = 2.5) -> None:
        self.temp = float(temp)
        self.quarantine_ratio = float(quarantine_ratio)

    def calibrate_and_quarantine(
        self,
        predictors: Sequence[Tuple[str, Callable[[np.ndarray], np.ndarray]]],
        X_cal: np.ndarray,
        Y_cal: np.ndarray,
    ) -> Tuple[Dict[str, float], List[str]]:
        """Compute soft precision weights and quarantine gross poisons strictly on held-out calibration data."""
        mses: Dict[str, float] = {}
        for cid, fn in predictors:
            pred = fn(X_cal)
            mses[cid] = float(np.mean(np.sum((Y_cal - pred) ** 2, axis=1)))

        vals = np.array(list(mses.values()), dtype=np.float64)
        med = float(np.median(vals)) if vals.size > 0 else 1.0
        quarantined: List[str] = []
        active_ids: List[str] = []
        for cid, m in mses.items():
            if m > self.quarantine_ratio * max(med, 1e-8) or not np.isfinite(m):
                quarantined.append(cid)
            else:
                active_ids.append(cid)

        if not active_ids:
            # Fail-safe: keep minimum-MSE predictor
            best_cid = min(mses, key=mses.get)
            active_ids = [best_cid]
            quarantined = [cid for cid in mses if cid != best_cid]

        active_mses = np.array([mses[cid] for cid in active_ids], dtype=np.float64)
        min_m = float(np.min(active_mses))
        rel = (active_mses - min_m) / max(min_m, 1e-8)
        raw_w = np.exp(-self.temp * np.clip(rel, 0.0, 20.0))
        raw_w = raw_w / float(np.sum(raw_w))

        weights: Dict[str, float] = {cid: 0.0 for cid in mses}
        for cid, w in zip(active_ids, raw_w):
            weights[cid] = float(w)
        return weights, quarantined

    @staticmethod
    def predict(
        predictors: Sequence[Tuple[str, Callable[[np.ndarray], np.ndarray]]],
        weights: Dict[str, float],
        X: np.ndarray,
    ) -> np.ndarray:
        out: Optional[np.ndarray] = None
        for cid, fn in predictors:
            w = weights.get(cid, 0.0)
            if w <= 0.0:
                continue
            p = fn(X)
            out = (w * p) if out is None else (out + w * p)
        if out is None:
            raise ValueError("No non-zero weighted predictors in HeterogeneousFFL")
        return out


def select_active_inquiry_actions(
    obs_batch: np.ndarray,
    candidate_actions: np.ndarray,
    hypothesis_predictors: Sequence[Callable[[np.ndarray], np.ndarray]],
    prior_probs: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select active epistemic inquiry actions maximizing predictive disagreement EIG (Theorem U2-M4).

    Args:
        obs_batch: (B, d_O) current observations
        candidate_actions: (Q, d_A) candidate action menu to probe
        hypothesis_predictors: list of R callables mapping X=(B, d_O+d_A) -> (B, out_dim)
        prior_probs: optional (R,) hypothesis weights
    Returns:
        chosen_actions: (B, d_A)
        eig_scores: (B,) winning disagreement trace per state
    """
    B = obs_batch.shape[0]
    Q, d_A = candidate_actions.shape
    R = len(hypothesis_predictors)
    if R < 2:
        idx = np.zeros(B, dtype=np.int64)
        return candidate_actions[idx], np.zeros(B, dtype=np.float64)

    w = np.ones(R, dtype=np.float64) / R if prior_probs is None else np.asarray(prior_probs, dtype=np.float64)
    w = w / max(float(np.sum(w)), 1e-12)

    scores = np.zeros((B, Q), dtype=np.float64)
    for q in range(Q):
        A_q = np.broadcast_to(candidate_actions[q : q + 1], (B, d_A))
        X_q = np.hstack([obs_batch, A_q])
        preds = np.stack([fn(X_q) for fn in hypothesis_predictors], axis=0)  # (R, B, out_dim)
        mean_p = np.tensordot(w, preds, axes=([0], [0]))  # (B, out_dim)
        diff2 = np.sum((preds - mean_p[None, :, :]) ** 2, axis=2)  # (R, B)
        scores[:, q] = w @ diff2  # expected trace of predictive covariance

    best_q = np.argmax(scores, axis=1)
    chosen = candidate_actions[best_q]
    best_scores = scores[np.arange(B), best_q]
    return chosen, best_scores


def _counterfactual_parent_basis(
    s_parent: np.ndarray,
    X_std: np.ndarray,
) -> np.ndarray:
    """Features representing 'parent p is healthy while its partner may be an unknown linear function of X'."""
    s = s_parent.reshape(-1, 1)
    return np.hstack([s, np.tanh(s), s * X_std, np.tanh(s) * X_std, np.ones_like(s)])


def _fit_ridge_mat(F: np.ndarray, Y: np.ndarray, lam: float = 0.5) -> np.ndarray:
    p = F.shape[1]
    reg = lam * np.eye(p, dtype=np.float64)
    reg[-1, -1] = 1e-6  # unpenalized intercept
    return np.linalg.solve(F.T @ F + reg, F.T @ Y)


def build_causal_attribution_hypotheses(
    library: ConceptCellLibrary,
    failing_cell_id: str,
    X_hist: np.ndarray,
    Y_hist_delta: np.ndarray,
    lam: float = 0.5,
) -> List[Callable[[np.ndarray], np.ndarray]]:
    """Build strictly observable competing causal hypotheses for active EIG parent attribution.

    For a failing composite cell with parents (p_1, p_2), constructs:
      - H_keep_p1: p_1 is healthy (p_2 may be poisoned), fit on historical (X_hist, Y_hist_delta)
      - H_keep_p2: p_2 is healthy (p_1 may be poisoned), fit on historical (X_hist, Y_hist_delta)
      - H_composite: current failing composite cell prediction
    Actions maximizing disagreement among these hypotheses naturally decorrelate p_1 and p_2!
    """
    cell = library.cells[failing_cell_id]
    parents = list(cell.parents)
    X_h = np.asarray(X_hist, dtype=np.float64)
    Y_h = np.asarray(Y_hist_delta, dtype=np.float64)
    if Y_h.ndim == 1:
        Y_h = Y_h[:, None]

    mu_x = X_h.mean(axis=0)
    std_x = np.maximum(X_h.std(axis=0), 1e-6)
    Xh_std = (X_h - mu_x) / std_x

    hyps: List[Callable[[np.ndarray], np.ndarray]] = []
    for pid in parents:
        pcell = library.cells[pid]
        s_h = library.eval_concept_scalar(pcell, X_h)
        F_h = _counterfactual_parent_basis(s_h, Xh_std)
        W_h = _fit_ridge_mat(F_h, Y_h, lam=lam)

        def _make_pred(pc: ConceptCell, W: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
            def _fn(Xq: np.ndarray) -> np.ndarray:
                Xq_arr = np.asarray(Xq, dtype=np.float64)
                sq = library.eval_concept_scalar(pc, Xq_arr)
                Fq = _counterfactual_parent_basis(sq, (Xq_arr - mu_x) / std_x)
                return Fq @ W
            return _fn

        hyps.append(_make_pred(pcell, W_h))

    hyps.append(lambda Xq: library.predict_cell(cell, Xq))
    return hyps


def diagnose_and_revise_dag(
    library: ConceptCellLibrary,
    failing_cell_id: str,
    X_probe: np.ndarray,
    Y_true_delta: np.ndarray,
    *,
    poison_mse_ratio: float = 1.35,
    lam: float = 0.5,
) -> RevisionOutcome:
    """Perform strictly observable DAG causal attribution on a failing composite cell (Theorem U2-M4).

    Distinguishes corrupted parent c_i from healthy sibling c_j using counterfactual single-parent
    reconstruction on held-out probe transitions (strictly observable; zero oracle parent targets).
    """
    if failing_cell_id not in library.cells:
        return RevisionOutcome(False, [], [], 0, {}, f"Unknown cell {failing_cell_id}")

    cell = library.cells[failing_cell_id]
    parents = list(cell.parents)
    if not parents:
        cell.status = CellStatus.QUARANTINED
        return RevisionOutcome(True, [failing_cell_id], [], len(X_probe), {failing_cell_id: float("inf")}, "Root cell quarantined")

    Xp = np.asarray(X_probe, dtype=np.float64)
    Yp = np.asarray(Y_true_delta, dtype=np.float64)
    if Yp.ndim == 1:
        Yp = Yp[:, None]

    parent_scores: Dict[str, float] = {}
    n_p = Xp.shape[0]
    mid = max(n_p // 2, 8)
    X_fit, Y_fit = Xp[:mid], Yp[:mid]
    X_ev, Y_ev = Xp[mid:], Yp[mid:]
    mu_x = X_fit.mean(axis=0)
    std_x = np.maximum(X_fit.std(axis=0), 1e-6)
    Xf_std = (X_fit - mu_x) / std_x
    Xe_std = (X_ev - mu_x) / std_x

    for pid in parents:
        pcell = library.cells[pid]
        sf = library.eval_concept_scalar(pcell, X_fit)
        se = library.eval_concept_scalar(pcell, X_ev)
        Ff = _counterfactual_parent_basis(sf, Xf_std)
        Fe = _counterfactual_parent_basis(se, Xe_std)
        W_p = _fit_ridge_mat(Ff, Y_fit, lam=lam)
        pred_ev = Fe @ W_p
        parent_scores[pid] = float(np.mean(np.sum((Y_ev - pred_ev) ** 2, axis=1)))

    quarantined: List[str] = []
    preserved: List[str] = []
    min_score = min(parent_scores.values())
    max_score = max(parent_scores.values())

    for pid, sc in parent_scores.items():
        rel_ratio = sc / max(min_score, 1e-8)
        if rel_ratio >= poison_mse_ratio and max_score > min_score:
            library.cells[pid].status = CellStatus.QUARANTINED
            quarantined.append(pid)
        else:
            library.cells[pid].status = CellStatus.ACTIVE
            preserved.append(pid)

    cell.status = CellStatus.QUARANTINED
    if failing_cell_id not in quarantined:
        quarantined.append(failing_cell_id)

    return RevisionOutcome(
        triggered=True,
        quarantined_ids=quarantined,
        preserved_ids=preserved,
        active_queries_used=len(Xp),
        parent_scores=parent_scores,
        reason=f"Isolated poisoned parent(s) {[p for p in quarantined if p != failing_cell_id]} while preserving {preserved}",
    )
