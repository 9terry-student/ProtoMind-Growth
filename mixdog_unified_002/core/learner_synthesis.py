from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy import linalg

from .structural_deficit import betting_e_value
from .types import CellKind, CellStatus, ConceptCell, Provenance, SynthesisOutcome


def _fit_ridge(F: np.ndarray, Y: np.ndarray, lam: float = 1e-2) -> Tuple[np.ndarray, np.ndarray]:
    """Fit Y ~ F W + b with ridge penalty on W only."""
    F = np.asarray(F, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if F.ndim == 1:
        F = F[:, None]
    if Y.ndim == 1:
        Y = Y[:, None]
    mu_f = F.mean(axis=0)
    mu_y = Y.mean(axis=0)
    Fc = F - mu_f
    Yc = Y - mu_y
    p = Fc.shape[1]
    W = linalg.solve(Fc.T @ Fc + lam * np.eye(p), Fc.T @ Yc, assume_a="pos")
    b = mu_y - mu_f @ W
    return W, b


class ConceptCellLibrary:
    """DAG library of heterogeneous, autonomously discovered and synthesized concept/learner cells."""

    def __init__(self, ref_probes: Optional[np.ndarray] = None) -> None:
        self.cells: Dict[str, ConceptCell] = {}
        self.order: List[str] = []
        self.ref_probes = ref_probes
        self._counter: int = 0

    def next_id(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}_{self._counter:03d}"

    def add_cell(self, cell: ConceptCell) -> None:
        if self.ref_probes is not None and cell.signature is None:
            cell.signature = self.predict_cell(cell, self.ref_probes).copy()
        self.cells[cell.cell_id] = cell
        if cell.cell_id not in self.order:
            self.order.append(cell.cell_id)

    def active_cells(self, kind: Optional[CellKind] = None) -> List[ConceptCell]:
        out = []
        for cid in self.order:
            c = self.cells[cid]
            if c.status != CellStatus.ACTIVE:
                continue
            if kind is None or c.kind == kind:
                out.append(c)
        return out

    def eval_concept_scalar(self, cell: ConceptCell, X: np.ndarray) -> np.ndarray:
        """Evaluate the scalar concept activation c_k(X) in R^N recursively along the DAG."""
        X = np.asarray(X, dtype=np.float64)
        if cell.kind == CellKind.LINEAR_CONCEPT:
            if cell.proj_vec is None:
                raise ValueError(f"LINEAR_CONCEPT {cell.cell_id} missing proj_vec")
            return X @ cell.proj_vec + cell.proj_bias
        if cell.kind == CellKind.BILINEAR_PRODUCT:
            p1, p2 = self.cells[cell.parents[0]], self.cells[cell.parents[1]]
            return self.eval_concept_scalar(p1, X) * self.eval_concept_scalar(p2, X)
        if cell.kind == CellKind.GATED_INTERACTION:
            p1, p2 = self.cells[cell.parents[0]], self.cells[cell.parents[1]]
            return np.tanh(self.eval_concept_scalar(p1, X)) * self.eval_concept_scalar(p2, X)
        raise ValueError(f"Unsupported concept cell kind: {cell.kind}")

    def eval_cell_features(self, cell: ConceptCell, X: np.ndarray) -> np.ndarray:
        """Return feature matrix (N, f) for a cell's predictive head."""
        s = self.eval_concept_scalar(cell, X)
        if cell.kind == CellKind.LINEAR_CONCEPT:
            return s[:, None]
        if cell.kind in (CellKind.BILINEAR_PRODUCT, CellKind.GATED_INTERACTION):
            p1, p2 = self.cells[cell.parents[0]], self.cells[cell.parents[1]]
            s1 = self.eval_concept_scalar(p1, X)
            s2 = self.eval_concept_scalar(p2, X)
            return np.column_stack([s, s1, s2])
        raise ValueError(f"Unsupported cell kind: {cell.kind}")

    def predict_cell(self, cell: ConceptCell, X: np.ndarray) -> np.ndarray:
        if cell.out_weights is None or cell.out_bias is None:
            raise ValueError(f"Cell {cell.cell_id} has no predictive head")
        F = self.eval_cell_features(cell, X)
        return F @ cell.out_weights + cell.out_bias[None, :]

    def predict_additive_ensemble(self, X: np.ndarray, cells: Optional[Sequence[ConceptCell]] = None) -> np.ndarray:
        """Sum active cell contributions weighted by their precision weights (or uniform for additive residuals)."""
        active = list(self.active_cells() if cells is None else cells)
        if not active:
            raise ValueError("No active cells in library")
        preds = [self.predict_cell(c, X) for c in active]
        weights = np.array([max(c.precision_weight, 0.0) for c in active], dtype=np.float64)
        wsum = float(np.sum(weights))
        if wsum <= 1e-12:
            weights = np.ones(len(active), dtype=np.float64) / len(active)
        else:
            weights = weights / wsum
        out = np.zeros_like(preds[0])
        for w, p in zip(weights, preds):
            out += w * p
        return out

    def descendants(self, cell_id: str) -> List[str]:
        """Return all DAG descendants of cell_id."""
        desc: List[str] = []
        queue = [cell_id]
        visited = {cell_id}
        while queue:
            cur = queue.pop(0)
            for cid in self.order:
                if cid in visited:
                    continue
                if cur in self.cells[cid].parents:
                    visited.add(cid)
                    desc.append(cid)
                    queue.append(cid)
        return desc


def extract_era_concept_cell(
    library: ConceptCellLibrary,
    X_cal: np.ndarray,
    E_cal: np.ndarray,
    X_val: np.ndarray,
    E_val: np.ndarray,
    *,
    era_id: int,
    alpha: float = 0.01,
    lam: float = 1e-2,
) -> Optional[ConceptCell]:
    """Autonomously discover a dominant unexplained linear concept direction c_k(X) from residuals.

    Uses strictly observable (X, E) via top canonical/SVD correlation direction on cal; validated on
    disjoint val via betting e-process. Zero human concept labels or formulas.
    """
    Xc = X_cal - X_cal.mean(axis=0)
    Ec = E_cal - E_cal.mean(axis=0)
    d = Xc.shape[1]
    # Regularized cross-covariance direction p = argmax corr(p^T X, E)
    cov_x = (Xc.T @ Xc) / max(len(Xc) - 1, 1) + 1e-3 * np.eye(d)
    cov_xe = (Xc.T @ Ec) / max(len(Xc) - 1, 1)
    L = linalg.cholesky(cov_x, lower=True)
    M = linalg.solve_triangular(L, cov_xe, lower=True)
    U, svals, _ = linalg.svd(M, full_matrices=False)
    if svals.size == 0 or svals[0] < 1e-8:
        return None
    p_vec = linalg.solve_triangular(L.T, U[:, 0], lower=False)
    # Normalize unit variance on cal for stable downstream composition
    raw_proj = X_cal @ p_vec
    std_p = float(np.std(raw_proj))
    if std_p < 1e-8:
        return None
    p_vec = p_vec / std_p
    p_bias = -float(np.mean(X_cal @ p_vec))

    # Fit scalar -> residual head on cal
    s_cal = (X_cal @ p_vec + p_bias)[:, None]
    s_val = (X_val @ p_vec + p_bias)[:, None]
    W, b = _fit_ridge(s_cal, E_cal, lam=lam)

    # Validate strictly on disjoint val with betting e-process
    base_sq = np.sum(E_val ** 2, axis=1)
    pred_sq = np.sum((E_val - (s_val @ W + b[None, :])) ** 2, axis=1)
    diffs = base_sq - pred_sq
    cal_sq = np.sum(E_cal ** 2, axis=1)
    cal_pred_sq = np.sum((E_cal - (s_cal @ W + b[None, :])) ** 2, axis=1)
    scale = float(max(np.median(np.abs(cal_sq - cal_pred_sq)) * 1.5, 0.25 * np.mean(cal_sq), 1e-6))
    e_val = betting_e_value(diffs, scale=scale)
    if e_val < (1.0 / alpha) or float(np.mean(diffs)) <= 0.0:
        return None

    cell = ConceptCell(
        cell_id=library.next_id(f"concept_e{era_id}"),
        kind=CellKind.LINEAR_CONCEPT,
        parents=(),
        status=CellStatus.ACTIVE,
        era_born=era_id,
        proj_vec=p_vec,
        proj_bias=p_bias,
        out_weights=W,
        out_bias=b,
        val_mse=float(np.mean(pred_sq)),
        precision_weight=1.0,
        e_value=e_val,
        provenance=Provenance.CORE_GENERATED,
        metadata={"top_singular_val": float(svals[0])},
    )
    library.add_cell(cell)
    return cell


def synthesize_composed_learner(
    library: ConceptCellLibrary,
    X_cal: np.ndarray,
    E_cal: np.ndarray,
    X_val: np.ndarray,
    E_val: np.ndarray,
    *,
    era_id: int,
    alpha: float = 0.01,
    lam: float = 5e-2,
    rng: Optional[np.random.Generator] = None,
    allow_self_pairs: bool = False,
) -> SynthesisOutcome:
    """Autonomously synthesize a NEW heterogeneous learner cell from existing concept cells (Theorem U2-M3).

    Screens all primitive algebraic compositions {c_i * c_j, tanh(c_i) * c_j} among active cells in the
    library strictly on cal, then validates the best candidate on strictly disjoint val with:
      1. Bonferroni-corrected betting e-process threshold M / alpha (kills U2-C3 multiple testing), AND
      2. Strict held-out gain over BOTH zero residual baseline AND a complexity-matched random feature basis.
    """
    active = library.active_cells()
    if len(active) < 2:
        return SynthesisOutcome(
            promoted=False,
            cell=None,
            best_e_value=1.0,
            threshold=1.0 / alpha,
            n_candidates_screened=0,
            val_gain_over_library=0.0,
            val_gain_over_random_basis=0.0,
            reason="Fewer than 2 active concept cells available for composition",
        )

    # Precompute scalar activations on cal and val
    act_cal = {c.cell_id: library.eval_concept_scalar(c, X_cal) for c in active}
    act_val = {c.cell_id: library.eval_concept_scalar(c, X_val) for c in active}

    # Build candidate tuples (kind, parent_i, parent_j)
    candidates: List[Tuple[CellKind, str, str]] = []
    for idx_i, ci in enumerate(active):
        start_j = idx_i if allow_self_pairs else idx_i + 1
        for idx_j in range(start_j, len(active)):
            cj = active[idx_j]
            candidates.append((CellKind.BILINEAR_PRODUCT, ci.cell_id, cj.cell_id))
            if ci.cell_id != cj.cell_id:
                candidates.append((CellKind.GATED_INTERACTION, ci.cell_id, cj.cell_id))
                candidates.append((CellKind.GATED_INTERACTION, cj.cell_id, ci.cell_id))

    n_cand = len(candidates)
    if n_cand == 0:
        return SynthesisOutcome(False, None, 1.0, 1.0 / alpha, 0, 0.0, 0.0, "No candidate compositions")

    # Split cal into cal_fit / cal_select to screen candidate strictly without touching val
    n_cal = X_cal.shape[0]
    mid = max(n_cal // 2, 12)

    def _feat(kind: CellKind, p1: str, p2: str, acts: Dict[str, np.ndarray]) -> np.ndarray:
        a1, a2 = acts[p1], acts[p2]
        comp = (a1 * a2) if kind == CellKind.BILINEAR_PRODUCT else (np.tanh(a1) * a2)
        return np.column_stack([comp, a1, a2])

    best_cand = None
    best_sel_mse = float("inf")
    best_cal_scales: Tuple[float, float] = (1.0, 1.0)
    for kind, p1, p2 in candidates:
        F_c = _feat(kind, p1, p2, act_cal)
        W_t, b_t = _fit_ridge(F_c[:mid], E_cal[:mid], lam=lam)
        pred_h = F_c[mid:] @ W_t + b_t[None, :]
        h_sq = np.sum((E_cal[mid:] - pred_h) ** 2, axis=1)
        m_h = float(np.mean(h_sq))
        if m_h < best_sel_mse:
            best_sel_mse = m_h
            best_cand = (kind, p1, p2)
            base_h = np.sum(E_cal[mid:] ** 2, axis=1)
            d_h = base_h - h_sq
            s_m = float(max(np.median(np.abs(d_h)), 0.15 * np.mean(base_h), 1e-6))
            s_s = float(max(np.std(d_h) * 1.5, np.mean(base_h), 1e-6))
            best_cal_scales = (s_m, s_s)

    assert best_cand is not None
    kind, p1, p2 = best_cand
    F_cal_best = _feat(kind, p1, p2, act_cal)
    F_val_best = _feat(kind, p1, p2, act_val)
    W_best, b_best = _fit_ridge(F_cal_best, E_cal, lam=lam)

    base_val_sq = np.sum(E_val ** 2, axis=1)
    pred_val_sq = np.sum((E_val - (F_val_best @ W_best + b_best[None, :])) ** 2, axis=1)
    diffs_val = base_val_sq - pred_val_sq
    e_val_score = betting_e_value(diffs_val, scale=best_cal_scales)
    bonf_thresh = float(n_cand) / alpha

    val_base_mse = float(np.mean(base_val_sq))
    val_cand_mse = float(np.mean(pred_val_sq))
    gain_lib = (val_base_mse - val_cand_mse) / max(val_base_mse, 1e-12)

    # Complexity-matched random basis control (3 random nonlinear features on X)
    rng_local = np.random.default_rng(0) if rng is None else rng
    d = X_cal.shape[1]
    R1 = rng_local.standard_normal((d, 2)) / np.sqrt(max(d, 1))
    rc_cal = X_cal @ R1
    rc_val = X_val @ R1
    F_rand_cal = np.column_stack([rc_cal[:, 0] * rc_cal[:, 1], rc_cal[:, 0], rc_cal[:, 1]])
    F_rand_val = np.column_stack([rc_val[:, 0] * rc_val[:, 1], rc_val[:, 0], rc_val[:, 1]])
    W_r, b_r = _fit_ridge(F_rand_cal, E_cal, lam=lam)
    rand_val_mse = float(np.mean(np.sum((E_val - (F_rand_val @ W_r + b_r[None, :])) ** 2, axis=1)))
    gain_rand = (rand_val_mse - val_cand_mse) / max(rand_val_mse, 1e-12)

    if e_val_score >= bonf_thresh and gain_lib > 0.05 and gain_rand > 0.03:
        new_cell = ConceptCell(
            cell_id=library.next_id(f"synth_e{era_id}"),
            kind=kind,
            parents=(p1, p2),
            status=CellStatus.ACTIVE,
            era_born=era_id,
            out_weights=W_best,
            out_bias=b_best,
            val_mse=val_cand_mse,
            precision_weight=1.0,
            e_value=e_val_score,
            provenance=Provenance.CORE_GENERATED,
            metadata={
                "val_gain_over_lib": gain_lib,
                "val_gain_over_rand": gain_rand,
                "n_candidates": float(n_cand),
            },
        )
        library.add_cell(new_cell)
        return SynthesisOutcome(
            promoted=True,
            cell=new_cell,
            best_e_value=e_val_score,
            threshold=bonf_thresh,
            n_candidates_screened=n_cand,
            val_gain_over_library=gain_lib,
            val_gain_over_random_basis=gain_rand,
            reason=f"Promoted {new_cell.cell_id} ({kind.value} of {p1}, {p2}): E={e_val_score:.1f}>={bonf_thresh:.1f}",
        )

    return SynthesisOutcome(
        promoted=False,
        cell=None,
        best_e_value=e_val_score,
        threshold=bonf_thresh,
        n_candidates_screened=n_cand,
        val_gain_over_library=gain_lib,
        val_gain_over_random_basis=gain_rand,
        reason=f"Rejected synthesis (E={e_val_score:.2f} vs {bonf_thresh:.1f}, gain_lib={gain_lib:.3f}, gain_rand={gain_rand:.3f})",
    )
