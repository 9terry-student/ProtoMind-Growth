from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
from scipy import linalg

from .dag_revision import HeterogeneousFFL, diagnose_and_revise_dag, select_active_inquiry_actions
from .learner_synthesis import (
    ConceptCellLibrary,
    extract_era_concept_cell,
    synthesize_composed_learner,
)
from .spectral_transport import (
    ContinuousSpectralMetricLearner,
    estimate_canonical_innovation_spectrum,
)
from .structural_deficit import diagnose_structural_deficit
from .types import (
    ConceptCell,
    DeficitAction,
    DeficitDiagnosis,
    RevisionOutcome,
    SpectralBasis,
    SynthesisOutcome,
)


class NOUSESLSCore:
    """Closed-loop NOUS-ESLS (Endogenous Spectral-Structural Learner Synthesis) Core.

    Unites:
      1. Base linear transition predictor (refinable when tangent deficit is detected)
      2. Unsupervised GL(d)-invariant Continuous Spectral Metric Transport (zero human block indices)
      3. Tangent-orthogonal structural deficit discriminator (optimization failure vs structural novelty)
      4. Autonomous concept-cell learner synthesis & recursive depth-2+ chaining
      5. Observable-space Heterogeneous FFL cooperation, active EIG inquiry, and DAG causal revision
    """

    def __init__(self, d_in: int, d_out: int, ref_probes: Optional[np.ndarray] = None, seed: int = 0) -> None:
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.rng = np.random.default_rng(seed)
        self.library = ConceptCellLibrary(ref_probes=ref_probes)
        self.ffl = HeterogeneousFFL()
        # Base linear predictor W_base (d_in, d_out), b_base (d_out,)
        self.W_base: np.ndarray = np.zeros((self.d_in, self.d_out), dtype=np.float64)
        self.b_base: np.ndarray = np.zeros(self.d_out, dtype=np.float64)
        self._base_fitted: bool = False
        self.last_spectrum: Optional[SpectralBasis] = None
        self.synthesized_cells: List[ConceptCell] = []

    def fit_base_linear(self, X: np.ndarray, Y: np.ndarray, ridge: float = 1e-2) -> None:
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        mu_x = X.mean(axis=0)
        mu_y = Y.mean(axis=0)
        Xc = X - mu_x
        Yc = Y - mu_y
        self.W_base = linalg.solve(Xc.T @ Xc + ridge * np.eye(self.d_in), Xc.T @ Yc, assume_a="pos")
        self.b_base = mu_y - mu_x @ self.W_base
        self._base_fitted = True

    def predict_base(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return X @ self.W_base + self.b_base[None, :]

    def predict_full(self, X: np.ndarray, active_residual_cells: Optional[List[ConceptCell]] = None) -> np.ndarray:
        """Base prediction plus active synthesized nonlinear residual cells."""
        pred = self.predict_base(X)
        cells = self.synthesized_cells if active_residual_cells is None else active_residual_cells
        for c in cells:
            if c.status.value == "ACTIVE":
                pred = pred + self.library.predict_cell(c, X)
        return pred

    def build_spectral_learner(self, X_unsup: np.ndarray, Y_unsup: np.ndarray) -> Tuple[SpectralBasis, ContinuousSpectralMetricLearner]:
        """Compute unsupervised canonical innovation spectrum from current knowledge residuals & construct learner."""
        residuals = Y_unsup - self.predict_base(X_unsup)
        basis = estimate_canonical_innovation_spectrum(X_unsup, residuals)
        self.last_spectrum = basis
        return basis, ContinuousSpectralMetricLearner(basis)

    def absorb_prior_era(
        self,
        X_cal: np.ndarray,
        Y_cal: np.ndarray,
        X_val: np.ndarray,
        Y_val: np.ndarray,
        era_id: int,
        alpha: float = 0.01,
    ) -> Optional[ConceptCell]:
        """Discover a concept cell from an era's transitions without any evaluator labels."""
        if not self._base_fitted:
            self.fit_base_linear(X_cal, Y_cal, ridge=1e-2)
        E_cal = Y_cal - self.predict_base(X_cal)
        E_val = Y_val - self.predict_base(X_val)
        return extract_era_concept_cell(
            self.library, X_cal, E_cal, X_val, E_val, era_id=era_id, alpha=alpha
        )

    def step_era_closed_loop(
        self,
        X_cal: np.ndarray,
        Y_cal: np.ndarray,
        X_val: np.ndarray,
        Y_val: np.ndarray,
        *,
        era_id: int,
        alpha: float = 0.01,
        allow_refine: bool = True,
    ) -> Tuple[DeficitDiagnosis, Optional[SynthesisOutcome]]:
        """Execute one full ESLS closed-loop cycle on an era: diagnose -> refine or synthesize -> promote."""
        E_cal = Y_cal - self.predict_full(X_cal)
        E_val = Y_val - self.predict_full(X_val)
        diag = diagnose_structural_deficit(X_cal, E_cal, X_val, E_val, alpha=alpha)

        if diag.action == DeficitAction.REFINE_EXISTING and allow_refine:
            # Re-solve base linear class using current era data (optimization/regularization repair, 0 false spawns)
            self.fit_base_linear(X_cal, Y_cal, ridge=1e-3)
            return diag, None

        if diag.action == DeficitAction.SYNTHESIZE_NEW:
            # First ensure linear residual component is not confounding nonlinear synthesis
            syn = synthesize_composed_learner(
                self.library, X_cal, E_cal, X_val, E_val, era_id=era_id, alpha=alpha, rng=self.rng
            )
            if syn.promoted and syn.cell is not None:
                self.synthesized_cells.append(syn.cell)
            return diag, syn

        return diag, None

    def propose_inquiry_actions(
        self,
        obs_batch: np.ndarray,
        candidate_actions: np.ndarray,
        competing_predictors: List[Callable[[np.ndarray], np.ndarray]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        return select_active_inquiry_actions(obs_batch, candidate_actions, competing_predictors)

    def revise_failing_cell(
        self,
        failing_cell_id: str,
        X_probe: np.ndarray,
        Y_true_delta: np.ndarray,
    ) -> RevisionOutcome:
        return diagnose_and_revise_dag(
            self.library, failing_cell_id, X_probe, Y_true_delta
        )

    def detect_failing_composite_cell(
        self,
        X_val: np.ndarray,
        Y_val_delta: np.ndarray,
        mse_ratio_thresh: float = 1.8,
    ) -> Optional[str]:
        """Autonomously identify the highest-degradation active composite cell from observable validation residuals."""
        worst_id: Optional[str] = None
        worst_ratio = mse_ratio_thresh
        for cell in self.library.active_cells():
            if not cell.parents:
                continue
            pred = self.library.predict_cell(cell, X_val)
            mse = float(np.mean(np.sum((Y_val_delta - pred) ** 2, axis=1)))
            ratio = mse / max(cell.val_mse, 1e-6)
            if ratio > worst_ratio:
                worst_ratio = ratio
                worst_id = cell.cell_id
        return worst_id
