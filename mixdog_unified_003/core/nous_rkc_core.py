from __future__ import annotations

"""NOUS-RKC: Integrated Recursive Knowledge-Constructing Core (UFR-003).

Unifies in ONE executable end-to-end closed loop (0 neural gradient steps in non-gradient mode):
1. ObservableHankelStateFilter: forms persistent temporal state s_t from raw (O_t, A_t) streams.
2. Unsupervised concept discovery & RangeStabilizedSpectralLearner: discovers concept directions
   and transfers spectral priors without overcomplete null-space blow-up.
3. TangentDeficitDetector: separates optimization failure (REFINE_EXISTING) from structural novelty.
4. EmpiricalFunctionalSynthesizer: constructs callable nonlinear functional units (EFUs) directly
   from experience (no fixed {*, tanh} grammar!) and promotes them ONLY via Bonferroni tanh e-process.
5. Recursive Bidirectional Feedback: promoted learners are appended into the Core's active concept
   library so Era e+1 constructs depth-(k+1) functional learners directly atop Era e's constructed learners!
6. StructuralCooperator: combines base state predictor + discovered learners via orthogonal-residual
   additive composition (complementary) vs Bayesian evidence softmax (competing) vs e-process quarantine
   with automatic DAG descendant revalidation.

Supports exact same-path causal ablations:
- recursive_feedback=False (blocks feeding constructed learners back into future synthesis)
- shuffle_constructed_content=True (replaces constructed learner outputs with matched-scale wrong-seed
  or permuted-feature controls -> tests actual knowledge content vs mere capacity!)
- use_convex_ffl=True (replaces StructuralCooperator with UFR-002 convex FFL)
- use_fixed_grammar=True (replaces EFU with UFR-002 {*, tanh} grammar)
- memoryless_raw=True (bypasses ObservableHankelStateFilter, using raw O_t only)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np

from .functional_learner_synthesis import (
    EmpiricalFunctionalSynthesizer,
    FixedGrammarESLSBaseline,
    TangentDeficitDetector,
)
from .state_representation import ObservableHankelStateFilter, RangeStabilizedSpectralLearner
from .structural_cooperator import ConvexFFLBaseline, StructuralCooperator
from .types import ConceptLearner, EraExecutionTrace, Provenance


def _ridge_fit_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, ridge: float = 1e-2) -> np.ndarray:
    xm = X_tr.mean(axis=0)
    ym = float(np.mean(y_tr))
    Xc = X_tr - xm
    yc = y_tr - ym
    w = np.linalg.solve(Xc.T @ Xc + ridge * np.eye(Xc.shape[1]), Xc.T @ yc)
    return (X_te - xm) @ w + ym


@dataclass
class NOUSRKCCoreConfig:
    lag: int = 4
    max_state_dim: int = 12
    alpha_deficit: float = 0.02
    alpha_synth: float = 0.02
    alpha_coop: float = 0.02
    n_anchors: int = 18
    recursive_feedback: bool = True
    shuffle_constructed_content: bool = False
    use_convex_ffl: bool = False
    use_fixed_grammar: bool = False
    memoryless_raw: bool = False
    seed: int = 0


class NOUSRKCCore:
    """Single executable integrated Core executing the full recursive knowledge-construction cycle."""

    def __init__(self, config: Optional[NOUSRKCCoreConfig] = None) -> None:
        self.cfg = config or NOUSRKCCoreConfig()
        self.state_filter = ObservableHankelStateFilter(lag=self.cfg.lag, max_state_dim=self.cfg.max_state_dim)
        self.deficit_detector = TangentDeficitDetector(alpha=self.cfg.alpha_deficit)
        self.efu_synth = EmpiricalFunctionalSynthesizer(alpha=self.cfg.alpha_synth, n_anchors=self.cfg.n_anchors)
        self.grammar_synth = FixedGrammarESLSBaseline(alpha=self.cfg.alpha_synth)
        self.cooperator = StructuralCooperator(alpha_admit=self.cfg.alpha_coop, alpha_quarantine=self.cfg.alpha_coop)

        self._state_fitted: bool = False
        self._base_concept_ids: List[str] = []
        self._base_concept_proj: Optional[np.ndarray] = None  # (d_s, m_base)
        self._base_concept_mean: Optional[np.ndarray] = None
        self.constructed_learners: List[ConceptLearner] = []
        self.quarantined_ids: set[str] = set()
        self.traces: List[EraExecutionTrace] = []
        self._rng = np.random.default_rng(int(self.cfg.seed) + 101)
        self._shuffle_perms: Dict[str, np.ndarray] = {}

    def _encode_trajectories(self, obs_seq: np.ndarray, act_seq: np.ndarray, burn_in: int = 3) -> np.ndarray:
        """Map (B, T, d_o), (B, T, d_a) -> flat state representation (N, d_s) after burn_in."""
        obs_seq = np.asarray(obs_seq, dtype=np.float64)
        act_seq = np.asarray(act_seq, dtype=np.float64)
        if self.cfg.memoryless_raw:
            Z = np.concatenate([obs_seq, act_seq], axis=-1)
            return Z[:, burn_in:, :].reshape(-1, Z.shape[-1])
        if not self._state_fitted:
            self.state_filter.fit(obs_seq, act_seq, burn_in=burn_in)
            self._state_fitted = True
        S = self.state_filter.transform(obs_seq, act_seq)
        # Concatenate current action a_t cleanly with persistent state s_t
        Z = np.concatenate([S, act_seq], axis=-1)
        return Z[:, burn_in:, :].reshape(-1, Z.shape[-1])

    def _init_base_concepts(self, Z_cal: np.ndarray, n_base: int = 6) -> None:
        """Discover unsupervised orthonormal base concept axes from persistent state covariance."""
        self._base_concept_mean = Z_cal.mean(axis=0)
        Zc = Z_cal - self._base_concept_mean
        _, s, vt = np.linalg.svd(Zc, full_matrices=False)
        m = min(int(n_base), vt.shape[0])
        self._base_concept_proj = vt[:m].T
        self._base_concept_ids = [f"s_axis_{i}" for i in range(m)]

    def _compute_concept_matrix(
        self,
        Z: np.ndarray,
        include_constructed: bool = True,
        apply_content_shuffle: bool = False,
    ) -> Tuple[np.ndarray, List[str], Dict[str, int]]:
        """Evaluate all active base concepts + promoted recursive learners in topological order."""
        assert self._base_concept_proj is not None and self._base_concept_mean is not None
        C_base = (Z - self._base_concept_mean) @ self._base_concept_proj
        ids: List[str] = list(self._base_concept_ids)
        depths: Dict[str, int] = {cid: 0 for cid in ids}
        cols: List[np.ndarray] = [C_base[:, i] for i in range(C_base.shape[1])]

        if include_constructed:
            for learner in self.constructed_learners:
                if learner.status == "quarantined" or learner.learner_id in self.quarantined_ids:
                    continue
                C_cur = np.column_stack(cols)
                # Ensure learner's expected parent indices fit current concept matrix
                out = learner.predict_fn(C_cur).reshape(-1)
                if apply_content_shuffle and self.cfg.shuffle_constructed_content:
                    # Matched-capacity content-destroying control: random linear projection of same-scale
                    # random weights on Z (preserves variance/dimensionality, destroys discovered law!)
                    if learner.learner_id not in self._shuffle_perms:
                        w_rand = self._rng.normal(0.0, 1.0, size=Z.shape[1])
                        w_rand /= max(float(np.linalg.norm(w_rand)), 1e-8)
                        self._shuffle_perms[learner.learner_id] = w_rand
                    w_r = self._shuffle_perms[learner.learner_id]
                    raw_r = np.tanh((Z - self._base_concept_mean) @ w_r)
                    scale = max(float(np.std(out)), 1e-4)
                    out = (raw_r - float(np.mean(raw_r))) / max(float(np.std(raw_r)), 1e-4) * scale
                cols.append(out)
                ids.append(learner.learner_id)
                depths[learner.learner_id] = int(learner.depth)

        return np.column_stack(cols), ids, depths

    def _discover_residual_concept(
        self,
        Z_cal: np.ndarray,
        r_cal: np.ndarray,
        Z_val: np.ndarray,
        r_val: np.ndarray,
        era_idx: int,
    ) -> Optional[ConceptLearner]:
        """Extract a new linear/state concept direction aligned with an era's unexplained residual."""
        pred_c = _ridge_fit_predict(Z_cal, r_cal, Z_cal, ridge=1e-2)
        pred_v = _ridge_fit_predict(Z_cal, r_cal, Z_val, ridge=1e-2)
        v_raw = max(float(np.mean(r_val ** 2)), 1e-12)
        v_after = float(np.mean((r_val - pred_v) ** 2))
        if (v_raw - v_after) / v_raw < 0.15:
            return None
        # Compute normalized direction in base-concept coordinates
        assert self._base_concept_proj is not None and self._base_concept_mean is not None
        C_c = (Z_cal - self._base_concept_mean) @ self._base_concept_proj
        w = np.linalg.solve(C_c.T @ C_c + 1e-2 * np.eye(C_c.shape[1]), C_c.T @ r_cal)
        norm_w = float(np.linalg.norm(w))
        if norm_w < 1e-6:
            return None
        w_unit = w / norm_w
        m_base = C_c.shape[1]
        lid = f"c_era{era_idx}_lin"
        return ConceptLearner(
            learner_id=lid,
            kind="linear_concept",
            provenance=Provenance.CORE_GENERATED,
            depth=0,
            parents=tuple(self._base_concept_ids),
            predict_fn=lambda C_mat, ww=w_unit.copy(), mb=m_base: C_mat[:, :mb] @ ww,
            e_value=100.0,
            status="active",
        )

    def run_era(
        self,
        era_index: int,
        obs_cal: np.ndarray,
        act_cal: np.ndarray,
        y_cal: np.ndarray,
        obs_val: np.ndarray,
        act_val: np.ndarray,
        y_val: np.ndarray,
        obs_test: np.ndarray,
        act_test: np.ndarray,
        y_test: np.ndarray,
        burn_in: int = 3,
        extra_external_learners: Optional[Mapping[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    ) -> EraExecutionTrace:
        """Execute ONE complete integrated learning cycle for an era and return causal trace."""
        Z_cal = self._encode_trajectories(obs_cal, act_cal, burn_in=burn_in)
        Z_val = self._encode_trajectories(obs_val, act_val, burn_in=burn_in)
        Z_test = self._encode_trajectories(obs_test, act_test, burn_in=burn_in)
        yc = np.asarray(y_cal, dtype=np.float64)[:, burn_in:].reshape(-1) if np.asarray(y_cal).ndim >= 2 else np.asarray(y_cal, dtype=np.float64).reshape(-1)
        yv = np.asarray(y_val, dtype=np.float64)[:, burn_in:].reshape(-1) if np.asarray(y_val).ndim >= 2 else np.asarray(y_val, dtype=np.float64).reshape(-1)
        yt = np.asarray(y_test, dtype=np.float64)[:, burn_in:].reshape(-1) if np.asarray(y_test).ndim >= 2 else np.asarray(y_test, dtype=np.float64).reshape(-1)

        if self._base_concept_proj is None:
            self._init_base_concepts(Z_cal, n_base=min(8, Z_cal.shape[1]))

        # Step 1: Fit base linear state predictor on Z_cal
        base_pred_cal = _ridge_fit_predict(Z_cal, yc, Z_cal, ridge=1e-2)
        base_pred_val = _ridge_fit_predict(Z_cal, yc, Z_val, ridge=1e-2)
        base_pred_test = _ridge_fit_predict(Z_cal, yc, Z_test, ridge=1e-2)
        r_cal = yc - base_pred_cal
        r_val = yv - base_pred_val

        # Step 2: Evaluate active concepts (including promoted recursive learners if recursive_feedback=True)
        use_rec = bool(self.cfg.recursive_feedback)
        C_cal, c_ids, c_depths = self._compute_concept_matrix(
            Z_cal, include_constructed=use_rec, apply_content_shuffle=True
        )
        C_val, _, _ = self._compute_concept_matrix(
            Z_val, include_constructed=use_rec, apply_content_shuffle=True
        )
        C_test, _, _ = self._compute_concept_matrix(
            Z_test, include_constructed=use_rec, apply_content_shuffle=True
        )

        # Step 3: Tangent-space deficit discrimination on the active concept tangent space
        verdict = self.deficit_detector.diagnose(C_cal, r_cal, C_val, r_val)

        # Step 4: Attempt nonlinear functional learner synthesis when deficit is structural (or test directly)
        promoted: Optional[ConceptLearner] = None
        synth_info: Dict[str, float] = {"best_e_value": 1.0}
        if verdict.action == "SYNTHESIZE_NEW":
            lid = f"L_era{era_index}"
            if self.cfg.use_fixed_grammar:
                promoted, synth_info = self.grammar_synth.synthesize(c_ids, c_depths, C_cal, r_cal, C_val, r_val, lid)
            else:
                promoted, synth_info = self.efu_synth.synthesize(c_ids, c_depths, C_cal, r_cal, C_val, r_val, lid)

        # Step 5: Assemble candidate learner predictions for StructuralCooperator
        preds_cal: Dict[str, np.ndarray] = {"base_state_linear": base_pred_cal}
        preds_val: Dict[str, np.ndarray] = {"base_state_linear": base_pred_val}
        preds_test: Dict[str, np.ndarray] = {"base_state_linear": base_pred_test}
        parent_map: Dict[str, Tuple[str, ...]] = {}

        # Include any already-promoted learners as reusable predictors
        for idx_c, cid in enumerate(c_ids):
            if cid.startswith("L_era"):
                preds_cal[cid] = C_cal[:, idx_c]
                preds_val[cid] = C_val[:, idx_c]
                preds_test[cid] = C_test[:, idx_c]
                for ln in self.constructed_learners:
                    if ln.learner_id == cid:
                        parent_map[cid] = ln.parents

        if promoted is not None:
            preds_cal[promoted.learner_id] = promoted.predict_fn(C_cal).reshape(-1)
            preds_val[promoted.learner_id] = promoted.predict_fn(C_val).reshape(-1)
            preds_test[promoted.learner_id] = promoted.predict_fn(C_test).reshape(-1)
            parent_map[promoted.learner_id] = promoted.parents

        if extra_external_learners:
            for k, (pc, pv, pt) in extra_external_learners.items():
                preds_cal[k] = np.asarray(pc, dtype=np.float64).reshape(-1)
                preds_val[k] = np.asarray(pv, dtype=np.float64).reshape(-1)
                preds_test[k] = np.asarray(pt, dtype=np.float64).reshape(-1)

        # Step 6: Cooperate (StructuralCooperator vs ConvexFFL ablation)
        if self.cfg.use_convex_ffl:
            ffl = ConvexFFLBaseline().fit(preds_cal, yc)
            final_test_pred = ffl.predict(preds_test)
            coop_regime = "convex_ffl"
            active_ids = ffl.ids
            q_ids: Tuple[str, ...] = ()
        else:
            coop_res = self.cooperator.fit(preds_cal, yc, preds_val, yv, parent_map=parent_map)
            final_test_pred = self.cooperator.predict(preds_test)
            coop_regime = coop_res.regime
            active_ids = coop_res.active_ids
            q_ids = coop_res.quarantined_ids

        test_mse = float(np.mean((yt - final_test_pred) ** 2))

        # Step 7: Promote newly constructed learner into persistent library for future eras!
        if promoted is not None:
            self.constructed_learners.append(promoted)

        trace = EraExecutionTrace(
            era_index=int(era_index),
            deficit_action=verdict.action,
            promoted_learner_id=None if promoted is None else promoted.learner_id,
            promoted_depth=0 if promoted is None else int(promoted.depth),
            promoted_parents=() if promoted is None else promoted.parents,
            promoted_e_value=float(synth_info.get("best_e_value", 1.0)),
            cooperation_regime=coop_regime,
            active_learner_ids=active_ids,
            quarantined_ids=q_ids,
            test_mse=test_mse,
            extra={
                "base_test_mse": float(np.mean((yt - base_pred_test) ** 2)),
                "deficit_orth_e": float(verdict.orth_e_value),
                "deficit_tan_gain": float(verdict.tangent_gain),
                "n_active_concepts": len(c_ids),
            },
        )
        self.traces.append(trace)
        return trace

    def quarantine_and_revalidate(self, poisoned_ids: Sequence[str]) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
        """Mark falsified parent learners quarantined and propagate revalidation to DAG descendants."""
        q_new = set(poisoned_ids)
        self.quarantined_ids.update(q_new)
        revalidated: List[str] = []
        changed = True
        while changed:
            changed = False
            for ln in self.constructed_learners:
                if ln.learner_id in self.quarantined_ids:
                    ln.status = "quarantined"
                    continue
                if any(p in self.quarantined_ids or p in revalidated for p in ln.parents):
                    ln.status = "quarantined"
                    self.quarantined_ids.add(ln.learner_id)
                    revalidated.append(ln.learner_id)
                    changed = True
        preserved = tuple(
            ln.learner_id for ln in self.constructed_learners if ln.status == "active" and ln.learner_id not in self.quarantined_ids
        )
        return tuple(sorted(revalidated)), preserved
