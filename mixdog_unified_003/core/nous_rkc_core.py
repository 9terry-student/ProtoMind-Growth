from __future__ import annotations

"""NOUS-RKC: Integrated Recursive Knowledge-Constructing Core (UFR-003 Phase B).

One executable loop per era (0 neural gradient steps):
1. PredictiveStateFilter forms the persistent state s_t from raw (O_t, A_t) (fitted on the first era).
2. State coordinates [s_t, a_t] are whitened with first-era statistics.
3. The library of constructed learners is evaluated in construction order; each learner reads its named
   inputs (state coordinates and earlier learners).
4. TangentDeficitDetector certifies whether the base residual is a recombination of existing knowledge
   (REFINE_EXISTING) and returns the remainder.
5. EmpiricalFunctionalSynthesizer constructs and certifies a new EFU on that remainder, with directions
   discovered in coordinates augmented by existing learners (knowledge-conditioned).
6. StructuralCooperator combines the base claim with library and new learners (features).
7. A certified learner joins the library and becomes an input for later eras.

Same-path ablations: recursive_feedback=False (library neither evaluated nor reused);
shuffle_constructed_content=True (library outputs replaced by matched-scale random projections of the
state); use_fixed_grammar=True (UFR-002 grammar instead of EFU); memoryless_raw=True ([O_t, A_t] instead of
the predictive state); use_convex_ffl=True (UFR-002 convex FFL instead of the cooperator).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from .functional_learner_synthesis import (
    EmpiricalFunctionalSynthesizer,
    FixedGrammarESLSBaseline,
    TangentDeficitDetector,
)
from .state_representation import PredictiveStateFilter
from .structural_cooperator import ConvexFFLBaseline, StructuralCooperator
from .types import ConceptLearner, EraExecutionTrace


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
    horizon: int = 3
    alpha_refine: float = 0.02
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
        self.state_filter = PredictiveStateFilter(lag=self.cfg.lag, horizon=self.cfg.horizon)
        self.refine_test = TangentDeficitDetector(alpha=self.cfg.alpha_refine)
        self.efu_synth = EmpiricalFunctionalSynthesizer(alpha=self.cfg.alpha_synth, n_anchors=self.cfg.n_anchors)
        self.grammar_synth = FixedGrammarESLSBaseline(alpha=self.cfg.alpha_synth)
        self.cooperator = StructuralCooperator(alpha_admit=self.cfg.alpha_coop, alpha_quarantine=self.cfg.alpha_coop)

        self._state_fitted: bool = False
        self._z_mean: Optional[np.ndarray] = None
        self._whiten: Optional[np.ndarray] = None
        self.coord_ids: List[str] = []
        self.constructed_learners: List[ConceptLearner] = []
        self.quarantined_ids: set[str] = set()
        self.traces: List[EraExecutionTrace] = []
        self._rng = np.random.default_rng(int(self.cfg.seed) + 101)
        # fixed at first use (that era's D_cal) so the control is one function across splits
        self._shuffle_dirs: Dict[str, Tuple[np.ndarray, float, float, float]] = {}

    def _encode(self, obs_seq: np.ndarray, act_seq: np.ndarray, burn_in: int) -> np.ndarray:
        """(B, T, d_o), (B, T, d_a) -> (N, d_z) rows after burn_in: [s_t, a_t] or memoryless [O_t, A_t]."""
        obs_seq = np.asarray(obs_seq, dtype=np.float64)
        act_seq = np.asarray(act_seq, dtype=np.float64)
        if self.cfg.memoryless_raw:
            Z = np.concatenate([obs_seq, act_seq], axis=-1)
        else:
            if not self._state_fitted:
                self.state_filter.fit(obs_seq, act_seq, burn_in=burn_in)
                self._state_fitted = True
            Z = np.concatenate([self.state_filter.transform(obs_seq, act_seq), act_seq], axis=-1)
        return Z[:, burn_in:, :].reshape(-1, Z.shape[-1])

    def _coords(self, Z: np.ndarray) -> np.ndarray:
        """Whitened state coordinates; whitening is fixed by the first call (first era's D_cal)."""
        if self._whiten is None:
            self._z_mean = Z.mean(axis=0)
            ev, V = np.linalg.eigh(np.cov((Z - self._z_mean).T))
            ev = np.maximum(ev, 1e-8 * float(ev.max()))
            self._whiten = V @ np.diag(1.0 / np.sqrt(ev)) @ V.T
            self.coord_ids = [f"s{i}" for i in range(Z.shape[1])]
        return (Z - self._z_mean) @ self._whiten

    def _active_library(self) -> List[ConceptLearner]:
        return [ln for ln in self.constructed_learners if ln.status == "active" and ln.learner_id not in self.quarantined_ids]

    def _library_outputs(self, B: np.ndarray) -> Dict[str, np.ndarray]:
        """Evaluate active learners in construction order, each on its named inputs."""
        cols: Dict[str, np.ndarray] = {cid: B[:, i] for i, cid in enumerate(self.coord_ids)}
        out: Dict[str, np.ndarray] = {}
        for ln in self._active_library():
            val = np.asarray(ln.predict_fn(np.column_stack([cols[i] for i in ln.input_ids])), dtype=np.float64).reshape(-1)
            if self.cfg.shuffle_constructed_content:
                if ln.learner_id not in self._shuffle_dirs:
                    w = self._rng.normal(0.0, 1.0, size=B.shape[1])
                    w = w / max(float(np.linalg.norm(w)), 1e-8)
                    raw0 = np.tanh(B @ w)
                    self._shuffle_dirs[ln.learner_id] = (
                        w, float(np.mean(raw0)), max(float(np.std(raw0)), 1e-4), max(float(np.std(val)), 1e-4)
                    )
                w, mu, sd, scale = self._shuffle_dirs[ln.learner_id]
                val = (np.tanh(B @ w) - mu) / sd * scale
            cols[ln.learner_id] = val
            out[ln.learner_id] = val
        return out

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
    ) -> EraExecutionTrace:
        """Execute one integrated learning cycle for an era and return its causal trace."""
        split = ("cal", "val", "test")
        Z = {
            "cal": self._encode(obs_cal, act_cal, burn_in),
            "val": self._encode(obs_val, act_val, burn_in),
            "test": self._encode(obs_test, act_test, burn_in),
        }
        y = {
            k: np.asarray(v, dtype=np.float64)[:, burn_in:].reshape(-1)
            for k, v in (("cal", y_cal), ("val", y_val), ("test", y_test))
        }
        B = {k: self._coords(Z[k]) for k in split}
        base = {k: _ridge_fit_predict(Z["cal"], y["cal"], Z[k], ridge=1e-2) for k in split}
        resid = {k: y[k] - base[k] for k in split}

        lib = {k: (self._library_outputs(B[k]) if self.cfg.recursive_feedback else {}) for k in split}
        lib_ids = list(lib["cal"].keys())
        n_rows = {k: y[k].shape[0] for k in split}
        L = {k: (np.column_stack([lib[k][i] for i in lib_ids]) if lib_ids else np.zeros((n_rows[k], 0))) for k in split}

        verdict = self.refine_test.diagnose(L["cal"], resid["cal"], L["val"], resid["val"])

        ids = self.coord_ids + lib_ids
        C = {k: np.hstack([B[k], L[k]]) for k in split}
        depths = {ln.learner_id: int(ln.depth) for ln in self.constructed_learners}
        lid = f"L_era{era_index}"
        if self.cfg.use_fixed_grammar:
            promoted, synth_info = self.grammar_synth.synthesize(
                ids, depths, C["cal"], resid["cal"], C["val"], resid["val"], lid, atom_ids=lib_ids,
                nuisance_cal=L["cal"], nuisance_val=L["val"],
            )
        else:
            promoted, synth_info = self.efu_synth.synthesize(
                ids, depths, C["cal"], resid["cal"], C["val"], resid["val"], lid,
                coord_ids=self.coord_ids, atom_ids=lib_ids, nuisance_cal=L["cal"], nuisance_val=L["val"],
                seed=int(self.cfg.seed) + int(era_index),
            )

        preds = {k: {"base_state_linear": base[k], **lib[k]} for k in split}
        if promoted is not None:
            col = {cid: j for j, cid in enumerate(ids)}
            in_cols = [col[i] for i in promoted.input_ids]
            for k in split:
                preds[k][lid] = np.asarray(promoted.predict_fn(C[k][:, in_cols]), dtype=np.float64).reshape(-1)
        feature_ids = lib_ids + ([lid] if promoted is not None else [])

        if self.cfg.use_convex_ffl:
            ffl = ConvexFFLBaseline().fit(preds["cal"], y["cal"])
            final_test_pred = ffl.predict(preds["test"])
            coop_regime = "convex_ffl"
            active_ids = ffl.ids
            q_ids: Tuple[str, ...] = ()
        else:
            coop_res = self.cooperator.fit(preds["cal"], y["cal"], preds["val"], y["val"], feature_ids=feature_ids)
            final_test_pred = self.cooperator.predict(preds["test"])
            coop_regime = coop_res.regime
            active_ids = coop_res.active_ids
            q_ids = coop_res.quarantined_ids

        test_mse = float(np.mean((y["test"] - final_test_pred) ** 2))
        if promoted is not None:
            self.constructed_learners.append(promoted)

        trace = EraExecutionTrace(
            era_index=int(era_index),
            deficit_action="SYNTHESIZE_NEW" if promoted is not None else verdict.action,
            promoted_learner_id=None if promoted is None else promoted.learner_id,
            promoted_depth=0 if promoted is None else int(promoted.depth),
            promoted_parents=() if promoted is None else promoted.parents,
            promoted_e_value=float(synth_info.get("best_e_value", 1.0)),
            cooperation_regime=coop_regime,
            active_learner_ids=tuple(active_ids),
            quarantined_ids=tuple(q_ids),
            test_mse=test_mse,
            extra={
                "base_test_mse": float(np.mean((y["test"] - base["test"]) ** 2)),
                "refine_action": verdict.action,
                "refine_e_value": float(verdict.tangent_e_value),
                "refine_gain": float(verdict.tangent_gain),
                "synth_threshold": float(synth_info.get("bonferroni_threshold", float("nan"))),
                "n_library_inputs": len(lib_ids),
                "state_dim": len(self.coord_ids),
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
