"""Observation-only linear coupling candidates for the v0.10.10 development study."""
from time import process_time

import numpy as np

from track_b_v101.general_dynamics_learner import FlexibleDynamicsLearner


def _fit(design, target):
    """Ridge with two trimmed residual refits, using only supplied fitting rows."""
    diagonal = np.full(design.shape[1], 0.002, dtype=np.float64)
    gram = np.diag(diagonal)
    coeff = np.linalg.solve(design.T @ design + gram, design.T @ target)
    for q in (0.80, 0.72):
        resid = np.abs(target-design @ coeff)
        keep = resid <= max(0.012, float(np.quantile(resid, q)))
        if keep.sum() >= design.shape[1]+4:
            subset = design[keep]
            coeff = np.linalg.solve(subset.T @ subset + gram, subset.T @ target[keep])
    return coeff


def _score(sq):
    return float(np.mean(np.sort(sq)[:max(1, int(.75*len(sq)))]))


def _folds(design, target, left, right):
    weights = [_fit(design[train], target[train]) for train in (left, right)]
    errors = np.concatenate([(target[test]-design[test] @ coeff)**2
                             for test, coeff in zip((right, left), weights)])
    return _score(errors), np.asarray(weights)


def estimate_coupling(states, actions, outcomes, episode_index, sparse):
    """Fit every ordered non-self axis pair. No driver/edges/coefficients are supplied.

    One action-conditioned nonlinear input is selected with episode-level folds
    inside fit. Linear coefficients compete jointly with the screened basis.
    For sparse fits, an edge needs sign agreement, minimum magnitude, and a
    collective held-fold improvement over the diagonal alternative.
    """
    states = np.asarray(states, dtype=np.float64)
    outcomes = np.asarray(outcomes, dtype=np.float64)
    left = (episode_index % 2 == 0)
    right = ~left
    matrix = np.zeros((6, 6), dtype=np.float32)
    selected = [-1]*6
    comparisons = [None]*6
    if min(left.sum(), right.sum()) < 40:
        return matrix, selected, comparisons
    action = np.eye(5)[actions]
    core = np.column_stack((states, action))
    centers = np.linspace(-0.85, 0.85, 7)
    features = np.exp(-.5*((states[:, :, None]-centers)/.22)**2)
    # Include an action offset and use independent nuisance curves per action.
    nonlinear = [(features[:, k, None, :]*action[:, :, None]).reshape(len(states), -1)
                 for k in range(6)]
    for axis in range(6):
        target = outcomes[:, axis]
        base_score, base_coef = _folds(core, target, left, right)
        design, score, coefficients = core, base_score, base_coef
        if base_score > 4e-5:
            for source in range(6):
                if source == axis or np.std(states[:, source]) < .035:
                    continue
                candidate = np.column_stack((core, nonlinear[source]))
                cv_score, cv_coef = _folds(candidate, target, left, right)
                if cv_score+max(4e-5,.04*base_score) < score:
                    design, score, coefficients = candidate, cv_score, cv_coef
                    selected[axis] = source
        candidates = [k for k in range(6) if k != axis]
        tail = list(range(6, design.shape[1]))
        if sparse:
            candidates = [
                k for k in candidates
                if coefficients[0, k]*coefficients[1, k] > 0
                and min(abs(coefficients[0, k]), abs(coefficients[1, k])) >= .035
                and np.std(states[:, k]) >= .035
            ]
            reduced = design[:, [axis]+tail]
            diagonal_score, _ = _folds(reduced, target, left, right)
            if candidates:
                kept = design[:, [axis]+candidates+tail]
                sparse_score, _ = _folds(kept, target, left, right)
                if diagonal_score-sparse_score < max(4e-5,.10*diagonal_score):
                    candidates = []
            comparisons[axis] = [diagonal_score, score]
        if candidates:
            chosen = design[:, [axis]+candidates+tail]
            w = _fit(chosen, target)
            matrix[axis, candidates] = w[1:1+len(candidates)]
    return matrix, selected, comparisons


class CrossAxisLearner(FlexibleDynamicsLearner):
    """Fit an off-diagonal correction before the existing fit-only base/hinge loop."""
    def __init__(self, model, cells, edges, seed, mode):
        if mode not in ("sparse","dense","removed"):
            raise ValueError(f"Unknown coupling mode {mode!r}")
        super().__init__(model, cells, edges, seed, enable_relations=True, dynamics_mode="per_axis_cv")
        self.cross_mode = mode
        self.cross_matrix = np.zeros((6,6), dtype=np.float32)
        self.cross_source = [-1]*6
        self.cross_cv = [None]*6
        self.cross_cpu = 0.0
        self.cross_rows = 0
        self._adjusted_fit = None

    def grow_v101(self):
        self._adjusted_fit = None
        try:
            super().grow_v101()
        finally:
            self._adjusted_fit = None

    def _build_node_bank(self, all_rows, excl_slots):
        if self.cross_mode == "removed":
            return super()._build_node_bank(all_rows, excl_slots)
        if self._adjusted_fit is None:
            started = process_time()
            collected = []
            for index, (x, actions, residual, route, identity) in enumerate(all_rows):
                clean = np.max(np.abs(x[:, :6]), axis=1) <= 0.95
                if excl_slots:
                    slots = sorted(excl_slots)
                    clean &= ~np.any(route[:, slots] > 0, axis=1)
                collected.append((x[clean, :6], actions[clean],
                                  (self.ep_base[identity]+residual)[clean],
                                  np.full(clean.sum(),index)))
            x, actions, y, ids = (np.concatenate(parts) for parts in zip(*collected))
            if len(x):
                self.cross_matrix, self.cross_source, self.cross_cv = estimate_coupling(
                    x, actions, y, ids, sparse=self.cross_mode=="sparse")
            else:
                self.cross_matrix.fill(0.0)
                self.cross_source, self.cross_cv = [-1]*6, [None]*6
            self.cross_rows += len(x)
            self.cross_cpu += process_time()-started
            self._adjusted_fit = {
                identity: (x, actions, residual-x[:, :6] @ self.cross_matrix.T, route, identity)
                for x, actions, residual, route, identity in all_rows
            }
        return super()._build_node_bank([self._adjusted_fit[e[4]] for e in all_rows], excl_slots)

    def _eval_node_bank(self, bank_x, bank_r, x_obs, act_arr, base_obs=None):
        prediction = super()._eval_node_bank(bank_x, bank_r, x_obs, act_arr, base_obs)
        if not self.use_outcome_node or self.cross_mode == "removed":
            return prediction
        return prediction + x_obs[:, :6] @ self.cross_matrix.T

    def _lut_lookup(self, x_obs, act_arr):
        prediction = super()._lut_lookup(x_obs, act_arr)
        if not self.use_outcome_node or self.cross_mode == "removed":
            return prediction
        return prediction + x_obs[:, :6] @ self.cross_matrix.T

    def budget(self):
        budget = super().budget()
        active = int(np.count_nonzero(self.cross_matrix))
        budget.update(coupling_mode=self.cross_mode, learned_coupling_coefficients=active,
                      allocated_coupling_scalars=int(self.cross_matrix.size),
                      coupling_fit_rows=self.cross_rows, coupling_fit_cpu_seconds=self.cross_cpu)
        budget["effective_inference_parameters"] += active
        return budget
