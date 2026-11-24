"""Strictly blind Generalizable State Dynamics & Flexible Relation Learner (Track B v0.10.9, E-A1).

STRICT INFORMATION & SAFETY BOUNDARIES:
- Never imports worlds, generalized_driver_world, ghost_benchmark, experiment, evaluation, or oracle.
- Never reads learner.hold during base dynamics fitting, axis selection, or candidate relation fitting.
- Removes the frozen invariant-driver assumption (NO `inv_err < 1e-5` check, NO global single-axis
  driver tie across outputs, NO `gamma[drv] = 1.0` hardcoding, NO self-axis RBF collinearity).
- Inherits NoAuxSGDLearner (0 auxiliary dummy SGD updates, 0 dead auxiliary parameters).
- Leaves frozen learner.py, fitting.py, planner.py, worlds.py, explorer.py, contextual_gate.py untouched.

Provides:
- FlexibleDynamicsLearner:
    - B1_generic_dynamics_only     (enable_relations=False)
    - B2_flexible_dynamics_relations (enable_relations=True, mode='per_axis_cv')
    - B2_dense_ridge_relations     (enable_relations=True, mode='dense_multi_axis' — dev comparison)
    - B2_relations_only            (enable_relations=True, linear_base_only=True — C5 ablation)
- GeneralNeuralLearner (B3):
    - Fair compute-matched MLP given (x, a, 30-slot route) + generic 6-axis RBF (no invariant driver,
      no 1D hinge), with exact 3:1 fit/hold boundary and multi-step rollout_sequences() for planning.
"""
from time import perf_counter
import numpy as np
import torch
from torch import nn

from track_b_origin.representation import advance
from track_b_v101.no_aux_sgd import NoAuxSGDLearner


class FlexibleDynamicsLearner(NoAuxSGDLearner):
    """Per-axis fit-CV flexible base dynamics learner (no invariant-driver assumption).

    For each output axis d in {0..5} independently:
    - Fits candidate 0 (pure diagonal linear decay + action offset: gamma_d * X_d + b_{d,a}).
    - Fits candidates k in {0..5} \\ {d} (gamma_d * X_d + action-conditioned 1D RBF on X_k),
      explicitly excluding k == d to avoid linear-vs-RBF collinearity on decaying axes.
    - Selects linear vs best non-self nonlinear axis strictly via 2-fold episode-level CV
      inside `fit` (NEVER touches `hold`).
    - Optionally supports `dynamics_mode='dense_multi_axis'` (multi-axis Ridge RBF over all
      k != d simultaneously without axis selection) for Phase 3 dev comparison.
    """

    def __init__(
        self,
        model,
        cells,
        edges,
        seed,
        enable_relations=True,
        linear_base_only=False,
        dynamics_mode='per_axis_cv',
        cv_rel_gain_thresh=0.14,
        cv_abs_gain_thresh=0.00025,
    ):
        super().__init__(model, cells, edges, seed)
        self.enable_relations = bool(enable_relations)
        self.linear_base_only = bool(linear_base_only)
        if dynamics_mode not in ('per_axis_cv', 'dense_multi_axis'):
            raise ValueError(f'Unknown dynamics_mode: {dynamics_mode}')
        self.dynamics_mode = str(dynamics_mode)
        self.cv_rel_gain_thresh = float(cv_rel_gain_thresh)
        self.cv_abs_gain_thresh = float(cv_abs_gain_thresh)
        if not self.enable_relations:
            self.condition = 'no_relations'

        # Per-axis blind selection diagnostics (for C1 mechanism audit)
        self.axis_selected_driver = np.full(6, -1, dtype=np.int32)  # -1 = pure linear+action
        self.axis_driver_confidence = np.zeros(6, dtype=np.float32)
        self.axis_linear_offsets = np.zeros((5, 6), dtype=np.float32)
        self.dense_weights = None  # Used only if dynamics_mode == 'dense_multi_axis'
        self.dense_centers = np.linspace(-0.85, 0.85, 9, dtype=np.float64)
        self.dense_width = 0.22
        self._grow_cv_cache = None  # Caches fit-only 2-fold CV axis selection across inner slot loop of one grow_v101() call

    def grow_v101(self):
        self._grow_cv_cache = None
        try:
            super().grow_v101()
        finally:
            self._grow_cv_cache = None

    @staticmethod
    def _trimmed_mse(err_sq, keep_frac=0.75):
        if len(err_sq) == 0:
            return 0.0
        s = np.sort(err_sq)
        k = max(1, int(keep_frac * len(s)))
        return float(np.mean(s[:k]))

    @staticmethod
    def _fit_irls_ridge(X_des, y, reg_diag, q_keeps=(75, 70, 68)):
        reg = np.diag(reg_diag)
        b = np.linalg.solve(X_des.T @ X_des + reg, X_des.T @ y)
        for q in q_keeps:
            res = np.abs(y - X_des @ b)
            thr = max(0.035, float(np.percentile(res, q)))
            keep = res <= thr
            if keep.sum() >= max(16, X_des.shape[1] // 3):
                b = np.linalg.solve(X_des[keep].T @ X_des[keep] + reg, X_des[keep].T @ y[keep])
        return b

    @staticmethod
    def _fit_irls_block_rbf(xd, act_arr, R, y, reg_val, q_keeps=(75, 70, 68)):
        """Mathematically exact block-sparse Gram solver for [xd, (act==0)*R, ..., (act==4)*R]."""
        nc = R.shape[1]
        p = 1 + 5 * nc

        def _solve_subset(mask=None):
            if mask is None:
                xdm, Am, Rm, ym = xd, act_arr, R, y
            else:
                xdm, Am, Rm, ym = xd[mask], act_arr[mask], R[mask], y[mask]
            G = np.zeros((p, p), dtype=np.float64)
            rhs = np.zeros(p, dtype=np.float64)
            G[0, 0] = float(xdm @ xdm)
            rhs[0] = float(xdm @ ym)
            for act in range(5):
                idx = (Am == act)
                s0 = 1 + act * nc
                s1 = s0 + nc
                if np.any(idx):
                    xa = xdm[idx]
                    Ra = Rm[idx]
                    ya = ym[idx]
                    c0 = xa @ Ra
                    G[0, s0:s1] = c0
                    G[s0:s1, 0] = c0
                    G[s0:s1, s0:s1] = Ra.T @ Ra
                    rhs[s0:s1] = Ra.T @ ya
                G[s0:s1, s0:s1].flat[::nc + 1] += reg_val
            return np.linalg.solve(G, rhs)

        b = _solve_subset()
        for q in q_keeps:
            W = b[1:].reshape(5, nc)
            pred = b[0] * xd + np.einsum('ij,ij->i', R, W[act_arr])
            res = np.abs(y - pred)
            thr = max(0.035, float(np.percentile(res, q)))
            keep = res <= thr
            if int(keep.sum()) >= max(16, p // 3):
                b = _solve_subset(keep)
        return b

    @staticmethod
    def _predict_block_rbf(xd, act_arr, R, b):
        nc = R.shape[1]
        W = b[1:].reshape(5, nc)
        return b[0] * xd + np.einsum('ij,ij->i', R, W[act_arr])

    def _build_node_bank(self, all_rows, excl_slots):
        if not (len(self.ep_base) >= 6 and all(e[4] in self.ep_base for e in all_rows)):
            self.use_outcome_node = False
            return (
                {act: np.zeros((0, 6), np.float32) for act in range(5)},
                {act: np.zeros((0, 6), np.float32) for act in range(5)},
            )

        xs, as_, ys, ep_ids = [], [], [], []
        for idx_e, (x_e, a_e, r_e, rt_e, eid) in enumerate(all_rows):
            y_e = self.ep_base[eid] + r_e
            mask = np.ones(len(a_e), dtype=bool)
            for s_ex in excl_slots:
                mask &= (rt_e[:, s_ex] == 0)
            if mask.any():
                xs.append(x_e[mask, :6])
                as_.append(a_e[mask])
                ys.append(y_e[mask])
                ep_ids.append(np.full(int(mask.sum()), idx_e, dtype=np.int32))
        if not xs:
            self.use_outcome_node = False
            return (
                {act: np.zeros((0, 6), np.float32) for act in range(5)},
                {act: np.zeros((0, 6), np.float32) for act in range(5)},
            )

        X = np.concatenate(xs).astype(np.float64)
        A = np.concatenate(as_).astype(np.int64)
        Y = np.concatenate(ys).astype(np.float64)
        EP = np.concatenate(ep_ids)
        base_mask = np.max(np.abs(X), axis=1) <= 0.88
        if base_mask.sum() >= 36:
            Xm, Am, Ym, EPm = X[base_mask], A[base_mask], Y[base_mask], EP[base_mask]
        else:
            Xm, Am, Ym, EPm = X, A, Y, EP

        act_oh = np.eye(5, dtype=np.float64)[Am]
        reg_lin = np.array([0.0] + [1e-4] * 5, dtype=np.float64)

        if self.dynamics_mode == 'dense_multi_axis' and not self.linear_base_only:
            return self._build_dense_multi_axis(Xm, Am, Ym, act_oh)

        # ---- Per-Axis Strictly-Blind Fit-CV Model Selection (NO invariant-driver check!) ----
        # Use compact 9-center RBF during 2-fold fit-CV screening (low small-sample variance + fast),
        # then fit full 15-center RBF on all fit rows for axes selected as nonlinear.
        n_cv_c = 9
        cv_centers = np.linspace(-0.85, 0.85, n_cv_c)[None, :]
        cv_width = 0.20
        reg_cv_val = 2e-3

        n_centers = 15
        centers = np.linspace(-0.85, 0.85, n_centers)[None, :]
        width = 0.13
        reg_rbf_val = 1e-3

        cached_sel = self._grow_cv_cache if (self._grow_cv_cache is not None and not self.linear_base_only) else None
        cv_rbfs = None
        if not self.linear_base_only and cached_sel is None:
            cv_rbfs = [
                np.exp(-0.5 * ((Xm[:, k:k + 1] - cv_centers) / cv_width) ** 2)
                for k in range(6)
            ]

        # Deterministic 2-fold episode split strictly inside fit!
        fold0 = (EPm % 2) == 0
        fold1 = ~fold0
        use_cv = (fold0.sum() >= 20 and fold1.sum() >= 20)

        grid_x = np.linspace(-0.85, 0.85, 171, dtype=np.float64)
        rk_grid = np.exp(-0.5 * ((grid_x[:, None] - centers) / width) ** 2)

        bank_x = {act: np.zeros((len(grid_x), 6), dtype=np.float32) for act in range(5)}
        bank_r = {act: np.zeros((len(grid_x), 6), dtype=np.float32) for act in range(5)}
        for act in range(5):
            for ax in range(6):
                bank_x[act][:, ax] = grid_x.astype(np.float32)

        drv_arr = np.arange(6, dtype=np.int32)
        sel_arr = np.full(6, -1, dtype=np.int32)
        conf_arr = np.zeros(6, dtype=np.float32)
        lin_offs = np.zeros((5, 6), dtype=np.float32)
        full_rbf_cache = {}

        def _get_full_rbf(k_idx):
            if k_idx not in full_rbf_cache:
                full_rbf_cache[k_idx] = np.exp(-0.5 * ((Xm[:, k_idx:k_idx + 1] - centers) / width) ** 2)
            return full_rbf_cache[k_idx]

        for d in range(6):
            yd = Ym[:, d]
            xd = Xm[:, d]
            des_lin = np.column_stack((xd, act_oh))

            if cached_sel is not None:
                chosen_k, chosen_conf = cached_sel[d]
            else:
                # 1. Fit-CV score for linear+action model (k = -1)
                if use_cv:
                    b0 = self._fit_irls_ridge(des_lin[fold0], yd[fold0], reg_lin, q_keeps=(75,))
                    b1 = self._fit_irls_ridge(des_lin[fold1], yd[fold1], reg_lin, q_keeps=(75,))
                    sq_lin = np.concatenate([(yd[fold1] - des_lin[fold1] @ b0) ** 2, (yd[fold0] - des_lin[fold0] @ b1) ** 2])
                    cv_lin = self._trimmed_mse(sq_lin, keep_frac=0.75)
                else:
                    b_all = self._fit_irls_ridge(des_lin, yd, reg_lin, q_keeps=(75,))
                    cv_lin = self._trimmed_mse((yd - des_lin @ b_all) ** 2, keep_frac=0.75)

                best_k = -1
                best_cv = cv_lin
                if not self.linear_base_only and cv_lin > self.cv_abs_gain_thresh:
                    for k in range(6):
                        if k == d:
                            continue  # Strictly exclude self-axis to prevent gamma_d vs RBF(X_d) collinearity!
                        Rk = cv_rbfs[k]
                        if use_cv:
                            bk0 = self._fit_irls_block_rbf(xd[fold0], Am[fold0], Rk[fold0], yd[fold0], reg_cv_val, q_keeps=(75,))
                            bk1 = self._fit_irls_block_rbf(xd[fold1], Am[fold1], Rk[fold1], yd[fold1], reg_cv_val, q_keeps=(75,))
                            p1 = self._predict_block_rbf(xd[fold1], Am[fold1], Rk[fold1], bk0)
                            p0 = self._predict_block_rbf(xd[fold0], Am[fold0], Rk[fold0], bk1)
                            sq_k = np.concatenate([(yd[fold1] - p1) ** 2, (yd[fold0] - p0) ** 2])
                            cv_k = self._trimmed_mse(sq_k, keep_frac=0.75)
                        else:
                            bk = self._fit_irls_block_rbf(xd, Am, Rk, yd, reg_cv_val, q_keeps=(75,))
                            p_all = self._predict_block_rbf(xd, Am, Rk, bk)
                            cv_k = self._trimmed_mse((yd - p_all) ** 2, keep_frac=0.75)
                        if cv_k < best_cv:
                            best_cv = cv_k
                            best_k = k

                rel_gain = float((cv_lin - best_cv) / max(cv_lin, 1e-8)) if best_k >= 0 else 0.0
                abs_gain = float(cv_lin - best_cv) if best_k >= 0 else 0.0
                if best_k >= 0 and rel_gain >= self.cv_rel_gain_thresh and abs_gain >= self.cv_abs_gain_thresh:
                    chosen_k, chosen_conf = int(best_k), float(np.clip(rel_gain, 0.0, 1.0))
                else:
                    chosen_k, chosen_conf = -1, 0.0

            if chosen_k >= 0:
                # Axis d is nonlinearly driven by chosen_k -> fit full 15-center RBF on all fit rows
                b_final = self._fit_irls_block_rbf(xd, Am, _get_full_rbf(chosen_k), yd, reg_rbf_val, q_keeps=(75, 70, 68))
                self.gamma[d] = float(np.clip(b_final[0], 0.0, 1.02))
                drv_arr[d] = int(chosen_k)
                sel_arr[d] = int(chosen_k)
                conf_arr[d] = float(chosen_conf)
                for act in range(5):
                    w_act = b_final[1 + act * n_centers:1 + (act + 1) * n_centers]
                    bank_r[act][:, d] = (rk_grid @ w_act).astype(np.float32)
            else:
                # Axis d is accurately modeled by pure diagonal linear decay + action offset!
                b_final = self._fit_irls_ridge(des_lin, yd, reg_lin, q_keeps=(80, 75, 70))
                self.gamma[d] = float(np.clip(b_final[0], 0.0, 1.02))
                drv_arr[d] = int(d)
                sel_arr[d] = -1
                conf_arr[d] = 0.0
                for act in range(5):
                    off_val = float(b_final[1 + act])
                    lin_offs[act, d] = off_val
                    bank_r[act][:, d] = off_val

        if cached_sel is None and not self.linear_base_only:
            self._grow_cv_cache = [(int(sel_arr[d]), float(conf_arr[d])) for d in range(6)]

        self.driver_axis = drv_arr
        self.axis_selected_driver = sel_arr
        self.axis_driver_confidence = conf_arr
        self.axis_linear_offsets = lin_offs
        self.dense_weights = None
        self.use_outcome_node = True
        return bank_x, bank_r

    def _build_dense_multi_axis(self, Xm, Am, Ym, act_oh):
        """Alternative purely dense multi-axis Ridge RBF (all k != d simultaneously, zero axis selection)."""
        c = self.dense_centers[None, :]
        w = self.dense_width
        nc = len(self.dense_centers)
        all_rbfs = [
            np.hstack([(Am == act)[:, None] * np.exp(-0.5 * ((Xm[:, k:k + 1] - c) / w) ** 2) for act in range(5)])
            for k in range(6)
        ]
        weights = {}
        for d in range(6):
            yd = Ym[:, d]
            other_ks = [k for k in range(6) if k != d]
            Phi = np.hstack([all_rbfs[k] for k in other_ks])
            des = np.column_stack((Xm[:, d], act_oh, Phi))
            reg = np.array([0.0] + [1e-4] * 5 + [0.15] * Phi.shape[1], dtype=np.float64)
            b = self._fit_irls_ridge(des, yd, reg, q_keeps=(75, 70))
            self.gamma[d] = float(np.clip(b[0], 0.0, 1.02))
            weights[d] = (other_ks, b[1:6].astype(np.float32), b[6:].astype(np.float32))
        self.dense_weights = weights
        self.driver_axis = np.arange(6, dtype=np.int32)
        self.axis_selected_driver = np.full(6, -2, dtype=np.int32)  # -2 = dense multi-axis
        self.axis_driver_confidence = np.ones(6, dtype=np.float32)
        self.use_outcome_node = True
        return (
            {act: np.zeros((0, 6), np.float32) for act in range(5)},
            {act: np.zeros((0, 6), np.float32) for act in range(5)},
        )

    def _eval_dense_multi_axis(self, x_obs, act_arr):
        n = len(act_arr)
        out = np.zeros((n, 6), dtype=np.float32)
        c = self.dense_centers[None, :]
        w = self.dense_width
        nc = len(self.dense_centers)
        # Precompute 6 axis RBF evaluations (n, nc)
        r_ax = [np.exp(-0.5 * ((x_obs[:, k:k + 1] - c) / w) ** 2).astype(np.float32) for k in range(6)]
        for d in range(6):
            other_ks, b_act, w_phi = self.dense_weights[d]
            out[:, d] = b_act[act_arr]
            # w_phi layout: for each k in other_ks, 5 actions x nc centers
            stride_k = 5 * nc
            for idx_k, k in enumerate(other_ks):
                wk = w_phi[idx_k * stride_k:(idx_k + 1) * stride_k].reshape(5, nc)
                out[:, d] += np.sum(r_ax[k] * wk[act_arr], axis=1)
        return out

    def _lut_lookup(self, x_obs, act_arr):
        if self.dense_weights is not None:
            return self._eval_dense_multi_axis(x_obs, act_arr)
        return super()._lut_lookup(x_obs, act_arr)

    def _eval_node_bank(self, bank_x, bank_r, x_obs, act_arr, base_obs=None):
        if self.dense_weights is not None:
            out = self._eval_dense_multi_axis(x_obs, act_arr)
            if self.use_outcome_node and base_obs is not None:
                y_node = self.gamma[None, :] * x_obs[:, :6] + out
                return (y_node - base_obs).astype(np.float32)
            return out
        return super()._eval_node_bank(bank_x, bank_r, x_obs, act_arr, base_obs=base_obs)

    def dynamics_diagnostics(self):
        return dict(
            dynamics_mode=self.dynamics_mode,
            linear_base_only=self.linear_base_only,
            enable_relations=self.enable_relations,
            gamma=[round(float(x), 5) for x in self.gamma],
            axis_selected_driver=[int(x) for x in self.axis_selected_driver],
            axis_driver_confidence=[round(float(x), 4) for x in self.axis_driver_confidence],
        )


class _AnalyticFeatureMLP(nn.Module):
    def __init__(self, in_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 6),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z):
        return self.net(z)


class GeneralNeuralLearner:
    """B3 — Fair Compute-Matched General Neural Baseline (N2_neural_analytic_features level).

    Input: observed 6D state x, action one-hot a, 30-slot action-pair route, and generic
    9-center Gaussian RBF across ALL 6 axes (NO invariant driver axis, NO 1D hinge prior).
    Uses exact same 3:1 fit/hold boundary as B0/B1/B2 and supports rollout_sequences() for planning.
    """

    def __init__(self, seed=0, hidden=128, steps_per_ep=24, batch_size=64, lr=3e-3):
        self.condition = 'B3_general_neural'
        self.seed = int(seed)
        torch.manual_seed(self.seed)
        self.rng = np.random.default_rng(self.seed)
        self.centers = np.linspace(-0.85, 0.85, 9, dtype=np.float32)[None, None, :]
        self.width = 0.22
        self.in_dim = 6 + 5 + 30 + 54  # 95
        self.net = _AnalyticFeatureMLP(self.in_dim, hidden=hidden)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=1e-5)
        self.steps_per_ep = int(steps_per_ep)
        self.batch_size = int(batch_size)
        self.fit = []
        self.hold = []
        self.curves = []
        self.discovered = {}
        self.discovered_specs = {}
        self.slot_gate = {}
        self.updates = 0
        self.train_rows = 0
        self.train_seconds = 0.0
        self.use_outcome_node = False

    def _featurize(self, x6, a, prev_a):
        n = len(a)
        a_oh = np.eye(5, dtype=np.float32)[a]
        route = np.zeros((n, 30), dtype=np.float32)
        route[np.arange(n), a] = 1.0
        valid = prev_a >= 0
        if np.any(valid):
            idx_v = np.flatnonzero(valid)
            route[idx_v, 5 + 5 * prev_a[idx_v] + a[idx_v]] = 1.0
        rbf = np.exp(-0.5 * ((x6[:, :6, None] - self.centers) / self.width) ** 2).reshape(n, -1).astype(np.float32)
        return np.concatenate([x6[:, :6].astype(np.float32), a_oh, route, rbf], axis=1)

    def predict_batch(self, x6, a, prev_a):
        feat = self._featurize(x6, a, prev_a)
        with torch.no_grad():
            return self.net(torch.as_tensor(feat)).numpy().astype(np.float32)

    def observe(self, episode):
        x = episode.histories()
        a = episode.actions
        y = episode.outcomes.astype(np.float32)
        prev_a = np.where(np.sum(x[:, 18:23], axis=1) > 0, np.argmax(x[:, 18:23], axis=1), -1)
        pred = self.predict_batch(x[:, :6], a, prev_a)
        err = float(np.mean((pred - y) ** 2))
        self.curves.append(dict(episode=len(self.curves), mse=err, rows=len(a)))
        feat = self._featurize(x[:, :6], a, prev_a)
        if len(self.curves) % 4 == 0:
            self.hold.append((feat, y, episode.identity))
        else:
            self.fit.append((feat, y, episode.identity))

        began = perf_counter()
        if self.fit:
            X_all = np.concatenate([e[0] for e in self.fit], axis=0)
            Y_all = np.concatenate([e[1] for e in self.fit], axis=0)
            X_rec = np.concatenate([e[0] for e in self.fit[-6:]], axis=0)
            Y_rec = np.concatenate([e[1] for e in self.fit[-6:]], axis=0)
            half = self.batch_size // 2
            for _ in range(self.steps_per_ep):
                ir = self.rng.integers(len(X_rec), size=half)
                ip = self.rng.integers(len(X_all), size=self.batch_size - half)
                bx = np.concatenate([X_rec[ir], X_all[ip]], axis=0)
                by = np.concatenate([Y_rec[ir], Y_all[ip]], axis=0)
                p = self.net(torch.as_tensor(bx))
                loss = (p - torch.as_tensor(by)).square().mean()
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 3.0)
                self.optimizer.step()
                self.updates += 1
                self.train_rows += self.batch_size
        self.train_seconds += perf_counter() - began

    def rollout_sequences(self, history, seq, source=-1):
        obs = np.repeat(history[None, :6].astype(np.float32), len(seq), axis=0)
        prev = np.full(len(seq), -1, dtype=np.int64)
        for act in seq.T:
            obs = self.predict_batch(obs, act, prev)
            prev = act
        return obs

    def plan_execute(self, env, start_history, horizon, axis, goal, tolerance=0.12):
        from itertools import product
        seq = np.asarray(list(product(range(5), repeat=horizon)), dtype=np.int64)
        obs = np.array(start_history[:6], dtype=np.float32, copy=True)
        prev = -1
        actions, actuals = [], []
        for step_i in range(horizon):
            rem = horizon - step_i
            sub_seq = np.asarray(list(product(range(5), repeat=rem)), dtype=np.int64)
            o_cur = np.repeat(obs[None, :], len(sub_seq), axis=0)
            p_cur = np.full(len(sub_seq), prev, dtype=np.int64)
            for a_col in sub_seq.T:
                o_cur = self.predict_batch(o_cur, a_col, p_cur)
                p_cur = a_col
            best_i = int(np.argmin(np.abs(o_cur[:, axis] - goal)))
            a = int(sub_seq[best_i, 0])
            obs = env.step(a)
            actions.append(a)
            actuals.append(obs.tolist())
            prev = a
        err = float(abs(actuals[-1][axis] - goal))
        return dict(success=bool(err <= tolerance), error=round(err, 6), actions=actions)

    def budget(self):
        return dict(
            parameters=int(sum(p.numel() for p in self.net.parameters())),
            updates=int(self.updates),
            train_rows=int(self.train_rows),
            train_seconds=round(float(self.train_seconds), 4),
            node_lut_scalars=0,
            auxiliary_parameters=0,
        )
