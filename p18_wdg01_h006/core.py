"""Cold-Start ProtoMind Core with Open Continuous/Linear Mapping & Identifiability Diagnostics.

All algorithmic priors (RFF basis, Ridge sufficient statistics, Rodrigues O(3) + regularized
linear R^{3x3} L-BFGS-B optimization, per-action minimum-loss assignment, split-sample
verification gating) are disclosed HUMAN_SPECIFIED_PRIOR. Never imports world or evaluator.
"""
import copy
from itertools import permutations, product

import numpy as np
from scipy.optimize import minimize

from p18_open_concept_h004.wire import digest

SIGNED_PERMS = np.asarray(
    [np.eye(3)[:, order] * signs for order in permutations(range(3)) for signs in product((-1, 1), repeat=3)],
    dtype=float,
)
ACT_PERMS = np.asarray(list(permutations(range(3))), dtype=int)
PAIR_SENSOR = np.repeat(np.arange(len(SIGNED_PERMS)), len(ACT_PERMS))
PAIR_ACTION = np.tile(np.arange(len(ACT_PERMS)), len(SIGNED_PERMS))
CHAN = (0, 1)


def _skew(w):
    return np.array([
        [0.0, -w[2], w[1]],
        [w[2], 0.0, -w[0]],
        [-w[1], w[0], 0.0],
    ], dtype=float)


def rodrigues_and_jac(w):
    """Return R = exp([w]_x) in SO(3) and exact dR/dw_j for j=0,1,2."""
    w = np.asarray(w, dtype=float)
    theta = float(np.linalg.norm(w))
    K = _skew(w)
    K2 = K @ K
    if theta < 1e-5:
        t2 = theta * theta
        A = 1.0 - t2 / 6.0 + t2 * t2 / 120.0
        B = 0.5 - t2 / 24.0 + t2 * t2 / 720.0
        dA_dt_over_t = -1.0 / 3.0 + t2 / 30.0
        dB_dt_over_t = -1.0 / 12.0 + t2 / 180.0
    else:
        s = np.sin(theta)
        c = np.cos(theta)
        t2 = theta * theta
        A = s / theta
        B = (1.0 - c) / t2
        dA_dt_over_t = (theta * c - s) / (t2 * theta)
        dB_dt_over_t = (theta * s - 2.0 * (1.0 - c)) / (t2 * t2)

    R = np.eye(3) + A * K + B * K2
    E = [
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]),
        np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),
        np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    ]
    dR = []
    for j in range(3):
        Ej = E[j]
        dK2 = Ej @ K + K @ Ej
        dR.append((dA_dt_over_t * w[j]) * K + A * Ej + (dB_dt_over_t * w[j]) * K2 + B * dK2)
    return R, dR


def _haar_bank(seed, count):
    rng = np.random.default_rng(seed)
    mats = []
    for i in range(count):
        z = rng.normal(0.0, 1.0, (3, 3))
        q, r = np.linalg.qr(z)
        d = np.sign(np.diag(r))
        d[d == 0] = 1.0
        q = q * d
        # Half det=+1 (SO(3)), half det=-1 (O-(3))
        det = np.linalg.det(q)
        want_neg = (i % 2 == 1)
        if (det < 0) != want_neg:
            q[:, 2] *= -1.0
        mats.append(q)
    return np.asarray(mats, dtype=float)


class Features:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.weights = rng.normal(0.0, 1.65, (3, 24))
        self.bias = rng.uniform(0.0, 2.0 * np.pi, 24)
        self.scale = float(np.sqrt(2.0 / len(self.bias)))

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        wave = np.cos(x @ self.weights + self.bias) * self.scale
        return np.concatenate((np.ones(x.shape[:-1] + (1,)), 0.66 * x, wave), axis=-1)

    def forward_and_grad_z(self, z):
        z = np.asarray(z, dtype=float)
        theta = z @ self.weights + self.bias
        wave = np.cos(theta) * self.scale
        phi = np.concatenate((np.ones(z.shape[:-1] + (1,)), 0.66 * z, wave), axis=-1)
        return phi, theta

    def export(self):
        return {"weights": self.weights.tolist(), "bias": self.bias.tolist()}


class Ridge:
    def __init__(self, features):
        self.features = features
        d = 4 + len(features.bias)
        self.gram = np.broadcast_to(0.075 * np.eye(d), (2, 3, d, d)).copy()
        self.cross = np.zeros((2, 3, d), dtype=float)
        self.weights = np.zeros_like(self.cross)
        self.counts = np.zeros((2, 3), dtype=int)
        self.solves = 0

    def observe(self, row, channels=CHAN):
        x, a, y = row
        f = self.features(x)
        for c in channels:
            self.gram[c, a] += np.outer(f, f)
            self.cross[c, a] += f * y[c]
            self.weights[c, a] = np.linalg.solve(self.gram[c, a], self.cross[c, a])
            self.counts[c, a] += 1
            self.solves += 1

    def predict(self, x):
        return np.einsum("...d,cad->...ac", self.features(x), self.weights, optimize=True)

    def loss_and_grad_M(self, X, a_arr, Y, M, alpha, channels=CHAN, reg=0.0):
        """Exact analytical MSE + reg*||M||_F^2 and gradient w.r.t. M (3x3)."""
        Z = X @ M
        phi, theta = self.features.forward_and_grad_z(Z)
        n = len(X)
        ch = list(channels)
        p_arr = np.asarray(alpha, dtype=int)[a_arr]  # physical action per sample
        # W_sel: (n, len(ch), d)
        W_sel = self.weights[np.ix_(ch, p_arr)].transpose(1, 0, 2)
        pred = np.einsum("nd,ncd->nc", phi, W_sel)
        res = pred - Y[:, ch]
        denom = float(n * len(ch))
        loss = float(np.sum(res * res) / denom) + float(reg * np.sum(M * M))

        g_pred = (2.0 / denom) * res  # (n, len(ch))
        g_phi = np.einsum("nc,ncd->nd", g_pred, W_sel)  # (n, 4+K)
        g_lin = g_phi[:, 1:4]
        g_wave = g_phi[:, 4:]
        g_Z = 0.66 * g_lin - (self.features.scale * g_wave * np.sin(theta)) @ self.features.weights.T
        g_M = X.T @ g_Z + 2.0 * reg * M
        return loss, g_M

    def export(self):
        return {k: getattr(self, k).tolist() for k in ("gram", "cross", "weights", "counts")}


class FiniteTransferMap:
    """H005 baseline finite mapper (48 signed sensor perms x 6 action perms = 288 candidates)."""
    def __init__(self, sources):
        self.sources = sources
        self.candidates = np.zeros((0, len(sources) * len(PAIR_SENSOR), 2))
        self.prob = np.full(len(sources) * len(PAIR_SENSOR), 1.0 / (len(sources) * len(PAIR_SENSOR)))
        self.work_terms = 0
        self.rows = []
        self.fit_mse = np.array([np.inf, np.inf])
        self.verify_mse = np.array([np.inf, np.inf])
        self.model_family = "FINITE_288"
        self.action_entropies = [float(np.log(3.0))] * 3
        self.action_verify_mse = [float("inf")] * 3
        self.prequential_sq = [[], []]

    def all(self, x):
        xs = np.asarray(x, dtype=float)
        mapped = np.einsum("ni,sij->snj", xs, SIGNED_PERMS)
        result = []
        for m in self.sources:
            predicted = m.predict(mapped)
            self.work_terms += len(xs) * len(SIGNED_PERMS) * 6 * m.weights.shape[-1]
            result.append(
                predicted[
                    PAIR_SENSOR[:, None, None],
                    np.arange(len(xs))[None, :, None],
                    ACT_PERMS[PAIR_ACTION, None, :],
                    :,
                ]
            )
        return np.concatenate(result, axis=0)

    def add(self, row):
        x, a, y = row
        if len(self.rows) > 0:
            mu, _ = self.prediction([x])
            sq = (mu[0, a] - np.asarray(y)) ** 2
            for c in CHAN:
                self.prequential_sq[c].append(float(sq[c]))
        self.rows.append(row)
        preds = self.all([x])[:, 0, a, :]
        self.candidates = np.concatenate((self.candidates, (preds - np.asarray(y))[None, :, :] ** 2))

    def fit(self, channels=CHAN, bounds=None):
        if not len(self.candidates) or not channels:
            return
        n = len(self.candidates)
        ch = list(channels)
        # Split fit/verify for fair comparison & selection-bias audit
        if n >= 6:
            val_idx = np.arange(2, n, 3)
            fit_idx = np.asarray([i for i in range(n) if i % 3 != 2])
            energy_fit = self.candidates[fit_idx][:, :, ch].sum(axis=(0, 2))
            best_fit = int(np.argmin(energy_fit))
            self.fit_mse = self.candidates[fit_idx, best_fit, :].mean(axis=0)
            self.verify_mse = self.candidates[val_idx, best_fit, :].mean(axis=0)
        else:
            energy_all = self.candidates[:, :, ch].sum(axis=(0, 2))
            best_all = int(np.argmin(energy_all))
            self.fit_mse = self.candidates[:, best_all, :].mean(axis=0)
            self.verify_mse = self.fit_mse.copy()

        energy = self.candidates[:, :, ch].sum(axis=(0, 2))
        likelihood = np.exp(-(energy - energy.min()) / 0.105)
        self.prob = likelihood / likelihood.sum()

    def prediction(self, x):
        arr = self.all(x)
        mu = np.einsum("m,mnac->nac", self.prob, arr)
        var = np.einsum("m,mnac->nac", self.prob, (arr - mu) ** 2)
        return mu, var

    def likely_channel_mse(self):
        return self.verify_mse.copy()

    def export(self):
        i = int(self.prob.argmax())
        k = i % len(PAIR_SENSOR)
        return {
            "kind": "FINITE_288",
            "sensor": SIGNED_PERMS[PAIR_SENSOR[k]].tolist(),
            "actions": ACT_PERMS[PAIR_ACTION[k]].tolist(),
            "source_index": i // len(PAIR_SENSOR),
            "confidence": float(self.prob[i]),
            "fit_mse": [float(v) if np.isfinite(v) else None for v in self.fit_mse],
            "verify_mse": [float(v) if np.isfinite(v) else None for v in self.verify_mse],
            "selection_bias_gap": [
                float(self.verify_mse[c] - self.fit_mse[c])
                if np.isfinite(self.verify_mse[c]) and np.isfinite(self.fit_mse[c]) else None
                for c in CHAN
            ],
            "action_entropies": [float(e) for e in self.action_entropies],
        }


class OpenTransferMap:
    """Open continuous O(3) + split-verified linear R^{3x3} + non-bijective action correspondence.

    Uses multi-start Haar covers on O(3), analytical-gradient L-BFGS-B via Rodrigues coordinates,
    closed-form per-action optimal assignment in {0,1,2}^3 (supporting aliasing), and strict
    fit/verify sample splitting to audit selection bias and gate routing.
    """
    def __init__(self, sources, seed, bounds):
        self.sources = sources
        self.bounds = bounds
        self.n_starts = int(bounds.get("multi_start_o3", 48))
        self.top_k = int(bounds.get("refine_top_k", 6))
        self.maxiter = int(bounds.get("lbfgs_maxiter", 35))
        self.lin_reg = float(bounds.get("linear_reg", 0.015))
        self.lin_margin = float(bounds.get("linear_upgrade_margin", 0.012))
        self.init_bank = _haar_bank(seed + 31337, self.n_starts)
        self.rows = []
        self.work_terms = 0

        # Active hypothesis ensemble: list of dicts {source_idx, M, alpha, weight, family}
        self.hypotheses = [
            {
                "source_idx": s_idx,
                "M": self.init_bank[k].copy(),
                "alpha": [0, 1, 2],
                "weight": 1.0 / (len(sources) * min(12, self.n_starts)),
                "family": "O3_PRIOR",
            }
            for s_idx in range(len(sources))
            for k in range(min(12, self.n_starts))
        ]
        self.best_M = self.init_bank[0].copy()
        self.best_alpha = [0, 1, 2]
        self.best_source_idx = 0
        self.model_family = "O3_PRIOR"
        self.fit_mse = np.array([np.inf, np.inf])
        self.verify_mse = np.array([np.inf, np.inf])
        self.o3_verify_mse = np.array([np.inf, np.inf])
        self.linear_verify_mse = np.array([np.inf, np.inf])
        self.action_entropies = [float(np.log(3.0))] * 3
        self.action_verify_mse = [float("inf")] * 3
        self.action_margins = [0.0, 0.0, 0.0]
        self.confidence = 0.0
        self.prequential_sq = [[], []]

    def _split_indices(self, n):
        # Deterministic 2/3 fit, 1/3 untouched verify split
        val_idx = np.asarray([i for i in range(n) if i % 3 == 2], dtype=int)
        fit_idx = np.asarray([i for i in range(n) if i % 3 != 2], dtype=int)
        return fit_idx, val_idx

    def _best_alpha_and_loss(self, src, X, a_arr, Y, M, channels):
        """Exact closed-form per-local-action optimal physical action in {0,1,2}^3."""
        Z = X @ M
        pred = src.predict(Z)  # (N, 3_phys, 2)
        self.work_terms += len(X) * 6 * src.weights.shape[-1]
        ch = list(channels)
        sq = (pred[:, :, ch] - Y[:, None, ch]) ** 2  # (N, 3_phys, len(ch))
        per_sample_phys = sq.sum(axis=2)  # (N, 3_phys)
        alpha = []
        total_err = 0.0
        entropies = []
        margins = []
        for a in range(3):
            mask = (a_arr == a)
            if not np.any(mask):
                alpha.append(a)
                entropies.append(float(np.log(3.0)))
                margins.append(0.0)
            else:
                e_p = per_sample_phys[mask].sum(axis=0)  # (3,)
                p_star = int(np.argmin(e_p))
                alpha.append(p_star)
                total_err += float(e_p[p_star])
                sorted_e = np.sort(e_p)
                margins.append(float((sorted_e[1] - sorted_e[0]) / max(1, int(mask.sum()))))
                # Soft action posterior entropy
                logits = -(e_p - e_p.min()) / max(0.08, 0.05 * int(mask.sum()))
                probs = np.exp(logits - np.max(logits))
                probs /= probs.sum()
                ent = float(-np.sum(probs * np.log(np.maximum(probs, 1e-12))))
                entropies.append(ent)
        mse = total_err / max(1.0, float(len(X) * len(ch)))
        return alpha, mse, entropies, margins

    def _channel_mse(self, src, X, a_arr, Y, M, alpha):
        if len(X) == 0:
            return np.array([np.inf, np.inf]), [float("inf")] * 3
        Z = X @ M
        pred = src.predict(Z)  # (N, 3, 2)
        p_arr = np.asarray(alpha, dtype=int)[a_arr]
        chosen = pred[np.arange(len(X)), p_arr, :]
        sq = (chosen - Y) ** 2
        ch_mse = sq.mean(axis=0)
        act_mse = []
        for a in range(3):
            mask = (a_arr == a)
            act_mse.append(float(sq[mask].mean()) if np.any(mask) else float("inf"))
        return ch_mse, act_mse

    def _refine_o3(self, src, X, a_arr, Y, M0, channels):
        M_curr = M0.copy()
        alpha, best_loss, _, _ = self._best_alpha_and_loss(src, X, a_arr, Y, M_curr, channels)
        for _ in range(2):
            def obj(w):
                R, dR = rodrigues_and_jac(w)
                M = M_curr @ R
                loss, g_M = src.loss_and_grad_M(X, a_arr, Y, M, alpha, channels=channels, reg=0.0)
                self.work_terms += len(X) * 6 * src.weights.shape[-1]
                g_R = M_curr.T @ g_M
                g_w = np.array([float(np.sum(g_R * dR[j])) for j in range(3)], dtype=float)
                return loss, g_w

            res = minimize(
                obj,
                np.zeros(3, dtype=float),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": self.maxiter, "ftol": 1e-7},
            )
            R_opt, _ = rodrigues_and_jac(res.x)
            M_curr = M_curr @ R_opt
            # Re-orthogonalize via SVD for machine precision
            u, _, vt = np.linalg.svd(M_curr)
            M_curr = u @ vt
            new_alpha, new_loss, _, _ = self._best_alpha_and_loss(src, X, a_arr, Y, M_curr, channels)
            alpha = new_alpha
            best_loss = new_loss
            if res.nit <= 1:
                break
        return M_curr, alpha, best_loss

    def _refine_linear(self, src, X, a_arr, Y, M0, channels):
        M_curr = M0.copy()
        alpha, _, _, _ = self._best_alpha_and_loss(src, X, a_arr, Y, M_curr, channels)
        for _ in range(2):
            def obj(flat):
                M = flat.reshape(3, 3)
                loss, g_M = src.loss_and_grad_M(X, a_arr, Y, M, alpha, channels=channels, reg=self.lin_reg)
                self.work_terms += len(X) * 6 * src.weights.shape[-1]
                return loss, g_M.ravel()

            res = minimize(
                obj,
                M_curr.ravel(),
                method="L-BFGS-B",
                jac=True,
                bounds=[(-2.2, 2.2)] * 9,
                options={"maxiter": self.maxiter + 10, "ftol": 1e-7},
            )
            M_curr = res.x.reshape(3, 3)
            new_alpha, new_loss, _, _ = self._best_alpha_and_loss(src, X, a_arr, Y, M_curr, channels)
            alpha = new_alpha
            best_loss = new_loss
        return M_curr, alpha, best_loss

    def _screen_starts(self, src, X, a_arr, Y, channels):
        """Vectorized coarse evaluation of all O(3) Haar starts."""
        mapped = np.einsum("ni,sij->snj", X, self.init_bank)  # (S, N, 3)
        pred = src.predict(mapped)  # (S, N, 3_phys, 2)
        self.work_terms += len(X) * len(self.init_bank) * 6 * src.weights.shape[-1]
        ch = list(channels)
        sq = (pred[:, :, :, ch] - Y[None, :, None, ch]) ** 2  # (S, N, 3_phys, len(ch))
        per_sample = sq.sum(axis=3)  # (S, N, 3_phys)
        scores = np.zeros(len(self.init_bank), dtype=float)
        for a in range(3):
            mask = (a_arr == a)
            if np.any(mask):
                scores += per_sample[:, mask, :].sum(axis=1).min(axis=1)
        return scores / max(1.0, float(len(X) * len(ch)))

    def add(self, row):
        x, a, y = row
        if len(self.rows) > 0:
            mu, _ = self.prediction([x])
            sq = (mu[0, a] - np.asarray(y)) ** 2
            for c in CHAN:
                self.prequential_sq[c].append(float(sq[c]))
        self.rows.append(row)

    def fit(self, channels=CHAN, bounds=None):
        n = len(self.rows)
        if n == 0 or not channels:
            return
        ch = list(channels)
        X_all = np.asarray([r[0] for r in self.rows], dtype=float)
        a_all = np.asarray([r[1] for r in self.rows], dtype=int)
        Y_all = np.asarray([r[2] for r in self.rows], dtype=float)

        min_split = int(self.bounds.get("min_split_samples", 6))
        if n >= min_split:
            fit_idx, val_idx = self._split_indices(n)
            X_fit, a_fit, Y_fit = X_all[fit_idx], a_all[fit_idx], Y_all[fit_idx]
            X_val, a_val, Y_val = X_all[val_idx], a_all[val_idx], Y_all[val_idx]
        else:
            X_fit, a_fit, Y_fit = X_all, a_all, Y_all
            X_val, a_val, Y_val = X_all, a_all, Y_all

        o3_candidates = []
        for s_idx, src in enumerate(self.sources):
            coarse = self._screen_starts(src, X_fit, a_fit, Y_fit, ch)
            order = np.argsort(coarse)
            # Pick spatially diverse basins across O(3) so optimization does not collapse onto one basin
            starts = []
            if self.model_family == "O3" and s_idx == self.best_source_idx:
                starts.append(self.best_M.copy())
            for k in order:
                cand_m = self.init_bank[k]
                if all(np.linalg.norm(cand_m - prev_m) >= 0.55 for prev_m in starts):
                    starts.append(cand_m)
                if len(starts) >= self.top_k:
                    break
            for M_start in starts:
                M_opt, alpha_opt, fit_loss = self._refine_o3(src, X_fit, a_fit, Y_fit, M_start, ch)
                val_ch, act_val = self._channel_mse(src, X_val, a_val, Y_val, M_opt, alpha_opt)
                fit_ch, _ = self._channel_mse(src, X_fit, a_fit, Y_fit, M_opt, alpha_opt)
                o3_candidates.append({
                    "source_idx": s_idx,
                    "M": M_opt,
                    "alpha": alpha_opt,
                    "family": "O3",
                    "fit_ch": fit_ch,
                    "val_ch": val_ch,
                    "val_score": float(np.mean(val_ch[ch])),
                    "fit_score": float(np.mean(fit_ch[ch])),
                    "act_val": act_val,
                })

        # Deduplicate close basins in O(3)
        o3_candidates.sort(key=lambda d: d["val_score"])
        best_o3 = o3_candidates[0]
        self.o3_verify_mse = best_o3["val_ch"].copy()

        # Also fit regularized linear R^{3x3} candidates (needed for recoverable partial obs W1c_rec)
        lin_candidates = []
        if n >= min_split:
            for cand in o3_candidates[:2]:
                src = self.sources[cand["source_idx"]]
                M_lin, alpha_lin, _ = self._refine_linear(src, X_fit, a_fit, Y_fit, cand["M"], ch)
                val_ch, act_val = self._channel_mse(src, X_val, a_val, Y_val, M_lin, alpha_lin)
                fit_ch, _ = self._channel_mse(src, X_fit, a_fit, Y_fit, M_lin, alpha_lin)
                lin_candidates.append({
                    "source_idx": cand["source_idx"],
                    "M": M_lin,
                    "alpha": alpha_lin,
                    "family": "LINEAR",
                    "fit_ch": fit_ch,
                    "val_ch": val_ch,
                    "val_score": float(np.mean(val_ch[ch])),
                    "fit_score": float(np.mean(fit_ch[ch])),
                    "act_val": act_val,
                })
            # Also try a direct linear start from zero-padded/scaled identity in case O(3) basin was suboptimal
            src0 = self.sources[best_o3["source_idx"]]
            M_lin0, alpha_lin0, _ = self._refine_linear(src0, X_fit, a_fit, Y_fit, np.eye(3) * 0.7, ch)
            val_ch0, act_val0 = self._channel_mse(src0, X_val, a_val, Y_val, M_lin0, alpha_lin0)
            fit_ch0, _ = self._channel_mse(src0, X_fit, a_fit, Y_fit, M_lin0, alpha_lin0)
            lin_candidates.append({
                "source_idx": best_o3["source_idx"],
                "M": M_lin0,
                "alpha": alpha_lin0,
                "family": "LINEAR",
                "fit_ch": fit_ch0,
                "val_ch": val_ch0,
                "val_score": float(np.mean(val_ch0[ch])),
                "fit_score": float(np.mean(fit_ch0[ch])),
                "act_val": act_val0,
            })
            lin_candidates.sort(key=lambda d: d["val_score"])
            best_lin = lin_candidates[0]
            self.linear_verify_mse = best_lin["val_ch"].copy()
        else:
            best_lin = None
            self.linear_verify_mse = np.array([np.inf, np.inf])

        # Strict split-sample model selection: upgrade to LINEAR only if untouched verify MSE drops by >= margin
        if best_lin is not None and (best_lin["val_score"] + self.lin_margin < best_o3["val_score"]):
            chosen_pool = lin_candidates
            winner = best_lin
        else:
            chosen_pool = o3_candidates
            winner = best_o3

        # Record honest fit vs verify diagnostics BEFORE any full-data polish
        self.fit_mse = winner["fit_ch"].copy()
        self.verify_mse = winner["val_ch"].copy()
        self.model_family = winner["family"]
        self.action_verify_mse = list(winner["act_val"])

        # Compute action posterior entropies on untouched validation set (identifiability diagnostic)
        _, _, ent_val, marg_val = self._best_alpha_and_loss(
            self.sources[winner["source_idx"]], X_val, a_val, Y_val, winner["M"], ch
        )
        self.action_entropies = ent_val
        self.action_margins = marg_val

        # Polish top distinct basins on all C rows for deployment (keeping honest split verify_mse unchanged!)
        polished = []
        seen = []
        for cand in chosen_pool:
            is_dup = any(
                cand["source_idx"] == s["source_idx"]
                and cand["alpha"] == s["alpha"]
                and np.linalg.norm(cand["M"] - s["M"]) < 0.15
                for s in seen
            )
            if is_dup and len(polished) >= 1:
                continue
            seen.append(cand)
            src = self.sources[cand["source_idx"]]
            if n >= min_split:
                if cand["family"] == "LINEAR":
                    M_p, a_p, _ = self._refine_linear(src, X_all, a_all, Y_all, cand["M"], ch)
                else:
                    M_p, a_p, _ = self._refine_o3(src, X_all, a_all, Y_all, cand["M"], ch)
            else:
                M_p, a_p = cand["M"].copy(), list(cand["alpha"])
            # Weight ensemble by UNTOUCHED validation energy (temperature scaled to val size)
            val_energy = cand["val_score"] * max(1, len(X_val)) * len(ch)
            polished.append({
                "source_idx": cand["source_idx"],
                "M": M_p,
                "alpha": a_p,
                "family": cand["family"],
                "val_energy": val_energy,
            })
            if len(polished) >= 4:
                break

        energies = np.asarray([h["val_energy"] for h in polished], dtype=float)
        logits = -(energies - energies.min()) / 0.12
        weights = np.exp(logits - np.max(logits))
        weights /= weights.sum()
        for h, w in zip(polished, weights):
            h["weight"] = float(w)

        self.hypotheses = polished
        self.best_M = polished[0]["M"].copy()
        self.best_alpha = list(polished[0]["alpha"])
        self.best_source_idx = int(polished[0]["source_idx"])
        self.confidence = float(weights[0])

    def prediction(self, x):
        xs = np.asarray(x, dtype=float)
        preds = []
        ws = []
        for h in self.hypotheses:
            src = self.sources[h["source_idx"]]
            z = xs @ h["M"]
            p = src.predict(z)  # (N, 3_phys, 2)
            self.work_terms += len(xs) * 6 * src.weights.shape[-1]
            mapped_p = p[:, h["alpha"], :]  # (N, 3_local, 2)
            preds.append(mapped_p)
            ws.append(h["weight"])
        arr = np.asarray(preds, dtype=float)
        w = np.asarray(ws, dtype=float)
        mu = np.einsum("m,mnac->nac", w, arr)
        var = np.einsum("m,mnac->nac", w, (arr - mu) ** 2)
        return mu, var

    def likely_channel_mse(self):
        return self.verify_mse.copy()

    def export(self):
        return {
            "kind": self.model_family,
            "sensor": self.best_M.tolist(),
            "actions": list(self.best_alpha),
            "source_index": self.best_source_idx,
            "confidence": float(self.confidence),
            "fit_mse": [float(v) if np.isfinite(v) else None for v in self.fit_mse],
            "verify_mse": [float(v) if np.isfinite(v) else None for v in self.verify_mse],
            "o3_verify_mse": [float(v) if np.isfinite(v) else None for v in self.o3_verify_mse],
            "linear_verify_mse": [float(v) if np.isfinite(v) else None for v in self.linear_verify_mse],
            "selection_bias_gap": [
                float(self.verify_mse[c] - self.fit_mse[c])
                if np.isfinite(self.verify_mse[c]) and np.isfinite(self.fit_mse[c]) else None
                for c in CHAN
            ],
            "action_entropies": [float(e) for e in self.action_entropies],
            "action_margins": [float(m) for m in self.action_margins],
            "action_verify_mse": [float(v) if np.isfinite(v) else None for v in self.action_verify_mse],
            "is_bijective_action": len(set(self.best_alpha)) == 3,
            "n_hypotheses": len(self.hypotheses),
        }


class Core:
    def __init__(self, seed, identity, bounds):
        self.seed = seed
        self.features = Features(seed)
        self.models = {}
        self.rows = {}
        self.identity = identity
        self.token = id(self)
        self.bounds = bounds
        self.capsule = None
        self.unrelated_archive = None  # For Section 7 unrelated-item removal test
        self.events = []
        self.treatment = None
        self.mapper = None
        self.quarantine = set()
        self.residuals = {c: [] for c in CHAN}
        self.since = {c: 0 for c in CHAN}
        self.abstentions = 0

    def enter_source(self, phase):
        self.models[phase] = Ridge(self.features)
        self.rows[phase] = []

    def learn_source(self, phase, sample):
        self.rows[phase].append(sample)
        self.models[phase].observe(sample)

    def integrate(self, validation_count, use_open_bridge=True):
        """Integrate A and B knowledge into a shared source capsule, preserving original A and B."""
        if use_open_bridge:
            bridge = OpenTransferMap([self.models["A"]], self.seed + 505, self.bounds)
        else:
            bridge = FiniteTransferMap([self.models["A"]])
        for row in self.rows["B"][:-validation_count]:
            bridge.add(row)
        bridge.fit()
        x = [r[0] for r in self.rows["B"][-validation_count:]]
        a = [r[1] for r in self.rows["B"][-validation_count:]]
        y = np.asarray([r[2] for r in self.rows["B"][-validation_count:]])
        mapped = bridge.prediction(x)[0][np.arange(len(a)), a]
        losses = np.mean((mapped - y) ** 2, axis=0)
        lawful = [c for c in CHAN if losses[c] <= self.bounds["scope_verify_mse"] + 0.03]
        ref = bridge.export()
        self.capsule = copy.deepcopy(self.models["A"])
        M_b = np.asarray(ref["sensor"], dtype=float)
        act_b = ref["actions"]
        for xb, ab, yb in self.rows["B"]:
            mapped_x = np.asarray(xb, dtype=float) @ M_b
            self.capsule.observe([mapped_x.tolist(), int(act_b[ab]), yb], lawful)
        self.bridge = {"map": ref, "validation_mse": losses.tolist(), "pooled_channels": lawful}
        for c in CHAN:
            self.events.append({
                "stage": "B",
                "event": "PUBLISH" if c in lawful else "RETAIN_A_ONLY",
                "knowledge": f"source:{c}",
                "dependencies": [f"A:{c}"] + ([f"B:{c}"] if c in lawful else []),
                "validation_mse": float(losses[c]),
                "status": "AVAILABLE",
            })

    def start_target(self, treatment):
        self.treatment = treatment
        self.models["C"] = Ridge(self.features)
        self.rows["C"] = []
        self.quarantine = set()
        self.residuals = {c: [] for c in CHAN}
        self.since = {c: 0 for c in CHAN}
        self.abstentions = 0
        self.source_refs = []
        if self.capsule is not None:
            if treatment == "NONINTEGRATING":
                self.source_refs = [self.models["A"], self.models["B"]]
            else:
                self.source_refs = [self.capsule]

        if not self.source_refs or treatment in ("LEARNED_MAP_BLOCK", "SCRATCH_C"):
            self.mapper = None
        elif treatment == "OLD_FINITE_MAP":
            self.mapper = FiniteTransferMap(self.source_refs)
        else:
            self.mapper = OpenTransferMap(self.source_refs, self.seed + 707, self.bounds)

    def routing(self):
        if self.mapper is None:
            return np.array([False, False])
        if self.treatment == "FORCE_INTEGRATE":
            return np.array([True, True])
        n = len(self.rows["C"])
        if n < self.bounds.get("min_split_samples", 6):
            # Do not falsely certify open transfer before split-sample verification exists
            return np.array([False, False])
        available = np.asarray([c not in self.quarantine for c in CHAN], dtype=bool)
        evidence = self.mapper.likely_channel_mse()
        admitted = available & (evidence <= self.bounds["scope_verify_mse"])
        return admitted

    def routing_status(self):
        """Returns APPROVED / ABSTAIN_UNCERTAIN / REJECTED_MISMATCH / QUARANTINED per channel."""
        if self.mapper is None:
            return ["NO_SOURCE", "NO_SOURCE"]
        n = len(self.rows["C"])
        ev = self.mapper.likely_channel_mse()
        statuses = []
        for c in CHAN:
            if c in self.quarantine:
                statuses.append("QUARANTINED_HOLD")
            elif n < self.bounds.get("min_split_samples", 6):
                statuses.append("ABSTAIN_WARMUP")
            elif ev[c] <= self.bounds["scope_verify_mse"]:
                statuses.append("APPROVED")
            else:
                statuses.append("REJECTED_UNVERIFIED")
        return statuses

    def alternatives(self, x):
        local = self.models["C"].predict(x)
        if self.mapper is None:
            return local, np.zeros_like(local), np.zeros_like(local)
        source, var = self.mapper.prediction(x)
        return local, source, var

    def predict(self, x, blocked=(), override_source=None, override_map=None, force_mask=None):
        """Predict responses, supporting strict counterfactual interventions (Section 7)."""
        local = self.models["C"].predict(x)
        if override_source is not None or override_map is not None:
            if self.mapper is None:
                return local
            src = override_source if override_source is not None else self.sources_for_best()
            M, alpha = override_map if override_map is not None else (self.mapper.best_M, self.mapper.best_alpha)
            xs = np.asarray(x, dtype=float)
            p = src.predict(xs @ M)[:, alpha, :]
            source = p
        else:
            _, source, _ = self.alternatives(x)
        return self.combine(local, source, blocked=blocked, force_mask=force_mask)

    def sources_for_best(self):
        if isinstance(self.mapper, OpenTransferMap):
            return self.mapper.sources[self.mapper.best_source_idx]
        if isinstance(self.mapper, FiniteTransferMap):
            idx = int(self.mapper.prob.argmax()) // len(PAIR_SENSOR)
            return self.mapper.sources[idx]
        return self.capsule

    def combine(self, local, source, blocked=(), force_mask=None):
        mask = self.routing().copy() if force_mask is None else np.asarray(force_mask, dtype=bool).copy()
        if blocked:
            mask[list(blocked)] = False
        n = len(self.rows["C"])
        blend = max(0.66, 1.0 - n * 0.013)
        return local + blend * mask * (source - local)

    def question(self, xs, rng, guided):
        local, source, var = self.alternatives(xs)
        if guided and self.mapper is not None:
            active = np.asarray([c not in self.quarantine for c in CHAN], dtype=float)
            if len(self.rows["C"]) < 6:
                # Ensure all 3 local actions are explored early for identifiability
                counts = self.models["C"].counts.mean(axis=0)
                under = np.where(counts == counts.min())[0]
                a = int(rng.choice(under))
                # Pick state maximizing variance across current O(3) hypotheses for that action
                sc = (var[:, a, :] * active).mean(axis=1)
                if np.allclose(sc, sc[0]):
                    i = int(rng.integers(len(xs)))
                else:
                    i = int(np.argmax(sc))
                scores = (var * active).mean(axis=2)
                return [i, a], local, source, var, scores
            scores = (var * active + 0.08 * ((source - local) ** 2) * active).mean(axis=2)
            # Also lightly boost under-sampled actions so action aliasing/identity stays identifiable
            counts = self.models["C"].counts.mean(axis=0)
            scores = scores + 0.008 / (1.0 + counts)[None, :]
            if not active.any():
                scores = np.broadcast_to(1.0 / (1.0 + counts), (len(xs), 3))
            i, a = np.unravel_index(int(np.argmax(scores)), scores.shape)
        else:
            scores = np.zeros((len(xs), 3))
            i, a = int(rng.integers(len(xs))), int(rng.integers(3))
        return [int(i), int(a)], local, source, var, scores

    def learn_target(self, row, committed_source, enable_shift_monitor=False):
        n = len(self.rows["C"])
        mask_before = self.routing()
        self.rows["C"].append(row)
        self.models["C"].observe(row)
        if self.mapper is None:
            return
        newly_held = []
        min_mon = int(self.bounds.get("w4_min_monitor_step", 3)) if enable_shift_monitor else 10
        if enable_shift_monitor and n >= min_mon and self.treatment != "FORCE_INTEGRATE":
            for c in CHAN:
                residual = float(abs(committed_source[c] - row[2][c]))
                history = self.residuals[c]
                if (mask_before[c] or (history and history[-1][1])) and c not in self.quarantine:
                    history.append([n, residual >= self.bounds["challenge_residual"], residual])
                    streak = int(self.bounds.get("challenge_streak", 2))
                    if len(history) >= streak and all(v[1] for v in history[-streak:]):
                        self.quarantine.add(c)
                        self.since[c] = history[-streak][0]
                        newly_held.append(c)
                        self.events.append({
                            "stage": "C",
                            "event": "HOLD",
                            "scope": f"C:{c}",
                            "step": n,
                            "witnesses": history[-streak:],
                            "affected_dependency": f"source:{c}",
                            "retained_sources": ["A", "B"],
                        })
        for c in newly_held:
            clean = Ridge(self.features)
            for obs in self.rows["C"][self.since[c]:]:
                clean.observe(obs, (c,))
            model = self.models["C"]
            for key in ("weights", "gram", "cross", "counts"):
                getattr(model, key)[c] = getattr(clean, key)[c]
            model.solves += clean.solves

        self.mapper.add(row)
        # Fit mapper on non-quarantined channels at key adaptation milestones (and every 2 steps >= 6)
        active_ch = [c for c in CHAN if c not in self.quarantine]
        nc = len(self.rows["C"])
        if active_ch and (nc in (3, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24) or enable_shift_monitor):
            self.mapper.fit(active_ch)

        mask_after = self.routing()
        if not mask_after.any() and len(self.rows["C"]) >= self.bounds.get("min_split_samples", 6):
            self.abstentions += 1
        for c in CHAN:
            if mask_before[c] != mask_after[c]:
                self.events.append({
                    "stage": "C",
                    "event": "ROUTE_ADMIT" if mask_after[c] else "ROUTE_FALLBACK",
                    "scope": f"C:{c}",
                    "step": n,
                    "source": f"source:{c}",
                    "verify_mse": float(self.mapper.likely_channel_mse()[c]),
                })

    def export_capsule_snapshot(self):
        """Export sealed Core A/B capsule + C local model for evaluator-only oracle diagnostics."""
        return {
            "features": self.features.export(),
            "capsule": self.capsule.export() if self.capsule is not None else None,
            "local_C": self.models["C"].export() if "C" in self.models else None,
            "n_C": len(self.rows.get("C", [])),
            "learned_map": self.mapper.export() if self.mapper is not None else None,
            "routing": self.routing().tolist() if "C" in self.rows else [False, False],
            "bounds": self.bounds,
        }

    def export(self):
        return {
            "id": self.identity,
            "runtime_token": self.token,
            "features": self.features.export(),
            "models": {k: v.export() for k, v in self.models.items()},
            "experience_sha256": {k: digest(v) for k, v in self.rows.items()},
            "source_capsule": self.capsule.export() if self.capsule is not None else None,
            "bridge": getattr(self, "bridge", None),
            "map": self.mapper.export() if getattr(self, "mapper", None) else None,
            "routing": self.routing().tolist() if "C" in self.rows else None,
            "routing_status": self.routing_status() if "C" in self.rows else None,
            "held": sorted(getattr(self, "quarantine", [])),
            "abstentions": self.abstentions,
            "witness_history": getattr(self, "residuals", {}),
            "events": self.events,
        }
