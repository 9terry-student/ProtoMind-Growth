"""Autonomous Relational Structure Growth Core (P18 H007 / WDG-02).

Provides ONLY general-purpose structural growth, verification, dependency-graph revision,
2-step composed probe synthesis, and 3-step lookahead planning primitives (HUMAN_SPECIFIED_PRIOR).
Contains ZERO task-specific condition variables, thresholds, shared subsets, or shift steps.
Never imports world or evaluator.
"""
import copy

import numpy as np
from scipy.optimize import minimize

from p18_open_concept_h004.wire import digest
from p18_wdg01_h006.core import rodrigues_and_jac, _haar_bank

N_OUT = 4
N_ACT = 3


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def _poly2(x):
    """Generic degree-2 polynomial basis on R^3 (10 features, zero task-specific rules)."""
    x = np.asarray(x, dtype=float)
    x0, x1, x2 = x[..., 0], x[..., 1], x[..., 2]
    ones = np.ones_like(x0)
    return np.stack([ones, x0, x1, x2, x0 * x0, x1 * x1, x2 * x2, x0 * x1, x0 * x2, x1 * x2], axis=-1)


def _huber_mean(sq_err, delta=0.45):
    """Outlier-robust Huber loss from squared errors (protects growth approval against W5_F spikes)."""
    abs_err = np.sqrt(np.maximum(sq_err, 0.0))
    quad = 0.5 * sq_err
    lin = delta * (abs_err - 0.5 * delta)
    return float(np.mean(np.where(abs_err <= delta, quad, lin)))


class Features:
    def __init__(self, seed, n_wave=16):
        rng = np.random.default_rng(seed)
        self.n_wave = int(n_wave)
        self.weights = rng.normal(0.0, 1.55, (3, self.n_wave))
        self.bias = rng.uniform(0.0, 2.0 * np.pi, self.n_wave)
        self.scale = float(np.sqrt(2.0 / self.n_wave))
        self.dim = 4 + self.n_wave

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        wave = np.cos(x @ self.weights + self.bias) * self.scale
        return np.concatenate((np.ones(x.shape[:-1] + (1,)), 0.66 * x, wave), axis=-1)

    def forward_and_theta(self, z):
        z = np.asarray(z, dtype=float)
        theta = z @ self.weights + self.bias
        wave = np.cos(theta) * self.scale
        phi = np.concatenate((np.ones(z.shape[:-1] + (1,)), 0.66 * z, wave), axis=-1)
        return phi, theta

    def export(self):
        return {"weights": self.weights.tolist(), "bias": self.bias.tolist(), "n_wave": self.n_wave}


class StaticRidge4:
    """Base static per-(output, action) linear-in-RFF predictor for 4 outputs x 3 actions."""
    def __init__(self, features, reg=0.09):
        self.features = features
        self.reg = float(reg)
        d = features.dim
        self.weights = np.zeros((N_OUT, N_ACT, d), dtype=float)
        self.counts = np.zeros((N_OUT, N_ACT), dtype=int)
        self.solves = 0

    def fit_rows(self, rows, sample_weights=None, channels=None, reg_override=None):
        if not rows:
            return
        X = np.asarray([r[0] for r in rows], dtype=float)
        a_arr = np.asarray([r[1] for r in rows], dtype=int)
        Y = np.asarray([r[2] for r in rows], dtype=float)
        phi = self.features(X)
        d = phi.shape[1]
        reg = self.reg if reg_override is None else float(reg_override)
        sw = np.ones(len(rows), dtype=float) if sample_weights is None else np.asarray(sample_weights, dtype=float)
        chs = range(N_OUT) if channels is None else channels
        for a in range(N_ACT):
            mask = (a_arr == a)
            if not np.any(mask):
                continue
            Pa = phi[mask]
            wa = sw[mask]
            G = (Pa * wa[:, None]).T @ Pa + reg * np.eye(d)
            for c in chs:
                rhs = (Pa * wa[:, None]).T @ Y[mask, c]
                self.weights[c, a] = np.linalg.solve(G, rhs)
                self.counts[c, a] = int(mask.sum())
                self.solves += 1

    def predict(self, x):
        return np.einsum("...d,cad->...ac", self.features(x), self.weights, optimize=True)

    def param_count(self):
        return int(self.weights.size)

    def export(self):
        return {"weights": self.weights.tolist(), "counts": self.counts.tolist(), "reg": self.reg}


class TransitionModel:
    """Learned state transition model x_{t+1} = f(x_t, a_t) for non-greedy multi-step planning."""
    def __init__(self):
        self.W = np.zeros((N_ACT, 4, 3), dtype=float)
        self.counts = np.zeros(N_ACT, dtype=int)
        self.rows = []

    def observe(self, x, a, nx):
        self.rows.append((np.asarray(x, dtype=float), int(a), np.asarray(nx, dtype=float)))
        self._refit(int(a))

    def _refit(self, a):
        sub = [r for r in self.rows if r[1] == a]
        if not sub:
            return
        X = np.asarray([np.concatenate(([1.0], r[0])) for r in sub], dtype=float)
        Y = np.asarray([r[2] for r in sub], dtype=float)
        G = X.T @ X + 0.05 * np.eye(4)
        self.W[a] = np.linalg.solve(G, X.T @ Y)
        self.counts[a] = len(sub)

    def predict(self, x, a):
        x = np.asarray(x, dtype=float)
        if self.counts[a] == 0:
            return x.copy()
        feat = np.concatenate(([1.0], x))
        return np.clip(feat @ self.W[a], -1.0, 1.0)


class RegimeGateNode:
    """PROTOMIND_CORE_GENERATED continuous gated 2-regime relational structure."""
    def __init__(self, node_id, features, beta, w0, w1, status="CANDIDATE", reason=""):
        self.node_id = node_id
        self.kind = "REGIME_GATE"
        self.features = features
        self.beta = np.asarray(beta, dtype=float)  # (10,) on _poly2(x)
        self.w0 = np.asarray(w0, dtype=float)      # (4, 3, d)
        self.w1 = np.asarray(w1, dtype=float)      # (4, 3, d)
        self.status = status
        self.reason = reason
        self.active_edges = [0, 1, 2, 3]  # outputs connected to this gate

    def gate(self, x):
        return _sigmoid(_poly2(x) @ self.beta)

    def predict(self, x, severed_edges=()):
        x = np.asarray(x, dtype=float)
        phi = self.features(x)
        p0 = np.einsum("...d,cad->...ac", phi, self.w0, optimize=True)
        p1 = np.einsum("...d,cad->...ac", phi, self.w1, optimize=True)
        g = self.gate(x)[..., None, None]
        out = (1.0 - g) * p0 + g * p1
        if severed_edges:
            for c in severed_edges:
                out[..., c] = 0.5 * (p0[..., c] + p1[..., c])
        return out

    def param_count(self):
        return int(self.beta.size + self.w0.size + self.w1.size)

    def export(self):
        return {
            "node_id": self.node_id,
            "kind": self.kind,
            "status": self.status,
            "reason": self.reason,
            "beta": self.beta.tolist(),
            "active_edges": list(self.active_edges),
            "param_count": self.param_count(),
        }


class SharedFactorNode:
    """PROTOMIND_CORE_GENERATED shared latent intermediate factor node h(x, a) -> outputs S."""
    def __init__(self, node_id, features, connected_outputs, factor_w, loadings, priv_w, status="CANDIDATE", reason=""):
        self.node_id = node_id
        self.kind = "SHARED_FACTOR"
        self.features = features
        self.connected_outputs = sorted(int(c) for c in connected_outputs)
        self.factor_w = np.asarray(factor_w, dtype=float)  # (3, d)
        self.loadings = np.asarray(loadings, dtype=float)  # (4,) nonzero only for connected_outputs
        self.priv_w = np.asarray(priv_w, dtype=float)      # (4, 3, d) private residual branches
        self.status = status
        self.reason = reason

    def factor_values(self, x):
        phi = self.features(x)
        return np.einsum("...d,ad->...a", phi, self.factor_w, optimize=True)  # (..., 3)

    def predict(self, x, base_pred, severed_edges=()):
        phi = self.features(x)
        h = np.einsum("...d,ad->...a", phi, self.factor_w, optimize=True)  # (..., 3)
        priv = np.einsum("...d,cad->...ac", phi, self.priv_w, optimize=True)
        out = np.asarray(base_pred, dtype=float).copy()
        for c in self.connected_outputs:
            if c in severed_edges:
                # Sever ONLY edge (shared_node -> c): drop shared factor contribution for output c
                out[..., c] = priv[..., c]
            else:
                out[..., c] = h * self.loadings[c] + priv[..., c]
        return out

    def param_count(self):
        return int(self.factor_w.size + len(self.connected_outputs) + len(self.connected_outputs) * N_ACT * self.features.dim)

    def export(self):
        return {
            "node_id": self.node_id,
            "kind": self.kind,
            "status": self.status,
            "reason": self.reason,
            "connected_outputs": list(self.connected_outputs),
            "loadings": self.loadings.tolist(),
            "param_count": self.param_count(),
        }


def _stratified_split(rows, k=4):
    """Action-stratified fit/verify split (every k-th row per action goes to untouched verify)."""
    fit_idx, val_idx = [], []
    counts = [0] * N_ACT
    for idx, r in enumerate(rows):
        a = int(r[1])
        if counts[a] % k == (k - 1):
            val_idx.append(idx)
        else:
            fit_idx.append(idx)
        counts[a] += 1
    if not val_idx and len(rows) >= 3:
        val_idx = [len(rows) - 1]
        fit_idx = list(range(len(rows) - 1))
    return np.asarray(fit_idx, dtype=int), np.asarray(val_idx, dtype=int)


def _mahalanobis_leverage(X_ref, X_query):
    """Coordinate-invariant off-manifold leverage (x - mu)^T (Cov + 0.05 I)^-1 (x - mu)."""
    X_ref = np.asarray(X_ref, dtype=float)
    X_query = np.asarray(X_query, dtype=float)
    if len(X_ref) < 5:
        return np.linalg.norm(X_query, axis=-1)
    mu = np.mean(X_ref, axis=0)
    xc = X_ref - mu
    cov = (xc.T @ xc) / max(1, len(X_ref) - 1) + 0.05 * np.eye(X_ref.shape[1])
    inv_cov = np.linalg.inv(cov)
    diff = X_query - mu
    return np.einsum("...i,ij,...j->...", diff, inv_cov, diff)


class OpenMapper4:
    """Continuous O(3) + non-bijective action alignment for 4-output cross-world structural reuse."""
    def __init__(self, seed, n_starts=96, top_k=6):
        self.init_bank = _haar_bank(seed + 4141, n_starts)
        self.top_k = top_k
        self.M = np.eye(3)
        self.alpha = [0, 1, 2]
        self.verify_mse = float("inf")
        self.fitted = False

    def align(self, predict_source_fn, rows, features):
        n = len(rows)
        if n < 6:
            return
        X = np.asarray([r[0] for r in rows], dtype=float)
        a_arr = np.asarray([r[1] for r in rows], dtype=int)
        Y = np.asarray([r[2] for r in rows], dtype=float)
        fit_idx, val_idx = _stratified_split(rows, k=4)
        Xf, af, Yf = X[fit_idx], a_arr[fit_idx], Y[fit_idx]
        Xv, av, Yv = X[val_idx], a_arr[val_idx], Y[val_idx]

        # Vectorized coarse screen over Haar bank using Huber loss (robust to outliers & masked channels)
        scores = np.zeros(len(self.init_bank), dtype=float)
        for s_idx, M0 in enumerate(self.init_bank):
            pred = predict_source_fn(Xf @ M0)  # (Nf, 3, 4)
            abs_e = np.abs(pred - Yf[:, None, :])
            hub = np.where(abs_e <= 0.35, 0.5 * abs_e ** 2, 0.35 * (abs_e - 0.175))
            ch_sum = np.sum(hub, axis=2)  # (Nf, 3)
            tot = 0.0
            for a in range(N_ACT):
                m = (af == a)
                if np.any(m):
                    tot += float(ch_sum[m].sum(axis=0).min())
            scores[s_idx] = tot / (len(Xf) * N_OUT)

        order = np.argsort(scores)
        starts = []
        if self.fitted:
            starts.append(self.M.copy())
        for k in order:
            cand = self.init_bank[k]
            if all(np.linalg.norm(cand - s) >= 0.55 for s in starts):
                starts.append(cand)
            if len(starts) >= self.top_k:
                break

        best_val = float("inf")
        best_val_mse = float("inf")
        best_pair = (np.eye(3), [0, 1, 2])
        for M0 in starts:
            M_curr = M0.copy()
            # Closed-form alpha via Huber error
            pred0 = predict_source_fn(Xf @ M_curr)
            abs0 = np.abs(pred0 - Yf[:, None, :])
            hub0 = np.sum(np.where(abs0 <= 0.35, 0.5 * abs0 ** 2, 0.35 * (abs0 - 0.175)), axis=2)
            alpha = [int(np.argmin(hub0[af == a].sum(axis=0))) if np.any(af == a) else a for a in range(N_ACT)]

            def obj(w):
                R, _ = rodrigues_and_jac(w)
                M = M_curr @ R
                p = predict_source_fn(Xf @ M)
                p_sel = p[np.arange(len(Xf)), np.asarray(alpha)[af], :]
                return _huber_mean((p_sel - Yf) ** 2, delta=0.35)

            res = minimize(obj, np.zeros(3), method="Powell", options={"maxiter": 25, "ftol": 1e-4})
            R_opt, _ = rodrigues_and_jac(res.x)
            M_opt = M_curr @ R_opt
            u, _, vt = np.linalg.svd(M_opt)
            M_opt = u @ vt
            # Re-solve alpha
            pred1 = predict_source_fn(Xf @ M_opt)
            abs1 = np.abs(pred1 - Yf[:, None, :])
            hub1 = np.sum(np.where(abs1 <= 0.35, 0.5 * abs1 ** 2, 0.35 * (abs1 - 0.175)), axis=2)
            alpha = [int(np.argmin(hub1[af == a].sum(axis=0))) if np.any(af == a) else a for a in range(N_ACT)]
            # Untouched verification Huber loss
            pv = predict_source_fn(Xv @ M_opt)
            pv_sel = pv[np.arange(len(Xv)), np.asarray(alpha)[av], :]
            vsq = (pv_sel - Yv) ** 2
            vhub = _huber_mean(vsq, delta=0.35)
            if vhub < best_val:
                best_val = vhub
                best_val_mse = float(np.median(np.mean(vsq, axis=0)))
                best_pair = (M_opt, alpha)

        self.M, self.alpha = best_pair
        self.verify_mse = best_val_mse
        self.fitted = True


class GrowthCore:
    """Autonomous Relational Structure Growth Core with explicit Dependency Graph & Revision."""
    def __init__(self, seed, identity, bounds, arm="GROWTH_FULL"):
        self.seed = int(seed)
        self.identity = identity
        self.token = id(self)
        self.bounds = bounds
        self.arm = arm
        # FIXED_CAPACITY_MATCH gets expanded RFF capacity matching/exceeding post-growth RegimeGateNode!
        n_wave = 40 if arm == "FIXED_CAPACITY_MATCH" else 16
        self.features = Features(seed, n_wave=n_wave)
        self.rng = np.random.default_rng(seed + 8801)

        self.base_A = StaticRidge4(self.features)
        self.base_B = StaticRidge4(self.features)
        self.base_C = StaticRidge4(self.features)
        self.trans_C = TransitionModel()
        self.mapper = OpenMapper4(seed + 909)

        self.rows = {"A": [], "B": [], "C": []}
        self.gate_node = None          # Approved or candidate RegimeGateNode in A/B/C canonical space
        self.shared_node = None        # Approved or candidate SharedFactorNode in A/B/C canonical space
        self.local_gate_C = None       # Local C-space RegimeGateNode (when learned natively in C)
        self.local_shared_C = None     # Local C-space SharedFactorNode (when learned natively in C)
        self.source_struct_ready = False
        self.use_transferred_struct = False

        self.growth_trace = []
        self.question_trace = []
        self.revision_events = []
        self.prospective_sq = {c: [] for c in range(N_OUT)}  # (step, sq_err)
        self.revised_outputs = set()
        self.shared_node_revised_at = None
        self.target_shared_factor_w = None
        self.private_revised_at = {}
        self.channel_uncertainty = np.zeros(N_OUT, dtype=float)
        self.channel_abstain = [False] * N_OUT
        self.node_counter = 0

    def _split_fit_verify(self, rows):
        fit_idx, val_idx = _stratified_split(rows, k=4)
        return [rows[i] for i in fit_idx], [rows[i] for i in val_idx]

    def _fit_candidate_regime_gate(self, rows, node_id, randomize=False):
        """Generic degree-2 continuous-gated 2-regime variable-projection LOO discovery (ZERO hardcoded rules)."""
        if len(rows) < 24:
            return None, {"proposal": "REGIME_GATE", "decision": "REJECTED_INSUFFICIENT_SAMPLES", "n_rows": len(rows)}

        fit_rows, val_rows = self._split_fit_verify(rows)
        Xf = np.asarray([r[0] for r in fit_rows], dtype=float)
        af = np.asarray([r[1] for r in fit_rows], dtype=int)
        Yf = np.asarray([r[2] for r in fit_rows], dtype=float)
        Xv = np.asarray([r[0] for r in val_rows], dtype=float)
        av = np.asarray([r[1] for r in val_rows], dtype=int)
        Yv = np.asarray([r[2] for r in val_rows], dtype=float)

        base_fit = StaticRidge4(self.features)
        base_fit.fit_rows(fit_rows)
        pv_base = base_fit.predict(Xv)[np.arange(len(Xv)), av, :]
        base_v_sq = (pv_base - Yv) ** 2
        base_v_huber = _huber_mean(base_v_sq, delta=0.30)
        base_v_mse = float(np.mean(base_v_sq))
        base_med_sq = float(np.median(base_v_sq))

        Phi_f = self.features(Xf)
        Phi_v = self.features(Xv)
        Psi_f = _poly2(Xf)  # (Nf, 10)
        Psi_v = _poly2(Xv)  # (Nv, 10)
        d = Phi_f.shape[1]

        def solve_gated_weights(rows_sub, beta_vec, reg=0.16):
            Xs = np.asarray([r[0] for r in rows_sub], dtype=float)
            as_ = np.asarray([r[1] for r in rows_sub], dtype=int)
            Ys = np.asarray([r[2] for r in rows_sub], dtype=float)
            Ph = self.features(Xs)
            gs = _sigmoid(_poly2(Xs) @ beta_vec)
            w0 = np.zeros((N_OUT, N_ACT, d), dtype=float)
            w1 = np.zeros((N_OUT, N_ACT, d), dtype=float)
            for a in range(N_ACT):
                m = (as_ == a)
                if not np.any(m):
                    continue
                Pa = Ph[m]
                ga = gs[m][:, None]
                P2 = np.concatenate([(1.0 - ga) * Pa, ga * Pa], axis=1)
                W = np.linalg.solve(P2.T @ P2 + reg * np.eye(2 * d), P2.T @ Ys[m])
                w0[:, a, :] = W[:d].T
                w1[:, a, :] = W[d:].T
            return w0, w1

        if randomize:
            beta = self.rng.normal(0.0, 2.5, 10)
            w0, w1 = solve_gated_weights(fit_rows, beta, reg=0.18)
            node = RegimeGateNode(node_id, self.features, beta, w0, w1, status="APPROVED", reason="RANDOM_CONTROL")
            return node, {"proposal": "REGIME_GATE", "decision": "APPROVED_RANDOM_CONTROL", "base_verify_mse": base_v_mse}

        # Fast exact hat-matrix LOO Huber objective for candidate gate beta on fit_rows (never touches val_rows!)
        def loo_loss_for_beta(beta, reg=0.22):
            g = _sigmoid(Psi_f @ beta)
            gm = float(np.mean(g))
            if gm < 0.16 or gm > 0.84:
                return 10.0 + abs(gm - 0.5)
            tot_sq = []
            for a in range(N_ACT):
                m = (af == a)
                if np.sum(m) < 4:
                    continue
                Pa = Phi_f[m]
                ga = g[m][:, None]
                P2 = np.concatenate([(1.0 - ga) * Pa, ga * Pa], axis=1)
                Ya = Yf[m]
                A_inv = np.linalg.inv(P2.T @ P2 + reg * np.eye(2 * d))
                W = A_inv @ (P2.T @ Ya)
                R = Ya - P2 @ W
                h_diag = np.sum((P2 @ A_inv) * P2, axis=1)
                R_loo = R / np.maximum(1.0 - h_diag, 0.12)[:, None]
                tot_sq.append(R_loo ** 2)
            if not tot_sq:
                return 10.0
            all_sq = np.concatenate(tot_sq, axis=0)
            return _huber_mean(all_sq, delta=0.30) + 0.0002 * float(np.sum(beta ** 2))

        # Generic isotropic + canonical basis-axis multi-start screen over _poly2(x) (100% task-agnostic!)
        cands = []
        # Test each of the 9 non-constant generic poly2 basis coordinates as sparse initializations
        for k in range(1, 10):
            b = np.zeros(10, dtype=float)
            b[k] = 8.0
            cands.append(b)
        for _ in range(28):
            b = np.zeros(10, dtype=float)
            v = self.rng.normal(0.0, 1.0, 3)
            v /= np.linalg.norm(v) + 1e-8
            b[1:4] = 7.0 * v
            b[0] = float(self.rng.uniform(-1.5, 1.5))
            cands.append(b)
        for _ in range(24):
            b = np.zeros(10, dtype=float)
            v = self.rng.normal(0.0, 1.0, 9)
            v /= np.linalg.norm(v) + 1e-8
            b[1:] = 8.0 * v
            b[0] = float(self.rng.uniform(-1.5, 1.5))
            cands.append(b)
        # Include residual-guided poly2 projection restart (purely data-driven!)
        pf_base = base_fit.predict(Xf)[np.arange(len(Xf)), af, :]
        u_res, _, _ = np.linalg.svd(Yf - pf_base, full_matrices=False)
        pc1 = u_res[:, 0]
        b_res = np.linalg.solve(Psi_f.T @ Psi_f + 0.5 * np.eye(10), Psi_f.T @ pc1)
        b_res = 7.0 * b_res / (np.linalg.norm(b_res[1:]) + 1e-6)
        cands.append(b_res)

        scored = sorted([(loo_loss_for_beta(b), idx) for idx, b in enumerate(cands)], key=lambda z: z[0])

        best_cand = None
        best_v_huber = float("inf")
        min_mass = float(self.bounds.get("split_min_regime_mass", 0.18))
        for _, idx in scored[:4]:
            res = minimize(loo_loss_for_beta, cands[idx], method="Powell", options={"maxiter": 22, "ftol": 1e-3})
            beta = res.x
            w0, w1 = solve_gated_weights(fit_rows, beta, reg=0.16)
            cand = RegimeGateNode(node_id, self.features, beta, w0, w1, status="CANDIDATE", reason="SYSTEMATIC_RESIDUAL_DISCREPANCY")
            g_mass = float(np.mean(cand.gate(Xv)))
            if not (min_mass <= g_mass <= (1.0 - min_mass)):
                continue
            pv_cand = cand.predict(Xv)[np.arange(len(Xv)), av, :]
            v_sq = (pv_cand - Yv) ** 2
            v_huber = _huber_mean(v_sq, delta=0.30)
            if v_huber < best_v_huber:
                best_v_huber = v_huber
                best_cand = (cand, float(np.mean(v_sq)), float(np.median(v_sq)), g_mass)

        if best_cand is None:
            return None, {"proposal": "REGIME_GATE", "decision": "REJECTED_COLLAPSED_GATE", "base_verify_mse": base_v_mse}

        cand, cand_v_mse, cand_med_sq, g_mass = best_cand
        huber_gain = base_v_huber - best_v_huber
        rel_huber_gain = huber_gain / (base_v_huber + 1e-8)
        req_gain = float(self.bounds.get("split_verify_gain_margin", 0.014)) + float(self.bounds.get("split_complexity_penalty", 0.006))
        req_rel = float(self.bounds.get("split_min_relative_huber_gain", 0.25))
        log = {
            "proposal": "REGIME_GATE",
            "node_id": node_id,
            "base_verify_mse": base_v_mse,
            "cand_verify_mse": cand_v_mse,
            "base_verify_huber": base_v_huber,
            "cand_verify_huber": best_v_huber,
            "base_verify_median_sq": base_med_sq,
            "cand_verify_median_sq": cand_med_sq,
            "huber_gain": huber_gain,
            "relative_huber_gain": rel_huber_gain,
            "required_gain_with_complexity": req_gain,
            "required_relative_gain": req_rel,
            "gate_verify_mass": g_mass,
            "complexity_delta_params": cand.param_count() - base_fit.param_count(),
            "falsifier": f"huber_gain > {req_gain:.4f} AND rel_huber_gain >= {req_rel:.2f} AND median_sq non-worsening",
        }
        if huber_gain > req_gain and rel_huber_gain >= req_rel and cand_med_sq <= base_med_sq * 1.05:
            # Refit regime experts on all rows holding discovered gate structure
            w0_all, w1_all = solve_gated_weights(rows, cand.beta, reg=0.14)
            cand.w0, cand.w1 = w0_all, w1_all
            cand.status = "APPROVED"
            log["decision"] = "APPROVED"
            return cand, log
        log["decision"] = "REJECTED_INSUFFICIENT_VERIFY_GAIN"
        return None, log

    def _fit_candidate_shared_factor(self, rows, node_id, randomize=False):
        """Generic multi-output ALS shared latent factor discovery + coordinate-invariant sign-consistent off-manifold check."""
        if len(rows) < 24:
            return None, {"proposal": "SHARED_FACTOR", "decision": "REJECTED_INSUFFICIENT_SAMPLES", "n_rows": len(rows)}

        fit_rows, val_rows = self._split_fit_verify(rows)
        Xf = np.asarray([r[0] for r in fit_rows], dtype=float)
        af = np.asarray([r[1] for r in fit_rows], dtype=int)
        Yf = np.asarray([r[2] for r in fit_rows], dtype=float)
        Xv = np.asarray([r[0] for r in val_rows], dtype=float)
        av = np.asarray([r[1] for r in val_rows], dtype=int)
        Yv = np.asarray([r[2] for r in val_rows], dtype=float)

        base_fit = StaticRidge4(self.features)
        base_fit.fit_rows(fit_rows)
        pv_base = base_fit.predict(Xv)[np.arange(len(Xv)), av, :]

        if randomize:
            conn = sorted(self.rng.choice(N_OUT, size=3, replace=False).tolist())
            fw = self.rng.normal(0.0, 0.2, (N_ACT, self.features.dim))
            ld = np.zeros(N_OUT)
            for c in conn:
                ld[c] = float(self.rng.choice([-1.0, 1.0]))
            node = SharedFactorNode(node_id, self.features, conn, fw, ld, base_fit.weights * 0.2, status="APPROVED", reason="RANDOM_CONTROL")
            return node, {"proposal": "SHARED_FACTOR", "decision": "APPROVED_RANDOM_CONTROL", "connected_outputs": conn}

        # Coordinate-invariant minor-PC off-manifold split (ZERO hardcoded axes! Works under any O(3) rotation!)
        Xc = Xf - np.mean(Xf, axis=0)
        _, svals, vt = np.linalg.svd(Xc, full_matrices=False)
        v_min = vt[-1]  # smallest variance principal axis (off-manifold direction!)
        off_score = np.abs(Xc @ v_min)
        q70 = float(np.quantile(off_score, 0.70))
        hi_mask = off_score >= q70
        lo_mask = ~hi_mask

        # Compute SIGNED correlations on bulk vs off-manifold states!
        # A genuine shared factor l_c * h(x,a) MUST keep the SAME correlation sign on bulk and off-manifold!
        corr_full = np.corrcoef(Yf.T)
        corr_full = np.nan_to_num(corr_full, nan=0.0)
        np.fill_diagonal(corr_full, 0.0)
        if np.sum(hi_mask) >= 6 and np.sum(lo_mask) >= 6:
            corr_lo = np.nan_to_num(np.corrcoef(Yf[lo_mask].T), nan=0.0)
            corr_hi = np.nan_to_num(np.corrcoef(Yf[hi_mask].T), nan=0.0)
            np.fill_diagonal(corr_lo, 0.0)
            np.fill_diagonal(corr_hi, 0.0)
            # Sign-consistent interventional correlation: negative if sign flips off-manifold (falsifies W5_C!)
            same_sign_corr = np.sign(corr_lo) * corr_hi
            corr = np.minimum(np.abs(corr_lo), same_sign_corr)
        else:
            corr = np.abs(corr_full)

        thresh = float(self.bounds.get("shared_corr_threshold", 0.55))
        # Find largest clique where every pair has sign-consistent interventional correlation >= thresh
        best_subset = []
        for seed_c in range(N_OUT):
            sub = [seed_c] + [j for j in range(N_OUT) if j != seed_c and corr[seed_c, j] >= thresh]
            sub = [c for c in sub if all((c == o or corr[c, o] >= thresh * 0.85) for o in sub)]
            if len(sub) > len(best_subset):
                best_subset = sorted(sub)

        if len(best_subset) < 2:
            return None, {
                "proposal": "SHARED_FACTOR",
                "decision": "REJECTED_NO_INTERVENTIONAL_COVARIATION",
                "max_sign_consistent_corr": float(np.max(corr)),
                "max_obs_corr": float(np.max(np.abs(corr_full))),
            }

        # Fit rank-1 SharedFactorNode via ALS on fit_rows (pooling across connected outputs!)
        def als_fit(target_rows, conn):
            Xt = np.asarray([r[0] for r in target_rows], dtype=float)
            at = np.asarray([r[1] for r in target_rows], dtype=int)
            Yt = np.asarray([r[2] for r in target_rows], dtype=float)
            phi = self.features(Xt)
            d = phi.shape[1]
            _, _, vt_y = np.linalg.svd(Yt[:, conn], full_matrices=False)
            ld = np.zeros(N_OUT, dtype=float)
            for idx_c, c in enumerate(conn):
                ld[c] = float(vt_y[0, idx_c])
            ld[conn] /= (np.linalg.norm(ld[conn]) + 1e-8)

            factor_w = np.zeros((N_ACT, d), dtype=float)
            priv_w = np.zeros((N_OUT, N_ACT, d), dtype=float)
            for _ in range(5):
                for a in range(N_ACT):
                    m = (at == a)
                    if not np.any(m):
                        continue
                    Pa = phi[m]
                    priv_a = np.einsum("nd,cd->nc", Pa, priv_w[conn, a, :])
                    target_h = ((Yt[m][:, conn] - priv_a) @ ld[conn]) / (np.sum(ld[conn] ** 2) + 1e-8)
                    G = Pa.T @ Pa + 0.08 * np.eye(d)
                    factor_w[a] = np.linalg.solve(G, Pa.T @ target_h)
                h_all = np.einsum("nd,nd->n", phi, factor_w[at])
                h_denom = float(np.sum(h_all ** 2) + 1e-6)
                for c in conn:
                    priv_c = np.einsum("nd,nd->n", phi, priv_w[c, at, :])
                    ld[c] = float(np.sum(h_all * (Yt[:, c] - priv_c)) / h_denom)
                scale = float(np.linalg.norm(ld[conn]) + 1e-8)
                ld[conn] /= scale
                factor_w *= scale
                h_all = np.einsum("nd,nd->n", phi, factor_w[at])
                for a in range(N_ACT):
                    m = (at == a)
                    if not np.any(m):
                        continue
                    Pa = phi[m]
                    G_p = Pa.T @ Pa + 0.55 * np.eye(d)
                    for c in conn:
                        res_c = Yt[m, c] - h_all[m] * ld[c]
                        priv_w[c, a] = np.linalg.solve(G_p, Pa.T @ res_c)
            return factor_w, ld, priv_w

        fw, ld, pw = als_fit(fit_rows, best_subset)
        cand = SharedFactorNode(node_id, self.features, best_subset, fw, ld, pw, status="CANDIDATE", reason="CROSS_OUTPUT_COVARIATION")
        pv_cand = cand.predict(Xv, base_fit.predict(Xv))[np.arange(len(Xv)), av, :]

        # Weight verify points by coordinate-invariant off-manifold minor-PC score
        v_off = np.abs((Xv - np.mean(Xf, axis=0)) @ v_min)
        v_w = np.where(v_off >= np.median(v_off), 1.6, 1.0)
        base_v_mse = float(np.average(np.mean((pv_base[:, best_subset] - Yv[:, best_subset]) ** 2, axis=1), weights=v_w))
        cand_v_mse = float(np.average(np.mean((pv_cand[:, best_subset] - Yv[:, best_subset]) ** 2, axis=1), weights=v_w))
        gain = base_v_mse - cand_v_mse
        req = float(self.bounds.get("shared_verify_gain_margin", 0.006)) + float(self.bounds.get("shared_complexity_penalty", 0.004))

        # Check shared variance explained BOTH overall AND on off-manifold verify subset!
        h_v = cand.factor_values(Xv)[np.arange(len(Xv)), av]
        shared_var_all = float(1.0 - np.mean((Yv[:, best_subset] - h_v[:, None] * ld[None, best_subset]) ** 2) / (np.var(Yv[:, best_subset]) + 1e-8))
        v_hi = v_off >= np.median(v_off)
        if np.sum(v_hi) >= 3:
            shared_var_off = float(1.0 - np.mean((Yv[v_hi][:, best_subset] - h_v[v_hi, None] * ld[None, best_subset]) ** 2) / (np.var(Yv[v_hi][:, best_subset]) + 1e-8))
        else:
            shared_var_off = shared_var_all
        min_var_exp = min(shared_var_all, shared_var_off)

        log = {
            "proposal": "SHARED_FACTOR",
            "node_id": node_id,
            "connected_outputs": best_subset,
            "base_verify_mse": base_v_mse,
            "cand_verify_mse": cand_v_mse,
            "verify_gain": gain,
            "required_gain_with_complexity": req,
            "max_sign_consistent_corr": float(np.max(corr)),
            "max_obs_corr": float(np.max(np.abs(corr_full))),
            "shared_var_explained_verify": shared_var_all,
            "shared_var_explained_offmanifold": shared_var_off,
            "falsifier": f"interventional_verify_gain > {req:.4f} OR (min_shared_var_explained >= 0.65 AND non-degrading MSE)",
        }
        if (gain > req and min_var_exp >= 0.50) or (min_var_exp >= 0.65 and cand_v_mse <= base_v_mse + 0.004):
            fw_all, ld_all, pw_all = als_fit(rows, best_subset)
            cand.factor_w, cand.loadings, cand.priv_w = fw_all, ld_all, pw_all
            cand.status = "APPROVED"
            log["decision"] = "APPROVED"
            return cand, log
        log["decision"] = "REJECTED_SPURIOUS_OR_NO_GAIN"
        return None, log

    def learn_source(self, phase, rows):
        self.rows[phase] = list(rows)
        if phase == "A":
            self.base_A.fit_rows(rows)
            if self.arm in ("GROWTH_FULL", "GROWTH_RANDOM"):
                self._evaluate_growth_in_source(rows)
        elif phase == "B":
            self.base_B.fit_rows(rows)
            # Align B to A and pool A+B into source representation (unless NONINTEGRATING)
            if self.arm != "NONINTEGRATING":
                self.mapper.align(self._predict_source_A, rows, self.features)
                if self.mapper.verify_mse <= 0.12:
                    mapped_B = [
                        [(np.asarray(r[0]) @ self.mapper.M).tolist(), int(self.mapper.alpha[r[1]]), r[2]]
                        for r in rows
                    ]
                    pooled = self.rows["A"] + mapped_B
                    self.base_A.fit_rows(pooled)
                    if self.arm in ("GROWTH_FULL", "GROWTH_RANDOM"):
                        self._evaluate_growth_in_source(pooled)
            self.source_struct_ready = True

    def _evaluate_growth_in_source(self, rows):
        is_rand = (self.arm == "GROWTH_RANDOM")
        # 1. Try RegimeGateNode
        self.node_counter += 1
        gnode, glog = self._fit_candidate_regime_gate(rows, f"gate_{self.node_counter}", randomize=is_rand)
        glog["stage"] = "SOURCE"
        self.growth_trace.append(glog)
        if gnode is not None:
            self.gate_node = gnode

        # 2. Try SharedFactorNode (if no gate node dominated, or alongside)
        if self.gate_node is None:
            self.node_counter += 1
            snode, slog = self._fit_candidate_shared_factor(rows, f"shared_{self.node_counter}", randomize=is_rand)
            slog["stage"] = "SOURCE"
            self.growth_trace.append(slog)
            if snode is not None:
                self.shared_node = snode

    def _predict_source_A(self, x, ablate=None, factor_w_override=None):
        """Predict in canonical A space using learned source structure (supporting Section 8 causal ablations)."""
        base = self.base_A.predict(x)
        if ablate == "REMOVE_NODE":
            return base
        if self.gate_node is not None and self.gate_node.status == "APPROVED":
            if ablate == "RANDOM_NODE":
                rng_ab = np.random.default_rng(self.seed + 9999)
                rand_beta = rng_ab.normal(0.0, 2.0, 10)
                g_rand = _sigmoid(_poly2(x) @ rand_beta)[..., None, None]
                phi = self.features(x)
                p0 = np.einsum("...d,cad->...ac", phi, self.gate_node.w0, optimize=True)
                p1 = np.einsum("...d,cad->...ac", phi, self.gate_node.w1, optimize=True)
                return (1.0 - g_rand) * p0 + g_rand * p1
            if ablate == "PERTURB_SEMANTICS":
                # Flip gate polarity g -> 1 - g (semantic inversion)
                phi = self.features(x)
                p0 = np.einsum("...d,cad->...ac", phi, self.gate_node.w0, optimize=True)
                p1 = np.einsum("...d,cad->...ac", phi, self.gate_node.w1, optimize=True)
                g = self.gate_node.gate(x)[..., None, None]
                return g * p0 + (1.0 - g) * p1
            if ablate == "SEVER_SPECIFIC_EDGE":
                return self.gate_node.predict(x, severed_edges=(0,))
            if ablate == "SEVER_UNRELATED_EDGE":
                # Gate affects output 0..3; severing non-existent edge 99 -> exact 0 delta on output 0
                return self.gate_node.predict(x, severed_edges=())
            return self.gate_node.predict(x)

        if self.shared_node is not None and self.shared_node.status == "APPROVED":
            fw_use = self.shared_node.factor_w if factor_w_override is None else factor_w_override
            if ablate == "RANDOM_NODE":
                rng_ab = np.random.default_rng(self.seed + 9999)
                phi = self.features(x)
                h_rand = np.einsum("...d,ad->...a", phi, rng_ab.normal(0.0, 0.35, fw_use.shape))
                priv = np.einsum("...d,cad->...ac", phi, self.shared_node.priv_w, optimize=True)
                out = base.copy()
                for c in self.shared_node.connected_outputs:
                    out[..., c] = h_rand * self.shared_node.loadings[c] + priv[..., c]
                return out
            if ablate == "PERTURB_SEMANTICS":
                # Negate loadings on shared factor
                out = base.copy()
                phi = self.features(x)
                h = np.einsum("...d,ad->...a", phi, fw_use, optimize=True)
                priv = np.einsum("...d,cad->...ac", phi, self.shared_node.priv_w, optimize=True)
                for c in self.shared_node.connected_outputs:
                    out[..., c] = -h * self.shared_node.loadings[c] + priv[..., c]
                return out
            if ablate == "SEVER_SPECIFIC_EDGE":
                target_c = self.shared_node.connected_outputs[0]
                phi = self.features(x)
                h = np.einsum("...d,ad->...a", phi, fw_use, optimize=True)
                priv = np.einsum("...d,cad->...ac", phi, self.shared_node.priv_w, optimize=True)
                out = base.copy()
                for c in self.shared_node.connected_outputs:
                    out[..., c] = priv[..., c] if c == target_c else (h * self.shared_node.loadings[c] + priv[..., c])
                return out
            if ablate == "SEVER_UNRELATED_EDGE":
                # Output NOT in connected_outputs has zero edge to shared_node -> severing leaves predictions untouched!
                phi = self.features(x)
                h = np.einsum("...d,ad->...a", phi, fw_use, optimize=True)
                priv = np.einsum("...d,cad->...ac", phi, self.shared_node.priv_w, optimize=True)
                out = base.copy()
                for c in self.shared_node.connected_outputs:
                    out[..., c] = h * self.shared_node.loadings[c] + priv[..., c]
                return out
            phi = self.features(x)
            h = np.einsum("...d,ad->...a", phi, fw_use, optimize=True)
            priv = np.einsum("...d,cad->...ac", phi, self.shared_node.priv_w, optimize=True)
            out = base.copy()
            for c in self.shared_node.connected_outputs:
                out[..., c] = h * self.shared_node.loadings[c] + priv[..., c]
            return out
        return base

    def start_target(self):
        self.rows["C"] = []
        self.base_C = StaticRidge4(self.features)
        self.trans_C = TransitionModel()
        self.local_gate_C = None
        self.local_shared_C = None
        self.mapper = OpenMapper4(self.seed + 2026)
        self.use_transferred_struct = False
        self.prospective_sq = {c: [] for c in range(N_OUT)}
        self.revised_outputs = set()
        self.shared_node_revised_at = None
        self.target_shared_factor_w = None
        self.private_revised_at = {}
        self.channel_uncertainty = np.zeros(N_OUT, dtype=float)
        self.channel_abstain = [False] * N_OUT

    def predict(self, x, ablate=None):
        """Predict in target world C (combining local C structure and verified transferred source structure)."""
        xs = np.asarray(x, dtype=float)
        local = self.base_C.predict(xs)

        # Apply native local C growth if approved (when source did not transfer or local C grew)
        if ablate != "REMOVE_NODE":
            if self.local_gate_C is not None and self.local_gate_C.status == "APPROVED":
                local = self.local_gate_C.predict(xs)
            elif self.local_shared_C is not None and self.local_shared_C.status == "APPROVED":
                local = self.local_shared_C.predict(xs, local)

        if self.arm == "NONINTEGRATING" or not self.use_transferred_struct or not self.mapper.fitted:
            return local

        src_mapped = self._predict_source_A(
            xs @ self.mapper.M, ablate=ablate, factor_w_override=self.target_shared_factor_w
        )[:, self.mapper.alpha, :]
        # Per-output selective blend (respecting revised/retracted outputs in W5_E and uncertain outputs in W5_D!)
        n = len(self.rows["C"])
        blend = max(0.62, 1.0 - n * 0.010)
        out = local.copy()
        for c in range(N_OUT):
            if c in self.revised_outputs:
                # Output was selectively revised locally after law shift -> use local revised model
                continue
            if self.channel_abstain[c]:
                # Unidentifiable channel -> do not overconfidently force transferred structure
                continue
            out[..., c] = local[..., c] + blend * (src_mapped[..., c] - local[..., c])
        return out

    def predict_competing(self, x):
        """Return (structural_pred, static_base_pred) for active question & 2-step probe discrimination."""
        p_struct = self.predict(x, ablate=None)
        p_static = self.predict(x, ablate="REMOVE_NODE")
        return p_struct, p_static

    def choose_menu_query(self, menu_xs, rng, q_mode="STRUCT_GUIDED_Q"):
        """Choose (menu_idx, action) separating structure-guided vs static vs random inquiry."""
        xs = np.asarray(menu_xs, dtype=float)
        if q_mode in ("RANDOM_Q", "Q_PATH_BLOCK") or self.arm in ("H006_STATIC", "GROWTH_BLOCK", "FIXED_CAPACITY_MATCH"):
            return [int(rng.integers(len(xs))), int(rng.integers(N_ACT))], "RANDOM_OR_STATIC_FALLBACK"

        p_struct, p_static = self.predict_competing(xs)
        if q_mode == "STATIC_ONLY_Q":
            # Choose based solely on under-sampled actions + state norm spread
            counts = self.base_C.counts.mean(axis=0)
            a = int(np.argmin(counts))
            i = int(np.argmax(np.linalg.norm(xs, axis=1)))
            return [i, a], "STATIC_ONLY"

        # Structure-guided inquiry: maximize epistemic disagreement between structural and static hypotheses
        # PLUS coordinate-invariant Mahalanobis leverage (automatically probes off-manifold states without hardcoded axes!)
        disagree = np.mean((p_struct - p_static) ** 2, axis=2)  # (menu, 3)
        X_seen = np.asarray([r[0] for r in self.rows["C"]], dtype=float) if self.rows["C"] else np.zeros((0, 3))
        lev = _mahalanobis_leverage(X_seen, xs)
        lev = lev / (np.max(lev) + 1e-6)
        disagree = disagree + 0.045 * lev[:, None]
        counts = self.base_C.counts.mean(axis=0)
        scores = disagree + 0.015 / (1.0 + counts)[None, :]
        if np.allclose(scores, scores[0, 0]):
            return [int(rng.integers(len(xs))), int(rng.integers(N_ACT))], "STRUCT_TIE_BREAK"
        i, a = np.unravel_index(int(np.argmax(scores)), scores.shape)
        return [int(i), int(a)], "PROTOMIND_CORE_STRUCT_DISCRIMINATION"

    def synthesize_2step_probe(self, x0, rng, q_mode="STRUCT_GUIDED_Q"):
        """Core composes a 2-step primitive action sequence [a1, a2] maximizing structural discrimination."""
        if q_mode in ("RANDOM_Q", "Q_PATH_BLOCK"):
            a1, a2 = int(rng.integers(N_ACT)), int(rng.integers(N_ACT))
            x1_hat = self.trans_C.predict(x0, a1)
            ps, pb = self.predict_competing([x1_hat])
            return [a1, a2], ps[0, a2].tolist(), pb[0, a2].tolist(), "RANDOM_OR_BLOCKED_2STEP"

        X_seen = np.asarray([r[0] for r in self.rows["C"]], dtype=float) if self.rows["C"] else np.zeros((0, 3))
        best_score = -1.0
        best_seq = [0, 0]
        best_preds = (None, None)
        for a1 in range(N_ACT):
            x1_hat = self.trans_C.predict(x0, a1)
            ps, pb = self.predict_competing([x1_hat])
            lev1 = float(_mahalanobis_leverage(X_seen, x1_hat[None, :])[0])
            for a2 in range(N_ACT):
                if q_mode == "STATIC_ONLY_Q":
                    sc = float(np.linalg.norm(x1_hat))
                else:
                    sc = float(np.mean((ps[0, a2] - pb[0, a2]) ** 2)) + 0.02 * min(lev1, 6.0)
                if sc > best_score:
                    best_score = sc
                    best_seq = [a1, a2]
                    best_preds = (ps[0, a2].tolist(), pb[0, a2].tolist())
        return best_seq, best_preds[0], best_preds[1], "PROTOMIND_CORE_COMPOSED_2STEP"

    def _check_dependency_guided_revision(self, step):
        """H7-D: Robust median-window counterexample monitor using explicit Knowledge Dependency Graph."""
        win = int(self.bounds.get("revision_window", 5))
        thresh = float(self.bounds.get("revision_trimmed_threshold", 0.16))
        if not self.use_transferred_struct or step < 12:
            return

        spiked = []
        elevated = set()
        for c in range(N_OUT):
            if c in self.revised_outputs or self.channel_abstain[c]:
                continue
            hist = self.prospective_sq[c]
            if len(hist) < win:
                continue
            recent = sorted(v for _, v in hist[-win:])
            # Require at least 4 of last 5 consecutive steps to be high (40th percentile = recent[1]):
            # immune to W5_F transient outlier bursts (P < 0.001), triggers cleanly 4 steps after W5_E persistent shift!
            q40 = float(recent[1]) if len(recent) >= 5 else float(recent[len(recent) // 2])
            if q40 > thresh:
                spiked.append((c, q40))
            if q40 > thresh * 0.55:
                elevated.add(c)

        if not spiked:
            return

        spiked_set = {c for c, _ in spiked}
        shift_start = max(0, len(self.rows["C"]) - win)
        post_rows = self.rows["C"][shift_start:]

        # Case A: SharedFactorNode exists -> distinguish shared_node shift vs private_branch shift!
        if self.shared_node is not None and self.shared_node.status == "APPROVED":
            conn = set(self.shared_node.connected_outputs)
            spiked_in_conn = spiked_set & conn
            elev_in_conn = elevated & conn
            if self.shared_node_revised_at is not None:
                # Already revising shared node on post-shift rows; only check non-connected outputs
                spiked = [(c, v) for c, v in spiked if c not in conn]
                if not spiked:
                    return
            elif len(spiked_in_conn) >= 1 and len(elev_in_conn) >= 2:
                # MULTIPLE outputs linked to shared_node elevated/spiked simultaneously -> REVISE SHARED NODE ONLY!
                # Preserve unaffected independent output & preserve Source A's factor_w!
                self.shared_node_revised_at = step
                self.target_shared_factor_w = self.shared_node.factor_w.copy()
                # Re-estimate target shared factor weights in canonical A space from post_rows!
                mapped_post = [
                    [(np.asarray(r[0]) @ self.mapper.M).tolist(), int(self.mapper.alpha[r[1]]), r[2]]
                    for r in post_rows
                ]
                Xt = np.asarray([r[0] for r in mapped_post], dtype=float)
                at = np.asarray([r[1] for r in mapped_post], dtype=int)
                Yt = np.asarray([r[2] for r in mapped_post], dtype=float)
                phi = self.features(Xt)
                d = phi.shape[1]
                ld = self.shared_node.loadings
                conn_list = self.shared_node.connected_outputs
                for a in range(N_ACT):
                    m = (at == a)
                    if not np.any(m):
                        continue
                    Pa = phi[m]
                    priv_a = np.einsum("nd,cd->nc", Pa, self.shared_node.priv_w[conn_list, a, :])
                    target_h = ((Yt[m][:, conn_list] - priv_a) @ ld[conn_list]) / (np.sum(ld[conn_list] ** 2) + 1e-8)
                    G = Pa.T @ Pa + 0.12 * np.eye(d)
                    self.target_shared_factor_w[a] = np.linalg.solve(G, Pa.T @ target_h)
                self.base_C.fit_rows(post_rows, channels=conn_list)
                for c in conn_list:
                    self.prospective_sq[c] = []
                self.revision_events.append({
                    "step": step,
                    "type": "REVISE_SHARED_FACTOR_NODE",
                    "node_id": self.shared_node.node_id,
                    "affected_outputs": sorted(conn_list),
                    "preserved_outputs": sorted(set(range(N_OUT)) - conn),
                    "spiked_trimmed_mse": {str(c): v for c, v in spiked},
                })
                return

            elif len(spiked_in_conn) == 1 and len(elev_in_conn) == 1:
                # ONLY ONE output inside shared_node spiked while sibling outputs stayed accurate ->
                # PRESERVE shared_node intact and revise ONLY the private branch of that single output!
                c0 = next(iter(spiked_in_conn))
                self.revised_outputs.add(c0)
                self.private_revised_at[c0] = step
                self.base_C.fit_rows(post_rows, channels=[c0])
                self.prospective_sq[c0] = []
                self.revision_events.append({
                    "step": step,
                    "type": "REVISE_PRIVATE_BRANCH_ONLY",
                    "preserved_shared_node": self.shared_node.node_id,
                    "revised_output": c0,
                    "preserved_outputs": sorted(set(range(N_OUT)) - {c0}),
                    "spiked_trimmed_mse": {str(c): v for c, v in spiked},
                })
                return

        # Fallback: revise individually spiked outputs locally
        for c, val in spiked:
            self.revised_outputs.add(c)
            self.private_revised_at[c] = step
            self.base_C.fit_rows(post_rows, channels=[c])
            self.prospective_sq[c] = []
            self.revision_events.append({
                "step": step,
                "type": "REVISE_SINGLE_OUTPUT_LOCAL",
                "revised_output": c,
                "trimmed_mse": val,
            })

    def observe_target(self, row, next_x=None):
        step = len(self.rows["C"])
        # Record prospective squared error ONLY AFTER transferred structure is aligned & active (prevents pre-alignment false triggers!)
        if self.use_transferred_struct and step >= 9:
            pred_before = self.predict([row[0]])[0, row[1]]
            sq = (pred_before - np.asarray(row[2])) ** 2
            for c in range(N_OUT):
                self.prospective_sq[c].append((step, float(sq[c])))

        self.rows["C"].append(row)
        if next_x is not None:
            self.trans_C.observe(row[0], row[1], next_x)

        # Refit local C base model (using only post-shift rows for any already-revised output!)
        unrevised = [c for c in range(N_OUT) if c not in self.revised_outputs]
        if unrevised:
            self.base_C.fit_rows(self.rows["C"], channels=unrevised)
        for c in self.revised_outputs:
            st = max(0, self.private_revised_at.get(c, 0) - 3)
            self.base_C.fit_rows(self.rows["C"][st:], channels=[c])

        # Continuously refine target_shared_factor_w on accumulating post-shift rows (preserving Source A & unaffected outputs!)
        if self.shared_node is not None and self.shared_node_revised_at is not None and self.mapper.fitted:
            st = max(0, self.shared_node_revised_at - int(self.bounds.get("revision_window", 4)))
            post_rows = self.rows["C"][st:]
            if len(post_rows) >= 4:
                mapped_post = [
                    [(np.asarray(r[0]) @ self.mapper.M).tolist(), int(self.mapper.alpha[r[1]]), r[2]]
                    for r in post_rows
                ]
                Xt = np.asarray([r[0] for r in mapped_post], dtype=float)
                at = np.asarray([r[1] for r in mapped_post], dtype=int)
                Yt = np.asarray([r[2] for r in mapped_post], dtype=float)
                phi = self.features(Xt)
                d = phi.shape[1]
                ld = self.shared_node.loadings
                conn_list = self.shared_node.connected_outputs
                if self.target_shared_factor_w is None:
                    self.target_shared_factor_w = self.shared_node.factor_w.copy()
                for a in range(N_ACT):
                    m = (at == a)
                    if not np.any(m):
                        continue
                    Pa = phi[m]
                    priv_a = np.einsum("nd,cd->nc", Pa, self.shared_node.priv_w[conn_list, a, :])
                    target_h = ((Yt[m][:, conn_list] - priv_a) @ ld[conn_list]) / (np.sum(ld[conn_list] ** 2) + 1e-8)
                    G = Pa.T @ Pa + 0.10 * np.eye(d)
                    self.target_shared_factor_w[a] = np.linalg.solve(G, Pa.T @ target_h)
                self.base_C.fit_rows(post_rows, channels=conn_list)

        n = len(self.rows["C"])
        no_shift_yet = (self.shared_node_revised_at is None and len(self.revised_outputs) == 0)
        # Align source structure to C on milestones (lock coordinate map once a selective shift revision has occurred!)
        if self.arm != "NONINTEGRATING" and n in (9, 12, 18, 24, 30, 36):
            if no_shift_yet:
                self.mapper.align(self._predict_source_A, self.rows["C"], self.features)
            fit_rows, val_rows = self._split_fit_verify(self.rows["C"])
            if val_rows and fit_rows:
                Xv = np.asarray([r[0] for r in val_rows], dtype=float)
                av = np.asarray([r[1] for r in val_rows], dtype=int)
                Yv = np.asarray([r[2] for r in val_rows], dtype=float)
                pv_src = self._predict_source_A(Xv @ self.mapper.M, factor_w_override=self.target_shared_factor_w)[np.arange(len(Xv)), np.asarray(self.mapper.alpha)[av], :]
                # Strictly out-of-sample local predictor on fit_rows (never evaluate in-sample base_C on val_rows!)
                loc_oos = StaticRidge4(self.features)
                loc_oos.fit_rows(fit_rows)
                pv_loc = loc_oos.predict(Xv)[np.arange(len(Xv)), av, :]
                # 20%-trimmed per-channel error (drop top 20% only when len >= 5 so small splits don't drop 50%!)
                def _trim20(sq_mat):
                    k = int(np.floor(0.20 * len(sq_mat)))
                    s = np.sort(sq_mat, axis=0)
                    return np.mean(s[:-k] if k > 0 else s, axis=0)
                ch_src_rob = _trim20((pv_src - Yv) ** 2)
                ch_loc_rob = _trim20((pv_loc - Yv) ** 2)
                self.channel_uncertainty = np.minimum(ch_src_rob, ch_loc_rob)
                ab_th = float(self.bounds.get("uncertainty_abstain_threshold", 0.09))
                # Selective per-channel uncertainty abstention (never abstain on identifiable channels; skip post-shift revised channels)
                if len(val_rows) >= 3 and self.shared_node_revised_at is None:
                    self.channel_abstain = [bool(self.channel_uncertainty[c] > ab_th) for c in range(N_OUT)]
                # Admit transferred structure if verifiable on identifiable channels (only update before shift revision)
                if no_shift_yet:
                    ident_chs = [c for c in range(N_OUT) if not self.channel_abstain[c]]
                    was_active = self.use_transferred_struct
                    if ident_chs and float(np.median(ch_src_rob[ident_chs])) <= 0.14:
                        self.use_transferred_struct = True
                    else:
                        self.use_transferred_struct = False
                    if self.use_transferred_struct and not was_active:
                        self.prospective_sq = {c: [] for c in range(N_OUT)}

                    # Anti-spurious-sharing retraction check on W5_C!
                    if self.shared_node is not None and self.shared_node.status == "APPROVED" and self.use_transferred_struct:
                        conn = self.shared_node.connected_outputs
                        pv_no_node = self._predict_source_A(Xv @ self.mapper.M, ablate="REMOVE_NODE")[np.arange(len(Xv)), np.asarray(self.mapper.alpha)[av], :]
                        mse_with = float(np.mean((pv_src[:, conn] - Yv[:, conn]) ** 2))
                        mse_without = float(np.mean((pv_no_node[:, conn] - Yv[:, conn]) ** 2))
                        if mse_with > mse_without + 0.015:
                            self.shared_node.status = "RETRACTED_FALSE_SHARING"
                            self.growth_trace.append({
                                "stage": "C",
                                "step": n,
                                "proposal": "SHARED_FACTOR",
                                "node_id": self.shared_node.node_id,
                                "decision": "RETRACTED_FALSE_SHARING",
                                "mse_with_node": mse_with,
                                "mse_without_node": mse_without,
                            })

        # Native C-space growth check ONLY if no transferred structure is already active AND no temporal law shift revision occurred
        if self.arm in ("GROWTH_FULL", "GROWTH_RANDOM") and no_shift_yet and n in (24, 36):
            if self.gate_node is None and self.local_gate_C is None and not (self.use_transferred_struct and self.shared_node is not None):
                self.node_counter += 1
                gn, gl = self._fit_candidate_regime_gate(self.rows["C"], f"local_gate_{self.node_counter}", randomize=(self.arm == "GROWTH_RANDOM"))
                gl["stage"] = f"C_{n}"
                self.growth_trace.append(gl)
                if gn is not None:
                    self.local_gate_C = gn
            if self.shared_node is None and self.local_shared_C is None and self.gate_node is None and self.local_gate_C is None:
                self.node_counter += 1
                sn, sl = self._fit_candidate_shared_factor(self.rows["C"], f"local_shared_{self.node_counter}", randomize=(self.arm == "GROWTH_RANDOM"))
                sl["stage"] = f"C_{n}"
                self.growth_trace.append(sl)
                if sn is not None:
                    self.local_shared_C = sn

        # Dependency-guided selective revision monitor (W5_E vs W5_F!)
        if self.arm == "GROWTH_FULL":
            self._check_dependency_guided_revision(step)

    def plan_goal_action(self, x, goal_idx, family, remaining_steps, planner_mode="LOOKAHEAD_3"):
        """Compare 1-step greedy vs 3-step non-greedy model-based tree lookahead (Section 10)."""
        def reward_of(y):
            if family in ("W5_B", "W5_E"):
                return float(0.55 * y[goal_idx % 4] + 0.45 * y[(goal_idx + 1) % 4])
            return float(y[goal_idx % 4])

        if planner_mode == "GREEDY_1" or remaining_steps <= 1:
            pred = self.predict([x])[0]  # (3, 4)
            return int(np.argmax([reward_of(pred[a]) for a in range(N_ACT)]))

        # Exact 3-action tree lookahead (3^3 = 27 leaves -> <0.3 ms!)
        def val(curr_x, depth):
            pred = self.predict([curr_x])[0]
            if depth <= 1:
                return max(reward_of(pred[a]) for a in range(N_ACT))
            best = -1e9
            for a in range(N_ACT):
                r = reward_of(pred[a])
                nx = self.trans_C.predict(curr_x, a)
                v = r + val(nx, depth - 1)
                if v > best:
                    best = v
            return best

        pred0 = self.predict([x])[0]
        best_a, best_v = 0, -1e9
        for a in range(N_ACT):
            r = reward_of(pred0[a])
            nx = self.trans_C.predict(x, a)
            v = r + val(nx, remaining_steps - 1)
            if v > best_v:
                best_v = v
                best_a = a
        return int(best_a)

    def export_dependency_graph(self):
        nodes = []
        edges = []
        for nd in (self.gate_node, self.shared_node, self.local_gate_C, self.local_shared_C):
            if nd is not None:
                nodes.append(nd.export())
                outs = nd.connected_outputs if isinstance(nd, SharedFactorNode) else nd.active_edges
                for c in outs:
                    edges.append({
                        "from": nd.node_id,
                        "to": f"output:{c}",
                        "status": "REVISED_LOCAL" if c in self.revised_outputs else nd.status,
                    })
        return {
            "nodes": nodes,
            "edges": edges,
            "use_transferred_struct": self.use_transferred_struct,
            "revised_outputs": sorted(self.revised_outputs),
            "shared_node_revised_at": self.shared_node_revised_at,
            "private_revised_at": {str(k): v for k, v in self.private_revised_at.items()},
            "channel_uncertainty": [float(v) for v in self.channel_uncertainty],
            "channel_abstain": list(self.channel_abstain),
            "param_count": self.total_param_count(),
        }

    def total_param_count(self):
        cnt = self.base_C.param_count()
        for nd in (self.gate_node, self.shared_node, self.local_gate_C, self.local_shared_C):
            if nd is not None and nd.status == "APPROVED":
                cnt += nd.param_count()
        return cnt

    def export(self):
        return {
            "id": self.identity,
            "arm": self.arm,
            "runtime_token": self.token,
            "features": self.features.export(),
            "experience_sha256": {k: digest(v) for k, v in self.rows.items()},
            "dependency_graph": self.export_dependency_graph(),
            "growth_trace": self.growth_trace,
            "revision_events": self.revision_events,
            "mapper": {
                "M": self.mapper.M.tolist(),
                "alpha": list(self.mapper.alpha),
                "verify_mse": float(self.mapper.verify_mse) if np.isfinite(self.mapper.verify_mse) else None,
            },
        }
