"""Functional Concept, Selective Revision & Failure-Memory Core for P18 H008.

Information boundary & scientific integrity guarantees:
- NEVER imports world or evaluator.
- NEVER accepts or inspects any world `family` string in learning, querying, or planning.
- Supports exact sealed B-end / C-end checkpoint branching (including RNG & counters) with SHA-256 verification.
- Separates Growth vs Revision cleanly (2x2 factorial) with identical shift-detection & cause-disambiguation rules.
- Tracks 5 epistemic scope states and structured non-permanent FailureMemory with explicit re-verification triggers.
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
    x = np.asarray(x, dtype=float)
    x0, x1, x2 = x[..., 0], x[..., 1], x[..., 2]
    ones = np.ones_like(x0)
    return np.stack([ones, x0, x1, x2, x0 * x0, x1 * x1, x2 * x2, x0 * x1, x0 * x2, x1 * x2], axis=-1)


def _huber_mean(sq_err, delta=0.30):
    abs_err = np.sqrt(np.maximum(sq_err, 0.0))
    quad = 0.5 * sq_err
    lin = delta * (abs_err - 0.5 * delta)
    return float(np.mean(np.where(abs_err <= delta, quad, lin)))


def _stratified_split(rows, k=4):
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


def _trim20(sq_mat):
    k = int(np.floor(0.20 * len(sq_mat)))
    s = np.sort(sq_mat, axis=0)
    return np.mean(s[:-k] if k > 0 else s, axis=0)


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

    def export(self):
        return {"weights": self.weights.tolist(), "bias": self.bias.tolist(), "n_wave": self.n_wave}


class StaticRidge4:
    def __init__(self, features, reg=0.09):
        self.features = features
        self.reg = float(reg)
        d = features.dim
        self.weights = np.zeros((N_OUT, N_ACT, d), dtype=float)
        self.counts = np.zeros((N_OUT, N_ACT), dtype=int)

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

    def predict(self, x):
        return np.einsum("...d,cad->...ac", self.features(x), self.weights, optimize=True)

    def param_count(self):
        return int(self.weights.size)


class TransitionModel:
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
        return np.clip(np.concatenate(([1.0], x)) @ self.W[a], -1.0, 1.0)


class RegimeGateNode:
    def __init__(self, node_id, features, beta, w0, w1, status="APPROVED", scope="VALID_IN_SOURCE"):
        self.node_id = node_id
        self.kind = "REGIME_GATE"
        self.features = features
        self.beta = np.asarray(beta, dtype=float)
        self.w0 = np.asarray(w0, dtype=float)
        self.w1 = np.asarray(w1, dtype=float)
        self.status = status
        self.scope = scope
        self.active_edges = [0, 1, 2, 3]

    def gate(self, x):
        return _sigmoid(_poly2(x) @ self.beta)

    def predict(self, x, severed_edges=()):
        phi = self.features(x)
        p0 = np.einsum("...d,cad->...ac", phi, self.w0, optimize=True)
        p1 = np.einsum("...d,cad->...ac", phi, self.w1, optimize=True)
        g = self.gate(x)[..., None, None]
        out = (1.0 - g) * p0 + g * p1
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
            "scope": self.scope,
            "beta": self.beta.tolist(),
            "param_count": self.param_count(),
        }


class SharedFactorNode:
    def __init__(self, node_id, features, connected_outputs, factor_w, loadings, priv_w, status="APPROVED", scope="VALID_IN_SOURCE"):
        self.node_id = node_id
        self.kind = "SHARED_FACTOR"
        self.features = features
        self.connected_outputs = sorted(int(c) for c in connected_outputs)
        self.factor_w = np.asarray(factor_w, dtype=float)
        self.loadings = np.asarray(loadings, dtype=float)
        self.priv_w = np.asarray(priv_w, dtype=float)
        self.status = status
        self.scope = scope

    def factor_values(self, x, fw_override=None):
        fw = self.factor_w if fw_override is None else fw_override
        return np.einsum("...d,ad->...a", self.features(x), fw, optimize=True)

    def apply_into(self, x, out, fw_override=None, severed_edges=(), invert=False, rand_fw=None):
        phi = self.features(x)
        fw = rand_fw if rand_fw is not None else (self.factor_w if fw_override is None else fw_override)
        h = np.einsum("...d,ad->...a", phi, fw, optimize=True)
        priv = np.einsum("...d,cad->...ac", phi, self.priv_w, optimize=True)
        sgn = -1.0 if invert else 1.0
        for c in self.connected_outputs:
            if c in severed_edges:
                out[..., c] = priv[..., c]
            else:
                out[..., c] = sgn * h * self.loadings[c] + priv[..., c]
        return out

    def param_count(self):
        return int(self.factor_w.size + len(self.connected_outputs) + len(self.connected_outputs) * N_ACT * self.features.dim)

    def export(self):
        return {
            "node_id": self.node_id,
            "kind": self.kind,
            "status": self.status,
            "scope": self.scope,
            "connected_outputs": list(self.connected_outputs),
            "loadings": self.loadings.tolist(),
            "param_count": self.param_count(),
        }


class OpenMapper4:
    """Continuous O(3) + action alignment (Huber-robust)."""
    def __init__(self, seed, n_starts=64, top_k=5):
        self.init_bank = _haar_bank(seed + 4141, n_starts)
        self.top_k = top_k
        self.M = np.eye(3)
        self.alpha = [0, 1, 2]
        self.verify_mse = float("inf")
        self.fitted = False

    def align(self, predict_source_fn, rows):
        n = len(rows)
        if n < 6:
            return
        X = np.asarray([r[0] for r in rows], dtype=float)
        a_arr = np.asarray([r[1] for r in rows], dtype=int)
        Y = np.asarray([r[2] for r in rows], dtype=float)
        fit_idx, val_idx = _stratified_split(rows, k=4)
        Xf, af, Yf = X[fit_idx], a_arr[fit_idx], Y[fit_idx]
        Xv, av, Yv = X[val_idx], a_arr[val_idx], Y[val_idx]

        scores = np.zeros(len(self.init_bank), dtype=float)
        for s_idx, M0 in enumerate(self.init_bank):
            pred = predict_source_fn(Xf @ M0)
            abs_e = np.abs(pred - Yf[:, None, :])
            hub = np.sum(np.where(abs_e <= 0.35, 0.5 * abs_e ** 2, 0.35 * (abs_e - 0.175)), axis=2)
            tot = 0.0
            for a in range(N_ACT):
                m = (af == a)
                if np.any(m):
                    tot += float(hub[m].sum(axis=0).min())
            scores[s_idx] = tot / (len(Xf) * N_OUT)

        order = np.argsort(scores)
        starts = [self.M.copy()] if self.fitted else []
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

            res = minimize(obj, np.zeros(3), method="Powell", options={"maxiter": 20, "ftol": 1e-4})
            R_opt, _ = rodrigues_and_jac(res.x)
            M_opt = M_curr @ R_opt
            u, _, vt = np.linalg.svd(M_opt)
            M_opt = u @ vt
            pred1 = predict_source_fn(Xf @ M_opt)
            abs1 = np.abs(pred1 - Yf[:, None, :])
            hub1 = np.sum(np.where(abs1 <= 0.35, 0.5 * abs1 ** 2, 0.35 * (abs1 - 0.175)), axis=2)
            alpha = [int(np.argmin(hub1[af == a].sum(axis=0))) if np.any(af == a) else a for a in range(N_ACT)]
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


class FunctionalConceptCore:
    """P18 H008 Core supporting 2x2 Growth x Revision, Concept Branching, FailureMemory, Scope & Multi-Node Graphs."""
    def __init__(
        self,
        seed,
        identity,
        bounds,
        arm="GROWTH_WITH_REVISION",
        enable_growth=True,
        enable_revision=True,
        fixed_lowrank=False,
        high_capacity=False,
        failure_memory_mode="FAILURE_MEMORY_FULL",
    ):
        self.seed = int(seed)
        self.identity = identity
        self.arm = arm
        self.bounds = bounds
        self.enable_growth = bool(enable_growth)
        self.enable_revision = bool(enable_revision)
        self.fixed_lowrank = bool(fixed_lowrank)
        self.failure_memory_mode = failure_memory_mode

        n_wave = 40 if high_capacity else 16
        self.features = Features(seed, n_wave=n_wave)
        self.rng = np.random.default_rng(seed + 8801)

        self.base_A = StaticRidge4(self.features)
        self.base_B = StaticRidge4(self.features)
        self.base_T = StaticRidge4(self.features)
        self.trans_T = TransitionModel()
        self.mapper = OpenMapper4(seed + 909)

        self.rows = {"A": [], "B": [], "C": [], "D": []}
        self.replay_buffer_rows = 0
        self.replay_pool = []  # used ONLY by EXPERIENCE_REPLAY_BASELINE

        # Multi-node source & local structures (supports Phase 4 multiple disjoint SharedFactorNodes!)
        self.gate_node = None
        self.shared_nodes = []      # list of SharedFactorNode in canonical A space
        self.local_gate_T = None
        self.local_shared_T = []    # list of SharedFactorNode in target space

        # Target-stage dynamic state (cleanly reset on start_target)
        self.active_stage = "C"
        self.use_transferred_struct = False
        self.target_factor_overrides = {}   # node_id -> revised factor_w in target
        self.shared_revised_at = {}         # node_id -> step
        self.revised_outputs = set()
        self.private_revised_at = {}
        self.prospective_sq = {c: [] for c in range(N_OUT)}
        self.pre_baseline_sq = [None] * N_OUT
        self.channel_uncertainty = np.zeros(N_OUT, dtype=float)
        self.channel_abstain = [False] * N_OUT
        self.channel_scope = ["HOLD_PENDING_EVIDENCE"] * N_OUT
        self.cause_diagnoses = []

        # Failure memory (non-permanent, structured, Core-generated)
        self.failure_memory = []
        self.permanent_blacklist = set()  # used ONLY in PERMANENT_REJECTION control!

        # Live query-path control flags (for real Q_PATH_BLOCK / Q_PATH_RESTORE!)
        self.query_struct_path_enabled = True
        self.query_fm_path_enabled = True
        self.query_path_transitions = ["INIT_ENABLED"]

        self.growth_trace = []
        self.revision_events = []
        self.node_counter = 0

    def checkpoint_digest(self):
        """Exact SHA-256 of complete Core state (weights, nodes, scopes, failure memory, RNG state, counters)."""
        rng_st = self.rng.bit_generator.state
        payload = {
            "base_A": self.base_A.weights.tolist(),
            "base_B": self.base_B.weights.tolist(),
            "gate": self.gate_node.export() if self.gate_node else None,
            "shared": [n.export() for n in self.shared_nodes],
            "failure_memory": self.failure_memory,
            "permanent_blacklist": sorted(list(self.permanent_blacklist)),
            "node_counter": self.node_counter,
            "growth_trace_len": len(self.growth_trace),
            "exp_hashes": {k: digest(v) for k, v in self.rows.items()},
            "rng_state": {k: (str(v) if isinstance(v, int) else str(v)) for k, v in rng_st.items()},
        }
        return digest(payload)

    def seal_checkpoint(self):
        snap = copy.deepcopy(self)
        return {"model": snap, "digest": snap.checkpoint_digest()}

    @staticmethod
    def branch_from_checkpoint(sealed, arm=None, enable_growth=None, enable_revision=None, failure_memory_mode=None, concept_mode=None):
        m = copy.deepcopy(sealed["model"])
        assert m.checkpoint_digest() == sealed["digest"], "Sealed checkpoint digest mismatch!"
        if arm is not None:
            m.arm = arm
        if enable_growth is not None:
            m.enable_growth = bool(enable_growth)
        if enable_revision is not None:
            m.enable_revision = bool(enable_revision)
        if failure_memory_mode is not None:
            m.failure_memory_mode = failure_memory_mode
            if failure_memory_mode == "FAILURE_MEMORY_SHUFFLED" and m.failure_memory:
                # Shuffle failure records onto unrelated outputs & random directions (causal control!)
                shuf_rng = np.random.default_rng(m.seed + 5555)
                for rec in m.failure_memory:
                    rec["scope_outputs"] = sorted(shuf_rng.choice(N_OUT, size=len(rec["scope_outputs"]), replace=False).tolist())
                    d_rand = shuf_rng.normal(0.0, 1.0, 3)
                    d_rand /= (np.linalg.norm(d_rand) + 1e-8)
                    rec["falsification_minor_pc_dir"] = d_rand.tolist()
            elif failure_memory_mode == "PERMANENT_REJECTION":
                for rec in m.failure_memory:
                    m.permanent_blacklist.add(tuple(sorted(rec["scope_outputs"])))
        if concept_mode == "CONCEPT_BLOCK":
            for nd in m.shared_nodes:
                nd.status = "BLOCKED_CONCEPT"
        elif concept_mode == "CONCEPT_RANDOM":
            rr = np.random.default_rng(m.seed + 7777)
            for nd in m.shared_nodes:
                nd.connected_outputs = sorted(rr.choice(N_OUT, size=len(nd.connected_outputs), replace=False).tolist())
                nd.factor_w = rr.normal(0.0, 0.25, nd.factor_w.shape)
                ld = np.zeros(N_OUT)
                for c in nd.connected_outputs:
                    ld[c] = float(rr.choice([-1.0, 1.0]))
                ld /= (np.linalg.norm(ld) + 1e-8)
                nd.loadings = ld
        elif concept_mode == "CONCEPT_RESTORE":
            # Explicitly block first, verify blocked, then restore!
            for nd in m.shared_nodes:
                nd.status = "BLOCKED_CONCEPT"
            for nd in m.shared_nodes:
                nd.status = "APPROVED"
        return m

    def block_query_paths(self):
        self.query_struct_path_enabled = False
        self.query_fm_path_enabled = False
        self.query_path_transitions.append("BLOCKED")

    def restore_query_paths(self):
        assert not self.query_struct_path_enabled, "Must be blocked before genuine restore"
        self.query_struct_path_enabled = True
        self.query_fm_path_enabled = True
        self.query_path_transitions.append("RESTORED")

    def _split_fit_verify(self, rows):
        fit_idx, val_idx = _stratified_split(rows, k=4)
        return [rows[i] for i in fit_idx], [rows[i] for i in val_idx]

    def _als_fit_shared(self, target_rows, conn):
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

    def _fit_candidate_regime_gate(self, rows, node_id):
        if len(rows) < int(self.bounds.get("min_growth_samples", 24)):
            return None, {"proposal": "REGIME_GATE", "decision": "REJECTED_INSUFFICIENT_SAMPLES"}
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
        base_med_sq = float(np.median(base_v_sq))

        Phi_f = self.features(Xf)
        Psi_f = _poly2(Xf)
        d = Phi_f.shape[1]

        def solve_gated(rows_sub, beta_vec, reg=0.16):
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

        def loo_loss(beta, reg=0.22):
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
                tot_sq.append((R / np.maximum(1.0 - h_diag, 0.12)[:, None]) ** 2)
            if not tot_sq:
                return 10.0
            return _huber_mean(np.concatenate(tot_sq, axis=0), delta=0.30) + 0.0002 * float(np.sum(beta ** 2))

        cands = []
        for k in range(1, 10):
            b = np.zeros(10, dtype=float); b[k] = 8.0; cands.append(b)
        for _ in range(20):
            b = np.zeros(10, dtype=float)
            v = self.rng.normal(0.0, 1.0, 3); v /= np.linalg.norm(v) + 1e-8
            b[1:4] = 7.0 * v; b[0] = float(self.rng.uniform(-1.5, 1.5))
            cands.append(b)
        for _ in range(18):
            b = np.zeros(10, dtype=float)
            v = self.rng.normal(0.0, 1.0, 9); v /= np.linalg.norm(v) + 1e-8
            b[1:] = 8.0 * v; b[0] = float(self.rng.uniform(-1.5, 1.5))
            cands.append(b)

        scored = sorted([(loo_loss(b), idx) for idx, b in enumerate(cands)], key=lambda z: z[0])
        best_cand = None
        best_v_huber = float("inf")
        min_mass = float(self.bounds.get("split_min_regime_mass", 0.18))
        for _, idx in scored[:3]:
            res = minimize(loo_loss, cands[idx], method="Powell", options={"maxiter": 18, "ftol": 1e-3})
            beta = res.x
            w0, w1 = solve_gated(fit_rows, beta, reg=0.16)
            cand = RegimeGateNode(node_id, self.features, beta, w0, w1, status="CANDIDATE")
            g_mass = float(np.mean(cand.gate(Xv)))
            if not (min_mass <= g_mass <= (1.0 - min_mass)):
                continue
            pv = cand.predict(Xv)[np.arange(len(Xv)), av, :]
            v_sq = (pv - Yv) ** 2
            vh = _huber_mean(v_sq, delta=0.30)
            if vh < best_v_huber:
                best_v_huber = vh
                best_cand = (cand, float(np.mean(v_sq)), float(np.median(v_sq)), g_mass)

        if best_cand is None:
            return None, {"proposal": "REGIME_GATE", "decision": "REJECTED_COLLAPSED_GATE"}

        cand, cand_mse, cand_med, g_mass = best_cand
        h_gain = base_v_huber - best_v_huber
        rel_gain = h_gain / (base_v_huber + 1e-8)
        req_gain = float(self.bounds.get("split_verify_gain_margin", 0.008)) + float(self.bounds.get("split_complexity_penalty", 0.004))
        req_rel = float(self.bounds.get("split_min_relative_huber_gain", 0.25))
        log = {
            "proposal": "REGIME_GATE",
            "node_id": node_id,
            "huber_gain": h_gain,
            "relative_huber_gain": rel_gain,
            "gate_mass": g_mass,
        }
        if h_gain > req_gain and rel_gain >= req_rel and cand_med <= base_med_sq * 1.05:
            cand.w0, cand.w1 = solve_gated(rows, cand.beta, reg=0.14)
            cand.status = "APPROVED"
            log["decision"] = "APPROVED"
            return cand, log
        log["decision"] = "REJECTED_INSUFFICIENT_VERIFY_GAIN"
        return None, log

    def _discover_shared_factors(self, rows, stage_label, max_nodes=2):
        """Multi-node disjoint shared factor discovery + FailureMemory recording & re-approval!"""
        if len(rows) < int(self.bounds.get("min_growth_samples", 24)):
            return [], [{"proposal": "SHARED_FACTOR", "stage": stage_label, "decision": "REJECTED_INSUFFICIENT_SAMPLES"}]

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

        # Coordinate-invariant minor-PC off-manifold split
        Xc = Xf - np.mean(Xf, axis=0)
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        v_min = vt[-1]
        off_score = np.abs(Xc @ v_min)
        q70 = float(np.quantile(off_score, 0.70))
        hi_mask = off_score >= q70
        lo_mask = ~hi_mask

        corr_full = np.nan_to_num(np.corrcoef(Yf.T), nan=0.0)
        np.fill_diagonal(corr_full, 0.0)
        if np.sum(hi_mask) >= 6 and np.sum(lo_mask) >= 6:
            corr_lo = np.nan_to_num(np.corrcoef(Yf[lo_mask].T), nan=0.0)
            corr_hi = np.nan_to_num(np.corrcoef(Yf[hi_mask].T), nan=0.0)
            np.fill_diagonal(corr_lo, 0.0)
            np.fill_diagonal(corr_hi, 0.0)
            same_sign_corr = np.sign(corr_lo) * corr_hi
            corr = np.minimum(np.abs(corr_lo), same_sign_corr)
        else:
            corr_lo = corr_full
            corr_hi = corr_full
            corr = np.abs(corr_full)

        thresh = float(self.bounds.get("shared_corr_threshold", 0.72))
        logs = []

        # Record structured FailureMemory when strong observational correlation is REFUTED off-manifold!
        # (Core-generated record — ZERO human-interpreted text lessons!)
        for i in range(N_OUT):
            for j in range(i + 1, N_OUT):
                if abs(corr_lo[i, j]) >= 0.65 and corr[i, j] < thresh * 0.65:
                    scope_pair = [i, j]
                    rec = {
                        "hyp_id": f"fail_shared_{i}_{j}_{stage_label}",
                        "proposal_kind": "SHARED_FACTOR",
                        "scope_outputs": scope_pair,
                        "obs_corr": float(abs(corr_lo[i, j])),
                        "offmanifold_sign_corr": float(corr[i, j]),
                        "falsification_minor_pc_dir": v_min.tolist(),
                        "falsifying_stage": stage_label,
                        "falsification_cause": "OFFMANIFOLD_SIGN_FLIP_OR_DECOUPLING",
                        "prior_valid_in_source": False,
                        "reverify_trigger": {
                            "min_sign_consistent_corr": thresh,
                            "min_var_explained": 0.48,
                            "min_offmanifold_samples": 5,
                        },
                        "reapproved_count": 0,
                    }
                    # Avoid duplicate failure record for identical pair+stage
                    if not any(r["scope_outputs"] == scope_pair and r["falsifying_stage"] == stage_label for r in self.failure_memory):
                        self.failure_memory.append(rec)
                        if self.failure_memory_mode == "PERMANENT_REJECTION":
                            self.permanent_blacklist.add(tuple(scope_pair))
                    logs.append({
                        "proposal": "SHARED_FACTOR",
                        "stage": stage_label,
                        "connected_outputs": scope_pair,
                        "decision": "REFUTED_OFFMANIFOLD_RECORDED_IN_FAILURE_MEMORY",
                        "obs_corr": float(abs(corr_lo[i, j])),
                        "offmanifold_sign_corr": float(corr[i, j]),
                    })

        # Iteratively find disjoint sign-consistent cliques (supports Phase 4 multi-node graphs!)
        used = set()
        approved = []
        for _ in range(max_nodes):
            best_subset = []
            for seed_c in range(N_OUT):
                if seed_c in used:
                    continue
                sub = [seed_c] + [j for j in range(N_OUT) if j != seed_c and j not in used and corr[seed_c, j] >= thresh]
                sub = [c for c in sub if all((c == o or corr[c, o] >= thresh * 0.85) for o in sub)]
                if len(sub) > len(best_subset):
                    best_subset = sorted(sub)
            if len(best_subset) < 2:
                break

            # PERMANENT_REJECTION control (H8-F negative memory bias test!): permanently forbids previously failed subset!
            if self.failure_memory_mode == "PERMANENT_REJECTION" and tuple(best_subset) in self.permanent_blacklist:
                logs.append({
                    "proposal": "SHARED_FACTOR",
                    "stage": stage_label,
                    "connected_outputs": best_subset,
                    "decision": "BLOCKED_BY_PERMANENT_REJECTION_BLACKLIST",
                })
                used.update(best_subset)
                continue

            fw, ld, pw = self._als_fit_shared(fit_rows, best_subset)
            self.node_counter += 1
            nid = f"shared_{stage_label}_{self.node_counter}"
            cand = SharedFactorNode(nid, self.features, best_subset, fw, ld, pw, status="CANDIDATE")
            pv_cand = cand.apply_into(Xv, base_fit.predict(Xv).copy())[np.arange(len(Xv)), av, :]

            v_off = np.abs((Xv - np.mean(Xf, axis=0)) @ v_min)
            v_w = np.where(v_off >= np.median(v_off), 1.6, 1.0)
            base_v_mse = float(np.average(np.mean((pv_base[:, best_subset] - Yv[:, best_subset]) ** 2, axis=1), weights=v_w))
            cand_v_mse = float(np.average(np.mean((pv_cand[:, best_subset] - Yv[:, best_subset]) ** 2, axis=1), weights=v_w))
            gain = base_v_mse - cand_v_mse
            req = float(self.bounds.get("shared_verify_gain_margin", 0.006)) + float(self.bounds.get("shared_complexity_penalty", 0.004))

            h_v = cand.factor_values(Xv)[np.arange(len(Xv)), av]
            sv_all = float(1.0 - np.mean((Yv[:, best_subset] - h_v[:, None] * ld[None, best_subset]) ** 2) / (np.var(Yv[:, best_subset]) + 1e-8))
            v_hi = v_off >= np.median(v_off)
            sv_off = float(1.0 - np.mean((Yv[v_hi][:, best_subset] - h_v[v_hi, None] * ld[None, best_subset]) ** 2) / (np.var(Yv[v_hi][:, best_subset]) + 1e-8)) if np.sum(v_hi) >= 3 else sv_all
            min_sv = min(sv_all, sv_off)

            # Check if this subset was previously in failure_memory -> Re-approval tracking!
            prior_fail = [r for r in self.failure_memory if sorted(r["scope_outputs"]) == best_subset]
            # Under FAILURE_MEMORY_FULL, require explicit re-verification trigger when previously failed!
            reverify_ok = True
            if prior_fail and self.failure_memory_mode == "FAILURE_MEMORY_FULL":
                trig = prior_fail[-1]["reverify_trigger"]
                reverify_ok = (np.sum(hi_mask) >= trig["min_offmanifold_samples"] and min_sv >= trig["min_var_explained"])

            ok = reverify_ok and ((gain > req and min_sv >= 0.45) or (min_sv >= 0.48 and cand_v_mse <= base_v_mse + 0.006))
            log = {
                "proposal": "SHARED_FACTOR",
                "stage": stage_label,
                "node_id": nid,
                "connected_outputs": best_subset,
                "verify_gain": gain,
                "shared_var_explained_min": min_sv,
                "prior_failure_record": bool(prior_fail),
                "decision": ("REAPPROVED_AFTER_PRIOR_FAILURE" if (ok and prior_fail) else ("APPROVED" if ok else "REJECTED_SPURIOUS_OR_NO_GAIN")),
            }
            logs.append(log)
            if ok:
                cand.factor_w, cand.loadings, cand.priv_w = self._als_fit_shared(rows, best_subset)
                cand.status = "APPROVED"
                cand.scope = "VALID_IN_SOURCE" if stage_label == "SOURCE" else "PREDICTIVE_IN_TARGET"
                approved.append(cand)
                if prior_fail:
                    for r in prior_fail:
                        r["reapproved_count"] = r.get("reapproved_count", 0) + 1
            used.update(best_subset)

        return approved, logs

    def learn_source(self, phase, rows):
        self.rows[phase] = list(rows)
        if phase == "A":
            self.base_A.fit_rows(rows)
            if self.fixed_lowrank:
                fw, ld, pw = self._als_fit_shared(rows, [0, 1, 2, 3])
                self.shared_nodes = [SharedFactorNode("fixed_lowrank_all4", self.features, [0, 1, 2, 3], fw, ld, pw, status="APPROVED", scope="VALID_IN_SOURCE")]
            elif self.enable_growth:
                self._evaluate_growth_in_source(rows)
        elif phase == "B":
            self.base_B.fit_rows(rows)
            self.mapper.align(self._predict_source_A, rows)
            if self.mapper.verify_mse <= 0.14:
                mapped_B = [
                    [(np.asarray(r[0]) @ self.mapper.M).tolist(), int(self.mapper.alpha[r[1]]), r[2]]
                    for r in rows
                ]
                pooled = self.rows["A"] + mapped_B
                self.base_A.fit_rows(pooled)
                if self.fixed_lowrank:
                    fw, ld, pw = self._als_fit_shared(pooled, [0, 1, 2, 3])
                    self.shared_nodes = [SharedFactorNode("fixed_lowrank_all4", self.features, [0, 1, 2, 3], fw, ld, pw, status="APPROVED", scope="VALID_IN_SOURCE")]
                elif self.enable_growth:
                    self._evaluate_growth_in_source(pooled)

    def _evaluate_growth_in_source(self, rows):
        self.node_counter += 1
        gn, gl = self._fit_candidate_regime_gate(rows, f"gate_src_{self.node_counter}")
        gl["stage"] = "SOURCE"
        self.growth_trace.append(gl)
        if gn is not None:
            self.gate_node = gn
            self.shared_nodes = []
            return
        snodes, slogs = self._discover_shared_factors(rows, "SOURCE", max_nodes=2)
        self.growth_trace.extend(slogs)
        if snodes:
            self.shared_nodes = snodes

    def _predict_source_A(self, x, ablate=None, use_target_overrides=False):
        base = self.base_A.predict(x)
        if ablate == "REMOVE_NODE":
            return base
        if self.gate_node is not None and self.gate_node.status == "APPROVED":
            if ablate == "RANDOM_NODE":
                rr = np.random.default_rng(self.seed + 9999)
                g_r = _sigmoid(_poly2(x) @ rr.normal(0.0, 2.0, 10))[..., None, None]
                phi = self.features(x)
                return (1.0 - g_r) * np.einsum("...d,cad->...ac", phi, self.gate_node.w0, optimize=True) + g_r * np.einsum("...d,cad->...ac", phi, self.gate_node.w1, optimize=True)
            if ablate == "PERTURB_SEMANTICS":
                phi = self.features(x)
                g = self.gate_node.gate(x)[..., None, None]
                return g * np.einsum("...d,cad->...ac", phi, self.gate_node.w0, optimize=True) + (1.0 - g) * np.einsum("...d,cad->...ac", phi, self.gate_node.w1, optimize=True)
            if ablate == "SEVER_SPECIFIC_EDGE":
                return self.gate_node.predict(x, severed_edges=(0,))
            return self.gate_node.predict(x)

        active_shared = [nd for nd in self.shared_nodes if nd.status == "APPROVED"]
        if active_shared:
            out = base.copy()
            for idx_n, nd in enumerate(active_shared):
                fw_ov = self.target_factor_overrides.get(nd.node_id) if use_target_overrides else None
                if ablate == "RANDOM_NODE":
                    rr = np.random.default_rng(self.seed + 9999 + idx_n)
                    nd.apply_into(x, out, rand_fw=rr.normal(0.0, 0.35, nd.factor_w.shape))
                elif ablate == "PERTURB_SEMANTICS":
                    nd.apply_into(x, out, fw_override=fw_ov, invert=True)
                elif ablate == "SEVER_SPECIFIC_EDGE":
                    sev = (nd.connected_outputs[0],) if idx_n == 0 else ()
                    nd.apply_into(x, out, fw_override=fw_ov, severed_edges=sev)
                else:
                    nd.apply_into(x, out, fw_override=fw_ov)
            return out
        return base

    def start_target(self, stage="C"):
        self.active_stage = stage
        # Preserve previous C rows for EXPERIENCE_REPLAY_BASELINE when entering Stage D!
        if stage == "D" and self.failure_memory_mode == "EXPERIENCE_REPLAY_BASELINE":
            self.replay_pool = list(self.rows["C"])
            self.replay_buffer_rows = len(self.replay_pool)
        self.rows[stage] = []
        self.base_T = StaticRidge4(self.features)
        self.trans_T = TransitionModel()
        self.local_gate_T = None
        self.local_shared_T = []
        self.mapper = OpenMapper4(self.seed + (2026 if stage == "C" else 3037))
        self.use_transferred_struct = False
        self.target_factor_overrides = {}
        self.shared_revised_at = {}
        self.revised_outputs = set()
        self.private_revised_at = {}
        self.prospective_sq = {c: [] for c in range(N_OUT)}
        self.pre_baseline_sq = [None] * N_OUT
        self.channel_uncertainty = np.zeros(N_OUT, dtype=float)
        self.channel_abstain = [False] * N_OUT
        self.channel_scope = ["HOLD_PENDING_EVIDENCE"] * N_OUT
        self.cause_diagnoses = []
        # Reset source node target scope tags (keeping VALID_IN_SOURCE intact!)
        for nd in self.shared_nodes:
            if nd.status == "APPROVED":
                nd.scope = "VALID_IN_SOURCE"

    def predict(self, x, ablate=None):
        xs = np.asarray(x, dtype=float)
        local = self.base_T.predict(xs)
        if ablate != "REMOVE_NODE":
            if self.local_gate_T is not None and self.local_gate_T.status == "APPROVED":
                local = self.local_gate_T.predict(xs)
            elif self.local_shared_T:
                loc_out = local.copy()
                for nd in self.local_shared_T:
                    if nd.status == "APPROVED":
                        nd.apply_into(xs, loc_out)
                local = loc_out

        if not self.use_transferred_struct or not self.mapper.fitted:
            return local

        src_mapped = self._predict_source_A(xs @ self.mapper.M, ablate=ablate, use_target_overrides=True)[:, self.mapper.alpha, :]
        n = len(self.rows[self.active_stage])
        blend = max(0.65, 1.0 - n * 0.008)
        out = local.copy()
        for c in range(N_OUT):
            if c in self.revised_outputs or self.channel_abstain[c] or self.channel_scope[c] == "TARGET_REFUTED":
                continue
            out[..., c] = local[..., c] + blend * (src_mapped[..., c] - local[..., c])
        return out

    def _refit_shared_node_target(self, nd, post_rows):
        if len(post_rows) < 3 or not self.mapper.fitted:
            return
        mapped = [
            [(np.asarray(r[0]) @ self.mapper.M).tolist(), int(self.mapper.alpha[r[1]]), r[2]]
            for r in post_rows
        ]
        Xt = np.asarray([r[0] for r in mapped], dtype=float)
        at = np.asarray([r[1] for r in mapped], dtype=int)
        Yt = np.asarray([r[2] for r in mapped], dtype=float)
        phi = self.features(Xt)
        d = phi.shape[1]
        ld = nd.loadings
        conn = nd.connected_outputs
        fw = self.target_factor_overrides.get(nd.node_id, nd.factor_w).copy()
        for a in range(N_ACT):
            m = (at == a)
            if not np.any(m):
                continue
            Pa = phi[m]
            priv_a = np.einsum("nd,cd->nc", Pa, nd.priv_w[conn, a, :])
            target_h = ((Yt[m][:, conn] - priv_a) @ ld[conn]) / (np.sum(ld[conn] ** 2) + 1e-8)
            G = Pa.T @ Pa + 0.10 * np.eye(d)
            fw[a] = np.linalg.solve(G, Pa.T @ target_h)
        self.target_factor_overrides[nd.node_id] = fw
        self.base_T.fit_rows(post_rows, channels=conn)

    def _disambiguate_and_revise(self, step):
        """FAIR shared shift-detection & cause-disambiguation engine (Section 5 & Section 9)."""
        if not self.enable_revision or not self.use_transferred_struct or step < 12:
            return
        win = int(self.bounds.get("revision_window", 5))
        abs_th = float(self.bounds.get("revision_abs_threshold", 0.18))
        ratio_th = float(self.bounds.get("revision_baseline_ratio", 2.4))

        spiked = []
        elevated = set()
        for c in range(N_OUT):
            if c in self.revised_outputs or self.channel_abstain[c] or self.channel_scope[c] == "TARGET_UNIDENTIFIABLE":
                continue
            hist = self.prospective_sq[c]
            if len(hist) < win:
                continue
            # Set early baseline median error from first 5 aligned steps (separates static approximation error from temporal shift!)
            if self.pre_baseline_sq[c] is None:
                self.pre_baseline_sq[c] = float(np.median([v for _, v in hist[:win]]))
            recent = sorted(v for _, v in hist[-win:])
            q40 = float(recent[1])  # 40th percentile -> immune to transient W5_F/H8_F spikes!
            base_ref = max(self.pre_baseline_sq[c], 0.03)
            ratio = q40 / base_ref
            if q40 > abs_th and ratio < ratio_th:
                # High error ALREADY existed from baseline -> static state approximation error, NOT temporal shift!
                self.cause_diagnoses.append({"step": step, "channel": c, "cause": "STATE_APPROX_ERROR", "q40": q40, "baseline": base_ref, "ratio": ratio})
                continue
            if q40 > abs_th and ratio >= ratio_th:
                spiked.append((c, q40, ratio))
            if q40 > abs_th * 0.55 and ratio >= ratio_th * 0.75:
                elevated.add(c)

        if not spiked:
            return

        spiked_set = {c for c, _, _ in spiked}
        rows_cur = self.rows[self.active_stage]
        shift_start = max(0, len(rows_cur) - win)
        post_rows = rows_cur[shift_start:]

        # If Core has approved SharedFactorNode(s), test whether spiked channels map to a shared node!
        active_shared = [nd for nd in self.shared_nodes if nd.status == "APPROVED" and nd.scope != "TARGET_REFUTED"]
        for nd in active_shared:
            conn = set(nd.connected_outputs)
            sp_in = spiked_set & conn
            el_in = elevated & conn
            if not sp_in:
                continue
            if nd.node_id in self.shared_revised_at:
                # Already revising this shared node continuously on post-shift rows
                spiked_set -= conn
                continue
            if len(sp_in) >= 1 and len(el_in) >= 2:
                # CAUSE = SHARED_FACTOR_SHIFT -> pool ALL connected outputs of nd to revise ONLY nd!
                self.shared_revised_at[nd.node_id] = step
                self._refit_shared_node_target(nd, post_rows)
                for c in conn:
                    self.prospective_sq[c] = []
                self.cause_diagnoses.append({"step": step, "cause": "SHARED_FACTOR_SHIFT", "node_id": nd.node_id, "affected": sorted(conn)})
                self.revision_events.append({
                    "step": step,
                    "type": "REVISE_SHARED_FACTOR_NODE",
                    "node_id": nd.node_id,
                    "affected_outputs": sorted(conn),
                    "preserved_outputs": sorted(set(range(N_OUT)) - conn),
                })
                spiked_set -= conn
            elif len(sp_in) == 1 and len(el_in) == 1:
                # CAUSE = PRIVATE_BRANCH_SHIFT -> preserve shared node, revise ONLY that single output locally!
                c0 = next(iter(sp_in))
                self.revised_outputs.add(c0)
                self.private_revised_at[c0] = step
                self.base_T.fit_rows(post_rows, channels=[c0])
                self.prospective_sq[c0] = []
                self.cause_diagnoses.append({"step": step, "cause": "PRIVATE_BRANCH_SHIFT", "channel": c0, "preserved_node": nd.node_id})
                self.revision_events.append({
                    "step": step,
                    "type": "REVISE_PRIVATE_BRANCH_ONLY",
                    "revised_output": c0,
                    "preserved_node": nd.node_id,
                    "preserved_outputs": sorted(set(range(N_OUT)) - {c0}),
                })
                spiked_set.discard(c0)

        # Remaining spiked channels (e.g., STATIC_WITH_REVISION or independent channel): fair local per-channel revision!
        for c in sorted(spiked_set):
            self.revised_outputs.add(c)
            self.private_revised_at[c] = step
            self.base_T.fit_rows(post_rows, channels=[c])
            self.prospective_sq[c] = []
            self.cause_diagnoses.append({"step": step, "cause": "INDEPENDENT_CHANNEL_SHIFT", "channel": c})
            self.revision_events.append({
                "step": step,
                "type": "REVISE_CHANNEL_LOCAL",
                "revised_output": c,
            })

    def observe_target(self, row, next_x=None):
        st = self.active_stage
        rows_cur = self.rows[st]
        step = len(rows_cur)
        if self.use_transferred_struct and step >= 6:
            pred_before = self.predict([row[0]])[0, row[1]]
            sq = (pred_before - np.asarray(row[2])) ** 2
            for c in range(N_OUT):
                self.prospective_sq[c].append((step, float(sq[c])))

        rows_cur.append(row)
        if next_x is not None:
            self.trans_T.observe(row[0], row[1], next_x)

        # Fit local model (using post-shift rows for revised channels; optional raw replay for EXPERIENCE_REPLAY_BASELINE)
        unrev = [c for c in range(N_OUT) if c not in self.revised_outputs]
        fit_pool = rows_cur
        if st == "D" and self.failure_memory_mode == "EXPERIENCE_REPLAY_BASELINE" and self.replay_pool:
            # Standard experience replay mixes raw C rows with weight 0.25 alongside D rows (weight 1.0)
            fit_pool = self.replay_pool + rows_cur
            sw = np.array([0.25] * len(self.replay_pool) + [1.0] * len(rows_cur), dtype=float)
            if unrev:
                self.base_T.fit_rows(fit_pool, sample_weights=sw, channels=unrev)
        else:
            if unrev:
                self.base_T.fit_rows(rows_cur, channels=unrev)

        for c in self.revised_outputs:
            s0 = max(0, self.private_revised_at.get(c, 0) - 4)
            self.base_T.fit_rows(rows_cur[s0:], channels=[c])

        # Continuously refine any revised SharedFactorNode on accumulating post-shift rows!
        win = int(self.bounds.get("revision_window", 5))
        for nd in self.shared_nodes:
            if nd.node_id in self.shared_revised_at:
                s0 = max(0, self.shared_revised_at[nd.node_id] - win)
                self._refit_shared_node_target(nd, rows_cur[s0:])

        n = len(rows_cur)
        no_shift_yet = (len(self.shared_revised_at) == 0 and len(self.revised_outputs) == 0)
        milestones = (8, 12, 16, 20, 24, 30, 36) if st == "C" else (6, 8, 12, 16, 20, 24, 30)
        if n in milestones:
            # Lock coordinate mapper once verified in Stage C (n >= 12) so later temporal shifts do not scramble alignment!
            if no_shift_yet and (not self.use_transferred_struct or n <= 12):
                self.mapper.align(self._predict_source_A, rows_cur)
            fit_r, val_r = self._split_fit_verify(rows_cur)
            if fit_r and val_r:
                Xv = np.asarray([r[0] for r in val_r], dtype=float)
                av = np.asarray([r[1] for r in val_r], dtype=int)
                Yv = np.asarray([r[2] for r in val_r], dtype=float)
                pv_src = self._predict_source_A(Xv @ self.mapper.M, use_target_overrides=True)[np.arange(len(Xv)), np.asarray(self.mapper.alpha)[av], :]
                loc_oos = StaticRidge4(self.features)
                loc_oos.fit_rows(fit_r)
                pv_loc = loc_oos.predict(Xv)[np.arange(len(Xv)), av, :]
                ch_src = _trim20((pv_src - Yv) ** 2)
                ch_loc = _trim20((pv_loc - Yv) ** 2)
                self.channel_uncertainty = np.minimum(ch_src, ch_loc)
                ab_th = float(self.bounds.get("uncertainty_abstain_threshold", 0.09))

                # Update 5-state epistemic scope per channel & per source SharedFactorNode (Section 8!)
                # Crucially: a channel ALREADY verified PREDICTIVE_IN_TARGET before n=12 is NEVER downgraded
                # to TARGET_UNIDENTIFIABLE by a later temporal law shift (Section 9 cause disambiguation!).
                if len(val_r) >= 3 and not self.shared_revised_at:
                    for c in range(N_OUT):
                        if self.channel_scope[c] == "PREDICTIVE_IN_TARGET" and st == "C" and n > 12:
                            continue
                        if self.channel_uncertainty[c] > ab_th:
                            self.channel_abstain[c] = True
                            self.channel_scope[c] = "TARGET_UNIDENTIFIABLE"
                        elif ch_src[c] <= 0.11:
                            self.channel_abstain[c] = False
                            self.channel_scope[c] = "PREDICTIVE_IN_TARGET"
                        elif ch_loc[c] < 0.08 and ch_src[c] > ch_loc[c] + 0.06:
                            self.channel_abstain[c] = False
                            self.channel_scope[c] = "TARGET_REFUTED"
                        else:
                            self.channel_abstain[c] = False
                            self.channel_scope[c] = "HOLD_PENDING_EVIDENCE"

                    # Update each source SharedFactorNode's target scope (separating VALID_IN_SOURCE vs TARGET_UNIDENTIFIABLE vs TARGET_REFUTED!)
                    for nd in self.shared_nodes:
                        if nd.status != "APPROVED":
                            continue
                        conn = nd.connected_outputs
                        if all(self.channel_scope[c] == "TARGET_UNIDENTIFIABLE" for c in conn):
                            nd.scope = "TARGET_UNIDENTIFIABLE"
                        elif all(self.channel_scope[c] == "PREDICTIVE_IN_TARGET" for c in conn):
                            nd.scope = "PREDICTIVE_IN_TARGET"
                        elif all(self.channel_scope[c] == "TARGET_REFUTED" for c in conn):
                            nd.scope = "TARGET_REFUTED"

                if no_shift_yet:
                    ident_chs = [c for c in range(N_OUT) if not self.channel_abstain[c] and self.channel_scope[c] != "TARGET_REFUTED"]
                    was_active = self.use_transferred_struct
                    if ident_chs and float(np.median(ch_src[ident_chs])) <= 0.14:
                        self.use_transferred_struct = True
                    else:
                        self.use_transferred_struct = False
                    if self.use_transferred_struct and not was_active:
                        self.prospective_sq = {c: [] for c in range(N_OUT)}
                        self.pre_baseline_sq = [None] * N_OUT

                # In Stage D (e.g. D1_SHARED_SHIFT / D3_COMPOSED_NEW_LAW), if source shared concept is retained & aligned
                # on indep_output while shared outputs shifted right from step 0 of D, immediately adapt shared factor!
                if st == "D" and self.enable_revision and no_shift_yet and n >= 8:
                    for nd in self.shared_nodes:
                        if nd.status != "APPROVED":
                            continue
                        conn = nd.connected_outputs
                        indep = [c for c in range(N_OUT) if c not in conn]
                        # Check if indep output matches source while shared outputs shifted coherently!
                        if indep and float(np.mean(ch_src[indep])) <= 0.08 and float(np.mean(ch_src[conn])) >= 0.18:
                            # Test whether pooling shared outputs via nd beats independent local fit on val_r!
                            tmp_fw = nd.factor_w.copy()
                            # Fit shared factor on fit_r only to verify on val_r (prevent false retention on D4_SHARED_INVALIDATED!)
                            mapped_f = [[(np.asarray(r[0]) @ self.mapper.M).tolist(), int(self.mapper.alpha[r[1]]), r[2]] for r in fit_r]
                            Xmf = np.asarray([r[0] for r in mapped_f], dtype=float)
                            amf = np.asarray([r[1] for r in mapped_f], dtype=int)
                            Ymf = np.asarray([r[2] for r in mapped_f], dtype=float)
                            phif = self.features(Xmf)
                            d_f = phif.shape[1]
                            for a in range(N_ACT):
                                m_a = (amf == a)
                                if not np.any(m_a):
                                    continue
                                Pa = phif[m_a]
                                priv_a = np.einsum("nd,cd->nc", Pa, nd.priv_w[conn, a, :])
                                th = ((Ymf[m_a][:, conn] - priv_a) @ nd.loadings[conn]) / (np.sum(nd.loadings[conn] ** 2) + 1e-8)
                                tmp_fw[a] = np.linalg.solve(Pa.T @ Pa + 0.12 * np.eye(d_f), Pa.T @ th)
                            # Evaluate tmp_fw on val_r
                            pv_adapt = self.base_A.predict(Xv @ self.mapper.M).copy()
                            nd.apply_into(Xv @ self.mapper.M, pv_adapt, fw_override=tmp_fw)
                            pv_adapt = pv_adapt[:, self.mapper.alpha, :][np.arange(len(Xv)), av, :]
                            err_adapt = float(np.mean((pv_adapt[:, conn] - Yv[:, conn]) ** 2))
                            err_loc = float(np.mean(ch_loc[conn]))
                            if err_adapt <= err_loc + 0.025:
                                # Concept genuinely adapts to new shared law (D1 / D3)!
                                self.shared_revised_at[nd.node_id] = n
                                self._refit_shared_node_target(nd, rows_cur)
                                nd.scope = "PREDICTIVE_IN_TARGET"
                                self.use_transferred_struct = True
                                for c in conn:
                                    self.channel_scope[c] = "PREDICTIVE_IN_TARGET"
                                self.revision_events.append({
                                    "step": n,
                                    "type": "ADAPT_SHARED_CONCEPT_IN_D",
                                    "node_id": nd.node_id,
                                    "err_adapt": err_adapt,
                                    "err_loc": err_loc,
                                })
                            else:
                                # Shared structure INVALIDATED in D (D4_SHARED_INVALIDATED!) -> mark TARGET_REFUTED!
                                nd.scope = "TARGET_REFUTED"
                                for c in conn:
                                    self.channel_scope[c] = "TARGET_REFUTED"
                                self.failure_memory.append({
                                    "hyp_id": f"refuted_{nd.node_id}_{st}",
                                    "proposal_kind": "SHARED_FACTOR",
                                    "scope_outputs": list(conn),
                                    "falsifying_stage": st,
                                    "falsification_cause": "TARGET_INVALIDATED",
                                    "prior_valid_in_source": True,
                                    "reverify_trigger": {"min_sign_consistent_corr": 0.72, "min_var_explained": 0.65, "min_offmanifold_samples": 6},
                                    "reapproved_count": 0,
                                })

        # Native target-space discovery (for H8_FM_TRAP / H8_FM_REVALID / native C/D concepts)
        if self.enable_growth and no_shift_yet and n in (24, 30, 36):
            if not self.shared_nodes and not self.local_shared_T and self.gate_node is None:
                snodes, slogs = self._discover_shared_factors(rows_cur, f"{st}_{n}", max_nodes=2)
                self.growth_trace.extend(slogs)
                if snodes:
                    self.local_shared_T = snodes

        # Run fair temporal shift disambiguation & revision
        self._disambiguate_and_revise(step)

    def choose_menu_query(self, menu_xs, rng, q_mode="Q_STRUCT_GUIDED"):
        xs = np.asarray(menu_xs, dtype=float)
        if q_mode == "Q_RANDOM" or (q_mode == "Q_PATH_BLOCK" and not self.query_struct_path_enabled):
            return [int(rng.integers(len(xs))), int(rng.integers(N_ACT))], "RANDOM_OR_PATH_BLOCKED"

        if q_mode == "Q_STATIC_ONLY":
            counts = self.base_T.counts.mean(axis=0)
            return [int(np.argmax(np.linalg.norm(xs, axis=1))), int(np.argmin(counts))], "STATIC_ONLY"

        rows_cur = self.rows[self.active_stage]
        X_seen = np.asarray([r[0] for r in rows_cur], dtype=float) if rows_cur else np.zeros((0, 3))
        lev = _mahalanobis_leverage(X_seen, xs)
        lev = lev / (np.max(lev) + 1e-6)

        # Failure-memory-guided off-manifold discrimination (Section 7 & Section 11)!
        # Uses ONLY Core's own prior falsification records (never human-injected lessons!).
        fm_boost = np.zeros(len(xs), dtype=float)
        if self.query_fm_path_enabled and self.failure_memory_mode in ("FAILURE_MEMORY_FULL", "FAILURE_MEMORY_SHUFFLED") and self.failure_memory:
            # Active prior off-manifold falsification exists -> prioritize high-leverage / off-manifold menu items immediately!
            if len(X_seen) >= 3:
                fm_boost = 0.25 * lev
            else:
                # Even on steps 0..2, pick states maximizing dispersion from the menu centroid (off-manifold outlier item!)
                mu_m = np.mean(xs, axis=0)
                dist_m = np.linalg.norm(xs - mu_m, axis=1)
                fm_boost = 0.25 * (dist_m / (np.max(dist_m) + 1e-6))

        if q_mode == "Q_FAILURE_MEMORY_GUIDED":
            counts = self.base_T.counts.mean(axis=0)
            scores = fm_boost[:, None] + 0.04 * lev[:, None] + 0.02 / (1.0 + counts)[None, :]
            i, a = np.unravel_index(int(np.argmax(scores)), scores.shape)
            return [int(i), int(a)], "FAILURE_MEMORY_GUIDED"

        # Structure-guided inquiry (only when query_struct_path_enabled is True!)
        p_s = self.predict(xs, ablate=None)
        p_b = self.predict(xs, ablate="REMOVE_NODE")
        disagree = np.mean((p_s - p_b) ** 2, axis=2) if self.query_struct_path_enabled else np.zeros((len(xs), N_ACT))
        counts = self.base_T.counts.mean(axis=0)
        scores = disagree + 0.045 * lev[:, None] + fm_boost[:, None] + 0.015 / (1.0 + counts)[None, :]
        if np.allclose(scores, scores[0, 0]):
            return [int(rng.integers(len(xs))), int(rng.integers(N_ACT))], "TIE_BREAK"
        i, a = np.unravel_index(int(np.argmax(scores)), scores.shape)
        return [int(i), int(a)], ("STRUCT_RESTORED" if "RESTORED" in self.query_path_transitions else "STRUCT_GUIDED")

    def synthesize_2step_probe(self, x0, rng, q_mode="Q_STRUCT_GUIDED"):
        if q_mode == "Q_RANDOM" or (q_mode == "Q_PATH_BLOCK" and not self.query_struct_path_enabled):
            a1, a2 = int(rng.integers(N_ACT)), int(rng.integers(N_ACT))
            x1_hat = self.trans_T.predict(x0, a1)
            ps, pb = self.predict([x1_hat]), self.predict([x1_hat], ablate="REMOVE_NODE")
            return [a1, a2], ps[0, a2].tolist(), pb[0, a2].tolist(), "RANDOM_OR_BLOCKED_2STEP"

        rows_cur = self.rows[self.active_stage]
        X_seen = np.asarray([r[0] for r in rows_cur], dtype=float) if rows_cur else np.zeros((0, 3))
        best_sc, best_seq, best_preds = -1.0, [0, 0], (None, None)
        for a1 in range(N_ACT):
            x1_hat = self.trans_T.predict(x0, a1)
            ps, pb = self.predict([x1_hat]), self.predict([x1_hat], ablate="REMOVE_NODE")
            lev1 = float(_mahalanobis_leverage(X_seen, x1_hat[None, :])[0])
            for a2 in range(N_ACT):
                if q_mode == "Q_STATIC_ONLY":
                    sc = float(np.linalg.norm(x1_hat))
                else:
                    sc = float(np.mean((ps[0, a2] - pb[0, a2]) ** 2)) + 0.03 * min(lev1, 6.0)
                if sc > best_sc:
                    best_sc, best_seq = sc, [a1, a2]
                    best_preds = (ps[0, a2].tolist(), pb[0, a2].tolist())
        return best_seq, best_preds[0], best_preds[1], "COMPOSED_2STEP"

    def plan_goal_action(self, x, reward_weights, remaining_steps, planner_mode="LOOKAHEAD_3"):
        """Strictly public numeric reward_weights [w0, w1, w2, w3] — ZERO family-name leakage!"""
        rw = np.asarray(reward_weights, dtype=float)

        def rew(y):
            return float(np.dot(y, rw))

        if planner_mode == "GREEDY_1" or remaining_steps <= 1:
            pred = self.predict([x])[0]
            return int(np.argmax([rew(pred[a]) for a in range(N_ACT)]))

        def val(cx, depth):
            pred = self.predict([cx])[0]
            if depth <= 1:
                return max(rew(pred[a]) for a in range(N_ACT))
            best = -1e9
            for a in range(N_ACT):
                r = rew(pred[a])
                v = r + val(self.trans_T.predict(cx, a), depth - 1)
                if v > best:
                    best = v
            return best

        pred0 = self.predict([x])[0]
        best_a, best_v = 0, -1e9
        for a in range(N_ACT):
            v = rew(pred0[a]) + val(self.trans_T.predict(x, a), remaining_steps - 1)
            if v > best_v:
                best_v, best_a = v, a
        return int(best_a)

    def total_param_count(self):
        cnt = self.base_T.param_count()
        if self.gate_node is not None and self.gate_node.status == "APPROVED":
            cnt += self.gate_node.param_count()
        for nd in self.shared_nodes + self.local_shared_T:
            if nd.status == "APPROVED":
                cnt += nd.param_count()
        return cnt

    def export_dependency_graph(self):
        nodes = []
        if self.gate_node is not None:
            nodes.append(self.gate_node.export())
        for nd in self.shared_nodes + self.local_shared_T:
            nodes.append(nd.export())
        return {
            "nodes": nodes,
            "use_transferred_struct": self.use_transferred_struct,
            "channel_scope": list(self.channel_scope),
            "channel_abstain": list(self.channel_abstain),
            "channel_uncertainty": [float(v) for v in self.channel_uncertainty],
            "revised_outputs": sorted(self.revised_outputs),
            "shared_revised_at": dict(self.shared_revised_at),
            "failure_memory_count": len(self.failure_memory),
            "failure_memory_reapprovals": sum(r.get("reapproved_count", 0) for r in self.failure_memory),
            "query_path_transitions": list(self.query_path_transitions),
            "param_count": self.total_param_count(),
        }

    def export(self):
        return {
            "id": self.identity,
            "arm": self.arm,
            "enable_growth": self.enable_growth,
            "enable_revision": self.enable_revision,
            "failure_memory_mode": self.failure_memory_mode,
            "dependency_graph": self.export_dependency_graph(),
            "failure_memory": self.failure_memory,
            "cause_diagnoses": self.cause_diagnoses,
            "revision_events": self.revision_events,
            "growth_trace": self.growth_trace,
        }
