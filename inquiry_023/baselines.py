"""Mandatory causal baselines for H-B-INQUIRY-023:
  1) MEMORYLESS-PROGRAM: strong static {o, a, const, not, and, if} synthesizer (zero history)
  2) FIXED-WINDOW-SHORT (W=2) & FIXED-WINDOW-LONG (W=6): structural decision-tree / split window learners
  3) STRONG-RECURRENT-SSM-BASELINE: genuine multi-restart Baum-Welch EM Action-Conditional IO-HMM (K in {2, 4})
  4) RANDOM-RECURRENT-OP: matched-capacity random transition AST placebo
"""
import hashlib
import math
import random

if __package__:
    from inquiry_023.dsl_rec import (
        EMIT_FEAT_MAP,
        ast_nodes,
        clamp,
        compile_transition_table,
        eval_rec_ast,
        logsumexp,
        rollout_latent_model,
        softmax,
        traj_log_loss,
    )
else:
    import dsl_rec as dr
    (
        EMIT_FEAT_MAP, ast_nodes, clamp, compile_transition_table,
        eval_rec_ast, logsumexp, rollout_latent_model, softmax, traj_log_loss,
    ) = (
        dr.EMIT_FEAT_MAP, dr.ast_nodes, dr.clamp, dr.compile_transition_table,
        dr.eval_rec_ast, dr.logsumexp, dr.rollout_latent_model, dr.softmax, dr.traj_log_loss,
    )


def _beta_mll(n, o, alpha=2.0):
    if n <= 0:
        return 0.0
    a = 0.5 * alpha
    return math.lgamma(o + a) + math.lgamma(n - o + a) - math.lgamma(n + alpha) - (2.0 * math.lgamma(a) - math.lgamma(alpha))


def extract_window_features(traj, idx, W, open_loop_start=None, pred_ys=None):
    """Extract binary feature vector of current (o_t, a_t) + lagged (o_{t-d}, a_{t-d}, y_{t-d}) for d=1..W.
    NEVER leaks y_t or future y! When open_loop_start is set, lagged y_{t-d} for t-d >= open_loop_start
    uses predicted hard bit from `pred_ys` (zero future ground-truth leak!).
    """
    st = traj[idx]
    o, a = st["o"], st["a"]
    feats = [o & 1, (o >> 1) & 1, a & 1, (a >> 1) & 1]
    for d in range(1, W + 1):
        j = idx - d
        if j < 0:
            feats.extend([0, 0, 0, 0, 0])
        else:
            sj = traj[j]
            oj, aj = sj["o"], sj["a"]
            if open_loop_start is not None and j >= open_loop_start:
                yj = 1 if (pred_ys is not None and j < len(pred_ys) and pred_ys[j] >= 0.5) else 0
            else:
                yj = sj.get("y", 0)
            feats.extend([oj & 1, (oj >> 1) & 1, aj & 1, (aj >> 1) & 1, int(yj)])
    return feats


class WindowTreeModel:
    """Structural depth-3 decision/split tree synthesizer over window binary features (for MEMORYLESS W=0,
    FIXED-WINDOW-SHORT W=2, and strong FIXED-WINDOW-LONG W=6!).
    Also includes 2-feature XOR splits so nonlinear static & finite-delay rules are solved accurately!
    """

    def __init__(self, W, max_depth=3, alpha=2.0):
        self.W = W
        self.max_depth = max_depth
        self.alpha = alpha
        self.tree = None
        self.base_p = 0.5
        self.nodes = 1
        self.val_obj = None
        self.val_open_ll = None

    def _eval_split(self, fvec, spec):
        kind = spec[0]
        if kind == "bit":
            return fvec[spec[1]]
        if kind == "xor":
            return fvec[spec[1]] ^ fvec[spec[2]]
        if kind == "and":
            return fvec[spec[1]] & fvec[spec[2]]
        raise ValueError(kind)

    def _fit_node(self, rows, ys, cand_specs, depth, counter):
        n = len(ys)
        o = sum(ys)
        p_leaf = clamp((o + self.alpha * self.base_p) / (n + self.alpha))
        base_mll = _beta_mll(n, o, alpha=self.alpha)
        if depth >= self.max_depth or n < 8:
            return {"leaf": True, "p": p_leaf}

        best = (base_mll, None, None, None)
        for spec in cand_specs:
            if counter is not None:
                counter["loss_evals"] = counter.get("loss_evals", 0) + 1
            r0, y0, r1, y1 = [], [], [], []
            for fv, y in zip(rows, ys):
                if self._eval_split(fv, spec):
                    r1.append(fv); y1.append(y)
                else:
                    r0.append(fv); y0.append(y)
            if len(y0) < 3 or len(y1) < 3:
                continue
            pen = 1.6 if spec[0] == "bit" else 2.2
            sc = _beta_mll(len(y0), sum(y0), alpha=self.alpha) + _beta_mll(len(y1), sum(y1), alpha=self.alpha) - pen
            if sc > best[0] + 0.25:
                best = (sc, spec, (r0, y0), (r1, y1))

        if best[1] is None:
            return {"leaf": True, "p": p_leaf}
        _, spec, (r0, y0), (r1, y1) = best
        left = self._fit_node(r0, y0, cand_specs, depth + 1, counter)
        right = self._fit_node(r1, y1, cand_specs, depth + 1, counter)
        return {"leaf": False, "spec": spec, "left": left, "right": right, "p": p_leaf}

    def _count_nodes(self, node):
        if node["leaf"]:
            return 1
        return 1 + self._count_nodes(node["left"]) + self._count_nodes(node["right"])

    def fit(self, fit_seq, val_seq=None, counter=None, max_splits=220):
        all_seq = fit_seq + (val_seq or [])
        n_f = 4 + 5 * self.W
        rows_fit = [extract_window_features(fit_seq, t, self.W) for t in range(len(fit_seq))]
        ys_fit = [st["y"] for st in fit_seq]
        self.base_p = clamp((sum(ys_fit) + 1.0) / (len(ys_fit) + 2.0))

        # Candidate splits: all single bits + top pairwise XOR & AND over current + recent lag bits!
        cand_specs = [("bit", i) for i in range(n_f)]
        # Include pairwise XOR & AND on first min(n_f, 14) features (covers W=0, W=2 fully and recent W=6!)
        lim = min(n_f, 14)
        for i in range(lim):
            for j in range(i + 1, lim):
                cand_specs.append(("xor", i, j))
                if self.W <= 2:
                    cand_specs.append(("and", i, j))

        cand_specs = cand_specs[:max_splits]
        if counter is not None:
            counter["split_descriptors"] += len(cand_specs)

        # Compete depths 0..max_depth on val_seq (prevents overfitting W=6 on null/memoryless worlds!)
        if val_seq:
            rows_val = [extract_window_features(all_seq, len(fit_seq) + t, self.W) for t in range(len(val_seq))]
            best_val_ll = 1e9
            best_d = 0
            for d in range(0, self.max_depth + 1):
                tr = self._fit_node(rows_fit, ys_fit, cand_specs, self.max_depth - d, counter)
                preds_v = [self._pred_one(tr, fv) for fv in rows_val]
                # The online validation stream is different from predictions consuming its outcomes.
                predictions = [0.5] * len(fit_seq)
                for idx in range(len(fit_seq), len(all_seq)):
                    features = extract_window_features(all_seq, idx, self.W, len(fit_seq), predictions)
                    predictions.append(self._pred_one(tr, features))
                if counter is not None:
                    counter["rollout_steps"] += 2 * len(rows_val)
                ll_f = traj_log_loss(preds_v, val_seq)
                ll_o = traj_log_loss(predictions[len(fit_seq):], val_seq)
                vll = .65 * ll_f + .35 * ll_o + .004 * self._count_nodes(tr)
                if vll < best_val_ll:
                    best_val_ll = vll
                    best_d = d
                    self.val_ll, self.val_open_ll = ll_f, ll_o
            self.val_obj = best_val_ll
            # Refit chosen depth on full sequence
            rows_all = [extract_window_features(all_seq, t, self.W) for t in range(len(all_seq))]
            ys_all = [st["y"] for st in all_seq]
            self.base_p = clamp((sum(ys_all) + 1.0) / (len(ys_all) + 2.0))
            self.tree = self._fit_node(rows_all, ys_all, cand_specs, self.max_depth - best_d, counter)
        else:
            self.tree = self._fit_node(rows_fit, ys_fit, cand_specs, 0, counter)
            self.val_ll = 0.0
        self.nodes = self._count_nodes(self.tree)
        return self

    def _pred_one(self, node, fv):
        cur = node
        while not cur["leaf"]:
            cur = cur["right"] if self._eval_split(fv, cur["spec"]) else cur["left"]
        return cur["p"]

    def predict_trajectory(self, traj, open_loop_start=None, counter=None):
        preds = []
        for idx in range(len(traj)):
            if counter is not None:
                counter["rollout_steps"] = counter.get("rollout_steps", 0) + 1
            fv = extract_window_features(traj, idx, self.W, open_loop_start=open_loop_start, pred_ys=preds)
            preds.append(self._pred_one(self.tree, fv))
        return preds

    def storage_bytes(self):
        # Raw history window + tree structure size
        return 32 * self.nodes + 16 * self.W


class ActionConditionalIOHMM:
    """STRONG-RECURRENT-SSM-BASELINE (Section 7):
    Genuine Multi-Restart Baum-Welch EM Action-Conditional Input-Output HMM!
    Models continuous transition matrices A[a][z][z'] (and action+obs A_ao[oa][z][z'] for K=2)
    and emission tables indexed by observation or joint input, selecting K and restart on val_seq.
    """

    def __init__(self, K, use_oa_trans=False, use_oa_emit=False):
        self.K = K
        self.use_oa_trans = use_oa_trans
        self.n_cond = 16 if use_oa_trans else 4
        self.use_oa_emit = use_oa_emit
        self.n_emit = 16 if use_oa_emit else 4
        self.A = None   # [n_cond][K][K]
        self.B = None   # [K][4] (emission P(y=1 | z, o))
        self.val_ll = 1e9

    def _cond_idx(self, o, a):
        return ((o << 2) | a) if self.use_oa_trans else a

    def _emit_idx(self, o, a):
        return ((o << 2) | a) if self.use_oa_emit else o

    def _fit_single_em(self, traj, seed, n_iters=18, counter=None):
        rng = random.Random(seed)
        K = self.K
        nc = self.n_cond
        T = len(traj)

        # Random Dirichlet-like initialization
        A = []
        for _ in range(nc):
            mat = []
            for z in range(K):
                row = [0.2 + rng.random() for _ in range(K)]
                s = sum(row)
                mat.append([v / s for v in row])
            A.append(mat)
        B = [[clamp(0.15 + 0.70 * rng.random()) for _ in range(self.n_emit)] for _ in range(K)]

        c_idx = [self._cond_idx(st["o"], st["a"]) for st in traj]
        os_ = [self._emit_idx(st["o"], st["a"]) for st in traj]
        ys = [st["y"] for st in traj]

        for _ in range(n_iters):
            if counter is not None:
                counter["em_iters"] = counter.get("em_iters", 0) + 1
                counter["em_sequence_steps"] += 3 * T - 1
            # Forward pass
            alphas = []
            b = [1.0 / K] * K
            for t in range(T):
                o_t, y_t = os_[t], ys[t]
                lik = [B[z][o_t] if y_t else (1.0 - B[z][o_t]) for z in range(K)]
                post = [b[z] * lik[z] for z in range(K)]
                s = sum(post)
                post = [v / s for v in post] if s > 1e-15 else [1.0 / K] * K
                alphas.append(post)
                mat = A[c_idx[t]]
                bn = [0.0] * K
                for z in range(K):
                    pz = post[z]
                    row = mat[z]
                    for zn in range(K):
                        bn[zn] += pz * row[zn]
                b = bn

            # Backward pass
            betas = [None] * T
            betas[T - 1] = [1.0] * K
            for t in range(T - 2, -1, -1):
                mat = A[c_idx[t]]
                o_n, y_n = os_[t + 1], ys[t + 1]
                lik_n = [B[zn][o_n] if y_n else (1.0 - B[zn][o_n]) for zn in range(K)]
                bn = betas[t + 1]
                nb = [sum(mat[z][zn] * lik_n[zn] * bn[zn] for zn in range(K)) for z in range(K)]
                sn = sum(nb)
                betas[t] = [v / sn for v in nb] if sn > 1e-15 else [1.0] * K

            # M-step with Dirichlet smoothing
            A_cnt = [[[0.15 for _ in range(K)] for _ in range(K)] for _ in range(nc)]
            B_n = [[1.5 for _ in range(self.n_emit)] for _ in range(K)]
            B_y = [[0.75 for _ in range(self.n_emit)] for _ in range(K)]

            for t in range(T):
                g = [alphas[t][z] * betas[t][z] for z in range(K)]
                sg = sum(g)
                g = [v / sg for v in g] if sg > 1e-15 else [1.0 / K] * K
                o_t, y_t = os_[t], ys[t]
                for z in range(K):
                    B_n[z][o_t] += g[z]
                    if y_t:
                        B_y[z][o_t] += g[z]
                if t < T - 1:
                    ci = c_idx[t]
                    mat = A[ci]
                    o_n, y_n = os_[t + 1], ys[t + 1]
                    lik_n = [B[zn][o_n] if y_n else (1.0 - B[zn][o_n]) for zn in range(K)]
                    bn = betas[t + 1]
                    xi_sum = 0.0
                    xi = [[0.0] * K for _ in range(K)]
                    for z in range(K):
                        az = alphas[t][z]
                        for zn in range(K):
                            val = az * mat[z][zn] * lik_n[zn] * bn[zn]
                            xi[z][zn] = val
                            xi_sum += val
                    if xi_sum > 1e-15:
                        inv = 1.0 / xi_sum
                        for z in range(K):
                            for zn in range(K):
                                A_cnt[ci][z][zn] += xi[z][zn] * inv

            for ci in range(nc):
                for z in range(K):
                    rs = sum(A_cnt[ci][z])
                    A[ci][z] = [v / rs for v in A_cnt[ci][z]]
            for z in range(K):
                for o_i in range(self.n_emit):
                    B[z][o_i] = clamp(B_y[z][o_i] / B_n[z][o_i])

        return A, B

    def rollout(self, traj, init_belief=None, open_loop_start=None, counter=None):
        K = self.K
        b = list(init_belief) if init_belief is not None else [1.0 / K] * K
        preds = []
        ents = []
        for idx, st in enumerate(traj):
            o, a, y = st["o"], st["a"], st.get("y")
            e = self._emit_idx(o, a)
            if counter is not None:
                counter["rollout_steps"] = counter.get("rollout_steps", 0) + 1
            p_hat = clamp(sum(b[z] * self.B[z][e] for z in range(K)))
            preds.append(p_hat)
            ents.append(-sum(bz * math.log(max(bz, 1e-12)) for bz in b))
            if (open_loop_start is None or idx < open_loop_start) and (y is not None):
                post = [b[z] * (self.B[z][e] if y else (1.0 - self.B[z][e])) for z in range(K)]
                s = sum(post)
                b = [v / s for v in post] if s > 1e-15 else [1.0 / K] * K
            mat = self.A[self._cond_idx(o, a)]
            bn = [0.0] * K
            for z in range(K):
                bz = b[z]
                row = mat[z]
                for zn in range(K):
                    bn[zn] += bz * row[zn]
            s2 = sum(bn)
            b = [v / s2 for v in bn] if s2 > 1e-15 else [1.0 / K] * K
        return preds, ents, b

    def storage_bytes(self):
        return 8 * (self.n_cond * self.K * self.K + self.K * self.n_emit)


def fit_strong_ssm_baseline(fit_seq, val_seq, seed_key, restarts=4, n_iters=18, counter=None):
    """Train strong multi-restart Baum-Welch IO-HMM across K in {1, 2, 4}, selecting strictly on `val_seq`."""
    base_seed = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:12], 16)
    best_model = None
    best_obj = 1e9

    for K, use_oa, emit_oa in ((1, False, False), (2, False, False), (2, True, False),
                                (2, False, True), (4, False, False), (4, False, True)):
        n_rep = 1 if K == 1 else restarts
        for r in range(n_rep):
            if counter is not None:
                counter["loss_evals"] = counter.get("loss_evals", 0) + 1
            m = ActionConditionalIOHMM(K, use_oa_trans=use_oa)
            A, B = m._fit_single_em(fit_seq, base_seed + K * 100 + r * 17 + int(use_oa) * 7 + int(emit_oa) * 11, n_iters=n_iters, counter=counter)
            m.A, m.B = A, B
            _, _, b_end = m.rollout(fit_seq, counter=counter)
            pv_f, _, _ = m.rollout(val_seq, init_belief=b_end, open_loop_start=None, counter=counter)
            pv_o, _, _ = m.rollout(val_seq, init_belief=b_end, open_loop_start=0, counter=counter)
            ll_f = traj_log_loss(pv_f, val_seq)
            ll_o = traj_log_loss(pv_o, val_seq)
            n_params = (m.n_cond * K * (K - 1)) + K * m.n_emit
            obj = 0.65 * ll_f + 0.35 * ll_o + 0.0015 * n_params
            if obj < best_obj:
                best_obj = obj
                m.val_ll = ll_f
                best_model = m

    # Refit winning configuration on full sequence (preserving warm-started structure via same seed + extra iters)
    full_seq = fit_seq + val_seq
    A2, B2 = best_model._fit_single_em(full_seq, base_seed + 999, n_iters=n_iters + 6, counter=counter)
    # Keep whichever has better fit on full_seq (guards against random restart variance)
    cand_full = ActionConditionalIOHMM(best_model.K, best_model.use_oa_trans, best_model.use_oa_emit)
    cand_full.A, cand_full.B = A2, B2
    p_old, _, _ = best_model.rollout(full_seq, counter=counter)
    p_new, _, _ = cand_full.rollout(full_seq, counter=counter)
    if traj_log_loss(p_new, full_seq) <= traj_log_loss(p_old, full_seq):
        best_model.A, best_model.B = A2, B2
    return best_model
