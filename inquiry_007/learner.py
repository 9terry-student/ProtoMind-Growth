"""Separate development structural learner & factored actuation model for H-B-INQUIRY-007.

Does NOT modify world_discovery_b/core.py.
Uses a FIXED candidate subset grammar (all subsets of size <= 3 + FULL_CELL) shared identically
across Q-STRUCT, A-STRUCT, Q-PLACEBO, R-STRUCT, Q-FIXED, and A-FIXED.
"""
import itertools
import math
import numpy as np


def build_masks(n_sensors, max_order=3, include_full=True):
    order = min(max_order, n_sensors)
    masks = [m for d in range(order + 1) for m in itertools.combinations(range(n_sensors), d)]
    full = tuple(range(n_sensors))
    if include_full and full not in masks:
        masks.append(full)
    return masks


class StructuralSubsetLearner:
    """Per-action Bayesian Model Averaging over a fixed subset partition grammar.

    Exact conjugate Beta(alpha, alpha) sequential log-marginal likelihood with Occam complexity prior,
    exact BLAS-vectorized 1-step whole-panel VoI_1, and analytical cross-cell spillover residual estimator.
    """

    def __init__(self, n_sensors, n_actions=4, cfg=None):
        cfg = cfg or {}
        self.k = int(n_sensors)
        self.n_actions = int(n_actions)
        self.n_ctx = 1 << self.k
        self.max_order = int(cfg.get("max_subset_order", 3))
        self.include_full = bool(cfg.get("include_full_cell", True))
        self.occam = float(cfg.get("occam_penalty_per_sensor", 0.7))
        self.full_extra = float(cfg.get("full_cell_penalty_extra", 1.2))
        self.alpha = float(cfg.get("beta_prior", 0.5))
        self.temp = float(cfg.get("evidence_temp", 0.5))

        self.masks = build_masks(self.k, self.max_order, self.include_full)
        self.n_masks = len(self.masks)
        self.has_separate_full = self.include_full and (self.k > self.max_order)
        self.n_struct_masks = self.n_masks - 1 if self.has_separate_full else self.n_masks

        # Occam complexity prior offset (log prior)
        prior = []
        for mi, m in enumerate(self.masks):
            pen = -self.occam * len(m)
            if self.has_separate_full and mi == self.n_masks - 1:
                pen -= self.full_extra
            prior.append(pen)
        self.prior = np.array(prior, dtype=np.float64)

        # Precompute context bit matrix & mask key lookup structures
        self.ctx_bits = np.array(
            [[(c >> (self.k - 1 - j)) & 1 for j in range(self.k)] for c in range(self.n_ctx)],
            dtype=np.int32,
        )
        self.key_ids = np.zeros((self.n_ctx, self.n_masks), dtype=np.int32)
        offsets = []
        cur = 0
        for mi, mask in enumerate(self.masks):
            if mask:
                val = np.zeros(self.n_ctx, dtype=np.int32)
                for bit_idx in mask:
                    val = (val << 1) | self.ctx_bits[:, bit_idx]
                self.key_ids[:, mi] = val
            if mi < self.n_struct_masks:
                offsets.append(cur)
                cur += 1 << len(mask)

        self.key_offsets = offsets
        self.tot_struct_keys = cur
        self.flat_key_idx = np.zeros((self.n_ctx, self.n_struct_masks), dtype=np.int32)
        self.I_ind = np.zeros((self.n_ctx, self.tot_struct_keys), dtype=np.float64)
        for mi in range(self.n_struct_masks):
            fidx = offsets[mi] + self.key_ids[:, mi]
            self.flat_key_idx[:, mi] = fidx
            self.I_ind[np.arange(self.n_ctx), fidx] = 1.0
        self.I_T = np.ascontiguousarray(self.I_ind.T)
        self.row_idx = np.arange(self.n_ctx)[:, None]
        self.mask_coverage_frac = np.array(
            [(1 << (self.k - len(m))) / float(self.n_ctx) for m in self.masks],
            dtype=np.float64,
        )

        # Per-action mutable state
        self.tables = [[{} for _ in range(self.n_masks)] for _ in range(self.n_actions)]
        self.evidence = np.zeros((self.n_actions, self.n_masks), dtype=np.float64)
        self.N_mat = np.zeros((self.n_actions, self.n_ctx, self.n_masks), dtype=np.int32)
        self.O_mat = np.zeros((self.n_actions, self.n_ctx, self.n_masks), dtype=np.int32)
        self.P_mat = np.full((self.n_actions, self.n_ctx, self.n_masks), 0.5, dtype=np.float64)
        self.cell_visits = np.zeros((self.n_ctx, self.n_actions), dtype=np.int32)
        self.total_observations = 0

        # Caches & compute counters
        self._voi_cache = [None] * self.n_actions
        self._voi_struct_cache = [None] * self.n_actions
        self._D_buf = np.zeros((self.n_ctx, self.tot_struct_keys), dtype=np.float64)
        self.candidate_evals = 0

    def clone(self):
        """Isolated deep copy of learner state for counterfactual rollouts."""
        other = StructuralSubsetLearner.__new__(StructuralSubsetLearner)
        # Share immutable precomputed structural tables
        for attr in (
            "k", "n_actions", "n_ctx", "max_order", "include_full", "occam", "full_extra",
            "alpha", "temp", "masks", "n_masks", "has_separate_full", "n_struct_masks",
            "prior", "ctx_bits", "key_ids", "key_offsets", "tot_struct_keys",
            "flat_key_idx", "I_ind", "I_T", "row_idx", "mask_coverage_frac",
        ):
            setattr(other, attr, getattr(self, attr))
        other.tables = [[dict(t) for t in act_t] for act_t in self.tables]
        other.evidence = self.evidence.copy()
        other.N_mat = self.N_mat.copy()
        other.O_mat = self.O_mat.copy()
        other.P_mat = self.P_mat.copy()
        other.cell_visits = self.cell_visits.copy()
        other.total_observations = self.total_observations
        other._voi_cache = [None if v is None else v.copy() for v in self._voi_cache]
        other._voi_struct_cache = [None if v is None else v.copy() for v in self._voi_struct_cache]
        other._D_buf = np.zeros((self.n_ctx, self.tot_struct_keys), dtype=np.float64)
        other.candidate_evals = self.candidate_evals
        return other

    def weights(self, action):
        logits = self.temp * (self.evidence[action] + self.prior)
        logits = logits - float(np.max(logits))
        ex = np.exp(logits)
        return ex / float(np.sum(ex))

    def all_weights(self):
        return [self.weights(a) for a in range(self.n_actions)]

    def predict_action(self, action):
        w = self.weights(action)
        return self.P_mat[action] @ w

    def predict_cell(self, ctx_idx, action):
        w = self.weights(action)
        return float(np.dot(w, self.P_mat[action, ctx_idx]))

    def predict_grid(self):
        """Return [n_ctx][n_actions] list of mixture predictions."""
        cols = [self.predict_action(a) for a in range(self.n_actions)]
        arr = np.stack(cols, axis=1)
        return arr.tolist()

    def observe(self, ctx_idx, action, bit):
        bit_i = int(bit)
        w_before = self.weights(action).tolist()
        p_row = self.P_mat[action, ctx_idx]
        like = p_row if bit_i else (1.0 - p_row)
        self.evidence[action] += np.log(np.clip(like, 1e-12, 1.0))

        # Update sparse tables and cached matrices for all matching contexts
        key_row = self.key_ids[ctx_idx]
        N_a = self.N_mat[action]
        O_a = self.O_mat[action]
        P_a = self.P_mat[action]
        t_a = self.tables[action]
        for mi in range(self.n_masks):
            key = int(key_row[mi])
            n, ones = t_a[mi].get(key, (0, 0))
            n_new = n + 1
            o_new = ones + bit_i
            t_a[mi][key] = (n_new, o_new)
            p_new = (o_new + self.alpha) / (n_new + 2.0 * self.alpha)
            if self.has_separate_full and mi == self.n_masks - 1:
                N_a[ctx_idx, mi] = n_new
                O_a[ctx_idx, mi] = o_new
                P_a[ctx_idx, mi] = p_new
            else:
                match = self.key_ids[:, mi] == key
                N_a[match, mi] = n_new
                O_a[match, mi] = o_new
                P_a[match, mi] = p_new

        self.cell_visits[ctx_idx, action] += 1
        self.total_observations += 1
        self._voi_cache[action] = None
        self._voi_struct_cache[action] = None
        w_after = self.weights(action).tolist()
        return w_before, w_after

    def expected_voi_1(self, action):
        """Exact 1-step expected whole-panel Brier reduction (averaged over all 4 * 2^K cells)
        when probing (c, action), using exact BLAS vectorization.
        """
        if self._voi_cache[action] is not None:
            return self._voi_cache[action]

        self.candidate_evals += self.n_ctx * self.n_masks
        P = self.P_mat[action]          # (N, M)
        N_a = self.N_mat[action]        # (N, M)
        O_a = self.O_mat[action]        # (N, M)
        ev = self.evidence[action]      # (M,)
        w = self.weights(action)        # (M,)
        p_bar = P @ w                   # (N,)

        voi = np.zeros(self.n_ctx, dtype=np.float64)
        voi_struct = np.zeros(self.n_ctx, dtype=np.float64)
        D_keys = self._D_buf
        diag_idx = np.arange(self.n_ctx)
        inv_panel = 1.0 / float(self.n_actions * self.n_ctx)

        for y in (0, 1):
            prob_y = p_bar if y else (1.0 - p_bar)
            like = np.clip(P if y else (1.0 - P), 1e-12, 1.0)
            lg = self.temp * (ev[None, :] + np.log(like) + self.prior[None, :])
            lg -= np.max(lg, axis=1, keepdims=True)
            w_y = np.exp(lg)
            w_y /= np.sum(w_y, axis=1, keepdims=True)
            dw = w_y - w[None, :]
            A = dw @ P.T  # (N, N): exact global model-weight shift across all 2^K contexts
            voi_struct += prob_y * (np.sum(A * A, axis=1) * inv_panel)
            p_upd = (O_a + y + self.alpha) / (N_a + 1.0 + 2.0 * self.alpha)
            d = w_y * (p_upd - P)
            D_keys.fill(0.0)
            D_keys[self.row_idx, self.flat_key_idx] = d[:, :self.n_struct_masks]
            diff = A + (D_keys @ self.I_T)
            if self.has_separate_full:
                diff[diag_idx, diag_idx] += d[:, -1]
            voi += prob_y * (np.sum(diff * diff, axis=1) * inv_panel)

        self._voi_cache[action] = voi
        self._voi_struct_cache[action] = voi_struct
        return voi

    def expected_voi_struct(self, action):
        """Exact 1-step expected whole-panel Brier reduction purely from structural model-weight shift."""
        if self._voi_struct_cache[action] is None:
            self.expected_voi_1(action)
        return self._voi_struct_cache[action]

    def expected_voi_grid(self):
        """Return (N_ctx, n_actions) matrix of exact 1-step whole-panel Brier reductions."""
        return np.stack([self.expected_voi_1(a) for a in range(self.n_actions)], axis=1)

    def cross_cell_residual_value(
        self,
        reach_vec,
        cost_vec,
        remaining_actions,
        horizon_slots=48,
        marginal_slot_cost=0.00012,
        min_reach=0.08,
        calibration_multiplier=1.0,
    ):
        """Analytical multi-step finite-horizon residual Brier estimator WITH cross-cell spillover.

        Captures BOTH:
        1. Within-mask spillover: an observation at (c, a) reduces posterior variance for ALL
           2^(K - |m|) contexts sharing mask key k_m(c) in each candidate mask m.
        2. Between-mask structural spillover: an observation at (c, a) with local between-model
           disagreement v_loc(c, a) reduces panel-wide structural disagreement V_panel(a).
        No empirical calibration rescaling is applied (calibration_multiplier == 1.0).
        """
        max_slots = min(int(horizon_slots), max(0, int(remaining_actions) // 2))
        if max_slots <= 0:
            return {
                "predicted_residual_brier": 0.0,
                "within_mask_component": 0.0,
                "between_mask_component": 0.0,
                "profitable_slots": 0,
                "horizon_evaluated": 0,
            }

        reach = np.asarray(reach_vec, dtype=np.float64)
        costs = np.asarray(cost_vec, dtype=np.float64)
        feasible = reach >= min_reach
        if not np.any(feasible):
            return {
                "predicted_residual_brier": 0.0,
                "within_mask_component": 0.0,
                "between_mask_component": 0.0,
                "profitable_slots": 0,
                "horizon_evaluated": max_slots,
            }

        # Precompute per-action structural state
        ws = [self.weights(a) for a in range(self.n_actions)]
        # Within-mask key-level virtual hit counts: shape (n_actions, tot_struct_keys)
        virt_struct = np.zeros((self.n_actions, self.tot_struct_keys), dtype=np.float64)
        virt_full = np.zeros((self.n_actions, self.n_ctx), dtype=np.float64) if self.has_separate_full else None

        # Base counts and base variance per (a, key) for fast spillover updates
        base_n_struct = np.zeros((self.n_actions, self.tot_struct_keys), dtype=np.float64)
        base_var_struct = np.zeros((self.n_actions, self.tot_struct_keys), dtype=np.float64)
        weight_cov_struct = np.zeros((self.n_actions, self.tot_struct_keys), dtype=np.float64)

        base_n_full = np.zeros((self.n_actions, self.n_ctx), dtype=np.float64) if self.has_separate_full else None
        base_var_full = np.zeros((self.n_actions, self.n_ctx), dtype=np.float64) if self.has_separate_full else None

        # Between-model panel disagreement & local separation strength
        V_panel = np.zeros(self.n_actions, dtype=np.float64)
        local_sep = np.zeros((self.n_actions, self.n_ctx), dtype=np.float64)
        S_between = np.zeros(self.n_actions, dtype=np.float64)

        inv_a = 1.0 / float(self.n_actions)
        for a in range(self.n_actions):
            w = ws[a]
            P = self.P_mat[a]
            N_a = self.N_mat[a]
            p_bar = P @ w
            # Between-model variance per context
            bvar = np.sum(w[None, :] * (P - p_bar[:, None]) ** 2, axis=1)  # (N_ctx,)
            V_panel[a] = float(np.mean(bvar)) * inv_a
            # Local effective separation per hit (signal-to-noise ratio of model discrimination)
            denom = np.clip(p_bar * (1.0 - p_bar), 0.04, 0.25)
            local_sep[a] = bvar / denom

            for mi in range(self.n_struct_masks):
                off = self.key_offsets[mi]
                n_keys = 1 << len(self.masks[mi])
                cov = self.mask_coverage_frac[mi] * inv_a * w[mi]
                if cov <= 1e-12:
                    continue
                t_am = self.tables[a][mi]
                for k_val in range(n_keys):
                    n_obs, o_obs = t_am.get(k_val, (0, 0))
                    p_est = (o_obs + self.alpha) / (n_obs + 2.0 * self.alpha)
                    idx = off + k_val
                    base_n_struct[a, idx] = float(n_obs)
                    base_var_struct[a, idx] = p_est * (1.0 - p_est) / (n_obs + 2.0 * self.alpha + 1.0)
                    weight_cov_struct[a, idx] = cov

            if self.has_separate_full:
                n_obs = N_a[:, -1].astype(np.float64)
                p_est = P[:, -1]
                base_n_full[a] = n_obs
                base_var_full[a] = p_est * (1.0 - p_est) / (n_obs + 2.0 * self.alpha + 1.0)

        total_within = 0.0
        total_between = 0.0
        rem_act = float(remaining_actions)
        prof_slots = 0
        # Pre-index feasible contexts
        feas_idx = np.where(feasible)[0]
        r_feas = reach[feas_idx]
        c_feas = costs[feas_idx]
        fk_feas = self.flat_key_idx[feas_idx]  # (N_feas, n_struct_masks)

        for _ in range(max_slots):
            best_score = -1.0
            best_choice = None
            afford = c_feas <= rem_act
            if not np.any(afford):
                break
            for a in range(self.n_actions):
                # 1. Within-mask spillover marginal gain for all feasible contexts
                k_cur = virt_struct[a, fk_feas]           # (N_feas, n_struct_masks)
                n0 = base_n_struct[a, fk_feas]
                v0 = base_var_struct[a, fk_feas]
                wc = weight_cov_struct[a, fk_feas]
                denom_old = n0 + k_cur + 2.0 * self.alpha + 1.0
                denom_new = denom_old + r_feas[:, None]
                dg_struct = np.sum(
                    wc * v0 * (r_feas[:, None] * (n0 + 2.0 * self.alpha + 1.0) / (denom_old * denom_new)),
                    axis=1,
                )
                if self.has_separate_full:
                    w_full = ws[a][-1] / float(self.n_actions * self.n_ctx)
                    kf = virt_full[a, feas_idx]
                    n0f = base_n_full[a, feas_idx]
                    v0f = base_var_full[a, feas_idx]
                    d_old = n0f + kf + 2.0 * self.alpha + 1.0
                    d_new = d_old + r_feas
                    dg_struct = dg_struct + w_full * v0f * (r_feas * (n0f + 2.0 * self.alpha + 1.0) / (d_old * d_new))

                # 2. Between-mask structural spillover marginal gain
                dk = r_feas * local_sep[a, feas_idx]
                s_old = 1.0 + S_between[a]
                dg_between = V_panel[a] * (dk / (s_old * (s_old + dk)))

                dg_total = dg_struct + dg_between
                # Mask unaffordable
                dg_masked = np.where(afford, dg_total, -1.0)
                # Rate per slot (or per action scaled by 4 to stay comparable with slot hurdle)
                j_best = int(np.argmax(dg_masked))
                val = float(dg_masked[j_best])
                if val > best_score:
                    best_score = val
                    best_choice = (a, j_best, float(dg_struct[j_best]), float(dg_between[j_best]))

            if best_choice is None or best_score < marginal_slot_cost:
                break
            a, j_best, d_w, d_b = best_choice
            c_idx = int(feas_idx[j_best])
            r_c = float(r_feas[j_best])
            cost_c = float(c_feas[j_best])
            virt_struct[a, fk_feas[j_best]] += r_c
            if self.has_separate_full:
                virt_full[a, c_idx] += r_c
            S_between[a] += r_c * float(local_sep[a, c_idx])
            total_within += d_w
            total_between += d_b
            rem_act -= cost_c
            prof_slots += 1

        total = calibration_multiplier * (total_within + total_between)
        return {
            "predicted_residual_brier": total,
            "within_mask_component": total_within,
            "between_mask_component": total_between,
            "profitable_slots": prof_slots,
            "horizon_evaluated": max_slots,
        }

    def storage(self):
        used = sum(len(t) for act_t in self.tables for t in act_t)
        return {
            "n_sensors": self.k,
            "n_contexts": self.n_ctx,
            "n_cells": self.n_actions * self.n_ctx,
            "n_masks_per_action": self.n_masks,
            "table_entries_used": used,
            "candidate_evaluations": self.candidate_evals,
        }


class FactoredActuation:
    """Blind online learner of actuator->sensor permutation and per-actuator success rates.

    Never sees true axes or true failure probabilities.
    """

    def __init__(self, n_sensors):
        self.k = int(n_sensors)
        self.n_ctx = 1 << self.k
        # Count how often firing actuator j flips sensor s
        self.flip_counts = np.zeros((self.k, self.k), dtype=np.int32)
        self.attempts = np.zeros(self.k, dtype=np.int32)
        self.successes = np.zeros(self.k, dtype=np.int32)
        self.ctx_bits = np.array(
            [[(c >> (self.k - 1 - j)) & 1 for j in range(self.k)] for c in range(self.n_ctx)],
            dtype=np.int32,
        )

    def clone(self):
        other = FactoredActuation(self.k)
        other.flip_counts = self.flip_counts.copy()
        other.attempts = self.attempts.copy()
        other.successes = self.successes.copy()
        return other

    def observe_events(self, events):
        for ev in events:
            j = int(ev["actuator"])
            before = ev["before"]
            after = ev["after"]
            self.attempts[j] += 1
            changed = [s for s in range(self.k) if before[s] != after[s]]
            if changed:
                self.successes[j] += 1
                for s in changed:
                    self.flip_counts[j, s] += 1

    def estimated_sensor_to_actuator(self):
        """Greedy assignment from physical sensor s -> actuator j based on observed flips."""
        mapping = {}
        used_j = set()
        # Sort pairs by flip count descending
        pairs = []
        for j in range(self.k):
            for s in range(self.k):
                if self.flip_counts[j, s] > 0:
                    pairs.append((int(self.flip_counts[j, s]), j, s))
        pairs.sort(reverse=True)
        for _, j, s in pairs:
            if s not in mapping and j not in used_j:
                mapping[s] = j
                used_j.add(j)
        # Fallback for unmapped sensors
        rem_j = [j for j in range(self.k) if j not in used_j]
        for s in range(self.k):
            if s not in mapping:
                mapping[s] = rem_j.pop(0)
        return mapping

    def actuator_success_rates(self):
        # Mildly optimistic Beta(1.8, 0.2) prior -> prior mean 0.90
        return (self.successes + 1.8) / (self.attempts + 2.0)

    def commands_for_context(self, ctx_idx):
        s2a = self.estimated_sensor_to_actuator()
        cmd = [0] * self.k
        bits = self.ctx_bits[ctx_idx]
        for s in range(self.k):
            if bits[s]:
                cmd[s2a[s]] = 1
        return cmd

    def reach_and_cost_vectors(self):
        """Return (reach_vec, cost_vec) of length 2^K for all target contexts."""
        s2a = self.estimated_sensor_to_actuator()
        p_act = self.actuator_success_rates()
        # Probability each sensor bit can be set to 1
        p_sensor = np.array([p_act[s2a[s]] for s in range(self.k)], dtype=np.float64)
        # For each context c: reach = prod_{s: bit_s=1} p_sensor[s]; cost = 2 + sum(bits)
        # Note: if sensor s has never been flipped by any actuator yet, slightly discount reach
        known_mask = np.array([self.flip_counts[s2a[s], s] > 0 for s in range(self.k)], dtype=np.float64)
        eff_p = np.where(known_mask > 0, p_sensor, 0.5)
        # Vectorized product over bit==1
        factors = np.where(self.ctx_bits == 1, eff_p[None, :], 1.0)
        reach = np.prod(factors, axis=1)
        costs = 2.0 + np.sum(self.ctx_bits, axis=1).astype(np.float64)
        return reach, costs
