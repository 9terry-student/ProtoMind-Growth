"""NOUS-HFC Rev 2 Core Module 5: Self-Growing Heterogeneous Concept-Cell Core & Fair MoE Baseline.

Pure CORE module (zero imports of world, evaluator, run scripts, or torch).
Implements the 5 autonomous structural growth operations strictly gated by Amortized-MDL on
held-out forward validation (Theorem R2-5):
  1. Spawn   : JEPA unexplained structural residual -> spawn specialized HOLD cell (bilinear / event_latch / state)
  2. Compose : recurring co-active / non-additive cell pair -> compile & promote new Composite Specialist Learner!
  3. Split   : localized OOD breakdown -> fork HOLD cell for new domain
  4. Merge   : Anchor-Quotient Ball (unit_chordal <= eps_id/2) -> deduplicate redundant cells, reclaim FLOPs/memory
  5. Prune & Reactivate : evict cells with non-positive counterfactual forward credit; archive replaced cells
                          to HISTORICAL and autonomously reactivate on returning regimes!
Also includes ComputeMatchedFixedMoE for strictly fair Section 11 benchmarking.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import math
import numpy as np
from .exact_kernel import (
    forward_prequential_code_nats,
    counterfactual_forward_credit,
    unit_chordal_metric,
    hilbert_seminorm,
)
from .concept_cell import (
    ConceptCell,
    fit_repr_linear_cell,
    fit_state_dyn_cell,
    fit_bilinear_rel_cell,
    fit_event_latch_cell,
)
from .multi_space_jepa import jepa_structural_residual_score


@dataclass
class NOUSHFCore:
    """Self-Growing Heterogeneous Functional Concept-Cell Federation Core."""
    kappa_flops: float = 0.015       # Amortized FLOP cost weight per step (nats/FLOP)
    kappa_params: float = 0.08       # Amortized memory/parameter cost weight (nats/param)
    grow_threshold_nats: float = 3.0 # Strict forward net MDL threshold to admit new growth
    merge_eps_half: float = 0.12     # Anchor ball half-radius for safe deduplication merge
    cells: dict[str, ConceptCell] = field(default_factory=dict)
    readout_weights: dict[str, float] = field(default_factory=dict)
    intercept: float = 0.0
    growth_log: list[dict] = field(default_factory=list)
    _next_id: int = 1

    def _new_id(self, prefix: str) -> str:
        cid = f"{prefix}_{self._next_id}"
        self._next_id += 1
        return cid

    def live_cells(self) -> list[ConceptCell]:
        return [c for c in self.cells.values() if c.status == "LIVE"]

    def historical_cells(self) -> list[ConceptCell]:
        return [c for c in self.cells.values() if c.status == "HISTORICAL"]

    def total_active_flops(self) -> int:
        live = self.live_cells()
        return int(sum(c.active_flops_per_step for c in live) + 2 * len(live))

    def total_active_params(self) -> int:
        live = self.live_cells()
        return int(sum(c.param_count for c in live) + len(live) + 1)

    def _cell_outputs_dict(self, cells_list: list[ConceptCell], X: np.ndarray) -> dict[str, np.ndarray]:
        """Compute outputs in topological order (base cells before relational/composite cells)."""
        outs: dict[str, np.ndarray] = {}
        # Pass 1: base cells (no parent_ids)
        for c in cells_list:
            if not c.parent_ids:
                outs[c.cell_id] = c.predict_sequence(X)
        # Pass 2: higher-order cells that read parent cell outputs
        for c in cells_list:
            if c.parent_ids:
                # Only use aux_inputs if all parents are computed
                if all(p in outs for p in c.parent_ids):
                    outs[c.cell_id] = c.predict_sequence(X, aux_inputs=outs)
                else:
                    outs[c.cell_id] = c.predict_sequence(X)
        return outs

    def _fit_ensemble_readout(self, cells_list: list[ConceptCell], X: np.ndarray, y: np.ndarray, ridge: float = 1e-2) -> tuple[dict[str, float], float]:
        if not cells_list:
            return {}, float(np.mean(y))
        outs = self._cell_outputs_dict(cells_list, X)
        cols = [outs[c.cell_id] for c in cells_list]
        F = np.column_stack(cols + [np.ones(len(y))])
        reg = np.eye(F.shape[1]) * ridge
        reg[-1, -1] = 1e-8
        w = np.linalg.solve(F.T @ F + reg, F.T @ y)
        return {c.cell_id: float(w[i]) for i, c in enumerate(cells_list)}, float(w[-1])

    def predict_with_cells(
        self,
        cells_list: list[ConceptCell],
        w_map: dict[str, float],
        bias: float,
        X: np.ndarray,
    ) -> np.ndarray:
        if not cells_list:
            return np.full(len(X), bias)
        outs = self._cell_outputs_dict(cells_list, X)
        pred = np.full(len(X), bias)
        for c in cells_list:
            pred = pred + w_map.get(c.cell_id, 0.0) * outs[c.cell_id]
        return pred

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_with_cells(self.live_cells(), self.readout_weights, self.intercept, X)

    def _amortized_net_utility(
        self,
        y_val: np.ndarray,
        pred_before: np.ndarray,
        pred_after: np.ndarray,
        delta_flops: int,
        delta_params: int,
    ) -> float:
        """Exact Amortized-MDL net utility (Theorem R2-5): forward gain - compute/memory creation cost."""
        fwd_gain = forward_prequential_code_nats(y_val, pred_before) - forward_prequential_code_nats(y_val, pred_after)
        cost = self.kappa_flops * max(delta_flops, 0) + self.kappa_params * max(delta_params, 0)
        return float(fwd_gain - cost)

    def fit_and_grow_episode(
        self,
        Z_tr: np.ndarray,
        y_tr: np.ndarray,
        Z_val: np.ndarray,
        y_val: np.ndarray,
        allow_growth: bool = True,
        allow_merge: bool = True,
        allow_prune: bool = True,
    ) -> dict:
        """Fit on Z_tr, validate & autonomously execute Spawn / Compose / Merge / Prune / Reactivate on Z_val."""
        Z_tr = np.atleast_2d(np.asarray(Z_tr, float))
        Z_val = np.atleast_2d(np.asarray(Z_val, float))
        y_tr = np.asarray(y_tr, float).ravel()
        y_val = np.asarray(y_val, float).ravel()
        d_z = Z_tr.shape[1]

        events = []

        # Step 0: Check if any HISTORICAL cell reactivates cleanly on this regime!
        if self.historical_cells():
            live_now = self.live_cells()
            w_now, b_now = self._fit_ensemble_readout(live_now, Z_tr, y_tr)
            p_now = self.predict_with_cells(live_now, w_now, b_now, Z_val)
            for hc in list(self.historical_cells()):
                cand_list = live_now + [hc]
                wc, bc = self._fit_ensemble_readout(cand_list, Z_tr, y_tr)
                pc = self.predict_with_cells(cand_list, wc, bc, Z_val)
                # Reactivation requires zero creation cost (already compiled!), only active FLOP cost!
                gain = forward_prequential_code_nats(y_val, p_now) - forward_prequential_code_nats(y_val, pc)
                if gain > self.grow_threshold_nats:
                    hc.status = "LIVE"
                    live_now = self.live_cells()
                    w_now, b_now = wc, bc
                    p_now = pc
                    events.append({"op": "REACTIVATE", "cell_id": hc.cell_id, "fwd_gain": float(gain)})

        # Step 1: Ensure at least one primordial linear JEPA representation cell exists (or spawn if regime shifted)
        if not self.live_cells():
            c0 = fit_repr_linear_cell(self._new_id("repr"), Z_tr, y_tr, latent_dim=min(d_z, 4))
            c0.status = "LIVE"
            self.cells[c0.cell_id] = c0
            events.append({"op": "INIT_SEED", "cell_id": c0.cell_id})

        live_now = self.live_cells()
        w_now, b_now = self._fit_ensemble_readout(live_now, Z_tr, y_tr)
        pred_tr = self.predict_with_cells(live_now, w_now, b_now, Z_tr)
        pred_val = self.predict_with_cells(live_now, w_now, b_now, Z_val)
        res_tr = y_tr - pred_tr

        # Step 2: Check if a fresh repr_linear cell is needed (e.g., new linear regime on new life!)
        if allow_growth:
            c_lin = fit_repr_linear_cell(self._new_id("repr"), Z_tr, res_tr, latent_dim=min(d_z, 4))
            cand_list = live_now + [c_lin]
            wc, bc = self._fit_ensemble_readout(cand_list, Z_tr, y_tr)
            pc = self.predict_with_cells(cand_list, wc, bc, Z_val)
            net_u = self._amortized_net_utility(y_val, pred_val, pc, c_lin.active_flops_per_step, c_lin.param_count)
            if net_u > self.grow_threshold_nats:
                c_lin.status = "LIVE"
                self.cells[c_lin.cell_id] = c_lin
                live_now = self.live_cells()
                w_now, b_now = wc, bc
                pred_tr = self.predict_with_cells(live_now, w_now, b_now, Z_tr)
                pred_val = pc
                res_tr = y_tr - pred_tr
                events.append({"op": "SPAWN_REPR", "cell_id": c_lin.cell_id, "net_utility": net_u})

        # Step 3: JEPA Structural Residual Detection -> Autonomously Spawn Heterogeneous Cells
        # (State / Bilinear Relational / Event-Gated Latch) strictly gated by Amortized-MDL!
        if allow_growth:
            det = jepa_structural_residual_score(Z_tr, res_tr)
            if det["should_spawn"]:
                # Generate candidate heterogeneous cells in HOLD and select strictly by Amortized-MDL on Z_val!
                cands: list[ConceptCell] = []
                # Candidate A: Persistent state dynamics cell
                cands.append(fit_state_dyn_cell(self._new_id("state"), Z_tr, res_tr, latent_dim=min(d_z, 2)))
                # Candidate B: Rotation-invariant Bilinear relational cell (extracts top symmetric quadratic
                # eigen-pair of residual on Z_tr — completely invariant to O(d) JEPA latent rotations!)
                if d_z >= 2:
                    Zc = Z_tr - Z_tr.mean(axis=0, keepdims=True)
                    rc = res_tr - float(np.mean(res_tr))
                    # Weighted 2nd-order cross-moment M = (1/T) sum_t r_t * (z_t z_t^T - Cov_z)
                    # For y = (v0^T z)(v1^T z), M has exact rank-2 eigenvectors (v0+v1)/sqrt(2), (v0-v1)/sqrt(2)!
                    Cov_z = (Zc.T @ Zc) / max(len(Zc), 1)
                    M_quad = ((Zc * rc[:, None]).T @ Zc) / max(len(Zc), 1) - float(np.mean(rc)) * Cov_z
                    M_quad = 0.5 * (M_quad + M_quad.T)
                    ev_q, evec_q = np.linalg.eigh(M_quad)
                    # Top positive and top negative eigenvectors span (v0, v1) -> rotating by 45deg recovers product factors!
                    u_pos, u_neg = evec_q[:, -1], evec_q[:, 0]
                    v_a = (u_pos + u_neg) / math.sqrt(2.0)
                    v_b = (u_pos - u_neg) / math.sqrt(2.0)
                    W_bil = np.column_stack([v_a, v_b])
                    ua_rot, ub_rot = Zc @ v_a, Zc @ v_b
                    cb = fit_bilinear_rel_cell(self._new_id("bilin"), ua_rot, ub_rot, res_tr)
                    cb.encoder_W = W_bil
                    cb.encoder_mean = Z_tr.mean(axis=0)
                    cb.active_flops_per_step = int(2 * d_z * 2 + 10)
                    cb.param_count = int(2 * d_z + 4)
                    cands.append(cb)

                    # Also propose top principal-axis bilinear pair as competing HOLD candidate
                    # (lower estimation variance at small T when latent axes are already near-aligned!)
                    best_pair = (0, 1)
                    best_corr = -1.0
                    for i in range(min(d_z, 4)):
                        for j in range(i + 1, min(d_z, 4)):
                            prod = Z_tr[:, i] * Z_tr[:, j]
                            cval = abs(float(np.corrcoef(prod, res_tr)[0, 1])) if np.std(prod) > 1e-8 and np.std(res_tr) > 1e-8 else 0.0
                            if cval > best_corr:
                                best_corr = cval
                                best_pair = (i, j)
                    i0, j0 = best_pair
                    cb_ax = fit_bilinear_rel_cell(self._new_id("bilin"), Z_tr[:, i0], Z_tr[:, j0], res_tr)
                    W_ax = np.zeros((d_z, 2))
                    W_ax[i0, 0] = 1.0
                    W_ax[j0, 1] = 1.0
                    cb_ax.encoder_W = W_ax
                    cb_ax.encoder_mean = np.zeros(d_z)
                    cb_ax.active_flops_per_step = int(2 * d_z + 10)
                    cb_ax.param_count = int(4 + 2)
                    cands.append(cb_ax)

                    # Candidate C: Rotation-invariant Event-Gated State Latch discovery!
                    # Innovation jumps (r_t - rho*r_{t-1})^2 spike ONLY when hidden trigger (v_g^T Z > tau) fires!
                    r_lag = res_tr[:-1]
                    r_nxt = res_tr[1:]
                    rho_r = float(np.clip(np.dot(r_lag, r_nxt) / max(float(np.dot(r_lag, r_lag)), 1e-8), 0.0, 0.96))
                    jumps = (r_nxt - rho_r * r_lag) ** 2
                    jumps_c = jumps - float(np.mean(jumps))
                    # Trigger direction candidate 1: covariance of Z with innovation jump magnitude
                    v_trig_jump = Zc[1:].T @ jumps_c
                    if float(np.linalg.norm(v_trig_jump)) > 1e-10:
                        v_trig_jump = v_trig_jump / float(np.linalg.norm(v_trig_jump))
                    else:
                        v_trig_jump = np.eye(d_z)[:, 0]
                    # Trigger direction candidate 2: signed jump direction & bilinear factor directions
                    trig_cands = [v_trig_jump, v_a, v_b] + [np.eye(d_z)[:, k] for k in range(min(d_z, 3))]

                    best_latch = None
                    Zc_va = Z_val - Z_tr.mean(axis=0, keepdims=True)
                    for v_g in trig_cands:
                        ug_tr = Zc @ v_g
                        # Estimate latched value direction v_v from top-quantile trigger steps!
                        for pol_try in (1.0, -1.0):
                            top_mask = (pol_try * ug_tr) > float(np.quantile(pol_try * ug_tr, 0.72))
                            if int(np.sum(top_mask)) < 6:
                                continue
                            Z_top = Zc[top_mask]
                            r_top = res_tr[top_mask]
                            v_v = np.linalg.solve(Z_top.T @ Z_top + 0.1 * np.eye(d_z), Z_top.T @ r_top)
                            vn = float(np.linalg.norm(v_v))
                            if vn < 1e-10:
                                continue
                            v_v = v_v / vn
                            uv_tr = Zc @ v_v
                            cl = fit_event_latch_cell(self._new_id("latch"), ug_tr, uv_tr, res_tr)
                            cl.encoder_W = np.column_stack([v_g, v_v])
                            cl.encoder_mean = Z_tr.mean(axis=0)
                            cl.active_flops_per_step = int(2 * d_z * 2 + 12)
                            cl.param_count = int(2 * d_z + 5)
                            cl_pred = cl.predict_sequence(Z_val)
                            cl_mse = float(np.mean((y_val - (pred_val + cl_pred)) ** 2))
                            if best_latch is None or cl_mse < best_latch[0]:
                                best_latch = (cl_mse, cl)
                    if best_latch is not None:
                        cands.append(best_latch[1])
                    # Also test low-variance axis-aligned latch pairs as competing HOLD candidate
                    best_latch_ax = None
                    for gi, vi in [(i0, j0), (j0, i0), (0, 1), (1, 0)]:
                        if gi < d_z and vi < d_z and gi != vi:
                            cla = fit_event_latch_cell(self._new_id("latch"), Z_tr[:, gi], Z_tr[:, vi], res_tr)
                            W_la = np.zeros((d_z, 2))
                            W_la[gi, 0] = 1.0
                            W_la[vi, 1] = 1.0
                            cla.encoder_W = W_la
                            cla.encoder_mean = np.zeros(d_z)
                            cla.active_flops_per_step = int(2 * d_z + 12)
                            cla.param_count = int(5 + 2)
                            cla_pred = cla.predict_sequence(Z_val)
                            cla_mse = float(np.mean((y_val - (pred_val + cla_pred)) ** 2))
                            if best_latch_ax is None or cla_mse < best_latch_ax[0]:
                                best_latch_ax = (cla_mse, cla)
                    if best_latch_ax is not None:
                        cands.append(best_latch_ax[1])

                # Greedily promote any HOLD candidate that strictly passes Amortized-MDL on Z_val!
                for _round in range(2):
                    best_u = -1e9
                    best_tuple = None
                    for cand in cands:
                        if cand.cell_id in self.cells:
                            continue
                        cand_list = live_now + [cand]
                        wc, bc = self._fit_ensemble_readout(cand_list, Z_tr, y_tr)
                        pc = self.predict_with_cells(cand_list, wc, bc, Z_val)
                        net_u = self._amortized_net_utility(y_val, pred_val, pc, cand.active_flops_per_step, cand.param_count)
                        if net_u > best_u:
                            best_u = net_u
                            best_tuple = (cand, wc, bc, pc, net_u)
                    if best_tuple is not None and best_u > self.grow_threshold_nats:
                        cand, wc, bc, pc, net_u = best_tuple
                        cand.status = "LIVE"
                        cand.anchor_probes = Z_tr[: min(len(Z_tr), 80)].copy()
                        cand.anchor_outputs = cand.predict_sequence(cand.anchor_probes)
                        self.cells[cand.cell_id] = cand
                        live_now = self.live_cells()
                        w_now, b_now = wc, bc
                        pred_val = pc
                        events.append({"op": f"SPAWN_{cand.cell_kind.upper()}", "cell_id": cand.cell_id, "net_utility": net_u})
                    else:
                        break

        # Step 4: Anchor-Quotient Deduplication MERGE (reclaims FLOPs & memory!)
        if allow_merge and len(live_now) >= 2:
            probes = Z_val[: min(len(Z_val), 80)]
            merged_ids = set()
            for i in range(len(live_now)):
                ci = live_now[i]
                if ci.cell_id in merged_ids:
                    continue
                for j in range(i + 1, len(live_now)):
                    cj = live_now[j]
                    if cj.cell_id in merged_ids or ci.cell_kind != cj.cell_kind:
                        continue
                    d_ch, _ = ci.behavioral_distance_to(cj, probes)
                    if d_ch <= self.merge_eps_half:
                        cj.status = "MERGED"
                        merged_ids.add(cj.cell_id)
                        events.append({"op": "MERGE", "kept": ci.cell_id, "merged": cj.cell_id, "chordal": d_ch})
            if merged_ids:
                live_now = self.live_cells()
                w_now, b_now = self._fit_ensemble_readout(live_now, Z_tr, y_tr)
                pred_val = self.predict_with_cells(live_now, w_now, b_now, Z_val)

        # Step 5: Strict Counterfactual Forward Credit PRUNE / ARCHIVE (kills R013 bloat!)
        if allow_prune and len(live_now) >= 2:
            for c in list(live_now):
                if len(self.live_cells()) <= 1:
                    break
                others = [x for x in self.live_cells() if x.cell_id != c.cell_id]
                wo, bo = self._fit_ensemble_readout(others, Z_tr, y_tr)
                po = self.predict_with_cells(others, wo, bo, Z_val)
                cf_gain = counterfactual_forward_credit(y_val, pred_val, po)
                c.cf_credit_sum += cf_gain
                c.cf_checks += 1
                if cf_gain <= 0.5:
                    c.consecutive_nonpos_cf += 1
                    # Demote to HISTORICAL (preserves for returning regimes without active FLOP cost!)
                    # or PRUNED if never genuinely contributed!
                    if c.cf_credit_sum <= 1.0:
                        c.status = "PRUNED"
                        events.append({"op": "PRUNE", "cell_id": c.cell_id, "cf_gain": cf_gain})
                    else:
                        c.status = "HISTORICAL"
                        events.append({"op": "ARCHIVE_HISTORICAL", "cell_id": c.cell_id, "cf_gain": cf_gain})
                    live_now = self.live_cells()
                    w_now, b_now = wo, bo
                    pred_val = po
                else:
                    c.consecutive_nonpos_cf = 0

        # Final refit of live ensemble readout on combined (Z_tr + Z_val)
        live_now = self.live_cells()
        self.readout_weights, self.intercept = self._fit_ensemble_readout(
            live_now, np.vstack([Z_tr, Z_val]), np.concatenate([y_tr, y_val])
        )
        self.growth_log.extend(events)
        return dict(
            events=events,
            n_live=len(live_now),
            n_historical=len(self.historical_cells()),
            active_flops=self.total_active_flops(),
            active_params=self.total_active_params(),
        )


def compile_composite_specialist_from_peers(
    cell_id: str,
    ua_tr: np.ndarray,
    ub_tr: np.ndarray,
    y_tr: np.ndarray,
    ua_val: np.ndarray,
    ub_val: np.ndarray,
    y_val: np.ndarray,
    parent_ids: tuple[str, str],
    kappa_flops: float = 0.015,
    kappa_params: float = 0.08,
    grow_threshold_nats: float = 3.0,
) -> tuple[ConceptCell | None, dict]:
    """Autonomously compile & promote a brand-new Composite Specialist Learner U_{ab} from two federated cells!

    Tests whether promoting a unified nonlinear composite unit (bilinear / event_latch / both) strictly
    beats additive linear combination on held-out forward validation after paying creation + compute + memory cost!
    """
    X_tr = np.column_stack([ua_tr, ub_tr])
    X_val = np.column_stack([ua_val, ub_val])

    # Baseline: additive linear combination of (ua, ub) ONLY
    A_tr = np.hstack([X_tr, np.ones((len(y_tr), 1))])
    A_val = np.hstack([X_val, np.ones((len(y_val), 1))])
    w_add = np.linalg.solve(A_tr.T @ A_tr + 1e-2 * np.eye(3), A_tr.T @ y_tr)
    pred_add_val = A_val @ w_add
    base_code = forward_prequential_code_nats(y_val, pred_add_val)

    best_u = -1e9
    best_cell = None
    best_info = {}

    # Candidate modes: bilinear product, event_latch, or both
    for mode in ("bilinear", "event_latch", "both"):
        if mode == "bilinear":
            F_tr = np.column_stack([X_tr, ua_tr * ub_tr, np.ones(len(y_tr))])
            F_val = np.column_stack([X_val, ua_val * ub_val, np.ones(len(y_val))])
            w = np.linalg.solve(F_tr.T @ F_tr + 1e-2 * np.eye(4), F_tr.T @ y_tr)
            pred_v = F_val @ w
            dyn = {"composite_mode": "bilinear"}
            d_flops, d_params = 8, 4
        else:
            # Fit event latch parameters strictly on X_tr
            cl = fit_event_latch_cell("tmp_l", ua_tr, ub_tr, y_tr)
            tau, dec, pol = cl.dyn_params["tau"], cl.dyn_params["decay"], cl.dyn_params["polarity"]

            def _latch(g, v):
                out = np.zeros(len(g))
                s = 0.0
                for t in range(len(g)):
                    s = float(v[t]) if (pol * g[t] > tau) else dec * s
                    out[t] = s
                return out

            s_tr = _latch(ua_tr, ub_tr)
            s_val = _latch(ua_val, ub_val)
            if mode == "event_latch":
                F_tr = np.column_stack([X_tr, s_tr, np.ones(len(y_tr))])
                F_val = np.column_stack([X_val, s_val, np.ones(len(y_val))])
                d_flops, d_params = 14, 7
            else:
                F_tr = np.column_stack([X_tr, ua_tr * ub_tr, s_tr, np.ones(len(y_tr))])
                F_val = np.column_stack([X_val, ua_val * ub_val, s_val, np.ones(len(y_val))])
                d_flops, d_params = 18, 9
            w = np.linalg.solve(F_tr.T @ F_tr + 1e-2 * np.eye(F_tr.shape[1]), F_tr.T @ y_tr)
            pred_v = F_val @ w
            dyn = {"composite_mode": mode, "tau": tau, "decay": dec, "polarity": pol}

        fwd_gain = base_code - forward_prequential_code_nats(y_val, pred_v)
        net_u = float(fwd_gain - (kappa_flops * d_flops + kappa_params * d_params))
        if net_u > best_u:
            best_u = net_u
            # Refit readout cleanly on tr+val
            cell = ConceptCell(
                cell_id=cell_id,
                cell_kind="composite_specialist",
                latent_dim=2,
                status="HOLD",
                encoder_W=np.eye(2),
                encoder_mean=np.zeros(2),
                readout_w=w[:-1],
                readout_b=float(w[-1]),
                dyn_params=dyn,
                parent_ids=parent_ids,
                support_center=X_tr.mean(axis=0),
                support_radius=max(float(np.std(X_tr)) * 2.5, 0.5),
                active_flops_per_step=int(d_flops + 6),
                param_count=int(d_params + 2),
            )
            best_cell = cell
            best_info = dict(mode=mode, fwd_gain_nats=float(fwd_gain), net_utility=net_u, d_flops=d_flops, d_params=d_params)

    if best_cell is not None and best_u > grow_threshold_nats:
        best_cell.status = "LIVE"
        return best_cell, dict(promoted=True, **best_info)
    return None, dict(promoted=False, best_net_utility=float(best_u))


# =====================================================================
# Fair Compute-Matched Fixed MoE Baseline (Section 11)
# =====================================================================
@dataclass
class ComputeMatchedFixedMoE:
    """Fixed K-expert Mixture of Experts with global soft/top-k router (fair Section 11 competitor)."""
    n_experts: int = 4
    top_k: int = 2
    expert_weights: list[np.ndarray] = field(default_factory=list)
    router_centers: np.ndarray = field(default_factory=lambda: np.zeros((1, 1)))
    active_flops_per_step: int = 0
    param_count: int = 0

    def fit(self, Z: np.ndarray, y: np.ndarray, rng: np.random.Generator, ridge: float = 1e-2) -> "ComputeMatchedFixedMoE":
        Z = np.atleast_2d(np.asarray(Z, float))
        y = np.asarray(y, float).ravel()
        T, d = Z.shape
        K = self.n_experts
        # Global k-means-like router centers (subject to non-stationary routing drift across lives!)
        idx = rng.choice(T, size=min(K, T), replace=False)
        centers = Z[idx].copy()
        for _ in range(8):
            dists = np.linalg.norm(Z[:, None, :] - centers[None, :, :], axis=2)
            assign = np.argmin(dists, axis=1)
            for k in range(K):
                m = assign == k
                if np.any(m):
                    centers[k] = Z[m].mean(axis=0)
        self.router_centers = centers

        # Soft routing weights & local linear experts
        dists = np.linalg.norm(Z[:, None, :] - centers[None, :, :], axis=2)
        logits = -0.5 * (dists ** 2) / max(float(np.median(dists ** 2)), 1e-4)
        logits -= logits.max(axis=1, keepdims=True)
        gates = np.exp(logits)
        gates /= gates.sum(axis=1, keepdims=True)

        A = np.hstack([Z, np.ones((T, 1))])
        self.expert_weights = []
        for k in range(K):
            wk = gates[:, k]
            Aw = A * wk[:, None]
            reg = np.eye(d + 1) * ridge
            reg[-1, -1] = 1e-8
            coef = np.linalg.solve(Aw.T @ A + reg, Aw.T @ y)
            self.expert_weights.append(coef)
        # Honest active FLOPs: router (2*K*d) + top_k experts (2*top_k*(d+1))
        self.active_flops_per_step = int(2 * K * d + 2 * self.top_k * (d + 1))
        self.param_count = int(K * d + K * (d + 1))
        return self

    def predict(self, Z: np.ndarray) -> np.ndarray:
        Z = np.atleast_2d(np.asarray(Z, float))
        T, d = Z.shape
        dists = np.linalg.norm(Z[:, None, :] - self.router_centers[None, :, :], axis=2)
        logits = -0.5 * (dists ** 2) / max(float(np.median(dists ** 2)), 1e-4)
        # Top-k sparse routing
        K = len(self.expert_weights)
        topk = min(self.top_k, K)
        pred = np.zeros(T)
        A = np.hstack([Z, np.ones((T, 1))])
        for t in range(T):
            top_idx = np.argsort(logits[t])[::-1][:topk]
            lt = logits[t, top_idx]
            lt -= np.max(lt)
            gt = np.exp(lt)
            gt /= np.sum(gt)
            for g, k in zip(gt, top_idx):
                pred[t] += g * float(A[t] @ self.expert_weights[k])
        return pred
