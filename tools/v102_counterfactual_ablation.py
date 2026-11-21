"""Step 2-7 Counterfactual & Hypothesis Decomposition on Fresh Development Seeds.

Compares 7 cumulative/orthogonal conditions on 5 fresh development seeds (DEV_SEEDS):
  1. `v101_baseline` (passive_random): Frozen v0.10.1 growth learner.
  2. `H1_regime_window` (passive_random): Multi-scale regime windowing alone, keeping rigid v0.10.1 gate (nf>=12, nh>=8).
  3. `H2_clean_baseline` (passive_random): 15-center RBF per-coordinate trimmed node baseline without |x|<=0.82 truncation, keeping rigid gate.
  4. `H3a_adaptive_hinge` (passive_random): Adds analytical ramp-intercept & adaptive support hinge estimator, keeping rigid hold gate.
  5. `H3b_pure_window_cv_gate` (passive_random): Full passive v0.10.2 learner (multi-scale pure-window quality selection + candidate-excluded clean node baseline + analytical-intercept hinge + episode-CV & non-contradictory hold gate) on the EXACT SAME passive random episodes.
  6. `H4a_balanced_explore` (balanced_pair_explore): Same v0.10.2 learner + simple deterministic Eulerian non-self pair exploration (same 2,304 transitions).
  7. `H4b_active_intervention` (active_excitation_explore): Same v0.10.2 learner + model-based state-excitation & boundary-seeking active intervention (same 2,304 transitions).
"""
import json
from pathlib import Path
import numpy as np
import torch

from track_b_origin.representation import initial
from track_b_v05.environment import Episode
from track_b_v101.experiment import SCHEDULE, ZERO_SHOT, POST, make, suite, execute, discovery, prediction
from track_b_v101.worlds import BlindWorld, BlindWorldSpec, collect_blind

DEV_SEEDS = [
    2026112100000101,
    2026112100000203,
    2026112100000307,
    2026112100000409,
    2026112100000521,
]


def fit_hinge_v102(u, y, noise, allow_shift=True):
    """Observation-only hinge estimator with analytical ramp-intercept and small-sample SNR identifiability."""
    u, y = np.asarray(u, dtype=np.float64), np.asarray(y, dtype=np.float64)
    n = len(u)
    if n < 5 or np.ptp(u) < 0.18:
        return None
    before = float(np.mean(y * y))
    noise_floor = float(max(0.025, noise))
    if before < max(0.0012, 1.8 * noise_floor ** 2):
        return None
    max_y = float(np.max(y))
    if max_y < max(0.085, 3.0 * noise_floor):
        return None

    # Require genuine inactive evidence (at least one observation near zero response)
    near_zero_mask = np.abs(y) <= max(0.05, 1.9 * noise_floor)
    if not near_zero_mask.any():
        return None

    if allow_shift:
        q_cands = np.quantile(u, np.linspace(0.02, 0.90, 45))
        extra_cands = [-0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4]
        pos_idx = np.flatnonzero(y > max(0.05, 2.0 * noise_floor))
        if len(pos_idx) >= 2:
            u_pos = u[pos_idx]
            y_pos = y[pos_idx]
            if np.ptp(u_pos) >= 0.025:
                slope, intercept = np.polyfit(u_pos, y_pos, 1)
                if 0.48 < slope < 4.0:
                    th_lin = float(-intercept / slope)
                    if -0.52 <= th_lin <= 0.52:
                        extra_cands.append(th_lin)
            if len(pos_idx) <= 12:
                for i in range(len(pos_idx)):
                    for j in range(i + 1, len(pos_idx)):
                        du = u_pos[j] - u_pos[i]
                        dy = y_pos[j] - y_pos[i]
                        if abs(du) >= 0.025 and (dy / du) > 0.48:
                            c_sec = dy / du
                            th_sec = u_pos[i] - y_pos[i] / c_sec
                            if -0.52 <= th_sec <= 0.52:
                                extra_cands.append(float(th_sec))
        if near_zero_mask.any():
            max_inact_u = float(np.max(u[near_zero_mask]))
            if -0.52 <= max_inact_u <= 0.52:
                extra_cands.extend([max_inact_u, max_inact_u + 0.015, max_inact_u - 0.015])
        candidates = np.unique(np.clip(np.concatenate([q_cands, np.asarray(extra_cands)]), -0.52, 0.52))
    else:
        candidates = np.asarray([0.0])

    th = candidates[None, :]
    phi = np.maximum(u[:, None] - th, 0.0)
    active = u[:, None] > th + 0.02
    inactive = u[:, None] <= th + 0.005
    na = active.sum(axis=0)
    ni = inactive.sum(axis=0)

    denom = np.sum(phi * phi, axis=0)
    valid_denom = denom > 1e-6
    c = np.where(valid_denom, (phi.T @ y) / np.where(valid_denom, denom, 1.0), 0.0)
    res = y[:, None] - phi * c[None, :]
    mse = np.mean(res * res, axis=0)
    inact_mse = np.sum(inactive * (y[:, None] ** 2), axis=0) / np.maximum(ni, 1)
    act_mse = np.sum(active * (res ** 2), axis=0) / np.maximum(na, 1)

    spread = (
        np.max(np.where(active, u[:, None], -np.inf), axis=0)
        - np.min(np.where(active, u[:, None], np.inf), axis=0)
    )
    spread = np.where(na >= 2, spread, 0.0)

    std_support = (na >= 3) & (ni >= 2) & (spread >= min(0.075, 0.18 * np.ptp(u)))
    low_th_support = (na >= 5) & (ni >= 1) & (spread >= 0.22) & (act_mse <= max(0.0018, 2.0 * noise_floor ** 2))
    high_th_support = (
        (na >= 2)
        & (ni >= 4)
        & (spread >= 0.028)
        & (max_y >= max(0.095, 3.2 * noise_floor))
        & (inact_mse <= max(0.0012, 1.5 * noise_floor ** 2))
        & (act_mse <= max(0.0012, 1.5 * noise_floor ** 2))
    )
    support_ok = std_support | low_th_support | high_th_support

    valid = (
        support_ok
        & (c >= 0.48)
        & (c < 2.50)
        & (before - mse >= max(0.0011, 0.78 * before))
        & (inact_mse <= max(0.0028, 2.8 * noise_floor ** 2))
        & (act_mse <= max(0.0030, 3.0 * noise_floor ** 2))
    )
    if not valid.any():
        return None
    score = mse + 0.30 * inact_mse + 0.30 * act_mse
    i = int(np.argmin(np.where(valid, score, np.inf)))
    return dict(
        th=float(candidates[i]),
        c=float(c[i]),
        mse=float(mse[i]),
        init_mse=before,
        inact_mse=float(inact_mse[i]),
        act_mse=float(act_mse[i]),
        active=int(na[i]),
        inactive=int(ni[i]),
        spread=float(spread[i]),
        free_parameters=2 if allow_shift else 1,
    )


def fit_relation_v102(x, y, noise, allow_shift=True):
    best = None
    for d in range(y.shape[1]):
        for k in range(x.shape[1]):
            for direction in (1.0, -1.0):
                for sign in (1.0, -1.0):
                    fit = fit_hinge_v102(direction * x[:, k], sign * y[:, d], noise[d], allow_shift)
                    if fit is None:
                        continue
                    gain = fit['init_mse'] - fit['mse']
                    rel_gain = gain / max(fit['init_mse'], 1e-6)
                    score = gain * (rel_gain ** 2)
                    if best is None or score > best['score']:
                        best = dict(
                            k=k,
                            d=d,
                            s_dir=direction,
                            th=fit['th'],
                            c=sign * fit['c'],
                            gain=gain,
                            rel_gain=rel_gain,
                            score=score,
                            mse=fit['mse'],
                            init_mse=fit['init_mse'],
                            inact_mse=fit['inact_mse'],
                            act_mse=fit['act_mse'],
                            fit_active=fit['active'],
                            fit_inactive=fit['inactive'],
                            free_parameters=fit['free_parameters'],
                        )
    return best


def build_node_bank_clean(learner, all_rows, excl_slots):
    """Per-coordinate outlier-resistant node bank & gamma estimation using 15 Gaussian RBFs without |x|<=0.82 truncation."""
    has_base = len(learner.ep_base) >= 4 and all(e[4] in learner.ep_base for e in all_rows)
    if not has_base:
        learner.use_outcome_node = False
        return {act: np.zeros((0, 6), np.float32) for act in range(5)}, {act: np.zeros((0, 6), np.float32) for act in range(5)}

    xs, as_, ys, rts = [], [], [], []
    for x_e, a_e, r_e, rt_e, eid in all_rows:
        y_e = learner.ep_base[eid] + r_e
        xs.append(x_e[:, :6])
        as_.append(a_e)
        ys.append(y_e)
        rts.append(rt_e)
    if not xs or sum(len(arr) for arr in xs) < 24:
        learner.use_outcome_node = False
        return {act: np.zeros((0, 6), np.float32) for act in range(5)}, {act: np.zeros((0, 6), np.float32) for act in range(5)}

    X = np.concatenate(xs).astype(np.float64)
    A = np.concatenate(as_)
    Y = np.concatenate(ys).astype(np.float64)
    RT = np.concatenate(rts)

    base_mask = np.ones(len(X), dtype=bool)
    for s_ex in excl_slots:
        base_mask &= (RT[:, s_ex] == 0)

    if base_mask.sum() >= 24:
        Xm, Am, Ym = X[base_mask], A[base_mask], Y[base_mask]
    else:
        Xm, Am, Ym = X, A, Y

    n_centers = 15
    centers = np.linspace(-0.85, 0.85, n_centers)[None, :]
    width = 0.13
    n_feat = 1 + 5 * n_centers

    inv_err = [float(np.mean((Ym[:, d] - Xm[:, d]) ** 2)) for d in range(6)]
    global_drv = int(np.argmin(inv_err))
    if inv_err[global_drv] >= 1e-5:
        rbfs = [
            np.hstack([(Am == act)[:, None] * np.exp(-0.5 * ((Xm[:, k:k + 1] - centers) / width) ** 2) for act in range(5)])
            for k in range(6)
        ]
        act_oh = np.eye(5, dtype=np.float64)[Am]
        reg_rbf = 1e-3 * np.eye(n_feat)
        reg_rbf[0, 0] = 0.0
        reg_act = 1e-4 * np.eye(6)
        reg_act[0, 0] = 0.0
        loss_dk = np.full((6, 6), np.inf)
        loss_act = np.zeros(6)
        for d in range(6):
            des_a = np.column_stack((Xm[:, d], act_oh))
            ba = np.linalg.solve(des_a.T @ des_a + reg_act, des_a.T @ Ym[:, d])
            pa = des_a @ ba
            sq_a = np.sort((Ym[:, d] - pa) ** 2)
            loss_act[d] = float(np.mean(sq_a[:max(1, int(0.75 * len(sq_a)))]))
            for k in range(6):
                if k == d:
                    continue
                des = np.column_stack((Xm[:, d], rbfs[k]))
                b = np.linalg.solve(des.T @ des + reg_rbf, des.T @ Ym[:, d])
                p = des @ b
                sq = np.sort((Ym[:, d] - p) ** 2)
                loss_dk[d, k] = float(np.mean(sq[:max(1, int(0.75 * len(sq)))]))
        rel_gains = np.zeros(6)
        for k in range(6):
            for d in range(6):
                if d != k and loss_act[d] > 1e-4:
                    rel_gains[k] += max(0.0, (loss_act[d] - loss_dk[d, k]) / loss_act[d])
        global_drv = int(np.argmax(rel_gains))

    drv_est = np.full(6, global_drv, dtype=np.int32)
    learner.driver_axis = drv_est
    rk_all = np.hstack([
        (Am == act)[:, None] * np.exp(-0.5 * ((Xm[:, global_drv:global_drv + 1] - centers) / width) ** 2)
        for act in range(5)
    ])
    reg_rbf = 1e-3 * np.eye(n_feat)
    reg_rbf[0, 0] = 0.0

    grid_x = np.linspace(-0.85, 0.85, 171, dtype=np.float64)
    rk_grid = np.exp(-0.5 * ((grid_x[:, None] - centers) / width) ** 2)
    weights_per_d = []

    for d in range(6):
        if d == global_drv and inv_err[d] < 1e-5:
            learner.gamma[d] = 1.0
            weights_per_d.append(np.zeros(n_feat, dtype=np.float64))
            continue
        des = np.column_stack((Xm[:, d], rk_all))
        b = np.linalg.solve(des.T @ des + reg_rbf, des.T @ Ym[:, d])
        for q_keep in (75, 70, 68):
            res = np.abs(Ym[:, d] - des @ b)
            thr = max(0.04, float(np.percentile(res, q_keep)))
            keep = res <= thr
            if keep.sum() >= 20:
                b = np.linalg.solve(des[keep].T @ des[keep] + reg_rbf, des[keep].T @ Ym[keep, d])
        learner.gamma[d] = float(np.clip(b[0], 0.0, 0.98))
        weights_per_d.append(b)

    bank_x = {}
    bank_r = {}
    for act in range(5):
        xg = np.zeros((len(grid_x), 6), dtype=np.float32)
        xg[:, global_drv] = grid_x.astype(np.float32)
        rg = np.zeros((len(grid_x), 6), dtype=np.float32)
        start_col = 1 + act * n_centers
        end_col = start_col + n_centers
        for d in range(6):
            if d == global_drv and inv_err[d] < 1e-5:
                rg[:, d] = 0.0
            else:
                w_act = weights_per_d[d][start_col:end_col]
                rg[:, d] = (rk_grid @ w_act).astype(np.float32)
        bank_x[act] = xg
        bank_r[act] = rg

    learner.use_outcome_node = True
    return bank_x, bank_r


def patch_learner_v102(learner, mode):
    """Patch learner instance with modular v102 mechanisms according to mode."""
    use_window = mode in ('H1_regime_window', 'H2_clean_baseline', 'H3a_adaptive_hinge', 'H3b_pure_window_cv_gate')
    use_clean_node = mode in ('H2_clean_baseline', 'H3a_adaptive_hinge', 'H3b_pure_window_cv_gate')
    use_adaptive_hinge = mode in ('H3a_adaptive_hinge', 'H3b_pure_window_cv_gate')
    use_cv_hold_gate = mode in ('H3b_pure_window_cv_gate',)

    learner.best_slot_quality = {}
    learner.best_slot_eps = {}

    if use_clean_node:
        learner._build_node_bank = lambda all_rows, excl_slots: build_node_bank_clean(learner, all_rows, excl_slots)

    def fit_slot_v102(ep_list, s, bank_x, bank_r, noise_std):
        if not ep_list:
            return None, 0.0, 0.0, None
        x = np.concatenate([e[0][e[3][:, s] > 0] for e in ep_list])
        y = np.concatenate([learner._clean_ep_residual(e, bank_x, bank_r)[e[3][:, s] > 0] for e in ep_list])
        learner.relation_fit_rows += len(x)
        if use_adaptive_hinge:
            spec = fit_relation_v102(x[:, :6], y, noise_std, True)
        else:
            from track_b_v101.fitting import fit_relation
            spec = fit_relation(x[:, :6], y, noise_std, True)
        if spec is None:
            return None, 0.0, 0.0, None
        w = learner._make_hinge_block(spec['k'], spec['d'], spec['s_dir'], spec['th'], spec['c'])
        return w, float(np.mean(y * y)), float(np.mean((y - learner._eval_block(x, w)) ** 2)), spec

    def grow_patched():
        if len(learner.fit) < 6 or len(learner.hold) < 2:
            return
        full_fit = learner.fit
        full_hold = learner.hold
        bx, br = learner._build_node_bank(full_fit, set(learner.discovered))
        learner.node_fit_rows += sum(len(e[1]) for e in full_fit)
        base_gamma, base_driver = learner.gamma.copy(), learner.driver_axis.copy()
        base_outcome = learner.use_outcome_node
        if not base_outcome:
            return

        if use_window:
            windows = []
            if len(full_fit) >= 12 and len(full_hold) >= 4:
                windows.append((full_fit[-12:], full_hold[-4:]))
            if len(full_fit) >= 24 and len(full_hold) >= 8:
                windows.append((full_fit[-24:], full_hold[-8:]))
            windows.append((full_fit, full_hold))
        else:
            windows = [(full_fit, full_hold)]

        # Precompute peak residual per slot on full_fit to detect if a sibling slot ending at the same tgt has a dominant unapproved relation
        slot_peaks = {}
        if use_clean_node:
            for s_c in range(5, 30):
                if (s_c - 5) // 5 == (s_c - 5) % 5:
                    continue
                fe_c = [e for e in full_fit if np.any(e[3][:, s_c])]
                if len(fe_c) >= 2:
                    yc = np.concatenate([learner._clean_ep_residual(e, bx, br)[e[3][:, s_c] > 0] for e in fe_c])
                    slot_peaks[s_c] = float(np.max(np.abs(yc))) if len(yc) else 0.0

        for slot in range(5, 30):
            src, tgt = divmod(slot - 5, 5)
            if src == tgt:
                continue

            # Dominant sibling check on same target action tgt
            dom_sib = set()
            if use_clean_node:
                my_peak = slot_peaks.get(slot, 0.0)
                best_sib, best_sib_peak = None, 0.0
                for s_other in range(5):
                    if s_other in (tgt, src):
                        continue
                    s_sib = 5 + 5 * s_other + tgt
                    if s_sib not in learner.discovered and slot_peaks.get(s_sib, 0.0) > best_sib_peak:
                        best_sib_peak = slot_peaks[s_sib]
                        best_sib = s_sib
                if best_sib is not None and best_sib_peak >= 0.25 and best_sib_peak >= 1.6 * my_peak:
                    dom_sib.add(best_sib)

            if slot in learner.discovered and not dom_sib:
                cbx, cbr = bx, br
            else:
                fe_all = [e for e in full_fit if np.any(e[3][:, slot])]
                if len(fe_all) < 2:
                    continue
                if slot not in learner.discovered and slot_peaks.get(slot, 0.0) < 0.065:
                    continue
                cbx, cbr = learner._build_node_bank(full_fit, set(learner.discovered) | {slot} | dom_sib)
                learner.node_fit_rows += sum(len(e[1]) for e in full_fit)
            noise = np.full(6, 0.032 if use_clean_node else 0.04)

            best_event = None
            best_win_quality = -1.0
            best_w = None
            best_spec = None
            best_fe = None

            for fit_w, hold_w in windows:
                fe = [e for e in fit_w if np.any(e[3][:, slot])]
                he = [e for e in hold_w if np.any(e[3][:, slot])]
                nf = sum(int((e[3][:, slot] > 0).sum()) for e in fe)
                nh = sum(int((e[3][:, slot] > 0).sum()) for e in he)

                if use_cv_hold_gate:
                    if nf < 5 or nh < 1 or len(fe) < 2 or len(he) < 1:
                        continue
                else:
                    if nf < 12 or nh < 8 or len(fe) < 3 or len(he) < 3:
                        continue

                w, before, after, spec = fit_slot_v102(fe, slot, cbx, cbr, noise)
                event = dict(
                    at=len(learner.curves),
                    slot=slot,
                    fit_ids=[e[4] for e in fe],
                    hold_ids=[e[4] for e in he],
                    fit_rows=nf,
                    hold_rows=nh,
                    approved=False,
                    before=before,
                    after=after,
                    spec=spec,
                )
                if w is not None and spec is not None:
                    d_out = spec['d']
                    hx = np.concatenate([e[0][e[3][:, slot] > 0] for e in he])
                    hy = np.concatenate([learner._clean_ep_residual(e, cbx, cbr)[e[3][:, slot] > 0] for e in he])
                    hp = learner._eval_block(hx, w)
                    hb, ha = float(np.mean(hy ** 2)), float(np.mean((hy - hp) ** 2))
                    hb_d = float(np.mean(hy[:, d_out] ** 2))
                    ha_d = float(np.mean((hy[:, d_out] - hp[:, d_out]) ** 2))

                    if not use_cv_hold_gate:
                        u = spec['s_dir'] * hx[:, spec['k']]
                        active = u > spec['th'] + 0.05
                        inactive = u < spec['th'] - 0.03
                        support = bool(active.sum() >= 3 and inactive.sum() >= 2 and np.ptp(u[active]) >= 0.15)
                        per_ep_gain = []
                        for e in he:
                            m = e[3][:, slot] > 0
                            ey = learner._clean_ep_residual(e, cbx, cbr)[m]
                            ep = learner._eval_block(e[0][m], w)
                            per_ep_gain.append(float(np.sum(ey ** 2) - np.sum((ey - ep) ** 2)))
                        approved = support and (hb - ha > max(0.001, 0.70 * hb)) and sum(g > 0 for g in per_ep_gain) >= 3
                        win_quality = float(before - after) if approved else -1.0
                    else:
                        pred_energy_h = float(np.mean(hp[:, d_out] ** 2))
                        fx_all = [e[0][e[3][:, slot] > 0] for e in fe]
                        fy_all = [learner._clean_ep_residual(e, cbx, cbr)[e[3][:, slot] > 0] for e in fe]
                        ep_active_gains = 0
                        ep_contradictions = 0
                        for fx_e, fy_e in zip(fx_all, fy_all):
                            fp_e = learner._eval_block(fx_e, w)
                            pe_d = fp_e[:, d_out]
                            ye_d = fy_e[:, d_out]
                            if np.max(np.abs(pe_d)) > 0.055:
                                g_e = float(np.sum(ye_d ** 2) - np.sum((ye_d - pe_d) ** 2))
                                if g_e > 0.50 * float(np.sum(ye_d ** 2)):
                                    ep_active_gains += 1
                                elif g_e < -0.002:
                                    ep_contradictions += 1

                        if pred_energy_h > 0.0035:
                            hold_ok = (hb_d - ha_d >= max(0.0018, 0.62 * hb_d)) and (ha_d <= max(0.005, 0.38 * hb_d))
                        else:
                            hold_ok = (ha_d <= 0.0035) and (hb_d <= 0.005) and (ep_active_gains >= 2) and (ep_contradictions == 0)

                        other_ok = (ha - hb) <= 0.001
                        support = bool(ep_active_gains >= 2 and ep_contradictions == 0)
                        approved = bool(support and hold_ok and other_ok)
                        # Pure-window quality metric: favors high R^2, more active samples, and low active/inactive MSE
                        r2_fit = spec.get('rel_gain', 0.0)
                        fit_na = spec.get('fit_active', 1)
                        act_mse = max(spec.get('act_mse', 1e-4), 1e-4)
                        inact_mse = max(spec.get('inact_mse', 1e-4), 1e-4)
                        win_quality = float((r2_fit ** 4) * min(fit_na, 8) / np.sqrt(act_mse + inact_mse)) if approved else -1.0

                    event.update(hold_before=hb, hold_after=ha, hold_support=support, approved=bool(approved))
                    learner.gate_rows += nh
                    if approved and win_quality > best_win_quality:
                        best_win_quality = win_quality
                        best_event = event
                        best_w = w
                        best_spec = spec
                        best_fe = fe
                if best_event is None:
                    best_event = event

            if best_event is not None:
                learner.events.append(best_event)

            if best_win_quality > 0 and best_w is not None:
                prev_quality = learner.best_slot_quality.get(slot, -1.0)
                if slot not in learner.discovered:
                    learner.discovered[slot] = len(learner.curves)
                    if str(slot) not in learner.net.blocks:
                        learner.net.add(slot)
                        learner.sgd_head.add(slot)
                        learner.optimizer.add_param_group({'params': [learner.sgd_head.blocks[str(slot)]]})
                if best_win_quality >= 0.98 * prev_quality:
                    if best_win_quality > prev_quality:
                        learner.best_slot_quality[slot] = best_win_quality
                        learner.best_slot_eps[slot] = list(best_fe)
                    learner.discovered_specs[slot] = dict(best_spec)
                    with torch.no_grad():
                        learner.net.blocks[str(slot)].copy_(torch.as_tensor(best_w))
                    learner.slot_gate[slot] = 1.0

            learner.gamma, learner.driver_axis = base_gamma.copy(), base_driver.copy()
            learner.use_outcome_node = base_outcome

        learner.node_bank_x, learner.node_bank_r = learner._build_node_bank(full_fit, set(learner.discovered))
        if use_cv_hold_gate and learner.discovered:
            for s_chk in list(learner.discovered):
                sp_chk = learner.discovered_specs.get(s_chk)
                eps_chk = learner.best_slot_eps.get(s_chk)
                if sp_chk is not None and eps_chk and abs(sp_chk.get('c', 1.0)) < 0.62:
                    d_chk = sp_chk['d']
                    x_chk = np.concatenate([e[0][e[3][:, s_chk] > 0] for e in eps_chk])
                    y_chk = np.concatenate([learner._clean_ep_residual(e, learner.node_bank_x, learner.node_bank_r)[e[3][:, s_chk] > 0] for e in eps_chk])
                    w_chk = learner.net.blocks[str(s_chk)].detach().numpy()
                    p_chk = learner._eval_block(x_chk, w_chk)
                    b_d = float(np.mean(y_chk[:, d_chk] ** 2))
                    a_d = float(np.mean((y_chk[:, d_chk] - p_chk[:, d_chk]) ** 2))
                    if b_d < 0.0018 or (b_d - a_d) < 0.55 * b_d:
                        with torch.no_grad():
                            learner.net.blocks[str(s_chk)].zero_()
                        learner.discovered.pop(s_chk, None)
                        learner.discovered_specs.pop(s_chk, None)
                        learner.best_slot_quality.pop(s_chk, None)
                        learner.best_slot_eps.pop(s_chk, None)
        learner.node_lut = learner._compile_node_lut(learner.node_bank_x, learner.node_bank_r)

    learner.grow = grow_patched


def evaluate_learner_on_seed(seed, index, mode='v101_baseline', explore_policy='passive_random'):
    """Run a specific hypothesis configuration on one development seed up to episode 144."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sp = BlindWorldSpec(seed)
    flat = [kind for kind, n in SCHEDULE for _ in range(n)]
    learner = make('growth', index, seed + 7)
    learner.v102_mode = mode

    if mode != 'v101_baseline':
        patch_learner_v102(learner, mode)

    def collect_episode_clean(kind, ep_seed, ep_idx, length=16):
        if explore_policy == 'passive_random':
            return collect_blind(kind, ep_seed, ep_idx, sp, length=length)
        env = BlindWorld(kind, ep_seed, spec=sp)
        start = initial(env.reset())
        rng = np.random.default_rng(ep_seed + 97)
        if explore_policy == 'balanced_pair_explore':
            euler = [0, 1, 2, 3, 4, 0, 2, 4, 1, 3, 0, 3, 1, 4, 2, 0, 4, 3, 2, 1]
            shift = (ep_idx * 7) % 20
            perm = rng.permutation(5) if (ep_idx % 8 >= 4) else np.arange(5)
            seq_idx = [(euler[(shift + t) % 20] + (ep_idx % 5)) % 5 for t in range(length)]
            actions = [int(perm[seq_idx[0]])]
            for t in range(1, length):
                cand = int(perm[seq_idx[t]])
                if cand == actions[-1]:
                    cand = (cand + 1) % 5
                actions.append(cand)
            actions = np.asarray(actions, dtype=np.int64)
            out = [env.step(int(a)) for a in actions]
            return Episode(f'e/{ep_idx}', start, actions, np.stack(out))
        elif explore_policy == 'active_excitation_explore':
            is_hold_slot = ((len(learner.curves) + 1) % 4 == 0)
            target_pool = learner.hold[-4:] if is_hold_slot else learner.fit[-12:]
            slot_counts = np.zeros(30, dtype=np.int32)
            slot_u_vals = {s: [] for s in range(5, 30)}
            for e in target_pool:
                rt = e[3]
                for s in range(5, 30):
                    m = rt[:, s] > 0
                    slot_counts[s] += int(m.sum())
                    if m.any():
                        slot_u_vals[s].append(e[0][m, :6])
            actions = []
            out = []
            cur_obs = start[:6].copy()
            prev_a = -1
            used_slots_in_ep = set()
            for t in range(length):
                if prev_a < 0:
                    # Rotate starting action across episodes while favoring actions with lowest outgoing counts
                    out_totals = [
                        sum(slot_counts[5 + 5 * a0 + a1] for a1 in range(5) if a1 != a0)
                        for a0 in range(5)
                    ]
                    min_tot = min(out_totals)
                    cands_a0 = [a0 for a0 in range(5) if out_totals[a0] <= min_tot + 1]
                    a = int(cands_a0[ep_idx % len(cands_a0)])
                else:
                    # Strictly enforce balanced non-self pair coverage within +/-1 of min outgoing count,
                    # and use coordinate boundary excitation to select the most informative action pair!
                    avail = [c_a for c_a in range(5) if c_a != prev_a and (5 + 5 * prev_a + c_a) not in used_slots_in_ep]
                    if not avail:
                        avail = [c_a for c_a in range(5) if c_a != prev_a]
                    min_cnt = min(slot_counts[5 + 5 * prev_a + c_a] for c_a in avail)
                    best_a = None
                    best_score = -1e9
                    for cand_a in avail:
                        s = 5 + 5 * prev_a + cand_a
                        cnt = slot_counts[s]
                        if cnt > min_cnt + 1:
                            continue
                        novelty_bonus = 0.0
                        if slot_u_vals[s]:
                            past_x = np.concatenate(slot_u_vals[s], axis=0)
                            min_x = np.min(past_x, axis=0)
                            max_x = np.max(past_x, axis=0)
                            out_of_range = np.maximum(cur_obs - max_x, 0.0) + np.maximum(min_x - cur_obs, 0.0)
                            novelty_bonus = 4.0 * float(np.sum(out_of_range)) + 4.0 * float(np.max(out_of_range))
                        else:
                            novelty_bonus = 2.0 * float(np.max(np.abs(cur_obs)))
                        next_need = sum(1.0 / (1.0 + slot_counts[5 + 5 * cand_a + a2]) for a2 in range(5) if a2 != cand_a)
                        score = -6.0 * (cnt - min_cnt) + novelty_bonus + 0.4 * next_need + 1e-3 * float(rng.uniform())
                        if score > best_score:
                            best_score = score
                            best_a = cand_a
                    a = int(best_a)
                    used_slots_in_ep.add(5 + 5 * prev_a + a)
                    slot_counts[5 + 5 * prev_a + a] += 1
                cur_obs = env.step(a)
                prev_a = a
                actions.append(a)
                out.append(cur_obs)
            return Episode(f'e/{ep_idx}', start, np.asarray(actions, dtype=np.int64), np.stack(out))
        raise ValueError(explore_policy)

    for n in range(len(flat)):
        ep = collect_episode_clean(flat[n], seed + 1000 + n * 53, n, length=16)
        learner.observe(ep)
        if n + 1 == ZERO_SHOT:
            disc_112 = discovery(learner, seed)
            tasks = suite(seed)
            eligible = [t for t in tasks if t['eligible']]
            plans_112 = [execute(learner, seed, t) for t in eligible]
            succ_112 = float(np.mean([int(p['success']) for p in plans_112])) if eligible else None
            regret_112 = float(np.mean([p['regret'] for p in plans_112])) if eligible else None
            pred_112 = float(np.mean([p['mse'] for p in prediction(learner, seed)]))
        elif n + 1 == POST:
            disc_128 = discovery(learner, seed)
        elif n + 1 == len(flat):
            disc_144 = discovery(learner, seed)
            pred_144 = prediction(learner, seed)
            old_mse_144 = float(pred_144[0]['mse'])

    post_m = set(disc_128['matched'])
    end_m = set(disc_144['matched'])
    retention = len(post_m & end_m) / len(post_m) if post_m else None
    truth_names = {r['slot']: name for name, r in sp.relations.items()}
    matched_names = [truth_names[s] for s in disc_112['matched'] if s in truth_names]
    found_names = [truth_names.get(s, f'FALSE_{s}') for s in disc_112['discovered']]

    return dict(
        seed=seed,
        mode=mode,
        explore_policy=explore_policy,
        zero_shot_success=succ_112,
        zero_shot_regret=regret_112,
        prediction_mse_112=pred_112,
        old_mse_144=old_mse_144,
        precision_112=disc_112['precision'],
        recall_112=disc_112['recall'],
        slot_precision_112=disc_112['slot_precision'],
        slot_recall_112=disc_112['slot_recall'],
        wrong_approval_rate=disc_112['wrong_approval_rate'],
        false_slot_approval_rate=disc_112['false_slot_approval_rate'],
        matched_names_112=matched_names,
        found_names_112=found_names,
        retention_128_144=retention,
        train_seconds=round(learner.train_seconds, 3),
    )


def main():
    configs = [
        ('H3b_pure_window_cv_gate', 'passive_random'),
        ('H3b_pure_window_cv_gate', 'balanced_pair_explore'),
        ('H3b_pure_window_cv_gate', 'active_excitation_explore'),
    ]
    all_results = []
    for mode, policy in configs:
        tag = f"{mode}__{policy}"
        print(f"\n--- Running {tag} on 5 fresh development seeds ---")
        seed_rows = []
        for idx, seed in enumerate(DEV_SEEDS):
            r = evaluate_learner_on_seed(seed, idx, mode=mode, explore_policy=policy)
            seed_rows.append(r)
            print(
                f"  Seed {seed}: succ={r['zero_shot_success']} | recall={r['recall_112']:.3f} "
                f"(slot_rec={r['slot_recall_112']:.3f}) | prec={r['precision_112']} "
                f"| false_slot={r['false_slot_approval_rate']} | matched={r['matched_names_112']} | found={r['found_names_112']}"
            )
        succ_vals = [r['zero_shot_success'] for r in seed_rows if r['zero_shot_success'] is not None]
        rec_vals = [r['recall_112'] for r in seed_rows]
        srec_vals = [r['slot_recall_112'] for r in seed_rows]
        prec_vals = [r['precision_112'] for r in seed_rows if r['precision_112'] is not None]
        fslot_vals = [r['false_slot_approval_rate'] for r in seed_rows if r['false_slot_approval_rate'] is not None]
        ret_vals = [r['retention_128_144'] for r in seed_rows if r['retention_128_144'] is not None]
        summary = dict(
            tag=tag,
            mode=mode,
            explore_policy=policy,
            mean_zero_shot_success=float(np.mean(succ_vals)) if succ_vals else None,
            mean_recall_112=float(np.mean(rec_vals)),
            mean_slot_recall_112=float(np.mean(srec_vals)),
            mean_precision_112=float(np.mean(prec_vals)) if prec_vals else None,
            mean_false_slot_rate=float(np.mean(fslot_vals)) if fslot_vals else 0.0,
            mean_retention_128_144=float(np.mean(ret_vals)) if ret_vals else None,
            mean_prediction_mse_112=float(np.mean([r['prediction_mse_112'] for r in seed_rows])),
            mean_old_mse_144=float(np.mean([r['old_mse_144'] for r in seed_rows])),
            mean_train_seconds=float(np.mean([r['train_seconds'] for r in seed_rows])),
            seeds=seed_rows,
        )
        all_results.append(summary)
        print(
            f"==> SUMMARY {tag}: Zero-Shot Success={summary['mean_zero_shot_success']} | "
            f"Recall={summary['mean_recall_112']:.3f} (Slot={summary['mean_slot_recall_112']:.3f}) | "
            f"Precision={summary['mean_precision_112']} | FalseSlot={summary['mean_false_slot_rate']:.3f} | "
            f"Retention={summary['mean_retention_128_144']} | TrainSec={summary['mean_train_seconds']:.2f}s"
        )

    out_path = Path('results/v102_pure_window_comparison.json')
    out_path.write_text(json.dumps(all_results, indent=2), encoding='utf-8')
    print("\nSaved results/v102_pure_window_comparison.json")


if __name__ == '__main__':
    main()
