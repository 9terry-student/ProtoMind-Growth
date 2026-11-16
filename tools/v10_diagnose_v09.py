"""Priority failure diagnosis on preserved v0.9 baseline (51321d01dc84a882352561c51ab424a608645918).

Separates:
1. Per-goal oracle reachability of AB chain tasks across stages and models.
2. Unreachable fallback cases in track_b_v09/worlds.py task generation.
3. Actual per-relation experience vs v0.9 growth-gate minimum sample thresholds.
4. Relation formation failure, coefficient estimation failure, cross-regime interference,
   and multi-step rollout drift.
5. Post-hoc counterfactual ladder using oracle relations and actual intermediate observations.
"""
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import torch
from track_b_origin.persistence import write_json
from track_b_origin.representation import initial, advance
from track_b_v05.core import features
from track_b_v09.experiment import ROOT, OFFSETS, restore, cases
from track_b_v09.planner import choose
from track_b_v09.worlds import World, KINDS, SCHEDULE, oracle, sequences

SPECS_V09 = (
    (2, 2, .1, 'reachable'),
    (4, 2, .55, 'reachable'),
    (5, 2, 1., 'reachable'),
    (4, 3, .25, 'reachable'),
    (5, 3, .65, 'unreachable'),
    (3, 2, -.25, 'easy'),
    (5, 2, 1.8, 'composition'),
)


def audit_reachability_and_fallbacks():
    fallback_rows = []
    ab_goal_rows = []
    for stage in ('development', 'confirmation'):
        for m in range(5):
            seed = OFFSETS[stage] + m * 10000 + 500000
            for kind in KINDS:
                cached = cases(kind, seed)
                for i, (h, axis, goal, stratum) in enumerate(SPECS_V09):
                    hit_attempt = None
                    for attempt in range(64):
                        env = World(kind, seed + i * 37 + attempt * 101)
                        start = initial(env.reset())
                        stats = oracle(env, start, h, axis, goal)
                        ok = (
                            (stats['best'] <= .12 and stats['fraction'] <= .5) if stratum == 'reachable' else
                            (stats['best'] > .12 if stratum == 'unreachable' else
                             stats['fraction'] > .5 if stratum == 'easy' else stats['best'] <= .12)
                        )
                        if ok:
                            hit_attempt = attempt
                            break
                    env_u, start_u, h_u, axis_u, goal_u, tol_u, truth = cached[i]
                    old_truth = oracle(World('old', env_u.seed), start_u.copy(), h_u, axis_u, goal_u)
                    a_truth = oracle(World('A', env_u.seed), start_u.copy(), h_u, axis_u, goal_u)
                    b_truth = oracle(World('B', env_u.seed), start_u.copy(), h_u, axis_u, goal_u)
                    row = dict(
                        stage=stage, model=m, kind=kind, task=i, stratum=stratum,
                        horizon=h, axis=axis, goal=goal, tolerance=tol_u,
                        hit_attempt=hit_attempt, used_fallback=(hit_attempt is None),
                        oracle_best=truth['best'], oracle_fraction=truth['fraction'],
                        oracle_span=truth['span'], reachable=(truth['best'] <= tol_u),
                        optimal_actions=truth['optimal_actions'],
                        x0=float(start_u[0]),
                        reachable_in_old=(old_truth['best'] <= tol_u),
                        reachable_in_A_only=(a_truth['best'] <= tol_u),
                        reachable_in_B_only=(b_truth['best'] <= tol_u),
                        uniquely_requires_new_relation=(truth['best'] <= tol_u and old_truth['best'] > tol_u),
                        uniquely_requires_AB_composition=(
                            truth['best'] <= tol_u and old_truth['best'] > tol_u
                            and a_truth['best'] > tol_u and b_truth['best'] > tol_u
                        ),
                    )
                    fallback_rows.append(row)
                    if kind == 'AB':
                        ab_goal_rows.append(row)
    fallback_hits = [r for r in fallback_rows if r['used_fallback']]
    unreachable_fallbacks = [r for r in fallback_hits if not r['reachable'] and r['stratum'] != 'unreachable']
    return dict(
        total_evaluated_specs=len(fallback_rows),
        fallback_count=len(fallback_hits),
        unreachable_fallback_count=len(unreachable_fallbacks),
        unreachable_fallback_breakdown={
            f"{r['kind']}_task{r['task']}_{r['stratum']}": sum(
                1 for x in unreachable_fallbacks
                if x['kind'] == r['kind'] and x['task'] == r['task'] and x['stage'] == 'confirmation'
            )
            for r in unreachable_fallbacks if r['stage'] == 'confirmation'
        },
        phase_A_tasks_uniquely_requiring_A_in_confirmation=sum(
            1 for r in fallback_rows
            if r['stage'] == 'confirmation' and r['kind'] == 'A' and r['uniquely_requires_new_relation']
        ),
        phase_B_tasks_uniquely_requiring_B_in_confirmation=sum(
            1 for r in fallback_rows
            if r['stage'] == 'confirmation' and r['kind'] == 'B' and r['uniquely_requires_new_relation']
        ),
        ab_confirmation_tasks=[r for r in ab_goal_rows if r['stage'] == 'confirmation'],
        all_rows=fallback_rows,
    )


def audit_sample_counts_vs_gate():
    phase_slices = (('shift', 8, 24, 7), ('A', 24, 40, 13), ('B', 40, 56, 24), ('AB', 56, 72, 24), ('reverse', 72, 88, 7))
    rows = []
    for stage, folder in (('development', 'results/v09_development'), ('confirmation', 'results/v09_confirmation')):
        for m in range(5):
            path = ROOT / folder / 'checkpoints' / f'm{m}_growth.pt'
            if not path.exists():
                continue
            st = restore(path)
            learner = st['learner']
            raw = st['raw']
            for phase_name, start_ep, end_ep, slot in phase_slices:
                fit_rows = hold_rows = fit_eps = hold_eps = active_rows = 0
                for idx in range(start_ep, end_ep):
                    ep = raw[idx]
                    x = ep.histories(); a = ep.actions; y = ep.outcomes
                    _, _, target = learner.base.nodes(x, a)
                    source = np.roll(target, 1); source[0] = -1
                    base, _, route = learner.prepare(x, a, source)
                    ms = route[:, slot] > 0
                    cnt = int(ms.sum())
                    if (idx + 1) % 4 == 0:
                        hold_rows += cnt
                        if cnt > 0:
                            hold_eps += 1
                    else:
                        fit_rows += cnt
                        if cnt > 0:
                            fit_eps += 1
                    if cnt > 0:
                        if slot == 13:
                            active_rows += int((x[ms, 0] + 0.3 > 0).sum())
                        elif slot == 24:
                            active_rows += int((x[ms, 3] > 0).sum())
                        else:
                            active_rows += int((x[ms, 0] > 0).sum())
                rows.append(dict(
                    stage=stage, model=m, phase=phase_name, slot=slot,
                    fit_rows=fit_rows, required_fit_rows=12,
                    hold_rows=hold_rows, required_hold_rows=6,
                    fit_episodes=fit_eps, required_fit_episodes=3,
                    hold_episodes=hold_eps, required_hold_episodes=3,
                    active_state_rows=active_rows,
                    passes_within_phase=(fit_rows >= 12 and hold_rows >= 6 and fit_eps >= 3 and hold_eps >= 3),
                ))
    conf_A = [r for r in rows if r['stage'] == 'confirmation' and r['phase'] == 'A']
    conf_B = [r for r in rows if r['stage'] == 'confirmation' and r['phase'] == 'B']
    return dict(
        theoretical_expected_per_16ep_phase=dict(
            total_pair_transitions=16 * 11,
            fit_pair_transitions=12 * 11,
            hold_pair_transitions=4 * 11,
            expected_fit_rows_per_pair=round(132 / 25, 3),
            expected_hold_rows_per_pair=round(44 / 25, 3),
            v09_gate_required_fit_rows=12,
            v09_gate_required_hold_rows=6,
        ),
        confirmation_phase_A_slot13=dict(
            mean_fit_rows=float(np.mean([r['fit_rows'] for r in conf_A])),
            mean_hold_rows=float(np.mean([r['hold_rows'] for r in conf_A])),
            mean_active_rows=float(np.mean([r['active_state_rows'] for r in conf_A])),
            models_passing_within_phase=sum(r['passes_within_phase'] for r in conf_A),
        ),
        confirmation_phase_B_slot24=dict(
            mean_fit_rows=float(np.mean([r['fit_rows'] for r in conf_B])),
            mean_hold_rows=float(np.mean([r['hold_rows'] for r in conf_B])),
            mean_active_rows=float(np.mean([r['active_state_rows'] for r in conf_B])),
            models_passing_within_phase=sum(r['passes_within_phase'] for r in conf_B),
        ),
        rows=rows,
    )


def fit_coord_zero_intercept(X_on, R_on, R_off=None):
    f_on = features(X_on)
    W = np.zeros((19, 6), dtype=np.float64)
    for out_dim in range(6):
        y = R_on[:, out_dim].astype(np.float64)
        if np.max(np.abs(y)) < 0.12 or np.mean(y ** 2) < 0.003:
            continue
        best_score = float(np.mean(y ** 2))
        best_w = np.zeros(19)
        for k in range(6):
            j_pos = 7 + k
            fj = f_on[:, j_pos]
            pos_mask = fj > 1e-4
            if pos_mask.sum() >= 1:
                inact_vals = list(y[fj <= 0.04])
                if R_off is not None and len(R_off):
                    inact_vals.extend(R_off[:, out_dim].tolist())
                b0 = float(np.mean(inact_vals)) if len(inact_vals) >= 2 else 0.0
                y_adj = y - b0
                denom = float(fj @ fj)
                c = float(fj @ y_adj) / (denom + 1e-4 + 0.005 * denom)
                if c > 0.2:
                    mse = float(np.mean((y_adj - fj * c) ** 2))
                    if mse < 0.35 * best_score:
                        best_score = mse
                        w = np.zeros(19); w[j_pos] = c; best_w = w
            if pos_mask.sum() >= 2 and len(y) >= 4:
                cols = [0, 1 + k, 7 + k]
                Fk = f_on[:, cols]
                ck = np.linalg.solve(Fk.T @ Fk + 0.05 * np.eye(3), Fk.T @ y)
                mse_k = float(np.mean((y - Fk @ ck) ** 2))
                if mse_k < 0.60 * best_score:
                    best_score = mse_k
                    w = np.zeros(19)
                    for idx_c, col_c in enumerate(cols):
                        w[col_c] = ck[idx_c]
                    best_w = w
        W[:, out_dim] = best_w
    return W.astype(np.float32)


def audit_bottlenecks_and_counterfactuals():
    bottleneck_rows = []
    ladder_modes = (
        'v09_growth_learned',
        'v09_all_pairs_learned',
        'oracle_A_only',
        'oracle_B_only',
        'phase_isolated_ridge19',
        'phase_isolated_sparse_naive_rollout',
        'phase_isolated_sparse_compositional_rollout',
        'oracle_A_oracle_B_naive_rollout',
        'oracle_A_oracle_B_actual_intermediate_obs',
    )
    ladder_results = {mode: [] for mode in ladder_modes}

    for m in range(5):
        st_g = restore(ROOT / 'results/v09_confirmation/checkpoints' / f'm{m}_growth.pt')
        st_all = restore(ROOT / 'results/v09_confirmation/checkpoints' / f'm{m}_all_pairs.pt')
        learner_g = st_g['learner']
        learner_all = st_all['learner']
        raw = st_g['raw']
        snaps_g = {s['metadata']['step']: s['weights'] for s in learner_g.knowledge}
        snaps_all = {s['metadata']['step']: s['weights'] for s in learner_all.knowledge}

        w13_all_40 = snaps_all[40]['blocks.13'][:, 3].numpy()
        w13_all_56 = snaps_all[56]['blocks.13'][:, 3].numpy()
        w24_all_56 = snaps_all[56]['blocks.24'][:, 2].numpy()
        w24_all_72 = snaps_all[72]['blocks.24'][:, 2].numpy()

        # Extract phase-isolated vs global-pooled observations for slots 13 and 24
        def get_slot_obs(ep_slice, slot):
            xs, rs = [], []
            for idx in range(*ep_slice.indices(len(raw))):
                ep = raw[idx]; x = ep.histories(); a = ep.actions; y = ep.outcomes
                _, _, target = learner_g.base.nodes(x, a)
                source = np.roll(target, 1); source[0] = -1
                base, _, route = learner_g.prepare(x, a, source)
                ms = route[:, slot] > 0
                if ms.any():
                    xs.append(x[ms]); rs.append((y - base)[ms])
            return np.concatenate(xs), np.concatenate(rs)

        xA_on, rA_on = get_slot_obs(slice(24, 40), 13)
        xA_off, rA_off = get_slot_obs(slice(0, 24), 13)
        xA_pool, rA_pool = get_slot_obs(slice(0, 56), 13)
        xB_on, rB_on = get_slot_obs(slice(40, 56), 24)
        xB_off, rB_off = get_slot_obs(slice(0, 24), 24)
        xB_pool, rB_pool = get_slot_obs(slice(0, 56), 24)

        fA_on = features(xA_on); fA_pool = features(xA_pool)
        fB_on = features(xB_on); fB_pool = features(xB_pool)
        wA_ridge_on = np.linalg.solve(fA_on.T @ fA_on + 0.4 * np.eye(19), fA_on.T @ rA_on).astype(np.float32)
        wA_ridge_pool = np.linalg.solve(fA_pool.T @ fA_pool + 0.4 * np.eye(19), fA_pool.T @ rA_pool).astype(np.float32)
        wB_ridge_on = np.linalg.solve(fB_on.T @ fB_on + 0.4 * np.eye(19), fB_on.T @ rB_on).astype(np.float32)
        wB_ridge_pool = np.linalg.solve(fB_pool.T @ fB_pool + 0.4 * np.eye(19), fB_pool.T @ rB_pool).astype(np.float32)

        wA_sparse = fit_coord_zero_intercept(xA_on, rA_on, rA_off)
        wB_sparse = fit_coord_zero_intercept(xB_on, rB_on, rB_off)

        # Estimate state carry-over gamma from episodes 0..56
        X_all = np.concatenate([raw[i].histories()[:, :6] for i in range(56)])
        Y_all = np.concatenate([raw[i].outcomes for i in range(56)])
        A_all = np.concatenate([raw[i].actions for i in range(56)])
        gamma = np.zeros(6, dtype=np.float32)
        for d_ax in range(1, 6):
            design = np.column_stack((X_all[:, d_ax], np.ones(len(X_all)), X_all[:, 0], np.eye(5)[A_all]))
            coef = np.linalg.lstsq(design, Y_all[:, d_ax], rcond=None)[0]
            gamma[d_ax] = float(np.clip(coef[0], 0.0, 0.95))

        bottleneck_rows.append(dict(
            model=m,
            growth_has_slot13_at_40=('blocks.13' in snaps_g[40]),
            growth_has_slot13_at_56=('blocks.13' in snaps_g[56]),
            growth_has_slot24_at_56=('blocks.24' in snaps_g[56]),
            growth_has_both_at_56=('blocks.13' in snaps_g[56] and 'blocks.24' in snaps_g[56]),
            growth_has_both_at_72=('blocks.13' in snaps_g[72] and 'blocks.24' in snaps_g[72]),
            all_pairs_slot24_slope_at_56=float(w24_all_56[10]),
            all_pairs_slot24_slope_at_72=float(w24_all_72[10]),
            ridge19_pooled_slot24_slope=float(wB_ridge_pool[10, 2]),
            ridge19_isolated_slot24_slope=float(wB_ridge_on[10, 2]),
            sparse_isolated_slot24_slope=float(wB_sparse[10, 2]),
            true_slot24_slope=1.6,
            slot13_norm_at_40=float(np.linalg.norm(w13_all_40)),
            slot13_norm_at_56=float(np.linalg.norm(w13_all_56)),
            ridge19_isolated_vs_pooled_slot13_energy_ratio=float(
                np.linalg.norm(fA_on @ wA_ridge_pool[:, 3]) / (np.linalg.norm(fA_on @ wA_ridge_on[:, 3]) + 1e-9)
            ),
        ))

        # Restore snapshot 56 on learner_g and learner_all
        lg56 = deepcopy(learner_g)
        lg56.net.blocks = torch.nn.ParameterDict({k: v for k, v in lg56.net.blocks.items() if 'blocks.' + k in snaps_g[56]})
        lg56.net.load_state_dict(snaps_g[56])
        la56 = deepcopy(learner_all)
        la56.net.load_state_dict(snaps_all[56])

        seed = OFFSETS['confirmation'] + m * 10000 + 500000
        ab_cases = cases('AB', seed)

        for mode in ladder_modes:
            task_outcomes = []
            for j, (original, start, h, axis, goal, tol, truth) in enumerate(ab_cases):
                env = deepcopy(original); history = start.copy(); source = -1; acts = []
                delta_cur = np.zeros(6, dtype=np.float32)
                for remaining in range(h, 0, -1):
                    seq = sequences(remaining)
                    if mode == 'phase_isolated_sparse_compositional_rollout':
                        h_base = np.repeat(history[None], len(seq), axis=0)
                        if np.linalg.norm(delta_cur) > 0:
                            h_base[:, :6] -= delta_cur[None]
                        s_cur = np.full(len(seq), source)
                        delta_state = np.repeat(delta_cur[None], len(seq), axis=0)
                        for act in seq.T:
                            base_pred, s_cur, route_cur = lg56.prepare(h_base, act, s_cur)
                            x_comp = h_base.copy(); x_comp[:, :6] += delta_state
                            f_comp = features(x_comp)
                            rel_delta = np.zeros_like(base_pred)
                            m13 = route_cur[:, 13] > 0; m24 = route_cur[:, 24] > 0
                            if m13.any():
                                rel_delta[m13] += f_comp[m13] @ wA_sparse
                            if m24.any():
                                rel_delta[m24] += f_comp[m24] @ wB_sparse
                            delta_state = delta_state * gamma[None, :] + rel_delta
                            pred_comp = base_pred + delta_state
                            h_base = advance(h_base, act, base_pred)
                        action = int(seq[int(np.argmin(np.abs(pred_comp[:, axis] - goal))), 0])
                        h_b = history[None].copy(); h_b[0, :6] -= delta_cur
                        _, target_p, route_p = lg56.prepare(h_b, np.array([action]), np.array([source]))
                        f_c = features(history[None])
                        rel_d = np.zeros(6, dtype=np.float32)
                        if route_p[0, 13] > 0:
                            rel_d += (f_c @ wA_sparse)[0]
                        if route_p[0, 24] > 0:
                            rel_d += (f_c @ wB_sparse)[0]
                        actual = env.step(action); acts.append(action)
                        delta_cur = delta_cur * gamma + rel_d
                        history = advance(history, action, actual); source = int(target_p[0])
                    else:
                        h_roll = np.repeat(history[None], len(seq), axis=0)
                        s_roll = np.full(len(seq), source)
                        obs_real = np.repeat(history[None, :6], len(seq), axis=0)
                        prev_real = np.full(len(seq), -1 if source < 0 else lg56.map[source])
                        for step_i, act in enumerate(seq.T):
                            if mode == 'v09_growth_learned':
                                pred, s_roll = lg56.predict(h_roll, act, s_roll, planning=True)
                            elif mode == 'v09_all_pairs_learned':
                                pred, s_roll = la56.predict(h_roll, act, s_roll, planning=True)
                            else:
                                base_p, s_roll, route_p = lg56.prepare(h_roll, act, s_roll)
                                with torch.no_grad():
                                    corr_p = lg56.correction(h_roll, act, route_p).numpy()
                                pred = base_p + corr_p if mode in ('oracle_A_only', 'oracle_B_only', 'oracle_A_oracle_B_naive_rollout', 'oracle_A_oracle_B_actual_intermediate_obs') else base_p.copy()
                                f_p = features(h_roll)
                                m13 = route_p[:, 13] > 0; m24 = route_p[:, 24] > 0
                                if mode in ('oracle_A_only', 'oracle_A_oracle_B_naive_rollout', 'oracle_A_oracle_B_actual_intermediate_obs') and m13.any():
                                    pred[m13, 3] = base_p[m13, 3] + 1.3 * np.maximum(h_roll[m13, 0] + 0.3, 0)
                                if mode in ('oracle_B_only', 'oracle_A_oracle_B_naive_rollout', 'oracle_A_oracle_B_actual_intermediate_obs') and m24.any():
                                    pred[m24, 2] = base_p[m24, 2] + 1.6 * np.maximum(h_roll[m24, 3], 0)
                                if mode == 'phase_isolated_ridge19':
                                    if m13.any():
                                        pred[m13] = base_p[m13] + f_p[m13] @ wA_ridge_on
                                    if m24.any():
                                        pred[m24] = base_p[m24] + f_p[m24] @ wB_ridge_on
                                if mode == 'phase_isolated_sparse_naive_rollout':
                                    if m13.any():
                                        pred[m13] = base_p[m13] + f_p[m13] @ wA_sparse
                                    if m24.any():
                                        pred[m24] = base_p[m24] + f_p[m24] @ wB_sparse
                            if mode == 'oracle_A_oracle_B_actual_intermediate_obs':
                                obs_real = env.transition(obs_real, act, prev_real); prev_real = act
                                if step_i < remaining - 1:
                                    h_roll = advance(h_roll, act, obs_real)
                            else:
                                h_roll = advance(h_roll, act, pred)
                        action = int(seq[int(np.argmin(np.abs(pred[:, axis] - goal))), 0])
                        _, target_p = lg56.predict(history[None], np.array([action]), np.array([source]), planning=True)
                        actual = env.step(action); acts.append(action)
                        history = advance(history, action, actual); source = int(target_p[0])
                err = float(abs(actual[axis] - goal))
                task_outcomes.append(dict(
                    task=j, reachable=(truth['best'] <= tol),
                    success=(err <= tol), error=err, regret=max(0., err - truth['best']),
                    actions=acts, optimal_actions=truth['optimal_actions'],
                ))
            ladder_results[mode].append(dict(
                model=m,
                chain_task6_success=bool(task_outcomes[6]['success']),
                chain_task6_error=task_outcomes[6]['error'],
                chain_task6_regret=task_outcomes[6]['regret'],
                ab_reachable_success=float(np.mean([t['success'] for t in task_outcomes if t['reachable']])),
                ab_mean_regret=float(np.mean([t['regret'] for t in task_outcomes])),
                tasks=task_outcomes,
            ))

    ladder_summary = {}
    for mode, m_rows in ladder_results.items():
        ladder_summary[mode] = dict(
            chain_task6_success_count=sum(int(r['chain_task6_success']) for r in m_rows),
            chain_task6_success_rate=float(np.mean([r['chain_task6_success'] for r in m_rows])),
            chain_task6_mean_regret=float(np.mean([r['chain_task6_regret'] for r in m_rows])),
            ab_reachable_success_rate=float(np.mean([r['ab_reachable_success'] for r in m_rows])),
            ab_mean_regret=float(np.mean([r['ab_mean_regret'] for r in m_rows])),
        )
    return dict(
        bottleneck_per_model=bottleneck_rows,
        posthoc_counterfactual_ladder_summary=ladder_summary,
        posthoc_counterfactual_ladder_per_model=ladder_results,
    )


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    reachability = audit_reachability_and_fallbacks()
    samples = audit_sample_counts_vs_gate()
    bottlenecks = audit_bottlenecks_and_counterfactuals()
    report = dict(
        baseline_commit='51321d01dc84a882352561c51ab424a608645918',
        purpose='Priority failure diagnosis on preserved v0.9 baseline; confirmation data used strictly for failure diagnosis',
        reachability_and_fallbacks={k: v for k, v in reachability.items() if k != 'all_rows'},
        sample_counts_vs_gate=samples,
        bottlenecks_and_counterfactuals=bottlenecks,
        reachability_all_rows=reachability['all_rows'],
    )
    out_path = ROOT / 'results/v10_v09_diagnosis.json'
    write_json(out_path, report)
    print(json.dumps({
        'unreachable_fallbacks_in_v09': reachability['unreachable_fallback_breakdown'],
        'phase_A_unique_tasks': reachability['phase_A_tasks_uniquely_requiring_A_in_confirmation'],
        'phase_B_unique_tasks': reachability['phase_B_tasks_uniquely_requiring_B_in_confirmation'],
        'sample_efficiency_vs_gate': {
            'phase_A_slot13': samples['confirmation_phase_A_slot13'],
            'phase_B_slot24': samples['confirmation_phase_B_slot24'],
        },
        'ladder': bottlenecks['posthoc_counterfactual_ladder_summary'],
    }, indent=2))


if __name__ == '__main__':
    main()
