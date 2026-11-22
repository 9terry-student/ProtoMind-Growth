"""Strictly blind Pre-Action Context Validity Planner & Competitive Policy Suite (Track B v0.10.8).

Information & safety boundaries:
- Never imports worlds, experiment, evaluation, ghost_benchmark, or oracle modules.
- Never receives hidden context/regime labels or oracle truth.
- Never mutates persistent learner.slot_gate, learner.net.blocks, learner.fit/hold, or
  the persistent RelationValidityTracker during evaluation episodes.
- Separates and logs all four decision metrics cleanly:
  1. Pre-Action Decision (before first goal action, 0 probes)
  2. Probe-Assisted Decision (after budgeted active verification, accounting exact probe steps & resets)
  3. Closed-Loop Recovery (execution feedback after step 0, tracking refutation step, wasted actions,
     remaining horizon, rescued vs false-refutation-broke-plan)
  4. Post-Learning Performance (evaluated after additional context episodes)

Competitive Policies (Section 4.B2):
- P0_always_on             : all stored relations enabled (v0.10.2/v0.10.6 baseline)
- P1_current_gate          : directly applies learner.slot_gate to planning (ablation)
- P2_reachability_fallback : gated first; falls back to always_on if best_gated_err > fallback_tol
- P3_exec_feedback         : v0.10.7 ExecutionFeedbackPlanner (always_on start + post-step refutation)
- P4_pre_action_validity   : RelationValidityTracker + plan-critical disagreement probing + closed-loop feedback
- P5_matched_budget_probe  : matched probe step/reset budget with unguided random slot probing + same tracker
"""
from itertools import product
from time import process_time
import numpy as np

from track_b_origin.representation import advance
from track_b_v101.contextual_gate import (
    _infer_target_axis,
    choose_with_gate,
    predict_single_step_gated,
    rollout_sequences_gated,
)
from track_b_v101.context_validity import (
    STATUS_CONFIRMED,
    STATUS_CONTRADICTED,
    STATUS_UNTESTED,
    RelationValidityTracker,
)


V108_PLANNER_POLICIES = (
    'P0_always_on',
    'P1_current_gate',
    'P2_reachability_fallback',
    'P3_exec_feedback',
    'P4_pre_action_validity',
    'P5_matched_budget_probe',
)


def _best_sequence(learner, history, horizon, axis, goal, source=-1, gate_override=None):
    learner.planning_anchor = history[:6].copy()
    seq = np.asarray(list(product(range(5), repeat=horizon)), dtype=np.int64)
    pred = rollout_sequences_gated(learner, history, seq, source=source, gate_override=gate_override)
    errs = np.abs(pred[:, axis] - goal)
    idx = int(np.argmin(errs))
    return seq[idx].tolist(), float(errs[idx])


def _firing_slots_in_sequence(learner, history, seq_list, gate_override=None, source=-1, thresh=0.06):
    """Roll out a single action sequence internally (0 env steps) and return slots that fire."""
    if not getattr(learner, 'use_outcome_node', False) or not learner.discovered:
        return []
    h_base = np.array(history, dtype=np.float32, copy=True)[None, :]
    delta_state = np.zeros((1, 6), dtype=np.float32)
    s_cur = np.array([int(source)], dtype=np.int64)
    prev_a = -1
    fired = []
    for step_i, a in enumerate(seq_list):
        act_arr = np.array([int(a)], dtype=np.int64)
        base_pred, s_cur, _ = learner.prepare(h_base, act_arr, s_cur)
        n_corr = learner.node_correction(h_base[:, :6], act_arr, base_pred=base_pred, planning=True)
        base_step = base_pred + n_corr
        x_comp = h_base.copy()
        x_comp[:, :6] += delta_state
        rel_delta = np.zeros((1, 6), dtype=np.float32)
        if prev_a >= 0 and prev_a != int(a):
            slot = 5 + 5 * int(prev_a) + int(a)
            g = 1.0 if gate_override is None else float(gate_override.get(slot, 1.0))
            key = str(slot)
            if g > 0.0 and slot in learner.discovered and key in learner.net.blocks:
                w = learner.net.blocks[key].detach().numpy()
                if float(np.linalg.norm(w)) >= 1e-6:
                    d = _infer_target_axis(learner, slot, w)
                    rel = learner._eval_block(x_comp, w)[0]
                    if abs(float(rel[d])) > thresh:
                        fired.append(dict(slot=int(slot), step=int(step_i), rel_d=round(float(rel[d]), 4)))
                    rel_delta[0] = g * rel
        delta_state = delta_state * learner.gamma[None, :] + rel_delta
        h_base = advance(h_base, act_arr, base_step)
        prev_a = int(a)
    return fired


def _find_probe_sequence_for_slot(learner, history, prev_action, slot, gate_map, max_len=3):
    """Find a short 1..max_len action sequence to excite slot's learned hinge and execute (src, tgt).

    Strictly blind: uses ONLY learner's own discovered_specs, gamma, node_lut, net.blocks.
    Returns (seq_list, expected_rel_abs) or (None, 0.0) if slot cannot be excited from current history.
    """
    spec = getattr(learner, 'discovered_specs', {}).get(slot)
    key = str(slot)
    if spec is None or key not in learner.net.blocks:
        return None, 0.0
    src, tgt = divmod(int(slot) - 5, 5)
    if src == tgt:
        return None, 0.0
    k = int(spec['k'])
    d = int(spec['d'])
    s_dir = float(spec['s_dir'])
    th = float(spec['th'])
    w = learner.net.blocks[key].detach().numpy()
    if float(np.linalg.norm(w)) < 1e-6:
        return None, 0.0

    # Fast path for invariant driver axis (gamma[k] > 0.92): check obs[k] directly!
    if float(learner.gamma[k]) > 0.92:
        if s_dir * float(history[k]) <= th + 0.06:
            return None, 0.0  # Invariant axis stuck in inactive region for this reset
        seq = [tgt] if prev_action == src else [src, tgt]
        if len(seq) <= max_len:
            rel_mag = abs(float(learner._eval_block(history[None], w)[0, d]))
            if rel_mag > 0.065:
                return seq, rel_mag
        return None, 0.0

    # Dynamic axis: check 1..max_len step trajectories ending in (src, tgt)
    best_seq = None
    best_mag = 0.0
    cand_seqs = []
    if prev_action == src and max_len >= 1:
        cand_seqs.append([tgt])
    if max_len >= 2:
        cand_seqs.append([src, tgt])
    if max_len >= 3:
        for a0 in range(5):
            if a0 != src:
                cand_seqs.append([a0, src, tgt])
    if max_len >= 4:
        for a0 in range(5):
            for a1 in range(5):
                if a0 != a1 and a1 != src:
                    cand_seqs.append([a0, a1, src, tgt])

    for seq in cand_seqs:
        h_base = np.array(history, dtype=np.float32, copy=True)[None, :]
        delta_state = np.zeros((1, 6), dtype=np.float32)
        s_cur = np.array([-1], dtype=np.int64)
        pa = int(prev_action)
        for a in seq[:-1]:
            act_arr = np.array([int(a)], dtype=np.int64)
            base_pred, s_cur, _ = learner.prepare(h_base, act_arr, s_cur)
            n_corr = learner.node_correction(h_base[:, :6], act_arr, base_pred=base_pred, planning=True)
            base_step = base_pred + n_corr
            x_comp = h_base.copy()
            x_comp[:, :6] += delta_state
            rel_delta = np.zeros((1, 6), dtype=np.float32)
            if pa >= 0 and pa != int(a):
                s_mid = 5 + 5 * pa + int(a)
                g_mid = float(gate_map.get(s_mid, 1.0))
                if g_mid > 0.0 and s_mid in learner.discovered and str(s_mid) in learner.net.blocks:
                    w_mid = learner.net.blocks[str(s_mid)].detach().numpy()
                    rel_delta[0] = g_mid * learner._eval_block(x_comp, w_mid)[0]
            delta_state = delta_state * learner.gamma[None, :] + rel_delta
            h_base = advance(h_base, act_arr, base_step)
            pa = int(a)
        x_pre = h_base.copy()
        x_pre[:, :6] += delta_state
        rel_mag = abs(float(learner._eval_block(x_pre, w)[0, d]))
        if rel_mag > 0.065:
            # Prefer shorter sequences once clearly above activation threshold
            score = rel_mag - 0.04 * len(seq)
            if best_seq is None or score > best_mag:
                best_seq = seq
                best_mag = score
    return best_seq, float(max(best_mag, 0.0))


def _identify_critical_slots(learner, ep_tracker, history, horizon, axis, goal, safe_tol=0.13):
    """Identify plan-critical slots whose current-context validity determines optimal plan."""
    conf_gate, nonc_gate, full_gate = ep_tracker.gate_maps(learner)
    seq_conf, err_conf = _best_sequence(learner, history, horizon, axis, goal, source=-1, gate_override=conf_gate)
    seq_nonc, err_nonc = _best_sequence(learner, history, horizon, axis, goal, source=-1, gate_override=nonc_gate)
    seq_full, err_full = _best_sequence(learner, history, horizon, axis, goal, source=-1, gate_override=full_gate)

    critical = []
    seen = set()

    def _add_if_needed(slot_list, include_contradicted=False):
        for item in slot_list:
            s = int(item['slot'])
            if s in seen:
                continue
            st = ep_tracker.states.get(s)
            if st is None:
                continue
            if st['status'] == STATUS_UNTESTED:
                critical.append(s)
                seen.add(s)
            elif include_contradicted and st['status'] == STATUS_CONTRADICTED:
                critical.append(s)
                seen.add(s)

    # Case 1: Safe confirmed plan cannot solve the task, but full/nonc knowledge can ->
    # MUST verify the needed unconfirmed (or previously contradicted!) slots!
    if err_conf > safe_tol and err_full <= safe_tol + 0.05:
        _add_if_needed(_firing_slots_in_sequence(learner, history, seq_full, gate_override=full_gate), include_contradicted=True)
        _add_if_needed(_firing_slots_in_sequence(learner, history, seq_nonc, gate_override=nonc_gate), include_contradicted=False)
    else:
        # Case 2: Safe plan exists OR untested slots offer a competing better plan ->
        # verify untested slots that appear in nonc_plan (NEVER re-probe already-contradicted ghosts
        # when a confirmed plan already solves the task!).
        if seq_nonc != seq_conf and err_nonc + 0.01 < err_conf:
            _add_if_needed(_firing_slots_in_sequence(learner, history, seq_nonc, gate_override=nonc_gate), include_contradicted=False)
        # Also if fresh_context made everything UNTESTED and seq_full uses slots, check alternative plan
        # with seq_full's slots disabled so twin-context distinguishing slots are also verified!
        fired_full = _firing_slots_in_sequence(learner, history, seq_full, gate_override=full_gate)
        _add_if_needed(fired_full, include_contradicted=False)
        if fired_full:
            alt_gate = dict(nonc_gate)
            for item in fired_full:
                alt_gate[int(item['slot'])] = 0.0
            seq_alt, err_alt = _best_sequence(learner, history, horizon, axis, goal, source=-1, gate_override=alt_gate)
            if err_alt <= safe_tol + 0.05:
                _add_if_needed(_firing_slots_in_sequence(learner, history, seq_alt, gate_override=alt_gate), include_contradicted=False)

    return critical, dict(
        err_conf=err_conf, err_nonc=err_nonc, err_full=err_full,
        seq_conf=seq_conf, seq_nonc=seq_nonc, seq_full=seq_full,
    )


def _select_validity_gate(learner, ep_tracker, history, horizon, axis, goal, safe_tol=0.13,
                          allow_unreachable_fallback=True, live_refuted_slots=()):
    """Select episode-local gate map strictly from separated RelationValidityTracker states.

    Crucial safety invariant: any slot refuted by actual physical observation inside the
    current evaluation room (`live_refuted_slots`) is NEVER re-enabled by epistemic_fallback.
    """
    conf_gate, nonc_gate, full_gate = ep_tracker.gate_maps(learner)
    live_ref = set(int(s) for s in live_refuted_slots)
    for s in live_ref:
        conf_gate[s] = 0.0
        nonc_gate[s] = 0.0

    seq_conf, err_conf = _best_sequence(learner, history, horizon, axis, goal, source=-1, gate_override=conf_gate)
    if err_conf <= safe_tol:
        return conf_gate, seq_conf, err_conf, 'confirmed_safe'

    seq_nonc, err_nonc = _best_sequence(learner, history, horizon, axis, goal, source=-1, gate_override=nonc_gate)
    if err_nonc <= safe_tol:
        return nonc_gate, seq_nonc, err_nonc, 'non_contradicted'

    # Only fall back to prior-contradicted slots when non-contradicted knowledge is genuinely
    # unreachable (err_nonc > 0.20), AND never re-enable slots refuted in the current live room!
    if allow_unreachable_fallback and err_nonc > 0.20:
        fb_gate = {s: (0.0 if s in live_ref else v) for s, v in full_gate.items()}
        seq_full, err_full = _best_sequence(learner, history, horizon, axis, goal, source=-1, gate_override=fb_gate)
        if err_full <= safe_tol and err_full + 0.04 < err_nonc:
            return fb_gate, seq_full, err_full, 'epistemic_fallback'

    if err_nonc <= err_conf:
        return nonc_gate, seq_nonc, err_nonc, 'non_contradicted_best'
    return conf_gate, seq_conf, err_conf, 'confirmed_best'


def _run_targeted_probe(learner, ep_tracker, probe_env_factory, start_history, horizon, axis, goal,
                        max_probe_steps=8, max_probe_resets=2, safe_tol=0.13):
    """Execute budgeted targeted pre-action verification probes in the live test world.

    Strictly counts every real environment transition and every probe reset!
    Never sees hidden context labels or oracle truth.
    """
    probe_steps = 0
    probe_resets = 0
    probe_events = []
    tested_slots = []

    if max_probe_steps <= 0 or probe_env_factory is None or not learner.discovered:
        return probe_steps, probe_resets, probe_events, tested_slots

    crit_slots, _ = _identify_critical_slots(learner, ep_tracker, start_history, horizon, axis, goal, safe_tol=safe_tol)
    if not crit_slots:
        return probe_steps, probe_resets, probe_events, tested_slots

    # Start probing from the live environment (first probe episode counts as 1 reset since we must
    # return to `start_history` before executing the goal task, or probe_env_factory creates a fresh room).
    env, obs = probe_env_factory(probe_resets)
    probe_resets += 1
    history = np.zeros_like(start_history)
    history[:6] = obs[:6]
    prev_a = -1
    probed_set = set()

    while probe_steps < max_probe_steps:
        crit_slots, _ = _identify_critical_slots(learner, ep_tracker, start_history, horizon, axis, goal, safe_tol=safe_tol)
        remaining_crit = [s for s in crit_slots if s not in probed_set]
        if not remaining_crit:
            break

        _, nonc_gate, full_gate = ep_tracker.gate_maps(learner)
        # Allow probing chain excitation using nonc_gate (or full_gate if needed to excite downstream)
        chosen_slot = None
        chosen_seq = None
        for s in remaining_crit:
            rem_budget = max_probe_steps - probe_steps
            seq, _ = _find_probe_sequence_for_slot(
                learner, history, prev_a, s, full_gate, max_len=min(4, rem_budget),
            )
            if seq is not None and len(seq) <= rem_budget:
                chosen_slot = s
                chosen_seq = seq
                break

        if chosen_seq is None:
            # No remaining critical slot excitable from current probe state (e.g., invariant driver in wrong half)
            if probe_resets < max_probe_resets:
                env, obs = probe_env_factory(probe_resets)
                probe_resets += 1
                history = np.zeros_like(start_history)
                history[:6] = obs[:6]
                prev_a = -1
                continue
            break

        for a in chosen_seq:
            if probe_steps >= max_probe_steps:
                break
            x_prev = history.copy()
            actual = env.step(int(a))
            probe_steps += 1
            ev = ep_tracker.update_from_transition(learner, x_prev, prev_a, int(a), actual)
            if ev is not None:
                ev['probe_step'] = int(probe_steps)
                probe_events.append(ev)
                if ev['event_kind'] in ('confirmed', 'refuted'):
                    probed_set.add(int(ev['slot']))
                    tested_slots.append(int(ev['slot']))
            history = advance(history, int(a), actual)
            prev_a = int(a)
        # Mark chosen_slot attempted even if response was near boundary so we don't infinite-loop
        probed_set.add(int(chosen_slot))

    return probe_steps, probe_resets, probe_events, tested_slots


def _run_matched_random_probe(learner, ep_tracker, probe_env_factory, start_history,
                              max_probe_steps=8, max_probe_resets=2, seed=0):
    """P5 matched-budget causal control: identical probe steps/resets and validity updater,
    but selects random discovered action pairs without plan-criticality or hinge steering.
    """
    probe_steps = 0
    probe_resets = 0
    probe_events = []
    tested_slots = []

    if max_probe_steps <= 0 or probe_env_factory is None or not learner.discovered:
        return probe_steps, probe_resets, probe_events, tested_slots

    rng = np.random.default_rng(int(seed) + 41081)
    disc_slots = sorted(int(s) for s in learner.discovered)
    steps_per_reset = max(2, max_probe_steps // max(1, max_probe_resets))

    for r_idx in range(max_probe_resets):
        if probe_steps >= max_probe_steps:
            break
        env, obs = probe_env_factory(r_idx)
        probe_resets += 1
        history = np.zeros_like(start_history)
        history[:6] = obs[:6]
        prev_a = -1
        local_steps = 0
        while probe_steps < max_probe_steps and local_steps < steps_per_reset:
            slot = int(disc_slots[int(rng.integers(len(disc_slots)))])
            src, tgt = divmod(slot - 5, 5)
            pair = [tgt] if prev_a == src else [src, tgt]
            for a in pair:
                if probe_steps >= max_probe_steps or local_steps >= steps_per_reset:
                    break
                x_prev = history.copy()
                actual = env.step(int(a))
                probe_steps += 1
                local_steps += 1
                ev = ep_tracker.update_from_transition(learner, x_prev, prev_a, int(a), actual)
                if ev is not None:
                    ev['probe_step'] = int(probe_steps)
                    probe_events.append(ev)
                    if ev['event_kind'] in ('confirmed', 'refuted'):
                        tested_slots.append(int(ev['slot']))
                history = advance(history, int(a), actual)
                prev_a = int(a)

    return probe_steps, probe_resets, probe_events, tested_slots


def execute_policy_v108(
    learner,
    env,
    start_history,
    horizon,
    axis,
    goal,
    policy='P4_pre_action_validity',
    tracker=None,
    tolerance=0.12,
    fallback_tol=0.14,
    safe_tol=0.13,
    fresh_context=False,
    probe_env_factory=None,
    max_probe_steps=0,
    max_probe_resets=0,
    probe_seed=0,
    allow_unreachable_fallback=True,
):
    """Execute one goal task under policy P0..P5 with full separation of Pre-Action,
    Probe-Assisted, and Closed-Loop Recovery telemetry.

    Strictly blind: never touches oracle, hidden context labels, or persistent learner state.
    """
    if policy not in V108_PLANNER_POLICIES:
        raise ValueError(f'Unknown policy: {policy}')

    t_cpu0 = process_time()
    orig_plan_delta = getattr(learner, 'plan_delta', np.zeros(6, dtype=np.float32)).copy()
    learner.plan_delta = np.zeros(6, dtype=np.float32)

    try:
        discovered = sorted(int(s) for s in learner.discovered)
        # Build isolated episode-local tracker clone
        if tracker is not None:
            ep_tracker = tracker.clone_for_episode(learner, fresh_context=fresh_context)
        else:
            ep_tracker = RelationValidityTracker()
            ep_tracker.ensure_discovered(learner)
            if fresh_context:
                ep_tracker = ep_tracker.clone_for_episode(learner, fresh_context=True)

        # ---- Stage 1: Optional Budgeted Pre-Action Probing (P4 vs P5 ONLY) ----
        probe_steps = 0
        probe_resets = 0
        probe_events = []
        probe_tested_slots = []
        if policy == 'P4_pre_action_validity' and max_probe_steps > 0 and probe_env_factory is not None:
            probe_steps, probe_resets, probe_events, probe_tested_slots = _run_targeted_probe(
                learner, ep_tracker, probe_env_factory, start_history, horizon, axis, goal,
                max_probe_steps=max_probe_steps, max_probe_resets=max_probe_resets, safe_tol=safe_tol,
            )
        elif policy == 'P5_matched_budget_probe' and max_probe_steps > 0 and probe_env_factory is not None:
            probe_steps, probe_resets, probe_events, probe_tested_slots = _run_matched_random_probe(
                learner, ep_tracker, probe_env_factory, start_history,
                max_probe_steps=max_probe_steps, max_probe_resets=max_probe_resets, seed=probe_seed,
            )

        # ---- Stage 2: Pre-Action (t=0) Gate & Initial Plan Determination ----
        decision_branch = policy
        used_fallback = False
        if policy == 'P0_always_on':
            ep_gate = {s: 1.0 for s in discovered}
            init_seq, init_pred_err = _best_sequence(learner, start_history, horizon, axis, goal, source=-1, gate_override=None)
        elif policy == 'P1_current_gate':
            ep_gate = {s: float(learner.slot_gate.get(s, 1.0)) for s in discovered}
            init_seq, init_pred_err = _best_sequence(learner, start_history, horizon, axis, goal, source=-1, gate_override=ep_gate)
        elif policy == 'P2_reachability_fallback':
            ep_gate = {s: float(learner.slot_gate.get(s, 1.0)) for s in discovered}
            init_seq, init_pred_err = _best_sequence(learner, start_history, horizon, axis, goal, source=-1, gate_override=ep_gate)
            if init_pred_err > fallback_tol:
                ep_gate = {s: 1.0 for s in discovered}
                init_seq, init_pred_err = _best_sequence(learner, start_history, horizon, axis, goal, source=-1, gate_override=None)
                used_fallback = True
                decision_branch = 'reachability_fallback'
        elif policy == 'P3_exec_feedback':
            ep_gate = {s: 1.0 for s in discovered}
            init_seq, init_pred_err = _best_sequence(learner, start_history, horizon, axis, goal, source=-1, gate_override=ep_gate)
        else:  # P4_pre_action_validity or P5_matched_budget_probe
            live_refuted = {int(ev['slot']) for ev in probe_events if ev.get('event_kind') == 'refuted'}
            ep_gate, init_seq, init_pred_err, decision_branch = _select_validity_gate(
                learner, ep_tracker, start_history, horizon, axis, goal,
                safe_tol=safe_tol, allow_unreachable_fallback=allow_unreachable_fallback,
                live_refuted_slots=live_refuted,
            )
            used_fallback = (decision_branch == 'epistemic_fallback')

        initial_firing_slots = [x['slot'] for x in _firing_slots_in_sequence(
            learner, start_history, init_seq, gate_override=(None if policy == 'P0_always_on' else ep_gate),
        )]

        # ---- Stage 3: Execute Goal Episode (with Closed-Loop Feedback for P3/P4/P5) ----
        use_exec_fb = policy in ('P3_exec_feedback', 'P4_pre_action_validity', 'P5_matched_budget_probe')
        history = np.array(start_history, dtype=np.float32, copy=True)
        source = -1
        prev_action = -1
        actions, actuals, predictions = [], [], []
        replan_count = 0
        slot_refutations = 0
        slot_confirmations = 0
        refuted_slots = []
        confirmed_slots = []
        first_refutation_step = None
        wasted_actions_before_refute = 0
        remaining_horizon_after_refute = None
        exec_fb_log = []

        for step_i in range(horizon):
            remaining = horizon - step_i
            if policy == 'P0_always_on':
                seq_plan, _ = _best_sequence(learner, history, remaining, axis, goal, source=source, gate_override=None)
                a = int(seq_plan[0])
                step_override = None
            elif policy == 'P2_reachability_fallback':
                a, fb = choose_with_gate(
                    learner, history, remaining, axis, goal, source=source,
                    planning_gate_mode='gated_with_reachability_fallback', fallback_tol=fallback_tol,
                )
                used_fallback = used_fallback or fb
                step_override = None if fb else {s: float(learner.slot_gate.get(s, 1.0)) for s in discovered}
            else:
                seq_plan, _ = _best_sequence(learner, history, remaining, axis, goal, source=source, gate_override=ep_gate)
                a = int(seq_plan[0])
                step_override = ep_gate
            replan_count += 1

            x_prev = history.copy()
            pred, target = predict_single_step_gated(
                learner, history[None], np.array([a]), np.array([source]), gate_override=step_override,
            )
            actual = env.step(int(a))
            actions.append(int(a))
            predictions.append(pred[0].tolist())
            actuals.append(actual.tolist())

            if use_exec_fb:
                ev = ep_tracker.update_from_transition(learner, x_prev, prev_action, int(a), actual)
                if ev is not None:
                    ev['exec_step'] = int(step_i)
                    exec_fb_log.append(ev)
                    s_ev = int(ev['slot'])
                    if ev['event_kind'] == 'refuted' and ep_gate.get(s_ev, 1.0) >= 0.5:
                        ep_gate[s_ev] = 0.0
                        slot_refutations += 1
                        refuted_slots.append(s_ev)
                        if first_refutation_step is None:
                            first_refutation_step = int(step_i)
                            wasted_actions_before_refute = int(step_i + 1)
                            remaining_horizon_after_refute = int(horizon - (step_i + 1))
                        learner.plan_delta = np.zeros(6, dtype=np.float32)
                    elif ev['event_kind'] == 'confirmed' and ep_gate.get(s_ev, 1.0) < 0.5:
                        ep_gate[s_ev] = 1.0
                        slot_confirmations += 1
                        confirmed_slots.append(s_ev)
                        learner.plan_delta = np.zeros(6, dtype=np.float32)

            history = advance(history, int(a), actual)
            source = int(target[0])
            prev_action = int(a)

        err = float(abs(actuals[-1][axis] - goal))
        return dict(
            policy=policy,
            decision_branch=decision_branch,
            fresh_context=bool(fresh_context),
            probe_steps=int(probe_steps),
            probe_resets=int(probe_resets),
            probe_tested_slots=probe_tested_slots,
            probe_events=probe_events,
            real_goal_actions=int(len(actions)),
            total_env_actions=int(probe_steps + len(actions)),
            init_plan_seq=list(init_seq),
            init_pred_err=round(float(init_pred_err), 6),
            init_firing_slots=initial_firing_slots,
            replan_count=int(replan_count),
            slot_refutations=int(slot_refutations),
            slot_confirmations=int(slot_confirmations),
            refuted_slots=refuted_slots,
            confirmed_slots=confirmed_slots,
            first_refutation_step=first_refutation_step,
            replan_delay=(1 if first_refutation_step is not None and remaining_horizon_after_refute > 0 else None),
            wasted_actions_before_refute=int(wasted_actions_before_refute),
            remaining_horizon_after_refute=remaining_horizon_after_refute,
            exec_fb_log=exec_fb_log,
            used_fallback=bool(used_fallback),
            cpu_seconds=round(float(process_time() - t_cpu0), 5),
            success=bool(err <= tolerance),
            error=round(float(err), 6),
            actions=actions,
            outcomes=actuals,
            predictions=predictions,
            final_ep_validity=ep_tracker.summary(learner),
        )
    finally:
        learner.plan_delta = orig_plan_delta
