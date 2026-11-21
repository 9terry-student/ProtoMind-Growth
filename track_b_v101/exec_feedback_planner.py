"""Strictly blind Execution-Feedback Contextual Planner for ProtoMind Track B v0.10.7.

Information & safety boundaries:
- Never imports worlds, experiment, evaluation, or oracle modules.
- Uses ONLY the actual next observation returned after executing a real action.
- Never peeks at future observations, oracle truth, or hidden regime labels.
- Never mutates learner.slot_gate, learner.net.blocks, or learner.fit/hold during
  zero-shot or post-learning evaluation (episode-local belief copy only).
- Leaves track_b_v101/planner.py and track_b_v101/learner.py completely unmodified.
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


PLANNER_MODES = (
    'C0_open_loop_zs',
    'C0_always_on',
    'C1_apply_nonplan_gate',
    'C2_reachability_fallback',
    'C3_exec_feedback',
    'C3_exec_feedback_from_fallback',
)


def _best_sequence(learner, history, horizon, axis, goal, source, gate_override=None):
    learner.planning_anchor = history[:6].copy()
    seq = np.asarray(list(product(range(5), repeat=horizon)), dtype=np.int64)
    pred = rollout_sequences_gated(learner, history, seq, source=source, gate_override=gate_override)
    errs = np.abs(pred[:, axis] - goal)
    idx = int(np.argmin(errs))
    return seq[idx].tolist(), float(errs[idx])


def execute_with_feedback_planner(learner, env, start_history, horizon, axis, goal, tolerance=0.12,
                                  mode='C3_exec_feedback', fallback_tol=0.14):
    """Execute a multi-step goal episode on an already-initialized `env` using `mode`.

    Strictly blind: only receives `env` with `.step(action)` interface and numeric start/goal.
    Never mutates learner's persistent slot_gate or weights.
    """
    if mode not in PLANNER_MODES:
        raise ValueError(f'Unknown planner mode: {mode}')

    t_cpu0 = process_time()
    history = np.array(start_history, dtype=np.float32, copy=True)
    source = -1
    prev_action = -1
    actions, actuals, predictions = [], [], []
    replan_count = 0
    slot_refutations = 0
    slot_confirmations = 0
    refuted_slots = []
    confirmed_slots = []
    used_fallback = False

    # Preserve learner.plan_delta isolation
    orig_plan_delta = getattr(learner, 'plan_delta', np.zeros(6, dtype=np.float32)).copy()
    learner.plan_delta = np.zeros(6, dtype=np.float32)

    try:
        # Pure Open-Loop Zero-Shot: compute complete action sequence at t=0 before ANY env.step()
        if mode == 'C0_open_loop_zs':
            plan_seq, _ = _best_sequence(learner, history, horizon, axis, goal, source=-1, gate_override=None)
            replan_count = 1
            for a in plan_seq:
                pred, target = learner.predict(history[None], np.array([a]), np.array([source]), planning=True)
                actual = env.step(int(a))
                actions.append(int(a))
                predictions.append(pred[0].tolist())
                actuals.append(actual.tolist())
                history = advance(history, int(a), actual)
                source = int(target[0])
            err = float(abs(actuals[-1][axis] - goal))
            return dict(
                mode=mode,
                open_loop=True,
                real_actions=len(actions),
                replan_count=replan_count,
                slot_refutations=0,
                slot_confirmations=0,
                refuted_slots=[],
                confirmed_slots=[],
                used_fallback=False,
                cpu_seconds=round(float(process_time() - t_cpu0), 5),
                success=bool(err <= tolerance),
                error=err,
                actions=actions,
                outcomes=actuals,
                predictions=predictions,
            )

        # Initialize episode-local relation belief gate (never mutates learner.slot_gate!)
        discovered = sorted(learner.discovered)
        if mode in ('C0_always_on', 'C3_exec_feedback'):
            ep_gate = {int(s): 1.0 for s in discovered}
        elif mode == 'C1_apply_nonplan_gate':
            ep_gate = {int(s): float(learner.slot_gate.get(s, 1.0)) for s in discovered}
        elif mode in ('C2_reachability_fallback', 'C3_exec_feedback_from_fallback'):
            ep_gate = {int(s): float(learner.slot_gate.get(s, 1.0)) for s in discovered}
            _, best_g_err = _best_sequence(learner, history, horizon, axis, goal, source=-1, gate_override=ep_gate)
            if best_g_err > fallback_tol:
                ep_gate = {int(s): 1.0 for s in discovered}
                used_fallback = True
        else:
            ep_gate = {int(s): 1.0 for s in discovered}

        use_exec_fb = mode in ('C3_exec_feedback', 'C3_exec_feedback_from_fallback')

        for step_i in range(horizon):
            remaining = horizon - step_i
            if mode == 'C0_always_on':
                seq_plan, _ = _best_sequence(learner, history, remaining, axis, goal, source=source, gate_override=None)
                a = int(seq_plan[0])
                step_override = None
            elif mode == 'C2_reachability_fallback':
                a, fb = choose_with_gate(
                    learner, history, remaining, axis, goal, source=source,
                    planning_gate_mode='gated_with_reachability_fallback', fallback_tol=fallback_tol,
                )
                used_fallback = used_fallback or fb
                step_override = None if fb else {int(s): float(learner.slot_gate.get(s, 1.0)) for s in discovered}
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

            # Strictly blind post-step execution feedback: update episode-local ep_gate ONLY from actual!
            if use_exec_fb and prev_action >= 0 and prev_action != a and getattr(learner, 'use_outcome_node', False):
                s = 5 + 5 * int(prev_action) + int(a)
                key = str(s)
                if s in learner.discovered and key in learner.net.blocks:
                    w = learner.net.blocks[key].detach().numpy()
                    if float(np.linalg.norm(w)) >= 1e-6:
                        d = _infer_target_axis(learner, s, w)
                        rel_d = float(learner._eval_block(x_prev[None], w)[0, d])
                        if abs(rel_d) > 0.06:
                            x6 = x_prev[:6]
                            y_node_d = float(
                                learner.gamma[d] * x6[d]
                                + learner._lut_lookup(x6[None, :], np.array([a]))[0, d]
                            )
                            act_d = float(actual[d])
                            err_with = abs(act_d - (y_node_d + rel_d))
                            err_without = abs(act_d - y_node_d)
                            if ep_gate.get(s, 1.0) >= 0.5:
                                if err_without + 0.04 < err_with and err_with > 0.08:
                                    ep_gate[s] = 0.0
                                    slot_refutations += 1
                                    refuted_slots.append(int(s))
                                    # Re-sync plan_delta cleanly after refuting phantom relation
                                    learner.plan_delta = np.zeros(6, dtype=np.float32)
                            else:
                                if err_with + 0.04 < err_without and err_without > 0.08:
                                    ep_gate[s] = 1.0
                                    slot_confirmations += 1
                                    confirmed_slots.append(int(s))
                                    learner.plan_delta = np.zeros(6, dtype=np.float32)

            history = advance(history, int(a), actual)
            source = int(target[0])
            prev_action = int(a)

        err = float(abs(actuals[-1][axis] - goal))
        return dict(
            mode=mode,
            open_loop=False,
            real_actions=len(actions),
            replan_count=int(replan_count),
            slot_refutations=int(slot_refutations),
            slot_confirmations=int(slot_confirmations),
            refuted_slots=refuted_slots,
            confirmed_slots=confirmed_slots,
            used_fallback=bool(used_fallback),
            cpu_seconds=round(float(process_time() - t_cpu0), 5),
            success=bool(err <= tolerance),
            error=err,
            actions=actions,
            outcomes=actuals,
            predictions=predictions,
        )
    finally:
        learner.plan_delta = orig_plan_delta
