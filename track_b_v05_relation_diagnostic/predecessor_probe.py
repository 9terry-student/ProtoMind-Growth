
"""Phase A & D: Systematic predecessor intervention probes for the E5 environment family.

Methodological constraints:
- Physical predecessor context intervention (`previous` manipulation at fixed `obs`)
  is defined ONLY for the E5 family (`E5`, `E5-Null`, `E5-Shift`, `E5-Changed`).
  For `E2` or any other environment, this module returns `NOT_APPLICABLE`.
- Source-specific physical effects are measured relative to the evaluator-only
  neutral predecessor context (`previous = -1`), so non-interacting predecessor
  actions (1, 2, 3, 4 in E5) are never contaminated by averaging against action 0.
- All outputs are tagged `audit_type = "EVALUATOR_AUDIT"`.
"""
import numpy as np

from track_b_origin.environment import ACTIONS, OBS
from track_b_v05.environment import RelationWorld, simulator

from .evaluator import (
    MODES,
    analytical_interaction_delta,
    assert_env_unchanged,
    intervene_predecessor,
    snapshot_env_state,
)

E5_FAMILY = ("E5", "E5-Null", "E5-Shift", "E5-Changed")
NEUTRAL_PREDECESSOR = -1


def probe_state_grid(kind: str, seed: int = 8101, num_states: int = 32, formula_atol: float = 1e-6) -> dict:
    """Verify matched-state predecessor interventions across a grid of states and actions."""
    if kind not in E5_FAMILY:
        return {
            "audit_type": "EVALUATOR_AUDIT",
            "agent_discovered_causal_knowledge": False,
            "kind": kind,
            "status": "NOT_APPLICABLE",
            "reason": "matched_state_predecessor_intervention_defined_only_for_E5_family",
        }

    env = simulator(kind, seed)
    if not isinstance(env, RelationWorld):
        return {
            "audit_type": "EVALUATOR_AUDIT",
            "agent_discovered_causal_knowledge": False,
            "kind": kind,
            "status": "NOT_APPLICABLE",
            "reason": "simulator_is_not_RelationWorld",
        }

    initial_snapshot = snapshot_env_state(env)
    rng = np.random.default_rng(seed + 503)

    states = []
    for i in range(num_states):
        s = rng.uniform(-0.8, 0.8, size=(OBS,)).astype(np.float32)
        if i % 4 == 0:
            s[0] = abs(float(s[0])) + 0.15  # Strictly positive x > 0
        elif i % 4 == 1:
            s[0] = -abs(float(s[0])) - 0.05  # Strictly negative x < 0
        elif i % 4 == 2:
            s[0] = 0.0  # Boundary x == 0
        states.append(s)

    pos_x_target2_errors = []
    nonpos_x_target2_z_deltas = []
    other_action_z_deltas = []
    non_zero_predecessor_target2_z_deltas = []
    all_formula_errors = []
    sample_records = []

    for idx, s in enumerate(states):
        # 1. Neutral baseline comparison for every predecessor action p in 0..4 at target_action=2
        for p in range(ACTIONS):
            res_p = intervene_predecessor(
                env,
                prev_a=p,
                prev_b=NEUTRAL_PREDECESSOR,
                target_action=2,
                state_override=s,
            )
            all_formula_errors.append(res_p["formula_max_abs_error"])
            if p == 0:
                if s[0] > 0:
                    pos_x_target2_errors.append(res_p["formula_max_abs_error"])
                else:
                    nonpos_x_target2_z_deltas.append(abs(res_p["z_delta"]))
            else:
                non_zero_predecessor_target2_z_deltas.append(abs(res_p["z_delta"]))

        # 2. Direct comparison prev_a=0 vs prev_b=1 at target_action=2
        res_01 = intervene_predecessor(env, prev_a=0, prev_b=1, target_action=2, state_override=s)
        all_formula_errors.append(res_01["formula_max_abs_error"])

        # 3. Target actions other than 2 with prev_a=0 vs neutral (-1) and prev_b=1
        for act in range(ACTIONS):
            if act == 2:
                continue
            res_other_neutral = intervene_predecessor(
                env,
                prev_a=0,
                prev_b=NEUTRAL_PREDECESSOR,
                target_action=act,
                state_override=s,
            )
            res_other_pair = intervene_predecessor(
                env,
                prev_a=0,
                prev_b=1,
                target_action=act,
                state_override=s,
            )
            other_action_z_deltas.append(abs(res_other_neutral["z_delta"]))
            other_action_z_deltas.append(abs(res_other_pair["z_delta"]))
            all_formula_errors.append(res_other_neutral["formula_max_abs_error"])
            all_formula_errors.append(res_other_pair["formula_max_abs_error"])

        if idx < 6:
            sample_records.append(
                {
                    "state_index": idx,
                    "x": float(s[0]),
                    "z_delta_prev0_vs_neutral_act2": res_01["z_delta"],
                    "analytical_z_delta": res_01.get("analytical_z_delta"),
                    "max_non_z_abs_delta": res_01["max_non_z_abs_delta"],
                }
            )

    assert_env_unchanged(env, initial_snapshot)
    failed_checks = []
    if max(all_formula_errors, default=0.0) > formula_atol:
        failed_checks.append("formula_match")
    if max(nonpos_x_target2_z_deltas, default=0.0) > formula_atol:
        failed_checks.append("inactive_gate_zero")
    if max(non_zero_predecessor_target2_z_deltas, default=0.0) > formula_atol:
        failed_checks.append("other_predecessor_zero")
    if max(other_action_z_deltas, default=0.0) > formula_atol:
        failed_checks.append("other_action_zero")
    return {
        "audit_type": "EVALUATOR_AUDIT",
        "agent_discovered_causal_knowledge": False,
        "status": "FAILED" if failed_checks else "VERIFIED",
        "failed_checks": failed_checks,
        "formula_atol": float(formula_atol),
        "kind": kind,
        "mode": MODES.get(kind),
        "seed": seed,
        "num_states": num_states,
        "neutral_predecessor_context": NEUTRAL_PREDECESSOR,
        "max_formula_abs_error": float(max(all_formula_errors)) if all_formula_errors else 0.0,
        "pos_x_target2_max_error": float(max(pos_x_target2_errors)) if pos_x_target2_errors else 0.0,
        "nonpos_x_target2_max_abs_z_delta": float(max(nonpos_x_target2_z_deltas)) if nonpos_x_target2_z_deltas else 0.0,
        "non_zero_predecessor_target2_max_abs_z_delta": (
            float(max(non_zero_predecessor_target2_z_deltas)) if non_zero_predecessor_target2_z_deltas else 0.0
        ),
        "non_target2_max_abs_z_delta": float(max(other_action_z_deltas)) if other_action_z_deltas else 0.0,
        "environment_state_preserved": True,
        "samples": sample_records,
    }


def probe_edge_physical_interaction(
    kind: str,
    source_action: int | None,
    target_action: int | None,
    states: np.ndarray,
    seed: int = 8101,
) -> dict:
    """Measure the true physical predecessor effect of `source_action -> target_action`
    relative to the neutral predecessor context (`previous = -1`) across `states[:, :OBS]`.

    Also computes the conditional effect of every candidate predecessor p in 0..4 relative
    to neutral (`previous = -1`) and verifies each against the closed-form E5 equation.
    """
    if kind not in E5_FAMILY:
        return {
            "audit_type": "EVALUATOR_AUDIT",
            "agent_discovered_causal_knowledge": False,
            "kind": kind,
            "status": "NOT_APPLICABLE",
            "reason": "matched_state_predecessor_intervention_defined_only_for_E5_family",
            "has_physical_interaction": None,
            "mean_l2_delta": None,
            "max_abs_delta": None,
            "physical_deltas": None,
        }

    if source_action is None or target_action is None:
        return {
            "audit_type": "EVALUATOR_AUDIT",
            "agent_discovered_causal_knowledge": False,
            "kind": kind,
            "status": "UNIDENTIFIED_ACTION_PAIR",
            "has_physical_interaction": None,
            "mean_l2_delta": None,
            "max_abs_delta": None,
            "physical_deltas": None,
        }

    env = simulator(kind, seed)
    before = snapshot_env_state(env)
    obs_states = np.asarray(states[:, :OBS], dtype=np.float32)

    if len(obs_states) == 0:
        return {
            "audit_type": "EVALUATOR_AUDIT",
            "agent_discovered_causal_knowledge": False,
            "kind": kind,
            "status": "NO_SUPPORT_STATES",
            "source_action": int(source_action),
            "target_action": int(target_action),
            "has_physical_interaction": False,
            "mean_l2_delta": 0.0,
            "max_abs_delta": 0.0,
            "physical_deltas": np.zeros((0, OBS), dtype=np.float32),
        }

    src_act = int(source_action)
    tgt_act = int(target_action)

    # 1. Evaluate source_action vs neutral_predecessor (-1) on every state, and check formula
    neutral_deltas = []
    formula_errors = []

    # 2. Also record conditional effects for all predecessor actions p in 0..4 vs neutral (-1)
    per_predecessor_deltas = {p: [] for p in range(ACTIONS)}
    pairwise_vs_source_max_abs = {p: 0.0 for p in range(ACTIONS) if p != src_act}

    for s in obs_states:
        res_src = intervene_predecessor(
            env,
            prev_a=src_act,
            prev_b=NEUTRAL_PREDECESSOR,
            target_action=tgt_act,
            state_override=s,
        )
        neutral_deltas.append(res_src["delta"])
        formula_errors.append(res_src["formula_max_abs_error"])

        for p in range(ACTIONS):
            res_p = intervene_predecessor(
                env,
                prev_a=p,
                prev_b=NEUTRAL_PREDECESSOR,
                target_action=tgt_act,
                state_override=s,
            )
            per_predecessor_deltas[p].append(res_p["delta"])
            formula_errors.append(res_p["formula_max_abs_error"])
            if p != src_act:
                res_pair = intervene_predecessor(
                    env,
                    prev_a=src_act,
                    prev_b=p,
                    target_action=tgt_act,
                    state_override=s,
                )
                formula_errors.append(res_pair["formula_max_abs_error"])
                pairwise_vs_source_max_abs[p] = max(
                    pairwise_vs_source_max_abs[p],
                    float(np.max(np.abs(res_pair["delta"]))),
                )

    assert_env_unchanged(env, before)

    physical_deltas = np.stack(neutral_deltas, axis=0)
    abs_deltas = np.abs(physical_deltas)
    mean_vec = physical_deltas.mean(axis=0)
    max_abs = float(np.max(abs_deltas))
    mean_l2 = float(np.mean(np.linalg.norm(physical_deltas, axis=1)))
    nonzero_rows = int(np.sum(np.max(abs_deltas, axis=1) > 1e-6))
    dominant_axis = int(np.argmax(np.mean(abs_deltas, axis=0))) if max_abs > 1e-6 else None

    per_predecessor_summary = {}
    for p, p_list in per_predecessor_deltas.items():
        p_arr = np.stack(p_list, axis=0)
        per_predecessor_summary[str(p)] = {
            "max_abs_delta_vs_neutral": float(np.max(np.abs(p_arr))),
            "mean_z_delta_vs_neutral": float(np.mean(p_arr[:, 2])),
            "nonzero_rows_vs_neutral": int(np.sum(np.max(np.abs(p_arr), axis=1) > 1e-6)),
        }

    return {
        "audit_type": "EVALUATOR_AUDIT",
        "agent_discovered_causal_knowledge": False,
        "intervention_type": "evaluator_neutral_context_predecessor_intervention",
        "agent_executable_claim": False,
        "kind": kind,
        "status": "MEASURED",
        "neutral_predecessor_context": NEUTRAL_PREDECESSOR,
        "source_action": src_act,
        "target_action": tgt_act,
        "num_evaluated_states": len(obs_states),
        "nonzero_effect_rows": nonzero_rows,
        "has_physical_interaction": bool(max_abs > 1e-5),
        "mean_l2_delta": mean_l2,
        "max_abs_delta": max_abs,
        "mean_delta_vector": mean_vec.tolist(),
        "dominant_axis": dominant_axis,
        "formula_verification_max_abs_error": float(max(formula_errors)) if formula_errors else 0.0,
        "per_predecessor_vs_neutral": per_predecessor_summary,
        "pairwise_source_vs_other_max_abs": {str(k): v for k, v in pairwise_vs_source_max_abs.items()},
        "physical_deltas": physical_deltas,
    }

