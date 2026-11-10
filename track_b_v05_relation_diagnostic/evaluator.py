
"""Phase A: Independent evaluator and matched-state predecessor intervention.

Strictly evaluator-only. Applies ONLY to E5 family (`RelationWorld`).
"""
import copy
from dataclasses import dataclass
import json

import numpy as np

from track_b_origin.environment import ACTIONS, OBS
from track_b_v05.environment import RelationWorld

MODES = {
    "E5": 1.0,
    "E5-Null": 0.0,
    "E5-Shift": 0.55,
    "E5-Changed": -1.0,
}


@dataclass(frozen=True)
class EnvSnapshot:
    obs: np.ndarray | None
    state: np.ndarray | None
    previous: int | None
    mode: float | int | None
    tick: int | None
    rng_state_json: str


def snapshot_env_state(env) -> EnvSnapshot:
    obs = env.obs.copy() if hasattr(env, "obs") and env.obs is not None else None
    state = env.state.copy() if hasattr(env, "state") and env.state is not None else None
    previous = int(env.previous) if hasattr(env, "previous") else None
    mode = float(env.mode) if hasattr(env, "mode") else None
    tick = int(env.tick) if hasattr(env, "tick") else None
    rng_state = copy.deepcopy(env.rng.bit_generator.state)
    rng_json = json.dumps(rng_state, sort_keys=True, default=str)
    return EnvSnapshot(
        obs=obs,
        state=state,
        previous=previous,
        mode=mode,
        tick=tick,
        rng_state_json=rng_json,
    )


def assert_env_unchanged(env, before: EnvSnapshot) -> None:
    after = snapshot_env_state(env)
    if before.obs is not None and (after.obs is None or not np.array_equal(before.obs, after.obs)):
        raise RuntimeError("Evaluator mutated environment obs array")
    if before.state is not None and (after.state is None or not np.array_equal(before.state, after.state)):
        raise RuntimeError("Evaluator mutated environment hidden state array")
    if before.previous != after.previous:
        raise RuntimeError(f"Evaluator mutated environment previous: {before.previous} -> {after.previous}")
    if before.mode != after.mode:
        raise RuntimeError(f"Evaluator mutated environment mode: {before.mode} -> {after.mode}")
    if before.tick != after.tick:
        raise RuntimeError(f"Evaluator mutated environment tick: {before.tick} -> {after.tick}")
    if before.rng_state_json != after.rng_state_json:
        raise RuntimeError("Evaluator mutated environment RNG stream state")


def resolve_mode(kind_or_mode: str | float | int) -> float:
    if isinstance(kind_or_mode, (float, int)):
        return float(kind_or_mode)
    if kind_or_mode in MODES:
        return MODES[kind_or_mode]
    raise ValueError(f"Unsupported RelationWorld kind or mode: {kind_or_mode!r}")


def analytical_interaction_delta(
    kind_or_mode: str | float | int,
    state: np.ndarray,
    prev_a: int,
    prev_b: int,
    target_action: int,
) -> np.ndarray:
    if not (0 <= int(target_action) < ACTIONS):
        raise ValueError(f"Invalid target_action: {target_action}")
    obs = np.asarray(state, dtype=np.float32)
    if obs.shape[-1] < OBS:
        raise ValueError(f"Expected state with at least {OBS} features, got {obs.shape}")
    mode = resolve_mode(kind_or_mode)
    x = float(obs[0])
    gate = max(x, 0.0)
    ia = (1.0 if (int(prev_a) == 0 and int(target_action) == 2) else 0.0) * gate * mode
    ib = (1.0 if (int(prev_b) == 0 and int(target_action) == 2) else 0.0) * gate * mode

    z = float(obs[2])
    base_z = 0.16 * z + (0.10 if int(target_action) == 2 else -0.25)
    z_a = np.float32(base_z + 1.70 * ia)
    z_b = np.float32(base_z + 1.70 * ib)
    delta = np.zeros(OBS, dtype=np.float32)
    delta[2] = z_a - z_b
    return delta


def matched_state_step(
    env,
    previous_action: int,
    target_action: int,
    state_override: np.ndarray | None = None,
) -> np.ndarray:
    if not isinstance(env, RelationWorld):
        raise ValueError("Matched-state predecessor intervention is only applicable to E5 RelationWorld")
    if not (0 <= int(target_action) < ACTIONS):
        raise ValueError(f"target_action must be in [0, {ACTIONS - 1}], got {target_action}")
    before = snapshot_env_state(env)
    branch = copy.deepcopy(env)
    if state_override is not None:
        arr = np.asarray(state_override, dtype=np.float32).copy()
        if arr.shape != (OBS,):
            raise ValueError(f"state_override must have shape ({OBS},), got {arr.shape}")
        branch.obs = arr
    branch.previous = int(previous_action)
    outcome = branch.step(int(target_action))
    assert_env_unchanged(env, before)
    return np.asarray(outcome, dtype=np.float32)


def intervene_predecessor(
    env,
    prev_a: int,
    prev_b: int,
    target_action: int,
    state_override: np.ndarray | None = None,
) -> dict:
    if not isinstance(env, RelationWorld):
        raise ValueError("intervene_predecessor is only applicable to E5 RelationWorld")
    before = snapshot_env_state(env)
    current_state = (
        np.asarray(state_override, dtype=np.float32).copy()
        if state_override is not None
        else env.obs.copy()
    )
    out_a = matched_state_step(env, prev_a, target_action, state_override=current_state)
    out_b = matched_state_step(env, prev_b, target_action, state_override=current_state)
    assert_env_unchanged(env, before)

    delta = out_a - out_b
    expected = analytical_interaction_delta(env.mode, current_state, prev_a, prev_b, target_action)
    return {
        "audit_type": "EVALUATOR_AUDIT",
        "intervention_type": "evaluator_internal_context_intervention",
        "agent_executable_claim": False,
        "state": current_state,
        "prev_a": int(prev_a),
        "prev_b": int(prev_b),
        "target_action": int(target_action),
        "outcome_a": out_a,
        "outcome_b": out_b,
        "delta": delta,
        "z_delta": float(delta[2]),
        "max_non_z_abs_delta": float(np.max(np.abs(np.delete(delta, 2)))),
        "l2_delta": float(np.linalg.norm(delta)),
        "analytical_expected_delta": expected,
        "analytical_z_delta": float(expected[2]),
        "formula_max_abs_error": float(np.max(np.abs(delta - expected))),
    }

