
"""Tests 1-6 and P0/P1 regressions for Matched-State Predecessor Intervention."""
import numpy as np
import pytest

from track_b_origin.environment import ACTIONS, OBS
from track_b_v05.environment import simulator
from track_b_v05_relation_diagnostic.evaluator import (
    analytical_interaction_delta,
    intervene_predecessor,
    snapshot_env_state,
)
from track_b_v05_relation_diagnostic.predecessor_probe import (
    NEUTRAL_PREDECESSOR,
    probe_edge_physical_interaction,
    probe_state_grid,
)


def test_1_e5_matched_state_predecessor_z_delta_matches_formula():
    env = simulator("E5", 8101)
    state = np.array([0.62, -0.20, 0.15, 0.05, -0.40, 0.30], dtype=np.float32)
    res = intervene_predecessor(env, prev_a=0, prev_b=1, target_action=2, state_override=state)
    expected_z = np.float32(0.16 * state[2] + 0.10 + 1.70 * state[0]) - np.float32(0.16 * state[2] + 0.10)
    assert np.isclose(res["z_delta"], float(expected_z), atol=1e-6)
    assert res["max_non_z_abs_delta"] == 0.0
    assert res["formula_max_abs_error"] <= 1e-6


def test_2_e5_null_predecessor_effect_is_zero():
    env = simulator("E5-Null", 8101)
    rng = np.random.default_rng(42)
    for _ in range(16):
        s = rng.uniform(-0.8, 0.8, size=(OBS,)).astype(np.float32)
        s[0] = 0.75
        for p_a in range(ACTIONS):
            for act in range(ACTIONS):
                res = intervene_predecessor(env, prev_a=p_a, prev_b=NEUTRAL_PREDECESSOR, target_action=act, state_override=s)
                assert np.all(res["delta"] == 0.0)


def test_3_x_nonpositive_gate_effect_is_zero():
    env = simulator("E5", 8101)
    for x_val in (-0.75, -0.25, -1e-5, 0.0):
        s = np.array([x_val, 0.1, -0.2, 0.3, -0.1, 0.2], dtype=np.float32)
        res = intervene_predecessor(env, prev_a=0, prev_b=1, target_action=2, state_override=s)
        assert res["z_delta"] == 0.0
        assert np.all(res["delta"] == 0.0)


def test_4_non_target_action_2_effect_is_zero():
    env = simulator("E5", 8101)
    s = np.array([0.70, -0.1, 0.25, -0.3, 0.1, 0.0], dtype=np.float32)
    for target_action in (0, 1, 3, 4):
        res = intervene_predecessor(env, prev_a=0, prev_b=NEUTRAL_PREDECESSOR, target_action=target_action, state_override=s)
        assert res["z_delta"] == 0.0
        assert np.all(res["delta"] == 0.0)


def test_5_e5_shift_and_changed_sign_and_magnitude():
    s = np.array([0.50, 0.1, -0.1, 0.2, -0.2, 0.05], dtype=np.float32)
    env_e5 = simulator("E5", 8101)
    env_shift = simulator("E5-Shift", 8101)
    env_changed = simulator("E5-Changed", 8101)

    r_e5 = intervene_predecessor(env_e5, prev_a=0, prev_b=NEUTRAL_PREDECESSOR, target_action=2, state_override=s)
    r_shift = intervene_predecessor(env_shift, prev_a=0, prev_b=NEUTRAL_PREDECESSOR, target_action=2, state_override=s)
    r_changed = intervene_predecessor(env_changed, prev_a=0, prev_b=NEUTRAL_PREDECESSOR, target_action=2, state_override=s)

    assert r_e5["z_delta"] > 0.0
    assert r_shift["z_delta"] > 0.0
    assert r_changed["z_delta"] < 0.0
    assert np.isclose(r_shift["z_delta"], 0.55 * r_e5["z_delta"], atol=1e-5)
    assert np.isclose(r_changed["z_delta"], -1.0 * r_e5["z_delta"], atol=1e-5)


def test_6_evaluator_preserves_original_environment_and_rng_state():
    env = simulator("E5", 8101)
    env.reset()
    env.step(0)
    before = snapshot_env_state(env)
    clone_for_trajectory = simulator("E5", 8101)
    clone_for_trajectory.reset()
    clone_for_trajectory.step(0)

    _ = probe_state_grid("E5", seed=8101, num_states=16)
    _ = intervene_predecessor(env, prev_a=0, prev_b=2, target_action=2)
    after = snapshot_env_state(env)

    np.testing.assert_array_equal(before.obs, after.obs)
    assert before.previous == after.previous
    assert before.rng_state_json == after.rng_state_json
    for a in (2, 1, 4, 0, 3):
        np.testing.assert_array_equal(env.step(a), clone_for_trajectory.step(a))


def test_regression_neutral_predecessor_prevents_false_source_attribution_and_e2_guard():
    states = np.zeros((10, 28), dtype=np.float32)
    states[:, 0] = 0.60  # x > 0
    # In E5, source_action=0 -> target_action=2 has true interaction vs neutral (-1)
    p02 = probe_edge_physical_interaction("E5", 0, 2, states, seed=8101)
    assert p02["status"] == "MEASURED" and p02["has_physical_interaction"] is True
    assert p02["mean_l2_delta"] > 0.5

    # Source actions 1, 2, 3, 4 -> target_action=2 must have ZERO physical effect vs neutral (-1)
    for src in (1, 2, 3, 4):
        p_other = probe_edge_physical_interaction("E5", src, 2, states, seed=8101)
        assert p_other["has_physical_interaction"] is False
        assert p_other["max_abs_delta"] == 0.0

    # E2 must be marked NOT_APPLICABLE and rejected by intervene_predecessor
    assert probe_state_grid("E2", seed=8101)["status"] == "NOT_APPLICABLE"
    assert probe_edge_physical_interaction("E2", 0, 2, states)["status"] == "NOT_APPLICABLE"
    with pytest.raises(ValueError, match="RelationWorld"):
        intervene_predecessor(simulator("E2", 8101), 0, 1, 2)

    # Strict tolerance failure check
    failed_grid = probe_state_grid("E5", seed=8101, num_states=8, formula_atol=-1.0)
    assert failed_grid["status"] == "FAILED" and "formula_match" in failed_grid["failed_checks"]

