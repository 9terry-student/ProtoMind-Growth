from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from p18_m0_unified.core_unified import digest
from p18_m1b.core import DEFAULT_OBSERVATION_SPACE, UnifiedCausalConceptCore
from p18_m1b.depth_runs import assess, make_panel, online_planner
from p18_m1b.pilot import online_window
from p18_m1b.world import ConceptActionWorld


def test_runtime_imports_without_evaluator():
    cmd = """
import sys
from p18_m1b.core import DEFAULT_OBSERVATION_SPACE, UnifiedCausalConceptCore
assert not {'p18_m1b.world','p18_m1b.depth_runs','p18_m0_unified.worlds_m0','p18_m1a.worlds'} & sys.modules.keys()
"""
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    subprocess.run([sys.executable, "-c", cmd], env=env, check=True)


@pytest.mark.parametrize("regime", ["NO_SHIFT", "STEERABLE_PROXY"])
def test_online_discovery_and_qualification_govern_actual_goal(regime):
    seed = 18430000
    world = ConceptActionWorld(seed, regime)
    core = UnifiedCausalConceptCore(world.WIDTH, world.ACTIONS, seed=seed + 16)
    rng = np.random.default_rng(seed + 31)
    end, experience = online_window(core, world, rng, 1850, 0)
    assert len(experience) == core.counts["DISCOVERY"] + core.counts["INTERVENTION"] == 1850
    truth = world.truth()
    assert core.records[truth["source"]]["reified"]
    assert all(core.records[k]["depends_on"] for k in truth["upper"])
    for key in [truth["source"], *truth["upper"]]:
        evidence = core.records[key]["evidence"]
        assert min(evidence["validation_steps"]) > evidence["lock_step"]
    snapshot = json.loads(json.dumps(core.checkpoint()))
    assert digest(UnifiedCausalConceptCore.restore(snapshot).checkpoint()) == digest(snapshot)
    snapshot["m1b"]["state"]["counts"]["GOAL"] = 10
    with pytest.raises(ValueError, match="digest"):
        UnifiedCausalConceptCore.restore(snapshot)
    w, panel = make_panel(seed, regime, 0)
    result = assess(w, panel, online_planner(core, end, rng), process_step=core.observe)
    if regime == "STEERABLE_PROXY":
        assert result["abstention"] == 1
        assert all(core.records[key]["epistemic_status"] == "CAUSAL_UNRESOLVED" for key in truth["upper"])
        assert result["wrong_effect_per_goal"] == 0
    else:
        assert result["conditional_success"] == 1
        assert result["success"] > 0.65
        record = core.records[truth["source"]]
        assert record["reuse_log"]
        known = next(g for g in result["trials"] if g["success"])
        for space in (None, "another-public-space"):
            blocked = core.plan_goal(known["pre"], *known["goal"], observation_space=space)
            assert blocked["action"] is None and blocked["reason"] == "OBSERVATION_SPACE_UNVERIFIED"
        assert all(core.records[key]["qualification_history"][0]["independent_blocks"] == 16
                   for key in truth["upper"])
        # The unchanged public prediction entry point sees the same registered upper rule.
        rule = core.records[truth["upper"][0]]
        obs = result["trials"][0]["pre"]
        assert core.predict_next_state(obs, rule["action"])[rule["target"]] == pytest.approx(
            obs[rule["target"]] + core.predict_record(rule, obs))
        independent = truth["independent"]
        old_id = core.records[independent]["rule_id"]
        core._invalidate(truth["source"], "TEST_COUNTEREXAMPLE")
        assert all(core.records[key]["status"] == "HOLD" and not core._available(core.records[key])
                   for key in truth["upper"])
        assert core.records[independent]["rule_id"] == old_id and core.records[independent]["status"] == "LIVE"
        assert core.plan_goal(obs, rule["target"], 1, 0.3, observation_space=DEFAULT_OBSERVATION_SPACE)["action"] is None


def test_rollback_needs_new_probes_and_does_not_restore_action_authority():
    core = UnifiedCausalConceptCore(4, 2)
    previous = {"op": "PARTITION_2D", "s1": 0, "s2": 1, "cut1": 0.0, "cut2": 0.0,
                "leaves": [0.8, -0.8, -0.8, 0.8]}
    evidence = {"context": "TEST"}
    core._register("0:2", 0, 2, previous, [], evidence, reified=True)
    current = {**previous, "leaves": [-0.8, -0.8, -0.8, 0.8]}
    core._register("0:2", 0, 2, current, [], evidence, reified=True)
    core._invalidate("0:2", "TEST_COUNTEREXAMPLE")
    core.rows["0"] = [[0, [-1, -1, 0, 0], [-1, -1, 0, 0]]]
    assert core.request_rollback("0:2")
    for step in range(10):
        x = [-1, -1 if step % 2 == 0 else 1, 0, 0]
        y = x.copy()
        y[2] = 0.8 if step % 2 == 0 else -0.8
        core._last_step = step + 1
        core._validate_candidates("0", x, y)
    record = core.records["0:2"]
    assert record["revision_id"] == 3 and record["evidence"]["rollback_of"] == 1
    assert record["epistemic_status"] == "PREDICTIVE_ONLY" and record["qualification_scope"] is None
    assert core.plan_goal([-1, -1, 0, 0], 2, 1, 0.3, observation_space=DEFAULT_OBSERVATION_SPACE)["action"] is None
