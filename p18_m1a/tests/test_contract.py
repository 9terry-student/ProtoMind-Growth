from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from p18_m1a.causal_experiment import run_world
from p18_m1a.concepts import ConceptInquiryCore, fixed_partition


def test_core_import_closure_excludes_evaluator_modules():
    code = """
import sys
from p18_m1a.concepts import ConceptInquiryCore
assert not {'p18_m1a.worlds', 'p18_m1a.depth_experiment', 'p18_m0_unified.worlds_m0'} & set(sys.modules)
"""
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


@pytest.mark.parametrize(("seed", "regime", "frozen", "qualified"), [
    (18310000, "DIRECT_2D", True, "CAUSAL_VERIFIED"),
    (18310100, "STEERABLE_PROXY", True, "CAUSAL_UNRESOLVED"),
    (18310200, "PASSIVE_PROXY", False, None),
])
def test_matched_intervention_separates_action_effect_from_predictive_gain(seed, regime, frozen, qualified):
    row = run_world(seed, regime)
    candidate = row["candidates"][row["evaluator_truth"]["claim"]]
    assert candidate["observational_mse"] < candidate["constant_mse"] * 0.1
    assert row["frozen_verified"] == frozen
    evidence = candidate.get("qualification")
    if qualified is None:
        assert evidence is None
        assert candidate["status"] == "PREDICTIVE_ONLY"
    else:
        assert evidence["status"] == qualified
        assert evidence["first_stage"] == 1.0
        assert evidence["sensor_mediation"] == "CAUSAL_UNRESOLVED"
        assert evidence["pair_confirmed_null"] == (regime == "STEERABLE_PROXY")


def test_partition_cut_reuse_refits_values_and_does_not_modify_snapshot():
    x = np.repeat(np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]), 3, axis=0)
    y = np.repeat([-2.0, -2.0, -2.0, 1.0], 3)
    snapshot = {"op": "PARTITION_2D", "cut1": 0.11, "cut2": -0.23, "s1": 0, "s2": 1,
                "leaves": [2.0, -2.0, -2.0, 2.0]}
    updated = fixed_partition(x, y, snapshot)
    assert updated["leaves"] == [-2.0, -2.0, -2.0, 1.0]
    assert (updated["cut1"], updated["cut2"]) == (0.11, -0.23)
    assert snapshot["leaves"] == [2.0, -2.0, -2.0, 2.0]


def test_checkpoint_corruption_and_ungated_legacy_execution_blocked():
    core = ConceptInquiryCore(3, 2)
    checkpoint = json.loads(json.dumps(core.checkpoint()))
    assert json.loads(json.dumps(ConceptInquiryCore.restore(checkpoint).checkpoint())) == checkpoint
    checkpoint["m1a_concepts"]["state"]["next_id"] = 5
    with pytest.raises(ValueError, match="digest"):
        ConceptInquiryCore.restore(checkpoint)
    with pytest.raises(RuntimeError, match="qualified"):
        core.plan_goal_action([0.0] * 3, 0, 1, 0.3)
