import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from .evaluator import Session
from .learner import Inquiry, Learner, goal_plan
from .study import Evaluator, PROTOCOL, episode
from .world import World


def test_evaluator_import_boundary():
    here = Path(__file__).parent
    for name in ("learner.py", "study.py"):
        tree = ast.parse((here / name).read_bytes())
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                assert not {"evaluator", "world"} & set(ast.unparse(node).split("."))


def test_hidden_noise_and_consequential_signal():
    cfg = PROTOCOL["accounting"]
    b, c = (World(879, f, "native", cfg) for f in ("B", "C"))
    x = np.random.default_rng(9).uniform(-1, 1, (300, 3))
    np.testing.assert_array_equal(b.surface(x)[b.in_high(x)], np.full((b.in_high(x).sum(), 2), 0.08))
    assert np.var(c.surface(x)[c.in_high(x), 0]) > 0.12
    swapped = World(879, "C", "rotated_swapped", cfg)
    assert not np.any(c.in_high(x) & swapped.in_high(x))
    assert not np.array_equal(c.sensors(x), swapped.sensors(x))


def test_goal_uses_selected_child():
    predictions = np.asarray([[[0, 1], [9, -3], [-1, 2]]])
    assert goal_plan(predictions) == [[0, 0]]
    world = World(12, "D", "native", {**PROTOCOL["accounting"], "goal_count": 1})
    world.goal_noise[:] = 0
    trace = world.goal_outcomes([[0, 0]], 0.20)
    expected = world.surface(world.goals)[0]
    np.testing.assert_allclose(trace["outcomes"][0], [expected[0, 0], expected[1, 0]])


def test_sign_change_preserves_variance_rank():
    torch.set_num_threads(1)
    rows = World(456, "C", "native", PROTOCOL["accounting"]).train_rows()
    l = Learner(532)
    i = Inquiry(532, rows)
    xs = np.random.default_rng(66).uniform(-1, 1, (8, 3))
    p = l.predict(xs)
    a = i.scores("VOI_COMBINED", l, rows, xs, p)[0]
    b = i.scores("REP_SIGN", l, rows, xs, p)[0]
    np.testing.assert_allclose(a, b, atol=1e-15, rtol=0)


def test_oracle_refuses_unlocked_evaluation(tmp_path):
    s = Session(dict(config=PROTOCOL["accounting"], seed=8, family="A", variant="native",
                     mode="paid", dir=str(tmp_path)))
    with pytest.raises(ValueError, match="not locked"):
        s.finish("fake")


def test_two_process_budget_and_same_history(tmp_path):
    torch.set_num_threads(1)
    cfg = {**PROTOCOL["accounting"], "calibration_contexts": 8, "goal_count": 8,
           "route_contexts": 8, "holdout": 24, "budget": 37}
    base = {"mode": "paid", "family": "C", "variant": "native", "seed": 883, "learner_seed": 543}
    with Evaluator() as ev:
        result = episode(ev, tmp_path / "core", {**base, "arm": "VOI_COMBINED"}, cfg, None, {})
        cut = episode(ev, tmp_path / "cut", {**base, "arm": "NO_DEPENDENCY"}, cfg, None, {})
    assert result["account"]["query_samples"] == 2
    assert result["account"]["charged_units"] == 24
    assert result["account"]["steering_moves"] == 6
    assert result["history_sha256"] == cut["history_sha256"]
    assert result["metrics"]["initial_routed"] == cut["metrics"]["selected"]
    assert len(cut["goals"]["selected"]["outcomes"]) == 8
