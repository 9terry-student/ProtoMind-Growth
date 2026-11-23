import ast
import json
from pathlib import Path

import numpy as np
import torch

from p18_open_concept_h002.core import sha
from .evaluator import World
from .study import PROTOCOL, byte_hash, episode, select


def test_learner_import_boundary():
    source = Path(__file__).with_name("learner.py").read_text(encoding="utf-8")
    assert all("evaluator" not in ast.unparse(node)
               for node in ast.walk(ast.parse(source)) if isinstance(node, (ast.Import, ast.ImportFrom)))


def test_worlds_have_distinct_structure():
    x = np.random.default_rng(9).uniform(-1, 1, (2000, 3))
    a, b, c = [World(330301, f) for f in PROTOCOL["seeds"]]
    av, bv, cv = (w.response_surface(x) for w in (a, b, c))
    np.testing.assert_allclose(av[:, 1], 0.08 - 0.86 * av[:, 0])
    np.testing.assert_array_equal(bv[b.trap(x)], np.zeros_like(bv[b.trap(x)]))
    assert np.mean((av - cv) ** 2) > 0.1
    assert not c.trap(x).any()
    assert np.array_equal(av[:, 0], cv[:, 0])


def test_score_mapping_interventions():
    rng = np.random.default_rng(17)
    scores = np.arange(24).reshape(12, 2)
    available = np.arange(12)
    assert select("VOI", available, scores, rng, False) == (11, 1, "MAX_SCORE")
    assert select("VOI_SHUFFLE", available, scores, rng, False) != (11, 1, "MAX_SCORE")
    assert select("VOI", available, np.zeros_like(scores), rng, False)[2] == "DEFERRED"
    assert select("QUESTION_DROP", available, scores, rng, False)[2] == "REMOVED"


def test_locks_and_dependency_intervention(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    config = {**PROTOCOL, "rounds": 2, "pool_size": 8, "probes_per_round": 3,
              "initial_contexts": 6, "validation_contexts": 4, "anchor_contexts": 6,
              "test_contexts": 8, "steps": 4}
    active = tmp_path / "active"
    blocked = tmp_path / "blocked"
    original = World.evaluate

    def guarded(self, xs, pred):
        assert any(tmp_path.glob("*/prediction_lock.json"))
        assert not (current / "result.json").exists()
        assert (current / "prediction_lock.json").is_file()
        return original(self, xs, pred)

    monkeypatch.setattr(World, "evaluate", guarded)
    current = active
    result = episode("B_NOISE", 330401, "VOI", active, config, {})
    current = blocked
    cut = episode("B_NOISE", 330401, "NO_DEPENDENCY", blocked, config, {})
    active_lock, cut_lock = [
        json.loads((p / "prediction_lock.json").read_text(encoding="utf-8"))
        for p in (active, blocked)]
    assert active_lock["training_sha256"] == cut_lock["training_sha256"]
    assert active_lock["test_predictions"] != cut_lock["test_predictions"]
    assert result["prediction_lock_sha256"] == byte_hash(active / "prediction_lock.json")
    assert cut["cost"]["inquiry_actions"] == result["cost"]["inquiry_actions"]
    previous = None
    for line in (active / "questions.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["type"] == "before_action":
            assert sha(record["record"]) == record["sha256"]
            previous = record["sha256"]
        else:
            assert record["question_sha256"] == previous
