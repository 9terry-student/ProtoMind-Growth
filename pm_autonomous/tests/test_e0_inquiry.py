"""Synthetic regression coverage for the versioned E0 pilot."""
import pytest

from pm_autonomous.e0_inquiry_audit import audit_source, read_trace, summarize
from pm_autonomous.e0_inquiry_core import InquiryCore, digest
from pm_autonomous.e0_inquiry_executor import execute
from pm_autonomous.e0_inquiry_reviewer import review
from pm_autonomous.e0_inquiry_runtime import CONTRACT, Journal, load, run_role, seed_worker


def fixture():
    core = InquiryCore(2, 2)
    core.samples = [
        [[-2, 0], 1, [-2, -2]], [[-1, 0], 1, [-1, -2]],
        [[1, 0], 1, [1, 2]], [[2, 0], 1, [2, 2]],
    ]
    return core.checkpoint()


def test_question_changes_action_before_response_and_state_restores():
    common = fixture()
    obs = [-1, 0]
    decisions = {}
    for arm in "ABCDEF":
        core = InquiryCore.restore(common)
        decisions[arm] = core.decide(obs, 4, arm, 0, {"source": "EXTERNAL_FIXED_CONTROL", "interventions": [0]}
                                     if arm == "D" else None)
    assert all(row["state_sha256"] == digest(common) for row in decisions.values())
    a = decisions["A"]
    assert a["action"] == 1 and decisions["B"]["action"] == decisions["C"]["action"] == 0
    assert a["effective"]["predictions"] == [0, -2]
    assert decisions["B"]["questions"] == decisions["F"]["questions"] == []
    assert decisions["C"]["effective"]["parent_id"] == a["selected_id"]


def test_frozen_hypothesis_uses_two_fresh_responses_then_routes():
    core = InquiryCore.restore(fixture())
    with pytest.raises(ValueError, match="without action"):
        core.observe([1, 2])
    first = core.decide([-1, 0], 4, "A", 0)
    with pytest.raises(ValueError, match="unobserved"):
        core.decide([-1, 0], 4, "A", 0)
    with pytest.raises(ValueError, match="requires an observed"):
        core.checkpoint()
    outcome = core.observe([-1, -2])
    assert outcome["executed_question_id"] == first["selected_id"] and outcome["updates"] == []
    second = core.decide([1, 0], 5, "A", 0)
    assert second["effective"]["rule"] == first["effective"]["rule"]
    learned, = core.observe([1, 2])["updates"]
    assert core.revision == 1 and learned["claim"] == "1:1"
    assert core.predict([-1, 0])["routed"][1][1] == -2
    assert core.predict([1, 0])["routed"][1][1] == 2


def test_two_harnesses_replay_identically_and_detect_trace_tampering(tmp_path):
    spec = load(CONTRACT)
    outputs = []
    # This seed exercises plumbing and never enters registered pilot results.
    for runner in (execute, review):
        path = tmp_path / runner.__name__
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            with seed_worker(spec) as (worker, start):
                runner(123, worker, spec, Journal(stream), start)
        head, records = read_trace(path)
        outputs.append((head, summarize(records, spec)))
    assert outputs[0] == outputs[1]
    assert all(row["environment_calls"] == 64 for row in outputs[0][1].values())
    assert len(audit_source()) == 8
    path.write_bytes(path.read_bytes().replace(b'"kind":"reset"', b'"kind":"other"', 1))
    with pytest.raises(ValueError, match="trace chain"):
        read_trace(path)


def test_duplicate_and_interrupted_roles_fail_closed(tmp_path):
    root = tmp_path / "research"
    authority = root / "authority"
    authority.mkdir(parents=True)
    (authority / "SEED_REGISTRY.json").write_text('{"seeds":[]}', encoding="utf-8")
    (authority / "DEV_SEED_REGISTRY.json").write_text('{"batches":[]}', encoding="utf-8")
    study = tmp_path / "study"

    def fail(seed, worker, spec, journal, start):
        raise RuntimeError("synthetic interruption")

    with pytest.raises(RuntimeError, match="interruption"):
        run_role(study, "executor", root, fail)
    with pytest.raises(FileExistsError):
        run_role(study, "executor", root, fail)
    assert (study / "executor/FAILURE.json").is_file()
    assert not (study / "executor/RESULT.json").is_file()
