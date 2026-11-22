import json
from uuid import uuid4

import pytest

from pm_autonomous.adapters import get_platform_adapter
from pm_autonomous.adapters.base import CpuObservation
from pm_autonomous.codex_orchestrator import EXECUTOR_SCHEMA
from pm_autonomous.continuous_continuity import apply_quarantine, inspect_dispatches, quarantine_path
from pm_autonomous.continuous_portfolio import CORE_TRACK
from pm_autonomous.continuous_research import _init_continuous_memory, run_continuous_cpu_research
from pm_autonomous.core import Ledger, atomic_write_json, load_json, sha_file
from pm_autonomous.tests.test_continuous_research import (
    _deterministic_experiment_source, _make_held_e0_runtime, _proposal_template,
)

OLD = "cc-1a2b3c4d5e6f"
ARCHIVE = {"sha256": "b" * 64, "drive_mount_sha256": "b" * 64, "file": "fixture.zip"}


def fixture(tmp_path, *, complete=False):
    paths = _make_held_e0_runtime(tmp_path)
    lane = paths.research_root / "continuous_cpu"
    cycle = lane / "cycles" / OLD
    attempt = cycle / "roles/executor/attempt-01"
    attempt.mkdir(parents=True)
    atomic_write_json(cycle / "ORIGIN.json", {"cycle_id": OLD})
    prompt = attempt / "prompt.txt"
    prompt.write_text("isolated proof", encoding="utf-8")
    atomic_write_json(attempt / "transport_schema.json", EXECUTOR_SCHEMA)
    atomic_write_json(attempt / "DISPATCH.json", {"role": "executor", "prompt_sha256": sha_file(prompt)})
    events = [{"type": "thread.started", "thread_id": str(uuid4())}, {"type": "turn.started"}]
    if complete:
        answer = json.dumps({"summary": "known result", "python_source": "print(1)"})
        events += [{"type": "item.completed", "item": {"type": "agent_message", "text": answer}},
                   {"type": "turn.completed", "usage": {"output_tokens": 10}}]
        atomic_write_json(attempt / "PROCESS_EXIT.json", {"returncode": 0})
    (attempt / "events.jsonl").write_text("\n".join(map(json.dumps, events)), encoding="utf-8")
    _init_continuous_memory(paths)
    ledger = Ledger(lane / "registry/events.sqlite")
    ledger.close()
    state = {"current_cycle": str(cycle), "completed_cycles": 0, "memory_revision": 0,
             "last_hypothesis_id": None, "hypothesis_ids": [], "protocol_fingerprints": []}
    atomic_write_json(lane / "state/STATE.json", state)
    atomic_write_json(lane / "state/STATUS.json", {"current_cycle": str(cycle), "status": "UNKNOWN_OUTCOME"})
    return paths, lane, cycle, attempt


def test_completed_native_executor_is_recoverable_and_blocks_release(tmp_path):
    _, lane, _, _ = fixture(tmp_path, complete=True)
    review = inspect_dispatches(lane, OLD)
    assert review["recoverable_executor_responses"] == 1
    with pytest.raises(RuntimeError, match="reconcile existing Executor"):
        apply_quarantine(lane, OLD, review, ARCHIVE, "test time")
    assert not quarantine_path(lane, OLD).exists()


def test_cannot_release_with_stop_changed_evidence_or_unverified_archive(tmp_path):
    paths, lane, _, attempt = fixture(tmp_path)
    review = inspect_dispatches(lane, OLD)
    stop = paths.research_root / "state/STOP_REQUEST.json"
    atomic_write_json(stop, {"reason": "fixture STOP"})
    with pytest.raises(RuntimeError, match="requested STOP"):
        apply_quarantine(lane, OLD, review, ARCHIVE, "test time")
    stop.unlink()
    with pytest.raises(RuntimeError, match="unverified archive"):
        apply_quarantine(lane, OLD, review, ARCHIVE | {"drive_mount_sha256": "c" * 64}, "test time")
    (attempt / "stderr.log").write_text("new evidence", encoding="utf-8")
    with pytest.raises(RuntimeError, match="review has drifted"):
        apply_quarantine(lane, OLD, review, ARCHIVE, "test time")
    assert not quarantine_path(lane, OLD).exists()


def test_atomic_release_recovers_after_intent_write_without_reclassifying(tmp_path, monkeypatch):
    _, lane, cycle, _ = fixture(tmp_path)
    review = inspect_dispatches(lane, OLD)
    from pm_autonomous import continuous_continuity as worker

    def interrupt(*_args, **_kwargs):
        raise OSError("simulated interruption before cursor release")

    with monkeypatch.context() as step:
        step.setattr(worker, "atomic_write_json", interrupt)
        with pytest.raises(OSError):
            apply_quarantine(lane, OLD, review, ARCHIVE, "first time")
    assert load_json(lane / "state/STATE.json")["current_cycle"] == str(cycle)
    before = sha_file(lane / "memory/LATEST.json")
    receipt = apply_quarantine(lane, OLD, review, ARCHIVE, "later time")
    assert receipt["quarantined_at"] == "first time"
    assert receipt["scientific_status"] == "UNKNOWN_OUTCOME"
    assert sha_file(lane / "memory/LATEST.json") == before
    assert inspect_dispatches(lane, OLD) == review
    assert apply_quarantine(lane, OLD, review, ARCHIVE, "third time") == receipt


def test_real_isolated_cpu_slots_cover_a_to_g_after_release(tmp_path, monkeypatch):
    monkeypatch.setattr(type(get_platform_adapter()), "observe_cpu",
                        lambda _self: CpuObservation(True, 1, 2 ** 24, "isolated fixture admission"))
    paths, lane, _, _ = fixture(tmp_path)
    review = inspect_dispatches(lane, OLD)
    apply_quarantine(lane, OLD, review, ARCHIVE, "fixture")
    topics = []
    seen = set()
    def synthetic_role(*, role_dir, role, **_kwargs):
        if role_dir.name == "core-contract-director":
            return {}  # No admissible hypothesis for this scripted allocation test.
        cycle = role_dir.parent.parent
        assert cycle.name != OLD
        selection = load_json(cycle / "PORTFOLIO.json")
        assert selection["allocation_track"] != CORE_TRACK
        if role == "director":
            topics.append(selection["selected_topic"])
            proposal = _proposal_template(len(topics), selection["parent_hypothesis_id"])
            proposal["research_topic"] = selection["selected_topic"]
            seen.add(cycle.name)
            return proposal
        if role == "executor":
            return {"summary": "deterministic plumbing fixture",
                    "python_source": _deterministic_experiment_source(0.12)}
        return {"assessment": "SUPPORTED", "summary": "fixture", "control_analysis": "fixture",
                "falsification_result": "fixture", "theory_update": "fixture", "limitations": "fixture",
                "next_experiment": "fixture", "information_value": "material"}

    status = run_continuous_cpu_research(paths, max_cycles=10, mirror_drive=False, role_runner=synthetic_role)
    assert status["status"] == "COMPLETE"
    memory = load_json(lane / "memory/LATEST.json")["completed_cycles"]
    assert len(memory) == 10 and all(row["cycle_id"] != OLD for row in memory)
    assert set(topics) == set("BCDEFG")
    core = [row for row in memory if row["allocation_track"] == CORE_TRACK]
    assert core == memory[:9:3] and len(core) == 3
    assert all(row["hypothesis_origin"] == "HOST_DEVELOPMENT_PROTOCOL" and row["core_intervention"] for row in core)
    assert len(seen) == 7 and inspect_dispatches(lane, OLD) == review
    tenth = load_json(lane / "cycles" / memory[-1]["cycle_id"] / "PORTFOLIO.json")
    assert tenth["reserved_core_slot"] and not tenth["unused_core_contracts"]
    assert tenth["reason"] == "reserved_core_no_unused_contract"
    ledger = Ledger(lane / "registry/events.sqlite")
    try:
        assert not ledger.records("TECHNICAL_FAILURE")
    finally:
        ledger.close()
    first = load_json(lane / "cycles" / memory[0]["cycle_id"] / "ORIGIN.json")
    assert first["after_quarantined_dispatch"]["cycle_id"] == OLD
