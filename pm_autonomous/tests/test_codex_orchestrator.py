from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from uuid import uuid4

import pytest

from pm_autonomous import codex_orchestrator as worker
from pm_autonomous import core, engine
from pm_autonomous.core import PROPOSAL_REQUIRED_TEXT_FIELDS, atomic_write_json, check_scientific_hold, load_json, sha_file
from pm_autonomous.roles import CodexSlotBackend
from pm_autonomous.slots import PM_ROLE_SCHEMAS, RoleSlotLedger
from pm_autonomous.supervisor import default_runtime_paths


def pending_executor(root: Path) -> tuple[RoleSlotLedger, Path, dict]:
    ledger = RoleSlotLedger(root)
    schema = PM_ROLE_SCHEMAS["executor"]
    slot = ledger.allocate(
        cycle_id="ag-fixture", role="executor", provenance={},
        request={"prompt": "Synthetic source only", "output_schema": schema},
    )
    ledger.claim_intent(slot, execution_mode="LIVE_ANTIGRAVITY_AI_SUBAGENT")
    atomic_write_json(slot / "OUTPUT_SCHEMA.json", schema)
    status = {"status": "AWAITING_AGENT_TURN", "pending_slot": {
        "slot_id": slot.name, "slot_dir": str(slot), "role": "executor", "cycle_id": "ag-fixture",
    }}
    atomic_write_json(root / "state/STATUS.json", status)
    return ledger, slot, status


def write_events(path: Path, *events: dict) -> None:
    path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")


def test_confirmed_quota_retry_preserves_slot_and_source(tmp_path, monkeypatch):
    ledger, slot, status = pending_executor(tmp_path)
    intent_hash = sha_file(slot / "INTENT.json")
    calls = []
    payload = {"summary": "synthetic", "python_source": "print(1)"}
    success_session = str(uuid4())

    def launch(_cli, attempt, _timeout, _stop):
        calls.append(attempt)
        started = {"type": "thread.started", "thread_id": str(uuid4()) if len(calls) == 1 else success_session}
        if len(calls) == 1:
            terminal = [{"type": "turn.failed", "error": {"message": "usage limit reached"}}]
        else:
            terminal = [
                {"type": "item.completed", "item": {
                    "type": "agent_message", "text": json.dumps({"response_json": json.dumps(payload)}),
                }},
                {"type": "turn.completed", "usage": {"output_tokens": 10}},
            ]
        write_events(attempt / "events.jsonl", started, {"type": "turn.started"}, *terminal)

    monkeypatch.setattr(worker, "observe_quota", lambda *_args: {"ordinary": True})
    monkeypatch.setattr(worker, "launch_turn", launch)
    argv = ["--mode", "codex-slots", "--research-root", str(tmp_path)]
    with pytest.raises(RuntimeError, match="CODEX_QUOTA"):
        worker.service_slot(tmp_path, status, __file__, argv, retry=False)
    with pytest.raises(RuntimeError, match="CODEX_QUOTA"):
        worker.service_slot(tmp_path, status, __file__, argv, retry=False)
    assert len(calls) == 1
    assert not (slot / "FAILURE.json").exists()
    worker.service_slot(tmp_path, status, __file__, argv, retry=True)
    worker.service_slot(tmp_path, status, __file__, argv, retry=True)
    assert len(calls) == 2
    assert sha_file(slot / "INTENT.json") == intent_hash
    assert ledger.snapshot(slot)["head"]["seq"] == 2
    capsule = ledger.load_verified_result(slot)
    assert capsule["subagent_conversation_id"] == success_session
    assert capsule["execution_provenance"] == "LIVE_CODEX_SLOT_AGENT"
    assert capsule["response"] == payload
    assert load_json(calls[1] / "COMPLETION.json")["events_sha256"] == sha_file(calls[1] / "events.jsonl")


def test_interrupted_dispatch_is_never_resent_and_tool_use_is_rejected(tmp_path, monkeypatch):
    _, slot, status = pending_executor(tmp_path)
    calls = []

    def launch(_cli, attempt, _timeout, _stop):
        calls.append(attempt)
        write_events(attempt / "events.jsonl", {"type": "thread.started", "thread_id": str(uuid4())})
        raise RuntimeError("STOPPED:interrupted while waiting")

    monkeypatch.setattr(worker, "observe_quota", lambda *_args: {})
    monkeypatch.setattr(worker, "launch_turn", launch)
    with pytest.raises(RuntimeError, match="STOPPED"):
        worker.service_slot(tmp_path, status, __file__, [], retry=False)
    with pytest.raises(RuntimeError, match="UNKNOWN_OUTCOME"):
        worker.service_slot(tmp_path, status, __file__, [], retry=True)
    assert len(calls) == 1
    assert not (slot / "RESULT_CAPSULE.json").exists()
    events = tmp_path / "bad_events.jsonl"
    write_events(events, {"type": "thread.started", "thread_id": str(uuid4())}, {"type": "turn.started"},
                 {"type": "item.started", "item": {"type": "command_execution"}})
    with pytest.raises(RuntimeError, match="role used a tool"):
        worker.read_turn(events)


def test_slot_recovers_after_capsule_write_interruption(tmp_path, monkeypatch):
    ledger, slot, _ = pending_executor(tmp_path)
    payload = {"summary": "synthetic", "python_source": "print(1)"}
    actual_atomic_write = atomic_write_json

    def fail_write(*_args):
        raise OSError("simulated disk interruption")

    monkeypatch.setattr("pm_autonomous.slots.atomic_write_json", fail_write)
    provenance = {"execution_provenance": "LIVE_CODEX_SLOT_AGENT", "subagent_conversation_id": str(uuid4())}
    with pytest.raises(OSError):
        ledger.commit_result(slot, response=payload, **provenance)
    assert not (slot / "RESULT_CAPSULE.json").exists()
    monkeypatch.setattr("pm_autonomous.slots.atomic_write_json", actual_atomic_write)
    with pytest.raises(RuntimeError, match="different session"):
        ledger.commit_result(slot, response=payload, **{**provenance, "subagent_conversation_id": str(uuid4())})
    ledger.commit_result(slot, response=payload, **provenance)
    assert ledger.load_verified_result(slot)["response"] == payload
    assert ledger.snapshot(slot)["head"]["seq"] == 2


def test_scientific_hold_blocks_dispatch(tmp_path):
    _, slot, status = pending_executor(tmp_path)
    cycle = tmp_path / "experiments/ag-fixture"
    atomic_write_json(cycle / "PROPOSAL.json", {"hypothesis_id": "H-FIXTURE"})
    atomic_write_json(cycle / "SCIENTIFIC_HOLD.json", {
        "cycle_id": cycle.name, "proposal_sha256": sha_file(cycle / "PROPOSAL.json"), "reason": "unidentified",
    })
    with pytest.raises(RuntimeError, match="SCIENTIFIC_HOLD"):
        worker.service_slot(tmp_path, status, "unused", [], retry=False)
    assert not (slot / "CODEX_CLI").exists()
    atomic_write_json(cycle / "PROPOSAL.json", {"hypothesis_id": "H-DIFFERENT"})
    with pytest.raises(RuntimeError, match="scientific hold binding"):
        check_scientific_hold(tmp_path, cycle.name)


def test_scientific_hold_applies_to_archive_restored_without_hold(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    monkeypatch.setattr(core, "__file__", str(repo / "pm_autonomous/core.py"))
    research = tmp_path / "research"
    cycle = research / "experiments/ag-fixture"
    atomic_write_json(cycle / "PROPOSAL.json", {"hypothesis_id": "H-FIXTURE"})
    snapshot = repo / "research_snapshots/antigravity/cycles/ag-fixture/SCIENTIFIC_HOLD.json"
    atomic_write_json(snapshot, {
        "cycle_id": cycle.name, "proposal_sha256": sha_file(cycle / "PROPOSAL.json"), "reason": "unidentified",
    })
    assert not (cycle / snapshot.name).exists()
    with pytest.raises(RuntimeError, match="SCIENTIFIC_HOLD"):
        check_scientific_hold(research, cycle.name)


def test_quota_wait_is_bound_to_undispatched_attempt(tmp_path, monkeypatch):
    _, slot, status = pending_executor(tmp_path)
    calls = []
    plan = {"not_before_unix": 101, "reset_at_utc": "1970-01-01T00:01:40+00:00"}

    def observe(*_):
        calls.append("observe")
        raise worker.CodexQuotaExhausted(plan)

    monkeypatch.setattr(worker.time, "time", lambda: 100)
    monkeypatch.setattr(worker, "observe_quota", observe)
    for _ in range(2):
        with pytest.raises(worker.CodexQuotaExhausted):
            worker.service_slot(tmp_path, status, "unused", [], retry=False)
    attempt = slot / "CODEX_CLI/attempt-01"
    assert calls == ["observe"]
    assert load_json(attempt / "QUOTA_WAIT.json")["plan"] == plan
    assert not (attempt / "DISPATCH.json").exists()

    monkeypatch.setattr(worker.time, "time", lambda: 101)
    with pytest.raises(worker.CodexQuotaExhausted):
        worker.service_slot(tmp_path, status, "unused", [], retry=False)
    assert calls == ["observe", "observe"]


def test_codex_reviewer_packet_has_no_executor_source(tmp_path):
    backend = CodexSlotBackend(tmp_path)
    job_dir = tmp_path / "experiments/ag-fixture/roles/reviewer"
    port = engine.get_diagnostic_port("v101_event_summary_v1")
    source = "print('executor-only-result-901873')"
    with pytest.raises(engine.AwaitingAgentTurn) as raised:
        backend.reviewer_turn(job_dir, {"hypothesis_id": "H-FIXTURE"}, port, source)
    request = load_json(raised.value.slot_dir / "REQUEST.json")
    assert "executor-only-result-901873" not in request["prompt"]
    assert request["source"]["executor_source_sha256"] == core.digest(source)


def test_director_nonidentifiability_stops_before_input(tmp_path, monkeypatch):
    paths = replace(default_runtime_paths(), research_root=tmp_path / "research",
                    broker_root=tmp_path / "broker", workspaces_root=tmp_path / "workspaces")
    engine.bootstrap_workspace(paths)
    backend = CodexSlotBackend(paths.research_root)
    port = engine.get_diagnostic_port("v101_event_summary_v1")
    proposal = {
        **dict.fromkeys(PROPOSAL_REQUIRED_TEXT_FIELDS, "synthetic"),
        "hypothesis_id": "H-SYNTHETIC-NONIDENTIFIABILITY",
        "authority_id": core.DIAGNOSTIC_AUTHORITY_ID,
        "operation": port.operation, "implementation": port.port_id, "baseline_commit": paths.baseline_commit,
        **dict.fromkeys(core.PROPOSAL_BOOLEAN_FLAGS, False),
        "scientific_hold_reason": "Both candidate causes predict the same control outcome.",
    }
    monkeypatch.setattr(backend, "director_turn", lambda *_: proposal)
    controller = engine.AntigravityResearchEngine(paths, backend=backend)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="SCIENTIFIC_HOLD"):
            controller.run_single_cycle()
    status = controller.load_status()
    cycle = Path(status["cycle_path"])
    assert status["status"] == "SCIENTIFIC_HOLD"
    assert load_json(cycle / "PROPOSAL.json") == proposal
    assert load_json(cycle / "SCIENTIFIC_HOLD.json")["proposal_sha256"] == sha_file(cycle / "PROPOSAL.json")
    assert not (cycle / "INPUT.json").exists()
    assert not (cycle / "roles/executor").exists()


def test_submit_rejects_another_research_root(tmp_path):
    _, slot, _ = pending_executor(tmp_path / "first")
    with pytest.raises(RuntimeError, match="outside the selected research root"):
        worker.supervisor([
            "--mode", "codex-slots", "--research-root", str(tmp_path / "second"),
            "--submit-slot", str(slot), str(tmp_path / "missing.json"), "--subagent-id", str(uuid4()),
        ])
    assert not (slot / "RESULT_CAPSULE.json").exists()


@pytest.mark.parametrize("execution_finished", [True, False])
def test_cpu_subprocess_is_not_reexecuted_after_interruption(tmp_path, monkeypatch, execution_finished):
    paths = replace(default_runtime_paths(), research_root=tmp_path / "research",
                    broker_root=tmp_path / "broker", workspaces_root=tmp_path / "workspaces")
    engine.bootstrap_workspace(paths)
    atomic_write_json(paths.research_root / "state/GOAL.json", {"scope": "synthetic"})
    backend = CodexSlotBackend(paths.research_root)
    backend.execution_provenance = "SYNTHETIC_FAULT_INJECTION"
    port = engine.get_diagnostic_port("v101_event_summary_v1")
    proposal = {
        **dict.fromkeys(PROPOSAL_REQUIRED_TEXT_FIELDS, "synthetic"),
        "hypothesis_id": "H-CODEX-CPU-RESUME", "authority_id": "PM-USER-20261116-DIAGNOSTIC",
        "operation": port.operation, "implementation": port.port_id, "baseline_commit": paths.baseline_commit,
        **dict.fromkeys(("training", "oracle_to_model", "new_gradient", "external_data", "gpu"), False),
    }

    def collect(_baseline, path):
        atomic_write_json(path, {"values": [2, 3]})
        return path

    source = (
        "import hashlib, json, sys\n"
        "raw = open(sys.argv[1], 'rb').read()\n"
        "print(json.dumps({'input_sha256': hashlib.sha256(raw).hexdigest(), "
        "'metrics': {'total': sum(json.loads(raw)['values'])}}))\n"
    )
    review = {
        "python_source": source.replace("sum(json.loads(raw)['values'])", "sum(json.loads(raw)['values'][::-1])"),
        "verdict": "VERIFIED_DIAGNOSTIC",
        "next_question": "repeat",
    }
    monkeypatch.setattr(engine, "get_diagnostic_port", lambda _: replace(port, collect_input=collect))
    monkeypatch.setattr(backend, "director_turn", lambda *_a, **_k: proposal)
    monkeypatch.setattr(backend, "executor_turn", lambda *_a, **_k: {"python_source": source})
    monkeypatch.setattr(backend, "reviewer_turn", lambda *_a, **_k: review)
    monkeypatch.setattr(backend, "critic_turn", lambda *_a, **_k: {"assessment": "SATISFIED"})
    run_isolated = engine.run_isolated_source
    calls = []

    def interrupt(**kwargs):
        calls.append(kwargs["work_dir"].name)
        if len(calls) == 1:
            if execution_finished:
                run_isolated(**{**kwargs, "output_path": tmp_path / "shadow_result.json"})
            raise KeyboardInterrupt
        return run_isolated(**kwargs)

    monkeypatch.setattr(engine, "run_isolated_source", interrupt)
    controller = engine.AntigravityResearchEngine(paths, backend=backend, enforce_preregistered_budget=True)
    with pytest.raises(KeyboardInterrupt):
        controller.run_single_cycle()
    if execution_finished:
        assert controller.run_single_cycle()["metrics"] == {"total": 5}
        assert calls == ["executor", "reviewer"]
    else:
        with pytest.raises(RuntimeError, match="UNKNOWN_OUTCOME:interrupted experiment attempt"):
            controller.run_single_cycle()
        assert calls == ["executor"]
