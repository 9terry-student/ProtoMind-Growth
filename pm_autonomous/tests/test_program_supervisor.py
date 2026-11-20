from pathlib import Path
import json
import subprocess
import sys
import time
from uuid import uuid4

import pytest

from pm_autonomous import codex_orchestrator as worker, program_supervisor as program
from pm_autonomous.core import CONTINUOUS_AUTONOMOUS_AUTHORITY_ID, Ledger, load_json, sha_file
from pm_autonomous.preregistration import INDEPENDENCE, INSUFFICIENT
from pm_autonomous.succession import DEV_SCOPE, verify_successor
from pm_autonomous.tests.test_codex_continuous import _workspace
from pm_autonomous.tests.test_codex_orchestrator import write_events
from pm_autonomous.tests.test_p18_theory_creation import (
    _FormalAndHybridMockBackend, _full_critic_payload, _p18_proposal,
)


def _held_director(paths, args, monkeypatch, *, unsupported=False, hypothesis_id="H-PROGRAM-HELD",
                   e0_hold=False, parent_hypothesis_id=None):
    root = paths.research_root
    calls = []

    def launch(_cli, attempt, _timeout, _stop):
        slot = attempt.parent.parent
        job = load_json(slot / "job.json")
        assert job["role"] == "director"
        calls.append(job["cycle_id"])
        proposal = _p18_proposal(paths.baseline_commit, hypothesis_id=hypothesis_id, execution_scope=DEV_SCOPE)
        if parent_hypothesis_id:
            proposal["parent_hypothesis_id"] = parent_hypothesis_id
        if unsupported:
            proposal["replay_contract"]["world_mapping"] = {"schema": program.E0_CONTRACT}
            proposal.update(verification_domain="EMPIRICAL", initialization_regime="EXTERNALLY_INITIALIZED",
                            independent_core_discovery_claim=False, training=False,
                            budget_ceiling={"preregistered_budget_seconds": 150})
            proposal["gradient_ownership_contract"]["trainable_modules"] = []
        else:
            proposal["scientific_hold_reason"] = "The current assay cannot identify the proposed cause."
            if e0_hold:
                proposal["replay_contract"]["world_mapping"] = {"schema": "pm_e0_scientific_hold_v1"}
                proposal.update(
                    question="Does delivering an internally constructed question change rule reuse?",
                    mechanism="Route the Core question through a controlled delivery boundary.",
                    falsifier="A matched delivery intervention with unchanged rule reuse refutes the prediction.",
                )
        write_events(
            attempt / "events.jsonl", {"type": "thread.started", "thread_id": str(uuid4())},
            {"type": "turn.started"},
            {"type": "item.completed", "item": {
                "type": "agent_message", "text": json.dumps({"response_json": json.dumps(proposal)}),
            }},
            {"type": "turn.completed", "usage": {"output_tokens": 1}},
        )
        worker.atomic_write_json(attempt / "PROCESS_EXIT.json", {"returncode": 0})

    monkeypatch.setattr(worker, "observe_quota", lambda *_: {"included_only": True})
    monkeypatch.setattr(worker, "launch_turn", launch)
    worker.supervisor([*args, "--once"])
    waiting = load_json(root / "state/STATUS.json")
    worker.service_slot(root, waiting, __file__, args, retry=False)
    worker.supervisor([*args, "--once"])
    status = load_json(root / "state/STATUS.json")
    assert status["status"] == ("WAIT_PROTOCOL" if unsupported else "SCIENTIFIC_HOLD")
    assert len(calls) == 1
    return status, Path(status["cycle_path"]), calls


@pytest.mark.parametrize("has_task", [False, True])
def test_program_hold_after_successor_selects_only_verified_development(tmp_path, monkeypatch, has_task):
    paths, args = _workspace(tmp_path, monkeypatch)
    root = paths.research_root
    status, held, _ = _held_director(paths, args, monkeypatch)
    if has_task:
        monkeypatch.setattr(program, "E0_HOLD_SHA256", sha_file(held / "SCIENTIFIC_HOLD.json"))
        monkeypatch.setattr(program, "E0_PRECURSOR", status["hypothesis_id"])
    first = program.ResearchProgramSupervisor(paths).advance(status, held)
    status, reheld, _ = _held_director(paths, args, monkeypatch, hypothesis_id="H-E0-REHELD", e0_hold=True,
                                     parent_hypothesis_id=status["hypothesis_id"])
    assert reheld.name == first["successor_cycle_id"]
    portable = root / "registry/events_snapshot.jsonl"
    baseline = portable.read_bytes()
    slots = set((root / "slots").iterdir())
    cycles = set((root / "experiments").iterdir())
    monkeypatch.setattr(worker, "service_slot", lambda *a, **k: pytest.fail("unexpected role dispatch"))

    for _ in range(2):
        result = worker.drive(root, __file__, args, max_cycles=None, max_turns=None, retry=False,
                              continuous=True, runtime_paths=paths)
        assert result["status"] == "SCIENTIFIC_HOLD"
        assert result["verified_protocol_wait"] is True
        assert result["completed_this_run"] == result["processed_slots"] == 0
        report = load_json(root / "state/PROGRAM_STATUS.json")
        assert report["status"] == ("PROGRAM_DEVELOPMENT_WAIT" if has_task else "PROGRAM_BLOCKED_PROTOCOL")
        assert report.get("development_task_id") == first.get("development_task_id")
        assert report["reason"] == status["reason"]
        assert report["execution_authorized"] is False
    assert portable.read_bytes() == baseline
    assert load_json(root / "state/STATUS.json") == status
    assert set((root / "slots").iterdir()) == slots
    assert set((root / "experiments").iterdir()) == cycles
    assert not (root / "authority/DEV_SEED_REGISTRY.json").is_file()


def test_program_recovers_interrupted_succession_and_opens_an_independent_director(tmp_path, monkeypatch):
    paths, args = _workspace(tmp_path, monkeypatch)
    root = paths.research_root
    status, held, calls = _held_director(paths, args, monkeypatch)
    original = {p: sha_file(p) for p in held.rglob("*") if p.is_file()}
    portable = root / "registry/events_snapshot.jsonl"
    prefix = portable.read_bytes()
    real = Ledger.export_jsonl
    monkeypatch.setattr(program, "E0_HOLD_SHA256", original[held / "SCIENTIFIC_HOLD.json"])
    monkeypatch.setattr(program, "E0_PRECURSOR", status["hypothesis_id"])

    def interrupt(self, dest):
        raise KeyboardInterrupt("terminated after both program events")

    monkeypatch.setattr(Ledger, "export_jsonl", interrupt)
    with pytest.raises(KeyboardInterrupt, match="after both program events"):
        program.ResearchProgramSupervisor(paths).advance(status, held)
    assert load_json(root / "state/STATUS.json") == status
    assert portable.read_bytes() == prefix
    monkeypatch.setattr(Ledger, "export_jsonl", real)
    event = program.ResearchProgramSupervisor(paths).advance(status, held)
    successor = root / "experiments" / event["successor_cycle_id"]
    task = load_json(root / "program/development" / f"{event['development_task_id']}.json")
    assert task["execution_authorized"] is False
    ledger = Ledger(root / "registry/events.sqlite")
    try:
        assert verify_successor(paths, successor, ledger) == event
        assert ledger.records(program.EVENT) == [event]
        assert ledger.records(program.DEVELOPMENT_EVENT) == [task]
        assert ledger.records("CYCLE_COMPLETED") == []
    finally:
        ledger.close()
    assert portable.read_bytes().startswith(prefix)
    assert {p: sha_file(p) for p in original} == original
    assert not (held / "INPUT.json").exists()
    assert not (successor / "INPUT.json").exists()

    worker.supervisor([*args, "--once"])
    pending = load_json(root / "state/STATUS.json")["pending_slot"]
    assert pending["role"] == "director"
    assert pending["cycle_id"] == successor.name
    assert pending["slot_id"] != event["original_director_receipt"]["slot_id"]
    assert len(calls) == 1


def test_stop_wins_after_recovering_partial_program_commit(tmp_path, monkeypatch):
    paths, args = _workspace(tmp_path, monkeypatch)
    root = paths.research_root
    status, held, calls = _held_director(paths, args, monkeypatch)
    monkeypatch.setattr(program, "E0_HOLD_SHA256", sha_file(held / "SCIENTIFIC_HOLD.json"))
    monkeypatch.setattr(program, "E0_PRECURSOR", status["hypothesis_id"])
    supervisor = program.ResearchProgramSupervisor(paths)
    stop = root / "state/STOP_REQUEST.json"
    real_add, real_export = Ledger.add, Ledger.export_jsonl
    portable = root / "registry/events_snapshot.jsonl"
    baseline = portable.read_bytes()

    def interrupt_before_succession(self, kind, payload):
        if kind == program.EVENT:
            raise KeyboardInterrupt("between appends")
        return real_add(self, kind, payload)

    monkeypatch.setattr(Ledger, "add", interrupt_before_succession)
    with pytest.raises(KeyboardInterrupt, match="between appends"):
        supervisor.advance(status, held)
    assert portable.read_bytes() == baseline
    assert load_json(root / "state/STATUS.json") == status
    monkeypatch.setattr(Ledger, "add", real_add)

    def export_then_stop(self, destination):
        result = real_export(self, destination)
        worker.atomic_write_json(stop, {"reason": "CLI_STOP"})
        return result

    monkeypatch.setattr(Ledger, "export_jsonl", export_then_stop)
    with pytest.raises(RuntimeError, match="STOPPED:stop requested before publishing"):
        supervisor.advance(status, held)
    committed = portable.read_bytes()
    assert load_json(root / "state/STATUS.json") == status
    stop.unlink()  # Synthetic operator release.
    monkeypatch.setattr(Ledger, "export_jsonl", real_export)
    event = supervisor.advance(status, held)
    ledger = Ledger(root / "registry/events.sqlite")
    try:
        assert ledger.records(program.EVENT) == [event]
        assert len(ledger.records(program.DEVELOPMENT_EVENT)) == 1
        assert ledger.records("CYCLE_COMPLETED") == []
    finally:
        ledger.close()
    assert portable.read_bytes() == committed
    assert len(calls) == 1


def test_cli_stop_survives_successor_publication_lock(tmp_path, monkeypatch):
    paths, _ = _workspace(tmp_path, monkeypatch)
    root = paths.research_root
    stop = root / "state/STOP_REQUEST.json"
    retry_marker = tmp_path / "retry"
    # Use separate processes so the test exercises the production OS lock.
    command = """
from pathlib import Path
import sys
from pm_autonomous import supervisor
sleep = supervisor.time.sleep
def record_retry(seconds):
    Path(sys.argv[2]).touch()
    sleep(seconds)
supervisor.time.sleep = record_retry
raise SystemExit(supervisor.main(["--research-root", sys.argv[1], "--stop"]))
"""
    with program.get_platform_adapter().host_lock(stop.with_name("operator-stop.lock")):
        child = subprocess.Popen([sys.executable, "-B", "-c", command, str(root), str(retry_marker)])
        deadline = time.monotonic() + 4
        while not retry_marker.exists() and child.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        observed_contention = retry_marker.is_file() and not stop.exists()
    try:
        assert child.wait(timeout=10) == 0
        assert observed_contention
        assert program.stop_state(stop)[0] == "PROGRAM_STOPPED_BY_USER"
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)


@pytest.mark.parametrize(("record", "error"), [
    ("checkpoint", "checkpoint differs"),
    ("succession", "missing successor receipt"),
    ("development", "development evidence drift"),
])
def test_reheld_successor_rejects_evidence_drift(tmp_path, monkeypatch, record, error):
    paths, args = _workspace(tmp_path, monkeypatch)
    root = paths.research_root
    status, held, _ = _held_director(paths, args, monkeypatch)
    monkeypatch.setattr(program, "E0_HOLD_SHA256", sha_file(held / "SCIENTIFIC_HOLD.json"))
    monkeypatch.setattr(program, "E0_PRECURSOR", status["hypothesis_id"])
    supervisor = program.ResearchProgramSupervisor(paths)
    first = supervisor.advance(status, held)
    status, reheld, _ = _held_director(paths, args, monkeypatch, hypothesis_id="H-E0-REHELD", e0_hold=True,
                                     parent_hypothesis_id=status["hypothesis_id"])
    if record == "checkpoint":
        path = root / "checkpoints" / paths.agent_id / reheld.name / "VALIDATE_PROPOSAL.json"
        payload = load_json(path)
        payload["state"]["updated_at"] = "changed"
    elif record == "succession":
        path = reheld / program.FILE
        payload = {**load_json(path), "execution_authorized": True}
    else:
        path = root / "program/development" / f"{first['development_task_id']}.json"
        payload = {**load_json(path), "execution_authorized": True}
    worker.atomic_write_json(path, payload)
    prefix = (root / "registry/events_snapshot.jsonl").read_bytes()
    with pytest.raises(RuntimeError, match=f"INTEGRITY_FAILURE:.*{error}"):
        supervisor.advance(status, reheld)
    assert (root / "registry/events_snapshot.jsonl").read_bytes() == prefix
    assert load_json(root / "state/STATUS.json") == status


def test_legacy_stop_release_requires_exact_approval_and_server_readback(tmp_path, monkeypatch):
    paths, _ = _workspace(tmp_path, monkeypatch)
    stop = paths.research_root / "state/STOP_REQUEST.json"
    original = {"reason": "CLI_STOP", "requested_at": "2026-11-19T05:54:05+00:00"}
    worker.atomic_write_json(stop, original)
    stop_sha = sha_file(stop)
    evidence = tmp_path / "evidence"
    archive = evidence / "operator-stops" / stop_sha / stop.name
    archive.parent.mkdir(parents=True)
    archive.write_bytes(stop.read_bytes())
    server = evidence / "STOP_REQUEST.drive-readback.json"
    server.write_bytes(b"unexpected bytes")
    worker.atomic_write_json(evidence / "STOP_DRIVE_READBACK.json", {
        "drive_file_id": "fixture-readback", "sha256": stop_sha,
    })
    receipt = evidence / "USER_RESUME_APPROVAL.json"
    worker.atomic_write_json(receipt, {
        "schema": program.RESUME_APPROVAL, "scope": program.RESUME_SCOPE,
        "program": paths.agent_branch, "authority_id": CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
        "prior_stop_origin": "UNKNOWN", "prior_stop_requested_at": original["requested_at"],
        "stop_sha256": stop_sha,
    })
    approval_sha = sha_file(receipt)
    with pytest.raises(RuntimeError, match="resume approval hash mismatch"):
        program.release_legacy_stop(paths, evidence, "0" * 64)
    with pytest.raises(RuntimeError, match="server readback mismatch"):
        program.release_legacy_stop(paths, evidence, approval_sha)
    assert sha_file(stop) == stop_sha
    server.write_bytes(archive.read_bytes())
    release = program.release_legacy_stop(paths, evidence, approval_sha)
    assert not stop.exists()
    assert sha_file(archive) == stop_sha
    assert load_json(release)["approval_sha256"] == approval_sha
    worker.atomic_write_json(stop, {**original, "requested_at": "2026-11-20T00:00:00+00:00"})
    with pytest.raises(RuntimeError, match="active stop differs"):
        program.release_legacy_stop(paths, evidence, approval_sha)


def test_continuous_driver_continues_after_hold_and_retries_backup(tmp_path, monkeypatch):
    paths, args = _workspace(tmp_path, monkeypatch)
    root = paths.research_root
    status, held, calls = _held_director(paths, args, monkeypatch)
    attempted = []
    phases = []

    def backup(_paths, snapshot, **_opts):
        if snapshot["status"] == "SUCCESSOR_READY":
            attempted.append(snapshot)
            if len(attempted) == 1:
                raise OSError("temporary backup outage")

    def sleep(_):
        phases.append(load_json(root / "state/PROGRAM_STATUS.json")["status"])

    def inspect_new_director(_root, live, *_args, **_kwargs):
        assert live["pending_slot"]["role"] == "director"
        assert live["pending_slot"]["cycle_id"] != held.name
        assert len(attempted) == 2 and attempted[0] == attempted[1]
        raise KeyboardInterrupt("successor dispatch boundary reached")

    monkeypatch.setattr(worker, "backup_research_boundary", backup)
    monkeypatch.setattr(worker.time, "sleep", sleep)
    monkeypatch.setattr(worker, "service_slot", inspect_new_director)
    with pytest.raises(KeyboardInterrupt, match="successor dispatch boundary"):
        worker.drive(root, __file__, args, max_cycles=None, max_turns=None, retry=False,
                     continuous=True, runtime_paths=paths, sync_drive=True)
    assert phases == ["PROGRAM_WAIT_MAINTENANCE"]
    intents = list((root / "program/maintenance").glob("*/INTENT.json"))
    assert len(intents) == 1
    receipt = load_json(intents[0].with_name("RESUMED.json"))
    assert receipt == {**load_json(intents[0]), "verified_backup": True}
    assert len(calls) == 1
    assert (held / "SCIENTIFIC_HOLD.json").is_file()


@pytest.mark.parametrize(("stop_request", "expected"), [
    ({"reason": "CLI_STOP"}, "PROGRAM_BLOCKED_AUTHORITY"),
    ({"schema": "pm_operator_stop_v1", "reason": "CLI_STOP", "operator": "fixture", "requested_at": "2026-11-19"},
     "PROGRAM_STOPPED_BY_USER"),
])
def test_stop_request_blocks_program_transition(tmp_path, monkeypatch, stop_request, expected):
    paths, args = _workspace(tmp_path, monkeypatch)
    root = paths.research_root
    status, held, calls = _held_director(paths, args, monkeypatch)
    stop = root / "state/STOP_REQUEST.json"
    worker.atomic_write_json(stop, stop_request)
    sha = sha_file(stop)
    result = worker.drive(root, __file__, args, max_cycles=None, max_turns=None, retry=False,
                          continuous=True, runtime_paths=paths)
    assert result["status"] == "STOPPED"
    assert load_json(root / "state/PROGRAM_STATUS.json")["status"] == expected
    assert load_json(root / "state/STATUS.json") == status and sha_file(stop) == sha
    assert len(calls) == 1


def test_preregistration_independence_objection_still_blocks_succession(monkeypatch):
    monkeypatch.setattr(program, "inspect_prereg_rejection", lambda *_: {
        "rejection": {"categories": [INDEPENDENCE, INSUFFICIENT]},
    })
    with pytest.raises(RuntimeError, match="WAIT_PROTOCOL:.*independent Reviewer requires an independence audit"):
        program._rejection_context(None, "ag-test", None)


def test_unresolved_execution_prevents_program_succession(tmp_path, monkeypatch):
    paths, args = _workspace(tmp_path, monkeypatch)
    root = paths.research_root
    status, held, _ = _held_director(paths, args, monkeypatch)
    worker.atomic_write_json(paths.workspaces_root / "cycles" / held.name / "SUBPROCESS_INTENT.json", {})
    prefix = (root / "registry/events_snapshot.jsonl").read_bytes()
    with pytest.raises(RuntimeError, match="UNKNOWN_OUTCOME:.*post-Director"):
        program.ResearchProgramSupervisor(paths).advance(status, held)
    assert (root / "registry/events_snapshot.jsonl").read_bytes() == prefix


def test_hold_to_completed_successor_with_local_cpu(tmp_path, monkeypatch):
    paths, args = _workspace(tmp_path, monkeypatch)
    root = paths.research_root
    _, held, _ = _held_director(paths, args, monkeypatch)
    held_sha = sha_file(held / "SCIENTIFIC_HOLD.json")
    proposal = _p18_proposal(
        paths.baseline_commit, hypothesis_id="H-PROGRAM-COUNTEREXAMPLE",
        parent_hypothesis_id="H-PROGRAM-HELD", execution_scope=DEV_SCOPE,
        question="Can a different finite counterexample filter improve rule selection?",
        falsifier="Seven independent paired strict wins are required after the verification gate.",
        implementation="synthetic_program_counterexample_control",
        budget_ceiling={"preregistered_budget_seconds": 150},
    )
    proposal["replay_contract"]["world_mapping"] = "Offset indexes the counterexample filter in both arms."
    fake = _FormalAndHybridMockBackend(proposal)
    invoked = []

    def launch(_cli, attempt, _timeout, _stop):
        job = load_json(attempt.parent.parent / "job.json")
        role, cycle_id = job["role"], job["cycle_id"]
        assert cycle_id != held.name
        session = str(uuid4())
        invoked.append((cycle_id, role, session))
        if role == "director":
            response = proposal
        elif role == "executor":
            response = fake.executor_turn(None, proposal, None)
        elif role == "reviewer":
            response = fake.reviewer_turn(None, proposal, None, None)
        else:
            response = _full_critic_payload(proposal)
        if role in {"executor", "reviewer"}:
            response["python_source"] = response["python_source"].replace(
                "print(json.dumps(out))",
                "out['metrics']['paired_effects'] = [1.0] * 8\nprint(json.dumps(out))",
            )
        write_events(
            attempt / "events.jsonl", {"type": "thread.started", "thread_id": session},
            {"type": "turn.started"},
            {"type": "item.completed", "item": {"type": "agent_message", "text": json.dumps(
                response if role == "executor" else {"response_json": json.dumps(response)},
            )}},
            {"type": "turn.completed", "usage": {"output_tokens": 1}},
        )
        worker.atomic_write_json(attempt / "PROCESS_EXIT.json", {"returncode": 0})

    monkeypatch.setattr(worker, "launch_turn", launch)
    report = worker.drive(root, __file__, args, max_cycles=1, max_turns=None, retry=False,
                          continuous=True, runtime_paths=paths)
    assert report["status"] == "COMPLETE"
    assert [role for _, role, _ in invoked] == ["director", "executor", "reviewer", "critic"]
    assert len({session for _, _, session in invoked}) == 4
    assert sha_file(held / "SCIENTIFIC_HOLD.json") == held_sha
    cycle = root / "experiments" / invoked[0][0]
    selection = load_json(cycle / "PROGRAM_RESEARCH_SELECTION.json")
    assert selection["question_origin"] == "EXTERNAL_RESEARCH_AGENT"
    assert selection["successor_preregistration_sha256"] == sha_file(cycle / "PROPOSAL.json")
    assert sorted(p.parent.name for p in (paths.workspaces_root / "cycles" / cycle.name).glob(
        "*/EXECUTION.json",
    )) == ["executor", "reviewer"]
    ledger = Ledger(root / "registry/events.sqlite")
    try:
        assert [record["cycle_id"] for record in ledger.records("CYCLE_COMPLETED")] == [cycle.name]
    finally:
        ledger.close()


def test_unsupported_contract_opens_development_without_seeds(tmp_path, monkeypatch):
    paths, args = _workspace(tmp_path, monkeypatch)
    root = paths.research_root
    status, held, calls = _held_director(paths, args, monkeypatch, unsupported=True)
    assert status["reason"] == program.UNSUPPORTED_REPLAY
    event = program.ResearchProgramSupervisor(paths).advance(status, held)
    task = load_json(root / "program/development" / f"{event['development_task_id']}.json")
    assert task["contract"] == program.E0_CONTRACT
    assert task["stage"] == "AWAITING_INDEPENDENT_CONTRACT_VALIDATION"
    assert not (held / "INPUT.json").exists()
    assert not (root / "authority/DEV_SEED_REGISTRY.json").exists()
    assert len(calls) == 1


def test_unsupported_contract_reuses_existing_development_event(tmp_path, monkeypatch):
    paths, args = _workspace(tmp_path, monkeypatch)
    root = paths.research_root
    task = {
        "schema": "pm_contract_development_task_v1",
        "contract": program.E0_CONTRACT,
        "authority_id": CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
        "source_cycle_id": "ag-earlier-development",
        "scope": "ISOLATED_ENGINEERING_ONLY",
        "execution_authorized": False,
        "stage": "AWAITING_INDEPENDENT_CONTRACT_VALIDATION",
        "task_id": "dev-" + "a" * 24,
    }
    worker.atomic_write_json(root / "program/development" / f"{task['task_id']}.json", task)
    ledger = Ledger(root / "registry/events.sqlite")
    try:
        ledger.add(program.DEVELOPMENT_EVENT, task)
        ledger.export_jsonl(root / "registry/events_snapshot.jsonl")
    finally:
        ledger.close()

    status, held, _ = _held_director(paths, args, monkeypatch, unsupported=True)
    event = program.ResearchProgramSupervisor(paths).advance(status, held)
    ledger = Ledger(root / "registry/events.sqlite")
    try:
        assert event["development_task_id"] == task["task_id"]
        assert ledger.records(program.DEVELOPMENT_EVENT) == [task]
        assert verify_successor(paths, root / "experiments" / event["successor_cycle_id"], ledger) == event
    finally:
        ledger.close()


def test_program_refuses_portable_ledger_drift(tmp_path, monkeypatch):
    paths, args = _workspace(tmp_path, monkeypatch)
    root = paths.research_root
    status, held, _ = _held_director(paths, args, monkeypatch)
    portable = root / "registry/events_snapshot.jsonl"
    line = json.loads(portable.read_bytes())
    line["hash"] = "0" * 64
    portable.write_text(json.dumps(line) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="INTEGRITY_FAILURE:.*portable ledger prefix"):
        program.ResearchProgramSupervisor(paths).advance(status, held)
    assert load_json(root / "state/STATUS.json") == status


def test_e0_contract_hash_rejects_drift_before_development(tmp_path, monkeypatch):
    assert program.verify_e0_contract_document() == program.E0_CONTRACT_SHA256
    changed = tmp_path / "contract.md"
    original = program.E0_CONTRACT_DOCUMENT.read_text(encoding="utf-8")
    changed.write_text(original.replace("생성 포기", "계측 자료", 1), encoding="utf-8")
    monkeypatch.setattr(program, "E0_CONTRACT_DOCUMENT", changed)
    with pytest.raises(RuntimeError, match="E0 contract digest drift"):
        program.verify_e0_contract_document()
