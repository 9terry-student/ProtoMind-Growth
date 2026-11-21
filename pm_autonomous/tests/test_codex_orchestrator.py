from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shutil
from uuid import uuid4

import pytest

from pm_autonomous import codex_orchestrator as worker
from pm_autonomous import core, engine
from pm_autonomous.core import PROPOSAL_REQUIRED_TEXT_FIELDS, atomic_write_json, check_scientific_hold, digest, load_json, sha_file
from pm_autonomous.partition_runtime import LOCK, REVIEW_SCHEMA, STRUCTURED_REVIEW_SCHEMA, make_lock, review_prompt, review_source
from pm_autonomous.preregistration import FACTS_FILE, partition_facts
from pm_autonomous.roles import CodexSlotBackend
from pm_autonomous.seed_protocol import validate_development_protocol
from pm_autonomous.slots import PM_ROLE_SCHEMAS, RoleSlotLedger
from pm_autonomous.supervisor import default_runtime_paths


def test_unattended_codex_cli_pins_gpt_6_2_sol_high():
    config = worker.CLI_CONFIG
    overrides = [config[i + 1] for i in range(len(config) - 1) if config[i] == "-c"]
    assert 'model="gpt-6.2-sol"' in overrides
    assert 'model_reasoning_effort="high"' in overrides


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


@pytest.mark.parametrize("packet_kind", ["legacy", "structured", "tampered"])
def test_partition_reviewer_dispatch_checks_frozen_facts(tmp_path, monkeypatch, packet_kind):
    root = tmp_path / "research"
    cycle = root / "experiments/ag-fixture"
    cycle.mkdir(parents=True)
    archive = Path(__file__).resolve().parents[2] / "research_snapshots/antigravity/cycles/ag-8772fb7becd67f27"
    proposal_path = cycle / "PROPOSAL.json"
    shutil.copyfile(archive / proposal_path.name, proposal_path)
    proposal = load_json(proposal_path)
    protocol = validate_development_protocol(proposal, partition_required=True)
    lock = make_lock(proposal_path, protocol)
    atomic_write_json(cycle / LOCK, lock)
    facts = None if packet_kind == "legacy" else partition_facts(proposal, lock, protocol)
    if facts is not None:
        atomic_write_json(cycle / FACTS_FILE, {} if packet_kind == "tampered" else facts)
    schema = REVIEW_SCHEMA if facts is None else STRUCTURED_REVIEW_SCHEMA
    ledger = RoleSlotLedger(root)
    slot = ledger.allocate(
        cycle_id=cycle.name, role="reviewer", provenance={},
        request={"prompt": review_prompt(proposal, lock, facts),
                 "source": review_source(proposal, lock, cycle.name, facts), "output_schema": schema},
    )
    ledger.claim_intent(slot, execution_mode="LIVE_ANTIGRAVITY_AI_SUBAGENT")
    atomic_write_json(slot / "OUTPUT_SCHEMA.json", schema)
    status = {"status": "AWAITING_AGENT_TURN", "pending_slot": {
        "slot_id": slot.name, "slot_dir": str(slot), "role": "reviewer", "cycle_id": cycle.name,
    }}
    atomic_write_json(root / "state/STATUS.json", status)

    def reached_quota(*_args):
        raise RuntimeError("fixture reached provider admission")

    monkeypatch.setattr(worker, "observe_quota", reached_quota)
    expected = "Reviewer facts differ" if packet_kind == "tampered" else "reached provider admission"
    with pytest.raises(RuntimeError, match=expected):
        worker.service_slot(root, status, __file__, [], retry=False)
    assert not list(slot.glob("CODEX_CLI/attempt-*/DISPATCH.json"))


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
                    "type": "agent_message", "text": json.dumps(payload),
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


@pytest.mark.parametrize("execution_finished", [True, False, None], ids=["completed", "unknown", "protocol_hold"])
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
        atomic_write_json(path, {"values": [2, 3], "dev_seeds": [11, 22, 33]})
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
    def executor(job_dir, *_args, **_kwargs):
        if execution_finished is None:
            engine.record_development_input_hold(job_dir.parent.parent, 24, "synthetic")
            return {"python_source": "import multiprocessing"}
        return {"python_source": source}

    monkeypatch.setattr(backend, "executor_turn", executor)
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
    if execution_finished is None:
        with pytest.raises(RuntimeError, match="WAIT_PROTOCOL:preregistration requires 24"):
            controller.run_single_cycle()
        assert not calls
        cycle = Path(controller.load_status()["cycle_path"])
        assert not (cycle / "STATIC_TEST.json").exists()
        assert not (cycle / "EXECUTOR_RESULT.json").exists()
        return
    with pytest.raises(KeyboardInterrupt):
        controller.run_single_cycle()
    if execution_finished:
        assert controller.run_single_cycle()["metrics"] == {"total": 5}
        assert calls == ["executor", "reviewer"]
    else:
        with pytest.raises(RuntimeError, match="UNKNOWN_OUTCOME:interrupted experiment attempt"):
            controller.run_single_cycle()
        assert calls == ["executor"]



def _legacy_attempt(slot, answer, *, complete=True, returncode=0):
    request = load_json(slot / "REQUEST.json")
    attempt = slot / "CODEX_CLI/attempt-01"
    attempt.mkdir(parents=True)
    prompt = (
        "Work only from the role packet below. Do not use tools, inspect files, run programs, or submit a slot. "
        "Supply the full role response object as JSON text in the response_json field. "
        "Follow this slot contract: " + json.dumps(request["output_schema"]) + "\n\n" + request["prompt"]
    )
    atomic_write_json(attempt / "transport_schema.json", worker.ENVELOPE)
    atomic_write_json(attempt / "DISPATCH.json", {"binding": {
        "slot_id": slot.name, "request_sha256": sha_file(slot / "REQUEST.json"),
        "intent_sha256": sha_file(slot / "INTENT.json"), "prompt_digest": digest(prompt),
    }})
    session = str(uuid4())
    thread = {"type": "thread.started", "thread_id": session}
    message = {"type": "item.completed", "item": {"type": "agent_message", "text": answer}}
    terminal = [{"type": "turn.completed", "usage": {"output_tokens": 12}}] if complete else []
    write_events(attempt / "events.jsonl", thread, {"type": "turn.started"}, message, *terminal)
    atomic_write_json(attempt / "PROCESS_EXIT.json", {"returncode": returncode})
    return attempt, session


def test_malformed_completed_response_requires_explicit_repair_and_resumes(tmp_path, monkeypatch):
    ledger, slot, status = pending_executor(tmp_path)
    source = r'{"summary":"synthetic","python_source":"buf = b' + "'" + r'\0' + "'" + '"}'
    attempt, session = _legacy_attempt(slot, json.dumps({"response_json": source}))
    original = {p: sha_file(p) for p in attempt.iterdir() if p.is_file()}

    def never_dispatch(*_args, **_kwargs):
        pytest.fail("original Codex request was dispatched again")

    monkeypatch.setattr(worker, "observe_quota", never_dispatch)
    monkeypatch.setattr(worker, "launch_turn", never_dispatch)
    for _ in range(2):
        with pytest.raises(worker.InvalidCodexResponse, match="CODEX_RESPONSE_INVALID:response_json"):
            worker.service_slot(tmp_path, status, "unused", [], retry=True)
    rejection = load_json(attempt / worker.RESPONSE_REJECTION)
    assert rejection["layer"] == "response_json"
    assert rejection["location"]["offset"] == source.index(r"\0")
    assert rejection["thread_id"] == session
    assert rejection["events_sha256"] == original[attempt / "events.jsonl"]
    assert not (slot / "FAILURE.json").exists()

    record_failure = RoleSlotLedger.record_failure

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(RoleSlotLedger, "record_failure", interrupt)
    with pytest.raises(KeyboardInterrupt):
        worker.service_slot(tmp_path, status, "unused", [], retry=False, authorize_response_repair=True)
    assert (attempt / worker.REPAIR_AUTHORIZATION).is_file()
    assert ledger.snapshot(slot)["head"]["seq"] == 1
    monkeypatch.setattr(RoleSlotLedger, "record_failure", record_failure)
    for _ in range(2):
        worker.service_slot(tmp_path, status, "unused", [], retry=True)
    assert ledger.snapshot(slot)["head"]["seq"] == 2
    failure = load_json(slot / "FAILURE.json")
    assert worker.RESPONSE_INVALID == failure["category"]
    assert failure["details"]["original_thread_id"] == session
    assert not (slot / "RESULT_CAPSULE.json").exists()
    assert not (attempt.parent / "attempt-02").exists()
    assert all(sha_file(path) == value for path, value in original.items())


@pytest.mark.parametrize("corruption", ["missing_terminal", "truncated_event"])
def test_incomplete_or_corrupt_event_stream_never_authorizes_repair(tmp_path, monkeypatch, corruption):
    ledger, slot, status = pending_executor(tmp_path)
    attempt, _ = _legacy_attempt(slot, "bad", complete=False)
    if corruption == "truncated_event":
        with (attempt / "events.jsonl").open("a", encoding="utf-8") as out:
            out.write('{"type":"turn.compl')
    monkeypatch.setattr(worker, "launch_turn", lambda *_: pytest.fail("unexpected dispatch"))
    for authorize in (False, True):
        with pytest.raises(RuntimeError, match="UNKNOWN_OUTCOME"):
            worker.service_slot(tmp_path, status, "unused", [], retry=True, authorize_response_repair=authorize)
    assert ledger.snapshot(slot)["head"]["seq"] == 1
    assert load_json(attempt / "OUTCOME_OBSERVATION.json")["category"] == "UNKNOWN_OUTCOME"
    assert not (attempt / worker.REPAIR_AUTHORIZATION).exists()
    assert not (attempt.parent / "attempt-02").exists()


@pytest.mark.parametrize("answer,layer", [
    (r'{"summary":"fixture","python_source":"a\0"}', "transport"),
    ('{"summary":"fixture","summary":"other","python_source":"pass"}', "transport"),
    ('{"summary":42,"python_source":"pass"}', "role_payload"),
])
def test_direct_transport_validates_json_types_and_values(answer, layer):
    with pytest.raises(worker.InvalidCodexResponse, match=f"CODEX_RESPONSE_INVALID:{layer}"):
        worker._decode_response(answer, worker.EXECUTOR_SCHEMA)


def test_direct_executor_schema_preserves_python_escapes_on_the_same_slot(tmp_path, monkeypatch):
    ledger, slot, status = pending_executor(tmp_path)
    payload = {"summary": "synthetic", "python_source": r"pad = b'\0'; msg = 'line\nnext'"}
    calls = []
    session = str(uuid4())

    def launch(_cli, attempt, _timeout, _stop):
        assert load_json(attempt / "transport_schema.json") == worker.EXECUTOR_SCHEMA
        calls.append(attempt)
        write_events(attempt / "events.jsonl", {"type": "thread.started", "thread_id": session},
                     {"type": "turn.started"},
                     {"type": "item.completed", "item": {"type": "agent_message", "text": json.dumps(payload)}},
                     {"type": "turn.completed", "usage": {"output_tokens": 12}})

    monkeypatch.setattr(worker, "launch_turn", launch)
    monkeypatch.setattr(worker, "observe_quota", lambda *_: {})
    argv = ["--mode", "codex-slots", "--research-root", str(tmp_path)]
    for _ in range(2):
        worker.service_slot(tmp_path, status, __file__, argv, retry=False)
    cap = ledger.load_verified_result(slot)
    assert len(calls) == 1 and cap["response"] == payload and cap["subagent_conversation_id"] == session


def test_issued_seed_mismatch_is_preserved_and_blocks_before_execution(tmp_path):
    atomic_write_json(tmp_path / "PROPOSAL.json", {"data_split": "24 seeds preregistered"})
    atomic_write_json(tmp_path / "INPUT.json", {"dev_seeds": [11, 22, 33]})
    hashes = {name: sha_file(tmp_path / name) for name in ("INPUT.json", "PROPOSAL.json")}
    engine.record_development_input_hold(tmp_path, 24, "fixture")
    with pytest.raises(RuntimeError, match="WAIT_PROTOCOL:preregistration requires 24"):
        engine.check_development_input_hold(tmp_path, tmp_path / "INPUT.json")
    assert all(sha_file(tmp_path / name) == expected for name, expected in hashes.items())
    atomic_write_json(tmp_path / "INPUT.json", {"dev_seeds": list(range(24))})
    with pytest.raises(RuntimeError, match="INTEGRITY_FAILURE:development input hold binding"):
        engine.check_development_input_hold(tmp_path, tmp_path / "INPUT.json")



def test_authorized_repair_uses_a_distinct_bound_role_slot(tmp_path):
    backend = CodexSlotBackend(tmp_path)
    job_dir = tmp_path / "experiments/ag-fixture/roles/executor"
    port = engine.get_diagnostic_port("v101_event_summary_v1")
    proposal = {"hypothesis_id": "H-FIXTURE"}

    with pytest.raises(engine.AwaitingAgentTurn) as pending:
        backend.executor_turn(job_dir, proposal, port)
    slot = pending.value.slot_dir
    raw = r'{"summary":"fixture","python_source":"pad = b' + "'" + r'\0' + "'" + '"}'
    attempt, session = _legacy_attempt(slot, json.dumps({"response_json": raw}))
    status = {"pending_slot": {
        "slot_id": slot.name, "slot_dir": str(slot), "role": "executor", "cycle_id": "ag-fixture",
    }}
    worker.service_slot(tmp_path, status, "unused", [], retry=False, authorize_response_repair=True)
    with pytest.raises(engine.AwaitingAgentTurn) as replacement:
        backend.executor_turn(job_dir, proposal, port)
    new_slot = replacement.value.slot_dir
    new = load_json(new_slot / "REQUEST.json")
    assert new_slot != slot
    assert new["source"] == load_json(slot / "REQUEST.json")["source"]
    assert new["response_repair_of"]["original_thread_id"] == session
    assert new["response_repair_of"]["rejection_sha256"] == sha_file(attempt / worker.RESPONSE_REJECTION)
    assert load_json(new_slot / "job.json")["attempt"] == 2
    assert not (slot / "CODEX_CLI/attempt-02").exists()
