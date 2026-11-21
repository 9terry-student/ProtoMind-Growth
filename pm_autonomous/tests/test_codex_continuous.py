from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
import sys
import time
from uuid import uuid4

import pytest

from pm_autonomous import codex_orchestrator as worker, core, engine, supervisor
from pm_autonomous.adapters import CpuObservation, get_platform_adapter
from pm_autonomous.core import Ledger, ResearchMemoryManager, atomic_write_json, load_json, sha_file
from pm_autonomous.quota import reset_plan
from pm_autonomous.slots import RoleSlotLedger
from pm_autonomous.succession import DEV_SCOPE, EVENT
from pm_autonomous.tests.test_codex_orchestrator import pending_executor, write_events
from pm_autonomous.tests.test_p18_theory_creation import (
    _FormalAndHybridMockBackend, _full_critic_payload, _p18_proposal,
)


def _git(cwd, *args):
    return subprocess.check_output(["git", "-C", str(cwd), *args], text=True).strip()


def _workspace(tmp_path, monkeypatch):
    default = supervisor.default_runtime_paths()
    repo = tmp_path / "repo"
    remote = tmp_path / "remote"
    repo.mkdir()
    remote.mkdir()
    _git(remote, "init", "--bare")
    _git(repo, "init", "-b", default.agent_branch)
    _git(repo, "config", "user.name", "Synthetic validation")
    _git(repo, "config", "user.email", "fixture@example.invalid")
    _git(repo, "commit", "--allow-empty", "-m", "Synthetic root")
    _git(repo, "remote", "add", "origin", str(remote))
    paths = replace(default, research_root=tmp_path / "research", repo_root=repo,
                    broker_root=tmp_path / "broker", workspaces_root=tmp_path / "workspaces")
    monkeypatch.setattr(supervisor, "default_runtime_paths", lambda: replace(default, repo_root=repo))
    adapter = get_platform_adapter()
    monkeypatch.setattr(adapter, "observe_cpu", lambda: CpuObservation(True, 10.0, 8_000_000, "synthetic"))
    monkeypatch.setattr(supervisor, "get_platform_adapter", lambda: adapter)
    engine.bootstrap_workspace(paths)
    db = Ledger(paths.research_root / "registry/events.sqlite")
    db.export_jsonl(paths.research_root / "registry/events_snapshot.jsonl")
    db.close()
    args = ["--mode", "codex-slots", "--continuous-codex", "--research-root", str(paths.research_root),
            "--no-auto-sync-drive", "--no-auto-git-backup"]
    return paths, args


def _held(paths):
    root = paths.research_root
    _, slot, status = pending_executor(root)
    cycle = root / "experiments/ag-fixture"
    proposal = _p18_proposal(paths.baseline_commit, hypothesis_id="H-HELD")
    atomic_write_json(cycle / "PROPOSAL.json", proposal)
    prereg = root / "hypotheses/preregistrations/H-RESERVED.json"
    atomic_write_json(prereg, {
        "authority_id": core.CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
        "hypothesis_id": "H-RESERVED", "parent_hypothesis_id": "H-HELD", "parent_cycle_id": cycle.name,
        "execution_authorized_by_this_record": False, "new_seed_values_allocated": False,
    })
    atomic_write_json(cycle / "SCIENTIFIC_HOLD.json", {
        "schema": "pm_scientific_hold_v1", "cycle_id": cycle.name, "slot_id": slot.name,
        "reason": "Old design does not distinguish the competing causes.",
        "proposal_sha256": sha_file(cycle / "PROPOSAL.json"),
        "independent_director_session_id": str(uuid4()),
        "successor_preregistration": prereg.relative_to(root).as_posix(),
        "successor_preregistration_sha256": sha_file(prereg),
    })
    atomic_write_json(root / "state/STATUS.json", {
        **status, "agent_id": paths.agent_id, "cycle_path": str(cycle), "completed_cycles": 0,
    })
    initial = {p: sha_file(p) for area in (slot, cycle) for p in area.rglob("*") if p.is_file()}
    return cycle, slot, prereg, initial


def _exhaustion(clock):
    receipt = {
        "source": "codex_app_server:account/rateLimits/read",
        "observed_at": datetime.fromtimestamp(clock, timezone.utc).isoformat(),
        "limits": {"ordinaryUsageAllowed": False, "rateLimits": {
            "limitId": "codex", "spendControlReached": False,
            "primary": {"usedPercent": 100, "resetsAt": clock + 5},
            "secondary": {"usedPercent": 100, "resetsAt": clock + 9},
        }},
    }
    return worker.CodexQuotaExhausted(reset_plan(receipt, now=clock), receipt)


def test_continuous_three_cycles_succession_quota_and_crash_recovery(tmp_path, monkeypatch):
    paths, args = _workspace(tmp_path, monkeypatch)
    root = paths.research_root
    held, old_slot, _, initial = _held(paths)
    drive_root = tmp_path / "local-drive"
    drive_root.mkdir()
    monkeypatch.setenv("PM_DRIVE_RESEARCH_ROOT", str(drive_root))
    assert supervisor.main([*args, "--successor-of", held.name]) == 0
    successor = Path(load_json(root / "state/STATUS.json")["cycle_path"])
    assert successor != held
    assert not (successor / "INPUT.json").exists()
    assert RoleSlotLedger(root).snapshot(old_slot)["head"]["seq"] == 1

    proposals = {}
    calls = []
    probes = []
    cpu_runs = []
    clock = 2_000_000_000
    fail_wait = True
    lost_controller = True
    rejected_directors = 0
    memory_interrupted = True
    original = core.atomic_write_json
    run_research = engine.run_research_source

    def track_cpu(*args, **kwargs):
        cpu_runs.append(kwargs["work_dir"])
        return run_research(*args, **kwargs)

    def sleep(seconds):
        nonlocal clock, fail_wait
        if fail_wait:
            fail_wait = False
            raise KeyboardInterrupt("terminated during reset wait")
        clock += seconds

    def observe(_cli, sandbox, stop):
        assert stop == root / 'state/STOP_REQUEST.json'
        probes.append((sandbox, clock))
        if len(probes) == 2:
            raise _exhaustion(clock)
        return {"included_only": True}

    def launch(_cli, attempt, _timeout, _stop):
        nonlocal lost_controller, rejected_directors
        slot = attempt.parent.parent
        job = load_json(slot / "job.json")
        role, cid = job["role"], job["cycle_id"]
        calls.append((slot.name, role, attempt.name))
        common = [{"type": "thread.started", "thread_id": str(uuid4())}, {"type": "turn.started"}]
        if len(calls) == 1:
            write_events(attempt / "events.jsonl", *common,
                         {"type": "turn.failed", "error": {"message": "usage limit reached"}})
            atomic_write_json(attempt / "PROCESS_EXIT.json", {"returncode": 1, "job_exit": {"active_processes": 0}})
            return
        if role == "director":
            index = len(proposals) + 1
            previous = "H-HELD" if index == 1 else f"H-DEV-{index - 1}"
            request = load_json(slot / "REQUEST.json")
            assert request["source"]["parent_hypothesis_id"] == previous
            if index == 2:
                assert "FALSIFIED" in request["prompt"]
            payload = _p18_proposal(
                paths.baseline_commit, hypothesis_id=f"H-DEV-{index}", parent_hypothesis_id=previous,
                execution_scope=DEV_SCOPE, question=f"Does control {index} refute the modular hypothesis?",
                implementation=f"synthetic_probe_{index}", budget_ceiling={"preregistered_budget_seconds": 150},
            )
            if rejected_directors == 0:
                rejected_directors += 1
                payload["prior_knowledge_inventory"]["initial_parameters_and_pretraining"] = {"wrong_type": True}
            elif rejected_directors == 1:
                rejected_directors += 1
                assert "PreviousAttemptFailure=" in request["prompt"]
                assert "p18_incomplete_prior_knowledge_inventory" in request["prompt"]
                payload["gradient_ownership_contract"]["trainable_modules"] = []
            else:
                if index == 1:
                    assert "PreviousAttemptFailure=" in request["prompt"]
                    assert "gradient_ownership_empty_trainable_modules" in request["prompt"]
                proposals[cid] = payload
        else:
            payload = proposals[cid]
            fake = _FormalAndHybridMockBackend(payload)
            if role == "executor":
                payload = fake.executor_turn(None, payload, None)
                if cid == successor.name:
                    payload["python_source"] = payload["python_source"].replace("sound = all", "sound = not all")
            elif role == "reviewer":
                payload = fake.reviewer_turn(None, payload, None, None)
                if cid == successor.name:
                    payload["python_source"] = payload["python_source"].replace(
                        '"axiom_soundness": 1.0, "eligible_success_rate": 1.0',
                        '"axiom_soundness": 0.0, "eligible_success_rate": 0.0',
                    )
            else:
                assessment, outcome = ("FALSIFIED", "HYPOTHESIS_FALSIFICATION_OR_BOTTLENECK_ISOLATION") if cid == successor.name else (
                    "CONFIRMED", "NEW_CORE_AUTONOMOUS_DISCOVERY_CAPABILITY",
                )
                payload = _full_critic_payload(payload, assessment=assessment, cycle_outcome_classification=outcome)
                if assessment == "FALSIFIED":
                    payload.update(interpretation="Preregistered metric missed the locked threshold.",
                                   discovery_tier="NONE_OR_PRECURSOR", falsification_result="threshold missed")
        if role in {"executor", "reviewer"}:
            effects = [0.0 if cid == successor.name else 1.0] * 8
            payload["python_source"] = payload["python_source"].replace(
                "print(json.dumps(out))", f"out['metrics']['paired_effects'] = {effects!r}\nprint(json.dumps(out))"
            )
        write_events(
            attempt / "events.jsonl", *common,
            {"type": "item.completed", "item": {
                "type": "agent_message", "text": json.dumps(payload if role == "executor" else {"response_json": json.dumps(payload)}),
            }},
            {"type": "turn.completed", "usage": {"output_tokens": 1}},
        )
        if lost_controller:
            lost_controller = False
            raise KeyboardInterrupt("terminated with a complete role event stream")

    def write(path, value):
        nonlocal memory_interrupted
        if memory_interrupted and path == root / "memory/LATEST.json" and value["revisions"] == 1:
            memory_interrupted = False
            raise KeyboardInterrupt("terminated between immutable revision and latest pointer")
        original(path, value)

    monkeypatch.setattr(worker, "time", SimpleNamespace(time=lambda: clock, sleep=sleep))
    monkeypatch.setattr(worker, "observe_quota", observe)
    monkeypatch.setattr(worker, "launch_turn", launch)
    monkeypatch.setattr(core, "atomic_write_json", write)
    monkeypatch.setattr(engine, "run_research_source", track_cpu)

    def run():
        return worker.drive(root, __file__, args, max_cycles=3, max_turns=None, retry=False,
                            continuous=True, runtime_paths=paths, sync_drive=True, sync_git=True, poll_seconds=1)

    with pytest.raises(KeyboardInterrupt, match="during reset"):
        run()
    wait_status = load_json(root / "state/CODEX_DRIVER_STATUS.json")
    assert wait_status["status"] == "WAIT_RESET"
    assert len(calls) == 1 and len(probes) == 2
    assert wait_status["auto_resume"]["not_before_unix"] == clock + 10
    with pytest.raises(KeyboardInterrupt, match="complete role event"):
        run()
    assert len(calls) == 2 and probes[-1][1] == wait_status["auto_resume"]["not_before_unix"]
    with pytest.raises(KeyboardInterrupt, match="immutable revision"):
        run()
    assert run()["status"] == "COMPLETE"
    assert len(calls) == 15 and len({slot_id for slot_id, _, _ in calls}) == 14
    assert len(probes) == 16
    rejected = root / "slots" / calls[1][0]
    assert load_json(rejected / "FAILURE.json")["category"] == worker.DIRECTOR_REJECTION
    assert (rejected / "CODEX_CLI/attempt-02/REJECTED_RESPONSE.json").is_file()
    assert len({call[0] for call in calls[1:4]}) == 3
    assert load_json(root / "slots" / calls[2][0] / "FAILURE.json")["category"] == worker.DIRECTOR_REJECTION
    assert all(sha_file(path) == sha for path, sha in initial.items())
    assert not (old_slot / "CODEX_CLI").exists()
    assert ResearchMemoryManager(root).verify_lineage() == 3
    memory = ResearchMemoryManager(root).load()
    assert [entry["hypothesis_id"] for entry in memory["falsified"]] == ["H-DEV-1"]

    sqlite = Ledger(root / "registry/events.sqlite")
    try:
        assert len(sqlite.records(EVENT)) == 1
        completed = sqlite.records("CYCLE_COMPLETED")
        assert [rec["hypothesis_id"] for rec in completed] == ["H-DEV-1", "H-DEV-2", "H-DEV-3"]
        assert len(sqlite.records("MEMORY_REVISION")) == 3
        assert len(cpu_runs) == len(set(cpu_runs)) == 6
        assert completed[0]["metrics"]["eligible_success_rate"] == 0
        assert json.loads((root / "registry/events_snapshot.jsonl").read_text().splitlines()[-1])["hash"] == sqlite.verify()
    finally:
        sqlite.close()
    receipts = sorted((root / "state/backup-receipts").glob("*.json"))
    assert len(receipts) == 4
    assert all(load_json(p)["git"]["pushed"] and load_json(p)["drive"]["files"] > 0 for p in receipts)
    assert _git(paths.repo_root, "rev-parse", "HEAD") == _git(tmp_path / "remote", "rev-parse", f"refs/heads/{paths.agent_branch}")
    for name in ("LATEST.json", "MEMORY_PROVENANCE.json", "revision-000003.json"):
        assert sha_file(root / "memory" / name) == sha_file(drive_root / "AntigravityContinuous/memory" / name)


def test_process_kill_preserves_pending_quota_wait(tmp_path):
    root = tmp_path / "research"
    _, slot, _ = pending_executor(root)
    ledger = Ledger(root / "registry/events.sqlite")
    ledger.close()
    clock = tmp_path / "clock.txt"
    clock.write_text("2000000000")
    code = """
import json, sys, time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
from pm_autonomous.codex_orchestrator import drive
from pm_autonomous import codex_orchestrator as worker
from pm_autonomous.core import atomic_write_json
from pm_autonomous.tests.test_codex_continuous import _exhaustion, write_events

root = Path(sys.argv[1])
clock = Path(sys.argv[2])
slot = Path(sys.argv[3])
def now():
    return int(clock.read_text())

def probe(*args):
    with (root / 'probes.log').open('a') as out:
        out.write(str(now()) + chr(10))
    if now() == 2_000_000_000:
        raise _exhaustion(now())
    return {'included_only': True}

def launch(cli, attempt, timeout, stop):
    write_events(attempt / 'events.jsonl',
                 {'type': 'thread.started', 'thread_id': str(uuid4())},
                 {'type': 'turn.started'},
                 {'type': 'item.completed', 'item': {
                     'type': 'agent_message', 'text': json.dumps({
                         'summary': 'synthetic', 'python_source': 'pass',
                     }),
                 }},
                 {'type': 'turn.completed', 'usage': {'output_tokens': 1}})

def finish(args):
    if '--submit-slot' in args:
        return submit(args)
    atomic_write_json(root / 'state/DAEMON_STATUS.json', {'status': 'STOPPED'})

submit = worker.supervisor
worker.time = SimpleNamespace(time=now, sleep=lambda _: time.sleep(0.05))
worker.observe_quota = probe
worker.launch_turn = launch
worker.supervisor = finish
drive(root, str(clock), ['--mode', 'codex-slots', '--research-root', str(root)],
      max_cycles=1, max_turns=1, retry=False, wait_for_quota_reset=True)
"""
    command = [sys.executable, "-B", "-c", code, str(root), str(clock), str(slot)]

    def wait_for_driver(pid):
        deadline = time.monotonic() + 20
        state = root / "state/CODEX_DRIVER_STATUS.json"
        while time.monotonic() < deadline:
            data = load_json(state) if state.exists() else {}
            if data.get("pid") == pid and data.get("status") == "WAIT_RESET":
                return data["auto_resume"]
            time.sleep(0.05)
        pytest.fail("worker did not report persisted quota wait")

    with subprocess.Popen(command) as first:
        try:
            plan = wait_for_driver(first.pid)
            assert not (slot / "CODEX_CLI/attempt-01/DISPATCH.json").exists()
        finally:
            first.kill()
            first.wait(timeout=10)

    with subprocess.Popen(command) as second:
        try:
            assert wait_for_driver(second.pid) == plan
            assert (root / "probes.log").read_text().splitlines() == ["2000000000"]
            next_clock = clock.with_suffix(".new")
            next_clock.write_text(str(plan["not_before_unix"]))
            next_clock.replace(clock)
            assert second.wait(timeout=20) == 0
        finally:
            if second.poll() is None:
                second.kill()
                second.wait(timeout=10)
    assert (root / "probes.log").read_text().splitlines() == ["2000000000", str(plan["not_before_unix"])]
    assert RoleSlotLedger(root).snapshot(slot)["head"]["seq"] == 2


def test_succession_fails_closed_on_preregistration_or_execution_drift(tmp_path, monkeypatch):
    paths, args = _workspace(tmp_path, monkeypatch)
    held, slot, prereg, _ = _held(paths)
    original = load_json(prereg)
    atomic_write_json(prereg, {**original, "execution_authorized_by_this_record": True})
    with pytest.raises(RuntimeError, match="preregistration hash"):
        supervisor.main([*args, "--successor-of", held.name])
    atomic_write_json(prereg, original)
    atomic_write_json(slot / "CODEX_CLI/attempt-01/DISPATCH.json", {"unknown": True})
    with pytest.raises(RuntimeError, match="UNKNOWN_OUTCOME"):
        supervisor.main([*args, "--successor-of", held.name])
    assert Path(load_json(paths.research_root / "state/STATUS.json")["cycle_path"]) == held
