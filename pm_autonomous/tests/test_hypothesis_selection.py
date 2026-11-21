"""Fault injection for the existing Director continuation on Windows."""

from contextlib import ExitStack, closing
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from pm_autonomous import hypothesis_selection as h
from pm_autonomous.bounded_windows_worker import Limits, run_job
from pm_autonomous.broker import ResourceBroker
from pm_autonomous.core import Ledger, atomic_write_json, load_json
from pm_autonomous.hypothesis_custody import CombinedStop, Custody
from pm_autonomous.supervisor import default_runtime_paths

pytestmark = pytest.mark.skipif(os.name != "nt", reason="production Windows custody and Job Objects")


def candidate(label, op=h.ANALYSIS, *, priority=3, refs=None, challenge=0, contrast=0):
    return {
        "mechanism": label, "novelty_basis": "Test a different falsifier.",
        "scientific_design": {key: values[challenge if key == "challenge" else contrast if key == "contrast" else 0]
                              for key, values in h.SCIENCE.items()},
        "plan": {
            **{key: f"{label}: {key}" for key in h.PLAN - {"lineage", "resource_ceiling", "requested_permission"}},
            "lineage": refs or ["memory:fixture"], "requested_permission": op,
            "resource_ceiling": {"cpu_seconds": int(op in {h.REUSE, h.FORECAST}), "paid": False},
        },
        "design": {key: f"Design {key}" for key in h.DESIGN},
        "scores": {"information_gain": priority, "verification": 3, "novelty": 2, "cost": 0},
        "formal_protocol": {key: f"Draft {key}" for key in h.FORMAL} if op == h.CONFIRMATORY else None,
    }


@pytest.fixture
def selection(tmp_path, monkeypatch):
    base = tmp_path / "isolated"
    root, broker, work = (base / sub for sub in ("research", "broker", "development"))
    official_stop = tmp_path / "official/state/STOP_REQUEST.json"
    copied_stop = root / "state/STOP_REQUEST.json"
    for stop in (official_stop, copied_stop):
        stop.parent.mkdir(parents=True)
        stop.with_name("operator-stop.lock").write_bytes(b"0")
    for path in (broker, work):
        path.mkdir()
    monkeypatch.setattr(h, "operator_stop", lambda: official_stop)
    paths = replace(default_runtime_paths(), research_root=root, broker_root=broker)
    frontier = {"held_failure_hash": "b" * 64, "held_checkpoint_sha256": "c" * 64}
    monkeypatch.setattr(h, "checked_json", _mock_archive(h.checked_json))
    monkeypatch.setattr(h, "memory_packet", lambda *_: {"entries": {"memory:fixture": "stored evidence"}, "revision": 23})

    def run():
        with h.trial_runtime(paths, work, root) as (custody, stop):
            return h.advance_selection(paths, work, frontier, stop, "codex", lambda *_: None,
                                       development={"status": "NO_ELIGIBLE_DEVELOPMENT"}, custody=custody)

    return SimpleNamespace(run=run, paths=paths, copy_stop=copied_stop, official_stop=official_stop, work=work,
                           phases=work / "program/hypothesis-selection", memory=root / "memory/continuous-hypotheses")


def _mock_archive(read):
    fixed = {
        h.AUDIT_SHA: {"binding": {"sources": {}}},
        h.AUDIT_BINDING_SHA: {"git_head": h.PHASE4, "code_audit_verdict": "REJECT", "sources": {}},
        h.ANALYSIS_SHA: {"formal_independent_pairs": 0, "mechanism_action_differences": {"FORECAST": 0}},
    }
    return lambda custody, path, checksum=None: fixed[checksum] if checksum in fixed else read(custody, path, checksum)


def scripted_roles(monkeypatch, director_batches, reviewer_decisions):
    calls, cache = [], {}
    directors, reviewers = iter(director_batches), iter(reviewer_decisions)

    def turn(_cli, point, role, prompt, _schema, stop, _custody, *, verify_only=False):
        if verify_only:
            saved = cache[point]
            assert saved[0] == prompt
            return saved[1]
        if point in cache:
            return cache[point][1]
        stop.check()
        calls.append((role, prompt))
        if role == "research director":
            batch = next(directors)
            answer = {"candidates": batch, "no_new_information": None if batch else "All supported contrasts assessed."}
        else:
            decision = next(reviewers)
            answer = {"decision": decision, "failure_codes": ["INVALID_DESIGN"] if decision == "REJECT" else [],
                      "findings": "The comparator was sampled after its outcome." if decision == "REJECT"
                                  else "The existing results leave the planned endpoint unresolved.",
                      "next_question": "Can a pre-outcome comparator discriminate this?", "counts": None}
        receipt = {"thread_id": f"thread-{len(calls)}", "answer": answer}
        cache[point] = (prompt, receipt)
        return receipt

    monkeypatch.setattr(h, "turn", turn)
    return calls


def test_failure_feedback_keeps_original_alternatives_and_reuses_receipts(selection, monkeypatch):
    calls = scripted_roles(monkeypatch, [
        [candidate("original", priority=4), candidate("alternative", challenge=1)],
        [candidate("new falsifier", priority=4, challenge=2), candidate("paraphrased original")],
        [],
    ], ["REJECT", "PASS", "PASS"])
    assert selection.run()["status"] == "HYPOTHESIS_EVALUATION"
    original = selection.run()
    assert original["verdict"] == "REJECT"
    assert selection.run()["status"] == "HYPOTHESIS_EVALUATION"
    revised = selection.run()
    assert revised["followed_review_failure"]
    assert "sampled after its outcome" in [prompt for role, prompt in calls if role == "research director"][1]
    assert selection.run()["status"] == "HYPOTHESIS_EVALUATION"
    assert selection.run()["question"].startswith("alternative")
    assert selection.run()["status"] == "NO_NEW_INFORMATION"
    assert selection.run()["reused"] is True
    assert [role for role, _ in calls].count("research director") == 3


def test_authority_checks_roles_and_supported_operations(selection, monkeypatch):
    refs = ["phase4-audit:3"]
    ordinary = candidate("published evidence", h.EXISTING_RESULTS, challenge=4)
    archived = candidate("new archive plan", h.REUSE, priority=4, refs=refs, challenge=1)
    forecast = candidate("forecast", h.FORECAST, priority=4, refs=refs, challenge=2)
    official = candidate("official", h.FORMAL_EXECUTION, priority=4, challenge=3)
    rows, selected = h.choose([archived, forecast, official, ordinary], set(), set())
    assert [row["eligibility"] for row in rows] == [
        "ARCHIVE_EXECUTION_AUTHORITY_REQUIRED", "UNSUPPORTED_OPERATION", "UNSUPPORTED_OPERATION", "ANALYSIS_ONLY",
    ]
    assert selected["requested_operation"] == h.EXISTING_RESULTS
    monkeypatch.setattr(h, "archive_rows", lambda *_: pytest.fail("unauthorized archive read"))
    monkeypatch.setattr(h, "trial_broker", lambda *_: pytest.fail("unauthorized acquisition"))
    archived["plan"]["lineage"] = ["memory:fixture"]
    scripted_roles(monkeypatch, [[archived, ordinary]], ["PASS"])
    assert selection.run()["eligibility"] == "ANALYSIS_ONLY"
    assert selection.run()["measured_operation"] is None


def test_semantic_and_measurement_identities_are_independent():
    first = candidate("baseline question", h.REUSE, refs=["phase4-audit:3"])
    paraphrase = candidate("different prose and score", h.REUSE, refs=["phase4-audit:3"])
    followup = candidate("new falsifier", h.REUSE, refs=["phase4-audit:3"], challenge=2)
    unrelated = candidate("independent question", contrast=2)
    assert h.scientific_identities(first) == h.scientific_identities(paraphrase)
    assert h.scientific_identities(first)[0] == h.scientific_identities(followup)[0]
    assert h.candidate_identity(first) != h.candidate_identity(followup)
    assert h.scientific_identities(first)[0] != h.scientific_identities(unrelated)[0]
    rows, _ = h.choose([paraphrase, followup], {h.candidate_identity(first)}, {h.measurement_identity(h.REUSE)})
    assert [row["eligibility"] for row in rows] == ["DUPLICATE", "ANALYSIS_OF_EXISTING_MEASUREMENT"]


@pytest.mark.parametrize("source", ["copy_stop", "official_stop"])
def test_stop_after_selection_blocks_review(selection, monkeypatch, source):
    calls = scripted_roles(monkeypatch, [[candidate("first"), candidate("second", challenge=1)]], [])
    assert selection.run()["status"] == "HYPOTHESIS_EVALUATION"
    atomic_write_json(getattr(selection, source), {"reason": "injected after selection"})
    with pytest.raises(RuntimeError, match="STOPPED"):
        selection.run()
    assert len(calls) == 1 and not selection.memory.exists()


def test_stop_immediately_before_result_and_resume_checks_every_stage(selection, monkeypatch):
    scripted_roles(monkeypatch, [[candidate("first"), candidate("second", challenge=1)]], ["PASS"])
    first = selection.run()
    original = h.frozen_write

    def injection(custody, path, body):
        if path.name == "OUTCOME.json":
            original(custody, path, body)
            atomic_write_json(selection.official_stop, {"reason": "after outcome before memory"})
        else:
            original(custody, path, body)

    monkeypatch.setattr(h, "frozen_write", injection)
    with pytest.raises(RuntimeError, match="STOPPED"):
        selection.run()
    assert not selection.memory.exists()
    selection.official_stop.unlink()
    ev = selection.phases / first["session"] / "REVIEWER.json"
    atomic_write_json(ev, {**load_json(ev), "verdict": "REJECT"})
    with pytest.raises(RuntimeError, match="stage receipt drift"):
        selection.run()


def test_stop_lock_serializes_both_cooperative_sources(selection):
    root = selection.paths.research_root
    with h.trial_runtime(selection.paths, selection.work, root) as (_, stop):
        for path in (selection.copy_stop, selection.official_stop):
            attempted, written = threading.Event(), threading.Event()

            def request():
                attempted.set()
                lock = path.with_name("operator-stop.lock")
                while True:
                    try:
                        with h.get_platform_adapter().host_lock(lock):
                            atomic_write_json(path, {"test": True})
                            written.set()
                            return
                    except RuntimeError as exc:
                        assert str(exc) == "ALREADY_RUNNING"
                        time.sleep(.01)

            with stop.boundary():
                writer = threading.Thread(target=request)
                writer.start()
                assert attempted.wait(.5)
                assert not written.wait(.06)
            assert written.wait(1)
            writer.join()
            with pytest.raises(RuntimeError, match="STOPPED"):
                with stop.boundary():
                    pytest.fail("STOP overtaken")
            path.unlink()


@pytest.mark.parametrize("leaf", ["events.sqlite", "events.sqlite-wal", "events.sqlite-shm",
                                  "events.sqlite-journal", "selection.lock", "INTENT.json"])
def test_file_aliases_are_rejected_on_open(tmp_path, leaf):
    outside = tmp_path / "official"
    outside.write_bytes(b"protected")
    point = tmp_path / "copy"
    point.mkdir()
    alias = point / leaf
    os.link(outside, alias)
    with ExitStack() as stack:
        custody = Custody(stack)
        with pytest.raises(RuntimeError, match="unsafe custody"):
            if "sqlite" in leaf:
                with custody.database(point / "events.sqlite"):
                    pytest.fail("broker or development database alias opened")
            else:
                with custody.file(alias):
                    pytest.fail("aliased receipt or lock opened")
    assert outside.read_bytes() == b"protected"


def test_junction_and_path_replacement(tmp_path):
    protected = tmp_path / "protected"
    protected.mkdir()
    junction = tmp_path / "junction"
    subprocess.run(["cmd.exe", "/c", "mklink", "/J", str(junction), str(protected)], check=True, capture_output=True,
                   creationflags=subprocess.CREATE_NO_WINDOW)
    with ExitStack() as stack:
        custody = Custody(stack)
        with pytest.raises(RuntimeError, match="unsafe custody"):
            custody.directory(junction)
        custody.directory(protected)
        with pytest.raises(PermissionError):
            protected.rename(tmp_path / "moved")
        target = protected / "receipt.json"
        target.write_bytes(b"original")
        replacement = tmp_path / "replacement"
        replacement.write_bytes(b"tampered")
        with custody.file(target):
            with pytest.raises(PermissionError):
                os.replace(replacement, target)
            assert target.read_bytes() == b"original"


def test_driver_cannot_open_unbound_research_root(selection):
    with pytest.raises(ValueError, match="same disjoint"):
        h.drive_held_selection(selection.official_stop.parent.parent, selection.paths, selection.work, "codex")


@pytest.mark.parametrize(("expected", "script"), [
    ("CPU_LIMIT", "while True: pass"),
    ("WALL_LIMIT", "import time; time.sleep(30)"),
    ("WALL_LIMIT", "import socket; s=socket.socket(); s.bind(('127.0.0.1',0)); s.listen(); s.accept()"),
    ("MEMORY_LIMIT", "import time; data=bytearray(140_000_000); time.sleep(30)"),
])
def test_job_limits_terminate_running_process_tree(selection, expected, script):
    with h.trial_runtime(selection.paths, selection.work, selection.paths.research_root) as (_, stop):
        limits = Limits(.4, 1.5, 64 * 1024 * 1024)
        result = run_job([sys.executable, "-c", script], selection.work, limits, stop, stop.boundary)
    assert result["reason"] == expected and result["returncode"] != 0
    assert result["wall_seconds"] <= limits.wall_seconds + .3
    assert result["cpu_seconds"] <= limits.cpu_seconds


def test_child_cpu_counts_and_stop_kills_blocked_io(selection):
    with h.trial_runtime(selection.paths, selection.work, selection.paths.research_root) as (_, stop):
        script = "import subprocess,sys; subprocess.run([sys.executable,'-c','while True: pass'])"
        result = run_job([sys.executable, "-c", script], selection.work, Limits(.5, 2, 64 * 1024 * 1024),
                         stop, stop.boundary)
        assert result["reason"] == "CPU_LIMIT" and result["processes"] > 2 and .2 < result["cpu_seconds"] <= .5
        start_marker = selection.work / "blocked"
        script = ("from pathlib import Path; import socket; s=socket.socket(); "
                  f"s.bind(('127.0.0.1',0)); s.listen(); Path({str(start_marker)!r}).touch(); s.accept()")

        def trigger():
            deadline = time.monotonic() + 2
            while not start_marker.exists() and time.monotonic() < deadline:
                time.sleep(.01)
            atomic_write_json(selection.official_stop, {"reason": "I/O STOP"})

        writer = threading.Thread(target=trigger)
        writer.start()
        result = run_job([sys.executable, "-c", script], selection.work, Limits(.5, 3, 64 * 1024 * 1024),
                         stop, stop.boundary)
        writer.join()
        assert start_marker.exists() and result["reason"] == "STOPPED" and result["wall_seconds"] < 2


def test_crash_without_tree_exit_keeps_reservation_and_remains_unknown_on_stop(selection, monkeypatch):
    with h.trial_runtime(selection.paths, selection.work, selection.paths.research_root) as (custody, stop):
        point = selection.work / "point"
        db = point / "events.sqlite"
        with custody.database(db), closing(Ledger(db, custody=True)) as ledger, h.trial_broker(
            custody, selection.paths
        ) as broker:
            agent = "synthetic-lease-owner"
            fake_pid = 2147483647
            owner = SimpleNamespace(pid=fake_pid, ppid=0, born="fixture-dead")
            lease = broker.acquire(resource="cpu", observation={"available": True}, estimate=h.CPU_LIMIT,
                                   agent_id=agent, pid=fake_pid, snapshot={fake_pid: owner})
            broker.adapter.process_snapshot = lambda: {}
            atomic_write_json(selection.official_stop, {"reason": "dead owner restart with STOP"})
            for _ in range(2):
                with pytest.raises(RuntimeError, match="UNKNOWN_OUTCOME"):
                    h.reconcile_probe(custody, broker, point, ledger, {"label": agent},
                                      h.lease_rows(broker, agent), stop=stop)
            assert h.lease_rows(broker, agent) == [(lease, "ACTIVE", None, h.CPU_LIMIT, "OBSERVED")]
            assert load_json(point / "PROBE_INTERRUPTED.json")["accounting"] == "RESERVATION_HELD_UNCONFIRMED"
            assert len(ledger.records("PROBE_INTERRUPTED")) == 1
            assert not ledger.records("MEASUREMENT")


def _synthetic_probe(selection, monkeypatch):
    monkeypatch.setattr(h, "operator_grant", lambda *_: "test-only-grant")
    plan = h.choose([candidate("fixture", h.REUSE, refs=["phase4-audit:3"])], set(), set(), grant=True)[1]
    adapter = h.get_platform_adapter()
    monkeypatch.setattr(h, "get_platform_adapter", lambda: adapter)
    monkeypatch.setattr(adapter, "observe_cpu", lambda: SimpleNamespace(to_dict=lambda: {"available": True}))
    owner = SimpleNamespace(pid=os.getpid(), ppid=os.getppid(), born="fixture-owner")
    monkeypatch.setattr(adapter, "process_snapshot", lambda: {owner.pid: owner})
    return plan, adapter


def test_stop_immediately_before_lease_no_lease_or_worker(selection, monkeypatch):
    plan, adapter = _synthetic_probe(selection, monkeypatch)

    def inject_stop():
        atomic_write_json(selection.official_stop, {"reason": "STOP just before lease acquisition"})
        return {}

    monkeypatch.setattr(adapter, "process_snapshot", inject_stop)
    monkeypatch.setattr(h, "run_job", lambda *_: pytest.fail("worker after STOP"))
    with h.trial_runtime(selection.paths, selection.work, selection.paths.research_root) as (custody, stop):
        point = selection.work / "point"
        db = point / "events.sqlite"
        with custody.database(db), closing(Ledger(db, custody=True)) as ledger:
            with pytest.raises(RuntimeError, match="STOPPED"):
                h.probe(selection.paths, selection.work, point, ledger, plan, "review-binding", stop, custody)
            assert not ledger.records("WORKER_EXIT")
        with h.trial_broker(custody, selection.paths) as broker:
            assert broker.db.execute("SELECT COUNT(*) FROM leases").fetchone() == (0,)


def test_stop_between_native_creation_and_initial_thread_resume(selection):
    destination = selection.work / "forbidden"
    with h.trial_runtime(selection.paths, selection.work, selection.paths.research_root) as (_, stop):
        count = 0

        def inject():
            nonlocal count
            count += 1
            if count == 2:
                atomic_write_json(selection.copy_stop, {"reason": "STOP at suspended native launch"})
            stop.check()

        shim = SimpleNamespace(check=inject, exists=stop.exists)
        with pytest.raises(RuntimeError, match="STOPPED"):
            run_job([sys.executable, "-c", f"from pathlib import Path; Path({str(destination)!r}).touch()"],
                    selection.work, Limits(.4, 2, 64 * 1024 * 1024), shim, stop.boundary)
    assert not destination.exists()


def test_forced_worker_exit_releases_real_broker_lease_and_never_reexecutes(selection, monkeypatch):
    plan, _ = _synthetic_probe(selection, monkeypatch)
    launches = []

    def force(_args, point, _limits, stop, boundary):
        launches.append(True)
        return run_job([sys.executable, "-c", "while True: pass"], point, Limits(.4, 2, 64 * 1024 * 1024), stop, boundary)

    monkeypatch.setattr(h, "run_job", force)
    point = selection.work / "point"
    db = point / "events.sqlite"
    for _ in range(2):
        with h.trial_runtime(selection.paths, selection.work, selection.paths.research_root) as (custody, stop):
            with custody.database(db), closing(Ledger(db, custody=True)) as ledger:
                with pytest.raises(RuntimeError, match="CPU_LIMIT"):
                    h.probe(selection.paths, selection.work, point, ledger, plan, "review-binding", stop, custody)
                assert not ledger.records("MEASUREMENT")
            with h.trial_broker(custody, selection.paths) as broker:
                state, actual = broker.db.execute("SELECT state, actual FROM leases").fetchone()
                assert state == "RELEASED" and .20 < actual <= .4
    assert launches == [True]


def test_stop_before_outcome_leaves_no_outcome_or_memory(selection, monkeypatch):
    scripted_roles(monkeypatch, [[candidate("first"), candidate("second", challenge=1)]], ["PASS"])
    first = selection.run()
    original = h.file_receipt

    def injection(point, ledger, kind, *args, **kwargs):
        if kind == "OUTCOME":
            atomic_write_json(selection.copy_stop, {"reason": "STOP before committing outcome"})
        return original(point, ledger, kind, *args, **kwargs)

    monkeypatch.setattr(h, "file_receipt", injection)
    with pytest.raises(RuntimeError, match="STOPPED"):
        selection.run()
    assert not (selection.phases / first["session"] / "OUTCOME.json").exists()
    assert not selection.memory.exists()


def test_separate_reviewed_analysis_is_selected_when_all_first_jobs_are_blocked(selection, monkeypatch):
    scripted_roles(monkeypatch, [
        [candidate("forecast", h.FORECAST), candidate("formal", h.FORMAL_EXECUTION, challenge=1)],
        [candidate("published result", h.EXISTING_RESULTS, challenge=2),
         candidate("other investigation", h.DEVELOPMENT, challenge=3)],
    ], ["PASS"])
    assert selection.run()["status"] == "NO_ELIGIBLE_EXECUTION"
    assert selection.run()["eligibility"] == "ANALYSIS_ONLY"
    assert selection.run()["requested_operation"] == h.EXISTING_RESULTS


def test_pending_and_alternatives_survive_new_verified_input(selection, monkeypatch):
    calls = scripted_roles(monkeypatch, [
        [candidate("current", priority=4), candidate("retained alternative", challenge=1, priority=3)],
        [candidate("new input plan", challenge=2, priority=1), candidate("another new plan", challenge=3, priority=1)],
    ], ["PASS", "PASS"])
    monkeypatch.setattr(h, "memory_packet", lambda *_: {"entries": {"memory:fixture": "original"}, "revision": 23})
    initial = selection.run()
    monkeypatch.setattr(h, "memory_packet", lambda *_: {"entries": {"memory:fixture": "new evidence"}, "revision": 24})
    resumed = selection.run()
    assert resumed["session"] == initial["session"] and resumed["verdict"] == "PASS"
    new = selection.run()
    assert initial["session"] != new["session"]
    assert new["candidate_id"] == h.candidate_identity(candidate("retained alternative", challenge=1))
    assert len([role for role, _ in calls if role == "research director"]) == 2


def test_wall_job_is_terminated_while_controller_is_suspended(tmp_path):
    import _winapi
    import ctypes
    from ctypes import wintypes

    marker = tmp_path / "child.pid"
    worker = f"import os,time; from pathlib import Path; Path({str(marker)!r}).write_text(str(os.getpid())); time.sleep(30)"
    script = (
        "from contextlib import nullcontext; from pathlib import Path; from types import SimpleNamespace; import sys; "
        "from pm_autonomous.bounded_windows_worker import run_job, Limits; "
        "stop=SimpleNamespace(check=lambda:None, exists=lambda:False); "
        f"print(run_job([sys.executable,'-c',{worker!r}],Path.cwd(),Limits(.4,1.5,67108864),stop,nullcontext),flush=True)"
    )
    controller = subprocess.Popen([sys.executable, "-c", script], creationflags=subprocess.CREATE_NO_WINDOW,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    parent = child = None
    try:
        deadline = time.monotonic() + 3
        while not marker.exists() or not marker.stat().st_size:
            assert time.monotonic() < deadline
            time.sleep(.01)
        parent = _winapi.OpenProcess(0x800, False, controller.pid)
        child = _winapi.OpenProcess(0x100000, False, int(marker.read_text()))
        suspend = ctypes.WinDLL("ntdll").NtSuspendProcess
        resume = ctypes.WinDLL("ntdll").NtResumeProcess
        suspend.argtypes = resume.argtypes = [wintypes.HANDLE]
        assert suspend(parent) == 0
        try:
            assert _winapi.WaitForSingleObject(child, 1900) == 0
        finally:
            assert resume(parent) == 0
        stdout, stderr = controller.communicate(timeout=3)
        assert b"WALL_LIMIT" in stdout, stderr
    finally:
        for handle in (child, parent):
            if handle:
                _winapi.CloseHandle(handle)
        if controller.poll() is None:
            controller.kill()
            controller.wait(timeout=3)
