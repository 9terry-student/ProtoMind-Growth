"""Failure injections for the Windows runner's recovery and containment boundaries."""

from contextlib import ExitStack, closing
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

import pytest

from pm_autonomous import codex_orchestrator as cli
from pm_autonomous import hypothesis_selection as h
from pm_autonomous.core import Ledger, atomic_write_json, load_json, sha_file
from pm_autonomous.tests.test_hypothesis_selection import candidate, scripted_roles, selection, _synthetic_probe

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows Job Objects and file handles")


def quota_rejection(attempt, binding=None):
    (attempt / "sandbox").mkdir(parents=True)
    atomic_write_json(attempt / "DISPATCH.json", {"binding": binding, "cli_sha256": sha_file(sys.executable)})
    atomic_write_json(attempt / "PROCESS_EXIT.json", {"returncode": 1})
    events = [
        {"type": "thread.started", "thread_id": str(uuid4())}, {"type": "turn.started"},
        {"type": "turn.failed", "error": {"message": "usage limit reached"}},
    ]
    (attempt / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in events), encoding="utf-8")


def test_quota_already_recovered_has_bounded_retry(tmp_path, monkeypatch):
    prior = tmp_path / "attempt-01"
    binding = {"proposal": "fixture"}
    quota_rejection(prior, binding)
    receipt = {"source": "codex_app_server:account/rateLimits/read", "observed_at": "2026-11-21T02:00:00+00:00",
               "primary": {"usedPercent": 10}, "secondary": {"usedPercent": 20},
               "credits": {"hasCredits": False, "unlimited": False, "balance": "0"}, "spend_control_reached": False}
    monkeypatch.setattr(cli, "observe_quota", lambda *_: receipt)
    with pytest.raises(cli.CodexQuotaExhausted):
        cli._wait_after_rejected_turn(sys.executable, prior, binding)
    path = tmp_path / "attempt-02/QUOTA_WAIT.json"
    wait = cli._wait_from_disk(path, binding, require_receipt=True)
    assert wait.plan["reason"] == "CAPACITY_VERIFIED"
    with (prior / "events.jsonl").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(RuntimeError, match="original rejection"):
        cli._wait_from_disk(path, binding, require_receipt=True)


@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal"])
def test_immutable_database_requires_clean_sidecars(tmp_path, suffix):
    from pm_autonomous.hypothesis_custody import Custody

    database = tmp_path / "state.sqlite"
    with ExitStack() as pins:
        custody = Custody(pins)
        with custody.database(database), closing(Ledger(database, custody=True)):
            pass
        sidecar = database.with_name(database.name + suffix)
        sidecar.write_bytes(b"\0" * 32 if suffix != "-journal" else b"\xff" + b"\0" * 31)
        with pytest.raises(RuntimeError, match="unsafe custody"):
            with custody.existing_database(database):
                pytest.fail("dirty SQLite snapshot accepted")


def test_empty_session_reservation_does_not_block_changed_input(selection, monkeypatch):
    (selection.phases / ("a" * 64)).mkdir(parents=True)
    scripted_roles(monkeypatch, [[]], [])
    assert selection.run()["status"] == "NO_NEW_INFORMATION"
    assert selection.run()["reused"] is True


def test_pending_authority_change_does_not_repeat_roles_or_drop_alternatives(selection, monkeypatch):
    monkeypatch.setattr(h, "operator_grant", lambda *_: "synthetic-prior-policy")
    calls = scripted_roles(monkeypatch, [[candidate("old selection", priority=4), candidate("alternative", challenge=2)],
                                        [candidate("unrelated", priority=0, challenge=3),
                                         candidate("lower rank", priority=0, challenge=4)]], ["PASS"])
    assert selection.run()["status"] == "HYPOTHESIS_EVALUATION"
    monkeypatch.setattr(h, "operator_grant", lambda *_: None)
    interrupted = selection.run()
    assert interrupted["status"] == "INTERRUPTED" and interrupted["reason"] == "AUTHORITY_CHANGED"
    assert interrupted["measurement_id"] is None
    assert len(calls) == 1
    assert selection.run()["status"] == "HYPOTHESIS_EVALUATION"
    assert selection.run()["question"].startswith("alternative")
    assert selection.run()["status"] == "HYPOTHESIS_EVALUATION"


def test_rejected_recount_design_has_no_completed_measurement(selection, monkeypatch):
    monkeypatch.setattr(h, "operator_grant", lambda *_: "synthetic-authority")
    memory_packet = h.memory_packet
    def fixture_packet(*args):
        packet = memory_packet(*args)
        packet["entries"]["phase4-audit:3"] = "synthetic archive lineage"
        return packet

    monkeypatch.setattr(h, "memory_packet", fixture_packet)
    proposals = [candidate("first design", h.REUSE, priority=4, refs=["phase4-audit:3"]),
                 candidate("different falsifier", h.REUSE, refs=["phase4-audit:3"], challenge=1)]
    scripted_roles(monkeypatch, [proposals, []], ["REJECT"])
    assert selection.run()["eligibility"] == "ISOLATED_ARCHIVE_RECOUNT"
    outcome = selection.run()
    assert outcome["measurement_id"] is None and outcome["measurement_counts"] is None
    assert selection.run()["eligibility"] == "ISOLATED_ARCHIVE_RECOUNT"


def test_reviewer_file_before_ledger_is_reconciled_without_second_turn(selection, monkeypatch):
    calls = scripted_roles(monkeypatch, [[candidate("selected"), candidate("alternative", challenge=2)]], ["PASS"])
    state = selection.run()
    original = h.file_receipt

    def crash(point, ledger, kind, filename, value, stop, custody, **kwargs):
        if kind == "REVIEWER":
            h.frozen_write(custody, point / filename, value)
            raise OSError("fixture crash after Reviewer receipt")
        return original(point, ledger, kind, filename, value, stop, custody, **kwargs)

    monkeypatch.setattr(h, "file_receipt", crash)
    with pytest.raises(OSError, match="fixture crash"):
        selection.run()
    assert (selection.phases / state["session"] / "REVIEWER.json").is_file()
    monkeypatch.setattr(h, "file_receipt", original)
    assert selection.run()["verdict"] == "PASS"
    assert len(calls) == 2


@pytest.mark.parametrize("gap", ["before_ledger", "before_release", "no_exit_confirmation"])
def test_probe_crash_settlement_never_relaunches(selection, monkeypatch, gap, record_property):
    plan, _ = _synthetic_probe(selection, monkeypatch)
    real_receipt = h.file_receipt
    real_release = h.ResourceBroker.release
    launches = []

    run_job = h.run_job

    def fixture_job(_command, point, _limits, stop, boundary):
        launches.append(True)
        if gap == "no_exit_confirmation":
            raise RuntimeError("UNKNOWN_OUTCOME:unconfirmed Job")
        return run_job([sys.executable, "-c", "while True: pass"], point,
                       h.Limits(.35, 2, 64 * 1024**2), stop, boundary)

    monkeypatch.setattr(h, "run_job", fixture_job)

    def file_gap(point, ledger, kind, filename, value, stop, custody, **kwargs):
        if kind == "WORKER_EXIT" and gap == "before_ledger":
            h.frozen_write(custody, point / filename, value)
            raise OSError("fixture crash")
        return real_receipt(point, ledger, kind, filename, value, stop, custody, **kwargs)

    def release_gap(*args, **kwargs):
        raise OSError("fixture crash")

    point = selection.work / "fixture"
    with h.trial_runtime(selection.paths, selection.work, selection.paths.research_root) as (custody, stop):
        with custody.database(point / "events.sqlite"), closing(Ledger(point / "events.sqlite", custody=True)) as ledger:
            with monkeypatch.context() as injection:
                injection.setattr(h, "file_receipt", file_gap)
                if gap == "before_release":
                    injection.setattr(h.ResourceBroker, "release", release_gap)
                with pytest.raises((OSError, RuntimeError), match="fixture crash|unconfirmed Job"):
                    h.probe(selection.paths, selection.work, point, ledger, plan, "fixture-review", stop, custody)
            with h.trial_broker(custody, selection.paths) as broker:
                assert broker.db.execute("SELECT state FROM leases").fetchone() == ("ACTIVE",)
            with pytest.raises(RuntimeError, match="UNKNOWN_OUTCOME"):
                h.probe(selection.paths, selection.work, point, ledger, plan, "fixture-review", stop, custody)
            assert not ledger.records("MEASUREMENT")
            with h.trial_broker(custody, selection.paths) as broker:
                state, actual = broker.db.execute("SELECT state,actual FROM leases").fetchone()
            record_property("settlement", json.dumps({"state": state, "actual": actual}))
            if gap == "before_ledger":
                assert state == "RELEASED" and actual == h.CPU_LIMIT
            elif gap == "before_release":
                assert state == "RELEASED" and actual == load_json(point / "WORKER_EXIT.json")["cpu_seconds"]
            else:
                assert state == "ACTIVE" and actual is None
    assert launches == [True]


@pytest.mark.parametrize("fault", ["supervisor", "both", "raw_stop"])
def test_job_survives_controller_suspension_only_until_termination(tmp_path, fault, record_property):
    import _winapi

    owner_file, worker_file = (tmp_path / name for name in ("owner.pid", "tree.json"))
    stop = tmp_path / "STOP_REQUEST.json"
    worker = (
        "import json,os,sys,subprocess,time; from pathlib import Path; "
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); "
        f"Path({str(worker_file)!r}).write_text(json.dumps([os.getpid(),child.pid])); time.sleep(30)"
    )
    driver = (
        "import subprocess,sys; from contextlib import nullcontext; from pathlib import Path; "
        "from types import SimpleNamespace; import pm_autonomous.bounded_windows_worker as w; "
        f"marker=Path({str(owner_file)!r}); stop=Path({str(stop)!r}); "
        "capture=lambda proc: (marker.write_text(str(proc.pid)),proc)[1]; "
        "name='start_job' if hasattr(w,'start_job') else '_start_wall_enforcer'; start=getattr(w,name); "
        "setattr(w,name,lambda *args,**kwargs:capture(start(*args,**kwargs))); "
        "source=stop if name=='start_job' else SimpleNamespace(exists=stop.exists,check=lambda:None); "
        f"print(w.run_job([sys.executable,'-c',{worker!r}],Path.cwd(),w.Limits(1.,10.,96*1024**2),source,nullcontext))"
    )
    with ExitStack() as stack:
        proc = subprocess.Popen([sys.executable, "-c", driver], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        stack.callback(lambda: (proc.kill(), proc.wait(timeout=2)) if proc.poll() is None else None)

        def open_handle(pid, rights):
            handle = _winapi.OpenProcess(rights, False, pid)
            stack.callback(_winapi.CloseHandle, handle)
            return handle

        deadline = time.monotonic() + 5
        while not all(path.is_file() and path.stat().st_size for path in (owner_file, worker_file)):
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(.01)
        owner_pid = int(owner_file.read_text())
        tree_pids = load_json(worker_file)
        controller = open_handle(proc.pid, 0x801)
        owner = open_handle(owner_pid, 0x100001)
        children = [open_handle(pid, 0x101001) for pid in tree_pids]
        suspend = ctypes.WinDLL("ntdll").NtSuspendProcess
        resume = ctypes.WinDLL("ntdll").NtResumeProcess
        suspend.argtypes = resume.argtypes = [wintypes.HANDLE]
        assert suspend(controller) == 0
        try:
            if fault != "raw_stop":
                _winapi.TerminateProcess(owner, 71)
                assert _winapi.WaitForSingleObject(owner, 1000) == 0
            if fault == "both":
                _winapi.TerminateProcess(controller, 72)
            elif fault == "raw_stop":
                stop.touch()
            waits = [_winapi.WaitForSingleObject(handle, 1000) for handle in children]
            native = {"fault": fault, "controller": proc.pid, "supervisor": owner_pid,
                      "members": tree_pids, "wait_codes": waits,
                      "exit_codes": [_winapi.GetExitCodeProcess(handle) for handle in children]}
            record_property("native", json.dumps(native))
            atomic_write_json(tmp_path / "NATIVE_EXIT.json", native)
            assert waits == [0, 0]
        finally:
            if proc.poll() is None:
                resume(controller)


def test_role_and_quota_terminate_descendants_with_inherited_streams(tmp_path, record_property):
    attempt = tmp_path / "attempt-01"
    sandbox = attempt / "sandbox"
    sandbox.mkdir(parents=True)
    (attempt / "prompt.txt").touch()
    atomic_write_json(attempt / "DISPATCH.json", {"cli_sha256": sha_file(sys.executable)})
    child = "import time; time.sleep(30)"
    launcher = (
        "import pathlib, subprocess, sys; "
        f"p=subprocess.Popen([sys.executable, '-c', {child!r}]); "
        "pathlib.Path('child.pid').write_text(str(p.pid))"
    )
    (sandbox / "exec").write_text(launcher)
    stop = tmp_path / "STOP_REQUEST.json"
    import _winapi

    try:
        with pytest.raises(RuntimeError, match="DESCENDANTS_AFTER_PARENT_EXIT"):
            cli.launch_turn(sys.executable, attempt, 5, stop, termination_receipt=True)
    finally:
        # The baseline controller can return while the test's sleeper is still
        # open. Clean up that fixture after recording that behavior.
        if (sandbox / "child.pid").is_file():
            try:
                child_handle = _winapi.OpenProcess(0x100001, False, int((sandbox / "child.pid").read_text()))
            except OSError:
                pass
            else:
                try:
                    if _winapi.WaitForSingleObject(child_handle, 5) == 258:
                        record_property("child_alive_when_parent_returned", True)
                        _winapi.TerminateProcess(child_handle, 74)
                        _winapi.WaitForSingleObject(child_handle, 1000)
                finally:
                    _winapi.CloseHandle(child_handle)
    receipt = load_json(attempt / "PROCESS_EXIT.json")["job_exit"]
    assert receipt["active_processes"] == 0 and receipt["processes"] >= 2
    record_property("role_exit", json.dumps(receipt))
    assert receipt["cpu_seconds"] == (receipt["cpu_user_100ns"] + receipt["cpu_kernel_100ns"]) / 10_000_000

    (sandbox / "app-server").write_text(launcher)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="DESCENDANTS_AFTER_PARENT_EXIT"):
        cli.observe_quota(sys.executable, sandbox)
    elapsed = time.monotonic() - started
    record_property("quota_elapsed", elapsed)
    assert elapsed < 5


def test_rejected_role_rechecks_the_image_before_quota(selection, monkeypatch):
    point = selection.work / "role"
    quota_rejection(point / "attempt-01")
    monkeypatch.setattr(h, "sealed_role", lambda *_: ("CODEX_QUOTA", None))
    monkeypatch.setattr(cli, "observe_quota", lambda *_, **__: pytest.fail("wrong image reached quota launch"))
    with h.trial_runtime(selection.paths, selection.work, selection.paths.research_root) as (custody, stop):
        with pytest.raises(RuntimeError, match="Codex CLI version"):
            h.turn(sys.executable, point, "research director", "test", {"required": ["candidates"]}, stop, custody)


@pytest.mark.parametrize("source", ["copy_stop", "official_stop"])
def test_raw_stop_at_final_publication_is_retracted(selection, monkeypatch, source):
    scripted_roles(monkeypatch, [[candidate("selected", priority=4), candidate("alternative", challenge=1)]], ["PASS"])
    assert selection.run()["status"] == "HYPOTHESIS_EVALUATION"
    original = h.frozen_write

    def stop_after_final_check(custody, path, value):
        if path.parent == selection.memory:
            getattr(selection, source).touch()
        return original(custody, path, value)

    monkeypatch.setattr(h, "frozen_write", stop_after_final_check)
    with pytest.raises(RuntimeError, match="STOPPED"):
        selection.run()
    assert not list(selection.memory.glob("*.json"))


def test_design_relabeling_does_not_hide_identical_question_and_falsifier():
    original = candidate("question")
    relabeled = candidate("question", contrast=1)
    genuinely_different = candidate("new disconfirming observation", contrast=1, challenge=2)
    rows, _ = h.choose([original, relabeled, genuinely_different], set(), set(), prior_designs=[])
    assert [row["eligibility"] for row in rows] == ["ANALYSIS_ONLY", "DUPLICATE", "ANALYSIS_ONLY"]


def test_broker_rollback_after_crash_during_lease_release(selection, record_property):
    path = selection.paths.broker_root / "ledger/leases.sqlite"
    with h.trial_runtime(selection.paths, selection.work, selection.paths.research_root) as (custody, _):
        with h.trial_broker(custody, selection.paths) as broker:
            lease = broker.acquire(resource="cpu", estimate=1., observation={"available": True})
    script = (
        "from pm_autonomous.broker import ResourceBroker; import os,sys; "
        "b=ResourceBroker(sys.argv[1],None,custody=True); "
        "b.db.set_trace_callback(lambda s: os._exit(73) if s.startswith('INSERT INTO lease_events') else None); "
        "b.release(sys.argv[2],actual=.25)"
    )
    child = subprocess.run([sys.executable, "-c", script, str(path), lease], timeout=8,
                           creationflags=subprocess.CREATE_NO_WINDOW)
    assert child.returncode == 73
    with h.trial_runtime(selection.paths, selection.work, selection.paths.research_root) as (custody, stop):
        h.recover_broker_journal(selection.paths, stop, custody)
        with h.trial_broker(custody, selection.paths) as broker:
            initial = broker.db.execute("SELECT state, actual FROM leases WHERE id=?", (lease,)).fetchone()
            assert initial == ("ACTIVE", None)
            broker.release(lease, actual=.25)
            broker.release(lease, actual=.25)
            settled = broker.db.execute("SELECT state, actual FROM leases WHERE id=?", (lease,)).fetchone()
            release_count = broker.db.execute("SELECT count(*) FROM lease_events WHERE event='RELEASE'").fetchone()[0]
    assert settled == ("RELEASED", .25) and release_count == 1
    record_property("native_rollback", json.dumps({"exit": child.returncode, "restored": initial,
                                                   "settled": settled, "release_events": release_count}))


@pytest.mark.parametrize("damage", ["exit", "reset_binding"])
def test_automatic_quota_retry_requires_a_complete_rejection(tmp_path, monkeypatch, damage):
    prior = tmp_path / "attempt-01"
    binding = {"proposal": "fixture"}
    quota_rejection(prior, binding)
    if damage == "exit":
        (prior / "PROCESS_EXIT.json").unlink()
        monkeypatch.setattr(cli, "observe_quota", lambda *_: pytest.fail("quota call without confirmed exit"))
        with pytest.raises(RuntimeError, match="confirmed .*exit"):
            cli._wait_after_rejected_turn(sys.executable, prior, binding)
        return

    receipt = {"source": "codex_app_server:account/rateLimits/read", "observed_at": "2026-11-21T02:00:00+00:00",
               "limits": {"rateLimits": {"limitId": "codex", "primary": {"usedPercent": 100, "resetsAt": 1795230000},
                                         "secondary": {"usedPercent": 20}, "spendControlReached": False}}}
    plan = cli.reset_plan(receipt, now=1795226400)
    assert plan
    wait_file = tmp_path / "attempt-02/QUOTA_WAIT.json"
    stop = tmp_path / "STOP_REQUEST.json"

    def observe(_cli, _sandbox, marker):
        assert marker == stop
        raise cli.CodexQuotaExhausted(plan, receipt)

    monkeypatch.setattr(cli, "observe_quota", observe)
    stop.touch()
    with pytest.raises(RuntimeError, match="STOPPED"):
        cli._wait_after_rejected_turn(sys.executable, prior, binding, stop=stop)
    stop.unlink()
    with pytest.raises(cli.CodexQuotaExhausted):
        cli._wait_after_rejected_turn(sys.executable, prior, binding, stop=stop)
    assert cli._wait_from_disk(wait_file, binding, require_receipt=True, require_rejection=True).plan == plan
    body = load_json(wait_file)
    del body["rejected"]
    atomic_write_json(wait_file, body)
    with pytest.raises(RuntimeError, match="process exit binding"):
        cli._wait_from_disk(wait_file, binding, require_receipt=True, require_rejection=True)


def test_raw_marker_after_last_native_check_still_terminates_job(tmp_path, monkeypatch, record_property):
    from contextlib import nullcontext
    import _winapi
    from pm_autonomous import bounded_windows_worker as native

    marker = tmp_path / "STOP_REQUEST.json"
    get_api = native._api

    def api(kernel, name, result, *arguments):
        operation = get_api(kernel, name, result, *arguments)
        if name != "ResumeThread":
            return operation

        def inject(thread):
            marker.touch()
            return operation(thread)

        return inject

    monkeypatch.setattr(native, "_api", api)
    receipt = native._run_owned_job([sys.executable, "-c", "import time; time.sleep(30)"],
                                   tmp_path, native.Limits(.5, 2, 64 * 1024**2), (marker,), nullcontext,
                                   _winapi.GetCurrentProcess(), (), time.monotonic() + 2)
    assert receipt["reason"] == "STOPPED" and receipt["active_processes"] == 0
    record_property("native_resume_race", json.dumps(receipt))
