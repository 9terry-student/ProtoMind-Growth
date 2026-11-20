"""Regressions for the Phase 3 evidence and operational gates."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import subprocess
from threading import Event
from types import SimpleNamespace

import pytest

from pm_autonomous import e0_phase3_backup as backup
from pm_autonomous import e0_phase3_development as development
from pm_autonomous import e0_phase3_review as reviewer
from pm_autonomous.core import atomic_write_json, load_json, sha_file
from pm_autonomous.e0_phase3_check import Mismatch, Trace, exact_power, summarize
from pm_autonomous.supervisor import default_runtime_paths


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    paths = replace(default_runtime_paths(), research_root=tmp_path / "research", broker_root=tmp_path / "broker")
    stop = paths.research_root / "state/STOP_REQUEST.json"
    root = tmp_path / "development"
    parent = {"task_id": development.TASK_ID, "review_thread": "phase2", "review_sha256": "a" * 64}
    selection = {"held_failure_hash": "b" * 64, "development_contract_sha256": "c" * 64}
    monkeypatch.setattr(development, "predecessor", lambda *_: parent)
    adapter = development.get_platform_adapter()
    monkeypatch.setattr(development, "get_platform_adapter", lambda: adapter)
    monkeypatch.setattr(adapter, "observe_cpu", lambda: SimpleNamespace(to_dict=lambda: {"available": True}))
    job = development.job_binding(selection, parent, isolated_validation=True)["task_id"]
    point = root / "program/development" / job

    def run():
        return development.run_phase3(paths, selection, stop, lambda _: None, development_root=root,
                                      reviewer_cli=None, isolated_validation=True, sync_git=False, sync_drive=False)

    return run, point, stop


def output(stage, *, mismatch=False):
    body = {"status": "INDEPENDENT_CHECK_MISMATCH" if mismatch else "RECALCULATED", "stage": stage}
    return {"result": body, "meters": [{"scope": {"cpu_usec": 100000}}]}


def fake_review(point, *_):
    review = {"measurement_sha256": sha_file(point / "MEASUREMENT.json"), "verdict": "NEEDS_MORE_EVIDENCE"}
    atomic_write_json(point / "INDEPENDENT_REVIEW.json", review)
    return review


def test_repeat_reuses_committed_stages_and_tamper_fails(isolated, monkeypatch):
    run, point, _ = isolated
    calls = []
    monkeypatch.setattr(development, "run_stage", lambda _, stage, *_args: calls.append(stage) or output(stage))
    monkeypatch.setattr(reviewer, "review_phase3", fake_review)
    monkeypatch.setattr(backup, "preserve", lambda *_a, **_kw: {"status": "LOCAL_ISOLATED_ONLY"})
    monkeypatch.setattr(backup, "check_published", lambda *_a, **_kw: {"status": "LOCAL_ISOLATED_ONLY"})
    first, second = run(), run()
    assert first["status"] == second["status"] == "NO_ELIGIBLE_DEVELOPMENT"
    assert first["task_id"] == second["task_id"] == point.name
    assert first["measurement_sha256"] == second["measurement_sha256"]
    assert first["stages_executed"] == second["stages_reused"] == len(development.STAGES)
    assert calls == list(development.STAGES)
    result = point / "cpu.json"
    value = load_json(result)
    atomic_write_json(result, {**value, "result": {"tampered": True}})
    with pytest.raises(RuntimeError, match="committed cpu receipt drift"):
        run()


def test_stop_during_stage_prevents_publication_and_resume_reuses_prior(isolated, monkeypatch):
    run, point, stop = isolated
    calls = []

    def stage(_, name, *_args):
        calls.append(name)
        if name == "cpu" and calls.count(name) == 1:
            atomic_write_json(stop, {"reason": "fault injection"})
        return output(name)

    monkeypatch.setattr(development, "run_stage", stage)
    monkeypatch.setattr(reviewer, "review_phase3", lambda *_: None)
    with pytest.raises(RuntimeError, match="STOPPED"):
        run()
    assert (point / "isolation.json").is_file() and not (point / "cpu.json").exists()
    stop.unlink()
    result = run()
    assert calls.count("isolation") == 1 and calls.count("cpu") == 2
    assert result["stages_reused"] == 1
    assert result["status"] == "PHASE3_REVIEW_PENDING"


def test_conflicting_worker_does_not_claim_same_stage(isolated, monkeypatch):
    run, _, _ = isolated
    entered, finish = Event(), Event()

    def stage(_, name, *_args):
        entered.set()
        assert finish.wait(20)
        return output(name)

    monkeypatch.setattr(development, "run_stage", stage)
    monkeypatch.setattr(reviewer, "review_phase3", lambda *_: None)
    with ThreadPoolExecutor(max_workers=1) as pool:
        owner = pool.submit(run)
        try:
            assert entered.wait(15)
            with pytest.raises(RuntimeError, match="ALREADY_RUNNING"):
                run()
        finally:
            finish.set()
        assert owner.result(30)["status"] == "PHASE3_REVIEW_PENDING"


def test_structural_mismatch_blocks_reuse(isolated, monkeypatch):
    run, point, _ = isolated
    monkeypatch.setattr(development, "run_stage", lambda _, stage, *_args: output(stage, mismatch=stage == "qualify"))
    monkeypatch.setattr(reviewer, "review_phase3", fake_review)
    monkeypatch.setattr(backup, "preserve", lambda *_a, **_kw: {"status": "LOCAL_ISOLATED_ONLY"})
    monkeypatch.setattr(backup, "check_published", lambda *_a, **_kw: {"status": "LOCAL_ISOLATED_ONLY"})
    first, second = run(), run()
    assert first["status"] == second["status"] == "NO_NEW_EVIDENCE"
    assert not (point / "reuse.intent.json").exists()
    assert second["stages_executed"] == 0


def test_repeated_confirmed_failure_is_bounded(isolated, monkeypatch):
    run, _, _ = isolated
    calls = []

    def stage(_, name, *_args):
        calls.append(name)
        raise RuntimeError("DEVELOPMENT_STAGE_FAILURE:synthetic timeout")

    monkeypatch.setattr(development, "run_stage", stage)
    monkeypatch.setattr(reviewer, "review_phase3", fake_review)
    monkeypatch.setattr(backup, "preserve", lambda *_a, **_kw: {"status": "LOCAL_ISOLATED_ONLY"})
    monkeypatch.setattr(backup, "check_published", lambda *_a, **_kw: {"status": "LOCAL_ISOLATED_ONLY"})
    assert run()["status"] == "PHASE3_RETRYABLE_FAILURE"
    assert run()["status"] == run()["status"] == "NO_NEW_EVIDENCE"
    assert calls == ["isolation", "isolation"]


def test_independent_trace_rejects_missing_and_evaluator_fields():
    with pytest.raises(Mismatch, match="missing response"):
        Trace([], "test").read("prepare", obs=[0], step=0)
    with pytest.raises(Mismatch, match="extra response"):
        Trace([None, [{"command": "prepare"}, {}]], "test").done()
    illegal = [[{"command": "prepare", "obs": [0], "step": 0, "truth": [1]}, {}]]
    with pytest.raises(Mismatch, match="nonpublic"):
        Trace(illegal, "test").read("prepare", obs=[0], step=0)


def test_equal_core_and_error_control_cannot_be_promoted():
    plan = load_json(development.PROTOCOL_PATH)
    rows = [{"index": index, "arm": arm, "action": 1, "question_id": "x", "reviewed": [], "screened_out": []}
            for index in range(len(plan["paired_seeds"])) for arm in plan["arms"]]
    result = summarize({"episodes": rows, "verified_rules": []}, [], plan)
    assert result["mechanism"] == "MECHANISM_NOT_DISTINGUISHED"
    assert result["scientific_promotion"] is False
    assert result["verdict"] == "NEEDS_MORE_EVIDENCE"
    assert exact_power()["all_three_lower_bound_with_minimum_observed_effect"] > .80


def test_git_reconciles_exact_remote_before_receipt(tmp_path, monkeypatch):
    source, remote = tmp_path / "source", tmp_path / "remote"
    subprocess.run(["git", "init", str(source)], check=True, capture_output=True)
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    for args in (["remote", "add", "origin", str(remote)], ["config", "user.name", "E0 Test"],
                 ["config", "user.email", "e0-test@example.invalid"]):
        subprocess.run(["git", "-C", str(source), *args], check=True)
    monkeypatch.setattr(backup, "ORIGIN", str(remote))
    artifact = tmp_path / "synthetic.zip"
    artifact.write_bytes(b"test")
    target = {"task_id": "dev-test", "sha256": sha_file(artifact)}
    stop = tmp_path / "STOP"
    result = backup.git_backup(tmp_path, source, artifact, target, stop)
    assert backup.git_backup(tmp_path, source, artifact, target, stop) == result
    subprocess.run(["git", "-C", str(remote), "update-ref", "-d", result["ref"]], check=True)
    with pytest.raises(RuntimeError, match="UNKNOWN_OUTCOME"):
        backup.git_backup(tmp_path, source, artifact, target, stop)


def test_drive_uncertain_or_tampered_readback_does_not_confirm(tmp_path, monkeypatch):
    monkeypatch.setattr(backup.shutil, "which", lambda _: None)
    artifact = tmp_path / "synthetic.zip"
    artifact.write_bytes(b"expect")
    target = {"task_id": "dev-test", "sha256": sha_file(artifact)}
    stop = tmp_path / "STOP"
    pending = backup.drive_backup(tmp_path, artifact, target, stop)
    assert pending["status"] == "WAIT_AUTHENTICATED_DRIVE_READBACK"
    atomic_write_json(tmp_path / "DRIVE_BACKUP.json",
                      {**load_json(tmp_path / "DRIVE_TARGET.json"), "verified": True, "drive_file_id": "testID",
                       "authenticated_download_sha256": target["sha256"]})
    (tmp_path / "DRIVE_AUTHENTICATED_READBACK.zip").write_bytes(b"other")
    with pytest.raises(RuntimeError, match="Drive readback receipt drift"):
        backup.drive_backup(tmp_path, artifact, target, stop)
    (tmp_path / "DRIVE_AUTHENTICATED_READBACK.zip").write_bytes(artifact.read_bytes())
    assert backup.drive_backup(tmp_path, artifact, target, stop)["status"] == "WAIT_AUTHENTICATED_DRIVE_READBACK"


def test_persistent_preservation_requires_both_destinations(tmp_path, monkeypatch):
    from unittest.mock import Mock

    monkeypatch.setattr(backup, "bundle", lambda *_: (tmp_path / "bundle.zip", {"sha256": "0" * 64}))
    mocked_git = Mock(return_value={"verified": True})
    monkeypatch.setattr(backup, "git_backup", mocked_git)
    kwargs = {"isolated_validation": False, "sync_git": True, "sync_drive": False}
    outcome = backup.preserve(tmp_path, tmp_path, {}, tmp_path / "STOP", **kwargs)
    assert outcome["status"] == "WAIT_BACKUP"
    assert outcome["drive"]["status"] == "PUBLICATION_NOT_REQUESTED"
    with pytest.raises(RuntimeError, match="isolated evidence cannot publish"):
        backup.preserve(tmp_path, tmp_path, {}, tmp_path / "STOP", **{**kwargs, "isolated_validation": True})
    assert mocked_git.call_count == 1


@pytest.mark.parametrize("native_creation_failed", [False, True])
def test_unstarted_reviewer_dispatch_resumes_and_obeys_stop(tmp_path, monkeypatch, native_creation_failed):
    from pm_autonomous import codex_orchestrator as driver

    stop = tmp_path / "STOP_REQUEST.json"
    atomic_write_json(tmp_path / "MEASUREMENT.json", {"summary": {"status": "NO_NEW_EVIDENCE"}, "stage_receipts": {}})
    job = {"task_id": "dev-test", "predecessor": {"review_thread": "prior"}}
    cli = tmp_path / "codex.exe"
    cli.write_bytes(b"test only")
    response = {"verdict": "NEEDS_MORE_EVIDENCE", "next_question": "Hold", "python_source": "pass",
                "findings": "failure reproduced", "limitations": "synthetic"}
    monkeypatch.setattr(driver, "observe_quota", lambda *_: {})
    monkeypatch.setattr(reviewer, "_dispatch_evidence",
                        lambda *_args, require_exit=True: ("separate", "stub", {"count": 1}, "COMPLETED")
                        if require_exit else None)
    monkeypatch.setattr(driver, "_decode_response", lambda *_: response)
    launches = []

    def spawn(attempt, status):
        marker = {"start": "2026-11-21T00:00:00+09:00", "status": status, "attempt": attempt.name,
                  "dispatch_sha256": sha_file(attempt / "DISPATCH.json"),
                  "prompt_sha256": sha_file(attempt / "prompt.txt")}
        if status == "NATIVE_CREATION_FAILED":
            marker["error_type"] = "OSError"
        atomic_write_json(attempt / "SPAWN_INTENT.json", marker)

    def launch(_, attempt, _timeout, _stop, *, start_guard):
        launches.append(attempt)
        if len(launches) == 1:
            (attempt / "events.jsonl").touch()
            if native_creation_failed:
                spawn(attempt, "NATIVE_CREATION_FAILED")
            raise RuntimeError("interrupted before launch")
        with start_guard():
            spawn(attempt, "STARTING")
            (attempt / "events.jsonl").write_text("test")
            atomic_write_json(attempt / "PROCESS_EXIT.json",
                              {"spawn_sha256": sha_file(attempt / "SPAWN_INTENT.json")})

    monkeypatch.setattr(driver, "launch_turn", launch)
    with pytest.raises(RuntimeError, match="interrupted before launch"):
        reviewer.review_phase3(tmp_path, job, stop, cli)
    atomic_write_json(stop, {"reason": "STOP fault injection"})
    with pytest.raises(RuntimeError, match="STOPPED"):
        reviewer.review_phase3(tmp_path, job, stop, cli)
    stop.unlink()
    result = reviewer.review_phase3(tmp_path, job, stop, cli)
    assert result["thread_id"] == "separate" and launches[0] == launches[1]
    assert reviewer.review_phase3(tmp_path, job, stop, cli) == result and len(launches) == 2


@pytest.mark.parametrize("status", [None, "NATIVE_CREATION_FAILED"])
def test_bad_native_reviewer_marker_never_reaches_provider(tmp_path, monkeypatch, status):
    from pm_autonomous import codex_orchestrator as driver

    atomic_write_json(tmp_path / "MEASUREMENT.json", {"summary": {"status": "NO_NEW_EVIDENCE"}, "stage_receipts": {}})
    attempt = tmp_path / "reviewer/attempt-01"
    marker = None if status is None else {"status": status, "error_type": None}
    atomic_write_json(attempt / "SPAWN_INTENT.json", marker)
    monkeypatch.setattr(driver, "observe_quota", lambda *_: pytest.fail("malformed marker reached provider"))
    if status is not None:
        with pytest.raises(RuntimeError, match="invalid native Reviewer creation error"):
            reviewer.native_start(attempt)
    with pytest.raises(RuntimeError, match="unbound Phase 3 review"):
        reviewer.review_phase3(tmp_path, {"task_id": "dev-test"}, tmp_path / "STOP", "fake-codex")
    assert not (attempt / "DISPATCH.json").exists()
