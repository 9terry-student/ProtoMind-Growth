"""Tests for Cycle 10 recovery fixes: Python/torch resolution, heartbeat, subagent timeout/retry, and local Drive sync."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import pytest

from pm_autonomous.adapters import get_platform_adapter
from pm_autonomous.core import AuthorityGate, RuntimePaths, digest, once_write_json, sha_file
from pm_autonomous.drive_sync import sync_antigravity_to_drive
from pm_autonomous.engine import bootstrap_workspace
from pm_autonomous.p18_contract import evaluate_budget_compliance, validate_p18_critic_output
from pm_autonomous.research_runner import (
    UnitCheckpointStore,
    resolve_research_python,
    run_research_source,
    run_sharded_research_units,
    verify_research_agreement,
)
from pm_autonomous.roles import AntigravitySubagentBackend
from pm_autonomous.slots import AwaitingAgentTurn, RoleSlotLedger
from pm_autonomous.supervisor import default_runtime_paths, main


def _paths(tmp_path: Path) -> RuntimePaths:
    d = default_runtime_paths()
    return RuntimePaths(
        research_root=tmp_path / "research",
        broker_root=tmp_path / "broker",
        workspaces_root=tmp_path / "workspaces",
        baseline_root=d.baseline_root,
        repo_root=Path(__file__).resolve().parents[2],
    )


def test_codex_submission_preserves_existing_intent_and_checks_pending_slot(tmp_path: Path) -> None:
    research_root = tmp_path / "research"
    ledger = RoleSlotLedger(research_root)
    slot = ledger.allocate(cycle_id="ag-test", role="executor", request={}, provenance={})
    ledger.claim_intent(slot, execution_mode="LIVE_ANTIGRAVITY_AI_SUBAGENT")
    original_intent = sha_file(slot / "INTENT.json")
    response = tmp_path / "response.json"
    response.write_text(json.dumps({"summary": "isolated test", "python_source": "pass"}), encoding="utf-8")
    status = research_root / "state/STATUS.json"
    status.parent.mkdir(parents=True)
    status.write_text(json.dumps({"status": "RUNNING"}), encoding="utf-8")
    args = [
        "--mode", "codex-slots", "--subagent-id", "codex-test-session",
        "--submit-slot", str(slot), str(response),
        "--research-root", str(research_root),
    ]

    with pytest.raises(RuntimeError, match="no longer the current pending turn"):
        main(args)
    assert not (slot / "RESULT_CAPSULE.json").exists()

    status.write_text(json.dumps({
        "status": "AWAITING_AGENT_TURN",
        "pending_slot": {"slot_id": slot.name, "slot_dir": str(slot), "role": "executor", "cycle_id": "ag-test"},
    }), encoding="utf-8")
    assert main(args) == 0
    cap = ledger.load_verified_result(slot)
    assert cap["intent_sha256"] == original_intent
    assert cap["execution_provenance"] == "LIVE_CODEX_SLOT_AGENT"
    assert cap["subagent_conversation_id"] == "codex-test-session"
    assert main(args) == 0
    args[3] = "another-session"
    with pytest.raises(RuntimeError, match="already submitted by a different session"):
        main(args)


def test_restore_rejects_invalid_snapshot_and_different_existing_head(tmp_path):
    from pm_autonomous.core import Ledger

    snapshot = tmp_path / "events.jsonl"
    target = tmp_path / "restore.sqlite"
    with pytest.raises(ValueError):
        snapshot.write_text("{\n", encoding="utf-8")
        Ledger.restore_from_jsonl(snapshot, target)
    assert not target.exists()

    source = Ledger(tmp_path / "source.sqlite")
    try:
        head = source.add("FIXTURE", {"count": 1})
        source.export_jsonl(snapshot)
        restored = Ledger.restore_from_jsonl(snapshot, target)
        try:
            assert restored.verify() == head
        finally:
            restored.close()
        source.add("FIXTURE", {"count": 2})
        source.export_jsonl(snapshot)
        with pytest.raises(RuntimeError, match="existing ledger differs"):
            Ledger.restore_from_jsonl(snapshot, target)
        restored = Ledger(target)
        try:
            assert restored.verify() == head
        finally:
            restored.close()
    finally:
        source.close()


def test_backup_sqlite_includes_uncheckpointed_wal(tmp_path):
    from pm_autonomous.core import Ledger
    from pm_autonomous.drive_sync import _verified_sqlite_backup

    path = tmp_path / "registry/events.sqlite"
    source = Ledger(path)
    try:
        source.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        source.db.execute("PRAGMA wal_autocheckpoint=0")
        head = source.add("FIXTURE", {"wal": True})
        snapshot = path.with_name("events_snapshot.jsonl")
        source.export_jsonl(snapshot)
        assert path.with_name("events.sqlite-wal").stat().st_size > 0
        backup = _verified_sqlite_backup(tmp_path)
        restored = Ledger.restore_from_jsonl(snapshot, backup)
        try:
            assert restored.verify() == head
        finally:
            restored.close()
        source.add("FIXTURE", {"wal": "later"})
        with pytest.raises(RuntimeError, match="existing ledger differs"):
            _verified_sqlite_backup(tmp_path)
    finally:
        source.close()


def test_drive_upload_recovers_ambiguous_response_without_resending(tmp_path, monkeypatch):
    from pm_autonomous import drive_sync

    src = tmp_path / "fixture.json"
    src.write_bytes(b'{"fixture":true}')
    calls = []

    def transport(args):
        calls.append(args[:2])
        if args[:2] == ["mutate", "upload"]:
            raise RuntimeError("Connection interrupted after dispatch")
        if args[:2] == ["readonly", "download"]:
            Path(args[-1]).write_bytes(src.read_bytes())
            return ""
        raise AssertionError(args)

    monkeypatch.setattr(drive_sync, "_run_gdrive", transport)
    kwargs = {"journal_dir": tmp_path / "journal"}
    with pytest.raises(RuntimeError, match="Connection interrupted"):
        drive_sync.upsert_file_in_folder("fixture-folder", src, folder_listing=[], **kwargs)
    with pytest.raises(RuntimeError, match="UNKNOWN_OUTCOME"):
        drive_sync.upsert_file_in_folder("fixture-folder", src, folder_listing=[], **kwargs)
    listing = [{"id": "fixture-id", "name": src.name}]
    result = drive_sync.upsert_file_in_folder("fixture-folder", src, folder_listing=listing, **kwargs)
    assert result["verified"] and result["readback_sha256"] == sha_file(src)
    assert calls == [["mutate", "upload"], ["readonly", "download"]]


def test_git_backup_checks_worktree_and_pushes_only_snapshot(tmp_path):
    from dataclasses import replace
    import subprocess
    from pm_autonomous.core import atomic_write_json
    from pm_autonomous.drive_sync import sync_research_snapshot_to_repo, sync_antigravity_to_local_drive

    paths = replace(_paths(tmp_path), repo_root=tmp_path / "repo")
    paths.repo_root.mkdir()
    remote = tmp_path / "remote.git"
    git = ["git", "-C", str(paths.repo_root)]
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    subprocess.run([*git, "init", "-b", paths.agent_branch], check=True, capture_output=True)
    subprocess.run([*git, "config", "user.name", "Synthetic fixture"], check=True)
    subprocess.run([*git, "config", "user.email", "fixture@example.invalid"], check=True)
    (paths.repo_root / "base.txt").write_text("baseline", encoding="utf-8")
    subprocess.run([*git, "add", "base.txt"], check=True)
    subprocess.run([*git, "commit", "-m", "Synthetic baseline"], check=True, capture_output=True)
    subprocess.run([*git, "remote", "add", "origin", str(remote)], check=True)
    atomic_write_json(paths.research_root / "state/STATUS.json", {"completed_cycles": 0})
    (paths.repo_root / "base.txt").write_text("pending edit", encoding="utf-8")
    subprocess.run([*git, "add", "base.txt"], check=True)
    with pytest.raises(RuntimeError, match="clean worktree and index"):
        sync_research_snapshot_to_repo(paths)
    assert not (paths.repo_root / "research_snapshots").exists()
    assert subprocess.check_output([*git, "show", ":base.txt"]) == b"pending edit"
    subprocess.run([*git, "commit", "-m", "Synthetic editor commit"], check=True, capture_output=True)
    result = sync_research_snapshot_to_repo(paths)
    assert result["committed"] and result["pushed"]
    assert result["git_head"] == result["remote_head"]
    files = subprocess.check_output([*git, "show", "--format=", "--name-only", "HEAD"], text=True).splitlines()
    assert files and all(path.startswith("research_snapshots/antigravity/") for path in files)

    cm_drive = tmp_path / "ContraMamba-Research"
    with pytest.raises(RuntimeError, match="ContraMamba Drive namespace"):
        sync_antigravity_to_local_drive(paths, cm_drive)
    assert not cm_drive.exists()


def test_resolve_research_python_and_torch_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = get_platform_adapter()
    info = resolve_research_python(adapter=adapter, require_torch=True)
    assert Path(info["python_exe"]).exists()
    assert info["torch_version"]

    # Simulate an interpreter where torch cannot be imported
    monkeypatch.setattr(
        "subprocess.run",
        lambda *a, **kw: type("P", (), {"returncode": 1, "stdout": "", "stderr": "ModuleNotFoundError: No module named 'torch'"})(),
    )
    with pytest.raises(RuntimeError, match="^ENVIRONMENT_MISMATCH:research_python_dependencies_unavailable:") as error:
        resolve_research_python(preferred=sys.executable, adapter=adapter, require_torch=True)
    assert "ModuleNotFoundError: No module named 'torch'" in str(error.value)


def test_run_research_source_writes_heartbeat_and_logs_stall(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    paths.ensure_dirs()
    inp = tmp_path / "inp.json"
    inp.write_text('{"x": 1}\n', encoding="utf-8")
    out = tmp_path / "out.json"
    hb_path = paths.research_root / "state/HEARTBEAT.json"

    # Normal run writes HEARTBEAT.json and succeeds
    ok_src = (
        "import hashlib, json, pathlib, sys, time\n"
        "raw = pathlib.Path(sys.argv[1]).read_bytes()\n"
        "h = hashlib.sha256(raw).hexdigest()\n"
        "time.sleep(0.35)\n"
        "(pathlib.Path(sys.argv[3]) / 'ckpt.txt').write_text('ok', encoding='utf-8')\n"
        "print(json.dumps({'input_sha256': h, 'metrics': {'ok': 1.0}}))\n"
    )
    res = run_research_source(
        source=ok_src,
        input_path=inp,
        output_path=out,
        work_dir=tmp_path / "w_ok",
        artifacts_dir=tmp_path / "art_ok",
        repo_root=paths.repo_root,
        baseline_root=paths.baseline_root,
        adapter=get_platform_adapter(),
        heartbeat_interval=0.1,
        heartbeat_path=hb_path,
        error_log_root=paths.research_root,
    )
    assert res["metrics"]["ok"] == 1.0
    assert hb_path.exists()
    assert (tmp_path / "w_ok/HEARTBEAT.json").exists()

    # Silent hang triggers stall_timeout and records logs/errors.jsonl
    hang_src = (
        "import time\n"
        "time.sleep(10.0)\n"
    )
    with pytest.raises(RuntimeError, match="RESEARCH_STALLED"):
        run_research_source(
            source=hang_src,
            input_path=inp,
            output_path=tmp_path / "out_hang.json",
            work_dir=tmp_path / "w_hang",
            artifacts_dir=tmp_path / "art_hang",
            repo_root=paths.repo_root,
            baseline_root=paths.baseline_root,
            adapter=get_platform_adapter(),
            timeout=15,
            stall_timeout=1,
            heartbeat_interval=0.2,
            heartbeat_path=hb_path,
            error_log_root=paths.research_root,
        )
    err_log = paths.research_root / "logs/errors.jsonl"
    assert err_log.exists()
    assert "RESEARCH_STALLED" in err_log.read_text(encoding="utf-8")


def test_subagent_timeout_heartbeat_exemption_and_bounded_retry(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    bootstrap_workspace(paths)
    now_box = [time.time()]
    backend = AntigravitySubagentBackend(
        paths.research_root,
        slot_timeout_seconds=1.0,
        max_slot_attempts=3,
        clock=lambda: now_box[0],
    )
    job_dir = paths.research_root / "experiments/ag-test-retry/roles/director"
    ctx = {
        "goal": {"objective": "test"},
        "memory": {"revisions": 0},
        "baseline_commit": paths.baseline_commit,
    }

    # Attempt 1 pauses in AwaitingAgentTurn
    with pytest.raises(AwaitingAgentTurn) as w1:
        backend.director_turn(job_dir, ctx)
    slot1 = w1.value.slot_dir

    # Active heartbeat prevents timeout even past initial window
    backend.slots.record_heartbeat(slot1, stage="WORKING", progress={"step": 1})
    now_box[0] += 0.5
    timed_out, _ = backend.slots.is_timed_out(slot1, now=now_box[0])
    assert timed_out is False

    # Advance clock >1.0s past heartbeat -> allocates fresh Attempt 2 slot
    now_box[0] += 5.0

    with pytest.raises(AwaitingAgentTurn) as w2:
        backend.director_turn(job_dir, ctx)
    slot2 = w2.value.slot_dir
    assert slot2 != slot1
    assert (slot1 / "FAILURE.json").exists()
    assert json.loads((slot1 / "FAILURE.json").read_text(encoding="utf-8"))["category"] == "SUBAGENT_TIMEOUT"

    # Simulate stale slot2 -> allocates fresh Attempt 3 slot
    backend.slots.record_failure(slot2, category="SUBAGENT_TIMEOUT", message="stalled attempt 2")
    with pytest.raises(AwaitingAgentTurn) as w3:
        backend.director_turn(job_dir, ctx)
    slot3 = w3.value.slot_dir
    assert slot3 not in (slot1, slot2)

    # Simulate stale slot3 -> bounded retry limit reached (max_slot_attempts=3)
    backend.slots.record_failure(slot3, category="SUBAGENT_TIMEOUT", message="stalled attempt 3")
    with pytest.raises(RuntimeError, match="subagent_max_attempts_exceeded"):
        backend.director_turn(job_dir, ctx)


def test_authority_gate_cross_platform_path_resolution(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    bootstrap_workspace(paths)
    reg_p = paths.research_root / "authority/AUTHORITY_REGISTRY.json"
    reg = json.loads(reg_p.read_text(encoding="utf-8"))
    # Rewrite Windows paths to Linux VM style paths while preserving SHA-256
    for src in reg["sources"]:
        p = str(src["path"]).replace("\\", "/")
        if "/v101-a5c9713/" in p:
            src["path"] = "/home/antigravity/pm_workspace/baselines/v101-a5c9713/" + p.split("/v101-a5c9713/", 1)[1]
        elif "/research/" in p:
            src["path"] = "/home/antigravity/pm_ag_workspace/research/" + p.split("/research/", 1)[1]
    reg_p.write_text(json.dumps(reg) + "\n", encoding="utf-8")

    AuthorityGate(paths).verify_sources()


def test_local_drive_sync_sha256_verified(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    bootstrap_workspace(paths)
    once_write_json(paths.research_root / "state/STATUS.json", {"status": "IDLE", "stage": "DIRECTOR", "completed_cycles": 0})
    drive_root = tmp_path / "DriveMirror"
    receipt = sync_antigravity_to_drive(paths, drive_research_root=drive_root, stage_label="TEST_SYNC", include_code_snapshot=False)
    assert receipt["all_sha256_verified"] is True
    assert sha_file(drive_root / "TaskQueue/antigravity/STATUS.json") == sha_file(paths.research_root / "state/STATUS.json")
    assert (drive_root / "AntigravityContinuous/BACKUP_MANIFEST.json").is_file()


def test_verify_research_agreement_ignores_wall_clock_timing_only() -> None:
    contract = {
        "trainable_modules": ["sgd_head"],
        "frozen_modules": ["sparse_net"],
        "forbidden_gradient_paths": ["sparse_net<-loss"],
        "update_rule": "adamw",
        "verification_method": "max_abs_delta_audit",
        "no_new_gradient_justifies_single_optimizer": False,
    }
    audit = {
        "contract_satisfied": True,
        "update_rule": "adamw",
        "modules": {
            "sgd_head": {"trainable": True, "frozen": False, "max_abs_delta": 0.1, "updated": True},
            "sparse_net": {
                "trainable": False,
                "frozen": True,
                "pre_sha256": "aaa",
                "post_sha256": "aaa",
                "max_abs_delta": 0.0,
                "updated": False,
            },
        },
    }
    ex = {
        "gradient_ownership_audit": audit,
        "metrics": {"mean_recall": 0.75, "mean_wall_seconds": 9.3, "wall_seconds_total": 194.1},
    }
    rev = {
        "gradient_ownership_audit": audit,
        "metrics": {"mean_recall": 0.75, "mean_wall_seconds": 7.9, "wall_seconds_total": 172.8},
    }
    receipt = verify_research_agreement(
        executor_result=ex,
        reviewer_result=rev,
        contract=contract,
        training=True,
        new_gradient=False,
    )
    assert receipt["agreed_keys"] == ["mean_recall"]
    assert set(receipt["timing_keys_excluded"]) == {"mean_wall_seconds", "wall_seconds_total"}

    bad_rev = {
        "gradient_ownership_audit": audit,
        "metrics": {"mean_recall": 0.50, "mean_wall_seconds": 7.9},
    }
    with pytest.raises(RuntimeError, match="research_metric_mismatch:\\['mean_recall'\\]"):
        verify_research_agreement(
            executor_result=ex,
            reviewer_result=bad_rev,
            contract=contract,
            training=True,
            new_gradient=False,
        )


def test_progressing_run_exceeding_300s_is_not_killed(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    paths.ensure_dirs()
    inp = tmp_path / "inp_long.json"
    inp.write_text('{"x": 1}\n', encoding="utf-8")
    out = tmp_path / "out_long.json"

    # Script emits genuine semantic steps into PROGRESS.json across >350s simulated clock.
    src = (
        "import hashlib, json, pathlib, sys, time\n"
        "raw = pathlib.Path(sys.argv[1]).read_bytes()\n"
        "h = hashlib.sha256(raw).hexdigest()\n"
        "wd = pathlib.Path.cwd()\n"
        "for step in range(1, 13):\n"
        "    tmp = wd / 'PROGRESS.json.tmp'\n"
        "    tmp.write_text(json.dumps({'stage': 'TRAIN', 'arm': 'a1', 'seed': 1, 'step': step, 'updated_at': time.time()}), encoding='utf-8')\n"
        "    tmp.replace(wd / 'PROGRESS.json')\n"
        "    time.sleep(0.06)\n"
        "(pathlib.Path(sys.argv[3]) / 'done.txt').write_text('ok', encoding='utf-8')\n"
        "print(json.dumps({'input_sha256': h, 'metrics': {'ok': 1.0}}))\n"
    )
    t_box = [0.0]

    def _advancing_clock() -> float:
        return t_box[0]

    def _fast_sleep(dt: float) -> None:
        t_box[0] += 32.0
        time.sleep(0.05)

    res = run_research_source(
        source=src,
        input_path=inp,
        output_path=out,
        work_dir=tmp_path / "w_long",
        artifacts_dir=tmp_path / "art_long",
        repo_root=paths.repo_root,
        baseline_root=paths.baseline_root,
        adapter=get_platform_adapter(),
        stall_timeout=240.0,
        spin_timeout=240.0,
        heartbeat_interval=0.1,
        require_torch=False,
        clock=_advancing_clock,
        sleep_fn=_fast_sleep,
    )
    assert res["metrics"]["ok"] == 1.0
    exec_doc = json.loads((tmp_path / "w_long/EXECUTION.json").read_text(encoding="utf-8"))
    assert exec_doc["elapsed_seconds"] > 300.0
    assert exec_doc["timed_out_reason"] is None
    assert exec_doc["substantive_progress_count"] >= 4


def test_timestamp_only_heartbeat_does_not_bypass_runaway_guard(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    paths.ensure_dirs()
    inp = tmp_path / "inp_spin.json"
    inp.write_text('{"x": 1}\n', encoding="utf-8")

    # CPU-active loop updating ONLY timestamp in PROGRESS.json while step/unit stay frozen.
    spin_src = (
        "import json, pathlib, time\n"
        "wd = pathlib.Path.cwd()\n"
        "for i in range(500):\n"
        "    (wd / 'PROGRESS.json').write_text(json.dumps({'stage': 'TRAIN', 'step': 1, 'updated_at': time.time() + i}), encoding='utf-8')\n"
        "    s = sum(k * k for k in range(3000))\n"
        "    time.sleep(0.04)\n"
    )
    with pytest.raises(RuntimeError, match="RESEARCH_RUNAWAY_LOOP"):
        run_research_source(
            source=spin_src,
            input_path=inp,
            output_path=tmp_path / "out_spin.json",
            work_dir=tmp_path / "w_spin",
            artifacts_dir=tmp_path / "art_spin",
            repo_root=paths.repo_root,
            baseline_root=paths.baseline_root,
            adapter=get_platform_adapter(),
            stall_timeout=30.0,
            spin_timeout=1.8,
            heartbeat_interval=0.1,
            error_log_root=paths.research_root,
            require_torch=False,
        )
    exec_doc = json.loads((tmp_path / "w_spin/EXECUTION.json").read_text(encoding="utf-8"))
    assert "RESEARCH_RUNAWAY_LOOP" in exec_doc["timed_out_reason"]
    assert exec_doc["heartbeat_only_updates_ignored"] >= 1


def test_sharded_units_exceed_300s_resume_verified_and_protect_tampering(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    paths.ensure_dirs()
    inp = tmp_path / "inp_shard.json"
    inp.write_text(json.dumps({"dev_seeds": [101, 202]}), encoding="utf-8")

    unit_src = (
        "import hashlib, json, pathlib, sys, time\n"
        "raw = pathlib.Path(sys.argv[1]).read_bytes()\n"
        "u_inp = json.loads(raw.decode('utf-8'))\n"
        "h = hashlib.sha256(raw).hexdigest()\n"
        "arm = u_inp['target_arm']\n"
        "seed = int(u_inp['target_seed'])\n"
        "wd = pathlib.Path.cwd()\n"
        "for step in (1, 2):\n"
        "    (wd / 'PROGRESS.json').write_text(json.dumps({'stage': f'S{step}', 'arm': arm, 'seed': seed, 'step': step}), encoding='utf-8')\n"
        "    time.sleep(0.05)\n"
        "art = pathlib.Path(sys.argv[3]) / f'seed_{seed}_{arm}.json'\n"
        "art.write_text(json.dumps({'arm': arm, 'seed': seed, 'val': seed * 0.01}), encoding='utf-8')\n"
        "print(json.dumps({'input_sha256': h, 'metrics': {'val': seed * 0.01}, 'raw_artifacts': {art.name: str(art)}}))\n"
    )
    units = [
        {"arm": "arm_a", "seed": 101, "init_signature": "cold:101"},
        {"arm": "arm_a", "seed": 202, "init_signature": "cold:202"},
        {"arm": "arm_b", "seed": 101, "init_signature": "cold:101"},
        {"arm": "arm_b", "seed": 202, "init_signature": "cold:202"},
    ]

    t_box = [0.0]

    def _unit_clock() -> float:
        return t_box[0]

    def _unit_sleep(dt: float) -> None:
        t_box[0] += 35.0
        time.sleep(0.03)

    def _agg(records, meta):
        return {
            "metrics": {"mean_val": round(sum(r["result"]["metrics"]["val"] for r in records) / len(records), 4)},
            "units_count": len(records),
        }

    # Run partial first 2 units, then resume remaining 2 units with cumulative wall > 300s without aborting.
    res_part = run_sharded_research_units(
        units=units[:2],
        source=unit_src,
        input_path=inp,
        work_dir=tmp_path / "w_shard",
        artifacts_dir=tmp_path / "art_shard",
        repo_root=paths.repo_root,
        baseline_root=paths.baseline_root,
        adapter=get_platform_adapter(),
        aggregate_fn=_agg,
        require_torch=False,
        clock=_unit_clock,
        sleep_fn=_unit_sleep,
    )
    assert res_part["sharded_execution_summary"]["executed_units"] == 2
    assert res_part["sharded_execution_summary"]["total_executed_wall_seconds"] > 100.0

    res_full = run_sharded_research_units(
        units=units,
        source=unit_src,
        input_path=inp,
        output_path=tmp_path / "SHARDED_OUT.json",
        work_dir=tmp_path / "w_shard",
        artifacts_dir=tmp_path / "art_shard",
        repo_root=paths.repo_root,
        baseline_root=paths.baseline_root,
        adapter=get_platform_adapter(),
        aggregate_fn=_agg,
        require_torch=False,
        clock=_unit_clock,
        sleep_fn=_unit_sleep,
    )
    summary = res_full["sharded_execution_summary"]
    assert summary["total_units"] == 4
    assert summary["reused_verified_units"] == 2
    assert summary["executed_units"] == 2
    assert t_box[0] > 300.0

    # Tamper one completed artifact: ONLY that unit must fail hash verification and re-execute.
    tampered_art = tmp_path / "art_shard/seed_101_arm_a.json"
    tampered_art.write_text('{"tampered": true}', encoding="utf-8")
    res_reverify = run_sharded_research_units(
        units=units,
        source=unit_src,
        input_path=inp,
        work_dir=tmp_path / "w_shard",
        artifacts_dir=tmp_path / "art_shard",
        repo_root=paths.repo_root,
        baseline_root=paths.baseline_root,
        adapter=get_platform_adapter(),
        aggregate_fn=_agg,
        require_torch=False,
    )
    assert res_reverify["sharded_execution_summary"]["reused_verified_units"] == 3
    assert res_reverify["sharded_execution_summary"]["executed_units"] == 1


def test_budget_exceeded_diagnostic_classification_and_immutable_proposal() -> None:
    proposal = {
        "hypothesis_id": "H-TEST-BUDGET",
        "budget_ceiling": {"preregistered_budget_seconds": 220.0},
        "verification_domain": "HYBRID",
        "initialization_regime": "COLD_START",
        "external_knowledge_transfer": False,
        "prior_knowledge_inventory": {"k": "v"},
        "selection_rationale": {"k": "v"},
    }
    snap_before = digest(proposal)
    audit = evaluate_budget_compliance(proposal=proposal, actual_wall_seconds=340.5)
    assert digest(proposal) == snap_before  # Preregistered proposal budget remains strictly immutable.
    assert audit["preregistered_budget_seconds"] == 220.0
    assert audit["budget_exceeded"] is True
    assert audit["execution_classification"] == "DIAGNOSTIC_BUDGET_EXCEEDED"
    assert audit["retroactive_success_prohibited"] is True

    # Over-budget diagnostic run must NOT be retroactively promoted to CONFIRMED / DISCOVERY even under VERIFIED_RESEARCH.
    base_interp = {
        "assessment": "CONFIRMED",
        "interpretation": "x",
        "counterexamples": ["none"],
        "theory_update": "u",
        "next_experiment": "n",
        "limitations": ["budget"],
        "scientific_question": "q",
        "prior_knowledge_inventory": "inv",
        "hypothesis_origin": "EXTERNAL_RESEARCH_AGENT",
        "core_generated_discoveries": "none",
        "competing_explanations": "h1 vs h0",
        "theory_comparison_basis": {"equivalent_explanatory_power": False},
        "functional_capability_tested": "C_competing_hypothesis_discrimination",
        "causal_evidence": {"internal_model_interventions": ["a"], "environment_interventions": ["b"]},
        "novel_prediction_evidence": "pred",
        "formal_verification_evidence": "formal",
        "falsification_result": "budget exceeded",
        "capability_progress": "diag",
        "information_gain": "high",
        "compute_and_interaction_cost": "340.5s",
        "next_research_implications": "re-run within budget",
        "cycle_outcome_classification": "VERIFIED_SCIENTIFIC_DISCOVERY",
        "discovery_tier": "INDEPENDENT_REDISCOVERY",
    }
    with pytest.raises(RuntimeError, match="non_verified_review_claimed_confirmed"):
        validate_p18_critic_output(
            base_interp,
            proposal=proposal,
            reviewer_verdict="VERIFIED_RESEARCH",
            budget_audit=audit,
        )

