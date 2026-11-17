"""Tests for Cycle 10 recovery fixes: Python/torch resolution, heartbeat, subagent timeout/retry, and local Drive sync."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import pytest

from pm_autonomous.adapters import get_platform_adapter
from pm_autonomous.core import AuthorityGate, RuntimePaths, once_write_json, sha_file
from pm_autonomous.drive_sync import sync_antigravity_to_drive
from pm_autonomous.engine import bootstrap_workspace
from pm_autonomous.research_runner import (
    resolve_research_python,
    run_research_source,
    verify_research_agreement,
)
from pm_autonomous.roles import AntigravitySubagentBackend
from pm_autonomous.slots import AwaitingAgentTurn, RoleSlotLedger
from pm_autonomous.supervisor import default_runtime_paths


def _paths(tmp_path: Path) -> RuntimePaths:
    d = default_runtime_paths()
    return RuntimePaths(
        research_root=tmp_path / "research",
        broker_root=tmp_path / "broker",
        workspaces_root=tmp_path / "workspaces",
        baseline_root=d.baseline_root,
        repo_root=Path(__file__).resolve().parents[2],
    )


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
    with pytest.raises(RuntimeError, match="ENVIRONMENT_MISMATCH:torch_unavailable_in_executor_env"):
        resolve_research_python(preferred=sys.executable, adapter=adapter, require_torch=True)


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
