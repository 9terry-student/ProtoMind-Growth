"""End-to-end autonomous loop, fault-injection, checkpoint stop/resume, and reviewer mismatch tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pm_autonomous.core import Ledger, RuntimePaths, atomic_write_json
from pm_autonomous.engine import AntigravityResearchEngine, bootstrap_workspace
from pm_autonomous.roles import AntigravityAutonomousBackend, SimulatedTestProviderBackend
from pm_autonomous.supervisor import run_continuous_loop


def _paths(tmp_path: Path) -> RuntimePaths:
    from pm_autonomous.supervisor import default_runtime_paths
    d = default_runtime_paths()
    return RuntimePaths(
        research_root=tmp_path / "research",
        broker_root=tmp_path / "broker",
        workspaces_root=tmp_path / "workspaces",
        baseline_root=d.baseline_root,
        repo_root=Path(__file__).resolve().parents[2],
    )


def test_fault_injection_quota_unknown_outcome_and_review_mismatch(tmp_path: Path) -> None:
    for fault, expected_status in (
        ("CODEX_QUOTA", "CODEX_QUOTA"),
        ("ORDINARY_USAGE_DENIED", "ORDINARY_USAGE_DENIED"),
        ("UNKNOWN_OUTCOME", "UNKNOWN_OUTCOME"),
        ("REVIEW_MISMATCH", "INTEGRITY_FAILURE"),
    ):
        p = _paths(tmp_path / fault)
        bootstrap_workspace(p)
        eng = AntigravityResearchEngine(p, backend=SimulatedTestProviderBackend(fault_mode=fault))
        with pytest.raises(RuntimeError, match=expected_status):
            eng.run_single_cycle()
        status = json.loads((p.research_root / "state/STATUS.json").read_text(encoding="utf-8"))
        assert status["status"] == expected_status
        assert status["completed_cycles"] == 0


def test_stop_at_checkpoint_and_resume_with_jsonl_ledger_recovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pm_autonomous.adapters import CpuObservation, get_platform_adapter

    p = _paths(tmp_path)
    bootstrap_workspace(p)
    adapter = get_platform_adapter()
    monkeypatch.setattr(
        adapter,
        "observe_cpu",
        lambda: CpuObservation(available=True, host_cpu_percent=12.0, free_ram_kib=4194304, policy="test"),
    )
    eng = AntigravityResearchEngine(p, adapter=adapter, backend=AntigravityAutonomousBackend())

    # Run 1 cycle
    rec1 = eng.run_single_cycle()
    assert rec1["port_id"] == "v101_event_summary_v1"

    # Simulate STOP_REQUEST -> loop stops cleanly before starting cycle 2
    atomic_write_json(p.research_root / "state/STOP_REQUEST.json", {"reason": "test_stop"})
    res = run_continuous_loop(eng, max_cycles=5, poll_interval_seconds=0.0)
    assert res["status"] == "STOPPED"

    # Remove SQLite db and verify Ledger seamlessly restores from events_snapshot.jsonl!
    for f in (p.research_root / "registry").glob("events.sqlite*"):
        f.unlink()
    (p.research_root / "state/STOP_REQUEST.json").unlink()

    rec2 = eng.run_single_cycle()
    assert rec2["port_id"] == "v101_regime_interference_v1"
    ledger = Ledger(p.research_root / "registry/events.sqlite")
    assert len(ledger.records("CYCLE_COMPLETED")) == 2
    ledger.close()
