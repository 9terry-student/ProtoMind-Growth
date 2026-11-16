"""Tests for ResourceBroker: 30:70 fairness, idle borrowing, dead-owner child check,
OBSERVED vs SIMULATED accounting separation, and remote Kaggle duplicate blocking.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from pm_autonomous.adapters import LinuxAdapter, ProcessInfo
from pm_autonomous.broker import ResourceBroker, choose_project_share


def test_weighted_30_70_fairness_and_idle_borrowing() -> None:
    # Mechanism gets 30, prototype gets 70 -> prototype at 50/70=0.714 vs mechanism 30/30=1.0 -> prototype chosen
    chosen, reason = choose_project_share({"mechanism": 30.0, "prototype": 50.0}, {"mechanism": True, "prototype": True})
    assert chosen == "prototype" and reason == "WEIGHTED_FAIR_30_70"

    # Mechanism underutilized at 10/30=0.33 vs prototype 70/70=1.0 -> mechanism chosen
    chosen, _ = choose_project_share({"mechanism": 10.0, "prototype": 70.0}, {"mechanism": True, "prototype": True})
    assert chosen == "mechanism"

    # Idle borrowing when mechanism has no demand
    chosen, reason = choose_project_share(
        {"mechanism": 0.0, "prototype": 80.0},
        {"mechanism": False, "prototype": True},
        idle_borrowing=True,
    )
    assert chosen == "prototype" and reason == "IDLE_BORROWED"

    # Reservation ceiling blocks when idle borrowing is disabled
    chosen, reason = choose_project_share(
        {"mechanism": 0.0, "prototype": 75.0},
        {"mechanism": False, "prototype": True},
        reserved={"mechanism": 30.0},
        idle_borrowing=False,
    )
    assert chosen is None and reason == "RESERVED_CAPACITY_HELD"

    # Unknown NEVER becomes zero
    chosen, reason = choose_project_share({"mechanism": None, "prototype": 10.0}, {"mechanism": True, "prototype": True})
    assert chosen is None and reason == "UNKNOWN_TELEMETRY"


def test_broker_lease_mutual_exclusion_and_dead_owner_child_check(tmp_path: Path) -> None:
    adapter = LinuxAdapter()
    broker = ResourceBroker(tmp_path / "leases.sqlite", adapter)
    snap = {
        1000: ProcessInfo(pid=1000, ppid=1, born="t0"),
        1001: ProcessInfo(pid=1001, ppid=1000, born="t1"),
        2000: ProcessInfo(pid=2000, ppid=1, born="t2"),
    }
    lid = broker.acquire(
        resource="cpu",
        observation={"available": True},
        estimate=25.0,
        pid=1000,
        snapshot=snap,
        telemetry_mode="SIMULATED",
    )
    # Active lease prevents duplicate acquisition
    with pytest.raises(RuntimeError, match="WAIT_RESOURCE:active lease"):
        broker.acquire(
            resource="cpu",
            observation={"available": True},
            estimate=10.0,
            pid=2000,
            snapshot=snap,
            telemetry_mode="SIMULATED",
        )

    # Parent 1000 died, BUT child 1001 is still alive -> recover MUST NOT release lease!
    snap_child_alive = {
        1001: ProcessInfo(pid=1001, ppid=1000, born="t1"),
        2000: ProcessInfo(pid=2000, ppid=1, born="t2"),
    }
    assert broker.recover(snapshot=snap_child_alive) == []

    # Now both parent and child are gone -> safe recovery
    snap_all_dead = {2000: ProcessInfo(pid=2000, ppid=1, born="t2")}
    assert broker.recover(snapshot=snap_all_dead) == [lid]
    broker.close()


def test_broker_separates_observed_vs_simulated_and_blocks_duplicate_remote_intent(tmp_path: Path) -> None:
    adapter = LinuxAdapter()
    broker = ResourceBroker(tmp_path / "leases.sqlite", adapter)
    pid = os.getpid()
    snap = {pid: ProcessInfo(pid=pid, ppid=1, born="now")}

    lid_obs = broker.acquire(
        resource="cpu", observation={"available": True}, estimate=12.0, pid=pid, snapshot=snap, telemetry_mode="OBSERVED"
    )
    broker.release(lid_obs, actual=10.0, telemetry_mode="OBSERVED")

    lid_sim = broker.acquire(
        resource="cpu", observation={"available": True}, estimate=999.0, pid=pid, snapshot=snap, telemetry_mode="SIMULATED"
    )
    broker.release(lid_sim, actual=999.0, telemetry_mode="SIMULATED")

    assert broker.observed_usage_by_project("cpu", telemetry_mode="OBSERVED")["prototype"] == 10.0
    assert broker.observed_usage_by_project("cpu", telemetry_mode="SIMULATED")["prototype"] == 999.0

    intent_file = tmp_path / "SUBMISSION_INTENT.json"
    broker.register_remote_intent(
        intent_key="ag:run1:user/pm-ag-job1",
        resource="kaggle",
        agent_id="antigravity",
        kernel_ref="user/pm-ag-job1",
        payload={"run_id": "run1"},
        intent_file=intent_file,
    )
    with pytest.raises(RuntimeError, match="DUPLICATE_REMOTE_INTENT"):
        broker.register_remote_intent(
            intent_key="ag:run1:user/pm-ag-job1",
            resource="kaggle",
            agent_id="antigravity",
            kernel_ref="user/pm-ag-job1",
            payload={"run_id": "run1"},
        )
    broker.close()
