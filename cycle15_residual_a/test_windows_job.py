"""Real process kills with an external Job Object owner on Windows."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from .windows_job import run

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Win32 Job Object harness required")


@pytest.mark.parametrize("scenario,status,receipt", [
    ("normal", "VALID_PASS", True), ("kill_child", "UNKNOWN_OUTCOME", False),
    ("kill_parent", "UNKNOWN_OUTCOME", False), ("orphan", "UNKNOWN_OUTCOME", False),
    ("before_receipt", "UNKNOWN_OUTCOME", False), ("missing_cpu", "INDETERMINATE_MEASUREMENT", True),
])
def test_scenarios(tmp_path, scenario, status, receipt, record_property):
    result = run(tmp_path / "isolated", scenario)
    record_property("probe_receipt", json.dumps(result, sort_keys=True))
    assert result["status"] == status
    assert result["completion_receipt"] is receipt
    assert result["job_terminal"]["active"] == 0
    # Win32 reports associations, which can include additional host/shim processes.
    assert result["job_terminal"]["processes"] >= 3
    assert all((tmp_path / "isolated" / "scratch" / role).is_file()
               for role in ("PARENT", "CHILD", "GRANDCHILD"))
    if scenario == "missing_cpu":
        assert result["total_cpu"] is None and result["tree_cpu"] is None
    else:
        assert result["tree_cpu"] > 0 and result["total_cpu"] >= result["tree_cpu"]
    if scenario in ("kill_parent", "kill_child", "orphan"):
        assert result["survivor_after_stop"]["active"] >= 1
    if scenario == "before_receipt":
        assert result["receipt_phase_reached"]
        assert result["parent_exit"] == 125
    if scenario == "orphan":
        assert result["parent_exit"] == 0


def test_refuse_same_intent_after_real_interruption(tmp_path, record_property):
    root = tmp_path / "isolated"
    stopped = run(root, "kill_parent")
    captured = (root / "INTENT.json").read_bytes(), (root / "METER.json").read_bytes()
    with pytest.raises(FileExistsError):
        run(root, "kill_parent")
    assert captured == ((root / "INTENT.json").read_bytes(), (root / "METER.json").read_bytes())
    record_property("probe_receipt", json.dumps({"status": stopped["status"], "unchanged": True,
                                                 "restart_refused": True}))


def test_kill_supervisor_and_verify_no_durable_cpu_receipt(tmp_path, record_property):
    import _winapi

    folder = tmp_path / "supervisor"
    command = [sys.executable, "-B", "-m", "cycle15_residual_a.windows_job", str(folder), "supervisor_death"]
    scratch = folder / "scratch"
    names = ("PARENT", "CHILD", "GRANDCHILD")
    processes = []
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as supervisor:
        try:
            deadline = time.monotonic() + 10
            while (not (scratch / "GRANDCHILD_TICK").is_file()
                   and supervisor.poll() is None and time.monotonic() < deadline):
                time.sleep(0.025)
            assert (scratch / "GRANDCHILD_TICK").exists()
            for mark in names:
                pid = int((scratch / mark).read_text())
                processes.append(_winapi.OpenProcess(0x00100000, False, pid))
            supervisor.kill()
            supervisor.communicate(timeout=5)
            assert all(_winapi.WaitForSingleObject(handle, 5000) == 0 for handle in processes)
            assert (folder / "INTENT.json").is_file()
            assert not (folder / "METER.json").exists() and not (scratch / "COMPLETE.json").exists()
            record_property("probe_receipt", json.dumps({"status": "UNKNOWN_OUTCOME", "cleanup_observed": True,
                          "durable_tree_cpu": None, "completion_receipt": False, "meter_receipt": False}))
        finally:
            if supervisor.poll() is None:
                supervisor.kill()
            for handle in processes:
                _winapi.CloseHandle(handle)


def test_live_limits_when_supplied(record_property):
    location = os.environ.get("C15_JOB_LIMIT_RECEIPTS")
    if not location:
        pytest.skip("160-second live receipts were not supplied")
    for mode in ("cpu", "wall"):
        receipt = json.loads((Path(location) / mode / "METER.json").read_bytes())
        intent = receipt["intent"]
        assert intent["cpu_limit"] == intent["wall_limit"] == 160
        assert set(receipt["crossings"]) == {mode}
        assert receipt["crossings"][mode] >= 160
        assert receipt["status"] == "BUDGET_FAILURE"
        assert receipt["job_terminal"]["active"] == 0
        if mode == "cpu":
            assert receipt["wall_until_terminal_sample"] < 160
            assert receipt["job_terminal"]["processes"] >= 3
        else:
            assert receipt["total_cpu"] < 160
        record_property(f"{mode}_receipt", json.dumps(receipt, sort_keys=True))
