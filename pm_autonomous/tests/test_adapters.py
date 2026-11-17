"""Tests for OS-specific adapters (Linux real + Windows unit-mocked)."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from pm_autonomous.adapters import LinuxAdapter, WindowsAdapter, get_platform_adapter


def test_linux_adapter_host_lock_exclusive(tmp_path: Path) -> None:
    if os.name == "nt":
        pytest.skip("LinuxAdapter uses POSIX fcntl")
    adapter = LinuxAdapter()
    lock_file = tmp_path / "controller.lock"
    with adapter.host_lock(lock_file):
        with pytest.raises(RuntimeError, match="ALREADY_RUNNING"):
            with adapter.host_lock(lock_file):
                pass
    # Re-acquirable after release
    with adapter.host_lock(lock_file):
        assert lock_file.exists()


def test_linux_adapter_process_snapshot_and_cpu() -> None:
    if os.name == "nt":
        pytest.skip("LinuxAdapter requires /proc")
    adapter = LinuxAdapter()
    snap = adapter.process_snapshot()
    pid = os.getpid()
    assert pid in snap
    assert snap[pid].ppid == os.getppid()
    assert snap[pid].born

    obs = adapter.observe_cpu()
    assert obs.host_cpu_percent is not None
    assert obs.free_ram_kib is not None
    assert 0.0 <= obs.host_cpu_percent <= 100.0
    env = adapter.isolated_subprocess_env()
    assert env["CUDA_VISIBLE_DEVICES"] == "-1"
    assert env["OMP_NUM_THREADS"] == "1"


def test_windows_adapter_mocked_powershell(monkeypatch: pytest.MonkeyPatch) -> None:
    win = WindowsAdapter()

    def fake_run(cmd, **_kwargs):
        joined = " ".join(cmd)
        if "Win32_Process " in joined:
            return SimpleNamespace(returncode=0, stdout='[{"pid":101,"ppid":1,"born":"133000"}]')
        return SimpleNamespace(returncode=0, stdout="22.5\n8388608\n")

    monkeypatch.setattr("subprocess.run", fake_run)
    snap = win.process_snapshot()
    assert snap[101].born == "133000"
    obs = win.observe_cpu()
    assert obs.available is True
    assert obs.host_cpu_percent == 22.5
    assert obs.free_ram_kib == 8388608


def test_factory_selects_requested_platform() -> None:
    assert isinstance(get_platform_adapter("linux"), LinuxAdapter)
    assert isinstance(get_platform_adapter("windows"), WindowsAdapter)
