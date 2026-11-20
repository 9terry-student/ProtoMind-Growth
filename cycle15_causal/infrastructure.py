"""Opt-in synthetic trust and broker-bound Windows probe. No official entry point."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from cycle15_residual_a import windows_job as job
from cycle15_residual_a.trust import stage_one
from pm_autonomous.adapters.windows import WindowsAdapter
from pm_autonomous.broker import ResourceBroker

SIGNING_NAMESPACE = "protomind-c15-synthetic"  # Separate from approvals and custody.


def verify_and_stage(raw, signature, allowed_signers, principal, pin, contract, *staging):
    """Pin and signer policy are verifier inputs obtained outside the bundle."""
    verify = subprocess.run(["ssh-keygen", "-Y", "verify", "-f", str(allowed_signers), "-I", principal,
                             "-n", SIGNING_NAMESPACE, "-s", str(signature)], input=raw,
                            capture_output=True, timeout=10)
    if verify.returncode:
        raise ValueError("signature rejected by the selected trust anchor")
    return stage_one(raw, pin, contract, *staging)


def broker_fixture(root, *, kill_supervisor):
    """The outer guardian survives inner supervisor termination and owns its whole Job tree."""
    if os.name != "nt":
        raise OSError("Windows Job Objects required")
    root.mkdir()
    started_cpu = time.process_time()
    scenario = "supervisor_death" if kill_supervisor else "normal"
    child_root = root/"inner"
    base = Path.cwd()
    broker = ResourceBroker(root/"broker.sqlite", WindowsAdapter())
    outer = job.checked(job.kernel.CreateJobObjectW(None, None))
    process = None
    lease = None
    try:
        limits = job.ExtendedLimits()
        limits.basic.flags = 0x2000
        job.checked(job.kernel.SetInformationJobObject(outer, 9, job.c.byref(limits), job.c.sizeof(limits)))
        snapshot = broker.adapter.process_snapshot()
        lease = broker.acquire(resource="cpu", observation={"available": True, "fixture_only": True},
                               estimate=1.0, agent_id="c15-synthetic-guardian", snapshot=snapshot)
        job.write_once(root/"GUARDIAN_INTENT.json", {"scope": "SYNTHETIC_ONLY", "lease": lease, "scenario": scenario})
        process, pid = job.launch(outer, [sys.executable, "-B", "-m", "cycle15_residual_a.windows_job",
                                          str(child_root), scenario], base)
        if kill_supervisor:
            marker = child_root/"scratch"/"GRANDCHILD_TICK"
            deadline = time.monotonic()+15
            while not marker.is_file() and time.monotonic() < deadline:
                if job._winapi.WaitForSingleObject(process, 0) == 0:
                    raise RuntimeError("inner supervisor exited before the fault point")
                time.sleep(0.02)
            if not marker.is_file():
                raise TimeoutError("fault point was not reached")
            job.kill_member(outer, pid)
        if job._winapi.WaitForSingleObject(process, 15000) != 0:
            raise TimeoutError("inner supervisor did not exit")
        code = job._winapi.GetExitCodeProcess(process)
        job._winapi.CloseHandle(process)
        process = None
        terminal = job.drain(outer, None)
        guardian_cpu = time.process_time()-started_cpu
        accounted = terminal["cpu_seconds"]+guardian_cpu
        inner_meter = child_root/"METER.json"
        status = "UNKNOWN_OUTCOME" if kill_supervisor else json.loads(inner_meter.read_bytes())["status"]
        receipt = {"scope": "SYNTHETIC_BROKER_AND_NESTED_JOB_ONLY", "status": status, "lease": lease,
                   "inner_exit": code, "inner_meter_exists": inner_meter.is_file(), "job": terminal,
                   "guardian_cpu_until_sample": guardian_cpu, "accounted_cpu_until_sample": accounted,
                   "excluded": ["Win32 snapshot subprocess CPU", "guardian terminal persistence and broker release CPU"],
                   "relaunch_allowed": False}
        # Publish a complete, flushed receipt while the guardian survives. No combined transaction with the broker.
        temp_path = root/"METER.tmp"
        job.write_once(temp_path, receipt)
        temp_path.rename(root/"GUARDIAN_METER.json")
        broker.release(lease, actual=accounted)
        lease = None
        return receipt
    finally:
        if process is not None:
            job._winapi.CloseHandle(process)
        job.kernel.CloseHandle(outer)
        if lease is not None:
            broker.release(lease)  # Unknown is represented by NULL on this synthetic failure path.
        broker.close()
