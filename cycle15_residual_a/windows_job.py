"""Win32 Job Object probe for an isolated, cooperative synthetic process tree."""
import argparse
import ctypes as c
from ctypes import wintypes as t
import json
import os
from pathlib import Path
import subprocess
import sys
import time

if os.name == "nt":
    import _winapi

    kernel = c.WinDLL("kernel32", use_last_error=True)
    for name, args, result in [
        ("CreateJobObjectW", (t.LPVOID, t.LPCWSTR), t.HANDLE),
        ("SetInformationJobObject", (t.HANDLE, c.c_int, t.LPVOID, t.DWORD), t.BOOL),
        ("QueryInformationJobObject", (t.HANDLE, c.c_int, t.LPVOID, t.DWORD, t.LPVOID), t.BOOL),
        ("AssignProcessToJobObject", (t.HANDLE, t.HANDLE), t.BOOL),
        ("TerminateJobObject", (t.HANDLE, t.UINT), t.BOOL),
        ("OpenProcess", (t.DWORD, t.BOOL, t.DWORD), t.HANDLE),
        ("IsProcessInJob", (t.HANDLE, t.HANDLE, c.POINTER(t.BOOL)), t.BOOL),
        ("TerminateProcess", (t.HANDLE, t.UINT), t.BOOL),
        ("ResumeThread", (t.HANDLE,), t.DWORD),
        ("CloseHandle", (t.HANDLE,), t.BOOL),
    ]:
        fn = getattr(kernel, name)
        fn.argtypes, fn.restype = args, result


class BasicLimits(c.Structure):
    _fields_ = [("process_time", c.c_longlong), ("job_time", c.c_longlong),
                ("flags", t.DWORD), ("min_ws", c.c_size_t), ("max_ws", c.c_size_t),
                ("active_processes", t.DWORD), ("affinity", c.c_size_t),
                ("priority", t.DWORD), ("scheduling", t.DWORD)]


class ExtendedLimits(c.Structure):
    _fields_ = [("basic", BasicLimits), ("io_counters", c.c_ulonglong * 6),
                ("memory", c.c_size_t * 4)]


class Accounting(c.Structure):
    _fields_ = [(field, c.c_longlong) for field in ("user", "kernel", "period_user", "period_kernel")]
    _fields_ += [(field, t.DWORD) for field in ("faults", "total", "active", "terminated")]


def checked(value):
    if not value:
        raise c.WinError(c.get_last_error())
    return value


def write_once(path, value):
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, sort_keys=True)
        out.flush()
        os.fsync(out.fileno())


def launch(job, command, root):
    process, thread, pid, _ = _winapi.CreateProcess(
        sys.executable, subprocess.list2cmdline(command), None, None, False,
        0x00000004 | subprocess.CREATE_NO_WINDOW, None, str(root), subprocess.STARTUPINFO())
    try:
        checked(kernel.AssignProcessToJobObject(job, process))
        if kernel.ResumeThread(thread) == 0xFFFFFFFF:
            raise c.WinError(c.get_last_error())
    except BaseException:
        _winapi.TerminateProcess(process, 125)
        _winapi.CloseHandle(process)
        raise
    finally:
        _winapi.CloseHandle(thread)
    return process, pid


def sample(job):
    accounting = Accounting()
    checked(kernel.QueryInformationJobObject(job, 1, c.byref(accounting), c.sizeof(accounting), None))
    return {"cpu_seconds": (accounting.user + accounting.kernel) / 10_000_000,
            "active": accounting.active, "processes": accounting.total,
            "user_100ns": accounting.user, "kernel_100ns": accounting.kernel}


def kill_member(job, pid):
    handle = checked(kernel.OpenProcess(0x0001 | 0x1000, False, pid))
    try:
        member = t.BOOL()
        checked(kernel.IsProcessInJob(handle, job, c.byref(member)))
        if not member.value:
            raise ValueError("refusing to terminate a process outside this fixture job")
        checked(kernel.TerminateProcess(handle, 125))
    finally:
        kernel.CloseHandle(handle)


def drain(job, process):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        total = sample(job)
        if total["active"] == 0:
            return total
        # The accounting API may retain a terminated association while a handle exists.
        if process is not None and _winapi.WaitForSingleObject(process, 0) == 0:
            exit_code = _winapi.GetExitCodeProcess(process)
            _winapi.CloseHandle(process)
            process = None
            return drain(job, None) | {"parent_exit": exit_code, "parent_handle_closed": True}
        time.sleep(0.01)
    raise TimeoutError("job did not report zero active processes")


def run(root, scenario, cpu_limit=160, wall_limit=160):
    if os.name != "nt":
        raise OSError("Windows Job Objects required")
    started_wall, started_cpu = time.monotonic(), time.process_time()
    root.mkdir()
    intent = {"scope": "SYNTHETIC_PROCESS_TREE_ONLY", "scenario": scenario,
              "cpu_limit": cpu_limit, "wall_limit": wall_limit}
    write_once(root / "INTENT.json", intent)
    scratch = root / "scratch"
    scratch.mkdir()
    job = checked(kernel.CreateJobObjectW(None, None))
    process = None
    try:
        limits = ExtendedLimits()
        limits.basic.flags = 0x2000  # KILL_ON_JOB_CLOSE; no breakaway flags.
        checked(kernel.SetInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits)))
        fixture = Path(__file__).with_name("job_fixture.py")
        process, pid = launch(job, [sys.executable, "-I", "-S", "-B", str(fixture), scenario], scratch)
        last, survivor, fault_kill, parent_exit, before_kill = None, None, False, None, None
        crossings = {}
        while True:
            now = sample(job)
            elapsed = time.monotonic() - started_wall
            cpu = now["cpu_seconds"] + time.process_time() - started_cpu
            if cpu >= cpu_limit:
                crossings["cpu"] = cpu
            if elapsed >= wall_limit:
                crossings["wall"] = elapsed
            if crossings:
                checked(kernel.TerminateJobObject(job, 124))
                break
            if process is not None and _winapi.WaitForSingleObject(process, 0) == 0:
                parent_exit = _winapi.GetExitCodeProcess(process)
                _winapi.CloseHandle(process)
                process = None
            if now["active"] == 0:
                break
            if not fault_kill and scenario in ("kill_child", "kill_parent", "before_receipt"):
                marker = scratch / ("PRE_RECEIPT" if scenario == "before_receipt" else "GRANDCHILD_TICK")
                if marker.exists():
                    victim = int((scratch / "CHILD").read_text()) if scenario == "kill_child" else pid
                    kill_member(job, victim)
                    before_kill = now
                    fault_kill = True
            if ((fault_kill or (scenario == "orphan" and parent_exit is not None)) and scenario != "before_receipt"
                    and (scratch / "GRANDCHILD_TICK").exists()):
                tick = (scratch / "GRANDCHILD_TICK").stat().st_mtime_ns
                if last is None:
                    last = tick
                elif tick != last:
                    survivor = now
                    checked(kernel.TerminateJobObject(job, 125))
                    break
            time.sleep(0.01 if wall_limit < 3 else 0.025)
        if process is not None:
            _winapi.WaitForSingleObject(process, 5000)
            parent_exit = _winapi.GetExitCodeProcess(process)
            _winapi.CloseHandle(process)
            process = None
        terminal = drain(job, None)
        measurement = "UNRECOVERED" if scenario == "missing_cpu" else "RECOVERED"
        part = None if measurement == "UNRECOVERED" else terminal["cpu_seconds"]
        controller_cpu = time.process_time() - started_cpu
        total = None if part is None else part + controller_cpu
        elapsed = time.monotonic() - started_wall
        receipt_path = scratch / "COMPLETE.json"
        completion = (receipt_path.is_file() and json.loads(receipt_path.read_bytes()).get("completed") is True)
        if total is not None and total >= cpu_limit:
            crossings.setdefault("cpu", total)
        if elapsed >= wall_limit:
            crossings.setdefault("wall", elapsed)
        status = ("BUDGET_FAILURE" if crossings else "UNKNOWN_OUTCOME" if not completion
                  else "INDETERMINATE_MEASUREMENT" if total is None else "VALID_PASS")
        # The missing-CPU case injects absence at the final evidence handoff.
        # Prior samples cannot certify the complete interval.
        if part is None:
            terminal = {"processes": terminal["processes"], "active": terminal["active"]}
        result = {"intent": intent, "status": status, "execution_started": True, "parent_exit": parent_exit,
                  "completion_receipt": completion, "cpu_measurement": measurement, "tree_cpu": part,
                  "controller_cpu_until_terminal_sample": controller_cpu, "total_cpu": total,
                  "wall_until_terminal_sample": elapsed, "crossings": crossings, "job_terminal": terminal,
                  "before_forced_kill": before_kill, "survivor_after_stop": survivor,
                  "receipt_phase_reached": (scratch / "PRE_RECEIPT").exists()}
        write_once(root / "METER.json", result)
        return result
    finally:
        if process is not None:
            _winapi.CloseHandle(process)
        kernel.CloseHandle(job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("scenario", choices=("normal", "kill_child", "kill_parent", "orphan", "before_receipt",
                                              "missing_cpu", "cpu_limit", "wall_limit", "supervisor_death"))
    args = parser.parse_args()
    print(json.dumps(run(args.path.resolve(), args.scenario)))


if __name__ == "__main__":
    main()
