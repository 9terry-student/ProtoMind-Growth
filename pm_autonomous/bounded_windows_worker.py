"""Run a bounded Windows process tree, with no uncontained launch window."""

from contextlib import ExitStack
import ctypes as ct
from ctypes import wintypes as wt
from dataclasses import dataclass
import subprocess
import sys
import time

from .hypothesis_custody import native_library


class BasicLimit(ct.Structure):
    _fields_ = [("process_time", ct.c_int64), ("job_time", ct.c_int64), ("flags", wt.DWORD),
                ("min_working_set", ct.c_size_t), ("max_working_set", ct.c_size_t),
                ("active_limit", wt.DWORD), ("affinity", ct.c_size_t),
                ("priority", wt.DWORD), ("scheduling", wt.DWORD)]


class ExtendedLimit(ct.Structure):
    _fields_ = [("basic", BasicLimit), ("io", ct.c_uint64 * 6),
                ("process_memory", ct.c_size_t), ("job_memory", ct.c_size_t),
                ("peak_process", ct.c_size_t), ("peak_job", ct.c_size_t)]


class Accounting(ct.Structure):
    _fields_ = [("user", ct.c_int64), ("kernel", ct.c_int64),
                ("period_user", ct.c_int64), ("period_kernel", ct.c_int64),
                ("faults", wt.DWORD), ("processes", wt.DWORD),
                ("active", wt.DWORD), ("terminated", wt.DWORD)]


class StartupInfo(ct.Structure):
    _fields_ = [("size", wt.DWORD), ("reserved", wt.LPWSTR), ("desktop", wt.LPWSTR),
                ("title", wt.LPWSTR), ("coordinates", wt.DWORD * 8),
                ("show", wt.WORD), ("reserved_size", wt.WORD), ("reserved_bytes", ct.c_void_p),
                ("stdin", wt.HANDLE), ("stdout", wt.HANDLE), ("stderr", wt.HANDLE),
                ("attributes", ct.c_void_p)]


class ProcessInfo(ct.Structure):
    _fields_ = [("process", wt.HANDLE), ("thread", wt.HANDLE), ("pid", wt.DWORD), ("tid", wt.DWORD)]


@dataclass(frozen=True)
class Limits:
    cpu_seconds: float
    wall_seconds: float
    memory_bytes: int


def _api(kernel, name, result, *arguments):
    method = getattr(kernel, name)
    method.restype = result
    method.argtypes = list(arguments)
    return method


def _checked(result):
    if not result:
        raise ct.WinError(ct.get_last_error())
    return result


# The deadline process owns a Job handle and an actual controller process
# handle. It can terminate the job while the controller is suspended or dead.
_WALL_ENFORCER = """
import ctypes
import math
import sys
import time
from ctypes import wintypes

job, controller = map(int, sys.argv[1:3])
deadline = float(sys.argv[3])
kernel = ctypes.WinDLL("kernel32", use_last_error=True)
wait = kernel.WaitForSingleObject
wait.argtypes = (wintypes.HANDLE, wintypes.DWORD)
wait.restype = wintypes.DWORD
terminate = kernel.TerminateJobObject
terminate.argtypes = (wintypes.HANDLE, wintypes.UINT)
terminate.restype = wintypes.BOOL
milliseconds = max(0, math.ceil((deadline - time.monotonic()) * 1000))
status = wait(controller, milliseconds)
if not terminate(job, 124 if status == 258 else 126):
    raise ctypes.WinError(ctypes.get_last_error())
"""


def _start_wall_enforcer(job, deadline):
    import _winapi

    controller = _winapi.GetCurrentProcess()
    inherited = []
    try:
        for handle in (job, controller):
            inherited.append(_winapi.DuplicateHandle(controller, handle, controller, 0, True, 2))
        startup = subprocess.STARTUPINFO(lpAttributeList={"handle_list": inherited})
        return subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c", _WALL_ENFORCER,
                                 *(str(handle) for handle in inherited), str(deadline)],
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                startupinfo=startup, creationflags=subprocess.CREATE_NO_WINDOW, close_fds=True)
    finally:
        for handle in inherited:
            _winapi.CloseHandle(handle)


def _close_enforcer(enforcer):
    if enforcer.poll() is None:
        enforcer.kill()
    enforcer.wait(timeout=2)


def run_job(command, cwd, limits, stop, start_guard):
    """Measure aggregate user+kernel CPU, including already exited descendants."""
    if not (0 < limits.cpu_seconds <= limits.wall_seconds and limits.memory_bytes > 0):
        raise ValueError("invalid worker resource ceilings")
    kernel = native_library()
    pointer, handle, dword, boolean = ct.c_void_p, wt.HANDLE, wt.DWORD, wt.BOOL
    close = _api(kernel, "CloseHandle", boolean, handle)
    set_info = _api(kernel, "SetInformationJobObject", boolean, handle, ct.c_int, pointer, dword)
    query = _api(kernel, "QueryInformationJobObject", boolean, handle, ct.c_int, pointer, dword, pointer)
    terminate = _api(kernel, "TerminateJobObject", boolean, handle, wt.UINT)
    wait = _api(kernel, "WaitForSingleObject", dword, handle, dword)
    initialize = _api(kernel, "InitializeProcThreadAttributeList", boolean, pointer, dword, dword, pointer)
    update = _api(kernel, "UpdateProcThreadAttribute", boolean, pointer, dword, ct.c_size_t, pointer,
                  ct.c_size_t, pointer, pointer)
    delete = _api(kernel, "DeleteProcThreadAttributeList", None, pointer)
    create_process = _api(kernel, "CreateProcessW", boolean, wt.LPCWSTR, wt.LPWSTR, pointer, pointer,
                          boolean, dword, pointer, wt.LPCWSTR, pointer, pointer)
    exit_code = _api(kernel, "GetExitCodeProcess", boolean, handle, pointer)
    make_port = _api(kernel, "CreateIoCompletionPort", handle, handle, handle, ct.c_size_t, dword)
    notification = _api(kernel, "GetQueuedCompletionStatus", boolean, handle, pointer, pointer, pointer, dword)
    resume = _api(kernel, "ResumeThread", dword, handle)
    create_job = _api(kernel, "CreateJobObjectW", handle, pointer, wt.LPCWSTR)
    affinity = _api(kernel, "GetProcessAffinityMask", boolean, handle, pointer, pointer)
    current = _api(kernel, "GetCurrentProcess", handle)()
    available, system = ct.c_size_t(), ct.c_size_t()
    _checked(affinity(current, ct.byref(available), ct.byref(system)))
    # One logical CPU bounds accumulated scheduler-tick overshoot for the entire tree.
    enforced_cpu = limits.cpu_seconds - .035
    if enforced_cpu <= 0:
        raise ValueError("CPU ceiling below Windows telemetry resolution")
    with ExitStack() as stack:
        job = _checked(create_job(None, None))
        stack.callback(close, job)
        port = _checked(make_port(ct.c_void_p(-1), None, 0, 1))
        stack.callback(close, port)
        association = (ct.c_void_p * 2)(1, port)
        _checked(set_info(job, 7, ct.byref(association), ct.sizeof(association)))
        policy = ExtendedLimit()
        # The kernel enforces job user time and aggregate committed memory.
        # The watchdog additionally includes kernel CPU time and handles allocation failures.
        policy.basic.flags = 0x4 | 0x8 | 0x10 | 0x100 | 0x200 | 0x400 | 0x2000
        policy.basic.active_limit = 8
        policy.basic.job_time = int(enforced_cpu * 10_000_000)
        policy.basic.affinity = available.value & -available.value
        policy.job_memory = policy.process_memory = limits.memory_bytes
        _checked(set_info(job, 9, ct.byref(policy), ct.sizeof(policy)))

        size = ct.c_size_t()
        initialize(None, 1, 0, ct.byref(size))
        attributes = ct.create_string_buffer(size.value)
        _checked(initialize(attributes, 1, 0, ct.byref(size)))
        stack.callback(delete, attributes)
        jobs = (handle * 1)(job)
        # PROC_THREAD_ATTRIBUTE_JOB_LIST binds the process before its first instruction.
        _checked(update(attributes, 0, 0x2000D, jobs, ct.sizeof(jobs), None, None))
        startup = StartupInfo()
        startup.size = ct.sizeof(startup)
        startup.attributes = ct.addressof(attributes)
        process = ProcessInfo()
        args = ct.create_unicode_buffer(subprocess.list2cmdline(command))
        start = time.monotonic()
        with start_guard():
            stop.check()
            enforcer = _start_wall_enforcer(job, start + limits.wall_seconds)
            stack.callback(_close_enforcer, enforcer)
            # EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW | CREATE_SUSPENDED
            _checked(create_process(command[0], args, None, None, False, 0x08080004, None,
                                    str(cwd), ct.byref(startup), ct.byref(process)))
            stack.callback(close, process.process)
            stack.callback(close, process.thread)
            try:
                stop.check()
                if time.monotonic() >= start + limits.wall_seconds or enforcer.poll() is not None:
                    raise RuntimeError("WAIT_RESOURCE:worker deadline elapsed before resume")
                if resume(process.thread) == 0xFFFFFFFF:
                    raise ct.WinError(ct.get_last_error())
            except BaseException:
                _checked(terminate(job, 125))
                if wait(process.process, 2000) != 0:
                    raise RuntimeError("UNKNOWN_OUTCOME: suspended worker exit unconfirmed")
                raise

        account = Accounting()

        def sample():
            _checked(query(job, 1, ct.byref(account), ct.sizeof(account), None))
            return (account.user + account.kernel) / 10_000_000

        reason = None
        while True:
            cpu = sample()
            if stop.exists():
                reason = "STOPPED"
            elif cpu >= enforced_cpu:
                reason = "CPU_LIMIT"
            elif time.monotonic() >= start + limits.wall_seconds:
                reason = "WALL_LIMIT"
            elif enforcer.poll() is not None and account.active:
                reason = "WALL_ENFORCER_EXIT"
            message, key, value = dword(), ct.c_size_t(), pointer()
            while notification(port, ct.byref(message), ct.byref(key), ct.byref(value), 0):
                if message.value in (9, 10):
                    reason = reason or "MEMORY_LIMIT"
                elif message.value == 1:
                    reason = reason or "CPU_LIMIT"
            if reason:
                _checked(terminate(job, 125))
                break
            if not account.active:
                break
            time.sleep(.005)

        if wait(process.process, 2000) != 0:
            raise RuntimeError("UNKNOWN_OUTCOME: Windows worker termination unconfirmed")
        reap_deadline = time.monotonic() + 2
        while True:
            cpu = sample()
            if account.active == 0:
                break
            if time.monotonic() >= reap_deadline:
                raise RuntimeError("UNKNOWN_OUTCOME: worker descendants have not exited")
            time.sleep(.005)
        rc = dword()
        _checked(exit_code(process.process, ct.byref(rc)))
        _checked(query(job, 9, ct.byref(policy), ct.sizeof(policy), None))
        if rc.value == 124 and reason in (None, "WALL_ENFORCER_EXIT"):
            reason = "WALL_LIMIT"
        return {"reason": reason or ("COMPLETED" if rc.value == 0 else "WORKER_FAILED"),
                "pid": process.pid, "returncode": rc.value, "processes": account.processes,
                "cpu_seconds": cpu, "wall_seconds": time.monotonic() - start,
                "peak_committed_bytes": policy.peak_job}
