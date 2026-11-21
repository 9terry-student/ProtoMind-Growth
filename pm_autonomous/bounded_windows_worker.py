"""Run a bounded Windows process tree, with no uncontained launch window."""

from contextlib import ExitStack, nullcontext
import ctypes as ct
from ctypes import wintypes as wt
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .hypothesis_custody import native_library, pin_path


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
    cpu_seconds: float | None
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


def start_job(command, cwd, limits, stop, start_guard=None, *, env=None, streams=()):
    """Start a supervisor which is the only process that ever opens the Job."""
    import _winapi
    import msvcrt

    current = _winapi.GetCurrentProcess()
    with ExitStack() as stack:
        inherited = []
        # The supervisor only needs to wait on the controller process.
        controller = _winapi.DuplicateHandle(current, current, current, 0x100000, True, 0)
        inherited.append(controller)
        stack.callback(_winapi.CloseHandle, controller)
        for stream in streams:
            handle = _winapi.DuplicateHandle(current, msvcrt.get_osfhandle(stream.fileno()), current, 0, True, 2)
            inherited.append(handle)
            stack.callback(_winapi.CloseHandle, handle)
        paths = getattr(stop, "paths", None)
        if not paths and isinstance(stop, Path) and stop.with_name("operator-stop.lock").is_file():
            paths = (stop,)
        settings = json.dumps({
            "command": list(map(str, command)), "cwd": str(cwd), "limits": vars(limits),
            "paths": list(map(str, paths or ((stop,) if isinstance(stop, Path) else ()))),
            "cooperative": bool(paths), "controller": controller, "streams": inherited[1:],
            "deadline": time.monotonic() + limits.wall_seconds,
        })
        startup = subprocess.STARTUPINFO(lpAttributeList={"handle_list": inherited})
        bootstrap = ("import sys; from pathlib import Path; "
                     "sys.path.insert(0, str(Path(sys.argv.pop(1)))); "
                     "from pm_autonomous.bounded_windows_worker import supervise; supervise()")
        with start_guard() if start_guard else nullcontext():
            if hasattr(stop, "check"):
                stop.check()
            elif stop is not None and stop.exists():
                raise RuntimeError("STOPPED:operator stop requested")
            return subprocess.Popen(
                [sys.executable, "-I", "-S", "-B", "-c", bootstrap,
                 str(Path(__file__).resolve().parent.parent), settings],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                startupinfo=startup, creationflags=subprocess.CREATE_NO_WINDOW, close_fds=True, env=env,
            )


def finish_job(supervisor, timeout):
    try:
        stdout, stderr = supervisor.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        supervisor.kill()
        supervisor.communicate(timeout=2)
        raise RuntimeError("UNKNOWN_OUTCOME:supervisor deadline without tree exit receipt") from exc
    if supervisor.returncode:
        detail = stderr.decode("utf-8", errors="replace")[-1500:]
        raise RuntimeError(f"UNKNOWN_OUTCOME:supervisor exit {supervisor.returncode}: {detail}")
    receipt = json.loads(stdout)
    if type(receipt.get("active_processes")) is not int or receipt["active_processes"] != 0:
        raise RuntimeError("UNKNOWN_OUTCOME:worker descendants have not exited")
    return receipt


def run_job(command, cwd, limits, stop, start_guard, *, env=None, streams=()):
    if hasattr(stop, "check"):
        stop.check()
    supervisor = start_job(command, cwd, limits, stop, start_guard, env=env, streams=streams)
    try:
        return finish_job(supervisor, limits.wall_seconds + 4)
    finally:
        if supervisor.poll() is None:
            supervisor.kill()
            supervisor.wait(timeout=2)


def supervise():
    """Helper entry point. No Job handle is inherited or duplicated."""
    from .adapters import get_platform_adapter
    from .hypothesis_custody import CombinedStop, Custody

    settings = json.loads(sys.argv[1])
    paths = tuple(map(Path, settings["paths"]))
    with ExitStack() as stack:
        stop = (CombinedStop(get_platform_adapter(), Custody(stack), paths[0], paths[-1])
                if settings["cooperative"] else None)
        # Keep the image pinned in the supervisor as well. A controller exit
        # can close its handles while CreateProcess is in progress here.
        stack.enter_context(pin_path(Path(settings["command"][0])))
        result = _run_owned_job(
            settings["command"], settings["cwd"], Limits(**settings["limits"]), paths,
            stop.boundary if stop else nullcontext, settings["controller"], settings["streams"],
            settings["deadline"],
        )
    print(json.dumps(result), flush=True)


def _run_owned_job(command, cwd, limits, paths, start_guard, controller, streams, deadline):
    """Measure user and kernel CPU, including already exited descendants."""
    if (limits.wall_seconds <= 0 or limits.memory_bytes <= 0 or
            (limits.cpu_seconds is not None and not 0 < limits.cpu_seconds <= limits.wall_seconds)):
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
    # Sampled aggregate CPU can overshoot. The native timer covers user mode only.
    enforced_cpu = None if limits.cpu_seconds is None else limits.cpu_seconds - .035
    if enforced_cpu is not None and enforced_cpu <= 0:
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
        policy.basic.flags = 0x8 | 0x100 | 0x200 | 0x400 | 0x2000
        policy.basic.active_limit = 16
        if enforced_cpu is not None:
            policy.basic.flags |= 0x4 | 0x10
            policy.basic.job_time = int(enforced_cpu * 10_000_000)
            policy.basic.affinity = available.value & -available.value
        policy.job_memory = policy.process_memory = limits.memory_bytes
        _checked(set_info(job, 9, ct.byref(policy), ct.sizeof(policy)))

        size = ct.c_size_t()
        attribute_count = 2 if streams else 1
        initialize(None, attribute_count, 0, ct.byref(size))
        attributes = ct.create_string_buffer(size.value)
        _checked(initialize(attributes, attribute_count, 0, ct.byref(size)))
        stack.callback(delete, attributes)
        jobs = (handle * 1)(job)
        # PROC_THREAD_ATTRIBUTE_JOB_LIST binds the process before its first instruction.
        _checked(update(attributes, 0, 0x2000D, jobs, ct.sizeof(jobs), None, None))
        startup = StartupInfo()
        startup.size = ct.sizeof(startup)
        startup.attributes = ct.addressof(attributes)
        if streams:
            inherited = (handle * len(streams))(*streams)
            _checked(update(attributes, 0, 0x20002, inherited, ct.sizeof(inherited), None, None))
            startup.coordinates[7] = 0x100  # STARTF_USESTDHANDLES
            startup.stdin, startup.stdout, startup.stderr = streams
        process = ProcessInfo()
        args = ct.create_unicode_buffer(subprocess.list2cmdline(command))
        start = deadline - limits.wall_seconds

        def cancellation():
            if wait(controller, 0) != 258:
                return "CONTROLLER_EXIT"
            if any(path.exists() or path.is_symlink() for path in paths):
                return "STOPPED"
            if time.monotonic() >= deadline:
                return "WALL_LIMIT"
            return None

        with start_guard():
            if reason := cancellation():
                return {"reason": reason, "returncode": None, "active_processes": 0,
                        "supervisor_pid": os.getpid()}
            # EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW | CREATE_SUSPENDED
            _checked(create_process(command[0], args, None, None, bool(streams), 0x08080004, None,
                                    str(cwd), ct.byref(startup), ct.byref(process)))
            for inherited_handle in streams:
                close(inherited_handle)
            stack.callback(close, process.process)
            stack.callback(close, process.thread)
            reason = cancellation()
            if reason is None and resume(process.thread) == 0xFFFFFFFF:
                raise ct.WinError(ct.get_last_error())

        account = Accounting()

        def sample():
            _checked(query(job, 1, ct.byref(account), ct.sizeof(account), None))
            return (account.user + account.kernel) / 10_000_000

        while True:
            cpu = sample()
            reason = reason or cancellation()
            if reason is None and account.active and wait(process.process, 0) == 0:
                reason = "DESCENDANTS_AFTER_PARENT_EXIT"
            if reason is None and enforced_cpu is not None and cpu >= enforced_cpu:
                reason = "CPU_LIMIT"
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
        return {"reason": reason or ("COMPLETED" if rc.value == 0 else "WORKER_FAILED"),
                "pid": process.pid, "supervisor_pid": os.getpid(), "returncode": rc.value,
                "processes": account.processes, "active_processes": account.active,
                "cpu_user_100ns": account.user, "cpu_kernel_100ns": account.kernel,
                "cpu_seconds": cpu, "wall_seconds": time.monotonic() - start,
                "peak_committed_bytes": policy.peak_job}
