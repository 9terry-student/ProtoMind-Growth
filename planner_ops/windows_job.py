"""Standalone Windows Job Object supervisor for bounded Planner role execution.

Zero imports from pm_autonomous or b107d3f. Enforces:
- Exclusive Job ownership in an isolated -I -S -B supervisor process
- Atomic PROC_THREAD_ATTRIBUTE_JOB_LIST + CREATE_SUSPENDED + CREATE_NO_WINDOW
- Executable read-only pinning during launch (anti-TOCTOU)
- KILL_ON_JOB_CLOSE, ACTIVE_PROCESS_LIMIT, PROCESS_MEMORY & JOB_MEMORY
- Kernel JOB_TIME + user+kernel CPU watchdog + wall-clock deadline
- Stream byte-size cap enforcement inside the supervisor
- Controller-exit termination + STOP-marker cancellation before & during execution
- Verified active_processes == 0 tree-exit receipt
"""

from __future__ import annotations

from contextlib import ExitStack
import ctypes as ct
from ctypes import wintypes as wt
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .runtime_pins import load_kernel32, pin_readonly_file


class BasicLimitInformation(ct.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ct.c_int64),
        ("PerJobUserTimeLimit", ct.c_int64),
        ("LimitFlags", wt.DWORD),
        ("MinimumWorkingSetSize", ct.c_size_t),
        ("MaximumWorkingSetSize", ct.c_size_t),
        ("ActiveProcessLimit", wt.DWORD),
        ("Affinity", ct.c_size_t),
        ("PriorityClass", wt.DWORD),
        ("SchedulingClass", wt.DWORD),
    ]


class ExtendedLimitInformation(ct.Structure):
    _fields_ = [
        ("BasicLimitInformation", BasicLimitInformation),
        ("IoInfo", ct.c_uint64 * 6),
        ("ProcessMemoryLimit", ct.c_size_t),
        ("JobMemoryLimit", ct.c_size_t),
        ("PeakProcessMemoryUsed", ct.c_size_t),
        ("PeakJobMemoryUsed", ct.c_size_t),
    ]


class BasicAccountingInformation(ct.Structure):
    _fields_ = [
        ("TotalUserTime", ct.c_int64),
        ("TotalKernelTime", ct.c_int64),
        ("ThisPeriodTotalUserTime", ct.c_int64),
        ("ThisPeriodTotalKernelTime", ct.c_int64),
        ("TotalPageFaultCount", wt.DWORD),
        ("TotalProcesses", wt.DWORD),
        ("ActiveProcesses", wt.DWORD),
        ("TotalTerminatedProcesses", wt.DWORD),
    ]


class StartupInfoExW(ct.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("lpReserved", wt.LPWSTR),
        ("lpDesktop", wt.LPWSTR),
        ("lpTitle", wt.LPWSTR),
        ("dwX", wt.DWORD),
        ("dwY", wt.DWORD),
        ("dwXSize", wt.DWORD),
        ("dwYSize", wt.DWORD),
        ("dwXCountChars", wt.DWORD),
        ("dwYCountChars", wt.DWORD),
        ("dwFillAttribute", wt.DWORD),
        ("dwFlags", wt.DWORD),
        ("wShowWindow", wt.WORD),
        ("cbReserved2", wt.WORD),
        ("lpReserved2", ct.c_void_p),
        ("hStdInput", wt.HANDLE),
        ("hStdOutput", wt.HANDLE),
        ("hStdError", wt.HANDLE),
        ("lpAttributeList", ct.c_void_p),
    ]


class ProcessInformation(ct.Structure):
    _fields_ = [
        ("hProcess", wt.HANDLE),
        ("hThread", wt.HANDLE),
        ("dwProcessId", wt.DWORD),
        ("dwThreadId", wt.DWORD),
    ]


@dataclass(frozen=True)
class JobLimits:
    cpu_seconds: float | None
    wall_seconds: float
    memory_bytes: int
    active_process_limit: int = 16
    max_stream_bytes: int | None = None


def _bind(kernel, name, restype, *argtypes):
    fn = getattr(kernel, name)
    fn.restype = restype
    fn.argtypes = list(argtypes)
    return fn


def _check(result):
    if not result:
        raise ct.WinError(ct.get_last_error())
    return result


def start_bounded_job(
    command: list[str],
    cwd: Path,
    limits: JobLimits,
    stop_paths: tuple[Path, ...],
    *,
    env: dict[str, str] | None = None,
    streams: tuple = (),
    stream_paths: tuple[Path, ...] = (),
) -> subprocess.Popen:
    """Spawn an isolated supervisor process that solely owns the Windows Job Object."""
    import _winapi
    import msvcrt

    for sp in stop_paths:
        if sp.exists() or sp.is_symlink():
            raise RuntimeError("STOPPED: stop marker exists before supervisor launch")

    current = _winapi.GetCurrentProcess()
    with ExitStack() as stack:
        inherited: list[int] = []
        # SYNCHRONIZE (0x100000) so supervisor detects controller death immediately.
        controller_handle = _winapi.DuplicateHandle(current, current, current, 0x100000, True, 0)
        inherited.append(controller_handle)
        stack.callback(_winapi.CloseHandle, controller_handle)
        for stream in streams:
            dup = _winapi.DuplicateHandle(current, msvcrt.get_osfhandle(stream.fileno()), current, 0, True, 2)
            inherited.append(dup)
            stack.callback(_winapi.CloseHandle, dup)

        payload = json.dumps({
            "command": [str(a) for a in command],
            "cwd": str(cwd),
            "limits": asdict(limits),
            "stop_paths": [str(p) for p in stop_paths],
            "stream_paths": [str(p) for p in stream_paths],
            "controller": controller_handle,
            "streams": inherited[1:],
            "deadline": time.monotonic() + limits.wall_seconds,
        })
        startup = subprocess.STARTUPINFO(lpAttributeList={"handle_list": inherited})
        repo_parent = str(Path(__file__).resolve().parent.parent)
        bootstrap = (
            "import sys; sys.path.insert(0, sys.argv.pop(1)); "
            "from planner_ops.windows_job import _supervise_main; _supervise_main()"
        )
        return subprocess.Popen(
            [sys.executable, "-I", "-S", "-B", "-c", bootstrap, repo_parent, payload],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            startupinfo=startup,
            creationflags=subprocess.CREATE_NO_WINDOW,
            close_fds=True,
            env=env,
        )


def finish_bounded_job(supervisor: subprocess.Popen, timeout: float) -> dict:
    try:
        stdout, stderr = supervisor.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        supervisor.kill()
        supervisor.communicate(timeout=2)
        raise RuntimeError("UNKNOWN_OUTCOME: supervisor deadline exceeded without tree exit receipt") from exc
    if supervisor.returncode != 0:
        detail = stderr.decode("utf-8", errors="replace")[-1500:]
        raise RuntimeError(f"UNKNOWN_OUTCOME: supervisor exited with {supervisor.returncode}: {detail}")
    receipt = json.loads(stdout.decode("utf-8"))
    if type(receipt.get("active_processes")) is not int or receipt["active_processes"] != 0:
        raise RuntimeError("UNKNOWN_OUTCOME: worker descendants still active after job termination")
    return receipt


def run_bounded_job(
    command: list[str],
    cwd: Path,
    limits: JobLimits,
    stop_paths: tuple[Path, ...],
    *,
    env: dict[str, str] | None = None,
    streams: tuple = (),
    stream_paths: tuple[Path, ...] = (),
) -> dict:
    supervisor = start_bounded_job(
        command, cwd, limits, stop_paths, env=env, streams=streams, stream_paths=stream_paths,
    )
    try:
        return finish_bounded_job(supervisor, limits.wall_seconds + 5.0)
    finally:
        if supervisor.poll() is None:
            supervisor.kill()
            supervisor.wait(timeout=2)


def _supervise_main() -> None:
    cfg = json.loads(sys.argv[1])
    limits = JobLimits(**cfg["limits"])
    stop_paths = tuple(Path(p) for p in cfg["stop_paths"])
    stream_paths = tuple(Path(p) for p in cfg["stream_paths"])
    with pin_readonly_file(Path(cfg["command"][0])):
        receipt = _run_owned_job(
            cfg["command"],
            Path(cfg["cwd"]),
            limits,
            stop_paths,
            stream_paths,
            cfg["controller"],
            cfg["streams"],
            cfg["deadline"],
        )
    print(json.dumps(receipt), flush=True)


def _run_owned_job(
    command: list[str],
    cwd: Path,
    limits: JobLimits,
    stop_paths: tuple[Path, ...],
    stream_paths: tuple[Path, ...],
    controller_handle: int,
    stream_handles: list[int],
    deadline: float,
) -> dict:
    if (
        limits.wall_seconds <= 0
        or limits.memory_bytes <= 0
        or limits.active_process_limit <= 0
        or (limits.cpu_seconds is not None and not (0 < limits.cpu_seconds <= limits.wall_seconds))
    ):
        raise ValueError("invalid JobLimits configuration")

    kernel = load_kernel32()
    ptr, hdl, dword, boolean = ct.c_void_p, wt.HANDLE, wt.DWORD, wt.BOOL
    close = _bind(kernel, "CloseHandle", boolean, hdl)
    create_job = _bind(kernel, "CreateJobObjectW", hdl, ptr, wt.LPCWSTR)
    set_info = _bind(kernel, "SetInformationJobObject", boolean, hdl, ct.c_int, ptr, dword)
    query_info = _bind(kernel, "QueryInformationJobObject", boolean, hdl, ct.c_int, ptr, dword, ptr)
    terminate_job = _bind(kernel, "TerminateJobObject", boolean, hdl, wt.UINT)
    wait_single = _bind(kernel, "WaitForSingleObject", dword, hdl, dword)
    init_attr = _bind(kernel, "InitializeProcThreadAttributeList", boolean, ptr, dword, dword, ptr)
    update_attr = _bind(
        kernel, "UpdateProcThreadAttribute", boolean, ptr, dword, ct.c_size_t, ptr, ct.c_size_t, ptr, ptr,
    )
    delete_attr = _bind(kernel, "DeleteProcThreadAttributeList", None, ptr)
    create_proc = _bind(
        kernel, "CreateProcessW", boolean,
        wt.LPCWSTR, wt.LPWSTR, ptr, ptr, boolean, dword, ptr, wt.LPCWSTR, ptr, ptr,
    )
    get_exit_code = _bind(kernel, "GetExitCodeProcess", boolean, hdl, ptr)
    create_iocp = _bind(kernel, "CreateIoCompletionPort", hdl, hdl, hdl, ct.c_size_t, dword)
    get_queued = _bind(kernel, "GetQueuedCompletionStatus", boolean, hdl, ptr, ptr, ptr, dword)
    resume_thread = _bind(kernel, "ResumeThread", dword, hdl)
    get_affinity = _bind(kernel, "GetProcessAffinityMask", boolean, hdl, ptr, ptr)
    get_current = _bind(kernel, "GetCurrentProcess", hdl)
    create_file = _bind(kernel, "CreateFileW", hdl, wt.LPCWSTR, dword, dword, ptr, dword, dword, hdl)
    get_file_size_ex = _bind(kernel, "GetFileSizeEx", boolean, hdl, ptr)

    def _live_file_size(p: Path) -> int:
        # Query actual live byte length via GetFileSizeEx (FILE_SHARE_READ|WRITE|DELETE)
        # so un-flushed NTFS writes cannot lag behind directory metadata.
        fh = create_file(str(p), 0x00000080, 0x7, None, 3, 0x80, None)
        if fh not in (0, None, ct.c_void_p(-1).value):
            try:
                sz = ct.c_int64()
                if get_file_size_ex(fh, ct.byref(sz)):
                    return int(sz.value)
            finally:
                close(fh)
        try:
            return p.stat().st_size
        except FileNotFoundError:
            return 0

    avail_mask, sys_mask = ct.c_size_t(), ct.c_size_t()
    _check(get_affinity(get_current(), ct.byref(avail_mask), ct.byref(sys_mask)))

    enforced_cpu = None if limits.cpu_seconds is None else limits.cpu_seconds - 0.035
    if enforced_cpu is not None and enforced_cpu <= 0:
        raise ValueError("CPU ceiling below Windows telemetry resolution")

    with ExitStack() as stack:
        job = _check(create_job(None, None))
        stack.callback(close, job)
        port = _check(create_iocp(ct.c_void_p(-1), None, 0, 1))
        stack.callback(close, port)
        assoc = (ct.c_void_p * 2)(1, port)
        _check(set_info(job, 7, ct.byref(assoc), ct.sizeof(assoc)))

        policy = ExtendedLimitInformation()
        # ACTIVE_PROCESS(0x8) | PROCESS_MEMORY(0x100) | JOB_MEMORY(0x200) | DIE_ON_UNHANDLED(0x400) | KILL_ON_JOB_CLOSE(0x2000)
        policy.BasicLimitInformation.LimitFlags = 0x8 | 0x100 | 0x200 | 0x400 | 0x2000
        policy.BasicLimitInformation.ActiveProcessLimit = limits.active_process_limit
        if enforced_cpu is not None:
            # JOB_TIME(0x4) | AFFINITY(0x10)
            policy.BasicLimitInformation.LimitFlags |= 0x4 | 0x10
            policy.BasicLimitInformation.PerJobUserTimeLimit = int(enforced_cpu * 10_000_000)
            policy.BasicLimitInformation.Affinity = avail_mask.value & -avail_mask.value
        policy.JobMemoryLimit = limits.memory_bytes
        policy.ProcessMemoryLimit = limits.memory_bytes
        _check(set_info(job, 9, ct.byref(policy), ct.sizeof(policy)))

        attr_size = ct.c_size_t()
        attr_count = 2 if stream_handles else 1
        init_attr(None, attr_count, 0, ct.byref(attr_size))
        attr_buf = ct.create_string_buffer(attr_size.value)
        _check(init_attr(attr_buf, attr_count, 0, ct.byref(attr_size)))
        stack.callback(delete_attr, attr_buf)

        job_array = (hdl * 1)(job)
        # PROC_THREAD_ATTRIBUTE_JOB_LIST = 0x0002000D
        _check(update_attr(attr_buf, 0, 0x2000D, job_array, ct.sizeof(job_array), None, None))

        startup = StartupInfoExW()
        startup.cb = ct.sizeof(startup)
        startup.lpAttributeList = ct.addressof(attr_buf)
        if stream_handles:
            handle_array = (hdl * len(stream_handles))(*stream_handles)
            # PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x00020002
            _check(update_attr(attr_buf, 0, 0x20002, handle_array, ct.sizeof(handle_array), None, None))
            startup.dwFlags = 0x100  # STARTF_USESTDHANDLES
            startup.hStdInput, startup.hStdOutput, startup.hStdError = stream_handles

        proc_info = ProcessInformation()
        cmdline = ct.create_unicode_buffer(subprocess.list2cmdline(command))
        start_time = deadline - limits.wall_seconds

        def check_cancel() -> str | None:
            if wait_single(controller_handle, 0) != 258:
                return "CONTROLLER_EXIT"
            if any(p.exists() or p.is_symlink() for p in stop_paths):
                return "STOPPED"
            if time.monotonic() >= deadline:
                return "WALL_LIMIT"
            if limits.max_stream_bytes is not None:
                for sp in stream_paths:
                    if _live_file_size(sp) > limits.max_stream_bytes:
                        return "STREAM_LIMIT"
            return None

        reason = check_cancel()
        if reason is not None:
            for sh in stream_handles:
                close(sh)
            return {
                "reason": reason,
                "pid": None,
                "supervisor_pid": os.getpid(),
                "returncode": None,
                "processes": 0,
                "active_processes": 0,
                "cpu_user_100ns": 0,
                "cpu_kernel_100ns": 0,
                "cpu_seconds": 0.0,
                "wall_seconds": max(0.0, time.monotonic() - start_time),
                "peak_committed_bytes": 0,
            }

        # EXTENDED_STARTUPINFO_PRESENT(0x00080000) | CREATE_NO_WINDOW(0x08000000) | CREATE_SUSPENDED(0x00000004)
        _check(
            create_proc(
                command[0],
                cmdline,
                None,
                None,
                bool(stream_handles),
                0x08080004,
                None,
                str(cwd),
                ct.byref(startup),
                ct.byref(proc_info),
            )
        )
        for sh in stream_handles:
            close(sh)
        stack.callback(close, proc_info.hProcess)
        stack.callback(close, proc_info.hThread)

        reason = check_cancel()
        if reason is None:
            if resume_thread(proc_info.hThread) == 0xFFFFFFFF:
                raise ct.WinError(ct.get_last_error())

        acct = BasicAccountingInformation()

        def sample_cpu() -> float:
            _check(query_info(job, 1, ct.byref(acct), ct.sizeof(acct), None))
            return (acct.TotalUserTime + acct.TotalKernelTime) / 10_000_000.0

        while True:
            cpu = sample_cpu()
            reason = reason or check_cancel()
            if reason is None and acct.ActiveProcesses and wait_single(proc_info.hProcess, 0) == 0:
                reason = "DESCENDANTS_AFTER_PARENT_EXIT"
            if reason is None and enforced_cpu is not None and cpu >= enforced_cpu:
                reason = "CPU_LIMIT"
            msg_id, comp_key, overlapped = dword(), ct.c_size_t(), ptr()
            while get_queued(port, ct.byref(msg_id), ct.byref(comp_key), ct.byref(overlapped), 0):
                if msg_id.value in (9, 10):
                    reason = reason or "MEMORY_LIMIT"
                elif msg_id.value == 1:
                    reason = reason or "CPU_LIMIT"
            if reason is not None:
                _check(terminate_job(job, 125))
                break
            if acct.ActiveProcesses == 0:
                break
            time.sleep(0.005)

        if wait_single(proc_info.hProcess, 2000) != 0:
            raise RuntimeError("UNKNOWN_OUTCOME: worker primary process termination unconfirmed")
        reap_deadline = time.monotonic() + 2.0
        while True:
            cpu = sample_cpu()
            if acct.ActiveProcesses == 0:
                break
            if time.monotonic() >= reap_deadline:
                raise RuntimeError("UNKNOWN_OUTCOME: job descendants did not exit within reap deadline")
            time.sleep(0.005)

        rc = dword()
        _check(get_exit_code(proc_info.hProcess, ct.byref(rc)))
        _check(query_info(job, 9, ct.byref(policy), ct.sizeof(policy), None))
        return {
            "reason": reason or ("COMPLETED" if rc.value == 0 else "WORKER_FAILED"),
            "pid": proc_info.dwProcessId,
            "supervisor_pid": os.getpid(),
            "returncode": rc.value,
            "processes": acct.TotalProcesses,
            "active_processes": acct.ActiveProcesses,
            "cpu_user_100ns": acct.TotalUserTime,
            "cpu_kernel_100ns": acct.TotalKernelTime,
            "cpu_seconds": cpu,
            "wall_seconds": max(0.0, time.monotonic() - start_time),
            "peak_committed_bytes": policy.PeakJobMemoryUsed,
        }
