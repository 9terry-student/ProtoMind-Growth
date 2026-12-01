"""F015 Track O compute budget (copied from R013 budget13). Shared by the runner, the job executor, the meter and experiments.

Inherited from R011 (budget11.py): exact per-process CPU from the OS, append-only ledger, soft cap inside a job.
New in R013 (F10 orphan lesson: killing the R010 runner parent left 6 children without cap supervision):
  * every child runs inside a Windows Job Object with KILL_ON_JOB_CLOSE and an OS per-process user-time limit
    (cap * 1.05). If the runner dies for any reason its handles close and the OS kills the whole job tree; while
    the runner lives, the OS limit holds even if the runner hangs.
  * every launch writes a LAUNCH record (reservation = cap) before the child starts; END closes it with the measured
    CPU. committed_s() = sum(END cpu) + sum(cap of open LAUNCH records), so concurrent runners and a crashed runner
    are both accounted for conservatively (an orphaned reservation is charged at its full cap by reconcile())."""
import os, sys, json, time, ctypes
from ctypes import wintypes
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
REPO = os.environ.get("F015O_REPO") or os.path.dirname(CODE)          # snapshot runs point back to the real repo
RUNS = os.path.join(REPO, "runs_f015o")
LEDGER = os.path.join(RUNS, "CPU_LEDGER.jsonl")
BUDGET_FILE = os.path.join(REPO, "registry_f015o", "BUDGET_F015O.json")
SOFT_FRAC = 0.92
k32 = ctypes.windll.kernel32
k32.CreateJobObjectW.restype = wintypes.HANDLE
k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
k32.OpenProcess.restype = wintypes.HANDLE
k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
k32.CloseHandle.argtypes = [wintypes.HANDLE]


def budget():
    return json.load(open(BUDGET_FILE, encoding="utf-8"))


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def ledger_append(rec):
    os.makedirs(RUNS, exist_ok=True)
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=float) + "\n")


def _records():
    if not os.path.exists(LEDGER):
        return []
    return [json.loads(l) for l in open(LEDGER, encoding="utf-8") if l.strip()]


def committed_s(exp=None):
    """(exp = line PREFIX, F015: lines g1/g2/a/b/c/d) CPU spent (END records) + caps reserved by open LAUNCH records."""
    recs = _records(); open_ = {}; tot = 0.0
    for r in recs:
        if exp is not None and not str(r.get("exp")).startswith(exp):
            continue
        if r.get("kind") == "LAUNCH":
            open_[r["uid"]] = float(r["cap_s"])
        else:
            tot += float(r.get("cpu_s") or 0.0)
            open_.pop(r.get("uid"), None)
    return tot + sum(open_.values())


def used_s(exp=None):
    """CPU of closed records only (spent)."""
    return sum(float(r.get("cpu_s") or 0.0) for r in _records() if r.get("kind") != "LAUNCH" and (exp is None or str(r.get("exp")).startswith(exp)))


def pid_alive(pid):
    h = k32.OpenProcess(0x1000, False, int(pid))           # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    code = wintypes.DWORD(); k32.GetExitCodeProcess(h, ctypes.byref(code)); k32.CloseHandle(h)
    return code.value == 259                                # STILL_ACTIVE


def reconcile():
    """charge open LAUNCH records whose runner is dead at their full cap (conservative; the OS killed the child)."""
    recs = _records(); open_ = {}
    for r in recs:
        if r.get("kind") == "LAUNCH":
            open_[r["uid"]] = r
        else:
            open_.pop(r.get("uid"), None)
    n = 0
    for uid, r in open_.items():
        if not pid_alive(r["runner_pid"]):
            ledger_append(dict(kind="END", uid=uid, exp=r["exp"], id=r["id"], status="ORPHAN_CHARGED_CAP", cpu_s=float(r["cap_s"]),
                               cap_s=r["cap_s"], end_utc=utc(), note="runner dead; child killed by job object; charged at cap"))
            n += 1
    return n


class _FT(ctypes.Structure):
    _fields_ = [("lo", wintypes.DWORD), ("hi", wintypes.DWORD)]


def handle_cpu_s(handle):
    """user + kernel CPU seconds of a process handle (Windows)."""
    c, e, k, u = _FT(), _FT(), _FT(), _FT()
    ok = ctypes.windll.kernel32.GetProcessTimes(wintypes.HANDLE(int(handle)), ctypes.byref(c), ctypes.byref(e), ctypes.byref(k), ctypes.byref(u))
    if not ok:
        return None
    return ((k.hi << 32 | k.lo) + (u.hi << 32 | u.lo)) / 1e7


# ---- Windows Job Objects
class _BASIC(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64), ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t), ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]


class _IO(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint64) for n in ("r", "w", "o", "rt", "wt", "ot")]


class _EXT(ctypes.Structure):
    _fields_ = [("Basic", _BASIC), ("Io", _IO), ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


def make_job(proc_user_s=None, job_user_s=None):
    """job object handle with KILL_ON_JOB_CLOSE (+ per-process / per-job user-time limits, seconds)."""
    h = k32.CreateJobObjectW(None, None)
    if not h:
        raise OSError("CreateJobObject failed")
    info = _EXT(); flags = 0x2000
    if proc_user_s:
        flags |= 0x2; info.Basic.PerProcessUserTimeLimit = int(proc_user_s * 1e7)
    if job_user_s:
        flags |= 0x4; info.Basic.PerJobUserTimeLimit = int(job_user_s * 1e7)
    info.Basic.LimitFlags = flags
    if not k32.SetInformationJobObject(h, 9, ctypes.byref(info), ctypes.sizeof(info)):
        raise OSError(f"SetInformationJobObject failed {ctypes.GetLastError()}")
    return h


def assign(job, proc_handle):
    if not k32.AssignProcessToJobObject(job, wintypes.HANDLE(int(proc_handle))):
        raise OSError(f"AssignProcessToJobObject failed {ctypes.GetLastError()}")


# ---- inside a job
class SoftCap(Exception):
    pass


_DEADLINE = [None]
STATE = {}          # experiments put partial state here; saved on SoftCap / failure


def arm(cap_s):
    _DEADLINE[0] = SOFT_FRAC * float(cap_s)


def check():
    d = _DEADLINE[0]
    if d is not None and time.process_time() > d:
        raise SoftCap(f"soft cap {d:.0f}s reached at {time.process_time():.0f}s")
