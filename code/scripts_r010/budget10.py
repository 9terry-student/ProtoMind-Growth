"""R010 compute budget (F9-07/08 lesson). Shared by the runner, the job executor and experiments.
- Exact per-process CPU from the OS (Windows GetProcessTimes on the Popen handle; works while alive and after exit).
- Append-only ledger runs_r010/CPU_LEDGER.jsonl: every job (OK, FAILED, SOFTCAP, KILLED_CAP) and every metered probe.
- Soft cap inside a job: experiments call check(); it raises SoftCap at SOFT_FRAC * cap so state can be saved.
- Hard cap in the runner: TerminateProcess at cap, CPU read after kill and charged."""
import os, sys, json, time, ctypes
from ctypes import wintypes
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
REPO = os.environ.get("R010_REPO") or os.path.dirname(CODE)          # snapshot runs point back to the real repo
RUNS = os.path.join(REPO, "runs_r010")
LEDGER = os.path.join(RUNS, "CPU_LEDGER.jsonl")
BUDGET_FILE = os.path.join(REPO, "registry_r010", "BUDGET_R010.json")
SOFT_FRAC = 0.92


def budget():
    return json.load(open(BUDGET_FILE, encoding="utf-8"))


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def ledger_append(rec):
    os.makedirs(RUNS, exist_ok=True)
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=float) + "\n")


def ledger_used_s(exp=None):
    if not os.path.exists(LEDGER):
        return 0.0
    tot = 0.0
    for ln in open(LEDGER, encoding="utf-8"):
        ln = ln.strip()
        if ln:
            r = json.loads(ln)
            if exp is None or r.get("exp") == exp:
                tot += float(r.get("cpu_s") or 0.0)
    return tot


class _FT(ctypes.Structure):
    _fields_ = [("lo", wintypes.DWORD), ("hi", wintypes.DWORD)]


def handle_cpu_s(handle):
    """user + kernel CPU seconds of a process handle (Windows)."""
    c, e, k, u = _FT(), _FT(), _FT(), _FT()
    ok = ctypes.windll.kernel32.GetProcessTimes(wintypes.HANDLE(int(handle)), ctypes.byref(c), ctypes.byref(e), ctypes.byref(k), ctypes.byref(u))
    if not ok:
        return None
    return ((k.hi << 32 | k.lo) + (u.hi << 32 | u.lo)) / 1e7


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
