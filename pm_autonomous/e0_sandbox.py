"""OS containment for the fixed E0 development roles under Linux/WSL."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from threading import Event, Thread, Timer
from time import monotonic
from uuid import uuid4


CORE = "e0_inquiry_core.py"
ORIGIN = "e0_origin_fixture.py"
REVIEW = "e0_evidence_review.py"
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PYTHON = "/usr/bin/python3"
DEPS = Path.home() / ".local/share/protomind-e0/numpy"
DEVELOPMENT_SEED_NOTICE = "fixed public fixture; no registry access"


class SandboxError(RuntimeError):
    pass


class Sandbox:
    """Each role gets its own mount, PID, network and user namespaces and cgroup."""

    def __init__(self, sources, target, *, data=None, numpy=False, wall=18, cpu=5, memory=192):
        self.unit = "protomind-e0-" + uuid4().hex + ".scope"
        self.wall_limit = wall
        self.start = monotonic()
        self.reason = None
        self.cpu_ns = 0
        self.process = None
        self.timer = None
        argv = ["/usr/bin/systemd-run", "--user", "--scope", "--quiet", "--unit", self.unit,
                "-p", f"MemoryMax={memory}M", "-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue",
                "-p", "TasksMax=16", "-p", "TimeoutStopSec=1s",
                PYTHON, "-IB", str(HERE / "e0_sandbox.py"), "--meter", "/usr/bin/bwrap", "--unshare-all", "--unshare-user", "--disable-userns", "--die-with-parent",
                "--new-session", "--cap-drop", "ALL", "--clearenv",
                "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib",
                "--symlink", "usr/lib64", "/lib64", "--proc", "/proc", "--dev", "/dev",
                "--tmpfs", "/tmp", "--chdir", "/tmp", "--setenv", "OPENBLAS_NUM_THREADS", "1",
                "--setenv", "OMP_NUM_THREADS", "1"]
        for src, name in sources:
            argv.extend(["--ro-bind", str(src), "/code/" + name])
        if data:
            argv.extend(["--ro-bind", str(data), "/custody/input.json"])
        if numpy:
            if not (DEPS / "numpy/__init__.py").is_file():
                raise SandboxError("Origin NumPy 2.4.4 runtime is missing")
            argv.extend(["--ro-bind", str(DEPS), "/deps"])
        self.memory_limit_mib = memory
        self.cpu_limit_s = cpu
        argv.extend(["--", "/usr/bin/prlimit", f"--cpu={cpu}:{cpu}", "--core=0:0",
                     "--", PYTHON, "-IBu", *target])
        self.process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, start_new_session=True)
        self.timer = Timer(wall, self.terminate, args=("WALL",))
        self.timer.daemon = True
        self.timer.start()

    def terminate(self, reason):
        if self.reason is None:
            self.reason = reason
        # Targets the entire cgroup, including PID-namespace children.
        try:
            subprocess.run(["/usr/bin/systemctl", "--user", "kill", "--signal=KILL", self.unit],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3, check=False)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def send(self, command, **body):
        packet = {"command": command, **body}
        try:
            self.process.stdin.write(json.dumps(packet, allow_nan=False).encode() + b"\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
        except BrokenPipeError as exc:
            raise SandboxError("sandbox pipe closed") from exc
        if not line:
            raise SandboxError("sandbox returned no result")
        receipt = json.loads(line)
        self.cpu_ns = receipt["cpu_ns"]
        return receipt["result"]

    def finish(self, *, check=True):
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        _, status, usage = os.wait4(self.process.pid, 0)
        self.process.returncode = os.waitstatus_to_exitcode(status)
        self.timer.cancel()
        error = self.process.stderr.read().decode(errors="replace")
        logs = error.splitlines()
        markers = [line.removeprefix("PM_E0_SCOPE ") for line in logs if line.startswith("PM_E0_SCOPE ")]
        meter = json.loads(markers[0]) if len(markers) == 1 else None
        error = "\n".join(line for line in logs if not line.startswith("PM_E0_SCOPE "))
        self.process.stderr.close()
        self.process.stdout.close()
        if check and (self.process.returncode or self.reason or not meter):
            raise SandboxError(f"{self.reason or 'PROCESS'}:{self.process.returncode}:{error[:400]}")
        return {"exit_code": self.process.returncode, "terminated_by": self.reason,
                "cpu_ns": self.cpu_ns, "scope": meter, "launcher_cpu_seconds": usage.ru_utime + usage.ru_stime,
                "wall_seconds": monotonic() - self.start,
                "limits": {"cpu_s": self.cpu_limit_s, "memory_mib": self.memory_limit_mib,
                           "wall_s": self.wall_limit}, "stderr": error[:400]}


def supervise_input(stop: Path):
    """Watch the Windows/Linux owner's pipe and operator STOP during local execution."""
    alive = Event()
    alive.set()

    def read_owner():
        os.read(0, 1)
        alive.clear()

    Thread(target=read_owner, daemon=True).start()
    return lambda: not alive.is_set() or stop.exists()


def meter_scope(argv):
    # This trusted wrapper is outside the bwrap namespaces and inside the role's
    # cgroup. Keeping it alive until after reap makes OOM and CPU stats readable.
    group = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip()[3:].lstrip("/")
    status = subprocess.run(argv, check=False).returncode
    cpu = dict(row.split() for row in (group / "cpu.stat").read_text().splitlines())
    memory = dict(row.split() for row in (group / "memory.events").read_text().splitlines())
    stats = {"cpu_usec": int(cpu["usage_usec"]), "oom_kill": int(memory["oom_kill"]),
             "memory_peak_bytes": int((group / "memory.peak").read_text()),
             "memory_max_bytes": int((group / "memory.max").read_text())}
    print("PM_E0_SCOPE " + json.dumps(stats), file=sys.stderr, flush=True)
    return 128 - status if status < 0 else status


if __name__ == "__main__":
    if sys.argv[1] != "--meter":
        raise SystemExit(2)
    raise SystemExit(meter_scope(sys.argv[2:]))
