"""Linux OS adapter using fcntl.flock and /proc telemetry."""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import time
from typing import Dict, Iterator, Optional

from .base import CpuObservation, PlatformAdapter, ProcessInfo, ProcessMetrics


def _read_proc_stat_cpu() -> Optional[tuple[int, int]]:
    stat_path = Path("/proc/stat")
    if not stat_path.exists():
        return None
    first = stat_path.read_text(encoding="utf-8").splitlines()[0].split()
    if not first or first[0] != "cpu":
        return None
    nums = [int(x) for x in first[1:]]
    idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
    total = sum(nums)
    return idle, total


class LinuxAdapter(PlatformAdapter):
    """POSIX/Linux implementation of host locks, /proc process trees, and CPU/RAM sensing."""

    name = "linux"

    @contextmanager
    def host_lock(self, path: Path) -> Iterator[None]:
        import fcntl

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(path, "a+b")
        try:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("ALREADY_RUNNING") from exc
            fh.seek(0)
            fh.truncate()
            fh.write(f"{os.getpid()}\n".encode("ascii"))
            fh.flush()
            yield
        finally:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            finally:
                fh.close()

    def process_snapshot(self) -> Dict[int, ProcessInfo]:
        proc_dir = Path("/proc")
        if not proc_dir.is_dir():
            raise RuntimeError("WAIT_RESOURCE:procfs unavailable")
        rows: Dict[int, ProcessInfo] = {}
        for entry in proc_dir.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                raw = (entry / "stat").read_text(encoding="utf-8", errors="replace")
                rparen = raw.rfind(")")
                if rparen == -1:
                    continue
                fields = raw[rparen + 2 :].split()
                # /proc/<pid>/stat after ') ': state(0), ppid(1), ..., starttime(19)
                pid = int(entry.name)
                ppid = int(fields[1])
                born = fields[19]
                rows[pid] = ProcessInfo(pid=pid, ppid=ppid, born=born)
            except (FileNotFoundError, ProcessLookupError, PermissionError, IndexError, ValueError):
                continue
        if not rows:
            raise RuntimeError("WAIT_RESOURCE:process snapshot invalid")
        return rows

    def observe_cpu(self) -> CpuObservation:
        try:
            s1 = _read_proc_stat_cpu()
            time.sleep(0.05)
            s2 = _read_proc_stat_cpu()
            cpu_pct: Optional[float] = None
            if s1 is not None and s2 is not None and s2[1] > s1[1]:
                total_d = s2[1] - s1[1]
                idle_d = s2[0] - s1[0]
                cpu_pct = round(100.0 * (1.0 - idle_d / total_d), 2)
            elif hasattr(os, "getloadavg"):
                load1 = os.getloadavg()[0]
                cores = os.cpu_count() or 1
                cpu_pct = round(min(100.0, 100.0 * load1 / cores), 2)

            free_kib: Optional[int] = None
            meminfo = Path("/proc/meminfo")
            if meminfo.exists():
                kv = {}
                for line in meminfo.read_text(encoding="utf-8").splitlines():
                    if ":" not in line:
                        continue
                    k, v = line.split(":", 1)
                    parts = v.strip().split()
                    if parts and parts[0].isdigit():
                        kv[k] = int(parts[0])
                free_kib = kv.get("MemAvailable", kv.get("MemFree"))

            if cpu_pct is None or free_kib is None:
                return CpuObservation(
                    available=False,
                    host_cpu_percent=cpu_pct,
                    free_ram_kib=free_kib,
                    policy="PM-only observational throttling; exact 30:70 unenforceable without shared host daemon",
                    reason="host observation incomplete",
                )
            available = cpu_pct < 85.0 and free_kib > 524288  # > 512 MiB for isolated CPU workers
            return CpuObservation(
                available=available,
                host_cpu_percent=cpu_pct,
                free_ram_kib=free_kib,
                policy="PM-only observational throttling; exact 30:70 governed by ResourceBroker weighted accounting",
                reason=None if available else "HOST_PRESSURE_HIGH",
            )
        except Exception as exc:
            return CpuObservation(
                available=False,
                host_cpu_percent=None,
                free_ram_kib=None,
                policy="PM-only observational throttling",
                reason=f"host observation unavailable: {exc}",
            )

    def observe_process_metrics(self, pid: int) -> Optional[ProcessMetrics]:
        """Read /proc/<pid>/stat CPU ticks and /proc/<pid>/status VmRSS in KiB."""
        proc_entry = Path("/proc") / str(int(pid))
        if not proc_entry.is_dir():
            return None
        cpu_s: Optional[float] = None
        rss_kib: Optional[int] = None
        try:
            raw = (proc_entry / "stat").read_text(encoding="utf-8", errors="replace")
            rparen = raw.rfind(")")
            if rparen != -1:
                fields = raw[rparen + 2 :].split()
                # After ') ': utime=11, stime=12 (0-based in tail)
                ticks = int(fields[11]) + int(fields[12])
                hz = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
                cpu_s = round(ticks / float(max(1, hz)), 4)
        except (OSError, ValueError, IndexError):
            pass
        try:
            for line in (proc_entry / "status").read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split(":", 1)[1].strip().split()
                    if parts and parts[0].isdigit():
                        rss_kib = int(parts[0])
                    break
        except OSError:
            pass
        if cpu_s is None and rss_kib is None:
            return None
        return ProcessMetrics(pid=int(pid), cpu_seconds=cpu_s, rss_kib=rss_kib)

    def find_node_executable(self) -> Optional[str]:
        return shutil.which("node")

    def isolated_subprocess_env(self, python_exe: Optional[str] = None) -> Dict[str, str]:
        env = {
            k: os.environ[k]
            for k in ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "TEMP", "TMP")
            if k in os.environ
        }
        if python_exe:
            py_dir = Path(python_exe).resolve().parent
            env["PATH"] = f"{py_dir}{os.pathsep}{env.get('PATH', '')}".rstrip(os.pathsep)
            lib_dir = py_dir.parent / "lib"
            if lib_dir.is_dir():
                existing_ld = os.environ.get("LD_LIBRARY_PATH", "")
                env["LD_LIBRARY_PATH"] = f"{lib_dir}{os.pathsep}{existing_ld}".rstrip(os.pathsep)
        env.update(
            CUDA_VISIBLE_DEVICES="-1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
            PYTHONUTF8="1",
            USER="pm_sandbox",
        )
        return env
