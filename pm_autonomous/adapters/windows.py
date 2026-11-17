"""Windows OS adapter preserving Win32/PowerShell telemetry and msvcrt host locking."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Dict, Iterator, Optional

from .base import CpuObservation, PlatformAdapter, ProcessInfo


class WindowsAdapter(PlatformAdapter):
    """Windows adapter separated cleanly so core research logic remains OS-independent."""

    name = "windows"

    def __init__(self, powershell_exe: str = "powershell.exe") -> None:
        self.powershell_exe = powershell_exe

    @contextmanager
    def host_lock(self, path: Path) -> Iterator[None]:
        import msvcrt  # type: ignore[import-not-found]

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(path, "a+b")
        try:
            fh.seek(0)
            if not fh.read(1):
                fh.write(b"0")
                fh.flush()
            fh.seek(0)
            try:
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("ALREADY_RUNNING") from exc
            yield
        finally:
            try:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            finally:
                fh.close()

    def process_snapshot(self) -> Dict[int, ProcessInfo]:
        ps = (
            "$rows=@(Get-CimInstance Win32_Process -ErrorAction Stop | "
            "ForEach-Object {[pscustomobject]@{pid=[int]$_.ProcessId;ppid=[int]$_.ParentProcessId;"
            "born=[string]$_.CreationDate.ToFileTimeUtc()}});ConvertTo-Json -InputObject $rows -Compress"
        )
        p = subprocess.run(
            [self.powershell_exe, "-NoProfile", "-Command", ps],
            capture_output=True,
            text=True,
            timeout=25,
        )
        if p.returncode:
            raise RuntimeError("WAIT_RESOURCE:process snapshot unavailable")
        rows = json.loads(p.stdout)
        if not isinstance(rows, list) or not rows:
            raise RuntimeError("WAIT_RESOURCE:process snapshot invalid")
        return {
            int(x["pid"]): ProcessInfo(pid=int(x["pid"]), ppid=int(x["ppid"]), born=str(x["born"]))
            for x in rows
        }

    def observe_cpu(self) -> CpuObservation:
        ps = (
            "Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average | "
            "Select-Object -ExpandProperty Average; "
            "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"
        )
        try:
            p = subprocess.run(
                [self.powershell_exe, "-NoProfile", "-Command", ps],
                capture_output=True,
                text=True,
                timeout=20,
            )
            cpu, ram = [float(x.strip().replace(",", ".")) for x in p.stdout.splitlines() if x.strip()][:2]
            available = cpu < 85.0 and ram > 2097152
            return CpuObservation(
                available=available,
                host_cpu_percent=cpu,
                free_ram_kib=int(ram),
                policy="PM-only observational throttling; exact 30:70 governed by ResourceBroker",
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

    def find_node_executable(self) -> Optional[str]:
        default = Path(r"C:\Program Files\nodejs\node.exe")
        if default.exists():
            return str(default)
        return shutil.which("node")

    def isolated_subprocess_env(self, python_exe: Optional[str] = None) -> Dict[str, str]:
        env = {
            k: v
            for k, v in os.environ.items()
            if k.upper() in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "USERPROFILE", "LOCALAPPDATA", "APPDATA")
        }
        if python_exe:
            py_dir = Path(python_exe).resolve().parent
            path_parts = [str(py_dir)]
            lib_bin = py_dir.parent / "Library" / "bin"
            if lib_bin.is_dir():
                path_parts.append(str(lib_bin))
            sys_root = env.get("SYSTEMROOT") or env.get("SystemRoot") or r"C:\Windows"
            path_parts.append(str(Path(sys_root) / "System32"))
            env["PATH"] = os.pathsep.join(path_parts)
        env.update(
            CUDA_VISIBLE_DEVICES="-1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
            PYTHONUTF8="1",
            USERNAME="pm_sandbox",
            USER="pm_sandbox",
        )
        return env
