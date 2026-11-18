"""Platform adapter interface separating OS-specific primitives from research logic."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ContextManager, Dict, Optional


@dataclass(frozen=True)
class ProcessInfo:
    pid: int
    ppid: int
    born: str


@dataclass(frozen=True)
class ProcessMetrics:
    pid: int
    cpu_seconds: Optional[float]
    rss_kib: Optional[int]


@dataclass(frozen=True)
class CpuObservation:
    available: bool
    host_cpu_percent: Optional[float]
    free_ram_kib: Optional[int]
    policy: str
    reason: Optional[str] = None
    mechanism_usage: Optional[float] = None
    mechanism_demand: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "available": self.available,
            "host_cpu_percent": self.host_cpu_percent,
            "free_ram_kib": self.free_ram_kib,
            "policy": self.policy,
            "reason": self.reason,
            "mechanism_usage": self.mechanism_usage,
            "mechanism_demand": self.mechanism_demand,
        }


class PlatformAdapter(ABC):
    """OS abstraction for locking, process trees, host telemetry, and tool discovery."""

    name: str = "abstract"

    @abstractmethod
    def host_lock(self, path: Path) -> ContextManager[None]:
        """Acquire a non-blocking exclusive host lock on ``path`` or raise RuntimeError('ALREADY_RUNNING')."""

    @abstractmethod
    def process_snapshot(self) -> Dict[int, ProcessInfo]:
        """Return live host processes keyed by pid with ppid and immutable birth token."""

    @abstractmethod
    def observe_cpu(self) -> CpuObservation:
        """Observe host CPU utilization and free RAM conservatively."""

    @abstractmethod
    def find_node_executable(self) -> Optional[str]:
        """Return Node.js executable path if available."""

    @abstractmethod
    def isolated_subprocess_env(self, python_exe: Optional[str] = None) -> Dict[str, str]:
        """Minimal environment variables needed to run Python in isolated mode (-I -S)."""

    def observe_process_metrics(self, pid: int) -> Optional[ProcessMetrics]:
        """Observe live CPU seconds (user+kernel) and resident set size (KiB) for a running PID."""
        return None

    def protect_read_only(self, path: Path) -> None:
        """Seal an immutable artifact read-only at OS permission level (best-effort)."""
        try:
            Path(path).chmod(0o444)
        except OSError:
            pass

