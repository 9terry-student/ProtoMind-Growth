"""OS adapter factory."""

from __future__ import annotations

import os

from .base import CpuObservation, PlatformAdapter, ProcessInfo
from .linux import LinuxAdapter
from .windows import WindowsAdapter


def get_platform_adapter(platform_name: str | None = None) -> PlatformAdapter:
    name = (platform_name or os.name).lower()
    if name in ("nt", "windows"):
        return WindowsAdapter()
    return LinuxAdapter()


__all__ = [
    "CpuObservation",
    "LinuxAdapter",
    "PlatformAdapter",
    "ProcessInfo",
    "WindowsAdapter",
    "get_platform_adapter",
]
