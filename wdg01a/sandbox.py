"""Fail-closed Linux role runner with file-level read-only mounts."""
import json
from pathlib import Path
import shutil
import subprocess

from .common import check, encode


def run_role(mounts, request, *, timeout=8):
    check(shutil.which("bwrap"), "bubblewrap required")
    command = ["bwrap", "--unshare-all", "--unshare-user", "--disable-userns", "--new-session",
               "--die-with-parent", "--cap-drop", "ALL", "--clearenv",
               "--setenv", "PATH", "/usr/bin", "--ro-bind", "/usr", "/usr",
               "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
               "--symlink", "usr/lib64", "/lib64", "--dev", "/dev", "--proc", "/proc",
               "--tmpfs", "/tmp", "--chdir", "/tmp"]
    for wsl_mount in ("/usr/lib/wsl", "/usr/lib/modules"):
        if Path(wsl_mount).is_dir():
            command.extend(("--tmpfs", wsl_mount))
    for source, target in mounts.items():
        command.extend(("--ro-bind", str(source.resolve(strict=True)), target))
    command.extend(("/usr/bin/python3", "-IBu", "/wdg/main.py"))
    result = subprocess.run(command, input=encode(request), capture_output=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"role exit {result.returncode}: {result.stderr.decode(errors='replace')[:1200]}")
    check(len(result.stdout) <= 2_000_000, "role output exceeds contract")
    return json.loads(result.stdout)
