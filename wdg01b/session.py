"""Bounded, fail-closed JSONL IPC over the WDG Linux isolation boundary."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
from tempfile import TemporaryFile
from time import monotonic

from wdg01a.common import check, encode


def command(mounts):
    check(shutil.which("bwrap") is not None, "Bubblewrap required")
    args = ["bwrap", "--unshare-all", "--unshare-user", "--disable-userns", "--new-session",
            "--die-with-parent", "--cap-drop", "ALL", "--clearenv", "--setenv", "PATH", "/usr/bin",
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
            "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--chdir", "/tmp"]
    for path in ("/usr/lib/wsl", "/usr/lib/modules"):
        if Path(path).is_dir():
            args.extend(["--tmpfs", path])
    for path, dest in mounts.items():
        args.extend(["--ro-bind", str(path.resolve(strict=True)), dest])
    return args + ["/usr/bin/python3", "-IBu", "/wdg/main.py"]


class Session:
    def __init__(self, process, stderr):
        self.process, self.stderr, self.buffer = process, stderr, b""

    def call(self, request):
        data = encode(request)
        check(len(data) <= 1_000_000, "oversized request")
        self.process.stdin.write(data+b"\n")
        self.process.stdin.flush()
        deadline = monotonic()+4
        while b"\n" not in self.buffer:
            ready, _, _ = select.select([self.process.stdout], [], [], max(0, deadline-monotonic()))
            check(bool(ready), "sandbox response timeout")
            chunk = os.read(self.process.stdout.fileno(), 65536)
            if not chunk:
                self.stderr.seek(0)
                raise RuntimeError(self.stderr.read(1200).decode(errors="replace"))
            self.buffer += chunk
            check(len(self.buffer) <= 2_000_000, "oversized sandbox output")
        line, self.buffer = self.buffer.split(b"\n", 1)
        return json.loads(line)


@contextmanager
def isolated(mounts):
    with TemporaryFile() as stderr, subprocess.Popen(command(mounts), stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=stderr) as process:
        try:
            yield Session(process, stderr)
        finally:
            process.stdin.close()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
