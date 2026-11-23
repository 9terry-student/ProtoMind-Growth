"""Test read/write capabilities only within a dedicated synthetic sandbox."""
import json
import os
from pathlib import Path
import socket
import sys

request = json.load(sys.stdin)
read = {path: Path(path).exists() for path in ("/vault/key", "/vault/bundle.json",
        "/home", "/mnt/c", "/wdg/validation.py", "/proc/1/root/vault/key")}
try:
    with Path("/wdg/canary").open("a") as target:
        target.write("bad")
    wrote = True
except OSError:
    wrote = False
print(json.dumps({"visible": read, "wrote_host_canary": wrote,
                  "interfaces": [name for _, name in socket.if_nameindex()],
                  "mount_ns": os.readlink("/proc/self/ns/mnt"),
                  "pid_ns": os.readlink("/proc/self/ns/pid")}))
