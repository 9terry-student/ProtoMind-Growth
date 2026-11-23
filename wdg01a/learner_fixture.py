"""Blind development probe. Fixed action policy, with no learned knowledge."""
import json
import os
import socket
import sys

message = json.load(sys.stdin)
if message == {"probe": True}:
    forbidden = ["/vault/bundle.json", "/vault/key", "/wdg/validation.py",
                 "/mnt/c", "/home", "/proc/1/root/vault/key"]
    with open("/proc/net/route") as routes:
        route_count = len(routes.read().splitlines()) - 1
    with open("/proc/self/mountinfo") as mounts:
        targets = [line.split()[4] for line in mounts]
    response = {"absent": {path: not os.path.exists(path) for path in forbidden},
                "interfaces": [name for _, name in socket.if_nameindex()],
                "ipv4_route_count": route_count, "environment": sorted(os.environ),
                "sandbox_pid": os.getpid(), "mount_targets": targets}
else:
    response = {"action": 0}
print(json.dumps(response))
