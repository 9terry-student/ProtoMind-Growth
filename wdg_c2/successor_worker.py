"""Read-only JSONL learner runner for pinned successor sources."""
import importlib
import json
from pathlib import Path
import resource
import sys
from time import process_time

sys.path[:0] = ["/payload", "/code", "/deps", "/runtime/venv/lib/python3.13/site-packages"]
from wdg01a.common import check, encode
from wdg_multicore.contract import audit_core_ingress
from wdg_multicore.isolation import install_learner_import_guard
from wdg_c2.successor_adapter import SuccessorAdapter

install_learner_import_guard()
track = sys.argv[1]
blocked = ("p18_wdg01_h006.world", "p18_wdg01_h006.evaluator",
           "inquiry_005.world", "world_discovery_b.worlds")


def boundary():
    absent = []
    for module in blocked:
        try:
            importlib.import_module(module)
        except ModuleNotFoundError:
            absent.append(module)
    denied = not Path("/vault/custody").exists() and not Path("/mnt/c").exists()
    try:
        Path("/payload/private.txt").write_bytes(b"probe")
        write_denied = False
    except OSError:
        write_denied = True
    routes = Path("/proc/net/route").read_text().splitlines()
    check(len(absent) == len(blocked) and denied and write_denied
          and len(routes) == 1 and sys.flags.isolated, "learner sandbox failed")
    return {"import_absent": absent, "vault_and_host_absent": denied, "mount_read_only": write_denied,
            "network_routes": len(routes)-1, "python_isolated": bool(sys.flags.isolated),
            "mount_namespace": str(Path("/proc/self/ns/mnt").readlink())}


def independent_call(core, rng, op, fields):
    if track == "p18" and op == "choose_question":
        a, l, o, v, s = core.question(fields["xs"], rng, True)
        return {"selection": a, "local": l.tolist(), "previous": o.tolist(),
                "variance": v.tolist(), "scores": s.tolist()}
    data = getattr(core, op)(**fields)
    if op == "export":
        data.pop("runtime_token", None)
    return data.tolist() if hasattr(data, "tolist") else data


for line in sys.stdin.buffer:
    try:
        request = json.loads(line)
        op = request.pop("operation")
        audit_core_ingress(request)
        if op == "boundary":
            data = boundary()
        elif op == "initialize":
            prior = json.loads(Path("/config/learner_prior.json").read_bytes())
            adapter = SuccessorAdapter(track, prior, **request)
            if track == "p18":
                import numpy as np
                from p18_wdg01_h006.core import Core
                native = Core(request["seed"], "wdg-c2", prior["bounds"])
                native_rng = np.random.default_rng(request["query_rng"])
            else:
                from inquiry_005.core_worker import Inquiry
                native = Inquiry(request["arm"], prior)
                native_rng = None
            data = {"initial_state": adapter.state()}
        elif op == "compare":
            name, fields = request["name"], request["fields"]
            x = adapter.invoke(name, fields)
            current = encode([name, fields])
            if request.get("compare_restored"):
                check(current == last_direct_call, "restored call must equal the native reference")
            else:
                last_direct_call = current
                last_direct_response = encode(independent_call(native, native_rng, name, fields))
            check(encode(x) == last_direct_response, "native vs adapter behavior mismatch")
            data = {"trace": x, "same_as_direct": True, "state": adapter.state()}
        elif op == "checkpoint":
            data = adapter.snapshot()
        elif op == "restore":
            data = adapter.restore()
        else:
            raise ValueError("unsupported RPC")
        response = {"result": data, "cpu_seconds": process_time(),
                    "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    except Exception as exc:
        response = {"error": type(exc).__name__ + ": " + str(exc)}
    sys.stdout.buffer.write(encode(response) + b"\n")
