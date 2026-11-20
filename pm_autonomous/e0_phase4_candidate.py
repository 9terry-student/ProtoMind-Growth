"""Run one isolated Phase 4 candidate measurement with existing custody and CPU gates."""
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .adapters import get_platform_adapter
from .broker import ResourceBroker
from .core import canonical, load_json, once_write_json, digest, sha_file
from .e0_development_fixture import HERE, check_stop, inside, linux_paths, require
from .e0_phase3_development import STAGES, check_paths, stop_boundary
from .supervisor import default_runtime_paths

PROTOCOL = HERE / "e0_phase4_protocol.json"
WORKER_FILES = ("pm_autonomous/e0_phase4_worker.py", "pm_autonomous/e0_phase4_core.py",
                "pm_autonomous/e0_inquiry_core.py", "pm_autonomous/e0_phase3_run.py",
                "pm_autonomous/e0_sandbox.py", "pm_autonomous/e0_phase3_world.py",
                "track_b_origin/environment.py")
LEASE_AGENT = "e0-phase4-candidate"
CPU_BUDGET = 8


def isolated_protocol(raw):
    protocol = json.loads(raw)
    require(protocol["execution_authorized"] is False and protocol["scope"] == "FIXED_PUBLIC_SYNTHETIC_ONLY",
            "official experiment rejected")
    return protocol


def snapshot_bundle(point, checkpoint, protocol_bytes):
    files = {name: (HERE.parent / name).read_bytes() for name in WORKER_FILES}
    files["pm_autonomous/e0_phase4_protocol.json"] = protocol_bytes
    files["INPUT.json"] = canonical({"checkpoint": checkpoint}).encode("utf-8")
    checksums = {name: sha256(raw).hexdigest() for name, raw in files.items()}
    for name, raw in files.items():
        path = point / "bundle" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            # A partial write can be recovered only before an intent has been committed.
            with path.with_suffix(".staged").open("wb") as handle:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
            path.with_suffix(".staged").replace(path)
        verified_bytes(path, checksums[name])
    manifest = point / "bundle" / "MANIFEST.json"
    once_write_json(manifest, checksums)
    return manifest


def verify_bundle(point, expected_manifest):
    manifest = point / "bundle" / "MANIFEST.json"
    hashes = json.loads(verified_bytes(manifest, expected_manifest))
    require(set(hashes) == {*WORKER_FILES, "INPUT.json", "pm_autonomous/e0_phase4_protocol.json"},
            "unexpected bundle membership")
    for name, checksum in hashes.items():
        verified_bytes(manifest.parent / name, checksum)
    return hashes


def verified_bytes(path, expected):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, f"original byte digest mismatch for {path.name}")
    return raw


def predecessor(point, protocol):
    check_paths(point)
    pinned = protocol["predecessor"]
    require(point.name == pinned["task_id"], "Phase 3 task identity")
    measurement = json.loads(verified_bytes(point / "MEASUREMENT.json", pinned["measurement_sha256"]))
    review = json.loads(verified_bytes(point / "INDEPENDENT_REVIEW.json", pinned["review_sha256"]))
    require(measurement["task_id"] == review["task_id"] == pinned["task_id"]
            and measurement["execution_authorized"] is review["execution_authorized"] is False
            and review["verdict"] == "NEEDS_MORE_EVIDENCE"
            and review["measurement_sha256"] == pinned["measurement_sha256"]
            and set(measurement["stage_receipts"]) == set(STAGES)
            and measurement["stage_receipts"]["measure"] == pinned["measure_sha256"],
            "Phase 3 outcome or authority drift")
    for stage, checksum in measurement["stage_receipts"].items():
        if stage != "measure":
            verified_bytes(point / f"{stage}.json", checksum)
    verified_bytes(point / "events.jsonl", measurement["ledger_sha256"])
    measured = json.loads(verified_bytes(point / "measure.json", pinned["measure_sha256"]))
    return measured["result"]["common"]


def run_worker(point, stop, manifest_sha):
    manifest = point / "bundle" / "MANIFEST.json"
    prefix, paths = linux_paths(manifest.parent / "pm_autonomous/e0_phase4_worker.py", stop, manifest)
    verify_bundle(point, manifest_sha)
    with (point / "stdout.part").open("wb") as out, (point / "stderr.part").open("wb") as err:
        with stop_boundary(get_platform_adapter(), stop):
            proc = subprocess.Popen([*prefix, "/usr/bin/python3", "-B", *paths, manifest_sha], stdin=subprocess.PIPE,
                                    stdout=out, stderr=err,
                                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        try:
            deadline = time.monotonic() + 65
            while proc.poll() is None and not stop.exists() and time.monotonic() < deadline:
                time.sleep(.05)
            expired = proc.poll() is None and not stop.exists()
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3)
    check_stop(stop)
    require(not expired and proc.returncode == 0, "Phase 4 sandbox failure: " +
            (point / "stderr.part").read_text(encoding="utf-8", errors="replace")[-1500:])
    verify_bundle(point, manifest_sha)
    return load_json(point / "stdout.part")


def run(parent, point):
    parent, point = parent.resolve(), point.resolve()
    canonical = default_runtime_paths()
    require(not any(inside(point, root.resolve()) for root in
                    (canonical.research_root.parent, canonical.broker_root, HERE.parent, parent.parent.parent.parent)),
            "candidate validation overlaps research, repository or predecessor custody")
    protocol_bytes = PROTOCOL.read_bytes()
    protocol = isolated_protocol(protocol_bytes)
    stop = point / "STOP"
    check_stop(stop)
    checkpoint = predecessor(parent, protocol)
    check_paths(point)
    adapter = get_platform_adapter()
    with adapter.host_lock(point / "development.lock"):
        check_paths(point)
        with stop_boundary(adapter, stop):
            manifest = snapshot_bundle(point, checkpoint, protocol_bytes)
            manifest_sha = sha_file(manifest)
            intent = {"schema": protocol["schema"], "bundle_sha256": manifest_sha,
                      "protocol_sha256": sha256(protocol_bytes).hexdigest(), "host_runner_sha256": sha_file(__file__),
                      "predecessor": protocol["predecessor"], "execution_authorized": False}
            once_write_json(point / "INTENT.json", intent)
        raw = point / "EVENTS.json"
        receipt = point / "RECEIPT.json"
        pending = point / "PENDING.json"
        with closing(ResourceBroker(point / "leases.sqlite", adapter)) as broker:
            def lease_state(row):
                return broker.db.execute(
                    "SELECT state,actual,telemetry_mode FROM leases WHERE id=? AND agent_id=? AND resource='cpu'",
                    (row["lease_id"], LEASE_AGENT)).fetchone()

            if receipt.is_file():
                row = load_json(receipt)
                require(row["intent_sha256"] == sha_file(point / "INTENT.json")
                        and digest(json.loads(verified_bytes(raw, row["events_sha256"]))) == row["result_digest"]
                        and lease_state(row) == ("RELEASED", row["cpu_seconds"], "OBSERVED"),
                        "sealed measurement or lease drift")
                return {"reused": True, **row}
            if pending.is_file():
                prepared = load_json(pending)
                result, row = prepared["result"], prepared["receipt"]
                require(row["intent_sha256"] == sha_file(point / "INTENT.json")
                        and row["result_digest"] == digest(result), "pending evidence drift")
                if lease_state(row) == ("ACTIVE", None, "OBSERVED"):
                    check_stop(stop)
                    broker.release(row["lease_id"], actual=row["cpu_seconds"])
            else:
                require(not raw.exists(), "raw events lack a pending receipt")
                broker.recover()
                lease = broker.acquire(resource="cpu", estimate=CPU_BUDGET, agent_id=LEASE_AGENT,
                                       observation=adapter.observe_cpu().to_dict())
                actual = None
                try:
                    result = run_worker(point, stop, manifest_sha)
                    meters = result["meters"]
                    measured = [m["scope"]["cpu_usec"] for m in meters if m["scope"] is not None]
                    if len(measured) == len(meters) == 5:
                        actual = sum(measured) / 1e6
                    require(actual is not None and 0 < actual <= CPU_BUDGET
                            and [m["role"] for m in meters] == ["core", "baseline", "world", "evaluator", "probe"]
                            and [m["exit_code"] for m in meters] == [0, 0, 0, 0, 1]
                            and all(m["terminated_by"] is None and m["scope"]["oom_kill"] == 0
                                    and m["scope"]["memory_max_bytes"] == m["limits"]["memory_mib"] * 2**20
                                    for m in meters), "missing or abnormal metered OS evidence")
                    with stop_boundary(adapter, stop):
                        row = {"intent_sha256": sha_file(point / "INTENT.json"), "result_digest": digest(result),
                               "lease_id": lease, "cpu_seconds": actual, "execution_authorized": False}
                        once_write_json(pending, {"receipt": row, "result": result})
                finally:
                    broker.release(lease, actual=actual)
            require(lease_state(row) == ("RELEASED", row["cpu_seconds"], "OBSERVED"), "unsettled CPU lease")
            with stop_boundary(adapter, stop):
                once_write_json(raw, result)
                row = {**row, "events_sha256": sha_file(raw)}
                once_write_json(receipt, row)
            return {"reused": False, **row}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python -m pm_autonomous.e0_phase4_candidate PHASE3_TASK VALIDATION_DIRECTORY")
    print(json.dumps(run(*map(Path, sys.argv[1:])), sort_keys=True))
