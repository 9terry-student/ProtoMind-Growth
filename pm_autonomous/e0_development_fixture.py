"""Run and retain the single verified, synthetic-only E0 development task."""
from contextlib import closing
import json
import os
from pathlib import Path
import re
import subprocess
import time

from .adapters import get_platform_adapter
from .broker import ResourceBroker
from .core import CONTINUOUS_AUTONOMOUS_AUTHORITY_ID, Ledger, atomic_write_json, digest, load_json, sha_file
from .seed_audit_job import job_dir
from .supervisor import default_runtime_paths


CYCLE_ID = "ag-1acbffce20092ea8"
TASK_ID = "dev-72360ed7061ab312d131a641"
TASK_SHA = "9ceb62e83a7ccc9ca00f7ac70acdcc809a9b941b278272d15dd9679e9bf685a9"
SOURCE_CYCLE = "ag-588475e8cf1f7b9a"
CONTRACT = "pm_e0_self_inquiry_v1"
CORE_SOURCE = "7ecda253d680d746a8388d82c897bd5c0f6d7ecc"
STAGES = ("isolation", "cpu", "wall", "memory", "measure", "review")
CODE = ("e0_development_fixture.py", "e0_inquiry_core.py", "e0_origin_fixture.py",
        "e0_fixture_run.py", "e0_evidence_review.py", "e0_sandbox.py", "e0_development_review.py")
HERE = Path(__file__).resolve().parent


def require(ok, reason):
    if not ok:
        raise RuntimeError(f"INTEGRITY_FAILURE:E0 development:{reason}")


def check_stop(stop):
    if stop.exists():
        raise RuntimeError("STOPPED:operator stop before E0 development stage")


def create_or_verify(path, value):
    if path.exists():
        require(load_json(path) == value, f"{path.name} drift")
    else:
        atomic_write_json(path, value)


def inside(path, other):
    return path == other or path.is_relative_to(other) or other.is_relative_to(path)


def linux_paths(*paths):
    if os.name != "nt":
        return [], [str(path) for path in paths]
    prefix = ["wsl.exe", "-d", "Ubuntu", "--exec"]
    try:
        resolved = [subprocess.check_output([*prefix, "wslpath", "-a", str(path)],
                                            timeout=10, encoding="utf-8").strip() for path in paths]
    except (subprocess.SubprocessError, OSError) as exc:
        raise RuntimeError("WAIT_RESOURCE:E0 WSL runtime unavailable") from exc
    return prefix, resolved


def run_stage(stage, point, stop, source):
    prefix, args = linux_paths(HERE / "e0_fixture_run.py", stop, source)
    check_stop(stop)
    with (point / f"{stage}.stdout.part").open("wb") as out, (point / f"{stage}.stderr.part").open("wb") as err:
        proc = subprocess.Popen([*prefix, "/usr/bin/python3", "-B", args[0], stage, args[1], args[2]],
                                stdin=subprocess.PIPE, stdout=out, stderr=err)
        try:
            deadline = time.monotonic() + 45
            while proc.poll() is None:
                if stop.exists() or time.monotonic() > deadline:
                    # Closing the owner channel triggers removal of all Linux role cgroups.
                    proc.stdin.close()
                    try:
                        proc.wait(timeout=6)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    check_stop(stop)
                    raise RuntimeError("WAIT_RESOURCE:E0 sandbox supervisor exceeded its deadline")
                time.sleep(.05)
        finally:
            if not proc.stdin.closed:
                proc.stdin.close()
    check_stop(stop)
    if proc.returncode:
        err = (point / f"{stage}.stderr.part").read_text(encoding="utf-8", errors="replace")
        if "E0_WORKER_ACTIVE" in err:
            raise RuntimeError("WAIT_RESOURCE:previous E0 sandbox still active")
        raise RuntimeError(f"WAIT_RESOURCE:E0 {stage} exited {proc.returncode}: {err[-1000:]}")
    output = load_json(point / f"{stage}.stdout.part")
    require(set(output) == {"result", "meters"} and isinstance(output["result"], dict)
            and isinstance(output["meters"], list), "unexpected sandbox envelope")
    return output


def seconds(output):
    meters = output["meters"]
    if "limits" in output["result"]:
        meters = [*meters, output["result"]]
    return sum(row["scope"]["cpu_usec"] / 1e6 if row["scope"] else
               row["cpu_ns"] / 1e9 + row["launcher_cpu_seconds"] for row in meters)


def run_development(paths, selection, stop, progress, *, development_root=None, reviewer_cli=None):
    """Use the verified supervisor selection, shared CPU broker, and separate development ledger."""
    root = paths.research_root.resolve()
    canonical = default_runtime_paths().research_root.resolve()
    work = Path(development_root or root.parent / "e0-development").resolve()
    require(not inside(work, canonical.parent) and not inside(work, root)
            and not inside(work, HERE.parent.resolve()), "development root overlaps a protected root")
    task_path = root / "program/development" / f"{TASK_ID}.json"
    task = load_json(task_path)
    require(digest(task) == selection.get("development_task_sha256") == TASK_SHA
            and selection.get("development_task_id") == task["task_id"] == TASK_ID
            and selection.get("development_source_cycle_id") == task["source_cycle_id"] == SOURCE_CYCLE
            and selection.get("development_contract") == task["contract"] == CONTRACT
            and task["authority_id"] == CONTINUOUS_AUTONOMOUS_AUTHORITY_ID
            and selection.get("execution_authorized") is task["execution_authorized"] is False
            and task["scope"] == "ISOLATED_ENGINEERING_ONLY", "unauthorized task")
    point = job_dir(work, task)
    binding = {"schema": "pm_e0_isolated_development_v2", "task_id": TASK_ID, "task_sha256": TASK_SHA,
               "source_cycle_id": SOURCE_CYCLE, "core_source_commit": CORE_SOURCE,
               "contract_sha256": sha_file(HERE / "docs/E0_CONTRACT_DRAFT_KO.md"),
               "held_failure_hash": selection["held_failure_hash"],
               "sources": {name: sha_file(HERE / name) for name in CODE},
               "origin_sha256": sha_file(HERE.parent / "track_b_origin/environment.py"),
               "fixture": "E0_FIXED_PUBLIC_SYNTHETIC_V2", "execution_authorized": False}
    check_stop(stop)
    adapter = get_platform_adapter()
    with adapter.host_lock(point / "development.lock"):
        require(all(not p.is_symlink() and not getattr(p, "is_junction", lambda: False)()
                    for p in point.rglob("*")),
                "development artifact contains a filesystem redirect")
        create_or_verify(point / "INTENT.json", binding)
        with closing(Ledger(point / "events.sqlite")) as ledger:
            ledger.verify()
            intents = ledger.records("DEVELOPMENT_INTENT")
            require(intents in ([], [binding]), "ledger intent drift")
            if not intents:
                ledger.add("DEVELOPMENT_INTENT", binding)
                progress({"status": "DEVELOPMENT_WORKER_SELECTED", "task_id": TASK_ID})
            entries = ledger.records("DEVELOPMENT_STAGE")
            require([row["stage"] for row in entries] == list(STAGES[:len(entries)]), "stage ledger order drift")
            source = point / "INTENT.json"
            resumed = len(entries)
            for index, stage in enumerate(STAGES):
                check_stop(stop)
                result = point / f"{stage}.json"
                intent = {"stage": stage, "input_sha256": sha_file(source), "intent_sha256": digest(binding)}
                saved = point / f"{stage}.intent.json"
                if index < resumed:
                    require(saved.is_file() and load_json(saved) == intent, f"{stage} intent missing")
                else:
                    create_or_verify(saved, intent)
                if index >= resumed and not result.is_file():
                    progress({"status": "DEVELOPMENT_RUNNING", "task_id": TASK_ID, "stage": stage})
                    with closing(ResourceBroker(paths.broker_root / "ledger/leases.sqlite", adapter)) as broker:
                        broker.recover()
                        lease = broker.acquire(resource="cpu", estimate=5, agent_id=paths.agent_id + "-e0",
                                               observation=adapter.observe_cpu().to_dict())
                        output = None
                        try:
                            output = run_stage(stage, point, stop, source)
                        finally:
                            broker.release(lease, actual=seconds(output) if output is not None else None)
                        check_stop(stop)
                        atomic_write_json(result, {**output, "binding": intent, "lease_id": lease,
                                                  "metered_cpu_seconds": seconds(output)})
                require(result.is_file(), f"{stage} committed result is missing")
                body = load_json(result)
                require(body.get("binding") == intent and re.fullmatch("[0-9a-f]{32}", body.get("lease_id", "")),
                        f"{stage} receipt binding drift")
                entry = {**intent, "result_sha256": sha_file(result), "lease_id": body["lease_id"]}
                if index < resumed:
                    require(entries[index] == entry, f"{stage} committed result hash drift")
                else:
                    # A crash after atomic result publication can recover the same result and lease.
                    with closing(ResourceBroker(paths.broker_root / "ledger/leases.sqlite", adapter)) as broker:
                        state = broker.db.execute(
                            "SELECT state,actual,telemetry_mode FROM leases WHERE id=?", (body["lease_id"],)
                        ).fetchone()
                    require(state == ("RELEASED", body["metered_cpu_seconds"], "OBSERVED"),
                            f"{stage} lease receipt is missing")
                    ledger.add("DEVELOPMENT_STAGE", entry)
                source = result
            projection = point / "events.jsonl"
            ledger.export_jsonl(projection)
            verdict = load_json(source)["result"]
            from .e0_development_review import independent_review
            review = independent_review(point, binding, verdict, stop, reviewer_cli)
            return {"task_id": TASK_ID, "status": "INDEPENDENT_REVIEW_RECORDED" if review else
                    "INDEPENDENT_REVIEW_PENDING", "verdict": review["verdict"] if review else verdict["verdict"],
                    "fixture_verdict": verdict["verdict"], "receipt_sha256": sha_file(source),
                    "independent_review_sha256": digest(review) if review else None,
                    "stages_executed": len(STAGES) - resumed, "stages_reused": resumed,
                    "development_ledger_head": ledger.verify(), "execution_authorized": False}
