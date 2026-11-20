"""Continue the existing held E0 engineering task with versioned evidence."""
from contextlib import closing, contextmanager, ExitStack
import os
from pathlib import Path
import re
import subprocess
import time

from .adapters import get_platform_adapter
from .broker import ResourceBroker
from .core import Ledger, atomic_write_json, digest, load_json, once_write_json, sha_file
from .e0_development_fixture import (
    CYCLE_ID, CONTRACT, HERE, SOURCE_CYCLE, TASK_ID, TASK_SHA, check_stop, inside, linux_paths, require, seconds,
)
from .program_supervisor import verify_e0_contract_document
from .supervisor import default_runtime_paths

VERSION = "E0_CAUSAL_EVIDENCE_V3"
SOURCES = (
    "e0_phase3_development.py", "e0_phase3_run.py", "e0_phase3_world.py", "e0_phase3_check.py", "e0_phase3_review.py",
    "e0_phase3_backup.py", "e0_phase2_custody.json", "e0_inquiry_core.py", "e0_fixture_run.py", "e0_sandbox.py",
    "e0_development_fixture.py", "codex_orchestrator.py", "program_supervisor.py", "broker.py", "drive_sync.py",
    "run_codex_windows.ps1", "seed_audit_job.py", "core.py", "slots.py", "adapters/base.py",
    "adapters/windows.py", "adapters/linux.py", "adapters/__init__.py",
    "docs/E0_CONTRACT_DRAFT_KO.md", "../track_b_origin/environment.py",
)
CONTRACT_PATH = HERE / "docs/E0_PHASE3_CONTRACT_KO.md"
PROTOCOL_PATH = HERE / "e0_phase3_protocol.json"
PHASE2_MANIFEST = HERE / "e0_phase2_custody.json"
STAGES = {
    "isolation": (), "cpu": (), "wall": (), "memory": (), "measure": (),
    "qualify": ("measure",), "reuse": ("measure", "qualify"), "replay": ("measure", "qualify", "reuse"),
}


def check_paths(point):
    for p in [point, *point.rglob("*")]:
        require(not p.is_symlink() and not getattr(p, "is_junction", lambda: False)(),
                "redirect in E0 custody")


def predecessor(paths, selection, work):
    task = load_json(paths.research_root / f"program/development/{TASK_ID}.json")
    require(selection.get("development_task_id") == TASK_ID == task["task_id"]
            and selection.get("development_task_sha256") == digest(task) == TASK_SHA
            and selection.get("development_source_cycle_id") == SOURCE_CYCLE == task["source_cycle_id"]
            and selection.get("development_contract") == CONTRACT == task["contract"]
            and selection.get("development_contract_sha256") == verify_e0_contract_document()
            and selection.get("execution_authorized") is task["execution_authorized"] is False
            and task["scope"] == "ISOLATED_ENGINEERING_ONLY", "Phase 3 selection or authority drift")
    point = work / f"program/development/{TASK_ID}"
    manifest = load_json(PHASE2_MANIFEST)
    require(point.is_dir() and point.resolve() == point, "missing or redirected Phase 2 custody")
    check_paths(point)
    with get_platform_adapter().host_lock(point / "development.lock"):
        check_paths(point)
        require(all((point / name).is_file() and sha_file(point / name) == checksum
                    for name, checksum in manifest["files"].items()), "Phase 2 frozen custody differs")
        parent = load_json(point / "INTENT.json")
        review = load_json(point / "INDEPENDENT_REVIEW.json")
        require(parent["held_failure_hash"] == selection["held_failure_hash"]
                and parent["task_sha256"] == TASK_SHA
                and review["execution_authorized"] is False and review["verdict"] == "NEEDS_MORE_EVIDENCE"
                and load_json(point / "review.json")["result"]["action_difference_from_A"]["F"] == 0,
                "Phase 3 does not match its preregistered predecessor gap")
    return {"task_id": TASK_ID, "review_sha256": manifest["files"]["INDEPENDENT_REVIEW.json"],
            "ledger_sha256": manifest["files"]["events.jsonl"], "review_thread": review["thread_id"],
            "dependency_sha256": sha_file(PHASE2_MANIFEST)}


def job_binding(selection, parent, *, isolated_validation):
    scope = "ISOLATED_VALIDATION" if isolated_validation else "CANONICAL_DEVELOPMENT"
    identity = {"version": VERSION, "parent_task": parent["task_id"], "task_sha256": TASK_SHA,
                "custody_scope": scope,
                "predecessor_review_sha256": parent["review_sha256"]}
    job = "dev-" + digest(identity)[:24]
    return {
        **identity, "schema": "pm_e0_development_followup_v1", "task_id": job, "predecessor": parent,
        "held_cycle_id": CYCLE_ID, "held_failure_hash": selection["held_failure_hash"],
        "original_contract_sha256": selection["development_contract_sha256"],
        "contract_sha256": sha_file(CONTRACT_PATH), "protocol_sha256": sha_file(PROTOCOL_PATH),
        "sources": {name: sha_file(HERE / name) for name in SOURCES},
        "evidence_gap": "SEMANTIC_MECHANISM_AND_INDEPENDENT_REPLAY", "execution_authorized": False,
    }


@contextmanager
def stop_boundary(adapter, stop):
    deadline = time.monotonic() + 2
    with ExitStack() as stack:
        while True:
            check_stop(stop)
            try:
                stack.enter_context(adapter.host_lock(stop.parent / "operator-stop.lock"))
                break
            except RuntimeError as exc:
                if str(exc) != "ALREADY_RUNNING" or time.monotonic() >= deadline:
                    raise
                time.sleep(.025)
        check_stop(stop)
        yield


def run_stage(point, stage, stop, custody):
    prefix, args = linux_paths(HERE / "e0_phase3_run.py", stop, custody)
    check_stop(stop)
    with (point / f"{stage}.stdout.part").open("wb") as out, (point / f"{stage}.stderr.part").open("wb") as err:
        with stop_boundary(get_platform_adapter(), stop):
            proc = subprocess.Popen([*prefix, "/usr/bin/python3", "-B", args[0], stage, *args[1:]],
                                    stdin=subprocess.PIPE, stdout=out, stderr=err,
                                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        try:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline and not stop.exists() and proc.poll() is None:
                time.sleep(.05)
            expired = time.monotonic() >= deadline
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired as exc:
                    check_stop(stop)
                    raise RuntimeError("UNKNOWN_OUTCOME:Phase 3 sandbox process cleanup unconfirmed") from exc
    check_stop(stop)
    if expired:
        raise RuntimeError(f"DEVELOPMENT_STAGE_FAILURE:{stage}:host wall deadline exceeded")
    if proc.returncode:
        detail = (point / f"{stage}.stderr.part").read_text(encoding="utf-8", errors="replace")[-1500:]
        if "E0_WORKER_ACTIVE" in detail:
            raise RuntimeError("WAIT_RESOURCE:previous E0 sandbox still active")
        raise RuntimeError(f"DEVELOPMENT_STAGE_FAILURE:{stage}:{proc.returncode}:{detail}")
    output = load_json(point / f"{stage}.stdout.part")
    require(set(output) == {"result", "meters"} and isinstance(output["result"], dict)
            and isinstance(output["meters"], list), "Phase 3 sandbox envelope")
    return output


def stage_receipt(paths, point, stage, intent, stop, ledger):
    adapter = get_platform_adapter()
    result = point / f"{stage}.json"
    pending = point / f"{stage}.pending.json"
    with closing(ResourceBroker(paths.broker_root / "ledger/leases.sqlite", adapter)) as broker:
        if not result.is_file() and pending.is_file():
            cached = load_json(pending)
            verify_meter(cached, intent)
            state = lease_state(broker, cached, paths.agent_id)
            if state == ("ACTIVE", None, "OBSERVED"):
                # Only a fully collected sandbox result may settle its abandoned lease.
                check_stop(stop)
                broker.release(cached["lease_id"], actual=cached["metered_cpu_seconds"])
                state = lease_state(broker, cached, paths.agent_id)
            require(state == ("RELEASED", cached["metered_cpu_seconds"], "OBSERVED"), "pending stage lease drift")
            with stop_boundary(adapter, stop):
                check_stop(stop)
                once_write_json(result, cached)
            pending.unlink()
        if not result.is_file():
            check_stop(stop)
            broker.recover()
            lease = broker.acquire(resource="cpu", estimate=5, agent_id=paths.agent_id + "-e0-phase3",
                                   observation=adapter.observe_cpu().to_dict())
            output = None
            try:
                output = run_stage(point, stage, stop, point / f"{stage}.input.json")
                cached = {**output, "binding": intent, "lease_id": lease, "metered_cpu_seconds": seconds(output)}
                verify_meter(cached, intent)
                with stop_boundary(adapter, stop):
                    once_write_json(pending, cached)
            finally:
                broker.release(lease, actual=seconds(output) if output is not None else None)
            with stop_boundary(adapter, stop):
                check_stop(stop)
                once_write_json(result, cached)
            pending.unlink()
        if pending.is_file():
            require(load_json(pending) == load_json(result), "completed stage differs from pending evidence")
            pending.unlink()
        body = load_json(result)
        verify_meter(body, intent)
        require(lease_state(broker, body, paths.agent_id) == ("RELEASED", body["metered_cpu_seconds"], "OBSERVED"),
                "stage CPU lease drift")
        entry = {**intent, "result_sha256": sha_file(result), "lease_id": body["lease_id"]}
        with stop_boundary(adapter, stop):
            check_stop(stop)
            ledger.add("DEVELOPMENT_STAGE", entry)
        return body


def lease_state(broker, body, agent_id):
    return broker.db.execute("SELECT state,actual,telemetry_mode FROM leases WHERE id=? AND agent_id=? AND resource='cpu'",
                             (body["lease_id"], agent_id + "-e0-phase3")).fetchone()


def verify_meter(body, intent):
    require(body["binding"] == intent and bool(re.fullmatch("[a-f0-9]{32}", body["lease_id"]))
            and seconds(body) == body["metered_cpu_seconds"] > 0, "Phase 3 meter binding")


def run_phase3(paths, selection, stop, progress, *, development_root, reviewer_cli, isolated_validation, sync_git, sync_drive):
    """Resume one bounded follow-up. A completed version never selects itself again."""
    check_stop(stop)
    root = paths.research_root.resolve()
    canonical = default_runtime_paths().research_root.resolve()
    require(isolated_validation is (root != canonical)
            and sync_git is sync_drive and not (isolated_validation and sync_git), "Phase 3 runtime publication scope")
    work = Path(development_root or root.parent / "e0-development").resolve()
    require(not inside(work, canonical.parent) and not inside(work, root) and not inside(work, HERE.parent.resolve()),
            "Phase 3 development root overlaps official custody")
    parent = predecessor(paths, selection, work)
    binding = job_binding(selection, parent, isolated_validation=isolated_validation)
    job = binding["task_id"]
    point = work / "program" / "development" / job
    require(point.resolve() == point, "Phase 3 work path redirects")
    protocol = load_json(PROTOCOL_PATH)
    adapter = get_platform_adapter()

    def report(status, **body):
        return {"status": status, "task_id": job, "parent_task_id": TASK_ID,
                "version": VERSION, "execution_authorized": False, **body}

    def stopped_write(path, value):
        with stop_boundary(adapter, stop):
            check_stop(stop)
            once_write_json(path, value)

    check_paths(point)
    with adapter.host_lock(point / "development.lock"), ExitStack() as stack:
        check_paths(point)
        ledger = stack.enter_context(closing(Ledger(point / "events.sqlite")))
        ledger.verify()
        intents = ledger.records("DEVELOPMENT_INTENT")
        require(intents in ([], [binding]), "Phase 3 ledger intent drift")
        if intents:
            require((point / "INTENT.json").is_file(), "missing committed Phase 3 intent")
        stopped_write(point / "INTENT.json", binding)
        if not intents:
            with stop_boundary(adapter, stop):
                ledger.add("DEVELOPMENT_INTENT", binding)
            progress(report("PHASE3_SELECTED"))
        committed = ledger.records("DEVELOPMENT_STAGE")
        require([row["stage"] for row in committed] == list(STAGES)[:len(committed)], "Phase 3 stage sequence drift")
        original_count = len(committed)
        results = {}
        failure = None
        for index, (stage, inputs) in enumerate(STAGES.items()):
            check_stop(stop)
            stage_path = point / f"{stage}.json"
            if stage == "reuse" and results["qualify"]["result"]["status"] != "RECALCULATED":
                failure = results["qualify"]["result"]
                break
            packet = {"protocol": protocol, "intent": binding,
                      **{name: {"result": results[name]["result"]} for name in inputs}}
            input_file = point / f"{stage}.input.json"
            intent_file = point / f"{stage}.intent.json"
            if index < original_count:
                require(input_file.is_file() and intent_file.is_file() and stage_path.is_file(), "missing committed evidence")
            stopped_write(input_file, packet)
            intent = {"stage": stage, "input_sha256": sha_file(input_file), "intent_sha256": digest(binding),
                      "source_receipts": {name: sha_file(point / f"{name}.json") for name in inputs},
                      "execution_authorized": False}
            stopped_write(intent_file, intent)
            if index < original_count:
                body = load_json(stage_path)
                verify_meter(body, intent)
                require(committed[index] == {**intent, "result_sha256": sha_file(stage_path), "lease_id": body["lease_id"]},
                        f"committed {stage} receipt drift")
            else:
                failures = [row for row in ledger.records("DEVELOPMENT_STAGE_FAILURE") if row["stage"] == stage]
                if len(failures) == 2:
                    failure = {"status": "NO_NEW_EVIDENCE", "stage": stage, "failure": failures[-1]["reason"]}
                    break
                progress(report("PHASE3_RUNNING", stage=stage))
                try:
                    body = stage_receipt(paths, point, stage, intent, stop, ledger)
                except RuntimeError as exc:
                    if not str(exc).startswith("DEVELOPMENT_STAGE_FAILURE:"):
                        raise
                    with stop_boundary(adapter, stop):
                        ledger.add("DEVELOPMENT_STAGE_FAILURE", {"stage": stage, "attempt": len(failures) + 1,
                                                                 "reason": str(exc)})
                    if not failures:
                        return report("PHASE3_RETRYABLE_FAILURE", stage=stage, reason=str(exc))
                    failure = {"status": "NO_NEW_EVIDENCE", "stage": stage, "failure": str(exc)}
                    break
            results[stage] = body
        require(len(committed) <= len(results), "stages committed after a failed predecessor")
        if results.get("replay", {}).get("result", {}).get("status") == "INDEPENDENT_CHECK_MISMATCH":
            failure = results["replay"]["result"]
        check_stop(stop)
        projection = point / "events.jsonl"
        prior_measurement = point / "MEASUREMENT.json"
        if prior_measurement.is_file():
            recorded = load_json(prior_measurement)
            require(projection.is_file() and recorded["ledger_sha256"] == sha_file(projection)
                    and recorded["ledger_head"] == ledger.verify(), "sealed ledger projection drift")
        else:
            ledger.export_jsonl(projection)
        summary = failure or results["replay"]["result"]
        compact = {key: value for key, value in summary.items() if key != "reuse_rows"}
        outcome = {"task_id": job, "intent_sha256": digest(binding), "summary": compact,
                   "stage_receipts": {stage: sha_file(point / f"{stage}.json") for stage in results},
                   "ledger_head": ledger.verify(), "ledger_sha256": sha_file(point / "events.jsonl"),
                   "execution_authorized": False}
        stopped_write(point / "MEASUREMENT.json", outcome)
        from .e0_phase3_review import review_phase3
        review = review_phase3(point, binding, stop, reviewer_cli)
        details = {"phase2": parent, "stages_reused": original_count,
                   "stages_executed": len(results) - original_count, "measurement_sha256": sha_file(point / "MEASUREMENT.json"),
                   "verdict": "REJECT" if failure or (review and review["verdict"] == "REJECT") else "NEEDS_MORE_EVIDENCE",
                   "mechanism": summary.get("mechanism"), "failure": failure}
        if not review:
            return report("PHASE3_REVIEW_PENDING", **details)
        details["independent_review_sha256"] = sha_file(point / "INDEPENDENT_REVIEW.json")
        reason = "INDEPENDENT_CHECK_OR_STAGE_FAILURE" if failure else "NO_FROZEN_SUCCESSOR_CONTRACT"
        if not failure and review["verdict"] == "REJECT":
            reason = ("INDEPENDENT_REVIEW_MISMATCH" if review.get("recount_status") == "INDEPENDENT_REVIEW_MISMATCH"
                      else "INDEPENDENT_REVIEW_REJECTED")
            failure = {"status": reason}
            details["failure"] = failure
        from .e0_phase3_backup import check_published, preserve

        disposition = point / "DISPOSITION.json"
        historical = disposition.is_file()
        if historical:
            backup = check_published(point, binding, stop, isolated_validation=isolated_validation)
        else:
            backup = preserve(point, paths.repo_root, binding, stop, isolated_validation=isolated_validation,
                              sync_git=sync_git, sync_drive=sync_drive)
        if backup["status"] != ("LOCAL_ISOLATED_ONLY" if isolated_validation else "VERIFIED"):
            return report("PHASE3_BACKUP_PENDING", backup=backup, **details)
        terminal = {"schema": "pm_e0_development_disposition_v1", "task_id": job,
                    "status": "NO_NEW_EVIDENCE" if failure else "NO_ELIGIBLE_DEVELOPMENT",
                    "reason": reason,
                    "mechanism": summary.get("mechanism"), "verdict": details["verdict"],
                    "measurement_sha256": details["measurement_sha256"],
                    "independent_review_sha256": details["independent_review_sha256"],
                    "backup": backup, "execution_authorized": False}
        stopped_write(disposition, terminal)
        return report(terminal["status"], backup=backup, prior_disposition_reused=historical, **details)
