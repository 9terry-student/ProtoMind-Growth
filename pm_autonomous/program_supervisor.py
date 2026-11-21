"""Program-level decisions at verified experiment boundaries."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from .adapters import get_platform_adapter
from .core import (
    CONTINUOUS_AUTONOMOUS_AUTHORITY_ID, Ledger, ResearchMemoryManager, RuntimePaths, atomic_write_json,
    digest, load_json, load_scientific_hold, once_write_json, sha_file, utc_now_iso,
)
from .p18_observation import _verified_slot
from .slots import RoleSlotLedger
from .seed_audit_job import REVIEW_EVENT, TASK_EVENT, completed_review, job_dir, task_document
from .seed_audit import RAW_SOURCES
from .preregistration import CONTRACT, HOLD_FILE, INDEPENDENCE, INSUFFICIENT, REJECTION, UNSUPPORTED
from .succession import (
    DEV_SCOPE, EVENT as EXPERIMENT_SUCCESSION_EVENT, FILE, PARTITION_POWER_HOLD,
    inspect_prereg_rejection, require_continuous_authority,
)

SCHEMA = "pm_program_preexecution_succession_v1"
EVENT = "PROGRAM_RESEARCH_SUCCESSION"
DEVELOPMENT_EVENT = "PROGRAM_CONTRACT_DEVELOPMENT_QUEUED"
UNSUPPORTED_REPLAY = "WAIT_PROTOCOL:p18_independent_empirical:unsupported_replay_mapping"
E0_CONTRACT = "pm_e0_self_inquiry_v1"
E0_CONTRACT_DOCUMENT = Path(__file__).with_name("docs") / "E0_CONTRACT_DRAFT_KO.md"
E0_CONTRACT_SHA256 = "645a3b346bc96cc2438f8f5f037a168ad41bb73bf4cbb4b390f34cc506dc368a"
E0_HOLD_MAPPING = "pm_e0_scientific_hold_v1"
DEVELOPMENT_WAIT = "PROGRAM_DEVELOPMENT_WAIT"
POST_REJECTION = "pm_program_post_prereg_rejection_succession_v1"
SELECTION_FILE = "PROGRAM_RESEARCH_SELECTION.json"
RESUME_APPROVAL = "pm_explicit_user_resume_approval_v1"
RESUME_SCOPE = "CONTINUOUS_RESEARCH_ONLY"
E0_PRECURSOR = "H-P18-POST-C22-E0-QUESTION-INTERVENTION-PREREQUISITE-V1"
# This legacy Director used prose before the program assigned typed development work.
E0_HOLD_SHA256 = "d60021ecae361e387da9e79e5681715d5fcd292e4dd163f4766431082aa409c9"
HISTORICAL_SEED_AUDIT_SOURCE = "8277d8ce8accedc7e8b5069cc2d23a8809e250d2"
ALIASES = {
    "WAIT_RESET": "PROGRAM_WAIT_RESET",
    "SEED_AUDIT_REVIEW": "PROGRAM_DEVELOPMENT_REVIEW",
    "DEVELOPMENT_WORKER_SELECTED": "PROGRAM_DEVELOPMENT_SELECTED",
    "DEVELOPMENT_RUNNING": "PROGRAM_DEVELOPMENT_RUNNING",
    "WAIT_RESOURCE": "PROGRAM_WAIT_RESOURCE",
    "WAIT_BACKUP": "PROGRAM_WAIT_MAINTENANCE",
    "WAIT_PROTOCOL": "PROGRAM_BLOCKED_PROTOCOL",
    "SCIENTIFIC_HOLD": "PROGRAM_BLOCKED_PROTOCOL",
    "WAIT_AUTHORITY": "PROGRAM_BLOCKED_AUTHORITY",
    "WAIT_AUTHORITY_IDLE": "PROGRAM_BLOCKED_AUTHORITY",
    "FORBIDDEN_OPERATION": "PROGRAM_BLOCKED_AUTHORITY",
    "ORDINARY_USAGE_DENIED": "PROGRAM_BLOCKED_AUTHORITY",
    "PAID_GATE_BLOCKED": "PROGRAM_BLOCKED_BILLING",
    "UNKNOWN_OUTCOME": "PROGRAM_BLOCKED_INTEGRITY",
    "INTEGRITY_FAILURE": "PROGRAM_BLOCKED_INTEGRITY",
    "CODEX_RESPONSE_INVALID": "PROGRAM_BLOCKED_INTEGRITY",
}


def stop_state(path: Path) -> tuple[str, dict]:
    """Legacy or unverifiable stops remain binding, including invalid JSON."""
    try:
        data = load_json(path)
    except (ValueError, OSError):
        data = {}
    verified_request = isinstance(data, dict) and (
        data.get("schema") == "pm_operator_stop_v1" and data.get("reason") == "CLI_STOP"
        and bool(data.get("operator")) and bool(data.get("requested_at"))
    )
    return (
        "PROGRAM_STOPPED_BY_USER" if verified_request else "PROGRAM_BLOCKED_AUTHORITY",
        {"stop_sha256": sha_file(path), "reason": "operator stop" if verified_request
         else "stop request requires provenance and release authority"},
    )


def release_legacy_stop(paths: RuntimePaths, evidence_dir: Path, approval_sha256: str) -> Path:
    """Apply an explicitly pinned operator-supplied approval to one archived legacy stop."""
    state = paths.research_root / "state"
    stop = state / "STOP_REQUEST.json"
    approval_file = evidence_dir / "USER_RESUME_APPROVAL.json"
    approval_bytes = approval_file.read_bytes()
    if sha256(approval_bytes).hexdigest() != approval_sha256:
        raise RuntimeError("WAIT_AUTHORITY:resume approval hash mismatch")
    approval = json.loads(approval_bytes)
    stop_sha256 = approval.get("stop_sha256", "")
    if (
        approval.get("schema") != RESUME_APPROVAL
        or approval.get("authority_id") != CONTINUOUS_AUTONOMOUS_AUTHORITY_ID
        or approval.get("program") != paths.agent_branch
        or approval.get("scope") != RESUME_SCOPE
        or approval.get("prior_stop_origin") != "UNKNOWN"
        or not re.fullmatch(r"[a-f0-9]{64}", stop_sha256)
    ):
        raise RuntimeError("WAIT_AUTHORITY:resume approval scope mismatch")
    archived = evidence_dir / "operator-stops" / stop_sha256 / "STOP_REQUEST.json"
    backup = load_json(evidence_dir / "STOP_DRIVE_READBACK.json")
    if (
        sha_file(archived) != stop_sha256
        or sha_file(evidence_dir / "STOP_REQUEST.drive-readback.json") != stop_sha256
        or backup.get("sha256") != stop_sha256
        or not re.fullmatch(r"[A-Za-z0-9_-]+", backup.get("drive_file_id", ""))
    ):
        raise RuntimeError("INTEGRITY_FAILURE:legacy stop archive or server readback mismatch")
    adapter = get_platform_adapter()
    with adapter.host_lock(state / "codex-orchestrator.lock"), adapter.host_lock(state / "controller.lock"):
        with adapter.host_lock(state / "operator-stop.lock"):
            require_continuous_authority(paths)
            requested = load_json(stop)
            if (
                not isinstance(requested, dict) or set(requested) != {"reason", "requested_at"}
                or requested["reason"] != "CLI_STOP"
                or requested["requested_at"] != approval.get("prior_stop_requested_at")
                or sha_file(stop) != stop_sha256
            ):
                raise RuntimeError("WAIT_AUTHORITY:active stop differs from approved legacy request")
            release = state / "operator-stops" / f"{stop_sha256}.release.json"
            once_write_json(release, {
                "schema": "pm_legacy_stop_release_v1",
                "stop_sha256": stop_sha256,
                "approval_sha256": approval_sha256,
                "approval": approval,
                "stop_backup": backup,
            })
            stop.unlink()
            return release


def _require(condition, detail, category="INTEGRITY_FAILURE"):
    if not condition:
        raise RuntimeError(f"{category}:program succession:{detail}")


def verify_e0_contract_document() -> str:
    # Hash the frozen contract independently of the deployment instructions appended below it.
    text = E0_CONTRACT_DOCUMENT.read_text(encoding="utf-8")
    frozen, _, _ = text.partition("\n## 격리 개발 작업자\n")
    contract_hash = sha256((frozen.rstrip("\n") + "\n").encode("utf-8")).hexdigest()
    _require(contract_hash == E0_CONTRACT_SHA256, "E0 contract digest drift")
    return contract_hash


def selection_receipt(cycle: Path, proposal: dict, succession: dict) -> dict:
    return {
        "schema": "pm_program_selection_v1",
        "predecessor_cycle_id": succession["held_cycle_id"],
        "successor_cycle_id": cycle.name,
        "successor_preregistration_sha256": sha_file(cycle / "PROPOSAL.json"),
        "prior_hypothesis": succession["prior_hypothesis"],
        "successor_hypothesis": {key: proposal[key] for key in ("question", "mechanism", "falsifier")},
        "selection_rationale": proposal.get("selection_rationale"),
        "question_origin": "EXTERNAL_RESEARCH_AGENT",
    }


def verify_program_selection(paths: RuntimePaths, cycle: Path, proposal: dict, ledger: Ledger) -> bool:
    path = cycle / SELECTION_FILE
    _require(not path.is_symlink(), "symbolic program selection receipt")
    if not path.exists():
        return False
    succession = verify_program_successor(paths, cycle, ledger)
    _require(succession is not None and load_json(path) == selection_receipt(cycle, proposal, succession),
             "program selection receipt drift")
    return True


def _ledger_projection(root: Path, ledger: Ledger, persisted: list[tuple[str, dict]]) -> None:
    """Check the entire portable prefix before appending or recovering this transition."""
    ledger.verify()
    portable = root / "registry/events_snapshot.jsonl"
    rows = list(ledger.db.execute("SELECT seq, kind, payload, previous, hash FROM events ORDER BY seq"))
    with portable.open(encoding="utf-8") as stream:
        seen = 0
        for seen, line in enumerate(stream, 1):
            _require(seen <= len(rows), "portable ledger ahead of live ledger")
            seq, kind, payload, previous, row_hash = rows[seen - 1]
            _require(json.loads(line) == dict(seq=seq, kind=kind, payload=json.loads(payload),
                                             previous=previous, hash=row_hash), "portable ledger prefix changed")
    suffix = [(row[1], json.loads(row[2])) for row in rows[seen:]]
    _require(not suffix or any(suffix == persisted[i:] for i in range(len(persisted))),
             "live ledger contains an unverified suffix")


def _transition_prefix(ledger: Ledger, failure_hash: str, entries: list[tuple[str, dict]]) -> list[tuple[str, dict]]:
    failure = ledger.db.execute("SELECT seq FROM events WHERE hash=?", (failure_hash,)).fetchone()
    _require(failure is not None, "missing predecessor failure event")
    persisted = [(kind, json.loads(raw)) for kind, raw in ledger.db.execute(
        "SELECT kind,payload FROM events WHERE seq > ? ORDER BY seq", failure,
    )]
    _require(persisted == entries[:len(persisted)], "unrelated or conflicting events after held failure")
    return persisted


def _failure_receipt(slot: Path, failure: dict) -> dict:
    receipt = load_json(slot / "FAILURE.json")
    _require(receipt.get("schema") == "pm_slot_failure_v1" and receipt.get("slot_id") == slot.name
             and isinstance(receipt.get("message"), str)
             and {**failure, "message": receipt["message"][:500]} == failure
             and all(receipt.get(key) == failure[key] for key in ("category", "confirmed_failure")),
             "terminal role failure drift")
    return receipt


def _verify_parked_slots(paths: RuntimePaths, ledger: Ledger) -> None:
    """A role intent outside the current transition is safe only with a pinned pre-dispatch hold."""
    root = paths.research_root
    slots = RoleSlotLedger(root)
    for slot in slots.slots_dir.iterdir():
        if not slot.is_dir():
            continue
        job = slots.verify_slot_binding(slot)
        state = slots.snapshot(slot)
        if "result" in state:
            slots.read_result_evidence(slot)
            continue
        if "failure" in state:
            failure = _failure_receipt(slot, state["failure"])
            _require(failure.get("confirmed_failure") is True, f"unconfirmed slot {slot.name}", "UNKNOWN_OUTCOME")
            continue
        slots.verify_intent(slot, state)
        cycle_id = job["cycle_id"]
        _require(re.fullmatch(r"ag-[a-z0-9-]+", cycle_id), "invalid parked role cycle")
        hold = load_scientific_hold(root, cycle_id)
        _require(hold and hold.get("slot_id") == slot.name
                 and state["head"]["seq"] == 1 and job["role"] == "executor"
                 and not any((slot / name).exists() for name in ("CODEX_CLI", "RESULT_CAPSULE.json", "FAILURE.json"))
                 and not (root / "experiments" / cycle_id / "EXECUTOR_RESULT.json").exists()
                 and not any((paths.workspaces_root / "cycles" / cycle_id).rglob("SUBPROCESS_INTENT.json"))
                 and not any((root / "experiments" / cycle_id).rglob("SUBPROCESS_INTENT.json"))
                 and not any(e.get("cycle_id") == cycle_id for e in ledger.records("CYCLE_COMPLETED")),
                 f"unresolved job {slot.name}", "UNKNOWN_OUTCOME")


def _context(paths: RuntimePaths, cycle_id: str, ledger: Ledger) -> tuple[dict, dict | None]:
    root = paths.research_root
    _require(re.fullmatch(r"ag-[a-z0-9-]+", cycle_id), "invalid held cycle ID")
    cycle = root / "experiments" / cycle_id
    _require(cycle.resolve().parent == (root / "experiments").resolve(), "held cycle path")
    checkpoint = root / "checkpoints" / paths.agent_id / cycle_id / "VALIDATE_PROPOSAL.json"
    saved = load_json(checkpoint)
    status = saved["state"]
    hold_path = cycle / "SCIENTIFIC_HOLD.json"
    proposal_path = cycle / "PROPOSAL.json"
    proposal = load_json(proposal_path)
    hold = load_scientific_hold(root, cycle_id)
    category, reason = status.get("status"), status.get("reason")
    _require(saved["agent_id"] == status["agent_id"] == paths.agent_id
             and saved["cycle_id"] == cycle_id and saved["stage"] == status["stage"] == "VALIDATE_PROPOSAL"
             and Path(status["cycle_path"]).name == cycle_id and not status.get("pending_slot")
             and status["hypothesis_id"] == proposal["hypothesis_id"]
             and proposal.get("authority_id") == CONTINUOUS_AUTONOMOUS_AUTHORITY_ID
             and proposal.get("execution_scope") == DEV_SCOPE, "checkpoint or authority drift")
    if category == "SCIENTIFIC_HOLD":
        _require(hold and hold_path.is_file() and hold.get("schema") == "pm_scientific_hold_v1"
                 and not hold.get("slot_id") and proposal.get("scientific_hold_reason", "").strip() == hold["reason"]
                 and reason == f"SCIENTIFIC_HOLD:{cycle_id}:{hold['reason']}", "scope of scientific hold")
    else:
        _require(category == "WAIT_PROTOCOL" and reason in {UNSUPPORTED_REPLAY, PARTITION_POWER_HOLD} and not hold,
                 "unsupported program transition", "WAIT_PROTOCOL")
    failures = ledger.db.execute("SELECT payload, hash FROM events WHERE kind='FAILURE_REVISION' ORDER BY seq")
    terminal = [(event, row_hash) for raw, row_hash in failures
                if (event := json.loads(raw)).get("cycle_id") == cycle_id]
    _require(terminal and terminal[-1][0].get("status") == category and terminal[-1][0].get("error") == reason
             and all(e.get("status") in {"WAIT_PROTOCOL", "SCIENTIFIC_HOLD", "WAIT_RESOURCE"} for e, _ in terminal),
             "missing or conflicting terminal evidence")
    allowed = {"GOAL_SNAPSHOT.json", "PROPOSAL.json", "SCIENTIFIC_HOLD.json", "SCIENTIFIC_SUCCESSION.json",
               "INQUIRY_SELECTION.json", "roles/director/director-SLOT_RECEIPT.json",
               "roles/director/director-slot-attempts.json", "roles/director/director-slot-binding.json"}
    if verify_program_selection(paths, cycle, proposal, ledger):
        allowed.add(SELECTION_FILE)
    _require(all(not p.is_symlink() and (not p.is_file() or p.relative_to(cycle).as_posix() in allowed)
                 for p in cycle.rglob("*"))
             and not any(p.is_file() or p.is_symlink()
                         for area in (paths.workspaces_root / "cycles" / cycle_id, root / "artifacts" / cycle_id)
                         for p in area.rglob("*"))
             and not any(e.get("cycle_id") == cycle_id for key in ("CYCLE_COMPLETED", "PROPOSAL_FINGERPRINT")
                         for e in ledger.records(key)), "post-Director evidence exists", "UNKNOWN_OUTCOME")
    seed_registry = root / "authority/DEV_SEED_REGISTRY.json"
    if seed_registry.is_file():
        seeds = load_json(seed_registry)["batches"]
    else:
        # A fresh workspace has no development registry until its first batch.
        _require(not ledger.records("CYCLE_COMPLETED") and not ledger.records("PROPOSAL_FINGERPRINT"),
                 "missing development seed registry")
        seeds = []
    _require(not any(batch["purpose"].endswith(f":{cycle_id}") for batch in seeds),
             "held cycle has issued development seeds", "UNKNOWN_OUTCOME")

    slots = RoleSlotLedger(root)
    request, director = _verified_slot(slots, cycle, "director", Path("director"), proposal, proposal)
    _require(request["source"].get("goal_sha256") == digest(load_json(cycle / "GOAL_SNAPSHOT.json")),
             "Director frozen goal drift")
    receipts = []
    for job_path in sorted(slots.slots_dir.glob("*/job.json")):
        if load_json(job_path).get("cycle_id") != cycle_id:
            continue
        slot = job_path.parent
        job = slots.verify_slot_binding(slot)
        state = slots.snapshot(slot)
        slots.verify_intent(slot, state)
        _require(job["role"] == "director", "non-Director slot", "UNKNOWN_OUTCOME")
        if slot.name != director["slot_id"]:
            failure = state.get("failure", {})
            exits = sorted(slot.glob("CODEX_CLI/attempt-*/PROCESS_EXIT.json"))
            _require(failure.get("category") == "DIRECTOR_RESPONSE_REJECTED"
                     and failure.get("confirmed_failure") is True and len(exits) == 1,
                     "other Director attempt has no verified terminal rejection", "UNKNOWN_OUTCOME")
            receipt = _failure_receipt(slot, failure)
            rejection = exits[0].with_name("REJECTED_RESPONSE.json")
            _require(receipt.get("details") == {"rejection_sha256": sha_file(rejection)}
                     and load_json(rejection)["events_sha256"] == sha_file(exits[0].with_name("events.jsonl")),
                     "rejected Director response drift")
            receipts.append({"slot_id": slot.name, "ledger_hash": state["head"]["hash"],
                             "exit_sha256": sha_file(exits[0]), "rejection_sha256": sha_file(rejection)})
    hold_sha = sha_file(hold_path) if hold else None
    context = {
        "schema": SCHEMA, "held_cycle_id": cycle_id, "held_hypothesis_id": proposal["hypothesis_id"],
        "reserved_hypothesis_id": proposal["hypothesis_id"], "held_proposal_sha256": sha_file(proposal_path),
        "hold_digest": hold_sha or sha_file(checkpoint), "original_hold_sha256": hold_sha,
        "original_checkpoint_sha256": sha_file(checkpoint), "hold_reason": reason,
        "predecessor_failure_hash": terminal[-1][1],
        "original_director_receipt": director, "other_role_receipts": receipts,
        "prior_independent_director_session_id": director["thread_id"],
        "seed_issuance": False, "cpu_execution": False,
        "prior_hypothesis": {key: proposal[key] for key in ("question", "mechanism", "falsifier")},
        "transition_reason": "Verified pre-execution boundary permits a distinct P18 hypothesis or precursor.",
        "research_objective": "Measure whether Core-originated inquiry contributes to independently verified knowledge.",
        "new_preregistration_required": True, "independent_review_required": True,
        "execution_authorized": False, "authority_id": CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
        "execution_scope": DEV_SCOPE,
    }
    task = None
    contract = None
    if hold_sha == E0_HOLD_SHA256 and proposal["hypothesis_id"] == E0_PRECURSOR:
        contract = E0_CONTRACT
    elif reason == UNSUPPORTED_REPLAY:
        mapping = (proposal.get("replay_contract") or {}).get("world_mapping")
        name = mapping.get("schema") if isinstance(mapping, dict) else None
        if isinstance(name, str) and re.fullmatch(r"pm_[a-z0-9_]{1,72}_v[1-9][0-9]*", name):
            contract = name
    if contract:
        task = {
            "schema": "pm_contract_development_task_v1", "contract": contract,
            "objective": ("Verify a blinded E0 question intervention and downstream knowledge evaluation contract."
                          if contract == E0_CONTRACT else "Specify and independently validate the missing execution contract."),
            "source_cycle_id": cycle_id, "source_hold_sha256": hold_sha,
            "source_proposal_sha256": context["held_proposal_sha256"],
            "authority_id": CONTINUOUS_AUTONOMOUS_AUTHORITY_ID, "scope": "ISOLATED_ENGINEERING_ONLY",
            "stage": "AWAITING_INDEPENDENT_CONTRACT_VALIDATION", "execution_authorized": False,
        }
        task = {**task, "task_id": "dev-" + digest(task)[:24]}
        prior_tasks = [entry for entry in ledger.records(DEVELOPMENT_EVENT) if entry["contract"] == contract]
        _require(len(prior_tasks) <= 1, "duplicate contract development records")
        if prior_tasks:
            prior = prior_tasks[0]
            task_id = prior.get("task_id", "")
            _require(re.fullmatch(r"dev-[a-f0-9]{24}", task_id)
                     and load_json(root / "program/development" / f"{task_id}.json") == prior
                     and prior.get("schema") == task["schema"]
                     and prior.get("authority_id") == task["authority_id"]
                     and prior.get("scope") == task["scope"]
                     and prior.get("execution_authorized") is False, "existing development evidence drift")
            if prior.get("source_cycle_id") == cycle_id:
                _require(prior == task, "original development task changed")
            task = prior
        context["development_task_id"] = task["task_id"]
    return {**context, "successor_cycle_id": "ag-" + digest(context)[:16]}, task


def _rejection_context(paths: RuntimePaths, cycle_id: str, ledger: Ledger, *, hold=None, audit=None) -> dict:
    hold = hold or inspect_prereg_rejection(paths, cycle_id, ledger)
    categories = set(hold["rejection"]["categories"])
    _require((INDEPENDENCE in categories) == (audit is not None),
             "independent Reviewer requires an independence audit", "WAIT_PROTOCOL")
    permitted = {INDEPENDENCE, INSUFFICIENT} if audit else {CONTRACT, UNSUPPORTED, INSUFFICIENT}
    _require(bool(categories) and categories <= permitted,
             "review rejection requires the existing explicit succession or an integrity review", "WAIT_PROTOCOL")
    cycle = paths.research_root / "experiments" / cycle_id
    proposal = load_json(cycle / "PROPOSAL.json")
    _require(proposal.get("authority_id") == CONTINUOUS_AUTONOMOUS_AUTHORITY_ID
             and proposal.get("execution_scope") == DEV_SCOPE, "preregistration authority", "WAIT_AUTHORITY")
    stored_hold = cycle / HOLD_FILE
    if stored_hold.is_file():
        _require(load_json(stored_hold) == hold, "archived reviewer rejection differs from evidence")
    context = {
        "schema": POST_REJECTION, "held_cycle_id": cycle_id, "held_hypothesis_id": proposal["hypothesis_id"],
        "reserved_hypothesis_id": proposal["hypothesis_id"], "held_proposal_sha256": hold["held_proposal_sha256"],
        "hold_digest": digest(hold), "original_hold_sha256": sha_file(stored_hold) if stored_hold.is_file() else None,
        "original_checkpoint_sha256": hold["checkpoint_sha256"], "hold_reason": REJECTION,
        "predecessor_failure_hash": hold["predecessor_ledger_hash"],
        "original_director_receipt": hold["director"], "original_reviewer_receipt": hold["reviewer"],
        "prior_independent_director_session_id": hold["director"]["thread_id"],
        "prior_independent_reviewer_session_id": hold["reviewer"]["thread_id"],
        "original_rejection": hold["rejection"], "seed_issuance": False, "cpu_execution": False,
        "prior_hypothesis": {key: proposal[key] for key in ("question", "mechanism", "falsifier")},
        "transition_reason": "Verified rejection preserved. A different hypothesis requires a new preregistration.",
        "research_objective": "Address a P18 bottleneck with a distinct supported research design.",
        "new_preregistration_required": True, "independent_review_required": True,
        "execution_authorized": False, "authority_id": CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
        "execution_scope": DEV_SCOPE,
    }
    if audit:
        task, outcome = audit
        context.update(
            seed_audit_task_id=task["task_id"], seed_audit_receipt_sha256=digest(task["receipt"]),
            seed_audit_review_sha256=digest(outcome), seed_audit_reviewer_thread_id=outcome["thread_id"],
            transition_reason="Independent seed audit approved a prospective contract. The original rejection remains final.",
            research_objective="Test whether Core-generated E0 questions contribute to verified and reusable knowledge.",
        )
    return {**context, "successor_cycle_id": "ag-" + digest(context)[:16]}


def _seed_audit_context(paths, hold, proposal):
    categories = set(hold["rejection"]["categories"])
    _require(categories <= {INDEPENDENCE, INSUFFICIENT} and INDEPENDENCE in categories,
             "an unresolved non-seed objection blocks the isolated audit route", "WAIT_PROTOCOL")
    _require(proposal.get("authority_id") == CONTINUOUS_AUTONOMOUS_AUTHORITY_ID
             and proposal.get("execution_scope") == DEV_SCOPE, "seed audit authority", "WAIT_AUTHORITY")
    root = paths.research_root
    parent = root / "experiments" / hold["held_cycle_id"] / FILE
    _require(not parent.is_file() or "seed_audit_task_id" not in load_json(parent),
             "audited follow-up has a new independence objection", "WAIT_PROTOCOL")
    task = task_document(hold, proposal["replay_contract"])
    excluded = {hold[role]["thread_id"] for role in ("director", "reviewer")}
    return task, excluded


def _review_record(task, outcome):
    return {
        "schema": "pm_program_seed_audit_outcome_v1",
        "task_id": task["task_id"], "source_cycle_id": task["source_cycle_id"],
        "outcome_sha256": digest(outcome), "verdict": outcome["response"]["verdict"],
        "execution_authorized": False,
    }


def _task_record(task):
    return {key: task[key] for key in ("schema", "task_id", "source_cycle_id", "source_hold_sha256",
                                      "source_failure_hash", "scope", "execution_authorized")} | {
        "task_sha256": digest(task),
    }


def _historical_seed_audit_task(task: dict, saved: dict) -> dict:
    """Check historical source bytes for a held successor without certifying current code."""
    expected = task["receipt"]["source_sha256"]
    archived = saved.get("receipt", {}).get("source_sha256", {})
    _require(expected.keys() == archived.keys(), "historical seed audit source list drift")
    repo = Path(__file__).resolve().parents[1]
    for name, current_hash in expected.items():
        if current_hash == archived[name]:
            continue
        try:
            result = subprocess.run(
                ["git", "-C", str(repo), "cat-file", "blob", f"{HISTORICAL_SEED_AUDIT_SOURCE}:{name}"],
                capture_output=True, check=False, timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"INTEGRITY_FAILURE:program succession:historical source unavailable: {name}") from exc
        source = result.stdout if name in RAW_SOURCES else result.stdout.replace(b"\r\n", b"\n")
        _require(result.returncode == 0 and sha256(source).hexdigest() == archived[name],
                 f"historical seed audit source mismatch: {name}")
    return {**task, "receipt": {**task["receipt"], "source_sha256": archived}}


def verify_program_successor(paths: RuntimePaths, cycle: Path, ledger: Ledger, *,
                             held_boundary: bool = False) -> dict | None:
    path = cycle / FILE
    events = [e for e in ledger.records(EVENT) if e["successor_cycle_id"] == cycle.name]
    program_file = path.is_file() and load_json(path).get("schema") in {SCHEMA, POST_REJECTION}
    if not (program_file or events):
        return None
    _require(program_file and len(events) == 1 and events[0] == load_json(path), "missing successor receipt")
    event = events[0]
    _require(event["held_cycle_id"] != cycle.name
             and len([e for e in ledger.records(EVENT) if e["held_cycle_id"] == event["held_cycle_id"]]) == 1,
             "duplicate or self succession")
    if event["schema"] == POST_REJECTION and "seed_audit_task_id" in event:
        root = paths.research_root
        held = event["held_cycle_id"]
        hold = inspect_prereg_rejection(paths, held, ledger)
        proposal = load_json(root / "experiments" / held / "PROPOSAL.json")
        audited_task, excluded = _seed_audit_context(paths, hold, proposal)
        point = job_dir(root, audited_task)
        frozen_task = load_json(point / "TASK.json")
        if held_boundary and frozen_task != audited_task:
            audited_task = _historical_seed_audit_task(audited_task, frozen_task)
        _require(frozen_task == audited_task and digest(audited_task["receipt"]) == event["seed_audit_receipt_sha256"],
                 "independent seed audit task drift")
        outcome = completed_review(root, audited_task, excluded)
        record = _task_record(audited_task)
        _require(outcome and (point / "REVIEW.json").is_file()
                 and outcome["response"]["verdict"] == "APPROVED"
                 and [r for r in ledger.records(TASK_EVENT) if r["source_cycle_id"] == held] == [record]
                 and [r for r in ledger.records(REVIEW_EVENT) if r["source_cycle_id"] == held] ==
                     [_review_record(audited_task, outcome)], "independent seed audit evidence drift")
        verified, task = _rejection_context(paths, held, ledger, hold=hold, audit=(audited_task, outcome)), None
    elif event["schema"] == POST_REJECTION:
        verified, task = _rejection_context(paths, event["held_cycle_id"], ledger), None
    else:
        verified, task = _context(paths, event["held_cycle_id"], ledger)
    _require(verified == event, "successor evidence drift")
    if task:
        _require([e for e in ledger.records(DEVELOPMENT_EVENT) if e["contract"] == task["contract"]] == [task]
                 and load_json(paths.research_root / "program/development" / f"{task['task_id']}.json") == task,
                 "development task evidence drift")
    return event


class ResearchProgramSupervisor:
    """Select a safe program action while the experiment supervisor owns all execution."""

    def __init__(self, paths: RuntimePaths) -> None:
        self.paths = paths
        self.state_dir = paths.research_root / "state"

    def report(self, experiment: dict, driver: dict, *, state: str | None = None, **details) -> None:
        label = driver["status"]
        program_state = state or ALIASES.get(label)
        if driver.get("verified_protocol_wait") and driver.get("development_task_id"):
            phase = (driver.get("isolated_development") or {}).get("status")
            program_state = {
                "DEVELOPMENT_WAIT_RESOURCE": "PROGRAM_WAIT_RESOURCE",
                "INDEPENDENT_REVIEW_PENDING": "PROGRAM_DEVELOPMENT_REVIEW",
                "INDEPENDENT_REVIEW_WAIT_RESET": "PROGRAM_WAIT_RESET",
                "INDEPENDENT_REVIEW_RECORDED": "PROGRAM_DEVELOPMENT_REVIEWED",
                "PHASE3_REVIEW_PENDING": "PROGRAM_DEVELOPMENT_REVIEW",
                "PHASE3_BACKUP_PENDING": "PROGRAM_WAIT_BACKUP",
                "PHASE3_RETRYABLE_FAILURE": "PROGRAM_DEVELOPMENT_RETRY",
                "NO_ELIGIBLE_DEVELOPMENT": "PROGRAM_WAIT_PROTOCOL",
                "NO_NEW_EVIDENCE": "PROGRAM_WAIT_PROTOCOL",
            }.get(phase, DEVELOPMENT_WAIT)
        if program_state is None:
            program_state = ("PROGRAM_RESEARCH_ACTIVE" if driver["running"] else
                             "PROGRAM_RUN_COMPLETE" if label in {"COMPLETE", "TURN_LIMIT"} else
                             "PROGRAM_BLOCKED_INTEGRITY")
        atomic_write_json(self.state_dir / "PROGRAM_STATUS.json", {
            "schema": "pm_research_program_status_v1", "status": program_state, "driver_status": label,
            "cycle_status": experiment.get("status"), "cycle_path": experiment.get("cycle_path"),
            "completed_cycles": experiment.get("completed_cycles"), "running": driver["running"],
            "reason": driver.get("reason"), "updated_at": driver["updated_at"],
            **{key: driver[key] for key in (
                "development_task_id", "development_stage", "development_task_sha256", "development_contract_sha256",
                "development_source_cycle_id", "development_contract", "execution_authorized",
                "protocol_wait_reason", "held_checkpoint_sha256", "held_failure_hash", "isolated_development",
            ) if key in driver},
            **details,
        })

    def maintenance(self, status: dict, *, resumed: bool = False) -> None:
        # This is confined to the same verified backup boundary. Operator stops
        # are checked independently at restart and before publishing any successor.
        root = self.paths.research_root
        binding = {
            "schema": "pm_program_backup_maintenance_v1",
            "status_sha256": sha_file(self.state_dir / "STATUS.json"),
            "ledger_sha256": sha_file(root / "registry/events_snapshot.jsonl"),
            "cycle_path": status.get("cycle_path"), "operation": "VERIFY_BACKUP_AND_RESUME",
        }
        point = root / "program/maintenance" / digest(binding)
        intent = point / "INTENT.json"
        if resumed:
            if intent.is_file():
                _require(load_json(intent) == binding, "maintenance intent drift")
                once_write_json(point / "RESUMED.json", {**binding, "verified_backup": True})
        else:
            once_write_json(intent, binding)

    def advance(self, status: dict, cycle: Path, *, require_existing_development: bool = False,
                frozen_ledger: bool = False) -> dict | None:
        """Commit a separate Director boundary with deterministic crash recovery."""
        root = self.paths.research_root
        reason = status.get("reason")
        rejected = status.get("stage") == "PREREGISTRATION_REVIEW" and reason == REJECTION
        if not rejected and (status.get("stage") != "VALIDATE_PROPOSAL" or (
            status["status"] == "WAIT_PROTOCOL" and reason not in {UNSUPPORTED_REPLAY, PARTITION_POWER_HOLD}
        )):
            return None
        stop = self.state_dir / "STOP_REQUEST.json"
        _require(not frozen_ledger or require_existing_development, "frozen program requires existing development")
        with get_platform_adapter().host_lock(self.state_dir / "controller.lock"):
            if stop.exists():
                raise RuntimeError("STOPPED:stop requested before program transition")
            _require(load_json(self.state_dir / "STATUS.json") == status, "concurrent experiment transition")
            require_continuous_authority(self.paths)
            ResearchMemoryManager(root).verify_lineage()
            db = root / "registry/events.sqlite"
            _require(db.is_file(), "live ledger is required for program succession")
            ledger = Ledger(db, frozen=True) if frozen_ledger else Ledger(db)
            try:
                ledger.verify()
                incoming = verify_program_successor(self.paths, cycle, ledger, held_boundary=True)
                if require_existing_development:
                    _require(incoming and not rejected and status["status"] == "SCIENTIFIC_HOLD",
                             "isolated development requires an existing held successor", "WAIT_PROTOCOL")
                if any(e["held_cycle_id"] == cycle.name for e in ledger.records(EXPERIMENT_SUCCESSION_EVENT)):
                    raise RuntimeError("WAIT_PROTOCOL:predecessor already has a recorded scientific successor")
                if rejected:
                    hold = inspect_prereg_rejection(self.paths, cycle.name, ledger)
                    if incoming and incoming["schema"] == POST_REJECTION:
                        event, task = None, None
                    elif INDEPENDENCE in hold["rejection"]["categories"]:
                        return self._advance_seed_audit(status, cycle, ledger, hold)
                    else:
                        event, task = _rejection_context(self.paths, cycle.name, ledger, hold=hold), None
                else:
                    event, task = _context(self.paths, cycle.name, ledger)
                checkpoint = root / "checkpoints" / self.paths.agent_id / cycle.name / f"{status['stage']}.json"
                _require(load_json(checkpoint)["state"] == status
                         and status["completed_cycles"] == len(ledger.records("CYCLE_COMPLETED")),
                         "current checkpoint differs from held evidence")
                _verify_parked_slots(self.paths, ledger)
                prior = [e for e in ledger.records(EVENT) if e["held_cycle_id"] == cycle.name]
                if incoming and (not rejected or event is None):
                    _require(not prior, "unexpected outgoing transition from held program successor")
                    current_failure = hold["predecessor_ledger_hash"] if rejected else event["predecessor_failure_hash"]
                    _transition_prefix(ledger, current_failure, [])
                    _ledger_projection(root, ledger, [])
                    action = self._held_successor_wait(cycle, incoming, ledger)
                    if require_existing_development:
                        _require(action.get("development_task_id"), "no verified development task", "WAIT_PROTOCOL")
                        action["development_contract_sha256"] = verify_e0_contract_document()
                    if stop.exists():
                        raise RuntimeError("STOPPED:stop requested before reporting protocol wait")
                    return {**action, "held_checkpoint_sha256": sha_file(checkpoint),
                            "held_failure_hash": current_failure}
                _require(not frozen_ledger, "frozen hold cannot advance formal research", "WAIT_PROTOCOL")
                _require(prior in ([], [event]), "duplicate or conflicting program succession")
                entries = []
                task_path = None
                if task:
                    task_path = root / "program/development" / f"{task['task_id']}.json"
                    tasks = [e for e in ledger.records(DEVELOPMENT_EVENT) if e["contract"] == task["contract"]]
                    _require(tasks in ([], [task]), "contract development already allocated")
                    if task["source_cycle_id"] == cycle.name:
                        entries.append((DEVELOPMENT_EVENT, task))
                entries.append((EVENT, event))
                persisted = _transition_prefix(ledger, event["predecessor_failure_hash"], entries)
                _ledger_projection(root, ledger, persisted)
                if stop.exists():
                    raise RuntimeError("STOPPED:stop requested before program commit")
                if task_path:
                    once_write_json(task_path, task)
                successor = root / "experiments" / event["successor_cycle_id"]
                _require(not successor.exists() or (successor / FILE).is_file() or not any(successor.iterdir()),
                         "successor ID already in use")
                once_write_json(successor / FILE, event)
                for kind, payload in entries[len(persisted):]:
                    ledger.add(kind, payload)
                ledger.export_jsonl(root / "registry/events_snapshot.jsonl")
                self._publish_successor(status, successor, stop)
                return event
            finally:
                ledger.close()

    def _held_successor_wait(self, cycle: Path, incoming: dict, ledger: Ledger) -> dict:
        """A second hold can select existing engineering work without allocating another cycle."""
        action = {"protocol_wait_reason": "NO_APPROVED_FOLLOWUP", "execution_authorized": False}
        proposal = load_json(cycle / "PROPOSAL.json")
        mapping = (proposal.get("replay_contract") or {}).get("world_mapping")
        if not isinstance(mapping, dict) or mapping.get("schema") != E0_HOLD_MAPPING:
            return action
        root = self.paths.research_root
        source = incoming
        if "seed_audit_task_id" in incoming:
            parent = root / "experiments" / incoming["held_cycle_id"]
            source = verify_program_successor(self.paths, parent, ledger) or {}
        task_id = source.get("development_task_id")
        if not task_id:
            return action
        # The source successor verifier already matched this task to its ledger
        # event, frozen proposal and hold. Its approval cannot authorize a run.
        task = load_json(root / "program/development" / f"{task_id}.json")
        if task["contract"] != E0_CONTRACT:
            return action
        _require(task["scope"] == "ISOLATED_ENGINEERING_ONLY" and task["execution_authorized"] is False,
                 "invalid contract development scope")
        return {
            **action, "protocol_wait_reason": "ISOLATED_CONTRACT_VALIDATION_REQUIRED",
            "development_task_id": task_id, "development_task_sha256": digest(task),
            "development_stage": task["stage"], "development_contract": task["contract"],
            "development_source_cycle_id": task["source_cycle_id"],
        }

    def _publish_successor(self, status, successor, stop):
        with get_platform_adapter().host_lock(self.state_dir / "operator-stop.lock"):
            if stop.exists():
                raise RuntimeError("STOPPED:stop requested before publishing program successor")
            next_status = {key: status[key] for key in ("agent_id", "completed_cycles", "git_branch", "kaggle_prefix")}
            atomic_write_json(self.state_dir / "STATUS.json", {
                **next_status, "cycle_path": str(successor), "stage": "DIRECTOR", "status": "SUCCESSOR_READY",
                "reason": "PROGRAM_RESEARCH_SUCCESSION", "updated_at": utc_now_iso(),
            })

    def _advance_seed_audit(self, status, cycle, ledger, hold):
        root = self.paths.research_root
        stop = self.state_dir / "STOP_REQUEST.json"
        proposal = load_json(cycle / "PROPOSAL.json")
        task, excluded = _seed_audit_context(self.paths, hold, proposal)
        point = job_dir(root, task)
        checkpoint = root / "checkpoints" / self.paths.agent_id / cycle.name / "PREREGISTRATION_REVIEW.json"
        _require(load_json(checkpoint)["state"] == status
                 and status["completed_cycles"] == len(ledger.records("CYCLE_COMPLETED")),
                 "seed audit checkpoint differs from held evidence")
        _verify_parked_slots(self.paths, ledger)
        outcome = completed_review(root, task, excluded)
        entries = [(TASK_EVENT, _task_record(task))]
        event = None
        if outcome and (point / "REVIEW.json").is_file():
            entries.append((REVIEW_EVENT, _review_record(task, outcome)))
            if outcome["response"]["verdict"] == "APPROVED":
                event = _rejection_context(self.paths, cycle.name, ledger, hold=hold, audit=(task, outcome))
                entries.append((EVENT, event))
        persisted = _transition_prefix(ledger, hold["predecessor_ledger_hash"], entries)
        portable = root / "registry/events_snapshot.jsonl"
        previous_projection = sha_file(portable)
        _ledger_projection(root, ledger, persisted)
        if stop.exists():
            raise RuntimeError("STOPPED:stop requested before seed audit commit")
        once_write_json(point / "TASK.json", task)
        if event:
            successor = root / "experiments" / event["successor_cycle_id"]
            _require(not successor.exists() or (successor / FILE).is_file() or not any(successor.iterdir()),
                     "seed audit successor ID already allocated")
            once_write_json(successor / FILE, event)
        for kind, body in entries[len(persisted):]:
            ledger.add(kind, body)
        current_projection = ledger.export_jsonl(portable)
        if event:
            self._publish_successor(status, successor, stop)
            return event
        if outcome and (point / "REVIEW.json").is_file():
            return {"seed_audit_rejected": True, "task_id": task["task_id"]}
        return {"seed_audit_task": task, "excluded_threads": excluded, "queue_appended": current_projection != previous_projection}
