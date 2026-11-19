"""Journal a scoped handoff from a held experiment to a fresh Director slot."""

from fractions import Fraction
import json
from pathlib import Path
import re
from uuid import UUID

from .core import (
    CONTINUOUS_AUTONOMOUS_AUTHORITY_ID, AuthorityGate, Ledger, RuntimePaths,
    canonical, digest, load_json, load_scientific_hold, once_write_json, sha_bytes_lf, sha_file,
)
from .partition_contract import validate_partition_replay
from .p18_observation import _verified_slot
from .partition_runtime import LOCK, REVIEW_JOB, make_lock, verify_prereg_review
from .preregistration import (
    ADJUDICATION_FILE, FACTS_FILE, HOLD_FILE, MISREAD, REJECTION, partition_facts, rejection_decision,
)
from .seed_protocol import validate_development_protocol
from .slots import RESPONSE_INVALID, RoleSlotLedger, verify_response_repair_authorization


EVENT = "SCIENTIFIC_HOLD_SUCCESSION"
FILE = "SCIENTIFIC_SUCCESSION.json"
DEV_SCOPE = "LOCAL_CPU_DEVELOPMENT_ONLY"
EMPIRICAL_SUCCESSION = "pm_empirical_integrity_succession_v1"
PREREGISTRATION_SUCCESSION = "pm_unissued_partition_succession_v1"
OBJECTIVE_REVIEW_SUCCESSION = "pm_objective_prereg_review_succession_v1"
PARTITION_POWER_HOLD = "WAIT_PROTOCOL:p18_independent_empirical:alternative_exceeds_fixture_win_probability"
PROTOCOL_SUCCESSIONS = frozenset({
    "pm_protocol_hold_succession_v1", "pm_replay_protocol_succession_v1", PREREGISTRATION_SUCCESSION,
    OBJECTIVE_REVIEW_SUCCESSION,
})
EMPIRICAL_PREDECESSOR_ERROR = "INTEGRITY_FAILURE:empirical_domain_missing_observation_verification:executor"


def require_continuous_authority(paths: RuntimePaths) -> None:
    AuthorityGate(paths).verify_sources()
    root = paths.research_root
    registry = load_json(root / "authority/AUTHORITY_REGISTRY.json")
    goal = load_json(root / "state/GOAL.json")
    if (
        goal.get("authority_id") != CONTINUOUS_AUTONOMOUS_AUTHORITY_ID
        or registry.get("active_authority_id") != CONTINUOUS_AUTONOMOUS_AUTHORITY_ID
        or not any(item.get("id") == CONTINUOUS_AUTONOMOUS_AUTHORITY_ID
                   and item.get("ongoing_grant") is True for item in registry["authorities"])
    ):
        raise RuntimeError("WAIT_AUTHORITY:active continuous grant required")


def _held_context(paths: RuntimePaths, held_id: str) -> tuple[dict, str]:
    root = paths.research_root
    if not re.fullmatch(r"ag-[a-z0-9-]+", held_id):
        raise RuntimeError("INTEGRITY_FAILURE:invalid held cycle ID")
    held = root / "experiments" / held_id
    hold = load_scientific_hold(root, held_id)
    if not hold or hold.get("schema") != "pm_scientific_hold_v1":
        raise RuntimeError("SCIENTIFIC_HOLD:verified hold required for succession")
    slot_id = hold.get("slot_id", "")
    if not re.fullmatch(r"[a-f0-9]{32}", slot_id):
        raise RuntimeError("SCIENTIFIC_HOLD:held cycle lacks a pinned slot")
    slot_ledger = RoleSlotLedger(root)
    slot = slot_ledger.slots_dir / slot_id
    job = slot_ledger.verify_slot_binding(slot)
    state = slot_ledger.snapshot(slot)
    slot_ledger.verify_intent(slot, state)
    if (
        job["cycle_id"] != held_id or job["role"] != "executor"
        or state["head"]["seq"] != 1 or any((slot / name).exists() for name in (
            "CODEX_CLI", "RESULT_CAPSULE.json", "FAILURE.json",
        ))
        or any(held.rglob("SUBPROCESS_INTENT.json"))
        or (held / "EXECUTOR_RESULT.json").exists()
    ):
        raise RuntimeError("UNKNOWN_OUTCOME:held cycle execution cannot be excluded")

    reference = (root / hold.get("successor_preregistration", "")).resolve()
    expected = hold.get("successor_preregistration_sha256")
    if reference.parent != (root / "hypotheses/preregistrations").resolve() or not reference.is_file():
        raise RuntimeError("SCIENTIFIC_HOLD:missing pinned independent preregistration")
    if expected not in (sha_file(reference), sha_bytes_lf(reference)):
        raise RuntimeError("INTEGRITY_FAILURE:successor preregistration hash mismatch")
    proposal = load_json(held / "PROPOSAL.json")
    prereg = load_json(reference)
    director_session = str(UUID(hold["independent_director_session_id"]))
    if (
        prereg.get("parent_cycle_id") != held_id
        or prereg.get("parent_hypothesis_id") != proposal["hypothesis_id"]
        or prereg.get("authority_id") != CONTINUOUS_AUTONOMOUS_AUTHORITY_ID
        or prereg.get("execution_authorized_by_this_record") is not False
        or prereg.get("new_seed_values_allocated") is not False
        or not isinstance(prereg.get("hypothesis_id"), str)
    ):
        raise RuntimeError("INTEGRITY_FAILURE:preregistration does not describe this held lineage")
    context = {
        "schema": "pm_scientific_hold_succession_v1",
        "held_cycle_id": held_id,
        "held_hypothesis_id": proposal["hypothesis_id"],
        "held_proposal_sha256": hold["proposal_sha256"],
        "hold_digest": digest(hold),
        "held_slot_id": slot_id,
        "held_slot_intent_sha256": sha_file(slot / "INTENT.json"),
        "prior_independent_director_session_id": director_session,
        "hold_reason": hold["reason"],
        "reserved_hypothesis_id": prereg["hypothesis_id"],
        "preregistration_sha256": expected,
        "authority_id": CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
        "execution_scope": DEV_SCOPE,
    }
    if prereg["hypothesis_id"] == "H-P18-C15-DIAGNOSTIC-V2":
        evidence = paths.repo_root / "research_snapshots/antigravity/c15_v2_validation"
        note = load_json(evidence / "FOLLOWUP_DESIGN.json")
        lock = load_json(evidence / "LOCK.json")
        if (
            note.get("activation_authority") is not False
            or note.get("source_lock_sha256") != sha_bytes_lf(evidence / "LOCK.json")
            or note.get("source_metrics_sha256") != sha_bytes_lf(evidence / "METRICS.json")
            or lock.get("parent_preregistration_sha256") != expected
            or lock.get("official_run_authorized") is not False
            or lock.get("official_seed_sets_allocated") is not False
        ):
            raise RuntimeError("INTEGRITY_FAILURE:Cycle 15 synthetic evidence binding")
        context["synthetic_evidence_sha256"] = sha_bytes_lf(evidence / "FOLLOWUP_DESIGN.json")
        context["synthetic_failure_context"] = note
    successor_id = "ag-" + digest({"held": held_id, "hold_digest": context["hold_digest"]})[:16]
    return {**context, "successor_cycle_id": successor_id}, successor_id


def _protocol_context(paths: RuntimePaths, held_id: str, ledger: Ledger) -> tuple[dict, str]:
    if not re.fullmatch(r"ag-[a-z0-9-]+", held_id):
        raise RuntimeError("INTEGRITY_FAILURE:invalid held protocol cycle ID")
    root = paths.research_root
    held = root / "experiments" / held_id
    marker = held / "DEVELOPMENT_INPUT_HOLD.json"
    hold = load_json(marker)
    proposal = load_json(held / "PROPOSAL.json")
    issued = load_json(held / "INPUT.json")["dev_seeds"]
    if (
        hold.get("schema") != "pm_development_input_hold_v1" or hold.get("cycle_id") != held_id
        or hold.get("proposal_sha256") != sha_file(held / "PROPOSAL.json")
        or hold.get("input_sha256") != sha_file(held / "INPUT.json")
        or type(hold.get("expected_dev_seeds")) is not int
        or hold["expected_dev_seeds"] == len(issued) or hold.get("issued_dev_seeds") != len(issued)
        or not any(r.get("cycle_id") == held_id and r.get("status") == "WAIT_PROTOCOL"
                   for r in ledger.records("FAILURE_REVISION"))
    ):
        raise RuntimeError("INTEGRITY_FAILURE:protocol hold lacks matching evidence")
    if (held / "EXECUTOR_RESULT.json").exists() or any(
        p.name in {"SUBPROCESS_INTENT.json", "EXECUTION.json"}
        for area in (held, paths.workspaces_root / "cycles" / held_id) for p in area.rglob("*.json")
    ):
        raise RuntimeError("UNKNOWN_OUTCOME:held protocol has execution evidence")

    slots = RoleSlotLedger(root)
    original_slot_id = hold["repair_slot_id"]
    if not re.fullmatch(r"[a-f0-9]{32}", original_slot_id):
        raise RuntimeError("INTEGRITY_FAILURE:invalid predecessor slot ID")
    original = slots.slots_dir / original_slot_id
    original_job = slots.verify_slot_binding(original)
    original_state = slots.snapshot(original)
    slots.verify_intent(original, original_state)
    failure = load_json(original / "FAILURE.json")
    if (original_job["cycle_id"] != held_id or original_job["role"] != "executor"
            or original_state.get("failure", {}).get("category") != RESPONSE_INVALID):
        raise RuntimeError("INTEGRITY_FAILURE:invalid held protocol Executor receipt")
    repair = verify_response_repair_authorization(original, failure)

    role_capsules = {}
    for role in ("director", "executor"):
        pointer = load_json(held / "roles" / role / f"{role}-SLOT_RECEIPT.json")
        slot_id = pointer["slot_id"]
        if not re.fullmatch(r"[a-f0-9]{32}", slot_id):
            raise RuntimeError("INTEGRITY_FAILURE:invalid predecessor role slot ID")
        slot = slots.slots_dir / slot_id
        job = slots.verify_slot_binding(slot)
        cap = slots.load_verified_result(slot)
        if (job["cycle_id"] != held_id or job["role"] != role or cap["ledger_hash"] != pointer["ledger_hash"]
                or cap.get("execution_provenance") != "LIVE_CODEX_SLOT_AGENT"):
            raise RuntimeError("INTEGRITY_FAILURE:predecessor role receipt drift")
        if role == "executor" and load_json(slot / "REQUEST.json").get("response_repair_of") != repair:
            raise RuntimeError("INTEGRITY_FAILURE:predecessor replacement receipt drift")
        role_capsules[role] = cap

    registered = load_json(root / "authority/DEV_SEED_REGISTRY.json")["batches"]
    purpose = f"{proposal['hypothesis_id']}:{held_id}"
    if role_capsules["director"]["response"] != proposal or [b["seeds"] for b in registered if b["purpose"] == purpose] != [issued]:
        raise RuntimeError("INTEGRITY_FAILURE:predecessor preregistration or issued batch drift")
    context = {
        "schema": "pm_protocol_hold_succession_v1", "held_cycle_id": held_id,
        "held_hypothesis_id": proposal["hypothesis_id"], "held_proposal_sha256": hold["proposal_sha256"],
        "hold_digest": sha_file(marker), "held_input_sha256": hold["input_sha256"],
        "held_slot_id": original_slot_id, "held_slot_intent_sha256": sha_file(original / "INTENT.json"),
        "held_replacement_ledger_hash": role_capsules["executor"]["ledger_hash"],
        "prior_independent_director_session_id": role_capsules["director"]["subagent_conversation_id"],
        "hold_reason": f"preregistered {hold['expected_dev_seeds']} development seeds; issued {len(issued)}; no experiment run",
        "predecessor_question": proposal["question"],
        "reserved_hypothesis_id": proposal["hypothesis_id"],
        "authority_id": CONTINUOUS_AUTONOMOUS_AUTHORITY_ID, "execution_scope": DEV_SCOPE,
    }
    successor_id = "ag-" + digest({"held": held_id, "protocol_hold": context["hold_digest"]})[:16]
    return {**context, "successor_cycle_id": successor_id}, successor_id


def _replay_context(paths: RuntimePaths, held_id: str, ledger: Ledger) -> tuple[dict, str]:
    """Archive a documented replay-design rejection without judging its research results."""
    if not re.fullmatch(r"ag-[a-z0-9-]+", held_id):
        raise RuntimeError("INTEGRITY_FAILURE:invalid replay predecessor ID")
    root = paths.research_root
    held = root / "experiments" / held_id
    proposal = load_json(held / "PROPOSAL.json")
    review = load_json(held / "REVIEW.json")
    input_sha = sha_file(held / "INPUT.json")
    reviewer_result = load_json(held / "REVIEWER_RESULT.json")
    executor_result = load_json(held / "EXECUTOR_RESULT.json")
    exec_dir = paths.workspaces_root / "cycles" / held_id
    slots = RoleSlotLedger(root)
    caps = {}
    for role, doc in (("director", proposal), ("reviewer", review)):
        record = load_json(held / "roles" / role / f"{role}-SLOT_RECEIPT.json")
        if not re.fullmatch(r"[a-f0-9]{32}", record["slot_id"]):
            raise RuntimeError("INTEGRITY_FAILURE:invalid replay predecessor slot ID")
        slot = slots.slots_dir / record["slot_id"]
        job = slots.verify_slot_binding(slot)
        cap = slots.load_verified_result(slot)
        if (job["role"] != role or job["cycle_id"] != held_id or cap["response"] != doc
                or record["ledger_hash"] != cap["ledger_hash"] or cap["execution_provenance"] != "LIVE_CODEX_SLOT_AGENT"):
            raise RuntimeError("INTEGRITY_FAILURE:replay predecessor slot evidence drift")
        caps[role] = cap

    reviewer_exec = exec_dir / "reviewer/EXECUTION.json"
    exit_code = load_json(reviewer_exec).get("returncode")
    if (
        proposal.get("replay_contract") is not None or review.get("verdict") != "REJECTED"
        or reviewer_result.get("verdict") != "REJECTED"
        or reviewer_result.get("metrics", {}).get("completed_arms") != 0
        or reviewer_result.get("metrics", {}).get("paired_effects") != []
        or not any("seed-to-world mapping" in str(item).lower() for item in review.get("limitations", []))
        or type(exit_code) is not int or exit_code != 0
        or any(doc.get("input_sha256") != input_sha for doc in (reviewer_result, executor_result))
        or not any(row.get("cycle_id") == held_id and row.get("error") == "INTEGRITY_FAILURE:review mismatch or rejection"
                   for row in ledger.records("FAILURE_REVISION"))
        or (held / "INTERPRETATION.json").exists()
    ):
        raise RuntimeError("INTEGRITY_FAILURE:unqualified replay protocol rejection")
    context = {
        "schema": "pm_replay_protocol_succession_v1", "held_cycle_id": held_id,
        "held_hypothesis_id": proposal["hypothesis_id"], "held_proposal_sha256": sha_file(held / "PROPOSAL.json"),
        "held_input_sha256": input_sha, "reviewer_rejection_sha256": sha_file(held / "REVIEW.json"),
        "held_executor_result_sha256": sha_file(held / "EXECUTOR_RESULT.json"),
        "held_reviewer_result_sha256": sha_file(held / "REVIEWER_RESULT.json"),
        "reviewer_execution_receipt_sha256": sha_file(reviewer_exec),
        "held_reviewer_ledger_hash": caps["reviewer"]["ledger_hash"],
        "prior_independent_director_session_id": caps["director"]["subagent_conversation_id"],
        "hold_reason": "Independent replay rejected because the frozen preregistration lacked a canonical seed-to-world mapping. No scientific verdict.",
        "reserved_hypothesis_id": proposal["hypothesis_id"],
        "authority_id": CONTINUOUS_AUTONOMOUS_AUTHORITY_ID, "execution_scope": DEV_SCOPE,
    }
    successor_id = "ag-" + digest({"held": held_id, "replay_rejection": context["reviewer_rejection_sha256"]})[:16]
    return {**context, "successor_cycle_id": successor_id}, successor_id


def _empirical_integrity_context(paths: RuntimePaths, held_id: str, ledger: Ledger) -> tuple[dict, str]:
    from .p18_observation import HOLD_RECEIPT, EmpiricalVerificationHold, verify_saved_empirical_observations

    if not re.fullmatch(r"ag-[a-z0-9-]+", held_id):
        raise RuntimeError("INTEGRITY_FAILURE:invalid empirical predecessor ID")
    held = paths.research_root / "experiments" / held_id
    marker = held / HOLD_RECEIPT
    if not marker.is_file() or (held / "INTERPRETATION.json").exists() or not any(
        row.get("cycle_id") == held_id and row.get("error") == EMPIRICAL_PREDECESSOR_ERROR
        for row in ledger.records("FAILURE_REVISION")
    ):
        raise RuntimeError("INTEGRITY_FAILURE:empirical predecessor lacks a pinned integrity hold")
    work = paths.workspaces_root / "cycles" / held_id
    try:
        verify_saved_empirical_observations(paths, held, executor_work=work / "executor", reviewer_work=work / "reviewer")
    except EmpiricalVerificationHold as exc:
        receipt = exc.receipt
    else:
        raise RuntimeError("INTEGRITY_FAILURE:empirical predecessor is eligible for its own completion")
    if (receipt["reviewer_slot_verdict"] != "REJECTED" or receipt["independent_empirical_verification_confirmed"]
            or set(receipt["violations"]) != {"reviewer_slot_verdict_not_verified_research",
                                             "reviewer_received_director_implementation_in_contracts_port_id"}):
        raise RuntimeError("INTEGRITY_FAILURE:empirical succession does not match this verified hold")
    proposal = load_json(held / "PROPOSAL.json")
    director = load_json(held / "roles/director/director-SLOT_RECEIPT.json")
    slots = RoleSlotLedger(paths.research_root)
    if not re.fullmatch(r"[a-f0-9]{32}", director["slot_id"]):
        raise RuntimeError("INTEGRITY_FAILURE:invalid predecessor Director slot")
    cap = slots.load_verified_result(slots.slots_dir / director["slot_id"])
    if (cap["role"] != "director" or cap["cycle_id"] != held_id or cap["response"] != proposal
            or cap["ledger_hash"] != director["ledger_hash"] or cap["execution_provenance"] != "LIVE_CODEX_SLOT_AGENT"):
        raise RuntimeError("INTEGRITY_FAILURE:empirical predecessor Director evidence drift")
    hold_sha = sha_file(marker)
    successor_id = "ag-" + digest({"held": held_id, "empirical_hold": hold_sha})[:16]
    return {
        "schema": EMPIRICAL_SUCCESSION, "held_cycle_id": held_id, "successor_cycle_id": successor_id,
        "held_hypothesis_id": proposal["hypothesis_id"], "reserved_hypothesis_id": proposal["hypothesis_id"],
        "held_reviewer_ledger_hash": receipt["role_evidence"]["reviewer"]["ledger_hash"],
        "held_verification_receipt_sha256": hold_sha, "held_input_sha256": receipt["bindings_sha256"]["input"],
        "held_proposal_sha256": receipt["bindings_sha256"]["proposal"],
        "prior_independent_director_session_id": cap["subagent_conversation_id"],
        "hold_reason": "Reviewer slot rejected and received Director implementation guidance. No scientific verdict.",
        "supported_replay_contract": proposal["replay_contract"],
        "authority_id": CONTINUOUS_AUTONOMOUS_AUTHORITY_ID, "execution_scope": DEV_SCOPE,
    }, successor_id


def _unissued_partition_context(paths: RuntimePaths, held_id: str, ledger: Ledger) -> tuple[dict, str]:
    """Revalidate the terminal Director receipt and the pre-issuance statistical rejection."""
    if not re.fullmatch(r"ag-[a-z0-9-]+", held_id):
        raise RuntimeError("INTEGRITY_FAILURE:invalid held partition cycle ID")
    root = paths.research_root
    held = root / "experiments" / held_id
    proposal_path = held / "PROPOSAL.json"
    proposal = load_json(proposal_path)
    if not any(event.get("cycle_id") == held_id and event.get("status") == "WAIT_PROTOCOL"
               and event.get("error") == PARTITION_POWER_HOLD for event in ledger.records("FAILURE_REVISION")):
        raise RuntimeError("INTEGRITY_FAILURE:missing preregistration rejection in ledger")
    try:
        validate_development_protocol(proposal, partition_required=True)
    except RuntimeError as exc:
        if str(exc) != PARTITION_POWER_HOLD:
            raise
    else:
        raise RuntimeError("INTEGRITY_FAILURE:original partition rejection no longer reproduces")

    checkpoint = root / "checkpoints" / paths.agent_id / held_id / "VALIDATE_PROPOSAL.json"
    stopped = load_json(checkpoint)
    if (stopped["cycle_id"] != held_id or stopped["stage"] != "VALIDATE_PROPOSAL"
            or stopped["state"].get("status") != "WAIT_PROTOCOL"
            or stopped["state"].get("reason") != PARTITION_POWER_HOLD
            or stopped["state"].get("hypothesis_id") != proposal["hypothesis_id"]):
        raise RuntimeError("INTEGRITY_FAILURE:pre-issuance checkpoint drift")

    allowed_files = {
        "GOAL_SNAPSHOT.json", "PROPOSAL.json", "roles/director/director-SLOT_RECEIPT.json",
        "roles/director/director-slot-attempts.json", "roles/director/director-slot-binding.json",
    }
    if any(p.relative_to(held).as_posix() not in allowed_files for p in held.rglob("*") if p.is_file()):
        raise RuntimeError("UNKNOWN_OUTCOME:held partition has post-Director evidence")
    if any(p.is_file() for p in (paths.workspaces_root / "cycles" / held_id).rglob("*")):
        raise RuntimeError("UNKNOWN_OUTCOME:held partition has an experiment workspace")
    batches = load_json(root / "authority/DEV_SEED_REGISTRY.json")["batches"]
    if any(batch["purpose"].endswith(f":{held_id}") for batch in batches):
        raise RuntimeError("INTEGRITY_FAILURE:held partition has issued development seeds")

    slots = RoleSlotLedger(root)
    pointer = load_json(held / "roles/director/director-SLOT_RECEIPT.json")
    slot_id = pointer["slot_id"]
    if not re.fullmatch(r"[a-f0-9]{32}", slot_id):
        raise RuntimeError("INTEGRITY_FAILURE:invalid held partition Director slot ID")
    slot = slots.slots_dir / slot_id
    binding = slots.verify_slot_binding(slot)
    capsule = slots.load_verified_result(slot)
    for other in slots.slots_dir.glob("*/job.json"):
        job = load_json(other)
        if job.get("cycle_id") == held_id and other.parent != slot:
            raise RuntimeError("UNKNOWN_OUTCOME:held partition has another role slot")
    completions = list(slot.glob("CODEX_CLI/attempt-*/COMPLETION.json"))
    if len(completions) != 1:
        raise RuntimeError("INTEGRITY_FAILURE:missing unique held partition Director completion")
    completion = load_json(completions[0])
    if (
        binding["cycle_id"] != held_id or binding["role"] != "director"
        or capsule["response"] != proposal or capsule["ledger_hash"] != pointer["ledger_hash"]
        or capsule["execution_provenance"] != "LIVE_CODEX_SLOT_AGENT"
        or not capsule.get("subagent_conversation_id")
        or completion["thread_id"] != capsule["subagent_conversation_id"]
        or completion["request_sha256"] != binding["request_sha256"]
        or completion["intent_sha256"] != capsule["intent_sha256"]
        or completion["response_sha256"] != capsule["response_sha256"]
        or completion["events_sha256"] != sha_file(completions[0].with_name("events.jsonl"))
    ):
        raise RuntimeError("INTEGRITY_FAILURE:held partition Director receipt drift")
    plan = proposal["statistical_plan"]
    validated = validate_partition_replay(proposal["replay_contract"], proposal["dev_seed_count"], plan["min_effect"])
    fixture_probability = Fraction(validated["fixture_win_fraction"])
    context = {
        "schema": PREREGISTRATION_SUCCESSION, "held_cycle_id": held_id,
        "held_hypothesis_id": proposal["hypothesis_id"], "held_proposal_sha256": sha_file(proposal_path),
        "hold_digest": sha_file(checkpoint), "held_slot_id": slot_id,
        "held_slot_intent_sha256": sha_file(slot / "INTENT.json"),
        "held_director_completion_sha256": sha_file(completions[0]),
        "prior_independent_director_session_id": capsule["subagent_conversation_id"],
        "hold_reason": PARTITION_POWER_HOLD,
        "fixture_strict_win_fraction": str(fixture_probability),
        "preregistered_alternative": plan["alternative_win_probability"],
        "predecessor_question": proposal["question"],
        "reserved_hypothesis_id": proposal["hypothesis_id"],
        "authority_id": CONTINUOUS_AUTONOMOUS_AUTHORITY_ID, "execution_scope": DEV_SCOPE,
    }
    successor_id = "ag-" + digest(context)[:16]
    return {**context, "successor_cycle_id": successor_id}, successor_id


def _require_prereg(condition, reason):
    if not condition:
        raise RuntimeError(f"INTEGRITY_FAILURE:preregistration_rejection:{reason}")


def inspect_prereg_rejection(paths: RuntimePaths, held_id: str, ledger: Ledger) -> dict:
    """Reconstruct rejection evidence from the frozen preregistration and terminal role slots."""
    from .program_supervisor import SELECTION_FILE, verify_program_selection

    _require_prereg(re.fullmatch(r"ag-[a-z0-9-]+", held_id), "invalid cycle ID")
    root = paths.research_root
    cycle = root / "experiments" / held_id
    _require_prereg(cycle.resolve().parent == (root / "experiments").resolve(), "held cycle path")
    ledger.verify()
    failures = [
        (json.loads(raw), row_hash) for raw, row_hash in ledger.db.execute(
            "SELECT payload, hash FROM events WHERE kind='FAILURE_REVISION' ORDER BY seq"
        )
    ]
    held_failures = [(row, row_hash) for row, row_hash in failures if row.get("cycle_id") == held_id]
    _require_prereg(held_failures and held_failures[-1][0].get("error") == REJECTION
                    and held_failures[-1][0].get("status") == "WAIT_PROTOCOL", "missing rejection ledger event")
    checkpoint = root / "checkpoints" / paths.agent_id / held_id / "PREREGISTRATION_REVIEW.json"
    stopped = load_json(checkpoint)
    proposal = load_json(cycle / "PROPOSAL.json")
    state = stopped["state"]
    _require_prereg(stopped["cycle_id"] == held_id and stopped["agent_id"] == paths.agent_id
                    and stopped["stage"] == state.get("stage") == "PREREGISTRATION_REVIEW"
                    and state.get("status") == "WAIT_PROTOCOL" and state.get("reason") == REJECTION
                    and state.get("hypothesis_id") == proposal["hypothesis_id"]
                    and Path(state["cycle_path"]).name == held_id and not state.get("pending_slot"),
                    "checkpoint drift")
    role_jobs = {"director": "director", "reviewer": REVIEW_JOB}
    allowed = {
        "GOAL_SNAPSHOT.json", "PROPOSAL.json", LOCK, FACTS_FILE, ADJUDICATION_FILE, HOLD_FILE, FILE,
        "INQUIRY_SELECTION.json",
    }
    if verify_program_selection(paths, cycle, proposal, ledger):
        allowed.add(SELECTION_FILE)
    for role, job in role_jobs.items():
        allowed.update(f"roles/{job}/{role}-{suffix}.json"
                       for suffix in ("SLOT_RECEIPT", "slot-attempts", "slot-binding"))
    if any(p.is_symlink() or (p.is_file() and p.relative_to(cycle).as_posix() not in allowed)
           for p in cycle.rglob("*")) or any(
        p.is_file() or p.is_symlink()
        for area in (root / "artifacts" / held_id, paths.workspaces_root / "cycles" / held_id)
        for p in area.rglob("*")
    ):
        raise RuntimeError("UNKNOWN_OUTCOME:preregistration predecessor has input, execution, or unclassified artifacts")
    _require_prereg(not any(r.get("cycle_id") == held_id for r in ledger.records("CYCLE_COMPLETED")),
                    "held cycle already completed")

    registry = load_json(root / "authority/DEV_SEED_REGISTRY.json")
    purpose = f"{proposal['hypothesis_id']}:{held_id}"
    _require_prereg(registry.get("schema") == "pm_dev_seed_registry_v1"
                    and isinstance(registry.get("batches"), list), "development seed registry schema")
    _require_prereg(not any(row["purpose"] == purpose or row["purpose"].endswith(":" + held_id)
                    for row in registry["batches"]), "development seeds already issued")

    protocol = validate_development_protocol(proposal, partition_required=True)
    lock = load_json(cycle / LOCK)
    _require_prereg(lock == make_lock(cycle / "PROPOSAL.json", protocol), "proposal, plan or role source drift")
    computed = partition_facts(proposal, lock, protocol)
    facts = None
    if (cycle / FACTS_FILE).is_file():
        facts = load_json(cycle / FACTS_FILE)
        _require_prereg(facts == computed, "frozen facts drift")

    slots = RoleSlotLedger(root)
    pointers = {role: load_json(cycle / "roles" / job / f"{role}-SLOT_RECEIPT.json")
                for role, job in role_jobs.items()}
    selected = {pointer["slot_id"] for pointer in pointers.values()}
    _require_prereg(len(selected) == 2 and all(re.fullmatch(r"[a-f0-9]{32}", slot) for slot in selected),
                    "invalid role slot IDs")
    cycle_slots = {job.parent.name for job in slots.slots_dir.glob("*/job.json")
                   if load_json(job).get("cycle_id") == held_id}
    if cycle_slots != selected:
        raise RuntimeError("UNKNOWN_OUTCOME:preregistration predecessor has missing or additional slots")

    director_work = cycle / "roles/director"
    director_request, director = _verified_slot(slots, cycle, "director", director_work, proposal, proposal)
    _require_prereg(director_request["source"]["goal_sha256"] == digest(load_json(cycle / "GOAL_SNAPSHOT.json")),
                    "Director frozen goal drift")
    reviewer_slot = slots.slots_dir / pointers["reviewer"]["slot_id"]
    review = slots.load_verified_result(reviewer_slot)["response"]
    reviewer = verify_prereg_review(root, cycle, proposal, lock, review, facts)
    decision = rejection_decision(review, computed["facts"])
    if facts is not None:
        _require_prereg(load_json(cycle / ADJUDICATION_FILE) == {
            "review_evidence": reviewer, "facts_sha256": digest(facts), "decision": decision,
        }, "structured adjudication drift")

    for role, receipt, result in (("director", director, proposal), ("reviewer", reviewer, review)):
        slot = slots.slots_dir / receipt["slot_id"]
        role_dir = cycle / "roles" / role_jobs[role]
        binding_path = role_dir / f"{role}-slot-binding.json"
        _require_prereg(load_json(binding_path)["slot_id"] == slot.name, "role pointer drift")
        raw = next(slot.glob("CODEX_CLI/attempt-*/COMPLETION.json")).with_name("response.json")
        _require_prereg(raw.read_bytes() == (canonical(result) + "\n").encode("utf-8"), "raw role response drift")
        receipt.update(
            raw_response_sha256=sha_file(raw),
            role_receipt_sha256=sha_file(role_dir / f"{role}-SLOT_RECEIPT.json"),
            slot_intent_sha256=sha_file(slot / "INTENT.json"),
        )

    return {
        "schema": "pm_partition_prereg_rejection_hold_v1",
        "held_cycle_id": held_id,
        "held_hypothesis_id": proposal["hypothesis_id"],
        "held_proposal_sha256": sha_file(cycle / "PROPOSAL.json"),
        "lock_sha256": sha_file(cycle / LOCK),
        "checkpoint_sha256": sha_file(checkpoint),
        "predecessor_ledger_hash": held_failures[-1][1],
        "role_source_sha256": lock["role_source_sha256"],
        "director": director, "reviewer": reviewer,
        "canonical_facts": computed,
        "rejection": decision,
        "seed_issuance": {"purpose": purpose, "matching_batches": 0, "input_exists": False,
                          "preregistered_seed_count": proposal["dev_seed_count"]},
        "cpu_execution": {"experiment_slots": 0, "execution_artifacts": 0, "completed_cycle_events": 0},
    }


def _objective_review_context(paths: RuntimePaths, held_id: str, ledger: Ledger) -> tuple[dict, str, dict]:
    hold = inspect_prereg_rejection(paths, held_id, ledger)
    if hold["rejection"]["categories"] != [MISREAD]:
        raise RuntimeError("WAIT_PROTOCOL:only a fully contradicted objective rejection qualifies for this succession")
    parent = paths.research_root / "experiments" / held_id / FILE
    if parent.is_file() and load_json(parent).get("schema") == OBJECTIVE_REVIEW_SUCCESSION:
        raise RuntimeError("WAIT_PROTOCOL:objective review succession limited to one fresh cycle per lineage")
    context = {
        "schema": OBJECTIVE_REVIEW_SUCCESSION, "held_cycle_id": held_id,
        "held_hypothesis_id": hold["held_hypothesis_id"], "reserved_hypothesis_id": hold["held_hypothesis_id"],
        "held_proposal_sha256": hold["held_proposal_sha256"],
        "held_reviewer_request_sha256": hold["reviewer"]["request_sha256"],
        "held_reviewer_response_sha256": hold["reviewer"]["raw_response_sha256"],
        "prior_independent_director_session_id": hold["director"]["thread_id"],
        "prior_independent_reviewer_session_id": hold["reviewer"]["thread_id"],
        "hold_digest": digest(hold), "predecessor_ledger_hash": hold["predecessor_ledger_hash"],
        "rejection": hold["rejection"], "seed_issuance": hold["seed_issuance"],
        "cpu_execution": hold["cpu_execution"],
        "authority_id": CONTINUOUS_AUTONOMOUS_AUTHORITY_ID, "execution_scope": DEV_SCOPE,
        "authorization": "EXPLICIT_SUPERVISOR_SUCCESSION_WITH_MATCHING_HOLD_SHA256",
        "same_cycle_reviewer_rechecks": 0,
        "execution_authorized": False,
    }
    successor_id = "ag-" + digest(context)[:16]
    return {**context, "successor_cycle_id": successor_id}, successor_id, hold


def _verify_objective_ledger_link(ledger: Ledger, context: dict) -> None:
    rows = ledger.db.execute("SELECT payload, previous FROM events WHERE kind=?", (EVENT,))
    previous_hashes = [previous for raw, previous in rows if json.loads(raw) == context]
    _require_prereg(previous_hashes == [context["predecessor_ledger_hash"]], "succession ledger predecessor")


def journal_successor(paths: RuntimePaths, held_id: str, state: dict, ledger: Ledger, *,
                      prereg_rejection_sha256: str | None = None) -> tuple[Path, dict]:
    """Under the controller lock, persist evidence and an idempotent transition event."""
    require_continuous_authority(paths)
    protocol = state.get("status") == "WAIT_PROTOCOL"
    replay_rejected = (state.get("status") == "INTEGRITY_FAILURE"
                       and state.get("reason") == "INTEGRITY_FAILURE:review mismatch or rejection")
    empirical_hold = (state.get("status") == "INTEGRITY_FAILURE"
                      and state.get("reason") == EMPIRICAL_PREDECESSOR_ERROR)
    objective_hold = protocol and state.get("reason") == REJECTION and state.get("stage") == "PREREGISTRATION_REVIEW"
    if prereg_rejection_sha256 is not None and not objective_hold:
        raise RuntimeError("WAIT_PROTOCOL:active cycle has no objective preregistration rejection")
    if objective_hold:
        context, successor_id, hold = _objective_review_context(paths, held_id, ledger)
        if prereg_rejection_sha256 != context["hold_digest"]:
            raise RuntimeError("WAIT_AUTHORITY:explicit succession requires the verified rejection hold SHA-256")
    elif empirical_hold:
        context, successor_id = _empirical_integrity_context(paths, held_id, ledger)
    elif replay_rejected:
        context, successor_id = _replay_context(paths, held_id, ledger)
    elif protocol and state.get("reason") == PARTITION_POWER_HOLD and state.get("stage") == "VALIDATE_PROPOSAL":
        context, successor_id = _unissued_partition_context(paths, held_id, ledger)
    elif protocol:
        context, successor_id = _protocol_context(paths, held_id, ledger)
    else:
        context, successor_id = _held_context(paths, held_id)
    root = paths.research_root
    held = root / "experiments" / held_id
    successor = root / "experiments" / successor_id
    if Path(state.get("cycle_path", "")).resolve() != held.resolve():
        raise RuntimeError("SCIENTIFIC_HOLD:requested predecessor is not the current cycle")
    pending = state.get("pending_slot") or {}
    if not (protocol or replay_rejected or empirical_hold) and (
        pending.get("cycle_id") != held_id or pending.get("slot_id") != context["held_slot_id"]
        or pending.get("role") != "executor"
        or Path(pending.get("slot_dir", "")).resolve() != (root / "slots" / context["held_slot_id"]).resolve()
    ):
        raise RuntimeError("INTEGRITY_FAILURE:held slot is not the persisted pending slot")
    ledger.verify()
    if any(record["cycle_id"] == held_id for record in ledger.records("CYCLE_COMPLETED")):
        raise RuntimeError("INTEGRITY_FAILURE:held cycle already completed")
    events = [record for record in ledger.records(EVENT) if record["held_cycle_id"] == held_id]
    if events and events != [context]:
        raise RuntimeError("INTEGRITY_FAILURE:scientific succession event drift")
    if not (successor / FILE).exists() and successor.exists() and any(successor.iterdir()):
        raise RuntimeError("INTEGRITY_FAILURE:successor cycle ID already allocated")
    if objective_hold:
        if events:
            _verify_objective_ledger_link(ledger, context)
        else:
            _require_prereg(ledger.verify() == context["predecessor_ledger_hash"], "rejection is not the current ledger head")
        saved = load_json(root / "checkpoints" / paths.agent_id / held_id / "PREREGISTRATION_REVIEW.json")
        _require_prereg(state == saved["state"] and state.get("completed_cycles") ==
                        len(ledger.records("CYCLE_COMPLETED")), "active controller/checkpoint drift")
        once_write_json(held / HOLD_FILE, hold)
    once_write_json(successor / FILE, context)
    if not events:
        ledger.add(EVENT, context)
    ledger.export_jsonl(root / "registry/events_snapshot.jsonl")
    return successor, context


def verify_successor(paths: RuntimePaths, cycle: Path, ledger: Ledger) -> dict | None:
    from .program_supervisor import verify_program_successor

    program_event = verify_program_successor(paths, cycle, ledger)
    if program_event is not None:
        require_continuous_authority(paths)
        return program_event
    path = cycle / FILE
    events = [record for record in ledger.records(EVENT) if record["successor_cycle_id"] == cycle.name]
    if not path.exists() and not events:
        return None
    if not path.is_file() or len(events) != 1 or load_json(path) != events[0]:
        raise RuntimeError("INTEGRITY_FAILURE:scientific successor lacks the matching ledger event")
    require_continuous_authority(paths)
    event = events[0]
    if event.get("schema") == "pm_protocol_hold_succession_v1":
        verified, successor_id = _protocol_context(paths, event["held_cycle_id"], ledger)
    elif event.get("schema") == "pm_replay_protocol_succession_v1":
        verified, successor_id = _replay_context(paths, event["held_cycle_id"], ledger)
    elif event.get("schema") == PREREGISTRATION_SUCCESSION:
        verified, successor_id = _unissued_partition_context(paths, event["held_cycle_id"], ledger)
    elif event.get("schema") == OBJECTIVE_REVIEW_SUCCESSION:
        verified, successor_id, hold = _objective_review_context(paths, event["held_cycle_id"], ledger)
        _verify_objective_ledger_link(ledger, event)
        held = paths.research_root / "experiments" / event["held_cycle_id"]
        _require_prereg(load_json(held / HOLD_FILE) == hold, "immutable rejection hold drift")
    elif event.get("schema") == EMPIRICAL_SUCCESSION:
        verified, successor_id = _empirical_integrity_context(paths, event["held_cycle_id"], ledger)
    else:
        verified, successor_id = _held_context(paths, event["held_cycle_id"])
    if cycle.name != successor_id or events[0] != verified:
        raise RuntimeError("INTEGRITY_FAILURE:scientific succession evidence drift")
    return verified
