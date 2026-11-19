"""Prospective charter binding and conservative, additive inquiry reporting."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

from .core import load_json, once_write_json


REVISION_FILE = "RESEARCH_CONSTITUTION_REVISION.json"
POLICY = (
    "Prioritize the missing evidence for Core-originated scientific questions and their causal "
    "contribution to knowledge formation. Read the bound P18 text and the audited inquiry summary. "
    "For a direct test, give Core observations and legal actions without supplying question content, "
    "explanations, solved examples, or evaluator secrets. Preregister question provenance, a trace "
    "from internal diagnostic and choice to real observation, and matched question removal/replacement "
    "and external-candidate exclusion controls. Report repetition, noise chasing, and abstention. "
    "Distinguish an externally set mechanism study, external-candidate selection, question generation, "
    "hypothesis generation, verified knowledge, and downstream causal reuse. If the supported contract "
    "can't test a Core capability, describe the blocker and use a genuinely informative bounded "
    "precursor or set scientific_hold_reason. In selection_rationale address the bottleneck, prior "
    "results, competing explanations, claim limits, expected autonomy contribution, a simpler matched "
    "alternative, opportunity cost of repeated ranking probes, and minimum preregistration and budget."
)


def cycle_goal_snapshot(repo: Path, path: Path, goal: dict) -> dict:
    """Bind the first Director context; reuse a frozen context across retries or later releases."""
    if path.is_file():
        snapshot = load_json(path)
        revision = snapshot.get("constitution_revision")
        original_goal = {key: value for key, value in snapshot.items()
                         if key not in {"constitution_revision", "constitution_p18"}}
        if original_goal != goal or (revision is not None and (
            not isinstance(revision, dict) or revision.get("schema") != "pm_constitution_revision_v1"
            or not isinstance(snapshot.get("constitution_p18"), str)
            or sha256(snapshot["constitution_p18"].encode()).hexdigest() != revision.get("p18_sha256")
            or revision.get("authority_id") != goal.get("authority_id")
        )):
            raise RuntimeError("INTEGRITY_FAILURE:frozen Director goal drift")
        return snapshot

    docs = repo / "docs"
    revision_path = docs / REVISION_FILE
    snapshot = goal
    if not revision_path.is_file() and repo.resolve() == Path(__file__).resolve().parents[1]:
        raise RuntimeError("INTEGRITY_FAILURE:missing current P18 revision manifest")
    if revision_path.is_file():
        revision = load_json(revision_path)
        if (revision.get("schema") != "pm_constitution_revision_v1"
                or revision.get("effective_from") != "first_new_director_goal_snapshot"
                or revision.get("authority_id") != goal.get("authority_id")):
            raise RuntimeError("INTEGRITY_FAILURE:active P18 revision authority mismatch")
        source = docs / "RESEARCH_CONSTITUTION.md"
        if not source.is_file():
            raise RuntimeError("INTEGRITY_FAILURE:missing active P18 constitution")
        doc = source.read_bytes()
        if sha256(doc).hexdigest() != revision.get("sha256"):
            raise RuntimeError("INTEGRITY_FAILURE:active P18 constitution hash mismatch")
        section = re.search(r"^### P18\..*?(?=^---$)", doc.decode("utf-8"), re.M | re.S)
        if not section:
            raise RuntimeError("INTEGRITY_FAILURE:missing active P18 section")
        p18 = section.group(0)
        if sha256(p18.encode()).hexdigest() != revision.get("p18_sha256"):
            raise RuntimeError("INTEGRITY_FAILURE:active P18 section hash mismatch")
        snapshot = {**goal, "constitution_revision": revision, "constitution_p18": p18}
    once_write_json(path, snapshot)
    return snapshot


def inquiry_cycle_evidence(*, partition_replay: bool, external_transfer: bool) -> dict:
    """The partition verifier checks selection from supplied candidates, without a Core inquiry path."""
    return {
        "schema": "pm_inquiry_cycle_evidence_v1",
        "question_origin": "EXTERNAL_RESEARCH_AGENT",
        "candidate_selection": "EXTERNALLY_SUPPLIED_PARTITION_RULE" if partition_replay else "UNVERIFIED",
        "information_flow": "EXTERNAL_KNOWLEDGE_TRANSFER" if external_transfer else "CORE_INQUIRY_UNVERIFIED",
        "core_question_trace": "NOT_IMPLEMENTED",
    }


def _externally_set(record: dict) -> bool:
    origin = record.get("hypothesis_origin")
    if isinstance(origin, dict):
        origin = origin.get("origin")
    if isinstance(origin, str):
        return bool(re.match(r"^EXTERNAL_RESEARCH_AGENT(?:\b|$)", origin))
    return False


def inquiry_summary(records, memory: dict, failures=()) -> dict:
    """Summarize verified development sign tests without promoting role claims to Core evidence."""
    external_successes = []
    supplied_selection = []
    for record in records:
        if record.get("reviewer_verdict") != "VERIFIED_RESEARCH" or not _externally_set(record):
            continue
        metrics = record.get("metrics", {})
        budget = record.get("budget_audit") or {}
        if type(metrics.get("wins")) is int and type(metrics.get("minimum_wins")) is int:
            independently_replayed = (
                record.get("empirical_replay_provenance") == "INDEPENDENT_TRUSTED_PARTITION_IMPLEMENTATIONS"
                or record["cycle_id"] == "ag-c475b793092854c5"  # C18's separately retained exact replay.
            )
            if independently_replayed:
                supplied_selection.append(record["cycle_id"])
            if metrics["wins"] >= metrics["minimum_wins"] and budget.get("budget_exceeded") is False:
                external_successes.append(record["cycle_id"])

    # Existing evaluators verify selected scientific mechanisms. None verifies the trajectory
    # from Core-generated question to independent knowledge, so no role claim can add credit.
    return {
        "schema": "pm_inquiry_summary_v1",
        "completed_cycles": len(records),
        "research_memory_revision": memory.get("revisions"),
        "verified_external_development_success_cycles": external_successes,
        "verified_supplied_candidate_selection_cycles": supplied_selection,
        "core_selected_external_candidate": 0,
        "core_generated_questions": 0,
        "core_generated_hypotheses": 0,
        "core_generated_verified_knowledge": 0,
        "independent_rediscoveries": 0,
        "environment_novel_rules": 0,
        "human_unknown_discoveries": 0,
        "core_knowledge_revisions_with_reverification": 0,
        "question_to_follow_up_lineage": [],
        "failed_core_inquiry_attempts": None,
        "unresolved_question_provenance_cycles": sum(not _externally_set(record) for record in records),
        "failure_events_by_status": dict(Counter(event["status"] for event in failures)),
        "completed_outcomes_by_type": dict(Counter(
            record.get("cycle_outcome_classification") or "LEGACY_UNCLASSIFIED" for record in records
        )),
        "core_inquiry_information_flow": "UNVERIFIED",
        "core_question_trace": "NOT_IMPLEMENTED",
        "latest_cycle_budget": records[-1].get("budget_audit") if records else None,
        "next_bottleneck": "No verified Core question-origin trace or causal question intervention.",
    }
