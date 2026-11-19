"""UUID role slots, immutable dispatch ledger, failure v2 triage, and agent adapters.

Adapted as an independent copy from ContraMamba's verified ``continuous_slots.py``
and ``continuous_quota.py`` mechanisms for ProtoMind, bridging both:
- ``AntigravitySubagentAdapter`` (real ``define_subagent`` / ``invoke_subagent`` turns)
- ``CodexSdkAgentAdapter`` (Node ``sdk_portable.mjs`` for Codex environments)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Dict, List, Optional
import uuid

from .adapters import PlatformAdapter, get_platform_adapter
from .core import (
    PROPOSAL_BOOLEAN_FLAGS, PROPOSAL_REQUIRED_TEXT_FIELDS,
    atomic_write_json, canonical, digest, load_json, once_write_json, sha_file, utc_now_iso,
)
from .quota import classify_provider_error

PM_ROLE_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "director": {
        "required": [
            "question",
            "evidence",
            "competing_hypotheses",
            "mechanism",
            "falsifier",
            "implementation",
            "data_split",
            "controls",
            "ablations",
            "independent_validation",
            "resources",
            "success",
            "failure",
            "unresolved",
            "hypothesis_id",
            "parent_hypothesis_id",
            "authority_id",
            "baseline_commit",
            "operation",
            "training",
            "oracle_to_model",
            "new_gradient",
            "external_data",
            "gpu",
        ]
    },
    "executor": {
        "required": ["summary", "python_source"],
    },
    "reviewer": {
        "required": ["verdict", "findings", "limitations", "python_source", "next_question"],
    },
    "critic": {
        "required": [
            "assessment",
            "interpretation",
            "counterexamples",
            "theory_update",
            "next_experiment",
            "limitations",
        ]
    },
}


RESPONSE_INVALID = "CODEX_RESPONSE_INVALID"
RESPONSE_REJECTION = "RESPONSE_REJECTION.json"
REPAIR_AUTHORIZATION = "RESPONSE_REPAIR_AUTHORIZATION.json"


def verify_response_repair_authorization(slot: Path, failure: Dict[str, Any]) -> Dict[str, Any]:
    """Verify the original completed stream and the explicit repair authorization."""
    paths = list(slot.glob(f"CODEX_CLI/attempt-*/{REPAIR_AUTHORIZATION}"))
    if len(paths) != 1:
        raise RuntimeError("INTEGRITY_FAILURE:response repair lacks one authorization")
    path = paths[0]
    authorization = load_json(path)
    evidence = load_json(path.with_name(RESPONSE_REJECTION))
    expected = {
        "schema": "pm_codex_response_repair_authorization_v1", "slot_id": slot.name,
        "original_thread_id": evidence["thread_id"], "rejection_sha256": sha_file(path.with_name(RESPONSE_REJECTION)),
        "policy": "new_role_slot_verify_source_before_execution",
    }
    if (
        authorization != expected or failure.get("category") != RESPONSE_INVALID
        or failure.get("confirmed_failure") is not True
        or failure.get("details") != {**expected, "authorization_sha256": sha_file(path)}
        or evidence.get("slot_id") != slot.name or evidence.get("status") != RESPONSE_INVALID
        or evidence.get("events_sha256") != sha_file(path.with_name("events.jsonl"))
        or evidence.get("dispatch_sha256") != sha_file(path.with_name("DISPATCH.json"))
        or evidence.get("process_exit_sha256") != sha_file(path.with_name("PROCESS_EXIT.json"))
    ):
        raise RuntimeError("INTEGRITY_FAILURE:response repair evidence drift")
    return authorization


class AwaitingAgentTurn(RuntimeError):
    """Raised cleanly when an Antigravity slot packet awaits a real subagent turn."""

    def __init__(self, *, slot_id: str, role: str, slot_dir: Path, cycle_id: str) -> None:
        self.slot_id = slot_id
        self.role = role
        self.slot_dir = slot_dir
        self.cycle_id = cycle_id
        super().__init__(f"AWAITING_AGENT_TURN:{role}:{slot_id}:{slot_dir}")


def _quota_text(message: str) -> bool:
    text = str(message or "").lower()
    return any(s in text for s in ("usage limit", "insufficient_quota", "quota exceeded", "limit reached"))


def classify_slot_failure_v2(slot: Path) -> Dict[str, Any]:
    """Post-mortem classification matching ContraMamba ``failure_for(slot)``.

    Never alters immutable ``FAILURE.json``. Only reclassifies confirmed UNKNOWN
    failures when ``events.jsonl`` shows a clean quota ``turn.failed`` event with
    zero ``turn.completed`` or ``agent_message`` outputs.
    """
    orig_path = slot / "FAILURE.json"
    original = load_json(orig_path)
    if original.get("category") not in ("UNKNOWN", "UNKNOWN_OUTCOME") or not original.get("confirmed_failure"):
        return original
    events_path = slot / "events.jsonl"
    if not events_path.exists():
        return original
    events: List[Dict[str, Any]] = []
    for line in events_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except ValueError:
            return original
    if any(
        e.get("type") == "turn.completed"
        or (e.get("type") == "item.completed" and e.get("item", {}).get("type") == "agent_message")
        for e in events
    ):
        return original
    failed = [
        e
        for e in events
        if e.get("type") == "turn.failed" and _quota_text(e.get("error", {}).get("message", ""))
    ]
    if not failed:
        return original
    derived = {
        **original,
        "category": "CODEX_QUOTA",
        "message": failed[-1]["error"]["message"],
        "transport_message": original.get("message"),
        "classification_version": 2,
        "original_failure_sha256": sha_file(orig_path),
        "events_sha256": sha_file(events_path),
    }
    once_write_json(slot / "FAILURE_CLASSIFICATION_V2.json", derived)
    return derived


def validate_role_response(
    role: str,
    payload: Any,
    *,
    p18_required: bool = False,
) -> Dict[str, Any]:
    if role not in PM_ROLE_SCHEMAS:
        raise RuntimeError(f"INTEGRITY_FAILURE:unknown role {role}")
    if not isinstance(payload, dict):
        raise RuntimeError(f"INTEGRITY_FAILURE:{role} response must be JSON object")
    req = PM_ROLE_SCHEMAS[role]["required"]
    missing = [k for k in req if k not in payload]
    if missing:
        raise RuntimeError(f"INTEGRITY_FAILURE:{role} missing required fields {missing}")
    if role in ("executor", "reviewer") and (
        not isinstance(payload["python_source"], str) or not payload["python_source"].strip()
    ):
        raise RuntimeError(f"INTEGRITY_FAILURE:{role} requires Python source text")
    if p18_required:
        from .p18_contract import validate_p18_critic_output, validate_p18_proposal

        if role == "director":
            is_diagnostic = payload.get("authority_id") == "PM-USER-20261116-DIAGNOSTIC"
            validate_p18_proposal(
                payload,
                require_structured_fields=not is_diagnostic,
                from_external_director=True,
            )
        elif role == "critic":
            validate_p18_critic_output(payload, proposal=payload)
    return payload


def validate_slot_response(
    role: str, request: Dict[str, Any], response: Any, *, strict_schema: bool = True,
) -> Dict[str, Any]:
    source = request.get("source") or {}
    if role == "reviewer" and source.get("review_kind") is not None:
        from .partition_runtime import REVIEW_KIND, REVIEW_SCHEMA, STRUCTURED_REVIEW_SCHEMA, validate_review_response

        structured = "facts_sha256" in source
        schema = STRUCTURED_REVIEW_SCHEMA if structured else REVIEW_SCHEMA
        if source["review_kind"] != REVIEW_KIND or request.get("output_schema") != schema:
            raise RuntimeError("INTEGRITY_FAILURE:unsupported preregistration review slot")
        return validate_review_response(response, source["contract_sha256"], structured=structured)
    p18_required = bool(source.get("p18_required")) or (
        role == "director" and isinstance(response, dict)
        and response.get("authority_id") == "PM-USER-20261116-CONTINUOUS-AUTONOMOUS"
    )
    payload = validate_role_response(role, response, p18_required=p18_required)
    # Historic Antigravity diagnostic responses predate enforcing the supplementary schema.
    if not strict_schema:
        return payload
    if role in ("reviewer", "critic"):
        field = "verdict" if role == "reviewer" else "assessment"
        if not isinstance(payload[field], str) or not payload[field].strip():
            raise RuntimeError(f"INTEGRITY_FAILURE:{role} expected nonempty text in {field}")
    if role == "director":
        for field in PROPOSAL_REQUIRED_TEXT_FIELDS:
            if not isinstance(payload.get(field), str) or not payload[field].strip():
                raise RuntimeError(f"INTEGRITY_FAILURE:director expected nonempty text in {field}")
        for flag in PROPOSAL_BOOLEAN_FLAGS:
            if not isinstance(payload.get(flag), bool):
                raise RuntimeError(f"INTEGRITY_FAILURE:director expected boolean {flag}")
    schema = request.get("output_schema", {})
    missing = [field for field in schema.get("required", []) if field not in payload]
    if missing:
        raise RuntimeError(f"INTEGRITY_FAILURE:{role} output schema missing fields {missing}")
    for field, choices in schema.get("enums", {}).items():
        if field in payload and payload[field] not in choices:
            values = payload[field]
            if (
                field != "functional_capability_tested" or not isinstance(values, list)
                or not values or any(value not in choices for value in values)
            ):
                raise RuntimeError(f"INTEGRITY_FAILURE:{role} output schema invalid enum {field}")
    return payload


def code_prompt(
    proposal: Dict[str, Any],
    contracts: Dict[str, Any],
    role: str,
    repair_error: Optional[Dict[str, Any]] = None,
) -> str:
    """Construct isolated prompt for Executor or Independent Reviewer (P6 / P18).

    Matches ContraMamba isolation invariant: Reviewer/P6 NEVER receives
    ``implementation_request`` or Executor numerical results.
    """
    safe_plan: Dict[str, Any] = {
        "hypothesis_id": proposal.get("hypothesis_id"),
        "authority_id": proposal.get("authority_id"),
        "operation": proposal.get("operation"),
        "question": proposal.get("question"),
        "competing_hypotheses": proposal.get("competing_hypotheses"),
        "mechanism": proposal.get("mechanism"),
        "falsifier": proposal.get("falsifier"),
        "data_split": proposal.get("data_split"),
        "controls": proposal.get("controls"),
        "ablations": proposal.get("ablations"),
        "training": proposal.get("training"),
        "new_gradient": proposal.get("new_gradient"),
        "oracle_to_model": proposal.get("oracle_to_model"),
        "gradient_ownership_contract": proposal.get("gradient_ownership_contract"),
        "research_domain": proposal.get("research_domain"),
        "functional_capability_tested": proposal.get("functional_capability_tested"),
        "verification_domain": proposal.get("verification_domain"),
        "initialization_regime": proposal.get("initialization_regime"),
        "hypothesis_origin": proposal.get("hypothesis_origin"),
        "external_knowledge_transfer": proposal.get("external_knowledge_transfer"),
        "independent_core_discovery_claim": proposal.get("independent_core_discovery_claim"),
        "prior_knowledge_inventory": proposal.get("prior_knowledge_inventory"),
        "output_contract": proposal.get("output_contract") or contracts.get("output_contract", ""),
    }
    if proposal.get("seed_issuance"):
        from .seed_protocol import DIRECTOR_FIELDS
        safe_plan.update({key: proposal.get(key) for key in DIRECTOR_FIELDS})
    if role == "executor" and "implementation_request" in proposal:
        safe_plan["implementation_request"] = proposal["implementation_request"]

    is_research = bool(proposal.get("authority_id") == "PM-USER-20261116-CONTINUOUS-AUTONOMOUS" and contracts.get("research_mode"))
    if role == "executor":
        role_header = (
            "You are ProtoMind Executor in an independent session under Charter P01-P18. "
            "Implement clean reproducible Python/NumPy/PyTorch research code satisfying the proposal, "
            "gradient_ownership_contract, ablations, P18 isolation rules (NEVER inject oracle truth or "
            "external-agent solved theories into independent Core discovery paths), empirical vs formal "
            "verification separation, and the output contract (including information_flow_audit across all 8 "
            "channels, empirical_vs_formal_audit, and discovery_provenance_audit)."
            if is_research
            else "You are ProtoMind Executor in an independent session. Implement pure-Python code satisfying the contract."
        )
    else:
        role_header = (
            "You are independent Adversarial ProtoMind Reviewer (P6/P18). You NEVER receive Executor numerical outputs "
            "or Director implementation hints. Audit your independent replay for oracle leakage, external-theory injection into Core, "
            "seed contamination, empirical vs formal verification conflation, and gradient_ownership_contract compliance, "
            "and author an independently implemented Python/NumPy/PyTorch verification script verifying numerical metrics, "
            "parameter invariance, 8-channel information_flow_audit, empirical_vs_formal_audit, and discovery_provenance_audit."
            if is_research
            else "You are independent Adversarial ProtoMind Reviewer (P6). You NEVER receive Executor numerical outputs "
            "or Director implementation hints. Inspect code invariants for leakage/training/hardcoding and author an "
            "independently structured pure-Python recomputation verifying exact numerical agreement."
        )
    parts = [
        role_header,
        "Proposal=" + canonical(safe_plan),
        "Contracts=" + canonical(contracts),
    ]
    if is_research and proposal.get("seed_issuance"):
        from .seed_protocol import (
            RUNNER_INSTRUCTIONS, SINGLE_PROBE_EXECUTOR_OUTPUT, SINGLE_PROBE_MAPPING, SINGLE_PROBE_OUTPUT,
        )
        parts.append(RUNNER_INSTRUCTIONS)
        if role == "executor" and digest(proposal.get("replay_contract")) == SINGLE_PROBE_MAPPING:
            parts.append(SINGLE_PROBE_OUTPUT + SINGLE_PROBE_EXECUTOR_OUTPUT)
        if proposal.get("verification_domain") in {"EMPIRICAL", "HYBRID"}:
            parts.append(
                "Executor must report empirical_verified_by_independent_observation=false. "
                "Reviewer may report it true in runtime output only after completing the independent raw-input replay. "
                "The Reviewer slot verdict VERIFIED_RESEARCH denotes eligibility of the submitted implementation "
                "for that run. The Supervisor decides confirmation after checking both saved executions."
            )
    if not is_research:
        parts.append(
            "Use only the diagnostic harness imports json, math, collections, decimal, hashlib, and sys. "
            "Use its input-only open() and sys.argv. It rejects private attributes and calls to type, "
            "getattr, setattr, delattr, globals, locals, vars, eval, exec, compile, and input."
        )
    if repair_error:
        parts.append("RepairTarget=" + canonical(repair_error))
    return "\n".join(parts)


DEFAULT_RESEARCH_OUTPUT_CONTRACT = (
    "Write a standalone reproducible Python script (NumPy/PyTorch allowed, zero oracle leakage to learner/detector/planner, "
    "and zero external-agent theory injection into independent Core discovery). "
    "sys.argv[1]=INPUT.json, sys.argv[2]=expected_input_sha256, sys.argv[3]=artifacts_dir. "
    "Read raw bytes of sys.argv[1], verify sha256 == sys.argv[2]. Use ONLY dev_seeds from INPUT.json (never frozen confirmation seeds). "
    "Save raw per-seed/per-ablation results and model checkpoints inside artifacts_dir. "
    "Verify every frozen_modules and trainable_modules entry from proposal['gradient_ownership_contract'] by recording pre_sha256, post_sha256, max_abs_delta, and updated bool. "
    "Audit all 8 information-flow channels (data, prompts, teacher_signals, rewards, model_initialization, memory, training_loss, evaluation_path), "
    "empirical vs formal separation (empirical_vs_formal_audit), and provenance separation (discovery_provenance_audit). "
    "Print final single-line JSON to stdout: "
    "{input_sha256:<actual>, metrics:{...}, ablations:{...}, gradient_ownership_audit:{contract_satisfied:bool, modules:{name:{role,pre_sha256,post_sha256,max_abs_delta,updated}}}, "
    "information_flow_audit:{data:{clean:bool,details:str}, prompts:..., teacher_signals:..., rewards:..., model_initialization:..., memory:..., training_loss:..., evaluation_path:...}, "
    "empirical_vs_formal_audit:{verification_domain:str, formal_verified_by_axioms:bool, empirical_verified_by_independent_observation:bool, environment_causal_experiment_performed:bool, internal_model_causal_intervention_performed:bool}, "
    "discovery_provenance_audit:{human_specified_prior:..., external_research_agent:..., protomind_core_generated:..., evaluator_only:..., independent_core_discovery_eligible:bool}, "
    "checkpoint_manifest:{name:sha256}, raw_artifacts:{name:path}}."
)


def blind_reviewer_port_id(proposal: Dict[str, Any]) -> str:
    return "port-" + digest([proposal["hypothesis_id"], proposal["operation"]])[:24]


def blind_research_reviewer_prompt(proposal: Dict[str, Any]) -> str:
    """Build the Reviewer packet from a fixed subset of the frozen design."""
    from .seed_protocol import (
        DIRECTOR_FIELDS, RUNNER_INSTRUCTIONS, SINGLE_PROBE_MAPPING, SINGLE_PROBE_OUTPUT, SINGLE_PROBE_REVIEWER_OUTPUT,
    )

    evidence_format = (SINGLE_PROBE_OUTPUT + SINGLE_PROBE_REVIEWER_OUTPUT
                       if digest(proposal.get("replay_contract")) == SINGLE_PROBE_MAPPING else "")
    fields = (
        "hypothesis_id", "authority_id", "operation", "question", "competing_hypotheses", "falsifier",
        "data_split", "controls", "ablations", "budget_ceiling", "training", "new_gradient",
        "gradient_ownership_contract", "research_domain", "functional_capability_tested",
        "verification_domain", "initialization_regime", "hypothesis_origin", "external_knowledge_transfer",
        "independent_core_discovery_claim", *DIRECTOR_FIELDS,
    )
    plan = {field: proposal.get(field) for field in fields}
    if isinstance(plan["development_budget"], dict):
        plan["development_budget"] = {key: plan["development_budget"][key]
                                      for key in ("setup_seconds", "executor_seconds_per_seed", "reviewer_seconds_per_seed")}
    return (
        "You are the independent P6/P18 Research Reviewer. Author your own executable replay from the "
        "locked scientific design. The Supervisor runs it later with only the allowed raw input and an isolated "
        "workspace. VERIFIED_RESEARCH is eligibility of your submitted implementation for that run. Use REJECTED "
        "if the design cannot be independently implemented or the input contract is insufficient. Do not claim to "
        "have already executed the experiment in your slot response.\n"
        "Proposal=" + canonical(plan) + "\nContracts=" + canonical({
            "port_id": blind_reviewer_port_id(proposal), "research_mode": True,
            "input_schema": "Read the Supervisor input JSON from sys.argv[1], its expected SHA-256 from "
                            "sys.argv[2], and write artifacts only to sys.argv[3].",
        }) + "\n" + DEFAULT_RESEARCH_OUTPUT_CONTRACT + "\n" + RUNNER_INSTRUCTIONS +
        "\nInclude P18 runtime audits and only assert empirical_verified_by_independent_observation=true "
        "in the subprocess output after the complete independent replay.\n" + evidence_format
    )


class RoleSlotLedger:
    """UUID-keyed immutable role slot manager enforcing non-reuse and content binding."""

    def __init__(self, root: Path, *, adapter: Optional[PlatformAdapter] = None) -> None:
        self.slots_dir = Path(root) / "slots"
        self.slots_dir.mkdir(parents=True, exist_ok=True)
        self.adapter = adapter or get_platform_adapter()

    def _slot_db(self, slot: Path, *, initialize: bool = False) -> sqlite3.Connection:
        path = (slot / "slot/dispatch.sqlite").resolve()
        if initialize:
            db = sqlite3.connect(path, timeout=30, isolation_level=None)
        else:
            db = sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=30, isolation_level=None)
        db.executescript(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;"
            "CREATE TABLE IF NOT EXISTS slot_events("
            "seq INTEGER PRIMARY KEY, kind TEXT, payload TEXT, prev_hash TEXT, row_hash TEXT UNIQUE);"
            "CREATE TRIGGER IF NOT EXISTS no_upd BEFORE UPDATE ON slot_events BEGIN SELECT RAISE(ABORT,'immutable'); END;"
            "CREATE TRIGGER IF NOT EXISTS no_del BEFORE DELETE ON slot_events BEGIN SELECT RAISE(ABORT,'immutable'); END;"
        )
        return db

    def _append_event(self, slot: Path, kind: str, payload: Dict[str, Any]) -> str:
        db = self._slot_db(slot)
        try:
            db.execute("BEGIN IMMEDIATE")
            rows = list(db.execute("SELECT seq, kind, payload, prev_hash, row_hash FROM slot_events ORDER BY seq"))
            prev = "0" * 64
            for idx, (seq, ekind, epayload, eprev, ehash) in enumerate(rows, start=1):
                if seq != idx or eprev != prev or digest([seq, ekind, epayload, eprev]) != ehash:
                    raise RuntimeError("INTEGRITY_FAILURE:slot ledger corrupted")
                prev = ehash
            if kind == "INTENT" and any(r[1] == "INTENT" for r in rows):
                raise RuntimeError("SLOT_ALREADY_CONSUMED:duplicate claim")
            if kind == "RESULT" and (
                not any(r[1] == "INTENT" for r in rows) or any(r[1] in {"RESULT", "FAILURE"} for r in rows)
            ):
                raise RuntimeError("INTEGRITY_FAILURE:RESULT_ORDER_OR_DUPLICATE")
            if kind == "FAILURE" and any(r[1] in {"RESULT", "FAILURE"} for r in rows):
                raise RuntimeError("INTEGRITY_FAILURE:FAILURE_AFTER_TERMINAL_EVENT")
            seq = len(rows) + 1
            raw = canonical(payload)
            rhash = digest([seq, kind, raw, prev])
            db.execute("INSERT INTO slot_events VALUES(?,?,?,?,?)", (seq, kind, raw, prev, rhash))
            db.execute("COMMIT")
            return rhash
        except BaseException:
            try:
                db.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            db.close()

    def snapshot(self, slot: Path) -> Dict[str, Any]:
        db = self._slot_db(slot)
        try:
            rows = list(db.execute("SELECT seq, kind, payload, prev_hash, row_hash FROM slot_events ORDER BY seq"))
        finally:
            db.close()
        out: Dict[str, Any] = {"head": {"seq": len(rows), "hash": rows[-1][4] if rows else "0" * 64}}
        prev = "0" * 64
        for index, (seq, kind, raw, previous, row_hash) in enumerate(rows, 1):
            if seq != index or previous != prev or digest([seq, kind, raw, prev]) != row_hash:
                raise RuntimeError("INTEGRITY_FAILURE:slot ledger corrupted")
            if kind.lower() in out:
                raise RuntimeError("INTEGRITY_FAILURE:duplicate slot ledger event")
            out[kind.lower()] = json.loads(raw)
            prev = row_hash
        return out

    def allocate(
        self,
        *,
        cycle_id: str,
        role: str,
        request: Dict[str, Any],
        provenance: Dict[str, Any],
        attempt: int = 1,
        timeout_seconds: float = 600.0,
    ) -> Path:
        if role not in PM_ROLE_SCHEMAS:
            raise RuntimeError(f"ROLE_UNKNOWN:{role}")
        job_id = uuid.uuid4().hex
        slot = self.slots_dir / job_id
        (slot / "slot").mkdir(parents=True, exist_ok=True)
        # Initialize slot sqlite BEFORE writing binding manifest.
        self._slot_db(slot, initialize=True).close()
        req_payload = {"schema": "pm_role_request_v2", "role": role, **request}
        once_write_json(slot / "REQUEST.json", req_payload)
        once_write_json(
            slot / "job.json",
            {
                "job_id": job_id,
                "cycle_id": cycle_id,
                "role": role,
                "attempt": int(attempt),
                "timeout_seconds": float(timeout_seconds),
                "provenance": provenance,
                "request_sha256": sha_file(slot / "REQUEST.json"),
                "created_at": utc_now_iso(),
                "created_at_unix": time.time(),
            },
        )
        once_write_json(
            slot / "binding.json",
            {
                "slot_id": job_id,
                "request_sha256": sha_file(slot / "REQUEST.json"),
                "job_sha256": sha_file(slot / "job.json"),
            },
        )
        # Seal immutable input files OS-agnostically (read-only 0o444 on POSIX).
        for fn in ("REQUEST.json", "job.json", "binding.json"):
            self.adapter.protect_read_only(slot / fn)
        return slot

    def record_heartbeat(
        self,
        slot: Path,
        *,
        stage: str = "RUNNING",
        progress: Optional[Dict[str, Any]] = None,
    ) -> Path:
        self.verify_slot_binding(slot)
        payload: Dict[str, Any] = {
            "schema": "pm_slot_heartbeat_v1",
            "slot_id": slot.name,
            "stage": stage,
            "updated_at": utc_now_iso(),
            "unix_ts": time.time(),
        }
        if progress is not None:
            payload["progress"] = progress
        dest = slot / "HEARTBEAT.json"
        atomic_write_json(dest, payload)
        return dest

    def is_timed_out(
        self,
        slot: Path,
        *,
        now: Optional[float] = None,
        default_timeout_seconds: float = 600.0,
    ) -> tuple[bool, str]:
        if (slot / "RESULT_CAPSULE.json").exists() or (slot / "FAILURE.json").exists():
            return False, "FINALIZED"
        intent_path = slot / "INTENT.json"
        if not intent_path.exists():
            return False, "NOT_CLAIMED"
        job = self.verify_slot_binding(slot)
        timeout_sec = float(job.get("timeout_seconds") or default_timeout_seconds)
        if timeout_sec <= 0:
            return False, "NO_TIMEOUT"
        cur = time.time() if now is None else float(now)

        # Latest liveness timestamp is max(claimed_at, HEARTBEAT.unix_ts)
        intent = load_json(intent_path)
        claimed_iso = str(intent.get("claimed_at") or "")
        last_active = datetime.fromisoformat(claimed_iso.replace("Z", "+00:00")).timestamp() if claimed_iso else float(job.get("created_at_unix", cur))
        hb_path = slot / "HEARTBEAT.json"
        if hb_path.exists():
            try:
                hb = load_json(hb_path)
                hb_ts = float(hb.get("unix_ts", 0.0))
                if hb_ts > last_active:
                    last_active = hb_ts
            except Exception:
                pass
        idle = cur - last_active
        if idle > timeout_sec:
            return True, f"SUBAGENT_TIMEOUT:slot_{slot.name}_idle_{round(idle, 1)}s_exceeded_{timeout_sec}s"
        return False, f"ACTIVE_IDLE_{round(idle, 1)}s"

    def record_failure(
        self,
        slot: Path,
        *,
        category: str,
        message: str,
        confirmed_failure: bool = True,
        details: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self.verify_slot_binding(slot)
        failure_path = slot / "FAILURE.json"
        event = {"category": category, "message": message[:500], "confirmed_failure": bool(confirmed_failure)}
        prior = self.snapshot(slot).get("failure")
        if prior is not None and prior != event:
            raise RuntimeError("INTEGRITY_FAILURE:slot failure ledger event drift")
        if failure_path.exists():
            stored = load_json(failure_path)
            if prior != event or stored.get("details") != details:
                raise RuntimeError("INTEGRITY_FAILURE:slot failure receipt drift")
            return stored
        body: Dict[str, Any] = {
            "schema": "pm_slot_failure_v1",
            "slot_id": slot.name,
            "category": category,
            "confirmed_failure": bool(confirmed_failure),
            "message": message,
            "recorded_at": utc_now_iso(),
        }
        if details is not None:
            body["details"] = details
        if prior is None:
            self._append_event(slot, "FAILURE", event)
        once_write_json(failure_path, body)
        self.adapter.protect_read_only(failure_path)
        return body

    def verify_slot_binding(self, slot: Path) -> Dict[str, Any]:
        job = load_json(slot / "job.json")
        binding = load_json(slot / "binding.json")
        if job.get("job_id") != slot.name or binding.get("slot_id") != slot.name:
            raise RuntimeError("INTEGRITY_FAILURE:slot id mismatch")
        if sha_file(slot / "REQUEST.json") != binding.get("request_sha256"):
            raise RuntimeError("INTEGRITY_FAILURE:slot REQUEST tamper detected")
        if job.get("request_sha256") != binding.get("request_sha256"):
            raise RuntimeError("INTEGRITY_FAILURE:slot request binding mismatch")
        if sha_file(slot / "job.json") != binding.get("job_sha256"):
            raise RuntimeError("INTEGRITY_FAILURE:slot job tamper detected")
        return job

    def claim_intent(self, slot: Path, *, execution_mode: str) -> Dict[str, Any]:
        self.verify_slot_binding(slot)
        req_sha = sha_file(slot / "REQUEST.json")
        intent_body = {
            "slot_id": slot.name,
            "request_sha256": req_sha,
            "execution_mode": execution_mode,
            "claimed_at": utc_now_iso(),
        }
        head_hash = self._append_event(slot, "INTENT", intent_body)
        intent_doc = {**intent_body, "ledger_hash": head_hash}
        once_write_json(slot / "INTENT.json", intent_doc)
        return intent_doc

    def verify_intent(self, slot: Path, state: Dict[str, Any]) -> None:
        intent = state.get("intent")
        if not intent or not (slot / "INTENT.json").is_file():
            raise RuntimeError("INTEGRITY_FAILURE:missing slot intent")
        intent_hash = digest([1, "INTENT", canonical(intent), "0" * 64])
        if (
            intent.get("slot_id") != slot.name
            or intent.get("request_sha256") != sha_file(slot / "REQUEST.json")
            or load_json(slot / "INTENT.json") != {**intent, "ledger_hash": intent_hash}
        ):
            raise RuntimeError("INTEGRITY_FAILURE:slot intent mismatch")

    def commit_result(
        self,
        slot: Path,
        *,
        response: Dict[str, Any],
        execution_provenance: str,
        subagent_conversation_id: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        job = self.verify_slot_binding(slot)
        role = job["role"]
        validate_slot_response(
            role, load_json(slot / "REQUEST.json"), response,
            strict_schema=execution_provenance == "LIVE_CODEX_SLOT_AGENT",
        )
        intent_path = slot / "INTENT.json"
        state = self.snapshot(slot)
        self.verify_intent(slot, state)
        if "failure" in state or (slot / "FAILURE.json").exists():
            raise RuntimeError("INTEGRITY_FAILURE:slot already has a failure record")
        intent_sha = sha_file(intent_path)
        raw_json = canonical(response)
        resp_sha = digest(response)
        capsule = {
            "schema": "pm_slot_result_capsule_v2",
            "slot_id": slot.name,
            "role": role,
            "cycle_id": job["cycle_id"],
            "intent_sha256": intent_sha,
            "request_sha256": sha_file(slot / "REQUEST.json"),
            "response_sha256": resp_sha,
            "raw_json": raw_json,
            "response": response,
            "execution_provenance": execution_provenance,
            "subagent_conversation_id": subagent_conversation_id,
            "thread_id": thread_id,
            "completed_at": utc_now_iso(),
        }
        capsule_path = slot / "RESULT_CAPSULE.json"
        event = {
            "intent_sha256": intent_sha,
            "response_sha256": resp_sha,
            "execution_provenance": execution_provenance,
            "subagent_conversation_id": subagent_conversation_id,
        }
        if capsule_path.exists():
            existing = self.load_verified_result(slot)
            if any(existing.get(key) != value for key, value in event.items()):
                raise RuntimeError("INTEGRITY_FAILURE:RESULT_CAPSULE conflict")
            return existing
        if "result" in state:
            if state["result"] != event:
                raise RuntimeError("INTEGRITY_FAILURE:slot already submitted by a different session or response")
            head_hash = state["head"]["hash"]
        else:
            head_hash = self._append_event(slot, "RESULT", event)
        capsule["ledger_hash"] = head_hash
        atomic_write_json(capsule_path, capsule)
        self.adapter.protect_read_only(capsule_path)
        return capsule

    def read_result_evidence(self, slot: Path) -> Dict[str, Any]:
        """Verify immutable receipt custody without reinterpreting a historical verdict."""
        job = self.verify_slot_binding(slot)
        state = self.snapshot(slot)
        self.verify_intent(slot, state)
        capsule = load_json(slot / "RESULT_CAPSULE.json")
        event = state.get("result")
        if (
            not event or "failure" in state or state["head"]["seq"] != 2
            or capsule.get("ledger_hash") != state["head"]["hash"]
            or any(capsule.get(key) != value for key, value in event.items())
            or capsule.get("slot_id") != slot.name or capsule.get("role") != job["role"]
            or capsule.get("cycle_id") != job["cycle_id"]
        ):
            raise RuntimeError("INTEGRITY_FAILURE:slot capsule ledger mismatch")
        if capsule.get("intent_sha256") != sha_file(slot / "INTENT.json"):
            raise RuntimeError("INTEGRITY_FAILURE:capsule intent sha mismatch")
        if capsule.get("request_sha256") != sha_file(slot / "REQUEST.json"):
            raise RuntimeError("INTEGRITY_FAILURE:capsule request sha mismatch")
        parsed = json.loads(capsule["raw_json"])
        if digest(parsed) != capsule.get("response_sha256") or parsed != capsule.get("response"):
            raise RuntimeError("INTEGRITY_FAILURE:capsule response tamper")
        return capsule

    def load_verified_result(self, slot: Path) -> Dict[str, Any]:
        capsule = self.read_result_evidence(slot)
        validate_slot_response(
            capsule["role"], load_json(slot / "REQUEST.json"), capsule["response"],
            strict_schema=capsule["execution_provenance"] == "LIVE_CODEX_SLOT_AGENT",
        )
        return capsule


def submit_slot_response_file(
    slot_dir: Path,
    response: Dict[str, Any],
    *,
    execution_provenance: str = "LIVE_ANTIGRAVITY_AI_SUBAGENT",
    subagent_conversation_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Commit a verified real subagent JSON output into a waiting slot directory."""
    slot_dir = Path(slot_dir)
    ledger = RoleSlotLedger(slot_dir.parent.parent)
    return ledger.commit_result(
        slot_dir,
        response=response,
        execution_provenance=execution_provenance,
        subagent_conversation_id=subagent_conversation_id,
    )
