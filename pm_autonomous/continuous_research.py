"""ContraMamba-style continuous isolated-CPU autonomous research loop for ProtoMind.

Reuses existing ProtoMind primitives:
- CONTINUOUS_AUTONOMOUS_AUTHORITY_ID (require_continuous_authority)
- codex_orchestrator (observe_quota, launch_turn, read_turn, ENVELOPE, EXECUTOR_SCHEMA)
- research_runner (inspect_research_source, run_research_source)
- ResourceBroker (leases.sqlite mutual exclusion & fairness)
- Ledger (hash-chained SQLite + JSONL snapshot)
- ResearchMemory (read-only seed from verified official Rev.23 + append-only continuous lineage)

Official held experiments (e.g. E0 SCIENTIFIC_HOLD ag-1acbffce20092ea8, Cycle 15
ag-5115468e18894f26, frozen v0.10.1 confirmation seeds) remain untouched and are
never resumed by this lane.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Callable, Dict, List, Optional
import uuid

from .adapters import get_platform_adapter
from .blind_env import FROZEN_V101_CONFIRMATION_SEEDS, generate_disjoint_dev_seeds
from .broker import ResourceBroker
from .core import (
    CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
    Ledger,
    ResearchMemoryManager,
    RuntimePaths,
    append_error_log,
    atomic_write_json,
    canonical,
    digest,
    load_json,
    once_write_json,
    sha_file,
    utc_now_iso,
)
from .isolation import equivalent
from .research_runner import inspect_research_source, run_research_source
from .succession import require_continuous_authority

HELD_OFFICIAL_CYCLE_IDS: frozenset[str] = frozenset({
    "ag-1acbffce20092ea8",  # Official E0 SCIENTIFIC_HOLD
    "ag-5115468e18894f26",  # Official Cycle 15 PROTECTED
})
HELD_OFFICIAL_HYPOTHESIS_IDS: frozenset[str] = frozenset({
    "H-P18-E0-DIAGNOSTIC-QUESTION-CAUSAL-REUSE-V1",
})

DIRECTOR_REQUIRED_STR_FIELDS: tuple[str, ...] = (
    "hypothesis_id",
    "parent_hypothesis_id",
    "follow_up_rationale",
    "question",
    "hypothesis",
    "competing_hypothesis",
    "mechanism",
    "treatment_arm",
    "control_arm",
    "falsifier",
    "claim_limit",
)

CRITIC_ALLOWED_ASSESSMENTS: frozenset[str] = frozenset({
    "SUPPORTED",
    "PARTIALLY_SUPPORTED",
    "FALSIFIED",
    "INCONCLUSIVE",
})

PROPOSAL_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": [
        *DIRECTOR_REQUIRED_STR_FIELDS,
        "metrics_plan",
        "dev_seed_count",
        "budget_seconds",
    ],
    "properties": {
        **{k: {"type": "string"} for k in DIRECTOR_REQUIRED_STR_FIELDS},
        "metrics_plan": {"type": "array", "items": {"type": "string"}},
        "dev_seed_count": {"type": "integer"},
        "budget_seconds": {"type": "integer"},
    },
    "additionalProperties": False,
}

CRITIC_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": [
        "assessment",
        "summary",
        "control_analysis",
        "falsification_result",
        "theory_update",
        "limitations",
        "next_experiment",
    ],
    "properties": {
        "assessment": {"type": "string", "enum": sorted(CRITIC_ALLOWED_ASSESSMENTS)},
        "summary": {"type": "string"},
        "control_analysis": {"type": "string"},
        "falsification_result": {"type": "string"},
        "theory_update": {"type": "string"},
        "limitations": {"type": "string"},
        "next_experiment": {"type": "string"},
    },
    "additionalProperties": False,
}


def _finite_tree(value: Any) -> bool:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(_finite_tree(v) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _finite_tree(v) for k, v in value.items())
    return False


def _stop_path(paths: RuntimePaths) -> Path:
    return paths.research_root / "state" / "STOP_REQUEST.json"


def _lane_root(paths: RuntimePaths) -> Path:
    return paths.research_root / "continuous_cpu"


def _quota_wait_path(paths: RuntimePaths) -> Path:
    return _lane_root(paths) / "state" / "QUOTA_WAIT.json"


def _active_quota_wait(paths: RuntimePaths, *, now: Optional[float] = None) -> Optional[Dict[str, Any]]:
    qp = _quota_wait_path(paths)
    if not qp.is_file():
        return None
    data = load_json(qp)
    plan = data.get("plan") if isinstance(data, dict) else None
    if not isinstance(plan, dict) or type(plan.get("not_before_unix")) not in (int, float):
        return None
    ts = time.time() if now is None else now
    if float(plan["not_before_unix"]) > ts:
        return plan
    # Reset timestamp passed -> clear expired wait marker cleanly.
    qp.unlink(missing_ok=True)
    return None


def _save_lane_quota_wait(paths: RuntimePaths, plan: Dict[str, Any], receipt: Optional[Dict[str, Any]] = None) -> None:
    atomic_write_json(
        _quota_wait_path(paths),
        {
            "schema": "pm_continuous_cpu_quota_wait_v1",
            "saved_at": utc_now_iso(),
            "plan": plan,
            "receipt": receipt,
        },
    )


def _init_continuous_memory(paths: RuntimePaths) -> Dict[str, Any]:
    """Seed append-only continuous_cpu memory from verified official ResearchMemory (read-only)."""
    mem_dir = _lane_root(paths) / "memory"
    mem_dir.mkdir(parents=True, exist_ok=True)
    latest_path = mem_dir / "LATEST.json"
    if latest_path.is_file():
        return load_json(latest_path)

    official_mgr = ResearchMemoryManager(paths.research_root)
    official_mgr.verify_lineage()
    official_mem = official_mgr.load()
    official_sha = sha_file(paths.research_root / "memory" / "LATEST.json")

    seed_facts = [
        {k: f[k] for k in ("fact", "status", "scope", "metrics") if k in f}
        for f in official_mem.get("confirmed_facts", [])[:6]
    ]
    seed_evals = [
        {
            "cycle_id": e.get("cycle_id"),
            "hypothesis_id": e.get("hypothesis_id"),
            "falsification_result": str(e.get("falsification_result", ""))[:500],
            "capability_progress": str(e.get("capability_progress", ""))[:500],
        }
        for e in official_mem.get("cycle_evaluations", [])[-6:]
    ]
    initial = {
        "schema": "pm_continuous_cpu_memory_v1",
        "revision": 0,
        "official_seed_revision": official_mem.get("revisions", 0),
        "official_seed_sha256": official_sha,
        "updated_at": utc_now_iso(),
        "seed_confirmed_facts": seed_facts,
        "seed_cycle_evaluations": seed_evals,
        "completed_cycles": [],
        "supported_findings": [],
        "partially_supported": [],
        "falsified": [],
        "next_questions": [str(q)[:500] for q in official_mem.get("next_questions", [])[-6:]],
    }
    once_write_json(mem_dir / "revision-000000.json", initial)
    atomic_write_json(latest_path, initial)
    return initial


def _append_continuous_memory(paths: RuntimePaths, record: Dict[str, Any], interp: Dict[str, Any]) -> Dict[str, Any]:
    mem_dir = _lane_root(paths) / "memory"
    current = _init_continuous_memory(paths)
    # Idempotency guard on crash recovery: never append same cycle_id twice.
    if any(c.get("cycle_id") == record["cycle_id"] for c in current.get("completed_cycles", [])):
        return current

    next_rev = int(current["revision"]) + 1
    entry = {
        "cycle_id": record["cycle_id"],
        "hypothesis_id": record["hypothesis_id"],
        "parent_hypothesis_id": record["parent_hypothesis_id"],
        "question": record["question"],
        "mechanism": record["mechanism"],
        "assessment": interp["assessment"],
        "falsifier_triggered": record["falsifier_triggered"],
        "controls_passed": record["controls_passed"],
        "comparison": record["comparison"],
        "theory_update": interp["theory_update"],
        "next_experiment": interp["next_experiment"],
        "completed_at": record["completed_at"],
    }
    updated = {
        **current,
        "revision": next_rev,
        "updated_at": utc_now_iso(),
        "completed_cycles": [*current["completed_cycles"], entry],
        "next_questions": [*current.get("next_questions", [])[-10:], interp["next_experiment"]],
    }
    bucket_map = {
        "SUPPORTED": "supported_findings",
        "PARTIALLY_SUPPORTED": "partially_supported",
        "FALSIFIED": "falsified",
    }
    bucket = bucket_map.get(interp["assessment"])
    if bucket is not None:
        updated[bucket] = [*current.get(bucket, []), {
            "cycle_id": record["cycle_id"],
            "hypothesis_id": record["hypothesis_id"],
            "summary": interp["summary"][:600],
            "theory_update": interp["theory_update"][:600],
        }]
    once_write_json(mem_dir / f"revision-{next_rev:06d}.json", updated)
    atomic_write_json(mem_dir / "LATEST.json", updated)
    return updated


def _proposal_fingerprint(proposal: Dict[str, Any]) -> str:
    norm = {
        k: " ".join(str(proposal.get(k, "")).casefold().split())
        for k in ("question", "mechanism", "treatment_arm", "control_arm", "falsifier")
    }
    return digest(norm)


def validate_continuous_proposal(
    proposal: Any,
    *,
    prior_hypothesis_ids: set[str],
    prior_fingerprints: set[str],
    expected_parent_id: str,
) -> Dict[str, Any]:
    if not isinstance(proposal, dict):
        raise ValueError("proposal must be a JSON object")
    required_keys = set(PROPOSAL_SCHEMA["required"])
    missing = sorted(required_keys - set(proposal.keys()))
    if missing:
        raise ValueError(f"proposal missing fields: {missing}")

    cleaned: Dict[str, Any] = {}
    for key in DIRECTOR_REQUIRED_STR_FIELDS:
        val = proposal.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"proposal field {key!r} must be a non-empty string")
        cleaned[key] = val.strip()

    metrics_plan = proposal.get("metrics_plan")
    if (
        not isinstance(metrics_plan, list)
        or not (1 <= len(metrics_plan) <= 12)
        or not all(isinstance(m, str) and m.strip() for m in metrics_plan)
    ):
        raise ValueError("metrics_plan must be a list of 1-12 non-empty strings")
    cleaned["metrics_plan"] = [m.strip() for m in metrics_plan]

    seed_count = proposal.get("dev_seed_count")
    if type(seed_count) is not int or not (4 <= seed_count <= 16):
        raise ValueError("dev_seed_count must be an integer between 4 and 16")
    cleaned["dev_seed_count"] = seed_count

    budget_s = proposal.get("budget_seconds")
    if type(budget_s) is not int or not (10 <= budget_s <= 60):
        raise ValueError("budget_seconds must be an integer between 10 and 60")
    cleaned["budget_seconds"] = budget_s

    # Enforce authority scope & held-experiment firewall
    hid = cleaned["hypothesis_id"]
    if hid in HELD_OFFICIAL_HYPOTHESIS_IDS:
        raise RuntimeError(f"FORBIDDEN_OPERATION:cannot resume held official E0 hypothesis {hid}")
    joined_lower = " ".join(cleaned[k].lower() for k in DIRECTOR_REQUIRED_STR_FIELDS)
    for forbidden_phrase in (
        "ag-1acbffce20092ea8",
        "ag-5115468e18894f26",
        "v101_confirmation_seeds",
        "confirmation seed",
        "oracle_to_model",
        "paid api",
        "contramamba",
    ):
        if forbidden_phrase in joined_lower and not any(
            neg + forbidden_phrase in joined_lower
            for neg in ("without ", "no ", "not ", "never ", "excluding ", "non-")
        ):
            raise ValueError(f"proposal references restricted scope item: {forbidden_phrase}")

    # Enforce distinct non-duplicate hypothesis
    if hid in prior_hypothesis_ids:
        raise ValueError(f"duplicate hypothesis_id: {hid}")
    fp = _proposal_fingerprint(cleaned)
    if fp in prior_fingerprints:
        raise ValueError("duplicate proposal protocol fingerprint")

    # Ensure explicit parent linkage to previous cycle (or BASE-MEM-REV23 for first cycle)
    cleaned["parent_hypothesis_id"] = expected_parent_id
    return cleaned


def validate_experiment_result(result: Any, *, expected_input_sha256: str, expected_seed_count: int) -> Dict[str, Any]:
    if not isinstance(result, dict):
        raise ValueError("experiment output must be a JSON object")
    if not _finite_tree(result):
        raise ValueError("experiment output contains NaN or Infinity")
    if result.get("input_sha256") != expected_input_sha256:
        raise ValueError("experiment output input_sha256 mismatch")

    for req in ("treatment_metrics", "control_metrics", "comparison", "per_seed", "falsifier_triggered", "falsifier_detail", "controls_passed"):
        if req not in result:
            raise ValueError(f"experiment output missing required field: {req}")

    if not isinstance(result["treatment_metrics"], dict) or not result["treatment_metrics"]:
        raise ValueError("treatment_metrics must be a non-empty dict")
    if not isinstance(result["control_metrics"], dict) or not result["control_metrics"]:
        raise ValueError("control_metrics must be a non-empty dict")

    comp = result["comparison"]
    if not isinstance(comp, dict):
        raise ValueError("comparison must be a dict")
    for k in ("primary_metric", "treatment_mean", "control_mean", "delta", "wins", "ties", "losses"):
        if k not in comp:
            raise ValueError(f"comparison missing key: {k}")
    if not isinstance(comp["primary_metric"], str) or not comp["primary_metric"].strip():
        raise ValueError("comparison.primary_metric must be a non-empty string")
    for k in ("treatment_mean", "control_mean", "delta"):
        if type(comp[k]) not in (int, float):
            raise ValueError(f"comparison.{k} must be numeric")
    for k in ("wins", "ties", "losses"):
        if type(comp[k]) is not int or comp[k] < 0:
            raise ValueError(f"comparison.{k} must be a non-negative int")
    if comp["wins"] + comp["ties"] + comp["losses"] != expected_seed_count:
        raise ValueError(
            f"comparison wins+ties+losses ({comp['wins']+comp['ties']+comp['losses']}) != dev_seed_count ({expected_seed_count})"
        )

    per_seed = result["per_seed"]
    if not isinstance(per_seed, list) or len(per_seed) != expected_seed_count:
        raise ValueError(f"per_seed must have exact length {expected_seed_count}")

    if type(result["falsifier_triggered"]) is not bool:
        raise ValueError("falsifier_triggered must be boolean")
    if not isinstance(result["falsifier_detail"], str) or not result["falsifier_detail"].strip():
        raise ValueError("falsifier_detail must be a non-empty string")
    if type(result["controls_passed"]) is not bool:
        raise ValueError("controls_passed must be boolean")
    return result


def validate_critic_output(interp: Any, *, result: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(interp, dict):
        raise ValueError("critic output must be a JSON object")
    for key in CRITIC_SCHEMA["required"]:
        val = interp.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"critic field {key!r} must be a non-empty string")
    assessment = interp["assessment"].strip().upper()
    if assessment not in CRITIC_ALLOWED_ASSESSMENTS:
        raise ValueError(f"invalid critic assessment: {assessment}")
    if (result["falsifier_triggered"] or not result["controls_passed"]) and assessment == "SUPPORTED":
        # Scientific honesty invariant: a triggered falsifier or failed control cannot be SUPPORTED.
        assessment = "FALSIFIED" if result["falsifier_triggered"] else "INCONCLUSIVE"
    return {
        "assessment": assessment,
        "summary": interp["summary"].strip(),
        "control_analysis": interp["control_analysis"].strip(),
        "falsification_result": interp["falsification_result"].strip(),
        "theory_update": interp["theory_update"].strip(),
        "limitations": interp["limitations"].strip(),
        "next_experiment": interp["next_experiment"].strip(),
    }


def _director_prompt(
    *,
    goal_objective: str,
    memory: Dict[str, Any],
    expected_parent_id: str,
    prior_hypothesis_ids: List[str],
    repair_error: Optional[str] = None,
) -> str:
    completed = memory.get("completed_cycles", [])
    recent_completed = completed[-6:]
    latest = completed[-1] if completed else None
    packet = {
        "authority_id": CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
        "scope": "Isolated synthetic CPU experiments under ProtoMind P01-P18 (Autonomous Scientific Theory Creation: nonlinguistic concept/representation formation, active inquiry/probing, causal ablation, falsification & counterexample-driven revision, compositional generalization, learning/inference dynamics). No human answer injection, no oracle leakage, no frozen confirmation holdouts, no GPU/external data, and NEVER resume held official E0 or modify official Cycle 15.",
        "objective": goal_objective,
        "expected_parent_hypothesis_id": expected_parent_id,
        "official_memory_seed_facts": memory.get("seed_confirmed_facts", [])[:4],
        "official_memory_seed_evals": memory.get("seed_cycle_evaluations", [])[-4:],
        "completed_continuous_cycles": recent_completed,
        "latest_completed_cycle": latest,
        "prior_hypothesis_ids_do_not_repeat": prior_hypothesis_ids[-20:],
        "recent_next_questions": memory.get("next_questions", [])[-5:],
    }
    instruction = (
        "You are the autonomous Research Director for ProtoMind running in ContraMamba-style continuous isolated-CPU mode. "
        "Do NOT use tools, inspect files, or ask for user approval. "
        "Design ONE concrete, genuinely novel, falsifiable synthetic CPU experiment that runs cleanly in Python/NumPy/PyTorch-CPU "
        "within 10-45 seconds across 6-10 independent dev seeds, comparing a clear treatment_arm against a matched control_arm.\n"
        "IMPORTANT SEED RULE: Do NOT hardcode literal seed integers (such as 481701..481708) in your hypothesis, mechanism, or falsifier. "
        "The Supervisor automatically issues fresh cryptographically disjoint 64-bit development seeds in INPUT.json['dev_seeds'] "
        "(length = dev_seed_count); your falsifier and validity checks must evaluate directly on whatever dev_seeds are issued in INPUT.json.\n"
    )
    if latest is not None:
        instruction += (
            f"IMPORTANT FOLLOW-UP REQUIREMENT: The previous cycle {latest['cycle_id']} ({latest['hypothesis_id']}) "
            f"produced assessment={latest['assessment']} with next_experiment={latest['next_experiment']!r}. "
            "Your new hypothesis MUST directly build on, test a competing mechanism for, or follow up on the empirical result of the previous cycle, "
            f"with parent_hypothesis_id set to {expected_parent_id!r} and a distinct hypothesis_id.\n"
        )
    else:
        instruction += (
            f"Set parent_hypothesis_id to {expected_parent_id!r} and pick a unique hypothesis_id starting with 'H-PM-CONT-001-'.\n"
        )
    if repair_error:
        instruction += f"PREVIOUS PROPOSAL WAS REJECTED WITH ERROR: {repair_error}. Fix this exact issue.\n"
    instruction += (
        "Return ONLY JSON wrapped in the response_json string field matching this schema: "
        + canonical(PROPOSAL_SCHEMA)
        + "\n\nRESEARCH CONTEXT:\n"
        + canonical(packet)
    )
    return instruction


def _executor_prompt(
    *,
    proposal: Dict[str, Any],
    input_schema: Dict[str, Any],
    repair_error: Optional[Dict[str, Any]] = None,
) -> str:
    instruction = (
        "You are the autonomous Research Executor for ProtoMind. Do NOT use tools or inspect files. "
        "Write a self-contained, deterministic Python script implementing BOTH treatment_arm and control_arm for the proposal below.\n"
        "STRICT SANDBOX & CONTRACT RULES:\n"
        "1. Allowed imports ONLY: math, random, statistics, json, collections, itertools, functools, dataclasses, hashlib, pathlib, sys, time, copy, re, typing, numpy, torch.\n"
        "   NEVER import os, subprocess, socket, ctypes, urllib, requests, tempfile, shutil, scipy, or sklearn. NEVER call eval/exec/compile/__import__.\n"
        "2. Command-line arguments passed by harness: sys.argv[1]=input_json_path, sys.argv[2]=expected_input_sha256, sys.argv[3]=artifacts_dir.\n"
        "3. Read raw bytes of Path(sys.argv[1]), verify hashlib.sha256(raw).hexdigest() == sys.argv[2], then json.loads(raw).\n"
        "4. Loop over ALL seeds in input_data['dev_seeds']. Seed RNG deterministically from each seed (random.Random(seed) / numpy.random.default_rng(seed % (2**32)) / torch.manual_seed(seed % (2**31 - 1))).\n"
        "   Script MUST be 100% deterministic across two independent runs on the same INPUT.json!\n"
        "5. Execute BOTH treatment_arm and matched control_arm on identical synthetic worlds per seed (NO oracle leakage into learner/policy). Include a sanity/null control check and set controls_passed accordingly.\n"
        "6. Evaluate the preregistered falsifier quantitatively and set falsifier_triggered (bool) and falsifier_detail (str).\n"
        "7. Print ONE final valid JSON line to stdout (no NaN/Inf) with EXACT keys:\n"
        "   {\"input_sha256\": expected_sha, \"treatment_metrics\": {...}, \"control_metrics\": {...}, "
        "\"comparison\": {\"primary_metric\": str, \"treatment_mean\": float, \"control_mean\": float, \"delta\": float, \"wins\": int, \"ties\": int, \"losses\": int}, "
        "\"per_seed\": [{\"seed\": int, \"treatment\": float, \"control\": float, \"delta\": float}, ...], "
        "\"falsifier_triggered\": bool, \"falsifier_detail\": str, \"controls_passed\": bool}.\n"
        "   Note: wins + ties + losses MUST equal len(dev_seeds). Keep treatment_metrics/control_metrics compact (summary scalars only, no large per-world arrays). Finish well within budget_seconds!\n"
    )
    if repair_error:
        instruction += (
            "\nPREVIOUS SCRIPT FAILED — FIX THE BUG AND RETURN COMPLETE WORKING python_source:\n"
            + canonical(repair_error)
            + "\n"
        )
    instruction += "\nPROPOSAL:\n" + canonical(proposal) + "\nINPUT_SUMMARY:\n" + canonical(input_schema)
    return instruction


def _critic_prompt(
    *,
    proposal: Dict[str, Any],
    result: Dict[str, Any],
    verification: Dict[str, Any],
    repair_error: Optional[str] = None,
) -> str:
    extra = f"PREVIOUS CRITIC OUTPUT WAS REJECTED WITH ERROR: {repair_error}. Fix this exact issue.\n" if repair_error else ""
    return (
        "You are the autonomous Scientific Critic for ProtoMind. Do NOT use tools or inspect files. "
        "Analyze ONLY the verified empirical results below against the preregistered hypothesis, control arm, and falsifier. "
        "Never claim SUPPORTED if falsifier_triggered is true or controls_passed is false. "
        "Respect claim_limit (synthetic CPU evidence only). Propose a concrete, high-information next_experiment directly motivated by these numbers.\n"
        + extra
        + "Return ONLY JSON wrapped in the response_json string field matching this schema: "
        + canonical(CRITIC_SCHEMA)
        + "\n\nVERIFIED CYCLE EVIDENCE:\n"
        + canonical({"proposal": proposal, "result": result, "verification": verification})
    )


def _codex_role_turn(
    *,
    paths: RuntimePaths,
    cli: str,
    role_dir: Path,
    role: str,
    prompt: str,
    transport: Dict[str, Any],
    timeout: float = 180.0,
) -> Dict[str, Any]:
    """Execute one durable, zero-duplicate Codex CLI turn with server quota auto-wait."""
    from .codex_orchestrator import (
        CodexQuotaExhausted,
        InvalidCodexResponse,
        _decode_response,
        launch_turn,
        observe_quota,
        read_turn,
    )

    stop = _stop_path(paths)
    if stop.exists():
        raise RuntimeError("STOPPED:stop requested before role turn")

    role_dir.mkdir(parents=True, exist_ok=True)
    result_path = role_dir / "RESULT.json"
    if result_path.is_file():
        return load_json(result_path)

    active_wait = _active_quota_wait(paths)
    if active_wait is not None:
        raise CodexQuotaExhausted(active_wait)

    attempts = sorted(p for p in role_dir.glob("attempt-*") if p.is_dir())
    if attempts:
        last = attempts[-1]
        events_path = last / "events.jsonl"
        if events_path.is_file() and events_path.stat().st_size > 0:
            thread_id, answer, usage, category = read_turn(events_path)
            if category == "COMPLETED":
                exit_p = last / "PROCESS_EXIT.json"
                if exit_p.is_file() and load_json(exit_p).get("returncode") != 0:
                    raise RuntimeError("UNKNOWN_OUTCOME:completed Codex stream conflicts with non-zero exit")
                try:
                    parsed = _decode_response(answer, transport)
                except InvalidCodexResponse as exc:
                    raise ValueError(f"malformed Codex JSON response: {exc}") from exc
                once_write_json(last / "COMPLETION.json", {
                    "thread_id": thread_id, "usage": usage, "completed_at": utc_now_iso(),
                })
                once_write_json(result_path, parsed)
                return parsed
            if category in {"CODEX_QUOTA", "TRANSIENT_FAILURE", "ORDINARY_USAGE_DENIED"}:
                attempt_idx = int(last.name.split("-")[1]) + 1
            elif not (last / "PROCESS_EXIT.json").is_file():
                # Interrupted before clean exit (e.g. STOP or crash) -> safe to retry next attempt
                attempt_idx = int(last.name.split("-")[1]) + 1
            else:
                raise RuntimeError(f"UNKNOWN_OUTCOME:prior incomplete attempt {last.name} ({category})")
        else:
            attempt_idx = int(last.name.split("-")[1]) + 1
    else:
        attempt_idx = 1

    attempt = role_dir / f"attempt-{attempt_idx:02d}"
    sandbox = attempt / "sandbox"
    sandbox.mkdir(parents=True, exist_ok=True)

    # Check authenticated server quota BEFORE dispatching a new Codex turn!
    try:
        quota_obs = observe_quota(cli, sandbox)
    except CodexQuotaExhausted as exc:
        _save_lane_quota_wait(paths, exc.plan, exc.receipt)
        raise

    if stop.exists():
        raise RuntimeError("STOPPED:stop requested after quota check")

    (attempt / "prompt.txt").write_text(prompt, encoding="utf-8", newline="\n")
    atomic_write_json(attempt / "transport_schema.json", transport)
    once_write_json(attempt / "DISPATCH.json", {
        "role": role,
        "dispatched_at": utc_now_iso(),
        "prompt_sha256": sha_file(attempt / "prompt.txt"),
        "quota_observed": quota_obs,
    })

    launch_turn(cli, attempt, timeout=timeout, stop=stop)
    thread_id, answer, usage, category = read_turn(attempt / "events.jsonl")
    if category == "CODEX_QUOTA":
        try:
            observe_quota(cli, sandbox)
        except CodexQuotaExhausted as exc:
            _save_lane_quota_wait(paths, exc.plan, exc.receipt)
            raise
        raise RuntimeError("CODEX_QUOTA:rejected without observed reset timestamp")
    if category != "COMPLETED":
        raise RuntimeError(f"{category}:Codex {role} turn did not complete")

    try:
        parsed = _decode_response(answer, transport)
    except InvalidCodexResponse as exc:
        raise ValueError(f"malformed Codex JSON response: {exc}") from exc
    once_write_json(attempt / "COMPLETION.json", {
        "thread_id": thread_id,
        "usage": usage,
        "completed_at": utc_now_iso(),
        "events_sha256": sha_file(attempt / "events.jsonl"),
    })
    once_write_json(result_path, parsed)
    return parsed


def _mirror_to_drive_best_effort(paths: RuntimePaths, status_payload: Dict[str, Any], cycle_dir: Optional[Path] = None) -> None:
    drive_root = Path(r"G:\내 드라이브\ProtoMind-Research\AntigravityContinuous\continuous_cpu")
    if not drive_root.parent.exists():
        return
    try:
        drive_root.mkdir(parents=True, exist_ok=True)
        atomic_write_json(drive_root / "STATUS.json", status_payload)
        mem_latest = _lane_root(paths) / "memory" / "LATEST.json"
        if mem_latest.is_file():
            shutil.copyfile(mem_latest, drive_root / "MEMORY_LATEST.json")
        if cycle_dir is not None and cycle_dir.is_dir():
            dest = drive_root / "cycles" / cycle_dir.name
            dest.mkdir(parents=True, exist_ok=True)
            for fname in ("PROPOSAL.json", "EXECUTOR_RESULT.json", "VERIFICATION_RECEIPT.json", "INTERPRETATION.json", "EXPERIMENT_RECORD.json"):
                src = cycle_dir / fname
                if src.is_file():
                    shutil.copyfile(src, dest / fname)
    except OSError:
        pass


def _log_progress(msg: str) -> None:
    try:
        sys.stderr.write(f"[{utc_now_iso()}][continuous_cpu] {msg}\n")
        sys.stderr.flush()
    except OSError:
        pass


def _write_lane_status(
    paths: RuntimePaths,
    state: Dict[str, Any],
    *,
    status_label: str,
    reason: Optional[str] = None,
    auto_resume: Optional[Dict[str, Any]] = None,
    latest_cycle_dir: Optional[Path] = None,
    mirror_drive: bool = True,
) -> Dict[str, Any]:
    lane_state_dir = _lane_root(paths) / "state"
    lane_state_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "pm_continuous_cpu_status_v1",
        "authority_id": CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
        "official_e0_hold_preserved": True,
        "status": status_label,
        "reason": reason,
        "completed_cycles": state.get("completed_cycles", 0),
        "current_cycle": state.get("current_cycle"),
        "last_hypothesis_id": state.get("last_hypothesis_id"),
        "last_assessment": state.get("last_assessment"),
        "last_next_experiment": state.get("last_next_experiment"),
        "memory_revision": state.get("memory_revision", 0),
        "auto_resume": auto_resume,
        "pid": os.getpid(),
        "updated_at": utc_now_iso(),
    }
    atomic_write_json(lane_state_dir / "STATUS.json", payload)
    md_lines = [
        "# ProtoMind Continuous Autonomous CPU Research",
        "",
        f"- Status: `{status_label}`",
        f"- Completed cycles: `{payload['completed_cycles']}`",
        f"- Official E0 SCIENTIFIC_HOLD preserved: `True` (`ag-1acbffce20092ea8` untouched)",
        f"- Last hypothesis: `{payload['last_hypothesis_id']}` ({payload['last_assessment']})",
        f"- Next direction: {payload['last_next_experiment'] or 'pending'}",
        f"- Reason: {reason or 'none'}",
        f"- Updated: {payload['updated_at']}",
    ]
    (lane_state_dir / "STATUS.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    if mirror_drive:
        _mirror_to_drive_best_effort(paths, payload, cycle_dir=latest_cycle_dir)
    return payload


def run_continuous_cpu_research(
    paths: RuntimePaths,
    *,
    cli: Optional[str] = None,
    max_cycles: Optional[int] = None,
    wait_for_quota_reset: bool = False,
    mirror_drive: bool = True,
    role_runner: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run ContraMamba-style continuous isolated-CPU experiments under CONTINUOUS_AUTONOMOUS_AUTHORITY_ID.

    Repeats Director -> Executor (+ bounded repair) -> Sandboxed CPU execution with
    control arm -> Deterministic independent replay -> Critic -> ResearchMemory update
    until STOP_REQUEST.json, CODEX_QUOTA wait, or max_cycles.
    """
    from .codex_orchestrator import CodexQuotaExhausted, ENVELOPE, EXECUTOR_SCHEMA

    require_continuous_authority(paths)
    adapter = get_platform_adapter()
    stop = _stop_path(paths)

    lane = _lane_root(paths)
    state_dir = lane / "state"
    cycles_dir = lane / "cycles"
    reg_dir = lane / "registry"
    auth_dir = lane / "authority"
    for d in (state_dir, cycles_dir, reg_dir, auth_dir):
        d.mkdir(parents=True, exist_ok=True)

    if role_runner is None:
        if not cli:
            cli = shutil.which("codex")
        if not cli:
            raise RuntimeError("ENVIRONMENT_MISMATCH:Codex CLI is unavailable")

    def call_role(role_dir: Path, role: str, prompt: str, transport: Dict[str, Any]) -> Dict[str, Any]:
        if role_runner is not None:
            result_path = role_dir / "RESULT.json"
            if result_path.is_file():
                return load_json(result_path)
            if stop.exists():
                raise RuntimeError("STOPPED:stop requested before role turn")
            active_wait = _active_quota_wait(paths)
            if active_wait is not None:
                raise CodexQuotaExhausted(active_wait)
            role_dir.mkdir(parents=True, exist_ok=True)
            out = role_runner(role_dir=role_dir, role=role, prompt=prompt, transport=transport)
            once_write_json(result_path, out)
            return out
        return _codex_role_turn(
            paths=paths, cli=cli, role_dir=role_dir, role=role, prompt=prompt, transport=transport,
        )

    goal_path = paths.research_root / "state" / "GOAL.json"
    goal_objective = load_json(goal_path).get("objective", "") if goal_path.is_file() else ""

    with adapter.host_lock(state_dir / "continuous-cpu.lock"):
        state_path = state_dir / "STATE.json"
        state = load_json(state_path) if state_path.is_file() else {
            "schema": "pm_continuous_cpu_state_v1",
            "completed_cycles": 0,
            "current_cycle": None,
            "last_hypothesis_id": None,
            "last_assessment": None,
            "last_next_experiment": None,
            "memory_revision": 0,
            "hypothesis_ids": [],
            "protocol_fingerprints": [],
        }

        ledger = Ledger(reg_dir / "events.sqlite")
        broker = ResourceBroker(paths.broker_root / "ledger" / "leases.sqlite", adapter)
        completed_this_run = 0
        latest_cycle_dir: Optional[Path] = None

        try:
            ledger.verify()
            broker.recover()
            memory = _init_continuous_memory(paths)
            state["memory_revision"] = memory["revision"]
            state["consecutive_technical_failures"] = 0

            while True:
                if stop.exists():
                    return _write_lane_status(
                        paths, state, status_label="STOPPED", reason="operator STOP_REQUEST.json present",
                        latest_cycle_dir=latest_cycle_dir, mirror_drive=mirror_drive,
                    )

                if max_cycles is not None and completed_this_run >= max_cycles:
                    return _write_lane_status(
                        paths, state, status_label="COMPLETE",
                        reason=f"completed {completed_this_run} autonomous experiment cycles",
                        latest_cycle_dir=latest_cycle_dir, mirror_drive=mirror_drive,
                    )

                active_wait = _active_quota_wait(paths)
                if active_wait is not None:
                    if not wait_for_quota_reset:
                        return _write_lane_status(
                            paths, state, status_label="WAIT_RESET",
                            reason=f"Codex quota resets at {active_wait.get('reset_at_utc')}",
                            auto_resume=active_wait, latest_cycle_dir=latest_cycle_dir, mirror_drive=mirror_drive,
                        )
                    _write_lane_status(
                        paths, state, status_label="WAIT_RESET",
                        reason=f"waiting until {active_wait.get('reset_at_utc')}",
                        auto_resume=active_wait, latest_cycle_dir=latest_cycle_dir, mirror_drive=mirror_drive,
                    )
                    while not stop.exists() and (rem := float(active_wait["not_before_unix"]) - time.time()) > 0:
                        time.sleep(min(rem, 5.0))
                    continue

                # Recover active cycle or create fresh cycle directory
                if state.get("current_cycle"):
                    cycle_dir = Path(state["current_cycle"])
                    cycle_id = cycle_dir.name
                else:
                    cycle_id = f"cc-{uuid.uuid4().hex[:12]}"
                    cycle_dir = cycles_dir / cycle_id
                    cycle_dir.mkdir(parents=True, exist_ok=True)
                    once_write_json(cycle_dir / "ORIGIN.json", {
                        "cycle_id": cycle_id,
                        "authority_id": CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
                        "memory_revision": memory["revision"],
                        "created_at": utc_now_iso(),
                    })
                    state["current_cycle"] = str(cycle_dir)
                    atomic_write_json(state_path, state)

                latest_cycle_dir = cycle_dir
                _log_progress(f"cycle={cycle_id} stage=START memory_rev={memory['revision']}")
                _write_lane_status(
                    paths, state, status_label="RUNNING", reason=f"cycle {cycle_id}",
                    latest_cycle_dir=cycle_dir, mirror_drive=mirror_drive,
                )

                try:
                    # ---- STAGE 1: DIRECTOR (Hypothesis & Control Design) ----
                    proposal_path = cycle_dir / "PROPOSAL.json"
                    expected_parent = state.get("last_hypothesis_id") or "BASE-MEM-REV23"
                    if not proposal_path.is_file():
                        prior_hids = set(state.get("hypothesis_ids", []))
                        prior_fps = set(state.get("protocol_fingerprints", []))
                        repair_err: Optional[str] = None
                        proposal: Optional[Dict[str, Any]] = None
                        for attempt_no in range(2):
                            rdir = cycle_dir / "roles" / ("director" if attempt_no == 0 else f"director-repair-{attempt_no}")
                            prompt = _director_prompt(
                                goal_objective=goal_objective,
                                memory=memory,
                                expected_parent_id=expected_parent,
                                prior_hypothesis_ids=state.get("hypothesis_ids", []),
                                repair_error=repair_err,
                            )
                            try:
                                raw_prop = call_role(rdir, "director", prompt, ENVELOPE)
                                proposal = validate_continuous_proposal(
                                    raw_prop,
                                    prior_hypothesis_ids=prior_hids,
                                    prior_fingerprints=prior_fps,
                                    expected_parent_id=expected_parent,
                                )
                                break
                            except ValueError as exc:
                                repair_err = str(exc)
                                if attempt_no >= 1:
                                    raise RuntimeError(f"DIRECTOR_INVALID:{repair_err}") from exc
                        assert proposal is not None
                        once_write_json(proposal_path, proposal)
                        ledger.add("PROPOSAL_CREATED", {
                            "cycle_id": cycle_id,
                            "hypothesis_id": proposal["hypothesis_id"],
                            "parent_hypothesis_id": proposal["parent_hypothesis_id"],
                            "proposal_sha256": sha_file(proposal_path),
                        })
                    proposal = load_json(proposal_path)
                    _log_progress(f"cycle={cycle_id} stage=DIRECTOR_DONE hid={proposal['hypothesis_id']} parent={proposal['parent_hypothesis_id']}")

                    # ---- STAGE 2: DISJOINT DEV SEEDS + INPUT.json ----
                    inp_path = cycle_dir / "INPUT.json"
                    if not inp_path.is_file():
                        exclude = set(FROZEN_V101_CONFIRMATION_SEEDS)
                        conf_reg = paths.research_root / "authority" / "SEED_REGISTRY.json"
                        if conf_reg.is_file():
                            exclude |= set(load_json(conf_reg).get("seeds", []))
                        official_dev_reg = paths.research_root / "authority" / "DEV_SEED_REGISTRY.json"
                        if official_dev_reg.is_file():
                            for b in load_json(official_dev_reg).get("batches", []):
                                exclude |= set(b.get("seeds", []))
                        dev_seeds = generate_disjoint_dev_seeds(
                            proposal["dev_seed_count"],
                            registry_path=auth_dir / "DEV_SEED_REGISTRY.json",
                            purpose=f"{proposal['hypothesis_id']}:{cycle_id}",
                            existing_exclude=exclude,
                            resume_registered_batch=True,
                        )
                        once_write_json(inp_path, {
                            "schema": "pm_continuous_cpu_input_v1",
                            "cycle_id": cycle_id,
                            "hypothesis_id": proposal["hypothesis_id"],
                            "dev_seeds": dev_seeds,
                            "proposal": proposal,
                        })
                    inp_data = load_json(inp_path)
                    inp_sha = sha_file(inp_path)

                    # ---- STAGE 3: EXECUTOR + SANDBOXED CPU RUN + DETERMINISTIC REPLAY (+ BOUNDED REPAIR) ----
                    result_path = cycle_dir / "EXECUTOR_RESULT.json"
                    verify_path = cycle_dir / "VERIFICATION_RECEIPT.json"
                    if not (result_path.is_file() and verify_path.is_file()):
                        input_summary = {
                            "cycle_id": cycle_id,
                            "hypothesis_id": proposal["hypothesis_id"],
                            "dev_seed_count": len(inp_data["dev_seeds"]),
                            "budget_seconds": proposal["budget_seconds"],
                        }
                        repair_err_info: Optional[Dict[str, Any]] = None
                        final_result: Optional[Dict[str, Any]] = None
                        final_verify: Optional[Dict[str, Any]] = None

                        for attempt_idx in range(3):
                            if stop.exists():
                                raise RuntimeError("STOPPED:stop requested during executor stage")
                            suffix = "" if attempt_idx == 0 else f"-repair-{attempt_idx}"
                            code_json_path = cycle_dir / f"EXECUTOR_CODE{suffix}.json"
                            error_json_path = cycle_dir / f"EXECUTOR_ERROR{suffix}.json"
                            if error_json_path.is_file():
                                repair_err_info = load_json(error_json_path)
                                if attempt_idx >= 2:
                                    raise RuntimeError(f"EXECUTOR_REPAIR_EXHAUSTED:{repair_err_info.get('error', '')}")
                                continue
                            if not code_json_path.is_file():
                                exec_prompt = _executor_prompt(
                                    proposal=proposal,
                                    input_schema=input_summary,
                                    repair_error=repair_err_info,
                                )
                                try:
                                    exec_payload = call_role(
                                        cycle_dir / "roles" / f"executor{suffix}",
                                        "executor",
                                        exec_prompt,
                                        EXECUTOR_SCHEMA,
                                    )
                                except ValueError as exc:
                                    repair_err_info = {"attempt": attempt_idx + 1, "error": str(exc)[-2500:], "previous_source": ""}
                                    once_write_json(error_json_path, repair_err_info)
                                    if attempt_idx >= 2:
                                        raise RuntimeError(f"EXECUTOR_REPAIR_EXHAUSTED:{exc}") from exc
                                    continue
                                once_write_json(code_json_path, exec_payload)
                            exec_payload = load_json(code_json_path)
                            source_code = exec_payload["python_source"]

                            work_base = paths.workspaces_root / "continuous_cpu" / cycle_id / f"attempt-{attempt_idx + 1}"
                            run1_dir = work_base / "run1"
                            run2_dir = work_base / "run2_verify"
                            art1_dir = cycle_dir / f"artifacts_attempt_{attempt_idx + 1}_run1"
                            art2_dir = cycle_dir / f"artifacts_attempt_{attempt_idx + 1}_run2"
                            run1_out = work_base / "run1_result.json"
                            run2_out = work_base / "run2_result.json"

                            try:
                                inspect_research_source(source_code)
                                needs_torch = "import torch" in source_code or "from torch" in source_code
                                # Acquire real ResourceBroker CPU lease for sandboxed execution + replay
                                lease_id = broker.acquire(
                                    resource="cpu",
                                    observation=adapter.observe_cpu().to_dict(),
                                    estimate=float(proposal["budget_seconds"]),
                                    project="prototype",
                                    agent_id=paths.agent_id,
                                    telemetry_mode="OBSERVED",
                                )
                                try:
                                    t0 = time.monotonic()
                                    r1 = run_research_source(
                                        source=source_code,
                                        input_path=inp_path,
                                        output_path=run1_out,
                                        work_dir=run1_dir,
                                        artifacts_dir=art1_dir,
                                        repo_root=paths.repo_root,
                                        baseline_root=paths.baseline_root,
                                        adapter=adapter,
                                        require_torch=needs_torch,
                                        max_total_wall_seconds=float(proposal["budget_seconds"]),
                                        stall_timeout=60.0,
                                        spin_timeout=120.0,
                                        max_rss_mib=2048.0,
                                        heartbeat_path=state_dir / "HEARTBEAT.json",
                                        error_log_root=lane,
                                        restrict_role_reads=True,
                                    )
                                    r1 = validate_experiment_result(
                                        r1,
                                        expected_input_sha256=inp_sha,
                                        expected_seed_count=len(inp_data["dev_seeds"]),
                                    )
                                    # Deterministic independent replay in a clean second sandbox!
                                    r2 = run_research_source(
                                        source=source_code,
                                        input_path=inp_path,
                                        output_path=run2_out,
                                        work_dir=run2_dir,
                                        artifacts_dir=art2_dir,
                                        repo_root=paths.repo_root,
                                        baseline_root=paths.baseline_root,
                                        adapter=adapter,
                                        require_torch=needs_torch,
                                        max_total_wall_seconds=float(proposal["budget_seconds"]),
                                        stall_timeout=60.0,
                                        spin_timeout=120.0,
                                        max_rss_mib=2048.0,
                                        heartbeat_path=state_dir / "HEARTBEAT.json",
                                        error_log_root=lane,
                                        restrict_role_reads=True,
                                    )
                                    r2 = validate_experiment_result(
                                        r2,
                                        expected_input_sha256=inp_sha,
                                        expected_seed_count=len(inp_data["dev_seeds"]),
                                    )
                                    elapsed_both = round(time.monotonic() - t0, 3)
                                finally:
                                    broker.release(lease_id, actual=round(time.monotonic() - t0, 3) if "t0" in locals() else None)

                                if not equivalent(r1, r2):
                                    raise RuntimeError("NONDETERMINISTIC_REPLAY:run1 and run2 results differ; ensure strict seed determinism")

                                final_result = r1
                                final_verify = {
                                    "schema": "pm_continuous_cpu_verification_v1",
                                    "cycle_id": cycle_id,
                                    "attempt": attempt_idx + 1,
                                    "deterministic_replay_matched": True,
                                    "source_sha256": digest(source_code),
                                    "input_sha256": inp_sha,
                                    "run1_sha256": digest(r1),
                                    "run2_sha256": digest(r2),
                                    "combined_wall_seconds": elapsed_both,
                                    "controls_passed": r1["controls_passed"],
                                    "falsifier_triggered": r1["falsifier_triggered"],
                                    "verified_at": utc_now_iso(),
                                }
                                break
                            except Exception as exc:
                                err_msg = str(exc)
                                if err_msg.startswith(("STOPPED:", "INTEGRITY_FAILURE:", "WAIT_RESOURCE:")):
                                    raise
                                repair_err_info = {
                                    "attempt": attempt_idx + 1,
                                    "error": err_msg[-2500:],
                                    "previous_source": source_code[-6000:],
                                }
                                once_write_json(error_json_path, repair_err_info)
                                if attempt_idx >= 2:
                                    raise RuntimeError(f"EXECUTOR_REPAIR_EXHAUSTED:{err_msg}") from exc

                        assert final_result is not None and final_verify is not None
                        once_write_json(result_path, final_result)
                        once_write_json(verify_path, final_verify)

                    exec_result = load_json(result_path)
                    verify_receipt = load_json(verify_path)
                    comp = exec_result["comparison"]
                    _log_progress(
                        f"cycle={cycle_id} stage=EXECUTOR_VERIFIED attempt={verify_receipt['attempt']} "
                        f"metric={comp['primary_metric']} delta={comp['delta']} w/t/l={comp['wins']}/{comp['ties']}/{comp['losses']} "
                        f"falsifier={exec_result['falsifier_triggered']} controls={exec_result['controls_passed']}"
                    )

                    # ---- STAGE 4: CRITIC (Result Analysis & Follow-Up Hypothesis Direction) ----
                    interp_path = cycle_dir / "INTERPRETATION.json"
                    if not interp_path.is_file():
                        critic_err: Optional[str] = None
                        interp: Optional[Dict[str, Any]] = None
                        for attempt_no in range(2):
                            rdir = cycle_dir / "roles" / ("critic" if attempt_no == 0 else f"critic-repair-{attempt_no}")
                            critic_prompt = _critic_prompt(
                                proposal=proposal,
                                result=exec_result,
                                verification=verify_receipt,
                                repair_error=critic_err,
                            )
                            try:
                                raw_interp = call_role(rdir, "critic", critic_prompt, ENVELOPE)
                                interp = validate_critic_output(raw_interp, result=exec_result)
                                break
                            except ValueError as exc:
                                critic_err = str(exc)
                                if attempt_no >= 1:
                                    raise RuntimeError(f"CRITIC_INVALID:{critic_err}") from exc
                        assert interp is not None
                        once_write_json(interp_path, interp)
                    interp = load_json(interp_path)

                    # ---- STAGE 5: DURABLE COMMIT, LEDGER, MEMORY UPDATE ----
                    record_path = cycle_dir / "EXPERIMENT_RECORD.json"
                    if not record_path.is_file():
                        record = {
                            "schema": "pm_continuous_cpu_record_v1",
                            "cycle_id": cycle_id,
                            "authority_id": CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
                            "hypothesis_id": proposal["hypothesis_id"],
                            "parent_hypothesis_id": proposal["parent_hypothesis_id"],
                            "follow_up_rationale": proposal["follow_up_rationale"],
                            "question": proposal["question"],
                            "hypothesis": proposal["hypothesis"],
                            "mechanism": proposal["mechanism"],
                            "treatment_arm": proposal["treatment_arm"],
                            "control_arm": proposal["control_arm"],
                            "falsifier": proposal["falsifier"],
                            "comparison": exec_result["comparison"],
                            "treatment_metrics": exec_result["treatment_metrics"],
                            "control_metrics": exec_result["control_metrics"],
                            "falsifier_triggered": exec_result["falsifier_triggered"],
                            "falsifier_detail": exec_result["falsifier_detail"],
                            "controls_passed": exec_result["controls_passed"],
                            "verification_sha256": sha_file(verify_path),
                            "result_sha256": sha_file(result_path),
                            "assessment": interp["assessment"],
                            "summary": interp["summary"],
                            "theory_update": interp["theory_update"],
                            "next_experiment": interp["next_experiment"],
                            "protocol_fingerprint": _proposal_fingerprint(proposal),
                            "completed_at": utc_now_iso(),
                        }
                        once_write_json(record_path, record)
                    record = load_json(record_path)

                    if not any(e.get("cycle_id") == cycle_id for e in ledger.records("CYCLE_COMPLETED")):
                        ledger.add("CYCLE_COMPLETED", {
                            "cycle_id": cycle_id,
                            "hypothesis_id": record["hypothesis_id"],
                            "parent_hypothesis_id": record["parent_hypothesis_id"],
                            "assessment": record["assessment"],
                            "falsifier_triggered": record["falsifier_triggered"],
                            "controls_passed": record["controls_passed"],
                            "record_sha256": sha_file(record_path),
                        })
                        ledger.export_jsonl(reg_dir / "events_snapshot.jsonl")

                    memory = _append_continuous_memory(paths, record, interp)
                    once_write_json(cycle_dir / "COMPLETED.json", {
                        "cycle_id": cycle_id,
                        "hypothesis_id": record["hypothesis_id"],
                        "assessment": record["assessment"],
                        "memory_revision": memory["revision"],
                        "completed_at": utc_now_iso(),
                    })

                    if record["hypothesis_id"] not in state["hypothesis_ids"]:
                        state["hypothesis_ids"].append(record["hypothesis_id"])
                    if record["protocol_fingerprint"] not in state["protocol_fingerprints"]:
                        state["protocol_fingerprints"].append(record["protocol_fingerprint"])
                    state.update({
                        "completed_cycles": len(memory["completed_cycles"]),
                        "current_cycle": None,
                        "last_hypothesis_id": record["hypothesis_id"],
                        "last_assessment": record["assessment"],
                        "last_next_experiment": record["next_experiment"],
                        "memory_revision": memory["revision"],
                        "consecutive_technical_failures": 0,
                    })
                    atomic_write_json(state_path, state)
                    completed_this_run += 1
                    _log_progress(
                        f"cycle={cycle_id} stage=COMPLETED hid={record['hypothesis_id']} "
                        f"assessment={record['assessment']} total_cycles={state['completed_cycles']} mem_rev={memory['revision']}"
                    )
                    _write_lane_status(
                        paths, state, status_label="CYCLE_COMPLETED",
                        reason=f"{cycle_id} ({record['hypothesis_id']} -> {record['assessment']})",
                        latest_cycle_dir=cycle_dir, mirror_drive=mirror_drive,
                    )

                except CodexQuotaExhausted as exc:
                    _save_lane_quota_wait(paths, exc.plan, exc.receipt)
                    if not wait_for_quota_reset:
                        return _write_lane_status(
                            paths, state, status_label="WAIT_RESET",
                            reason=f"Codex quota exhausted until {exc.plan.get('reset_at_utc')}",
                            auto_resume=exc.plan, latest_cycle_dir=cycle_dir, mirror_drive=mirror_drive,
                        )
                    _write_lane_status(
                        paths, state, status_label="WAIT_RESET",
                        reason=f"waiting until {exc.plan.get('reset_at_utc')}",
                        auto_resume=exc.plan, latest_cycle_dir=cycle_dir, mirror_drive=mirror_drive,
                    )
                    while not stop.exists() and (rem := float(exc.plan["not_before_unix"]) - time.time()) > 0:
                        time.sleep(min(rem, 5.0))
                    continue
                except RuntimeError as exc:
                    msg = str(exc)
                    cat = msg.split(":", 1)[0]
                    append_error_log(lane, stage="CONTINUOUS_CPU", category=cat, error=msg, cycle_id=cycle_id)
                    if cat == "STOPPED":
                        return _write_lane_status(
                            paths, state, status_label="STOPPED", reason=msg,
                            latest_cycle_dir=cycle_dir, mirror_drive=mirror_drive,
                        )
                    if cat == "WAIT_RESOURCE":
                        return _write_lane_status(
                            paths, state, status_label="WAIT_RESOURCE", reason=msg,
                            latest_cycle_dir=cycle_dir, mirror_drive=mirror_drive,
                        )
                    if cat in {"DIRECTOR_INVALID", "EXECUTOR_REPAIR_EXHAUSTED", "CRITIC_INVALID"}:
                        # Record technical failure in ledger, clear stuck cycle, and move to a fresh cycle (ContraMamba pattern!)
                        ledger.add("TECHNICAL_FAILURE", {"cycle_id": cycle_id, "category": cat, "error": msg[:1500]})
                        ledger.export_jsonl(reg_dir / "events_snapshot.jsonl")
                        state["current_cycle"] = None
                        state["consecutive_technical_failures"] = state.get("consecutive_technical_failures", 0) + 1
                        atomic_write_json(state_path, state)
                        if state["consecutive_technical_failures"] >= 3:
                            return _write_lane_status(
                                paths, state, status_label="TECHNICAL_FAILURE_LIMIT", reason=msg,
                                latest_cycle_dir=cycle_dir, mirror_drive=mirror_drive,
                            )
                        continue
                    _write_lane_status(
                        paths, state, status_label=cat, reason=msg,
                        latest_cycle_dir=cycle_dir, mirror_drive=mirror_drive,
                    )
                    raise
        finally:
            ledger.close()
            broker.close()
