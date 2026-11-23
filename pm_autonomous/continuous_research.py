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
from hashlib import sha256
import json
import math
import os
import re
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Callable, Dict, List, Optional
import uuid

from .adapters import get_platform_adapter
from .blind_env import FROZEN_V101_CONFIRMATION_SEEDS, generate_disjoint_dev_seeds
from .broker import ResourceBroker
from .continuous_archive import DRIVE_ROOT, publish_backlog
from .continuous_continuity import quarantine_path
from .continuous_core_protocol import contract_for, executor_payload, interpretation_for, proposal_for
from .continuous_portfolio import CORE_TRACK, LEGACY_TOPIC, assess_information, select_topic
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
from .research_runner import CPU_THREAD_ENV, inspect_research_source, resolve_research_python, run_research_source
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

PORTFOLIO_PROPOSAL_SCHEMA = {
    **PROPOSAL_SCHEMA,
    "required": [*PROPOSAL_SCHEMA["required"], "research_topic", "generator_spec", "novelty_rationale"],
    "properties": {
        **PROPOSAL_SCHEMA["properties"],
        **{key: {"type": "string"} for key in ("research_topic", "generator_spec", "novelty_rationale")},
    },
}
PORTFOLIO_CRITIC_SCHEMA = {
    **CRITIC_SCHEMA,
    "required": [*CRITIC_SCHEMA["required"], "information_value"],
    "properties": {
        **CRITIC_SCHEMA["properties"],
        "information_value": {"type": "string", "enum": ["low", "material"]},
    },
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
    for key in ("research_topic", "portfolio_reason", "hypothesis_origin", "information_value",
                "evidence_status", "core_component", "allocation_track", "information_audit", "core_intervention"):
        if key in record:
            entry[key] = record[key]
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
    revision_path = mem_dir / f"revision-{next_rev:06d}.json"
    if revision_path.is_file():
        updated["updated_at"] = load_json(revision_path)["updated_at"]
    once_write_json(revision_path, updated)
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
    portfolio: Optional[Dict[str, Any]] = None,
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

    if portfolio is not None:
        if proposal.get("research_topic") != portfolio["selected_topic"]:
            raise ValueError("proposal research_topic must match the selected portfolio branch")
        if cleaned["parent_hypothesis_id"] != expected_parent_id:
            raise ValueError("proposal parent_hypothesis_id must match the selected branch parent")
        for key in ("generator_spec", "novelty_rationale"):
            value = proposal.get(key)
            if not isinstance(value, str) or not value.strip() or len(value) > 3000:
                raise ValueError(f"proposal {key} must be nonempty and at most 3000 characters")
            cleaned[key] = value.strip()
        cleaned["research_topic"] = portfolio["selected_topic"]

    # Preserve existing proposal handling for cycles already in flight.
    cleaned["parent_hypothesis_id"] = expected_parent_id
    return cleaned


def validate_experiment_result(
    result: Any, *, expected_input_sha256: str, expected_seed_count: int,
    expected_seeds: Optional[List[int]] = None, core_assay: bool = False,
) -> Dict[str, Any]:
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
    if expected_seeds is not None:
        direction = comp.get("higher_is_better")
        if type(direction) is not bool:
            raise ValueError("comparison.higher_is_better must be boolean")
        for seed, row in zip(expected_seeds, per_seed, strict=True):
            if not isinstance(row, dict) or type(row.get("seed")) is not int or row["seed"] != seed:
                raise ValueError("per_seed must contain the exact issued seeds in order")
            if type(row.get("observations")) is not int or row["observations"] < 1:
                raise ValueError("no evaluated observations for an issued seed")
            if any(type(row.get(key)) not in (int, float) for key in ("treatment", "control", "delta")):
                raise ValueError("per_seed treatment, control and delta must be numeric")
            if not _metric_equal(row["delta"], row["treatment"] - row["control"]):
                raise ValueError("per_seed delta does not match the two arms")
            if core_assay:
                _validate_core_trace_counts(row)
        deltas = [row["delta"] * (1 if direction else -1) for row in per_seed]
        means = [math.fsum(row[arm] for row in per_seed) / expected_seed_count for arm in ("treatment", "control")]
        if (not all(_metric_equal(actual, expected) for actual, expected in zip(
                [comp["treatment_mean"], comp["control_mean"], comp["delta"]],
                [*means, means[0] - means[1]], strict=True))
                or [comp["wins"], comp["ties"], comp["losses"]] != [
                    sum(d > 1e-12 for d in deltas), sum(abs(d) <= 1e-12 for d in deltas),
                    sum(d < -1e-12 for d in deltas)]):
            raise ValueError("primary comparison does not reconcile to the issued-seed measurements")
    return result


def _metric_equal(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-12)


def _validate_core_trace_counts(row: Dict[str, Any]) -> None:
    metrics = row.get("core_trace")
    keys = ("observed", "questions_generated", "question_actions", "feedback_observed",
            "verified_updates", "later_reuse")
    if not isinstance(metrics, dict) or any(type(metrics.get(key)) is not int or metrics[key] < 0 for key in keys):
        raise ValueError("missing measured Core trace counts")
    actions = metrics["question_actions"]
    if not (metrics["observed"] > 0 and actions <= metrics["questions_generated"]
            and actions <= metrics["feedback_observed"] <= metrics["observed"]):
        raise ValueError("inconsistent Core observation and action counts")
    controls = metrics.get("control_outcomes")
    if (not isinstance(controls, dict)
            or set(controls) != {"question_removed", "question_replaced", "random", "simple_learner"}
            or any(type(value) not in (int, float) for value in controls.values())):
        raise ValueError("missing matched Core control outcomes")


def validate_critic_output(interp: Any, *, result: Dict[str, Any], portfolio: bool = False) -> Dict[str, Any]:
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
    reviewed = {
        "assessment": assessment,
        "summary": interp["summary"].strip(),
        "control_analysis": interp["control_analysis"].strip(),
        "falsification_result": interp["falsification_result"].strip(),
        "theory_update": interp["theory_update"].strip(),
        "limitations": interp["limitations"].strip(),
        "next_experiment": interp["next_experiment"].strip(),
    }
    if portfolio:
        if interp.get("information_value") not in {"low", "material"}:
            raise ValueError("critic information_value must be low or material")
        if not result["controls_passed"]:
            reviewed["assessment"] = "INCONCLUSIVE"
            reviewed["information_value"] = "low"
        else:
            if result["falsifier_triggered"]:
                reviewed["assessment"] = "FALSIFIED"
            reviewed["information_value"] = interp["information_value"]
    return reviewed


def _director_prompt(
    *,
    goal_objective: str,
    memory: Dict[str, Any],
    expected_parent_id: str,
    prior_hypothesis_ids: List[str],
    repair_error: Optional[str] = None,
    portfolio: Optional[Dict[str, Any]] = None,
) -> str:
    completed = memory.get("completed_cycles", [])
    if portfolio is not None:
        completed = [entry for entry in completed if entry.get("research_topic") == portfolio["selected_topic"]]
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
        "recent_next_questions": (
            [entry["next_experiment"] for entry in completed[-5:]]
            if portfolio is not None else memory.get("next_questions", [])[-5:]
        ),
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
    if portfolio is not None:
        packet["portfolio_selection"] = portfolio
        instruction += (
            f"Use research_topic={portfolio['selected_topic']!r} and parent_hypothesis_id={expected_parent_id!r}. "
            "Specify a standalone synthetic data generator, distributions, RNG stream mapping, split rules, "
            "matched control and measurable decision thresholds so an independent Executor can implement it from "
            "this packet alone. Provide generator_spec and novelty_rationale. Prior cycle numbers and artifacts "
            "are lineage references only. No unavailable dependencies or confirmation data. Specify a falsifier "
            "that can be applied with positive evaluation counts for every seed. Budget covers BOTH worker runs. "
            "The host verifies single-threaded BLAS and fresh-worker replay; do not request in-worker launch or "
            "thread inspection. An externally proposed experiment is a Codex hypothesis.\n"
        )
        if portfolio["selected_topic"] == "A":
            instruction += (
                "Use the pinned existing InquiryCore component on a newly specified synthetic environment. Measure "
                "observation, internally emitted question, chosen action, environment feedback, verified knowledge "
                "update and later reuse. Use equal observation/action budgets for Core treatment, question removal, "
                "question replacement, random and simple learner controls.\n"
            )
        if portfolio.get("schema") == "pm_continuous_portfolio_v2":
            instruction += (
                "Development roots must vary the evaluated world or mechanism, rather than merely shuffle "
                "an exhaustive table. State what counterexample would discriminate the proposed mechanism "
                "from its rival. A deterministic invariant may be a sanity check, and repeated enumeration "
                "cannot establish new information. Explain why this test expands the evidence beyond this family.\\n"
            )
        if latest is not None:
            instruction += "Follow up on the latest completed result in this branch with a distinct discriminating test.\n"
    elif latest is not None:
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
        + canonical(PORTFOLIO_PROPOSAL_SCHEMA if portfolio is not None else PROPOSAL_SCHEMA)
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
        repair_instruction = "PREVIOUS SCRIPT FAILED — FIX THE BUG AND RETURN COMPLETE WORKING python_source:"
        if "research_topic" in proposal:
            repair_instruction = (
                "PREVIOUS SCRIPT FAILED — fix only the technical bug. Keep the exact generator, seed mapping, "
                "arms, thresholds and budget from the immutable proposal. Return complete python_source:"
            )
        instruction += (
            "\n" + repair_instruction + "\n"
            + canonical(repair_error)
            + "\n"
        )
    if "research_topic" in proposal:
        instruction += (
            "\nThe full generator and evaluation must be implemented in this script. Inputs are limited to INPUT.json. "
            "Use each full 64-bit seed with random.Random(seed) or numpy.random.default_rng(seed), with independent "
            "derived streams where preregistered. Missing data, no evaluated units or missing formulas must raise "
            "an error. Never emit defaults, surrogate metrics or artificial ties for unevaluated cases. "
            "Add a positive integer observations to each measured per_seed row, ordered by issued seed. "
            "The delta is treatment minus control. Set comparison.higher_is_better to a boolean, summarize the "
            "unweighted means over roots, and count absolute oriented deltas <=1e-12 as ties. "
            "The host independently executes the replay and verifies runtime and numerical-library thread counts. "
            "Use the combined wall budget in both runs together. Do not inspect host state or launch subprocesses.\n"
        )
        if proposal["research_topic"] == "A":
            instruction += (
                "Import InquiryCore from protomind_inquiry_core (the harness loads and pins this audited component). "
                "Measure Core's real prepare/decide, observe and later predict outputs. Record per_seed.core_trace "
                "with integer observed, questions_generated, question_actions, feedback_observed, verified_updates "
                "and later_reuse from those outputs, and control_outcomes with numerical question_removed, "
                "question_replaced, random, simple_learner results from matched arms. If no questions are generated "
                "in a valid assay, report zero and apply the preregistered scientific decision.\n"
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
    portfolio = "research_topic" in proposal
    if portfolio:
        result = {key: result[key] for key in (
            "comparison", "per_seed", "controls_passed", "falsifier_triggered")}
        extra += (
            "Use numerical claims only from the supplied measured fields. Distinguish passed controls from the "
            "scientific falsifier. Classify information_value as material for a verified new result, a discriminating "
            "negative result or a substantive independent replication, even with tiny effects. Use low for near-"
            "duplicates, unresolved results without new constraints, or failed controls. An external Director's "
            "hypothesis is never a Core-generated question. Attribute Core behavior only to measured trace counts.\n"
        )
    return (
        "You are the autonomous Scientific Critic for ProtoMind. Do NOT use tools or inspect files. "
        "Analyze ONLY the verified empirical results below against the preregistered hypothesis, control arm, and falsifier. "
        "Never claim SUPPORTED if falsifier_triggered is true or controls_passed is false. "
        "Respect claim_limit (synthetic CPU evidence only). Propose a concrete, high-information next_experiment directly motivated by these numbers.\n"
        + extra
        + "Return ONLY JSON wrapped in the response_json string field matching this schema: "
        + canonical(PORTFOLIO_CRITIC_SCHEMA if portfolio else CRITIC_SCHEMA)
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
    timeout: Optional[float] = None,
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

    if timeout is None:
        timeout = {"director": 300.0, "executor": 420.0, "critic": 300.0}[role]
    attempts = sorted((p for p in role_dir.glob("attempt-*") if p.is_dir()),
                      key=lambda p: int(p.name.removeprefix("attempt-")))
    quota_rejections = 0
    attempt_idx = 1
    for last in reversed(attempts):
        events_path = last / "events.jsonl"
        dispatch = last / "DISPATCH.json"
        exit_p = last / "PROCESS_EXIT.json"
        last_seq = int(last.name.removeprefix("attempt-"))
        submitted = dispatch.is_file() or events_path.is_file() or exit_p.is_file()
        if last == attempts[-1]:
            # A pre-dispatch quota check can leave only an empty sandbox.
            attempt_idx = last_seq + int(submitted)
        if submitted:
            thread_id, answer, usage, category = read_turn(events_path)
            exit_code = load_json(exit_p).get("returncode") if exit_p.is_file() else None
            if category == "COMPLETED":
                sent = load_json(dispatch) if dispatch.is_file() else {}
                prompt_path = last / "prompt.txt"
                schema_path = last / "transport_schema.json"
                if (exit_code != 0 or sent.get("role") != role or not prompt_path.is_file()
                        or sent.get("prompt_sha256") != sha_file(prompt_path) or not schema_path.is_file()
                        or load_json(schema_path) != transport):
                    raise RuntimeError("UNKNOWN_OUTCOME:completed stream lacks a matching clean native exit")
                completion = last / "COMPLETION.json"
                events_sha = sha_file(events_path)
                if completion.is_file():
                    saved = load_json(completion)
                    if (saved.get("thread_id") != thread_id or saved.get("usage") != usage
                            or saved.get("events_sha256", events_sha) != events_sha):
                        raise RuntimeError("INTEGRITY_FAILURE:Codex completion receipt drift")
                else:
                    once_write_json(completion, {
                        "thread_id": thread_id, "usage": usage, "completed_at": utc_now_iso(),
                        "events_sha256": events_sha,
                    })
                try:
                    parsed = _decode_response(answer, transport)
                except InvalidCodexResponse as exc:
                    raise ValueError(f"malformed Codex JSON response: {exc}") from exc
                once_write_json(result_path, parsed)
                return parsed
            # A confirmed, zero-work quota rejection may be retried after admission
            # recovers. A missing exit receipt or partial work is an unknown outcome.
            if not (dispatch.is_file() and type(exit_code) is int and exit_code != 0
                    and category == "CODEX_QUOTA" and not answer and usage is None
                    and not any(json.loads(line)["type"].startswith("item.")
                                for line in events_path.read_text(encoding="utf-8").splitlines())):
                raise RuntimeError(f"UNKNOWN_OUTCOME:preserved unresolved {role} {last.name} ({category})")
            quota_rejections += 1
    if quota_rejections >= 3:
        raise RuntimeError(f"UNKNOWN_OUTCOME:{role} exceeded bounded zero-work quota retries")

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

    try:
        launch_turn(cli, attempt, timeout=timeout, stop=stop)
    except (OSError, RuntimeError) as exc:
        events = attempt / "events.jsonl"
        once_write_json(attempt / "UNRESOLVED_DISPATCH.json", {
            "observed_at": utc_now_iso(), "reason": str(exc),
            "events_sha256": sha_file(events) if events.is_file() else None,
        })
        raise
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

    once_write_json(attempt / "COMPLETION.json", {
        "thread_id": thread_id,
        "usage": usage,
        "completed_at": utc_now_iso(),
        "events_sha256": sha_file(attempt / "events.jsonl"),
    })
    try:
        parsed = _decode_response(answer, transport)
    except InvalidCodexResponse as exc:
        raise ValueError(f"malformed Codex JSON response: {exc}") from exc
    once_write_json(result_path, parsed)
    return parsed


def _mirror_to_drive_best_effort(paths: RuntimePaths, status_payload: Dict[str, Any], cycle_dir: Optional[Path] = None) -> None:
    drive_root = DRIVE_ROOT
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


def _codex_usage_by_role(cycle_dir: Path) -> Dict[str, Dict[str, int]]:
    """Aggregate already persisted Codex turn usage without making any LLM calls."""
    roles = {role: {"turns": 0, "input_tokens": 0, "cached_input_tokens": 0,
                    "output_tokens": 0} for role in ("director", "executor", "critic")}
    for receipt in sorted((cycle_dir / "roles").glob("*/attempt-*/COMPLETION.json")):
        role = receipt.parent.parent.name.split("-", 1)[0]
        if role not in roles:
            continue
        try:
            record = load_json(receipt)
        except (OSError, ValueError):
            continue
        usage = record.get("usage") if isinstance(record, dict) else None
        if (not isinstance(usage, dict)
                or any(type(usage.get(key)) is not int or usage[key] < 0
                       for key in ("input_tokens", "cached_input_tokens", "output_tokens"))
                or usage["cached_input_tokens"] > usage["input_tokens"]):
            continue
        roles[role]["turns"] += 1
        for key in ("input_tokens", "cached_input_tokens", "output_tokens"):
            roles[role][key] += usage[key]
    return roles


def _log_progress(msg: str) -> None:
    try:
        sys.stderr.write(f"[{utc_now_iso()}][continuous_cpu] {msg}\n")
        sys.stderr.flush()
    except OSError:
        pass


def _new_cycle_cpu_backend() -> str:
    requested = os.environ.get("PM_CONTINUOUS_CPU_BACKEND", "kaggle").strip().lower()
    return "kaggle" if requested == "remote" else requested


def _cycle_cpu_backend(cycle_dir: Path, workspaces_root: Path, origin: dict) -> str:
    """Recover the backend from cycle evidence, independent of the current settings."""
    backend = origin.get("cpu_execution_backend")
    binding = cycle_dir / "CPU_EXECUTION_BACKEND.json"
    if binding.is_file():
        recorded = load_json(binding)["backend"]
        if backend is not None and backend != recorded:
            raise RuntimeError("INTEGRITY_FAILURE:conflicting cycle CPU backend bindings")
        backend = recorded

    # Earlier work may have a remote intent without an explicit backend binding.
    if backend != "kaggle":
        work = workspaces_root / "continuous_cpu" / cycle_dir.name
        if any(work.glob("attempt-*/*/remote-*/_remote_kaggle/SUBMIT_INTENT.json")):
            if backend is not None:
                raise RuntimeError("INTEGRITY_FAILURE:saved CPU backend conflicts with remote intent")
            backend = "kaggle"
    if backend is None:
        backend = "local"
    if backend not in {"local", "kaggle", "cloudrun"}:
        raise RuntimeError("INTEGRITY_FAILURE:invalid saved cycle CPU backend")
    return backend


def _compact_executor_failure(source: str, error: Exception, attempt: int) -> Dict[str, Any]:
    message = str(error)
    if isinstance(error, SyntaxError):
        category, line = "SYNTAX", error.lineno
        message = error.msg
    else:
        prefix, _, suffix = message.partition(":")
        category = suffix.split(":", 1)[0] if prefix == "TRANSIENT_FAILURE" else prefix
        if not re.fullmatch(r"[A-Z_]{3,64}", category):
            category = "INVALID_SOURCE_OR_RESULT"
        match = re.search(r'experiment_script\.py", line (\d+)', message)
        line = int(match[1]) if match else None
    lines = source.splitlines()
    if line and 1 <= line <= len(lines):
        start, end = max(0, line - 8), line + 7
        excerpt = "\n".join(lines[start:end])[:1600]
    else:
        start = 0
        excerpt = source if len(source) <= 1600 else source[:800] + "\n…\n" + source[-800:]
    return {"attempt": attempt, "category": category, "error": message[-600:],
            "source_sha256": sha256(source.encode("utf-8")).hexdigest(),
            "excerpt_start_line": start + 1, "source_excerpt": excerpt}


def _run_portfolio_worker(
    *, cycle_dir: Path, name: str, attempt: int, source: str, input_path: Path,
    input_sha: str, seeds: List[int], core_source: Optional[Path], deadline: float,
    work_dir: Path, artifacts_dir: Path, run_options: Dict[str, Any],
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    receipt_path = cycle_dir / f"WORKER-{attempt}-{name}.json"
    source_sha = sha256(source.encode("utf-8")).hexdigest()
    remote = run_options.get("execution_backend") == "kaggle"
    worker_dir = work_dir / ("remote-" + name) if remote else None
    expected = {"input_sha256": input_sha, "source_sha256": source_sha,
                "core_sha256": sha_file(core_source) if core_source is not None else None}
    if receipt_path.is_file():
        receipt = load_json(receipt_path)
    else:
        # An interrupted attempt leaves logs but no receipt. A fresh directory
        # avoids using files or process observations from the interrupted worker.
        worker_dir = worker_dir or work_dir / uuid.uuid4().hex[:12]
        worker_artifacts = artifacts_dir / worker_dir.name
        result = run_research_source(
            source=source, input_path=input_path, output_path=worker_dir / "RESULT.json",
            work_dir=worker_dir, artifacts_dir=worker_artifacts, deadline=deadline,
            continuous_contract=True, core_source=core_source, **run_options,
        )
        execution = load_json(worker_dir / "EXECUTION.json")
        observation = load_json(worker_dir / "_input_observation.json")
        if (execution["input_sha256"] != input_sha or execution["source_sha256"] != source_sha
                or observation["input_sha256"] != input_sha or observation["source_sha256"] != source_sha
                or observation["input_open_count"] < 1):
            raise RuntimeError("INTEGRITY_FAILURE:worker input/source binding")
        receipt = {
            **expected, "result": result, "result_sha256": digest(result),
            "environment": observation["environment"], "harness_sha256": execution["harness_sha256"],
            "elapsed_seconds": execution["elapsed_seconds"], "rss_mib": execution["rss_mib"],
            "artifact_sha256": execution["artifact_sha256"],
        }
    if remote:
        worker_artifacts = artifacts_dir / worker_dir.name
        execution_path = worker_dir / "EXECUTION.json"
        observation_path = worker_dir / "_input_observation.json"
        if not execution_path.is_file() or not observation_path.is_file():
            raise RuntimeError("INTEGRITY_FAILURE:remote worker execution evidence missing")
        execution = load_json(execution_path)
        observation = load_json(observation_path)
        expected_evidence = {"execution_sha256": sha_file(execution_path),
                             "observation_sha256": sha_file(observation_path)}
        actual_artifacts = {path.relative_to(worker_artifacts).as_posix(): sha_file(path)
                            for path in worker_artifacts.rglob("*") if path.is_file() and not path.is_symlink()}
        if (any(path.is_symlink() for path in worker_artifacts.rglob("*"))
                or execution["input_observation_sha256"] != expected_evidence["observation_sha256"]
                or any(execution[key] != expected[key] for key in ("input_sha256", "source_sha256"))
                or any(observation[key] != expected[key] for key in ("input_sha256", "source_sha256"))
                or receipt["environment"] != observation["environment"]
                or receipt["artifact_sha256"] != execution["artifact_sha256"] or actual_artifacts != receipt["artifact_sha256"]
                or any(receipt[key] != execution[key] for key in ("harness_sha256", "elapsed_seconds", "rss_mib"))
                or any(key in receipt and receipt[key] != value for key, value in expected_evidence.items())):
            raise RuntimeError("INTEGRITY_FAILURE:remote worker evidence differs from receipt")
        if receipt_path.is_file() and any(key not in receipt for key in expected_evidence):
            raise RuntimeError("INTEGRITY_FAILURE:remote worker lacks bound execution or observation digest")
        receipt.update(expected_evidence)
    if (any(receipt.get(key) != value for key, value in expected.items())
            or receipt["environment"]["threads"] != CPU_THREAD_ENV
            or receipt["environment"]["core_sha256"] != expected["core_sha256"]
            or digest(receipt["result"]) != receipt["result_sha256"]):
        raise RuntimeError("INTEGRITY_FAILURE:worker receipt binding")
    result = validate_experiment_result(
        receipt["result"], expected_input_sha256=input_sha, expected_seed_count=len(seeds),
        expected_seeds=seeds, core_assay=core_source is not None,
    )
    if remote and not receipt_path.exists():
        atomic_write_json(receipt_path, receipt)
    else:
        once_write_json(receipt_path, receipt)
    return result, {k: v for k, v in receipt.items() if k != "result"}


def _verify_numpy_recovery(cycle_dir: Path, workspaces_root: Path, input_sha: str, backend: str) -> Optional[str]:
    """Bind a single replacement attempt to the failed version and the tested worker."""
    path = cycle_dir / "REMOTE_CPU_RECOVERY.json"
    if not path.is_file():
        return None
    import base64

    from .providers.kaggle_adapter import _cpu_runtime
    from .research_runner import RESEARCH_HARNESS_CODE

    original = (workspaces_root / "continuous_cpu" / cycle_dir.name
                / "attempt-1/run1/remote-primary/_remote_kaggle")
    try:
        plan = load_json(path)
        package = load_json(original / "PACKAGE.json")
        intent = load_json(original / "SUBMIT_INTENT.json")
        acknowledgement = load_json(original / "SUBMIT_RESULT.json")
        cached = load_json(original / "COLLECTED.json")
        code = load_json(cycle_dir / "EXECUTOR_CODE.json")
        source_sha = sha256(code["python_source"].encode()).hexdigest()
        job_sha = sha256(json.dumps(package, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        expected = {
            "schema": "pm_remote_cpu_numpy_recovery_v1",
            "cycle_id": cycle_dir.name,
            "input_sha256": input_sha,
            "source_sha256": source_sha,
            "prior_intent_sha256": sha_file(original / "SUBMIT_INTENT.json"),
            "prior_acknowledgement_sha256": sha_file(original / "SUBMIT_RESULT.json"),
            "prior_failure_sha256": sha_file(original / "COLLECTED.json"),
            "replacement_harness_sha256": sha256(RESEARCH_HARNESS_CODE.encode()).hexdigest(),
            "replacement_runtime_sha256": sha256(base64.b64decode(_cpu_runtime(), validate=True)).hexdigest(),
            "replacement_primary_limit": 1,
        }
        evidence = plan["reproduction"]
        if (backend != "kaggle" or {k: v for k, v in plan.items() if k != "reproduction"} != expected
                or package["input_sha256"] != input_sha or package["source_sha256"] != source_sha
                or intent["manifest"]["job_sha256"] != job_sha or cached["job_sha256"] != job_sha
                or cached["failure"] != "REMOTE_WORKER_DID_NOT_VERIFY"
                or cached["schema"] != "pm_remote_cpu_result_v2"
                or set(cached) != {"schema", "job_sha256", "failure"}
                or intent["no_resubmit"] is not True or acknowledgement["accepted"] is not True
                or acknowledgement["kernel_ref"] != intent["manifest"]["kernel_ref"]
                or acknowledgement["version"] != 1 or (cycle_dir / "WORKER-1-primary.json").exists()
                or (original.parents[2] / "run2_verify/remote-replay/_remote_kaggle/SUBMIT_INTENT.json").exists()
                or (cycle_dir / "EXECUTOR_ERROR-repair-1.json").exists()
                or set(evidence) != {"category", "old_harness_sha256", "image_digest",
                                     "exact_package_reproduction_sha256", "kaggle_probe_sha256", "fixed_pair_sha256"}
                or evidence["category"] != "sandbox_access"
                or evidence["old_harness_sha256"] != package["harness_sha256"]
                or any(not isinstance(evidence[k], str) or not re.fullmatch(r"[a-f0-9]{64}", evidence[k])
                       for k in ("old_harness_sha256", "image_digest", "exact_package_reproduction_sha256",
                                 "kaggle_probe_sha256", "fixed_pair_sha256"))):
            raise ValueError
        replacement = cycle_dir / "EXECUTOR_CODE-repair-1.json"
        if replacement.is_file() and load_json(replacement) != code:
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise RuntimeError("INTEGRITY_FAILURE:invalid NumPy worker recovery lineage") from None
    return sha_file(path)


def _worker_environments_match(primary: dict, replay: dict) -> bool:
    """Native libraries are enumerated in load order by the provider."""
    def normalized(environment: dict) -> dict:
        return {**environment, "native_pools": sorted(environment["native_pools"], key=canonical)}

    return normalized(primary) == normalized(replay)


def _verify_completed_execution(cycle_dir: Path, receipt: dict, result: dict, input_sha: str) -> None:
    attempt = receipt["attempt"]
    suffix = "" if attempt == 1 else f"-repair-{attempt - 1}"
    code = load_json(cycle_dir / f"EXECUTOR_CODE{suffix}.json")["python_source"]
    if "remote_recovery_sha256" in receipt:
        path = cycle_dir / "REMOTE_CPU_RECOVERY.json"
        if not path.is_file() or sha_file(path) != receipt["remote_recovery_sha256"]:
            raise RuntimeError("INTEGRITY_FAILURE:CPU recovery lineage changed")
    if not (receipt["deterministic_replay_matched"] is True
            and receipt["input_sha256"] == result["input_sha256"] == input_sha
            and receipt["source_sha256"] == digest(code)
            and receipt["run1_sha256"] == digest(result)
            and receipt["controls_passed"] is result["controls_passed"]
            and receipt["falsifier_triggered"] is result["falsifier_triggered"]):
        raise RuntimeError("INTEGRITY_FAILURE:completed CPU receipt does not match source, input or result")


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


def _quiescent_handoff(lane: Path, workspaces_root: Path, state: dict, memory: dict, ledger: Ledger) -> Optional[dict]:
    """Seal a handoff only at a committed boundary or a reservation with no dispatch."""
    request_path = lane / "state" / "HANDOFF_REQUEST.json"
    try:
        raw = request_path.read_bytes()
    except FileNotFoundError:
        return None

    cursor = state.get("current_cycle")
    if cursor:
        cycle = Path(cursor)
        if (cycle.parent != lane / "cycles" or not (cycle / "ORIGIN.json").is_file()
                or any(p.name not in {"ORIGIN.json", "PORTFOLIO.json"} for p in cycle.iterdir())
                or (workspaces_root / "continuous_cpu" / cycle.name).exists()
                or any(row["cycle_id"] == cycle.name for row in ledger.records("PROPOSAL_CREATED"))):
            return None  # The active cycle keeps its normal dispatch and recovery contract.

    try:
        request = json.loads(raw)
        request_id = request["request_id"]
        if request.get("schema") != "pm_cpu_handoff_request_v1" or not isinstance(request_id, str) or not re.fullmatch(
                r"[a-f0-9]{32}", request_id):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise RuntimeError("INTEGRITY_FAILURE:invalid continuous CPU handoff request") from None

    state_path = lane / "state" / "STATE.json"
    latest_memory = lane / "memory" / "LATEST.json"
    revision = memory["revision"]
    snapshot = lane / "memory" / f"revision-{revision:06d}.json"
    completed = ledger.records("CYCLE_COMPLETED")
    committed_ids = [row["cycle_id"] for row in completed]
    if (memory != load_json(latest_memory) or sha_file(latest_memory) != sha_file(snapshot)
            or revision != len(committed_ids) or len(set(committed_ids)) != revision
            or committed_ids != [entry["cycle_id"] for entry in memory["completed_cycles"]]
            or state["completed_cycles"] != revision):
        raise RuntimeError("INTEGRITY_FAILURE:handoff ledger, memory and state disagree")
    if not state_path.is_file() and revision == 0 and not cursor:
        atomic_write_json(state_path, state)
    durable_state = load_json(state_path)
    if (durable_state.get("memory_revision") != revision or durable_state.get("completed_cycles") != revision
            or durable_state.get("current_cycle") != cursor):
        raise RuntimeError("INTEGRITY_FAILURE:handoff state is not durable")
    last = completed[-1] if completed else None
    if last:
        cycle = lane / "cycles" / last["cycle_id"]
        record = load_json(cycle / "EXPERIMENT_RECORD.json")
        completion = load_json(cycle / "COMPLETED.json")
        if (sha_file(cycle / "EXPERIMENT_RECORD.json") != last["record_sha256"]
                or completion["cycle_id"] != last["cycle_id"] or completion["memory_revision"] != revision
                or sha_file(cycle / "EXECUTOR_RESULT.json") != record["result_sha256"]
                or sha_file(cycle / "VERIFICATION_RECEIPT.json") != record["verification_sha256"]):
            raise RuntimeError("INTEGRITY_FAILURE:handoff completion evidence does not match ledger")

    receipt = {
        "schema": "pm_cpu_handoff_ready_v1",
        "request_id": request_id,
        "request_sha256": sha256(raw).hexdigest(),
        "ledger_tail_sha256": ledger.verify(),
        "state_sha256": sha_file(state_path),
        "memory_sha256": sha_file(latest_memory),
        "memory_revision": revision,
        "last_completed_cycle": last["cycle_id"] if last else None,
        "undispatched_cycle": Path(cursor).name if cursor else None,
    }
    ready_path = lane / "state" / "HANDOFF_READY.json"
    if not ready_path.is_file() or load_json(ready_path) != receipt:
        atomic_write_json(ready_path, receipt)
    return receipt


def run_continuous_cpu_research(
    paths: RuntimePaths,
    *,
    cli: Optional[str] = None,
    max_cycles: Optional[int] = None,
    wait_for_quota_reset: bool = False,
    mirror_drive: bool = True,
    mirror_git: bool = False,
    role_runner: Optional[Callable[..., Dict[str, Any]]] = None,
    remote_new_cycles_only: bool = False,
) -> Dict[str, Any]:
    """Run ContraMamba-style continuous isolated-CPU experiments under CONTINUOUS_AUTONOMOUS_AUTHORITY_ID.

    Repeats Director -> Executor (+ bounded repair) -> Sandboxed CPU execution with
    control arm -> Deterministic independent replay -> Critic -> ResearchMemory update
    until an operator stop, a quiescent handoff, a Codex quota wait, or max_cycles.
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

        def preserve() -> None:
            for drive, git in ((mirror_drive, False), (False, mirror_git)):
                if not (drive or git):
                    continue
                try:
                    publish_backlog(paths, ledger, memory, drive=drive, git=git)
                except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
                    if str(exc).startswith("INTEGRITY_FAILURE:"):
                        raise
                    channel = "Drive" if drive else "GitHub"
                    _log_progress(f"evidence preservation pending ({channel}): {exc}")
                    append_error_log(lane, stage="PUBLICATION", category="WAIT_BACKUP", error=str(exc))

        try:
            ledger.verify()
            broker.recover()
            memory = _init_continuous_memory(paths)
            state["memory_revision"] = memory["revision"]
            state.setdefault("consecutive_technical_failures", 0)

            def handoff_status() -> Optional[dict]:
                receipt = _quiescent_handoff(lane, paths.workspaces_root, state, memory, ledger)
                if receipt is None:
                    return None
                return _write_lane_status(
                    paths, state, status_label="HANDOFF_READY",
                    reason="persisted cycle boundary; launcher must verify both locks are released",
                    latest_cycle_dir=latest_cycle_dir, mirror_drive=mirror_drive,
                )

            while True:
                if stop.exists():
                    return _write_lane_status(
                        paths, state, status_label="STOPPED", reason="operator STOP_REQUEST.json present",
                        latest_cycle_dir=latest_cycle_dir, mirror_drive=mirror_drive,
                    )

                # Existing scheduled invocations also repair any interrupted publication.
                if completed_this_run == 0 or not state.get("current_cycle"):
                    preserve()

                if (handoff := handoff_status()) is not None:
                    return handoff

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
                    if quarantine_path(lane, cycle_id).is_file():
                        return _write_lane_status(
                            paths, state, status_label="UNKNOWN_OUTCOME",
                            reason="an operational quarantine receipt blocks this cursor",
                            latest_cycle_dir=cycle_dir, mirror_drive=mirror_drive,
                        )
                else:
                    backend = _new_cycle_cpu_backend()
                    blocked = {
                        "cloudrun": "CLOUDRUN_BUDGET_AND_IMAGE_NOT_VERIFIED",
                        "local": "LOCAL_CPU_DISABLED_FOR_NEW_AUTONOMOUS_CYCLES",
                    }
                    allowed = {"kaggle"} if remote_new_cycles_only else {"local", "kaggle"}
                    if backend not in allowed:
                        reason = "WAIT_RESOURCE:" + blocked.get(backend, "UNKNOWN_REMOTE_CPU_BACKEND")
                        return _write_lane_status(
                            paths, state, status_label="WAIT_RESOURCE", reason=reason,
                            latest_cycle_dir=latest_cycle_dir, mirror_drive=mirror_drive,
                        )
                    cycle_id = f"cc-{uuid.uuid4().hex[:12]}"
                    cycle_dir = cycles_dir / cycle_id
                    cycle_dir.mkdir(parents=True, exist_ok=True)
                    origin = {
                        "cycle_id": cycle_id,
                        "authority_id": CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
                        "memory_revision": memory["revision"],
                        "created_at": utc_now_iso(),
                        "portfolio_enabled": True,
                        "cpu_execution_backend": backend,
                    }
                    previous_dispatch = state.get("last_quarantined_dispatch")
                    if previous_dispatch and previous_dispatch["memory_revision"] == memory["revision"]:
                        receipt_path = quarantine_path(lane, previous_dispatch["cycle_id"])
                        if not receipt_path.is_file() or sha_file(receipt_path) != previous_dispatch["receipt_sha256"]:
                            raise RuntimeError("INTEGRITY_FAILURE:continuity quarantine receipt mismatch")
                        origin["after_quarantined_dispatch"] = previous_dispatch
                    once_write_json(cycle_dir / "ORIGIN.json", origin)
                    state["current_cycle"] = str(cycle_dir)
                    atomic_write_json(state_path, state)

                latest_cycle_dir = cycle_dir
                _log_progress(f"cycle={cycle_id} stage=START memory_rev={memory['revision']}")
                lane_status_path = state_dir / "STATUS.json"
                previous_status = load_json(lane_status_path) if lane_status_path.is_file() else {}
                reported_hold = (previous_status.get("status") in {"UNKNOWN_OUTCOME", "REMOTE_UNKNOWN_OUTCOME", "WAIT_RESOURCE", "WAIT_CREDENTIALS"}
                                 and previous_status.get("current_cycle") == str(cycle_dir))
                if not reported_hold:
                    _write_lane_status(
                        paths, state, status_label="RUNNING", reason=f"cycle {cycle_id}",
                        latest_cycle_dir=cycle_dir, mirror_drive=mirror_drive,
                    )

                try:
                    # ---- STAGE 1: DIRECTOR (Hypothesis & Control Design) ----
                    origin = load_json(cycle_dir / "ORIGIN.json")
                    portfolio = None
                    if origin.get("portfolio_enabled") is True:
                        portfolio_path = cycle_dir / "PORTFOLIO.json"
                        if not portfolio_path.is_file():
                            once_write_json(portfolio_path, select_topic(
                                memory["completed_cycles"], ledger.records("TECHNICAL_FAILURE"),
                            ))
                        portfolio = load_json(portfolio_path)
                    proposal_path = cycle_dir / "PROPOSAL.json"
                    expected_parent = state.get("last_hypothesis_id") or "BASE-MEM-REV23"
                    trusted_core = portfolio is not None and portfolio.get("allocation_track") == CORE_TRACK
                    if portfolio is not None:
                        expected_parent = portfolio["parent_hypothesis_id"]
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
                                portfolio=portfolio,
                            )
                            try:
                                # Recheck before the Director's first dispatch: a
                                # request may arrive while the cursor is reserved.
                                if (handoff := handoff_status()) is not None:
                                    return handoff
                                raw_prop = (proposal_for(portfolio, cycle_id) if trusted_core
                                            else call_role(rdir, "director", prompt, ENVELOPE))
                                proposal = validate_continuous_proposal(
                                    raw_prop,
                                    prior_hypothesis_ids=prior_hids,
                                    prior_fingerprints=prior_fps,
                                    expected_parent_id=expected_parent,
                                    portfolio=portfolio,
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
                    core_source = None
                    if proposal.get("research_topic") == "A":
                        core_source = cycle_dir / "CORE_SOURCE.py"
                        if not core_source.is_file():
                            shutil.copyfile(Path(__file__).with_name("e0_inquiry_core.py"), core_source)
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
                        input_packet = {
                            "schema": "pm_continuous_cpu_input_v1",
                            "cycle_id": cycle_id,
                            "hypothesis_id": proposal["hypothesis_id"],
                            "dev_seeds": dev_seeds,
                            "proposal": proposal,
                        }
                        if core_source is not None:
                            input_packet["core_source_sha256"] = sha_file(core_source)
                        if trusted_core:
                            assert core_source is not None
                            input_packet["core_contract"] = contract_for(portfolio, core_source)
                        once_write_json(inp_path, input_packet)
                    inp_data = load_json(inp_path)
                    inp_sha = sha_file(inp_path)
                    if portfolio is not None and (inp_data.get("proposal") != proposal or inp_data.get("cycle_id") != cycle_id):
                        raise RuntimeError("INTEGRITY_FAILURE:input differs from the saved experiment proposal")
                    if core_source is not None and inp_data.get("core_source_sha256") != sha_file(core_source):
                        raise RuntimeError("INTEGRITY_FAILURE:pinned Core component hash mismatch")
                    core_contract = inp_data.get("core_contract")
                    if trusted_core and (not isinstance(core_contract, dict) or
                                         core_contract.get("case") != portfolio["core_case"] or
                                         core_contract.get("core_sha256") != inp_data["core_source_sha256"]):
                        raise RuntimeError("INTEGRITY_FAILURE:Core causal contract missing or changed")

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
                        backend = _cycle_cpu_backend(cycle_dir, paths.workspaces_root, origin)
                        if backend == "cloudrun":
                            raise RuntimeError("WAIT_RESOURCE:CLOUDRUN_BUDGET_AND_IMAGE_NOT_VERIFIED")
                        if backend != "local" and portfolio is None:
                            raise RuntimeError("WAIT_RESOURCE:REMOTE_LEGACY_CONTRACT_NOT_PORTED")
                        recovery = _verify_numpy_recovery(cycle_dir, paths.workspaces_root, inp_sha, backend)
                        repair_err_info: Optional[Dict[str, Any]] = None
                        failed_sources = set()
                        final_result: Optional[Dict[str, Any]] = None
                        final_verify: Optional[Dict[str, Any]] = None

                        for attempt_idx in ((1,) if recovery else range(3)):
                            if stop.exists():
                                raise RuntimeError("STOPPED:stop requested during executor stage")
                            suffix = "" if attempt_idx == 0 else f"-repair-{attempt_idx}"
                            code_json_path = cycle_dir / f"EXECUTOR_CODE{suffix}.json"
                            error_json_path = cycle_dir / f"EXECUTOR_ERROR{suffix}.json"
                            if error_json_path.is_file():
                                repair_err_info = load_json(error_json_path)
                                legacy = repair_err_info.pop("previous_source", "")
                                if legacy:
                                    repair_err_info = _compact_executor_failure(
                                        legacy, ValueError(repair_err_info["error"]), attempt_idx + 1,
                                    )
                                known_sha = repair_err_info.get("source_sha256") or repair_err_info.get("previous_source_sha256")
                                if known_sha:
                                    failed_sources.add(known_sha)
                                if attempt_idx >= 2:
                                    raise RuntimeError(f"EXECUTOR_REPAIR_EXHAUSTED:{repair_err_info.get('error', '')}")
                                continue
                            if recovery and not code_json_path.is_file():
                                once_write_json(code_json_path, load_json(cycle_dir / "EXECUTOR_CODE.json"))
                            if not code_json_path.is_file():
                                if (handoff := handoff_status()) is not None:
                                    return handoff
                                exec_prompt = _executor_prompt(
                                    proposal=proposal,
                                    input_schema=input_summary,
                                    repair_error=repair_err_info,
                                )
                                try:
                                    exec_payload = executor_payload() if trusted_core else call_role(
                                        cycle_dir / "roles" / f"executor{suffix}",
                                        "executor",
                                        exec_prompt,
                                        EXECUTOR_SCHEMA,
                                    )
                                except ValueError as exc:
                                    repair_err_info = _compact_executor_failure("", exc, attempt_idx + 1)
                                    once_write_json(error_json_path, repair_err_info)
                                    if attempt_idx >= 2:
                                        raise RuntimeError(f"EXECUTOR_REPAIR_EXHAUSTED:{exc}") from exc
                                    continue
                                once_write_json(code_json_path, exec_payload)
                            exec_payload = load_json(code_json_path)
                            source_code = exec_payload["python_source"]
                            if sha256(source_code.encode("utf-8")).hexdigest() in failed_sources:
                                raise RuntimeError("EXECUTOR_REPAIR_EXHAUSTED:unchanged failed source")
                            if trusted_core and sha256(source_code.encode()).hexdigest() != core_contract["assay_sha256"]:
                                raise RuntimeError("INTEGRITY_FAILURE:Core causal assay source differs from contract")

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
                                remote_cpu = backend == "kaggle"
                                python_info = resolve_research_python(
                                    adapter=adapter, require_torch=needs_torch, require_threadpoolctl=True,
                                ) if portfolio is not None and not remote_cpu else None
                                # Acquire real ResourceBroker CPU lease for sandboxed execution + replay
                                lease_id = None
                                if not remote_cpu:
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
                                    if portfolio is not None:
                                        deadline = t0 + proposal["budget_seconds"]
                                        worker_results = []
                                        for name, work_dir, artifacts in (
                                            ("primary", run1_dir, art1_dir), ("replay", run2_dir, art2_dir),
                                        ):
                                            worker_result, worker_evidence = _run_portfolio_worker(
                                                cycle_dir=cycle_dir, name=name, attempt=attempt_idx + 1,
                                                source=source_code, input_path=inp_path, input_sha=inp_sha,
                                                seeds=inp_data["dev_seeds"], core_source=core_source, deadline=deadline,
                                                work_dir=work_dir, artifacts_dir=artifacts,
                                                run_options={
                                                    "repo_root": paths.repo_root, "baseline_root": paths.baseline_root,
                                                    "adapter": adapter, "require_torch": needs_torch,
                                                    "python_info": python_info, "stop_path": stop, "max_rss_mib": 2048.0,
                                                    "execution_backend": backend, "remote_broker": broker if remote_cpu else None,
                                                    "remote_agent_id": paths.agent_id,
                                                    "remote_compute_budget_seconds": (max(0.0, proposal["budget_seconds"] -
                                                        sum(receipt["elapsed_seconds"] for _, receipt in worker_results)) if remote_cpu else None),
                                                    "heartbeat_path": state_dir / "HEARTBEAT.json", "error_log_root": lane,
                                                },
                                            )
                                            worker_results.append((worker_result, worker_evidence))
                                            if name == "primary":
                                                deadline -= max(0, worker_evidence["elapsed_seconds"] - (time.monotonic() - t0))
                                        (r1, primary), (r2, replay) = worker_results
                                        if not _worker_environments_match(primary["environment"], replay["environment"]):
                                            raise RuntimeError("ENVIRONMENT_MISMATCH:primary and replay worker versions differ")
                                        if primary["artifact_sha256"] != replay["artifact_sha256"]:
                                            raise RuntimeError("NONDETERMINISTIC_REPLAY:worker artifact hashes differ")
                                        elapsed_both = round(primary["elapsed_seconds"] + replay["elapsed_seconds"], 3)
                                        if remote_cpu and elapsed_both > float(proposal["budget_seconds"]) + 0.01:
                                            raise RuntimeError("REMOTE_BUDGET_EXCEEDED:combined primary/replay compute limit")
                                    else:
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
                                    if lease_id is not None:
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
                                if portfolio is not None:
                                    final_verify["workers"] = [primary, replay]
                                    final_verify["combined_budget_seconds"] = proposal["budget_seconds"]
                                    if remote_cpu:
                                        final_verify["execution_backend"] = backend
                                if recovery:
                                    final_verify["remote_recovery_sha256"] = recovery
                                break
                            except Exception as exc:
                                err_msg = str(exc)
                                if backend == "kaggle" and isinstance(exc, OSError):
                                    raise RuntimeError("WAIT_RESOURCE:remote CPU evidence storage unavailable") from None
                                if backend == "kaggle" and isinstance(exc, (json.JSONDecodeError, KeyError)):
                                    raise RuntimeError("INTEGRITY_FAILURE:remote CPU evidence is malformed") from None
                                if err_msg.startswith(("STOPPED:", "INTEGRITY_FAILURE:", "WAIT_RESOURCE:", "ENVIRONMENT_MISMATCH:",
                                                       "UNKNOWN_OUTCOME:", "PAID_GATE_BLOCKED:", "WAIT_CREDENTIALS:", "REMOTE_")):
                                    raise
                                if recovery:
                                    raise RuntimeError("WAIT_RESOURCE:bounded NumPy worker recovery did not verify") from exc
                                if trusted_core:
                                    raise RuntimeError("WAIT_RESOURCE:pinned assay requires operator review") from exc
                                repair_err_info = _compact_executor_failure(source_code, exc, attempt_idx + 1)
                                failed_sources.add(repair_err_info["source_sha256"])
                                once_write_json(error_json_path, repair_err_info)
                                if attempt_idx >= 2:
                                    raise RuntimeError(f"EXECUTOR_REPAIR_EXHAUSTED:{err_msg}") from exc

                        assert final_result is not None and final_verify is not None
                        once_write_json(result_path, final_result)
                        once_write_json(verify_path, final_verify)

                    exec_result = load_json(result_path)
                    verify_receipt = load_json(verify_path)
                    _verify_completed_execution(cycle_dir, verify_receipt, exec_result, inp_sha)
                    if trusted_core:
                        witnesses = verify_receipt.get("workers", [])
                        if (len(witnesses) != 2 or not witnesses[0]["artifact_sha256"].get("core_causal_trace.json")
                                or witnesses[0]["artifact_sha256"] != witnesses[1]["artifact_sha256"]
                                or any(w["core_sha256"] != core_contract["core_sha256"]
                                       or w["source_sha256"] != core_contract["assay_sha256"] for w in witnesses)):
                            raise RuntimeError("INTEGRITY_FAILURE:Core causal execution witness missing or mismatched")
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
                                raw_interp = (interpretation_for(exec_result) if trusted_core
                                              else call_role(rdir, "critic", critic_prompt, ENVELOPE))
                                interp = validate_critic_output(raw_interp, result=exec_result, portfolio=portfolio is not None)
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
                        if portfolio is not None:
                            record.update({
                                "research_topic": proposal["research_topic"], "portfolio_reason": portfolio["reason"],
                                "hypothesis_origin": "HOST_DEVELOPMENT_PROTOCOL" if trusted_core else "CODEX_DIRECTOR",
                                "information_value": interp["information_value"],
                                "evidence_status": "VALID" if exec_result["controls_passed"] else "CONTROL_INVALID",
                            })
                            if core_source is not None:
                                record["core_component"] = {"name": "InquiryCore", "sha256": sha_file(core_source)}
                            if trusted_core:
                                record["core_intervention"] = {
                                    "schema": core_contract["schema"], "case": core_contract["case"],
                                    "trace_sha256": witnesses[0]["artifact_sha256"]["core_causal_trace.json"],
                                    "changed_roots": exec_result["treatment_metrics"]["changed_roots"],
                                }
                            if portfolio.get("allocation_track"):
                                record["allocation_track"] = portfolio["allocation_track"]
                                record["information_audit"] = assess_information(record, exec_result, memory["completed_cycles"])
                        record["codex_usage"] = _codex_usage_by_role(cycle_dir)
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
                    if not (cycle_dir / "COMPLETED.json").is_file():
                        once_write_json(cycle_dir / "COMPLETED.json", {
                            "cycle_id": cycle_id,
                            "hypothesis_id": record["hypothesis_id"],
                            "assessment": record["assessment"],
                            "memory_revision": memory["revision"],
                            "completed_at": record["completed_at"],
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
                    if reported_hold and previous_status.get("status") == cat and previous_status.get("reason") == msg:
                        return previous_status
                    append_error_log(lane, stage="CONTINUOUS_CPU", category=cat, error=msg, cycle_id=cycle_id)
                    if cat == "STOPPED":
                        return _write_lane_status(
                            paths, state, status_label="STOPPED", reason=msg,
                            latest_cycle_dir=cycle_dir, mirror_drive=mirror_drive,
                        )
                    if cat in {"WAIT_RESOURCE", "WAIT_CREDENTIALS", "UNKNOWN_OUTCOME", "REMOTE_UNKNOWN_OUTCOME"}:
                        return _write_lane_status(
                            paths, state, status_label=cat, reason=msg,
                            latest_cycle_dir=cycle_dir, mirror_drive=mirror_drive,
                        )
                    if cat in {"DIRECTOR_INVALID", "EXECUTOR_REPAIR_EXHAUSTED", "CRITIC_INVALID"}:
                        # Record technical failure in ledger, clear stuck cycle, and move to a fresh cycle (ContraMamba pattern!)
                        failure = {
                            "cycle_id": cycle_id, "category": cat, "error": msg[:1500],
                            "research_topic": portfolio["selected_topic"] if portfolio else LEGACY_TOPIC,
                            "assessment": "TECHNICAL_INVALID", "information_value": "low",
                            "completed_at": utc_now_iso(),
                        }
                        if portfolio and portfolio.get("allocation_track"):
                            failure["allocation_track"] = portfolio["allocation_track"]
                        failure_path = cycle_dir / "TECHNICAL_FAILURE.json"
                        if not failure_path.is_file():
                            once_write_json(failure_path, failure)
                        if not any(e.get("cycle_id") == cycle_id for e in ledger.records("TECHNICAL_FAILURE")):
                            ledger.add("TECHNICAL_FAILURE", load_json(failure_path))
                        ledger.export_jsonl(reg_dir / "events_snapshot.jsonl")
                        state["current_cycle"] = None
                        state["consecutive_technical_failures"] = state.get("consecutive_technical_failures", 0) + 1
                        atomic_write_json(state_path, state)
                        if state["consecutive_technical_failures"] >= 3:
                            preserve()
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
