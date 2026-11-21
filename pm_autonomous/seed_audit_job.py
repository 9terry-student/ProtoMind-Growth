
"""Isolated validation and review of the prospective seed audit contract."""

from copy import deepcopy
from pathlib import Path
import inspect
import json
import shutil
import subprocess
import time

from .core import canonical, digest, load_json, once_write_json, sha_file, utc_now_iso
from .seed_audit import protocol_receipt

TASK_EVENT = "PROGRAM_SEED_AUDIT_QUEUED"
REVIEW_EVENT = "PROGRAM_SEED_AUDIT_REVIEWED"
REVIEW_SCHEMA = {
    "required": ["audit_sha256", "verdict", "findings"],
    "enums": {"verdict": ["APPROVED", "REJECTED"]},
}


def validation(replay: dict, receipt: dict) -> dict:
    """Run the independent Node implementation on fixed, public synthetic inputs only."""
    from .partition_executor import execute
    from .partition_reviewer import reproduce
    from .seed_protocol import replay_values

    node = shutil.which("node")
    if not node:
        raise RuntimeError("WAIT_RESOURCE:Node is required for the independent seed replay")
    script = Path(__file__).resolve().parents[1] / "tools/verify_seed_replay.mjs"

    def run(mode, payload):
        result = subprocess.run([node, str(script), mode], input=canonical(payload),
                                capture_output=True, encoding="utf-8", timeout=30, check=True)
        return json.loads(result.stdout)

    vectors = receipt["reproduction"]["vectors"]
    if run("vectors", vectors) != vectors:
        raise RuntimeError("INTEGRITY_FAILURE:independent SHA-256 test vector mismatch")
    if any(replay_values(int(row["seed_decimal"]), {row["label"]: row["modulus"]})[row["label"]] != row["value"]
           for row in vectors):
        raise RuntimeError("INTEGRITY_FAILURE:Python SHA-256 test vector mismatch")
    seeds = [10**12 + index for index in range(64)] + [2**63 - 1]
    rows = run("pairs", {"seeds": list(map(str, seeds)), "replay": replay})
    if len(rows) != len(seeds):
        raise RuntimeError("INTEGRITY_FAILURE:independent replay row count mismatch")
    reversed_replay = {**replay, "draws": dict(reversed(list(replay["draws"].items())))}
    for seed, row in zip(seeds, rows, strict=True):
        if row.pop("seed_decimal") != str(seed):
            raise RuntimeError("INTEGRITY_FAILURE:independent replay order mismatch")
        expected = {**row, "seed": seed}
        if execute(replay, seed) != expected or reproduce(reversed_replay, seed) != expected:
            raise RuntimeError("INTEGRITY_FAILURE:independent paired world replay mismatch")
    return {"schema": "pm_seed_synthetic_reproduction_v1", "vectors_verified": len(vectors),
            "synthetic_pairs_verified": len(rows), "replay_sha256": digest(replay),
            "rows_sha256": digest(rows), "runtimes": ["Node.js", "CPython"],
            "implementation_notes": "Node folds bytes and ranks bucket sizes directly; Python roles "
                                    "independently use prediction tables and intervals."}


def task_document(hold: dict, replay: dict) -> dict:
    source = {
        "schema": "pm_seed_independence_development_v1",
        "source_cycle_id": hold["held_cycle_id"],
        "source_hold_sha256": digest(hold),
        "source_failure_hash": hold["predecessor_ledger_hash"],
        "scope": "ISOLATED_ENGINEERING_ONLY",
        "execution_authorized": False,
        "receipt": protocol_receipt(),
        "synthetic_replay_fixture": replay,
    }
    # One audit per verified rejection. A source change invalidates the existing evidence.
    return {**source, "task_id": "dev-" + digest([source["source_cycle_id"], source["source_hold_sha256"]])[:24]}


def job_dir(root: Path, task: dict) -> Path:
    development = root / "program/development"
    point = development / task["task_id"]
    if development.is_symlink() or point.is_symlink() or point.resolve().parent != development.resolve():
        raise RuntimeError("INTEGRITY_FAILURE:seed audit workspace escapes development scope")
    return point


def _prompt(task: dict, checked: dict) -> tuple[str, str]:
    from .blind_env import generate_disjoint_dev_seeds
    from .codex_orchestrator import CLI_CONFIG, ENVELOPE, read_turn, role_dispatch_prompt
    from .engine import AntigravityResearchEngine
    from .partition_runtime import preflight
    from .seed_audit import freeze_population, inference_bounds
    from .seed_protocol import replay_values, validate_development_protocol

    packet = {
        "receipt": deepcopy(task["receipt"]),
        "synthetic_reproduction": checked,
        "tool_restrictions": CLI_CONFIG,
        "audited_source_excerpts": {
            fn.__name__: inspect.getsource(fn) for fn in (
                generate_disjoint_dev_seeds, freeze_population, replay_values, inference_bounds, preflight,
                validate_development_protocol, AntigravityResearchEngine._build_research_port_and_input, read_turn,
            )
        },
    }
    audit_sha = digest(packet)
    request = {
        "prompt": (
            "Independently review the prospective seed protocol as an isolated engineering task. "
            "The prior rejection remains final. Evaluate uniform sampling and order, exclusion and recovery, "
            "no outcome-dependent replacements, separation of review from seeds and Executor outputs, ASCII "
            "encoding, world replay, and the finite-population calibration proof. Separate the modeled fixture "
            "planning probability from finite-population power. Identify any unresolved material concern. "
            "Approve only the bounded prospective protocol if justified. Approval is solely of this engineering "
            "contract and can never authorize a formal experiment. A different proposal requires a fresh independent review. "
            "Return only audit_sha256 (exact value below), verdict, and concrete findings (1–2000 characters)."
            "\nAuditSHA256=" + audit_sha + "\nAuditPacket=" + canonical(packet)
        ),
    }
    return role_dispatch_prompt("reviewer", request, REVIEW_SCHEMA, ENVELOPE), audit_sha


def _binding(task, checked):
    prompt, audit_sha = _prompt(task, checked)
    return prompt, {"task_id": task["task_id"], "task_sha256": digest(task),
                    "audit_sha256": audit_sha, "prompt_digest": digest(prompt)}


def _attempts(point: Path) -> list[Path]:
    paths = sorted(point.glob("attempt-*"), key=lambda p: int(p.name[8:]))
    if any(p.name != f"attempt-{i:02d}" or p.is_symlink() for i, p in enumerate(paths, 1)):
        raise RuntimeError("INTEGRITY_FAILURE:seed audit attempt sequence drift")
    return paths


def _dispatch_evidence(attempt, binding, prompt, *, require_exit=True):
    from .codex_orchestrator import ENVELOPE, _read_attempt
    dispatch = load_json(attempt / "DISPATCH.json")
    quota = dispatch["quota"]
    credits = quota.get("credits", {})
    if (dispatch["binding"] != binding or load_json(attempt / "transport_schema.json") != ENVELOPE
            or (attempt / "prompt.txt").read_bytes() != prompt.encode("utf-8")
            or quota.get("source") != "codex_app_server:account/rateLimits/read"
            or quota.get("spend_control_reached") is not False or credits.get("hasCredits") is not False
            or credits.get("unlimited") is not False or str(credits.get("balance")) not in {"0", "0.0", "0.00"}):
        raise RuntimeError("INTEGRITY_FAILURE:seed audit dispatch or spending gate drift")
    if not (attempt / "PROCESS_EXIT.json").is_file():
        if not require_exit:
            return None
        raise RuntimeError("UNKNOWN_OUTCOME:seed audit dispatch has no recorded process exit")
    return _read_attempt(attempt)


def completed_review(root: Path, task: dict, excluded_threads: set) -> dict | None:
    from .codex_orchestrator import ENVELOPE, _decode_response, _wait_from_disk

    point = job_dir(root, task)
    checked_path = point / "VALIDATION.json"
    review_path = point / "REVIEW.json"
    attempts = _attempts(point)
    if not checked_path.is_file():
        if attempts or review_path.exists():
            raise RuntimeError("INTEGRITY_FAILURE:seed audit validation receipt missing")
        return None
    checked = load_json(checked_path)
    prompt, binding = _binding(task, checked)
    for attempt in attempts[:-1]:
        turn = _dispatch_evidence(attempt, binding, prompt)
        if turn[3] != "CODEX_QUOTA":
            raise RuntimeError("UNKNOWN_OUTCOME:seed audit retry lacks a terminal quota rejection")
    if len(attempts) > 1:
        # Every attempt after a dispatch is authorized only by a provider-bound reset.
        for attempt in attempts[1:]:
            _wait_from_disk(attempt / "QUOTA_WAIT.json", binding, require_receipt=True, require_rejection=True)
    if not attempts or not (attempts[-1] / "DISPATCH.json").is_file():
        if review_path.exists():
            raise RuntimeError("INTEGRITY_FAILURE:seed audit review has no dispatch")
        return None
    attempt = attempts[-1]
    thread, answer, usage, category = _dispatch_evidence(attempt, binding, prompt)
    if category == "CODEX_QUOTA" and not review_path.exists():
        return None
    if category != "COMPLETED":
        raise RuntimeError(f"{category}:isolated seed audit retained its terminal evidence")
    payload = _decode_response(answer, ENVELOPE)
    if (not isinstance(payload, dict) or set(payload) != set(REVIEW_SCHEMA["required"])
            or payload["audit_sha256"] != binding["audit_sha256"]
            or payload["verdict"] not in REVIEW_SCHEMA["enums"]["verdict"]
            or type(payload["findings"]) is not str or not 0 < len(payload["findings"].strip()) <= 2000
            or thread in excluded_threads
            or thread in {_dispatch_evidence(prior, binding, prompt)[0] for prior in attempts[:-1]}):
        raise RuntimeError("INTEGRITY_FAILURE:invalid or reused isolated seed audit response")
    outcome = {
        "schema": "pm_seed_independence_review_v1", **binding, "thread_id": thread,
        "validation_sha256": sha_file(checked_path), "dispatch_sha256": sha_file(attempt / "DISPATCH.json"),
        "events_sha256": sha_file(attempt / "events.jsonl"), "exit_sha256": sha_file(attempt / "PROCESS_EXIT.json"),
        "response_sha256": digest(payload), "response": payload, "usage": usage, "execution_authorized": False,
    }
    if review_path.exists() and load_json(review_path) != outcome:
        raise RuntimeError("INTEGRITY_FAILURE:seed audit review receipt drift")
    return outcome


def service_review(root: Path, task: dict, excluded_threads: set, cli: str) -> None:
    from .codex_orchestrator import (
        ENVELOPE, CodexQuotaExhausted, _save_quota_wait, _wait_after_rejected_turn, _wait_from_disk,
        launch_turn, observe_quota,
    )

    point = job_dir(root, task)
    stop = root / "state/STOP_REQUEST.json"
    if stop.exists():
        raise RuntimeError("STOPPED:stop requested before isolated seed audit")
    checked_path = point / "VALIDATION.json"
    # Recompute on resume before dispatch. The validator never consumes issued seed data.
    checked = validation(task["synthetic_replay_fixture"], task["receipt"])
    once_write_json(checked_path, checked)

    outcome = completed_review(root, task, excluded_threads)
    if outcome is None:
        prompt, binding = _binding(task, checked)
        attempts = _attempts(point)
        attempt = attempts[-1] if attempts else point / "attempt-01"
        if (attempt / "DISPATCH.json").is_file():
            # completed_review already required a verified terminal quota rejection.
            _wait_after_rejected_turn(cli, attempt, binding, stop=stop)
        sandbox = attempt / "sandbox"
        sandbox.mkdir(parents=True, exist_ok=True)
        if any(sandbox.iterdir()):
            raise RuntimeError("INTEGRITY_FAILURE:seed audit sandbox must be empty")
        wait = attempt / "QUOTA_WAIT.json"
        if wait.is_file():
            pending = _wait_from_disk(wait, binding, require_receipt=True)
            if time.time() < pending.plan["not_before_unix"]:
                raise pending
        try:
            quota = observe_quota(cli, sandbox, stop)
        except CodexQuotaExhausted as exc:
            _save_quota_wait(wait, binding, exc)
            raise
        if stop.exists():
            raise RuntimeError("STOPPED:stop requested after seed audit spending check")
        once_write_json(attempt / "transport_schema.json", ENVELOPE)
        (attempt / "prompt.txt").write_bytes(prompt.encode("utf-8"))
        once_write_json(attempt / "DISPATCH.json", {
            "binding": binding, "quota": quota, "cli_sha256": sha_file(cli), "created_at": utc_now_iso(),
        })
        launch_turn(cli, attempt, 600, stop)
        outcome = completed_review(root, task, excluded_threads)
        if outcome is None:
            _wait_after_rejected_turn(cli, attempt, binding, stop=stop)
    once_write_json(point / "REVIEW.json", outcome)
