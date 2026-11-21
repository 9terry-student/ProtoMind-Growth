"""Narrow, fail-closed Codex CLI role courier bounded by a Windows Job Object.

Only used as an isolated JSON data courier between Planner's /input and /state.
All tools, shells, MCP servers, plugins, hooks, apps, skills, and web search are disabled.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import time

from .runtime_pins import (
    assert_disjoint_from_official,
    assert_no_reparse_ancestors,
    assert_regular_single_link,
    atomic_write_bytes,
    atomic_write_json,
    pin_readonly_file,
    resolve_codex_executable,
    sha256_bytes,
    verify_codex_pin,
)
from .usage_gate import UsageLedger, UsageLimits
from .windows_job import JobLimits, finish_bounded_job, start_bounded_job

# Exact schema constants matching planner_ops/runtime/planner.py
PLANNER_KINDS = ("CONFIRMATORY_DRAFT", "EXISTING_RESULT_ANALYSIS", "PLAN_ONLY")
PLANNER_SCORES = ("information_gain", "verification", "novelty", "cost")
PLANNER_PLAN_FIELDS = (
    "question",
    "expected_effect",
    "competing_explanation",
    "falsification",
    "controls",
    "independent_variable",
    "outcome_metrics",
    "sample_unit",
    "leakage_guard",
    "stop_condition",
    "negative_learning",
)
PLANNER_REVIEW_DECISIONS = (
    "DESIGN_ONLY",
    "DUPLICATE",
    "INVALID_DESIGN",
    "SUPPORTED_ANALYSIS",
    "WRONG_INFERENCE",
)

MAX_PROMPT_BYTES = 100_000
MAX_STREAM_BYTES = 512_000
ALLOWED_ENV_KEYS = frozenset({
    "systemroot",
    "windir",
    "systemdrive",
    "userprofile",
    "localappdata",
    "appdata",
    "path",
    "pathext",
    "programfiles",
    "programfiles(x86)",
    "programdata",
    "temp",
    "tmp",
    "comspec",
    "username",
    "userdomain",
    "os",
    "homepath",
    "homedrive",
    "number_of_processors",
})

DISABLED_CODEX_FEATURES = (
    "shell_tool",
    "unified_exec",
    "apps",
    "hooks",
    "plugins",
    "multi_agent_v2",
    "skill_search",
    "skill_mcp_dependency_install",
    "request_permissions_tool",
    "shell_snapshot",
)

QUOTA_ERROR_MARKERS = (
    "usage limit",
    "usage_limit",
    "rate_limit",
    "rate limit",
    "quota",
    "429",
    "too many requests",
)


@dataclass(frozen=True)
class CourierConfig:
    records_dir: Path
    stop_paths: tuple[Path, ...]
    codex_path: Path | None = None
    expected_codex_sha256: str | None = None
    job_limits: JobLimits = JobLimits(
        cpu_seconds=35.0,
        wall_seconds=130.0,
        memory_bytes=768 * 1024 * 1024,
        active_process_limit=16,
        max_stream_bytes=MAX_STREAM_BYTES,
    )
    reasoning_effort: str = "low"


def _strict_object(fields: dict) -> dict:
    return {
        "type": "object",
        "properties": fields,
        "additionalProperties": False,
        "required": list(fields),
    }


def role_output_schema(role: str) -> dict:
    string = {"type": "string"}
    if role == "reviewer":
        return _strict_object({
            "decision": {"type": "string", "enum": list(PLANNER_REVIEW_DECISIONS)},
            "findings": string,
            "next_question": string,
            "blocking_issues": {"type": "array", "items": string},
        })
    if role == "director":
        candidate = _strict_object({
            "kind": {"type": "string", "enum": list(PLANNER_KINDS)},
            "plan": _strict_object(dict.fromkeys(PLANNER_PLAN_FIELDS, string)),
            "refs": {"type": "array", "items": string},
            "scores": _strict_object(dict.fromkeys(PLANNER_SCORES, {"type": "integer"})),
            "novelty_basis": string,
            "analysis": {
                "anyOf": [
                    _strict_object(dict.fromkeys(("observation", "inference", "limitation"), string)),
                    {"type": "null"},
                ]
            },
        })
        return _strict_object({
            "candidates": {"type": "array", "items": candidate},
            "no_new_information": {"type": ["string", "null"]},
        })
    raise ValueError(f"unsupported role: {role}")


def build_codex_command(
    codex_exe: Path,
    sandbox_dir: Path,
    schema_path: Path,
    *,
    reasoning_effort: str = "low",
) -> list[str]:
    disabled = [arg for feat in DISABLED_CODEX_FEATURES for arg in ("--disable", feat)]
    return [
        str(codex_exe),
        "-a", "never",
        *disabled,
        "-c", 'web_search="disabled"',
        "-c", f'model_reasoning_effort="{reasoning_effort}"',
        "-c", "check_for_update_on_startup=false",
        "-c", "features.skip_host_skill_discovery=true",
        "-c", "suppress_unstable_features_warning=true",
        "exec",
        "--ignore-user-config",
        "--ignore-rules",
        "--skip-git-repo-check",
        "--ephemeral",
        "--cd", str(sandbox_dir),
        "--sandbox", "read-only",
        "--json",
        "--output-schema", str(schema_path),
        "-",
    ]


def sanitized_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k.lower() in ALLOWED_ENV_KEYS}


def _any_stop(stop_paths: tuple[Path, ...]) -> bool:
    return any(p.exists() or p.is_symlink() for p in stop_paths)


def _archive_quota_attempt(run_dir: Path, task_id: str) -> Path:
    quota_archive_dir = run_dir.parent / "_provider_quota_attempts"
    quota_archive_dir.mkdir(parents=True, exist_ok=True)
    archived_dst = quota_archive_dir / f"{task_id}-{int(time.time() * 1000)}"
    run_dir.replace(archived_dst)
    return archived_dst


def _detect_provider_quota_message(
    events_path: Path, stderr_path: Path, *, max_stream_bytes: int = MAX_STREAM_BYTES,
) -> str | None:
    """Inspect raw events.jsonl / stderr.log for provider-side quota/rate-limit errors."""
    for p in (events_path, stderr_path):
        if p.is_file() and p.stat().st_size <= max_stream_bytes:
            text = p.read_bytes().decode("utf-8", errors="replace")
            lower = text.lower()
            if any(marker in lower for marker in QUOTA_ERROR_MARKERS):
                for line in text.splitlines():
                    if any(marker in line.lower() for marker in QUOTA_ERROR_MARKERS):
                        return line[:300]
                return text[:300]
    return None


def parse_completed_codex_events(events_path: Path, *, max_stream_bytes: int = MAX_STREAM_BYTES) -> tuple[str, dict, dict]:
    raw = assert_regular_single_link(events_path, max_bytes=max_stream_bytes)
    lines = [ln for ln in raw.splitlines() if ln.strip()]
    try:
        events = [json.loads(ln.decode("utf-8")) for ln in lines]
    except (UnicodeDecodeError, ValueError) as exc:
        raise RuntimeError(f"MALFORMED_CODEX_EVENTS: {exc}") from exc

    threads: list[str] = []
    turns: list[dict] = []
    messages: list[str] = []

    for ev in events:
        if not isinstance(ev, dict):
            raise RuntimeError("MALFORMED_CODEX_EVENTS: non-object JSONL event")
        etype = str(ev.get("type", ""))
        if etype == "thread.started":
            tid = ev.get("thread_id")
            if isinstance(tid, str) and tid:
                threads.append(tid)
        elif etype == "turn.completed":
            usage = ev.get("usage")
            if isinstance(usage, dict):
                turns.append(usage)
        elif etype in {"error", "turn.failed"}:
            msg = json.dumps(ev, ensure_ascii=False)
            lower = msg.lower()
            if any(tok in lower for tok in QUOTA_ERROR_MARKERS):
                raise RuntimeError(f"PROVIDER_QUOTA_WAIT: {msg[:300]}")
            raise RuntimeError(f"CODEX_TURN_FAILED: {msg[:300]}")
        elif etype.startswith("item."):
            item = ev.get("item")
            if not isinstance(item, dict):
                raise RuntimeError("MALFORMED_CODEX_EVENTS: missing item object")
            itype = item.get("type")
            if itype == "error" and str(item.get("message", "")).startswith(
                "Under-development features enabled: skip_host_skill_discovery."
            ):
                continue
            if itype not in {"reasoning", "agent_message"}:
                raise RuntimeError(f"FORBIDDEN_CODEX_ITEM: unexpected tool/item type {itype!r}")
            if itype == "agent_message" and etype == "item.completed":
                text = item.get("text")
                if not isinstance(text, str):
                    raise RuntimeError("MALFORMED_CODEX_EVENTS: agent_message missing text")
                messages.append(text)

    if len(threads) != 1 or len(turns) != 1 or len(messages) != 1:
        raise RuntimeError(
            f"INCOMPLETE_CODEX_RESPONSE: threads={len(threads)} turns={len(turns)} messages={len(messages)}"
        )
    try:
        parsed_answer = json.loads(messages[0])
    except ValueError as exc:
        raise RuntimeError(f"MALFORMED_CODEX_ANSWER_JSON: {exc}") from exc
    return threads[0], turns[0], parsed_answer


def _accept_and_seal_record(
    *,
    run_dir: Path,
    task: dict,
    job_receipt: dict,
    stop_paths: tuple[Path, ...],
    usage_limits: UsageLimits,
    usage_ledger: UsageLedger,
    record_usage: bool,
    day_utc: str | None = None,
    max_stream_bytes: int = MAX_STREAM_BYTES,
) -> tuple[dict, dict]:
    if _any_stop(stop_paths):
        raise RuntimeError("STOPPED: stop marker detected before accepting role response")

    events_path = run_dir / "events.jsonl"
    stderr_path = run_dir / "stderr.log"
    prompt_path = run_dir / "prompt.json"
    job_path = run_dir / "job.json"

    if (
        job_receipt.get("reason") not in {"COMPLETED", "DESCENDANTS_AFTER_PARENT_EXIT"}
        or job_receipt.get("returncode") != 0
        or job_receipt.get("active_processes") != 0
    ):
        quota_msg = None
        if job_receipt.get("active_processes") == 0 and job_receipt.get("reason") not in {
            "STOPPED", "WALL_LIMIT", "CPU_LIMIT", "MEMORY_LIMIT", "STREAM_LIMIT", "CONTROLLER_EXIT",
        }:
            quota_msg = _detect_provider_quota_message(
                events_path, stderr_path, max_stream_bytes=max_stream_bytes,
            )
        if quota_msg is not None:
            if record_usage:
                usage_ledger.record_call(
                    task_id=task["id"],
                    role=task["role"],
                    status="PROVIDER_QUOTA_WAIT",
                    usage={},
                    job_receipt=job_receipt,
                    day_utc=day_utc,
                )
            _archive_quota_attempt(run_dir, task["id"])
            raise RuntimeError(f"PROVIDER_QUOTA_WAIT: {quota_msg}")

        if record_usage:
            usage_ledger.record_call(
                task_id=task["id"],
                role=task["role"],
                status=f"FAILED:{job_receipt.get('reason')}",
                usage={},
                job_receipt=job_receipt,
                day_utc=day_utc,
            )
        raise RuntimeError(f"ROLE_JOB_FAILED: {job_receipt}")

    if max(events_path.stat().st_size, stderr_path.stat().st_size) > max_stream_bytes:
        raise RuntimeError("STREAM_LIMIT: role output stream exceeded byte limit")

    try:
        thread_id, usage, answer_obj = parse_completed_codex_events(
            events_path, max_stream_bytes=max_stream_bytes,
        )
    except (RuntimeError, ValueError, KeyError) as exc:
        msg = str(exc)
        is_quota = msg.startswith("PROVIDER_QUOTA_WAIT:")
        if record_usage:
            usage_ledger.record_call(
                task_id=task["id"],
                role=task["role"],
                status="PROVIDER_QUOTA_WAIT" if is_quota else f"ERROR:{msg.split(':', 1)[0]}",
                usage={},
                job_receipt=job_receipt,
                day_utc=day_utc,
            )
        if is_quota:
            # Also archive rc==0 provider quota rejections so future wakes never wedge permanently.
            _archive_quota_attempt(run_dir, task["id"])
        raise

    if record_usage:
        usage_ledger.record_call(
            task_id=task["id"],
            role=task["role"],
            status="COMPLETED",
            usage=usage,
            job_receipt=job_receipt,
            day_utc=day_utc,
        )

    usage_ledger.check_observed_call_tokens(usage, usage_limits)

    if _any_stop(stop_paths):
        raise RuntimeError("STOPPED: stop marker detected before sealing role answer")

    response = {
        "task_id": task["id"],
        "request_sha256": task["request_sha256"],
        "answer": answer_obj,
    }
    answer_path = run_dir / "answer.json"
    atomic_write_json(answer_path, response, indent=2)

    observation = {
        "task_id": task["id"],
        "role": task["role"],
        "thread_id": thread_id,
        "request_sha256": task["request_sha256"],
        "usage": usage,
        "job_reason": job_receipt["reason"],
        "prompt_sha256": sha256_bytes(assert_regular_single_link(prompt_path, max_bytes=MAX_PROMPT_BYTES)),
        "events_sha256": sha256_bytes(assert_regular_single_link(events_path, max_bytes=max_stream_bytes)),
        "job_sha256": sha256_bytes(assert_regular_single_link(job_path, max_bytes=128_000)),
        "answer_sha256": sha256_bytes(assert_regular_single_link(answer_path, max_bytes=128_000)),
    }
    atomic_write_json(run_dir / "observation.json", observation, indent=2)
    return response, observation


def execute_codex_role(
    request: dict,
    *,
    config: CourierConfig,
    usage_ledger: UsageLedger,
    usage_limits: UsageLimits,
    day_utc: str | None = None,
) -> tuple[dict, dict, bool]:
    """Execute or replay a single bounded Codex role call.

    Returns (response_payload, observation_dict, invoked_new_call).
    """
    assert_disjoint_from_official(config.records_dir)
    config.records_dir.mkdir(parents=True, exist_ok=True)
    assert_no_reparse_ancestors(config.records_dir)

    max_stream = config.job_limits.max_stream_bytes or MAX_STREAM_BYTES
    task = request["task"]
    prompt_bytes = request["prompt"].encode("utf-8")
    if len(prompt_bytes) > MAX_PROMPT_BYTES:
        raise RuntimeError(f"PROMPT_TOO_LARGE: {len(prompt_bytes)} > {MAX_PROMPT_BYTES}")

    run_dir = config.records_dir / task["id"]
    answer_path = run_dir / "answer.json"
    obs_path = run_dir / "observation.json"

    # Case 1: Fully sealed answer (BOTH answer.json and observation.json exist) -> verify all 4 hashes + events consistency!
    if (answer_path.exists() or answer_path.is_symlink()) and (obs_path.exists() or obs_path.is_symlink()):
        if _any_stop(config.stop_paths):
            raise RuntimeError("STOPPED: stop marker active during answer replay")
        answer_raw = assert_regular_single_link(answer_path, max_bytes=128_000)
        obs_raw = assert_regular_single_link(obs_path, max_bytes=128_000)
        prompt_raw = assert_regular_single_link(run_dir / "prompt.json", max_bytes=MAX_PROMPT_BYTES)
        events_raw = assert_regular_single_link(run_dir / "events.jsonl", max_bytes=max_stream)
        job_raw = assert_regular_single_link(run_dir / "job.json", max_bytes=128_000)

        recorded = json.loads(answer_raw.decode("utf-8"))
        obs = json.loads(obs_raw.decode("utf-8"))
        if (
            recorded.get("task_id") != task["id"]
            or recorded.get("request_sha256") != task["request_sha256"]
            or prompt_raw != prompt_bytes
            or obs.get("prompt_sha256") != sha256_bytes(prompt_raw)
            or obs.get("events_sha256") != sha256_bytes(events_raw)
            or obs.get("job_sha256") != sha256_bytes(job_raw)
            or obs.get("answer_sha256") != sha256_bytes(answer_raw)
        ):
            raise RuntimeError("TAMPER_DETECTED: cached role record hash mismatch")
        # Also verify cached answer.json matches the authentic agent_message inside events.jsonl
        _tid, _usage, parsed_from_events = parse_completed_codex_events(
            run_dir / "events.jsonl", max_stream_bytes=max_stream,
        )
        if recorded.get("answer") != parsed_from_events:
            raise RuntimeError("TAMPER_DETECTED: cached answer.json diverges from events.jsonl")
        return recorded, obs, False

    # Case 2: Prior attempt dir exists without a full seal (e.g. torn seal or crashed attempt) -> never blind auto-retry!
    if run_dir.exists() or run_dir.is_symlink():
        assert_no_reparse_ancestors(run_dir)
        job_path = run_dir / "job.json"
        prompt_path = run_dir / "prompt.json"
        if not job_path.is_file() or not prompt_path.is_file():
            raise RuntimeError("INCOMPLETE_ROLE_ATTEMPT: prior attempt crashed without job receipt; manual reconciliation required")
        if assert_regular_single_link(prompt_path, max_bytes=MAX_PROMPT_BYTES) != prompt_bytes:
            raise RuntimeError("TAMPER_DETECTED: prior attempt prompt.json differs from current request")
        prior_job = json.loads(assert_regular_single_link(job_path, max_bytes=128_000).decode("utf-8"))
        response, obs = _accept_and_seal_record(
            run_dir=run_dir,
            task=task,
            job_receipt=prior_job,
            stop_paths=config.stop_paths,
            usage_limits=usage_limits,
            usage_ledger=usage_ledger,
            record_usage=False,
            day_utc=day_utc,
            max_stream_bytes=max_stream,
        )
        return response, obs, False

    # Case 3: Fresh dispatch — check STOP & pin codex.exe BEFORE creating run_dir or launching Job!
    if _any_stop(config.stop_paths):
        raise RuntimeError("STOPPED: stop marker active before Codex dispatch")

    codex_exe = resolve_codex_executable(config.codex_path)
    verify_codex_pin(codex_exe, config.expected_codex_sha256)

    with pin_readonly_file(codex_exe):
        # Re-verify hash while pinned read-only to close TOCTOU window completely.
        verify_codex_pin(codex_exe, config.expected_codex_sha256)
        if _any_stop(config.stop_paths):
            raise RuntimeError("STOPPED: stop marker appeared before creating role workspace")

        run_dir.mkdir(exist_ok=False)
        sandbox_dir = run_dir / "empty"
        sandbox_dir.mkdir(exist_ok=False)
        prompt_path = run_dir / "prompt.json"
        schema_path = run_dir / "schema.json"
        events_path = run_dir / "events.jsonl"
        stderr_path = run_dir / "stderr.log"

        atomic_write_bytes(prompt_path, prompt_bytes)
        atomic_write_json(schema_path, role_output_schema(task["role"]), indent=2)
        cmd = build_codex_command(
            codex_exe, sandbox_dir, schema_path, reasoning_effort=config.reasoning_effort,
        )

        launched = False
        try:
            with prompt_path.open("rb") as stdin_f, events_path.open("wb") as stdout_f, stderr_path.open("wb") as stderr_f:
                if _any_stop(config.stop_paths):
                    raise RuntimeError("STOPPED: stop marker appeared immediately before Job start")
                deadline = time.monotonic() + config.job_limits.wall_seconds
                supervisor = start_bounded_job(
                    cmd,
                    sandbox_dir,
                    config.job_limits,
                    config.stop_paths,
                    env=sanitized_env(),
                    streams=(stdin_f, stdout_f, stderr_f),
                    stream_paths=(events_path, stderr_path),
                )
                launched = True
                try:
                    while supervisor.poll() is None:
                        if max(events_path.stat().st_size, stderr_path.stat().st_size) > max_stream:
                            break
                        if time.monotonic() >= deadline + 3.0:
                            break
                        time.sleep(0.05)
                    remaining_wait = max(5.0, deadline - time.monotonic() + 5.0)
                    job_receipt = finish_bounded_job(supervisor, timeout=remaining_wait)
                finally:
                    if supervisor.poll() is None:
                        supervisor.kill()
                        supervisor.wait(timeout=2)
        except RuntimeError as exc:
            # Clean up unused pre-launch run_dir if STOP fired BEFORE any worker process launched
            # so removing STOP later does not wedge with INCOMPLETE_ROLE_ATTEMPT.
            if not launched and str(exc).startswith("STOPPED:"):
                shutil.rmtree(run_dir, ignore_errors=True)
            raise

    # If supervisor aborted BEFORE CreateProcessW (pid is None, processes == 0) due to pre-launch STOP:
    if job_receipt.get("reason") == "STOPPED" and job_receipt.get("pid") is None and job_receipt.get("processes", 0) == 0:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise RuntimeError("STOPPED: stop marker aborted worker prior to process creation")

    atomic_write_json(run_dir / "job.json", job_receipt, indent=2)
    response, obs = _accept_and_seal_record(
        run_dir=run_dir,
        task=task,
        job_receipt=job_receipt,
        stop_paths=config.stop_paths,
        usage_limits=usage_limits,
        usage_ledger=usage_ledger,
        record_usage=True,
        day_utc=day_utc,
        max_stream_bytes=max_stream,
    )
    return response, obs, True
