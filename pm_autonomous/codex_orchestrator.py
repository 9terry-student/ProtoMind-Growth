"""Drive pending research slots with source-only, subscription-backed Codex CLI turns."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from threading import Timer
import time
from typing import Any
from uuid import UUID

from .adapters import get_platform_adapter
from .core import (
    PROPOSAL_BOOLEAN_FLAGS, PROPOSAL_REQUIRED_TEXT_FIELDS, AuthorityGate, Ledger, ResearchMemoryManager,
    RuntimePaths, atomic_write_json, check_scientific_hold, digest, load_json, once_write_json, sha_file, utc_now_iso,
)
from .drive_sync import backup_research_boundary
from .quota import classify_codex_admission, classify_provider_error, extract_codex_bucket, reset_plan
from .roles import CodexSlotBackend
from .slots import RoleSlotLedger, validate_slot_response
from .supervisor import default_runtime_paths, main as supervisor
from .succession import FILE as SUCCESSION_FILE, require_continuous_authority, verify_successor


# The slot contracts allow role-specific nested and optional values. Transport the
# existing JSON object as text in a strict CLI schema and validate it locally.
ENVELOPE = {
    "type": "object",
    "properties": {"response_json": {"type": "string"}},
    "required": ["response_json"],
    "additionalProperties": False,
}
CLI_CONFIG = (
    "-c", 'forced_login_method="chatgpt"',
    "-c", 'model_provider="openai"',
    "-c", 'chatgpt_base_url="https://chatgpt.com/backend-api/"',
    "-c", 'approval_policy="never"',
    "-c", 'web_search="disabled"',
    "-c", "mcp_servers={}",
    "--disable", "plugins",
    "--disable", "apps",
    "--disable", "hooks",
    "--disable", "shell_tool",
    "--disable", "multi_agent",
    "--disable", "multi_agent_v2",
)
RETRYABLE = {"CODEX_QUOTA", "TRANSIENT_FAILURE", "ORDINARY_USAGE_DENIED"}
DIRECTOR_REJECTION = "DIRECTOR_RESPONSE_REJECTED"
DIRECTOR_CORRECTABLE = (
    "WAIT_AUTHORITY:p18_", "WAIT_AUTHORITY:operation:", "WAIT_AUTHORITY:incomplete proposal",
    "WAIT_AUTHORITY:non_bool_", "WAIT_AUTHORITY:gradient_ownership_",
    "INTEGRITY_FAILURE:director missing required fields",
    "INTEGRITY_FAILURE:director expected ", "INTEGRITY_FAILURE:director output schema ",
)


class CodexQuotaExhausted(RuntimeError):
    def __init__(self, plan: dict[str, Any], receipt: dict[str, Any] | None = None) -> None:
        super().__init__(f"CODEX_QUOTA:EXHAUSTED until {plan['reset_at_utc']}")
        self.plan = plan
        self.receipt = receipt


def cli_environment() -> dict[str, str]:
    # Do not inherit API keys, custom endpoints, proxy credentials or app tools.
    names = {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "USERPROFILE",
             "LOCALAPPDATA", "APPDATA", "HOME", "CODEX_HOME", "COMSPEC"}
    return {key: value for key, value in os.environ.items() if key.upper() in names}


def observe_quota(cli: str, cwd: Path) -> dict[str, Any]:
    """Check ChatGPT account and included capacity before each new dispatch."""
    proc = subprocess.Popen(
        [cli, "app-server", *CLI_CONFIG], cwd=cwd, env=cli_environment(),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, encoding="utf-8",
    )
    timer = Timer(20, proc.kill)
    timer.start()
    try:
        assert proc.stdin is not None and proc.stdout is not None

        def send(message: dict) -> None:
            proc.stdin.write(json.dumps(message) + "\n")
            proc.stdin.flush()

        def rpc(number: int, method: str, **params: Any) -> dict:
            send({"id": number, "method": method, **({"params": params} if params else {})})
            for line in proc.stdout:
                reply = json.loads(line)
                if reply.get("id") == number:
                    if not isinstance(reply.get("result"), dict):
                        break
                    return reply["result"]
            raise RuntimeError(f"UNKNOWN_OUTCOME:Codex quota observer could not complete {method}")

        rpc(1, "initialize", clientInfo={"name": "pm_codex_slots", "version": "1"})
        send({"method": "initialized"})
        account = rpc(2, "account/read", refreshToken=False)
        if (account.get("account") or {}).get("type") != "chatgpt":
            raise RuntimeError("ORDINARY_USAGE_DENIED:ChatGPT authentication required")
        limits = rpc(3, "account/rateLimits/read")
    finally:
        timer.cancel()
        proc.kill()
        proc.communicate()

    receipt = {"source": "codex_app_server:account/rateLimits/read",
               "observed_at": utc_now_iso(), "limits": limits}
    admission = classify_codex_admission(receipt)
    if not admission.allowed:
        if admission.reset_plan is not None:
            raise CodexQuotaExhausted(admission.reset_plan, receipt)
        raise RuntimeError(f"{admission.category}:{admission.reason}")

    bucket = extract_codex_bucket(limits)
    assert bucket is not None
    credits = bucket.get("credits") or {}
    if (
        bucket.get("spendControlReached") is not False
        or credits.get("hasCredits") is not False or credits.get("unlimited") is not False
        or str(credits.get("balance")) not in {"0", "0.0", "0.00"}
    ):
        raise RuntimeError("PAID_GATE_BLOCKED:cannot exclude purchased credit usage")
    return {"source": receipt["source"], "observed_at": receipt["observed_at"],
            "primary": bucket["primary"], "secondary": bucket["secondary"],
            "credits": {key: credits[key] for key in ("hasCredits", "unlimited", "balance")},
            "spend_control_reached": False}


def read_turn(events_path: Path) -> tuple[str, str, dict | None, str]:
    """Accept only a complete single-turn CLI stream with a genuine thread ID."""
    if not events_path.is_file():
        return "", "", None, "UNKNOWN_OUTCOME"
    thread_id = ""
    answer = ""
    usage = None
    failed = ""
    started = False
    try:
        with events_path.open(encoding="utf-8") as events:
            for line in events:
                event = json.loads(line)
                kind = event["type"]
                if usage is not None or failed:
                    raise ValueError("events after the terminal event")
                if kind == "thread.started" and not thread_id:
                    thread_id = str(UUID(event["thread_id"]))
                elif kind == "turn.started" and thread_id and not started:
                    started = True
                elif kind in {"item.started", "item.updated", "item.completed"} and started:
                    item = event["item"]
                    if item["type"] not in {"reasoning", "agent_message"}:
                        raise RuntimeError("INTEGRITY_FAILURE:Codex role used a tool")
                    if kind == "item.completed" and item["type"] == "agent_message":
                        answer = item["text"]
                elif kind == "turn.completed" and started and answer:
                    usage = event["usage"]
                    if not isinstance(usage, dict):
                        raise ValueError("missing usage")
                elif kind == "turn.failed" and started:
                    failed = event["error"]["message"]
                elif kind != "error":
                    raise ValueError("unexpected CLI event")
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("UNKNOWN_OUTCOME:invalid Codex event stream") from exc
    category = "COMPLETED" if usage is not None else classify_provider_error(
        failed, confirmed_failure=bool(failed), completed=False, has_answer=bool(answer),
    )
    return thread_id, answer, usage, category


def launch_turn(cli: str, attempt: Path, timeout: float, stop: Path) -> None:
    deadline = time.monotonic() + timeout
    with (attempt / "prompt.txt").open("rb") as stdin, (attempt / "events.jsonl").open("xb") as events, (
        attempt / "stderr.log"
    ).open("xb") as stderr:
        proc = subprocess.Popen(
            [cli, "exec", "--ignore-user-config", "--ephemeral", *CLI_CONFIG, "--sandbox", "read-only",
             "--skip-git-repo-check", "--json", "--output-schema", str(attempt / "transport_schema.json"), "-"],
            cwd=attempt / "sandbox", env=cli_environment(), stdin=stdin, stdout=events, stderr=stderr,
        )
        try:
            while proc.poll() is None:
                if stop.exists():
                    raise RuntimeError("STOPPED:stop requested during role turn")
                if time.monotonic() >= deadline:
                    raise RuntimeError("UNKNOWN_OUTCOME:Codex dispatch timed out")
                time.sleep(0.25)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            events.flush()
            os.fsync(events.fileno())
    atomic_write_json(attempt / "PROCESS_EXIT.json", {"returncode": proc.returncode, "at": utc_now_iso()})


def _save_quota_wait(path: Path, binding: dict, exc: CodexQuotaExhausted) -> None:
    atomic_write_json(path, {"binding": binding, "plan": exc.plan, "receipt": exc.receipt})


def _wait_from_disk(path: Path, binding: dict, *, require_receipt: bool) -> CodexQuotaExhausted:
    stored = load_json(path)
    plan, receipt = stored["plan"], stored.get("receipt")
    if stored.get("binding") != binding or type(plan.get("not_before_unix")) is not int:
        raise RuntimeError("INTEGRITY_FAILURE:quota wait binding mismatch")
    if receipt is not None:
        seen = datetime.fromisoformat(receipt["observed_at"]).timestamp()
        if reset_plan(receipt, now=seen) != plan:
            raise RuntimeError("INTEGRITY_FAILURE:quota reset differs from provider receipt")
    elif require_receipt:
        raise RuntimeError("CODEX_QUOTA_NO_RESET_PLAN:previous reset lacks the provider receipt")
    return CodexQuotaExhausted(plan, receipt)


def _wait_after_rejected_turn(cli: str, attempt: Path, binding: dict) -> None:
    # Only an explicit terminal quota rejection with zero answer reaches here.
    try:
        observe_quota(cli, attempt / "sandbox")
    except CodexQuotaExhausted as exc:
        next_attempt = attempt.with_name(f"attempt-{int(attempt.name[8:]) + 1:02d}")
        _save_quota_wait(next_attempt / "QUOTA_WAIT.json", binding, exc)
        raise
    raise RuntimeError("CODEX_QUOTA_NO_RESET_PLAN:confirmed rejection lacks an observed reset")


def service_slot(
    research_root: Path, status: dict, cli: str, supervisor_args: list[str], *, retry: bool,
    auto_retry_quota: bool = False,
    director_gate: AuthorityGate | None = None,
) -> None:
    pending = status["pending_slot"]
    ledger = RoleSlotLedger(research_root)
    slot = Path(pending["slot_dir"]).resolve()
    if slot.parent != ledger.slots_dir.resolve() or slot.name != pending["slot_id"]:
        raise RuntimeError("INTEGRITY_FAILURE:pending slot directory mismatch")
    job = ledger.verify_slot_binding(slot)
    cycle_id, role = job["cycle_id"], job["role"]
    if cycle_id != pending["cycle_id"] or role != pending["role"]:
        raise RuntimeError("INTEGRITY_FAILURE:pending slot role/cycle mismatch")
    check_scientific_hold(research_root, cycle_id)
    state = ledger.snapshot(slot)
    ledger.verify_intent(slot, state)
    recovering_rejection = (
        director_gate is not None and role == "director"
        and (state.get("failure") or {}).get("category") == DIRECTOR_REJECTION
    )
    if ("failure" in state or (slot / "FAILURE.json").exists()) and not recovering_rejection:
        raise RuntimeError("INTEGRITY_FAILURE:pending slot already has failure")
    if (slot / "RESULT_CAPSULE.json").is_file():
        result = ledger.load_verified_result(slot)
        if not result.get("subagent_conversation_id") or result["execution_provenance"] not in {
            CodexSlotBackend.execution_provenance, "LIVE_ANTIGRAVITY_AI_SUBAGENT",
        }:
            raise RuntimeError("INTEGRITY_FAILURE:existing result missing live role provenance")
        return

    request = load_json(slot / "REQUEST.json")
    schema = load_json(slot / "OUTPUT_SCHEMA.json")
    if schema != request["output_schema"] or request["role"] != role:
        raise RuntimeError("INTEGRITY_FAILURE:slot output schema or role mismatch")
    prompt = (
        "Work only from the role packet below. Do not use tools, inspect files, run programs, or submit a slot. "
        "Supply the full role response object as JSON text in the response_json field. "
        "Follow this slot contract: " + json.dumps(schema)
    )
    if role == "director":
        prompt += (
            "\nThese fields must be nonempty plain JSON strings: " + ", ".join(PROPOSAL_REQUIRED_TEXT_FIELDS)
            + ". These flags must be JSON booleans: " + ", ".join(sorted(PROPOSAL_BOOLEAN_FLAGS)) + "."
            + " For research, set a finite numeric budget_ceiling.preregistered_budget_seconds and use only local CPU data."
        )
    if role == "critic":
        prompt += "\nReturn assessment as a concise verdict string. Use the Supervisor verification receipt for paired execution evidence."
    prompt += "\n\n" + request["prompt"]
    run_dir = slot / "CODEX_CLI"
    run_dir.mkdir(exist_ok=True)
    previous = sorted(run_dir.glob("attempt-*"), key=lambda path: int(path.name[8:]))
    if any(int(path.name[8:]) != index for index, path in enumerate(previous, 1)):
        raise RuntimeError("INTEGRITY_FAILURE:Codex attempt sequence gap")
    binding = {"slot_id": slot.name, "request_sha256": job["request_sha256"],
               "intent_sha256": sha_file(slot / "INTENT.json"), "prompt_digest": digest(prompt)}
    stop = research_root / "state/STOP_REQUEST.json"
    attempt = previous[-1] if previous else run_dir / "attempt-01"
    if len(previous) > 1 and not (attempt / "DISPATCH.json").exists() and not retry:
        allowed_retry = auto_retry_quota and (attempt / "QUOTA_WAIT.json").is_file()
        if allowed_retry:
            prior = previous[-2]
            prior_dispatch = load_json(prior / "DISPATCH.json")
            _, _, _, prior_category = read_turn(prior / "events.jsonl")
            allowed_retry = prior_dispatch.get("binding") == binding and prior_category == "CODEX_QUOTA"
        if not allowed_retry:
            raise RuntimeError("CODEX_RETRY_REQUIRES_OPT_IN:pending retry lacks an explicit quota rejection")
    if (attempt / "DISPATCH.json").is_file():
        dispatch = load_json(attempt / "DISPATCH.json")
        if dispatch.get("binding") != binding:
            raise RuntimeError("INTEGRITY_FAILURE:Codex dispatch request drift")
        _, _, _, category = read_turn(attempt / "events.jsonl")
        if category in RETRYABLE and retry and len(previous) < 3 and "result" not in state:
            attempt = run_dir / f"attempt-{len(previous) + 1:02d}"
        elif category == "CODEX_QUOTA" and auto_retry_quota and "result" not in state:
            _wait_after_rejected_turn(cli, attempt, binding)
    if not (attempt / "DISPATCH.json").is_file():
        if "result" in state or recovering_rejection:
            raise RuntimeError("INTEGRITY_FAILURE:terminal ledger event without the original Codex evidence")
        if stop.exists():
            raise RuntimeError("STOPPED:stop requested before dispatch")
        if role == "reviewer" and "\nExecutorSourceForStaticAuditOnly=" in request["prompt"]:
            raise RuntimeError("INTEGRITY_FAILURE:legacy reviewer packet exposes Executor source")
        sandbox = attempt / "sandbox"
        sandbox.mkdir(parents=True, exist_ok=True)
        if any(sandbox.iterdir()):
            raise RuntimeError("INTEGRITY_FAILURE:Codex sandbox must be empty")
        wait_path = attempt / "QUOTA_WAIT.json"
        if wait_path.is_file():
            wait = _wait_from_disk(wait_path, binding, require_receipt=auto_retry_quota and len(previous) > 1)
            if time.time() < wait.plan["not_before_unix"]:
                raise wait
        try:
            quota = observe_quota(cli, sandbox)
        except CodexQuotaExhausted as exc:
            _save_quota_wait(wait_path, binding, exc)
            raise
        if stop.exists():
            raise RuntimeError("STOPPED:stop requested after quota check")
        timeout = float(job["timeout_seconds"])
        if not math.isfinite(timeout) or not 0 < timeout <= 3600:
            raise RuntimeError("INTEGRITY_FAILURE:invalid slot timeout")
        atomic_write_json(attempt / "transport_schema.json", ENVELOPE)
        (attempt / "prompt.txt").write_text(prompt, encoding="utf-8", newline="\n")
        atomic_write_json(attempt / "DISPATCH.json", {
            "binding": binding, "source": "codex exec --json", "cli_sha256": sha_file(cli), "quota": quota,
            "created_at": utc_now_iso(),
        })
        launch_turn(cli, attempt, timeout, stop)

    thread_id, answer, usage, category = read_turn(attempt / "events.jsonl")
    if category != "COMPLETED":
        if not (attempt / "OUTCOME_OBSERVATION.json").exists():
            atomic_write_json(attempt / "OUTCOME_OBSERVATION.json", {
                "category": category, "thread_id": thread_id or None, "observed_at": utc_now_iso(),
            })
        if category == "CODEX_QUOTA" and auto_retry_quota:
            _wait_after_rejected_turn(cli, attempt, binding)
        raise RuntimeError(f"{category}:slot {slot.name}, attempt evidence kept at {attempt}")
    envelope = json.loads(answer)
    if not isinstance(envelope, dict) or set(envelope) != {"response_json"} or not isinstance(envelope["response_json"], str):
        raise RuntimeError("INTEGRITY_FAILURE:invalid Codex transport envelope")
    raw_response = json.loads(envelope["response_json"])
    try:
        payload = validate_slot_response(role, request, raw_response)
        if role == "director" and director_gate is not None:
            director_gate.validate_proposal(payload)
    except RuntimeError as exc:
        if role != "director" or director_gate is None or not str(exc).startswith(DIRECTOR_CORRECTABLE):
            raise
        evidence = {
            **binding, "thread_id": thread_id, "usage": usage,
            "raw_response_sha256": digest(raw_response),
            "events_sha256": sha_file(attempt / "events.jsonl"), "validation_error": str(exc),
        }
        once_write_json(attempt / "REJECTED_RESPONSE.json", evidence)
        ledger.record_failure(
            slot, category=DIRECTOR_REJECTION, message=str(exc),
            details={"rejection_sha256": sha_file(attempt / "REJECTED_RESPONSE.json")},
        )
        return  # The Supervisor creates a new repair slot with this failure in its request.
    if recovering_rejection:
        raise RuntimeError("INTEGRITY_FAILURE:previously rejected Director response changed outcome")
    evidence = {"thread_id": thread_id, "usage": usage, "response_sha256": digest(payload),
                "events_sha256": sha_file(attempt / "events.jsonl"), **binding}
    evidence_path = attempt / "COMPLETION.json"
    if evidence_path.exists() and load_json(evidence_path) != evidence:
        raise RuntimeError("INTEGRITY_FAILURE:Codex completion evidence drift")
    atomic_write_json(evidence_path, evidence)
    response_path = attempt / "response.json"
    atomic_write_json(response_path, payload)
    if stop.exists():
        raise RuntimeError("STOPPED:validated response is ready for submission on resume")
    supervisor([*supervisor_args, "--submit-slot", str(slot), str(response_path), "--subagent-id", thread_id])


def drive(
    research_root: Path, cli: str, supervisor_args: list[str], *, max_cycles: int | None,
    max_turns: int | None, retry: bool, wait_for_quota_reset: bool = False, continuous: bool = False,
    runtime_paths: RuntimePaths | None = None, sync_drive: bool = False, sync_git: bool = False,
    poll_seconds: float = 30.0,
) -> dict:
    state_dir = research_root / "state"
    status_path = state_dir / "STATUS.json"
    registry_dir = research_root / "registry"
    if not status_path.is_file() or not any(
        (registry_dir / name).is_file() for name in ("events.sqlite", "events_snapshot.jsonl")
    ):
        raise RuntimeError("INTEGRITY_FAILURE:existing initialized research root required")
    if continuous and runtime_paths is None:
        raise ValueError("continuous mode requires runtime paths")
    adapter = get_platform_adapter()
    stop = state_dir / "STOP_REQUEST.json"
    with adapter.host_lock(state_dir / "codex-orchestrator.lock"):
        initial_count = load_json(status_path).get("completed_cycles", 0)
        turns = 0
        completed = 0

        def report(label: str, *, running: bool = False, **details: Any) -> dict:
            data = {"status": label, "running": running, "pid": os.getpid(), "updated_at": utc_now_iso(),
                    "completed_this_run": completed, "processed_slots": turns, **details}
            atomic_write_json(state_dir / "CODEX_DRIVER_STATUS.json", data)
            return data

        report("STARTING", running=True)
        try:
            while True:
                status = load_json(status_path)
                completed = status.get("completed_cycles", 0) - initial_count
                if stop.exists():
                    return report("STOPPED")
                cycle = Path(status["cycle_path"]).resolve() if status.get("cycle_path") else None
                if cycle:
                    if cycle.parent != (research_root / "experiments").resolve():
                        raise RuntimeError("INTEGRITY_FAILURE:current cycle is outside the selected research root")
                    check_scientific_hold(research_root, cycle.name)

                state = status.get("status")
                if continuous and state in {"UNKNOWN_OUTCOME", "INTEGRITY_FAILURE", "FORBIDDEN_OPERATION",
                                           "WAIT_AUTHORITY", "PAID_GATE_BLOCKED", "ORDINARY_USAGE_DENIED"}:
                    return report(state, reason=status.get("reason"))
                if runtime_paths is not None and (continuous or (cycle and (cycle / SUCCESSION_FILE).is_file())):
                    require_continuous_authority(runtime_paths)
                    if state in {"AWAITING_AGENT_TURN", "SUCCESSOR_READY"} or (
                        (sync_drive or sync_git) and state == "IDLE" and status.get("reason") == "CYCLE_COMPLETED"
                    ):
                        with adapter.host_lock(state_dir / "controller.lock"):
                            if load_json(status_path) != status:
                                raise RuntimeError("INTEGRITY_FAILURE:controller changed the active cycle")
                            db_path = registry_dir / "events.sqlite"
                            if db_path.exists():
                                ledger = Ledger(db_path)
                            else:
                                ledger = Ledger.restore_from_jsonl(registry_dir / "events_snapshot.jsonl", db_path)
                            try:
                                ledger.verify()
                                if cycle:
                                    verify_successor(runtime_paths, cycle, ledger)
                                ResearchMemoryManager(research_root).verify_lineage()
                            finally:
                                ledger.close()
                            if sync_drive or sync_git:
                                try:
                                    backup_research_boundary(runtime_paths, status, sync_drive=sync_drive, sync_git=sync_git)
                                except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                                    if str(exc).startswith("INTEGRITY_FAILURE:") or not continuous:
                                        raise
                                    report("WAIT_BACKUP", running=True, reason=str(exc))
                                    # Keep the cycle boundary pending and try the same backup.
                                    state = "WAIT_BACKUP"
                        if state == "WAIT_BACKUP":
                            time.sleep(poll_seconds)
                            continue
                if max_cycles is not None and completed >= max_cycles:
                    return report("COMPLETE")
                if state == "AWAITING_AGENT_TURN":
                    if max_turns is not None and turns >= max_turns:
                        return report("TURN_LIMIT")
                    report("ROLE_TURN", running=True, pending_slot=status["pending_slot"])
                    try:
                        service_slot(research_root, status, cli, supervisor_args, retry=retry,
                                     auto_retry_quota=continuous,
                                     director_gate=AuthorityGate(runtime_paths) if continuous else None)
                    except CodexQuotaExhausted as exc:
                        if not (continuous or wait_for_quota_reset):
                            raise
                        report("WAIT_RESET", running=True, auto_resume=exc.plan, pending_slot=status["pending_slot"])
                        while not stop.exists():
                            remaining = exc.plan["not_before_unix"] - time.time()
                            if remaining <= 0:
                                break
                            time.sleep(min(remaining, 2.0))
                        continue
                    turns += 1
                report("SUPERVISOR", running=True)
                supervisor([*supervisor_args, "--once"])
                daemon = load_json(state_dir / "DAEMON_STATUS.json")
                outcome = daemon["status"]
                if continuous and outcome in {"WAIT_RESOURCE", "ALREADY_RUNNING"}:
                    report(outcome, running=True, reason=daemon.get("reason"))
                    time.sleep(poll_seconds)
                    continue
                if outcome not in {"AWAITING_AGENT_TURN", "COMPLETED_MAX_CYCLES"}:
                    return report(outcome, reason=daemon.get("reason"))
        except (OSError, ValueError, RuntimeError) as exc:
            report(str(exc).split(":", 1)[0], reason=str(exc))
            raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-root", type=Path, default=default_runtime_paths().research_root)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--continuous", action="store_true", help="Run under the active grant until stopped or blocked")
    parser.add_argument("--max-cycles", type=int)
    parser.add_argument("--max-turns", type=int)
    parser.add_argument("--retry-confirmed-failure", action="store_true")
    parser.add_argument("--wait-for-quota-reset", action="store_true")
    parser.add_argument("--no-auto-sync-drive", action="store_true")
    parser.add_argument("--no-auto-git-backup", action="store_true")
    args = parser.parse_args(argv)
    if any(limit is not None and limit <= 0 for limit in (args.max_cycles, args.max_turns)):
        parser.error("limits must be positive")
    if args.continuous and args.retry_confirmed_failure:
        parser.error("unattended mode only retries confirmed quota rejections with a verified reset")
    max_cycles = args.max_cycles if args.continuous or args.max_cycles is not None else 1
    max_turns = args.max_turns if args.continuous or args.max_turns is not None else 8
    root = args.research_root.resolve()
    canonical_root = default_runtime_paths().research_root.resolve()
    if root != canonical_root:
        if root.parent == canonical_root.parent:
            parser.error("an alternate research root must have a separate parent for broker and workspaces")
        if not (args.no_auto_sync_drive and args.no_auto_git_backup):
            parser.error("an alternate research root requires --no-auto-sync-drive and --no-auto-git-backup")
    supervisor_args = ["--mode", "codex-slots", "--research-root", str(root)]
    paths = default_runtime_paths()
    paths = replace(paths, research_root=root, broker_root=root.parent / "broker",
                    workspaces_root=root.parent / "workspaces")
    if args.baseline_root:
        paths = replace(paths, baseline_root=args.baseline_root.resolve())
        supervisor_args += ["--baseline-root", str(paths.baseline_root)]
    if args.continuous:
        supervisor_args.append("--continuous-codex")
    for flag in ("no-auto-sync-drive", "no-auto-git-backup"):
        if args.continuous or getattr(args, flag.replace("-", "_")):
            supervisor_args.append("--" + flag)
    cli = shutil.which("codex")
    if not cli:
        print(json.dumps({"status": "ENVIRONMENT_MISMATCH", "reason": "Codex CLI is not installed"}))
        return 1
    try:
        result = drive(
            root, cli, supervisor_args, max_cycles=max_cycles, max_turns=max_turns,
            retry=args.retry_confirmed_failure, wait_for_quota_reset=args.wait_for_quota_reset,
            continuous=args.continuous, runtime_paths=paths,
            sync_drive=not args.no_auto_sync_drive, sync_git=not args.no_auto_git_backup,
        )
        print(json.dumps(result))
    except (OSError, ValueError, RuntimeError) as exc:
        print(json.dumps({"status": str(exc).split(":", 1)[0], "reason": str(exc)}))
        return 1
    return 0 if result["status"] in {"COMPLETE", "TURN_LIMIT", "STOPPED"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
