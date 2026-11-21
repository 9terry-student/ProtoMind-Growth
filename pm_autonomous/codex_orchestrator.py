"""Drive pending research slots with source-only, subscription-backed Codex CLI turns."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from datetime import datetime
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any
from uuid import UUID

from .adapters import get_platform_adapter
from .core import (
    PROPOSAL_BOOLEAN_FLAGS, PROPOSAL_REQUIRED_TEXT_FIELDS, AuthorityGate, Ledger, ResearchMemoryManager,
    RuntimePaths, atomic_write_json, check_scientific_hold, digest, load_json, once_write_json, sha_file, utc_now_iso,
)
from .drive_sync import backup_research_boundary
from .program_supervisor import ResearchProgramSupervisor, stop_state
from .seed_audit_job import service_review
from .quota import classify_codex_admission, classify_provider_error, extract_codex_bucket, reset_plan
from .roles import CodexSlotBackend
from .seed_protocol import validate_development_protocol
from .slots import (
    REPAIR_AUTHORIZATION, RESPONSE_INVALID, RESPONSE_REJECTION, RoleSlotLedger,
    blind_research_reviewer_prompt, validate_slot_response,
)
from .supervisor import default_runtime_paths, main as supervisor
from .succession import FILE as SUCCESSION_FILE, PROTOCOL_SUCCESSIONS, require_continuous_authority, verify_successor


# The slot contracts allow role-specific nested and optional values. Transport the
# existing JSON object as text in a strict CLI schema and validate it locally.
ENVELOPE = {
    "type": "object",
    "properties": {"response_json": {"type": "string"}},
    "required": ["response_json"],
    "additionalProperties": False,
}
EXECUTOR_SCHEMA = {
    "type": "object",
    "properties": {"summary": {"type": "string"}, "python_source": {"type": "string"}},
    "required": ["summary", "python_source"],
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
EMPIRICAL_PROTOCOL_WAIT = "WAIT_PROTOCOL:p18_independent_empirical:"
DIRECTOR_REPLAY_SHAPE_ERRORS = ("invalid_replay:", "invalid_world_mapping:")
DIRECTOR_CORRECTABLE = (
    "WAIT_AUTHORITY:p18_", "WAIT_AUTHORITY:operation:", "WAIT_AUTHORITY:incomplete proposal",
    "WAIT_AUTHORITY:non_bool_", "WAIT_AUTHORITY:gradient_ownership_", "WAIT_PROTOCOL:seed_contract:",
    "INTEGRITY_FAILURE:director missing required fields",
    "INTEGRITY_FAILURE:director expected ", "INTEGRITY_FAILURE:director output schema ",
    *(EMPIRICAL_PROTOCOL_WAIT + reason for reason in DIRECTOR_REPLAY_SHAPE_ERRORS),
)


class InvalidCodexResponse(RuntimeError):
    def __init__(self, layer: str, reason: str, *, location: dict | None = None,
                 inner_sha256: str | None = None) -> None:
        super().__init__(f"{RESPONSE_INVALID}:{layer}:{reason}")
        self.details = {"layer": layer, "reason": reason, "location": location, "inner_sha256": inner_sha256}


def _strict_json(text: str) -> Any:
    def unique(pairs: list[tuple[str, Any]]) -> dict:
        obj: dict = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate JSON property")
            obj[key] = value
        return obj

    def reject_constant(_name: str) -> None:
        raise ValueError("nonfinite JSON constant")

    return json.loads(text, object_pairs_hook=unique, parse_constant=reject_constant)


def _decode_response(answer: str, transport: dict) -> dict:
    def parse(text: str, layer: str, *, inner_sha256: str | None = None) -> Any:
        try:
            return _strict_json(text)
        except json.JSONDecodeError as exc:
            raise InvalidCodexResponse(
                layer, exc.msg, location={"line": exc.lineno, "column": exc.colno, "offset": exc.pos},
                inner_sha256=inner_sha256,
            ) from exc
        except (ValueError, RecursionError) as exc:
            raise InvalidCodexResponse(layer, "invalid JSON values or structure", inner_sha256=inner_sha256) from exc

    response = parse(answer, "transport")
    if transport == ENVELOPE:
        if not isinstance(response, dict) or set(response) != {"response_json"} or not isinstance(response["response_json"], str):
            raise InvalidCodexResponse("transport", "expected one response_json string")
        raw = response["response_json"]
        response = parse(raw, "response_json", inner_sha256=sha256(raw.encode("utf-8", errors="surrogatepass")).hexdigest())
    if not isinstance(response, dict):
        raise InvalidCodexResponse("role_payload", "expected a JSON object")
    if transport == EXECUTOR_SCHEMA and (
        set(response) != {"summary", "python_source"}
        or any(not isinstance(value, str) or not value.strip() for value in response.values())
    ):
        raise InvalidCodexResponse("role_payload", "expected nonempty summary and python_source strings")
    try:
        # Reject lone surrogate characters before persistence, including in nested values.
        json.dumps(response, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise InvalidCodexResponse("role_payload", "invalid Unicode or nonfinite value") from exc
    return response


class CodexQuotaExhausted(RuntimeError):
    def __init__(self, plan: dict[str, Any], receipt: dict[str, Any] | None = None) -> None:
        if plan.get("reason") == "CAPACITY_VERIFIED":
            super().__init__("CODEX_QUOTA:CAPACITY_VERIFIED; retry scheduled")
        else:
            super().__init__(f"CODEX_QUOTA:EXHAUSTED until {plan['reset_at_utc']}")
        self.plan = plan
        self.receipt = receipt


def cli_environment() -> dict[str, str]:
    # Do not inherit API keys, custom endpoints, proxy credentials or app tools.
    names = {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "USERPROFILE",
             "LOCALAPPDATA", "APPDATA", "HOME", "CODEX_HOME", "COMSPEC"}
    return {key: value for key, value in os.environ.items() if key.upper() in names}


@contextmanager
def quota_process(cli, cwd, stop, start_guard):
    """Run app-server with bounded cleanup even when descendants inherit a pipe."""
    command = [str(Path(shutil.which(cli) or cli).absolute()), "app-server", *CLI_CONFIG]
    from threading import Event, Thread

    done = Event()
    deadline = time.monotonic() + 20
    with ExitStack() as stack:
        if os.name == "nt":
            from .bounded_windows_worker import Limits, finish_job, start_job
            from .hypothesis_custody import pin_path

            def pipe():
                read, write = os.pipe()
                return (stack.enter_context(os.fdopen(read, "r", encoding="utf-8")),
                        stack.enter_context(os.fdopen(write, "w", encoding="utf-8")))

            job_input, stdin = pipe()
            stdout, job_output = pipe()
            null = stack.enter_context(open(os.devnull, "wb"))
            stack.enter_context(pin_path(Path(command[0])))
            proc = start_job(command, cwd, Limits(None, 20, 768 * 1024**2), stop, start_guard,
                             env=cli_environment(), streams=(job_input, job_output, null))
            job_input.close()
            job_output.close()
        else:
            with start_guard() if start_guard else nullcontext():
                proc = subprocess.Popen(command, cwd=cwd, env=cli_environment(), stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                        text=True, encoding="utf-8")
            stdin, stdout = proc.stdin, proc.stdout

        def hard_timeout():
            while not done.wait(.025):
                if os.name == "nt":
                    # Allow the Job owner to terminate and record the tree first.
                    expired = time.monotonic() >= deadline + 3
                else:
                    expired = time.monotonic() >= deadline or (stop is not None and stop.exists())
                if expired:
                    if proc.poll() is None:
                        proc.kill()
                    return

        watchdog = Thread(target=hard_timeout, daemon=True)
        watchdog.start()
        try:
            yield stdin, stdout
        finally:
            done.set()
            watchdog.join(timeout=1)
            try:
                stdin.close()
                if os.name == "nt":
                    receipt = finish_job(proc, max(1, deadline + 3 - time.monotonic()))
                    if stop is not None and stop.exists():
                        raise RuntimeError("STOPPED:stop requested during quota observation")
                    if receipt["reason"] != "COMPLETED":
                        raise RuntimeError(f"UNKNOWN_OUTCOME:quota process tree {receipt['reason']}")
                elif proc.poll() is None:
                    proc.kill()
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=2)
                stdout.close()


def observe_quota(cli: str, cwd: Path, stop=None, *, start_guard=None) -> dict[str, Any]:
    """Check ChatGPT account and included capacity before each new dispatch."""
    if stop is not None and stop.exists():
        raise RuntimeError("STOPPED:stop requested before quota observation")
    with quota_process(cli, cwd, stop, start_guard) as (stdin, stdout):
        def send(message: dict) -> None:
            stdin.write(json.dumps(message) + "\n")
            stdin.flush()

        def rpc(number: int, method: str, **params: Any) -> dict:
            send({"id": number, "method": method, **({"params": params} if params else {})})
            for line in stdout:
                reply = json.loads(line)
                if reply.get("id") == number:
                    if not isinstance(reply.get("result"), dict):
                        break
                    return reply["result"]
            if stop is not None and stop.exists():
                raise RuntimeError("STOPPED:stop requested during quota observation")
            raise RuntimeError(f"UNKNOWN_OUTCOME:Codex quota observer could not complete {method}")

        rpc(1, "initialize", clientInfo={"name": "pm_codex_slots", "version": "1"})
        send({"method": "initialized"})
        account = rpc(2, "account/read", refreshToken=False)
        if (account.get("account") or {}).get("type") != "chatgpt":
            raise RuntimeError("ORDINARY_USAGE_DENIED:ChatGPT authentication required")
        limits = rpc(3, "account/rateLimits/read")
    if stop is not None and stop.exists():
        raise RuntimeError("STOPPED:stop requested during quota observation")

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
                event = _strict_json(line)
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
                        if not isinstance(answer, str):
                            raise ValueError("invalid agent message text")
                elif kind == "turn.completed" and started and answer:
                    usage = event["usage"]
                    if not isinstance(usage, dict):
                        raise ValueError("missing usage")
                elif kind == "turn.failed" and started:
                    failed = event["error"]["message"]
                elif kind != "error":
                    raise ValueError("unexpected CLI event")
    except (KeyError, TypeError, ValueError, RecursionError) as exc:
        raise RuntimeError("UNKNOWN_OUTCOME:invalid Codex event stream") from exc
    category = "COMPLETED" if usage is not None else classify_provider_error(
        failed, confirmed_failure=bool(failed), completed=False, has_answer=bool(answer),
    )
    return thread_id, answer, usage, category


def launch_turn(cli: str, attempt: Path, timeout: float, stop: Path, *, start_guard=None,
                termination_receipt=False) -> None:
    deadline = time.monotonic() + timeout
    job_exit = None
    interrupted = None
    command = [str(Path(shutil.which(cli) or cli).absolute()), "exec", "--ignore-user-config",
               "--ephemeral", *CLI_CONFIG, "--sandbox", "read-only", "--skip-git-repo-check",
               "--json", "--output-schema", str(attempt / "transport_schema.json"), "-"]
    with ExitStack() as stack:
        with start_guard() if start_guard else nullcontext():
            stdin = stack.enter_context((attempt / "prompt.txt").open("rb"))
            events = stack.enter_context((attempt / "events.jsonl").open("xb"))
            stderr = stack.enter_context((attempt / "stderr.log").open("xb"))
            start = attempt / "SPAWN_INTENT.json"
            if start_guard:
                spawn = {"start": utc_now_iso(), "status": "STARTING", "attempt": attempt.name,
                         "dispatch_sha256": sha_file(attempt / "DISPATCH.json"),
                         "prompt_sha256": sha_file(attempt / "prompt.txt")}
                once_write_json(start, spawn)
        try:
            if os.name == "nt":
                from .bounded_windows_worker import Limits, run_job
                from .hypothesis_custody import pin_path

                with pin_path(Path(command[0])):
                    if load_json(attempt / "DISPATCH.json")["cli_sha256"] != sha_file(command[0]):
                        raise RuntimeError("INTEGRITY_FAILURE:role executable changed after dispatch")
                    job_exit = run_job(command, attempt / "sandbox", Limits(None, timeout, 1024**3),
                                       stop, start_guard, env=cli_environment(), streams=(stdin, events, stderr))
                returncode = job_exit["returncode"]
                if stop.exists() or job_exit["reason"] == "STOPPED":
                    interrupted = "STOPPED:stop requested during role turn"
                elif job_exit["reason"] not in {"COMPLETED", "WORKER_FAILED"}:
                    interrupted = f"UNKNOWN_OUTCOME:Codex job {job_exit['reason']}"
            else:
                with start_guard() if start_guard else nullcontext():
                    proc = subprocess.Popen(command, cwd=attempt / "sandbox", env=cli_environment(),
                                            stdin=stdin, stdout=events, stderr=stderr)
                try:
                    while proc.poll() is None:
                        if stop.exists():
                            interrupted = "STOPPED:stop requested during role turn"
                            break
                        if time.monotonic() >= deadline:
                            interrupted = "UNKNOWN_OUTCOME:Codex dispatch timed out"
                            break
                        time.sleep(.25)
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait(timeout=2)
                returncode = proc.returncode
        except OSError as exc:
            if start_guard:
                atomic_write_json(start, {**spawn, "status": "NATIVE_CREATION_FAILED",
                                          "error_type": type(exc).__name__})
                raise RuntimeError("WAIT_RESOURCE:Reviewer process could not be created") from exc
            raise
        finally:
            events.flush()
            os.fsync(events.fileno())
            stderr.flush()
            os.fsync(stderr.fileno())
    exit_record = {"returncode": returncode, "at": utc_now_iso()}
    if job_exit is not None:
        exit_record["job_exit"] = job_exit
    if start_guard:
        exit_record["spawn_sha256"] = sha_file(start)
    if termination_receipt:
        if interrupted:
            exit_record["interrupted"] = interrupted.split(":", 1)[0]
        once_write_json(attempt / "PROCESS_EXIT.json", exit_record)
    elif not interrupted:
        atomic_write_json(attempt / "PROCESS_EXIT.json", exit_record)
    if interrupted:
        raise RuntimeError(interrupted)


def _rejection_binding(attempt, binding):
    names = ("DISPATCH.json", "events.jsonl", "PROCESS_EXIT.json")
    if not all((attempt / name).is_file() for name in names):
        raise RuntimeError("UNKNOWN_OUTCOME:quota rejection lacks confirmed process exit")
    dispatch = load_json(attempt / "DISPATCH.json")
    exit_record = load_json(attempt / "PROCESS_EXIT.json")
    job_exit = exit_record.get("job_exit")
    if (dispatch.get("binding") != binding or exit_record.get("interrupted")
            or type(exit_record.get("returncode")) is not int
            or (job_exit is not None and job_exit.get("active_processes") != 0)
            or read_turn(attempt / "events.jsonl")[3] != "CODEX_QUOTA"):
        raise RuntimeError("INTEGRITY_FAILURE:original rejection is not a confirmed zero-answer quota turn")
    return {name: sha_file(attempt / name) for name in names}


def _save_quota_wait(path: Path, binding: dict, exc: CodexQuotaExhausted, *, rejected=None) -> None:
    if rejected is None and path.is_file():
        rejected = load_json(path).get("rejected")
    body = {"binding": binding, "plan": exc.plan, "receipt": exc.receipt}
    if rejected is not None:
        body["rejected"] = rejected
    atomic_write_json(path, body)


def _admitted_retry(receipt):
    observed = datetime.fromisoformat(receipt["observed_at"]).timestamp()
    credits = receipt["credits"]
    if (receipt.get("source") != "codex_app_server:account/rateLimits/read"
            or receipt.get("spend_control_reached") is not False
            or credits.get("hasCredits") is not False or credits.get("unlimited") is not False
            or str(credits.get("balance")) not in {"0", "0.0", "0.00"}
            or any(type(receipt[key]["usedPercent"]) not in (int, float)
                   or not 0 <= receipt[key]["usedPercent"] < 100 for key in ("primary", "secondary"))):
        raise RuntimeError("INTEGRITY_FAILURE:quota retry admission is invalid")
    return {"not_before_unix": math.ceil(observed), "reason": "CAPACITY_VERIFIED", "blocked_windows": []}


def _wait_from_disk(path: Path, binding: dict, *, require_receipt: bool,
                    require_rejection=False) -> CodexQuotaExhausted:
    stored = load_json(path)
    plan, receipt = stored["plan"], stored.get("receipt")
    if stored.get("binding") != binding or type(plan.get("not_before_unix")) is not int:
        raise RuntimeError("INTEGRITY_FAILURE:quota wait binding mismatch")
    rejected = stored.get("rejected")
    if require_rejection and rejected is None:
        raise RuntimeError("INTEGRITY_FAILURE:quota retry lacks its process exit binding")
    if rejected is not None:
        parent_attempt = path.parent
        prior = parent_attempt.with_name(f"attempt-{int(parent_attempt.name[8:]) - 1:02d}")
        try:
            confirmed = _rejection_binding(prior, binding)
        except RuntimeError as exc:
            raise RuntimeError("INTEGRITY_FAILURE:cannot verify the original rejection") from exc
        if rejected != confirmed:
            raise RuntimeError("INTEGRITY_FAILURE:quota retry differs from the original rejection")
    if receipt is not None:
        if plan.get("reason") == "CAPACITY_VERIFIED":
            if not rejected or _admitted_retry(receipt) != plan:
                raise RuntimeError("INTEGRITY_FAILURE:quota retry lacks a bound fresh admission")
        else:
            seen = datetime.fromisoformat(receipt["observed_at"]).timestamp()
            if reset_plan(receipt, now=seen) != plan:
                raise RuntimeError("INTEGRITY_FAILURE:quota reset differs from provider receipt")
    elif require_receipt:
        raise RuntimeError("CODEX_QUOTA_NO_RESET_PLAN:previous reset lacks the provider receipt")
    return CodexQuotaExhausted(plan, receipt)


def _wait_after_rejected_turn(cli: str, attempt: Path, binding: dict, *, stop=None, start_guard=None,
                              pin_directory=None) -> None:
    if int(attempt.name[8:]) >= 3:
        raise RuntimeError("WAIT_PROTOCOL:Codex quota retry bound reached")
    if stop is not None and stop.exists():
        raise RuntimeError("STOPPED:stop requested before quota retry")
    executable = Path(shutil.which(cli) or cli).absolute()
    with ExitStack() as pins:
        if os.name == "nt":
            from .hypothesis_custody import pin_path

            for name in ("DISPATCH.json", "events.jsonl", "PROCESS_EXIT.json"):
                try:
                    pins.enter_context(pin_path(attempt / name))
                except FileNotFoundError as exc:
                    raise RuntimeError("UNKNOWN_OUTCOME:quota rejection lacks confirmed native exit") from exc
            pins.enter_context(pin_path(executable))
        rejected = _rejection_binding(attempt, binding)
        if load_json(attempt / "DISPATCH.json").get("cli_sha256") != sha_file(executable):
            raise RuntimeError("INTEGRITY_FAILURE:quota retry executable changed after rejection")
        try:
            if start_guard is None and stop is None:
                receipt = observe_quota(str(executable), attempt / "sandbox")
            elif start_guard is None:
                receipt = observe_quota(str(executable), attempt / "sandbox", stop)
            else:
                receipt = observe_quota(str(executable), attempt / "sandbox", stop, start_guard=start_guard)
        except CodexQuotaExhausted as exhausted:
            wait = exhausted
        else:
            wait = CodexQuotaExhausted(_admitted_retry(receipt), receipt)

        next_attempt = attempt.with_name(f"attempt-{int(attempt.name[8:]) + 1:02d}")
        with start_guard() if start_guard else nullcontext():
            if stop is not None and stop.exists():
                raise RuntimeError("STOPPED:stop requested before recording quota retry")
            if pin_directory:
                pin_directory(next_attempt, create=True)
            _save_quota_wait(next_attempt / "QUOTA_WAIT.json", binding, wait, rejected=rejected)
    raise wait


def _record_unknown_stream(attempt: Path) -> None:
    observation = attempt / "OUTCOME_OBSERVATION.json"
    if not observation.exists():
        atomic_write_json(observation, {
            "category": "UNKNOWN_OUTCOME", "reason": "invalid or incomplete event stream",
            "observed_at": utc_now_iso(),
        })


def _read_attempt(attempt: Path) -> tuple[str, str, dict | None, str]:
    try:
        turn = read_turn(attempt / "events.jsonl")
        exit_path = attempt / "PROCESS_EXIT.json"
        if turn[3] == "COMPLETED" and exit_path.exists():
            returncode = load_json(exit_path).get("returncode")
            if type(returncode) is not int or returncode != 0:
                raise RuntimeError("UNKNOWN_OUTCOME:completed event conflicts with recorded process exit")
        return turn
    except RuntimeError as exc:
        if str(exc).startswith("UNKNOWN_OUTCOME:"):
            _record_unknown_stream(attempt)
        raise


def _record_response_rejection(
    ledger: RoleSlotLedger, slot: Path, attempt: Path, binding: dict, thread_id: str, answer: str,
    usage: dict, error: InvalidCodexResponse, *, authorize: bool,
    expected_dev_seeds: int | None,
) -> None:
    exit_path = attempt / "PROCESS_EXIT.json"
    rejection = attempt / RESPONSE_REJECTION
    evidence = {
        **binding, "status": RESPONSE_INVALID, "thread_id": thread_id, "usage": usage,
        "events_sha256": sha_file(attempt / "events.jsonl"),
        "dispatch_sha256": sha_file(attempt / "DISPATCH.json"),
        "process_exit_sha256": sha_file(exit_path) if exit_path.is_file() else None,
        "answer_sha256": sha256(answer.encode("utf-8", errors="surrogatepass")).hexdigest(),
        **error.details,
    }
    once_write_json(rejection, evidence)
    authorization_path = attempt / REPAIR_AUTHORIZATION
    if not authorize and not authorization_path.is_file():
        raise error
    returncode = load_json(exit_path).get("returncode") if exit_path.is_file() else None
    if type(returncode) is not int or returncode != 0:
        raise RuntimeError("UNKNOWN_OUTCOME:response repair requires a successful original process exit")
    if expected_dev_seeds is not None:
        from .engine import record_development_input_hold

        cycle = ledger.slots_dir.parent / "experiments" / load_json(slot / "job.json")["cycle_id"]
        if cycle.resolve().parent != (ledger.slots_dir.parent / "experiments").resolve():
            raise RuntimeError("INTEGRITY_FAILURE:repair cycle path mismatch")
        record_development_input_hold(cycle, expected_dev_seeds, slot.name)
    authorization = {
        "schema": "pm_codex_response_repair_authorization_v1", "slot_id": slot.name,
        "original_thread_id": thread_id, "rejection_sha256": sha_file(rejection),
        "policy": "new_role_slot_verify_source_before_execution",
    }
    once_write_json(authorization_path, authorization)
    ledger.record_failure(
        slot, category=RESPONSE_INVALID, message=str(error),
        details={**authorization, "authorization_sha256": sha_file(authorization_path)},
    )


def role_dispatch_prompt(role: str, request: dict, schema: dict, transport: dict) -> str:
    prompt = (
        "Work only from the role packet below. Do not use tools, inspect files, run programs, or submit a slot. "
        + ("Supply summary and python_source directly as JSON string fields. " if transport == EXECUTOR_SCHEMA
           else "Supply the full role response object as JSON text in the response_json field. ")
        + "Follow this slot contract: " + json.dumps(schema)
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
    return prompt


def _validate_director_development(proposal: dict) -> None:
    try:
        validate_development_protocol(proposal)
    except RuntimeError as exc:
        message = str(exc)
        if not message.startswith(EMPIRICAL_PROTOCOL_WAIT) or message.startswith(DIRECTOR_CORRECTABLE):
            raise
        # A valid Director response can declare a protocol this Supervisor cannot run.
        # Persist it through the normal slot so the engine journals WAIT_PROTOCOL before seed issuance.


def service_slot(
    research_root: Path, status: dict, cli: str, supervisor_args: list[str], *, retry: bool,
    auto_retry_quota: bool = False,
    director_gate: AuthorityGate | None = None,
    authorize_response_repair: bool = False,
    expected_dev_seeds: int | None = None,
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
    recovering_response_repair = (state.get("failure") or {}).get("category") == RESPONSE_INVALID
    if ("failure" in state or (slot / "FAILURE.json").exists()) and not (recovering_rejection or recovering_response_repair):
        raise RuntimeError("INTEGRITY_FAILURE:pending slot already has failure")
    if (slot / "RESULT_CAPSULE.json").is_file():
        if authorize_response_repair:
            raise RuntimeError("INTEGRITY_FAILURE:completed capsule cannot authorize a replacement role")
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
    run_dir = slot / "CODEX_CLI"
    previous = sorted(run_dir.glob("attempt-*"), key=lambda path: int(path.name[8:]))
    if any(int(path.name[8:]) != index for index, path in enumerate(previous, 1)):
        raise RuntimeError("INTEGRITY_FAILURE:Codex attempt sequence gap")
    attempt = previous[-1] if previous else run_dir / "attempt-01"
    transport_file = attempt / "transport_schema.json"
    transport = EXECUTOR_SCHEMA if role == "executor" else ENVELOPE
    recorded = attempt if (attempt / "DISPATCH.json").is_file() else (previous[-2] if len(previous) > 1 else None)
    if recorded:
        transport = load_json(recorded / transport_file.name)
        if transport != ENVELOPE and (role != "executor" or transport != EXECUTOR_SCHEMA):
            raise RuntimeError("INTEGRITY_FAILURE:unrecognized recorded Codex transport")
    if authorize_response_repair and not (attempt / "DISPATCH.json").is_file():
        raise RuntimeError("UNKNOWN_OUTCOME:response repair requires original dispatch evidence")
    prompt = role_dispatch_prompt(role, request, schema, transport)
    run_dir.mkdir(exist_ok=True)
    binding = {"slot_id": slot.name, "request_sha256": job["request_sha256"],
               "intent_sha256": sha_file(slot / "INTENT.json"), "prompt_digest": digest(prompt)}
    stop = research_root / "state/STOP_REQUEST.json"
    turn = None
    if len(previous) > 1 and not (attempt / "DISPATCH.json").exists() and not retry:
        allowed_retry = auto_retry_quota and (attempt / "QUOTA_WAIT.json").is_file()
        if allowed_retry:
            _wait_from_disk(attempt / "QUOTA_WAIT.json", binding, require_receipt=True, require_rejection=True)
        if not allowed_retry:
            raise RuntimeError("CODEX_RETRY_REQUIRES_OPT_IN:pending retry lacks an explicit quota rejection")
    if (attempt / "DISPATCH.json").is_file():
        dispatch = load_json(attempt / "DISPATCH.json")
        if dispatch.get("binding") != binding:
            raise RuntimeError("INTEGRITY_FAILURE:Codex dispatch request drift")
        turn = _read_attempt(attempt)
        category = turn[3]
        if not authorize_response_repair:
            if category in RETRYABLE and retry and len(previous) < 3 and "result" not in state:
                attempt = run_dir / f"attempt-{len(previous) + 1:02d}"
                turn = None
            elif category == "CODEX_QUOTA" and auto_retry_quota and "result" not in state:
                _wait_after_rejected_turn(cli, attempt, binding, stop=stop)
    if not (attempt / "DISPATCH.json").is_file():
        if "result" in state or recovering_rejection or recovering_response_repair:
            raise RuntimeError("INTEGRITY_FAILURE:terminal ledger event without the original Codex evidence")
        if stop.exists():
            raise RuntimeError("STOPPED:stop requested before dispatch")
        if role == "reviewer":
            if "\nExecutorSourceForStaticAuditOnly=" in request["prompt"]:
                raise RuntimeError("INTEGRITY_FAILURE:legacy reviewer packet exposes Executor source")
            proposal_path = research_root / "experiments" / cycle_id / "PROPOSAL.json"
            if proposal_path.is_file():
                proposal = load_json(proposal_path)
                if request.get("source", {}).get("review_kind") is not None:
                    from .partition_runtime import LOCK, make_lock, verify_prereg_request
                    from .preregistration import FACTS_FILE, partition_facts

                    cycle = proposal_path.parent
                    contract = validate_development_protocol(proposal, partition_required=True)
                    lock = load_json(cycle / LOCK)
                    if lock != make_lock(proposal_path, contract):
                        raise RuntimeError("INTEGRITY_FAILURE:partition Reviewer lock differs from the isolated preregistration")
                    facts_path = cycle / FACTS_FILE
                    facts = None
                    if facts_path.is_file():
                        facts = partition_facts(proposal, lock, contract)
                        if load_json(facts_path) != facts:
                            raise RuntimeError("INTEGRITY_FAILURE:partition Reviewer facts differ from the isolated preregistration")
                    verify_prereg_request(request, cycle, proposal, lock, facts)
                elif proposal.get("seed_issuance") and request["prompt"] != blind_research_reviewer_prompt(proposal):
                    raise RuntimeError("INTEGRITY_FAILURE:P18 Reviewer packet differs from the isolated preregistration")
        sandbox = attempt / "sandbox"
        sandbox.mkdir(parents=True, exist_ok=True)
        if any(sandbox.iterdir()):
            raise RuntimeError("INTEGRITY_FAILURE:Codex sandbox must be empty")
        wait_path = attempt / "QUOTA_WAIT.json"
        if wait_path.is_file():
            strict_retry = auto_retry_quota and len(previous) > 1
            wait = _wait_from_disk(wait_path, binding, require_receipt=strict_retry, require_rejection=strict_retry)
            if time.time() < wait.plan["not_before_unix"]:
                raise wait
        try:
            quota = observe_quota(cli, sandbox, stop)
        except CodexQuotaExhausted as exc:
            _save_quota_wait(wait_path, binding, exc)
            raise
        if stop.exists():
            raise RuntimeError("STOPPED:stop requested after quota check")
        timeout = float(job["timeout_seconds"])
        if not math.isfinite(timeout) or not 0 < timeout <= 3600:
            raise RuntimeError("INTEGRITY_FAILURE:invalid slot timeout")
        atomic_write_json(attempt / "transport_schema.json", transport)
        (attempt / "prompt.txt").write_text(prompt, encoding="utf-8", newline="\n")
        atomic_write_json(attempt / "DISPATCH.json", {
            "binding": binding, "source": "codex exec --json", "cli_sha256": sha_file(cli), "quota": quota,
            "created_at": utc_now_iso(),
        })
        launch_turn(cli, attempt, timeout, stop)

    thread_id, answer, usage, category = turn or _read_attempt(attempt)
    if category != "COMPLETED":
        if not (attempt / "OUTCOME_OBSERVATION.json").exists():
            atomic_write_json(attempt / "OUTCOME_OBSERVATION.json", {
                "category": category, "thread_id": thread_id or None, "observed_at": utc_now_iso(),
            })
        if category == "CODEX_QUOTA" and auto_retry_quota:
            _wait_after_rejected_turn(cli, attempt, binding, stop=stop)
        if authorize_response_repair:
            raise RuntimeError("UNKNOWN_OUTCOME:response repair requires the original completed turn")
        raise RuntimeError(f"{category}:slot {slot.name}, attempt evidence kept at {attempt}")
    try:
        raw_response = _decode_response(answer, transport)
    except InvalidCodexResponse as exc:
        assert usage is not None
        _record_response_rejection(
            ledger, slot, attempt, binding, thread_id, answer, usage, exc, authorize=authorize_response_repair,
            expected_dev_seeds=expected_dev_seeds,
        )
        return
    if authorize_response_repair or recovering_response_repair or (attempt / RESPONSE_REJECTION).exists():
        raise RuntimeError("INTEGRITY_FAILURE:response repair does not match a malformed completed response")
    try:
        payload = validate_slot_response(role, request, raw_response)
        if role == "director" and director_gate is not None:
            director_gate.validate_proposal(payload)
            if request.get("source", {}).get("require_development_protocol") and not payload.get("scientific_hold_reason"):
                _validate_director_development(payload)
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


def _replay_protocol_now_supported(cycle: Path | None, status: dict) -> bool:
    if cycle is None or status.get("reason") != "WAIT_PROTOCOL:p18_independent_empirical:unsupported_replay_mapping":
        return False
    try:
        validate_development_protocol(load_json(cycle / "PROPOSAL.json"), partition_required=True)
    except RuntimeError as exc:
        if str(exc).startswith("WAIT_PROTOCOL:"):
            return False
        raise
    return True


def drive(
    research_root: Path, cli: str, supervisor_args: list[str], *, max_cycles: int | None,
    max_turns: int | None, retry: bool, wait_for_quota_reset: bool = False, continuous: bool = False,
    runtime_paths: RuntimePaths | None = None, sync_drive: bool = False, sync_git: bool = False,
    poll_seconds: float = 30.0, isolated_e0_development: bool = False,
    e0_development_root: Path | None = None, e0_review: bool = False, e0_phase3: bool = False,
    e0_publication: bool = False, hypothesis_selection: bool = False,
) -> dict:
    if hypothesis_selection:
        from .hypothesis_selection import drive_held_selection

        if (not continuous or not e0_phase3 or not e0_development_root or runtime_paths is None
                or isolated_e0_development or sync_drive or sync_git or e0_publication):
            raise ValueError("hypothesis selection requires copied Phase 3 custody with external sync disabled")
        return drive_held_selection(research_root, runtime_paths, e0_development_root, cli)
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
    if isolated_e0_development and (not continuous or sync_drive or sync_git
                                    or runtime_paths.research_root.resolve() != research_root.resolve()
                                    or research_root.resolve() == default_runtime_paths().research_root.resolve()):
        raise ValueError("isolated E0 fixture requires a copied runtime and no automatic sync")
    e0_enabled = isolated_e0_development or e0_development_root is not None
    if e0_enabled and (not continuous or runtime_paths.research_root.resolve() != research_root.resolve()):
        raise ValueError("E0 development requires a matching continuous runtime")
    if (e0_review or e0_phase3) and not e0_enabled:
        raise ValueError("E0 review and Phase 3 require the verified development worker")
    isolated_e0_runtime = research_root.resolve() != default_runtime_paths().research_root.resolve()
    if e0_publication and (not e0_phase3 or not e0_review or isolated_e0_runtime or not (sync_git and sync_drive)):
        raise ValueError("E0 publication requires Phase 3 review and both external destinations on the canonical runtime")
    with adapter.host_lock(state_dir / "codex-orchestrator.lock"):
        initial_count = load_json(status_path).get("completed_cycles", 0)
        turns = 0
        completed = 0
        status = load_json(status_path)
        program = ResearchProgramSupervisor(runtime_paths) if continuous and runtime_paths is not None else None

        def report(label: str, *, running: bool = False, **details: Any) -> dict:
            data = {"status": label, "running": running, "pid": os.getpid(), "updated_at": utc_now_iso(),
                    "completed_this_run": completed, "processed_slots": turns, **details}
            atomic_write_json(state_dir / "CODEX_DRIVER_STATUS.json", data)
            if program:
                if label == "STOPPED" and stop.exists():
                    program_state, stop_details = stop_state(stop)
                    program.report(status, data, state=program_state, **stop_details)
                else:
                    selection_details = {k: data[k] for k in ("hypothesis_selection",) if k in data}
                    program.report(status, data, **selection_details)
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
                    if program is None or status.get("status") != "SCIENTIFIC_HOLD":
                        check_scientific_hold(research_root, cycle.name)

                state = status.get("status")
                if e0_enabled:
                    from .e0_development_fixture import CYCLE_ID

                    if state != "SCIENTIFIC_HOLD" or cycle is None or cycle.name != CYCLE_ID:
                        raise RuntimeError("WAIT_PROTOCOL:isolated E0 fixture requires the exact held experiment")
                if continuous and state in {"UNKNOWN_OUTCOME", "INTEGRITY_FAILURE", "FORBIDDEN_OPERATION",
                                           "WAIT_AUTHORITY", "PAID_GATE_BLOCKED", "ORDINARY_USAGE_DENIED"}:
                    return report(state, reason=status.get("reason"))
                if runtime_paths is not None and (continuous or (cycle and (cycle / SUCCESSION_FILE).is_file())):
                    require_continuous_authority(runtime_paths)
                    if state in {"AWAITING_AGENT_TURN", "SUCCESSOR_READY", "WAIT_PROTOCOL"} or (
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
                                    if str(exc).startswith(("INTEGRITY_FAILURE:", "UNKNOWN_OUTCOME:")) or not continuous:
                                        raise
                                    if program:
                                        program.maintenance(status)
                                    report("WAIT_BACKUP", running=True, reason=str(exc))
                                    # Keep the cycle boundary pending and try the same backup.
                                    state = "WAIT_BACKUP"
                                else:
                                    if program and not stop.exists():
                                        program.maintenance(status, resumed=True)
                        if state == "WAIT_BACKUP":
                            time.sleep(poll_seconds)
                            continue
                if max_cycles is not None and completed >= max_cycles:
                    return report("COMPLETE")
                if program and cycle and (
                    state == "SCIENTIFIC_HOLD" or
                    (state == "WAIT_PROTOCOL" and not _replay_protocol_now_supported(cycle, status))
                ):
                    if e0_enabled:
                        action = program.advance(status, cycle, require_existing_development=True)
                    else:
                        action = program.advance(status, cycle)
                    if action and action.get("seed_audit_task"):
                        if action["queue_appended"]:
                            # Re-enter the backup gate with the append-only development event.
                            continue
                        task = action["seed_audit_task"]
                        if max_turns is not None and turns >= max_turns:
                            return report("TURN_LIMIT")
                        report("SEED_AUDIT_REVIEW", running=True, development_task_id=task["task_id"])
                        try:
                            service_review(research_root, task, action["excluded_threads"], cli)
                        except CodexQuotaExhausted as exc:
                            report("WAIT_RESET", running=True, auto_resume=exc.plan, development_task_id=task["task_id"])
                            while not stop.exists() and (remaining := exc.plan["not_before_unix"] - time.time()) > 0:
                                time.sleep(min(remaining, 2.0))
                        else:
                            turns += 1
                        continue
                    if action and action.get("seed_audit_rejected"):
                        return report("WAIT_PROTOCOL", reason="Independent seed audit rejected the engineering contract",
                                      development_task_id=action["task_id"])
                    if action and action.get("protocol_wait_reason"):
                        if stop.exists():
                            return report("STOPPED")
                        if e0_enabled and action.get("development_task_id"):
                            def progress(phase):
                                return report(phase["status"], running=True, development_task_id=phase["task_id"],
                                              execution_authorized=False)

                            try:
                                options = {"development_root": e0_development_root,
                                           "reviewer_cli": cli if e0_review else None}
                                if e0_phase3:
                                    from .e0_phase3_development import run_phase3

                                    development = run_phase3(runtime_paths, action, stop, progress,
                                                             isolated_validation=isolated_e0_runtime,
                                                             sync_git=e0_publication, sync_drive=e0_publication, **options)
                                else:
                                    from .e0_development_fixture import run_development

                                    development = run_development(runtime_paths, action, stop, progress, **options)
                            except CodexQuotaExhausted as exc:
                                development = {"status": "INDEPENDENT_REVIEW_WAIT_RESET", "auto_resume": exc.plan}
                            except RuntimeError as exc:
                                if not str(exc).startswith("WAIT_RESOURCE:"):
                                    raise
                                development = {"status": "DEVELOPMENT_WAIT_RESOURCE", "reason": str(exc)}
                            action = {**action, "isolated_development": development}
                        if stop.exists():
                            return report("STOPPED")
                        return report(state, reason=status.get("reason"), verified_protocol_wait=True, **action)
                    if action:
                        data = report("PROGRAM_SUCCESSOR_READY", running=True, reason=action["transition_reason"])
                        task_id = action.get("development_task_id")
                        if task_id:
                            program.report(status, data, state="PROGRAM_DEVELOPMENT_QUEUED",
                                           development_task_id=task_id, development_stage="AWAITING_INDEPENDENT_CONTRACT_VALIDATION",
                                           successor_cycle_id=action["successor_cycle_id"])
                        continue
                    return report(state, reason=status.get("reason"))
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
                    pending_dir = Path(status["pending_slot"]["slot_dir"])
                    if (
                        continuous and (sync_drive or sync_git)
                        and (pending_dir / "RESULT_CAPSULE.json").is_file()
                        and not (state_dir / "backup-receipts" / f"ROLE_REPAIR_{pending_dir.name}_RECEIVED.json").is_file()
                    ):
                        packet = load_json(pending_dir / "REQUEST.json")
                        succession_file = cycle / SUCCESSION_FILE if cycle else None
                        protocol_successor = (succession_file and succession_file.is_file()
                                              and load_json(succession_file)["schema"] in PROTOCOL_SUCCESSIONS)
                        if packet.get("response_repair_of") or protocol_successor:
                            # Verify a durable backup before the controller consumes the capsule.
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
                next_boundaries = {"AWAITING_AGENT_TURN", "COMPLETED_MAX_CYCLES", "WAIT_PROTOCOL"}
                if program:
                    next_boundaries.add("SCIENTIFIC_HOLD")
                if outcome not in next_boundaries:
                    return report(outcome, reason=daemon.get("reason"))
        except (OSError, ValueError, RuntimeError) as exc:
            category = str(exc).split(":", 1)[0]
            if category == "STOPPED" and program:
                return report("STOPPED", reason=str(exc))
            extra = {"pending_slot": status.get("pending_slot")} if category in {RESPONSE_INVALID, "UNKNOWN_OUTCOME"} else {}
            report(category, reason=str(exc), **extra)
            raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-root", type=Path, default=default_runtime_paths().research_root)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--continuous", action="store_true", help="Run under the active grant until stopped or blocked")
    parser.add_argument("--max-cycles", type=int)
    parser.add_argument("--max-turns", type=int)
    parser.add_argument("--retry-confirmed-failure", action="store_true")
    parser.add_argument("--authorize-response-repair", metavar="SLOT_ID",
                        help="Authorize one repair slot for a completed, rejected response without dispatching a turn")
    parser.add_argument("--expected-dev-seeds", type=int, metavar="COUNT",
                        help="Pin the documented expected dev seed count during repair authorization")
    parser.add_argument("--wait-for-quota-reset", action="store_true")
    parser.add_argument("--no-auto-sync-drive", action="store_true")
    parser.add_argument("--no-auto-git-backup", action="store_true")
    parser.add_argument("--isolated-e0-development", action="store_true",
                        help="Run the fixed synthetic E0 fixture in a disposable copied research root")
    parser.add_argument("--e0-development-root", type=Path,
                        help="Enable the E0 worker with a separate persistent development root")
    parser.add_argument("--e0-phase3", action="store_true",
                        help="Continue the frozen production E0 development task with the Phase 3 contract")
    parser.add_argument("--e0-review", action="store_true",
                        help="Request a separate Codex Reviewer turn for sealed synthetic E0 evidence")
    parser.add_argument("--e0-publication", action="store_true",
                        help="Publish sealed Phase 3 evidence to the existing GitHub and Drive destinations")
    parser.add_argument("--hypothesis-selection", action="store_true",
                        help="Evaluate hypotheses on a copied held runtime using verified development evidence")
    args = parser.parse_args(argv)
    if any(limit is not None and limit <= 0 for limit in (args.max_cycles, args.max_turns)):
        parser.error("limits must be positive")
    if args.expected_dev_seeds is not None and (not args.authorize_response_repair or args.expected_dev_seeds < 1):
        parser.error("--expected-dev-seeds requires a positive count and --authorize-response-repair")
    if args.authorize_response_repair and (args.continuous or args.retry_confirmed_failure):
        parser.error("response repair authorization is a separate operation")
    if args.continuous and args.retry_confirmed_failure:
        parser.error("unattended mode only retries confirmed quota rejections with a verified reset")
    max_cycles = args.max_cycles if args.continuous or args.max_cycles is not None else 1
    max_turns = args.max_turns if args.continuous or args.max_turns is not None else 8
    if args.hypothesis_selection and args.research_root.absolute() != args.research_root.resolve():
        parser.error("--hypothesis-selection rejects redirected research roots")
    root = args.research_root.resolve()
    canonical_root = default_runtime_paths().research_root.resolve()
    if root != canonical_root:
        if root.parent == canonical_root.parent:
            parser.error("an alternate research root must have a separate parent for broker and workspaces")
        if not (args.no_auto_sync_drive and args.no_auto_git_backup):
            parser.error("an alternate research root requires --no-auto-sync-drive and --no-auto-git-backup")
    if args.isolated_e0_development and (root == canonical_root or not args.continuous
                                        or args.authorize_response_repair
                                        or not args.no_auto_sync_drive or not args.no_auto_git_backup):
        parser.error("--isolated-e0-development requires --continuous on an alternate root with no auto-sync")
    if args.e0_development_root and (not args.continuous or args.authorize_response_repair):
        parser.error("--e0-development-root requires --continuous")
    if (args.e0_review or args.e0_phase3) and not (args.isolated_e0_development or args.e0_development_root):
        parser.error("--e0-review and --e0-phase3 require an E0 development root")
    if args.e0_publication and (root != canonical_root or not args.e0_phase3 or not args.e0_review
                                or args.no_auto_sync_drive or args.no_auto_git_backup):
        parser.error("--e0-publication requires canonical Phase 3 review with both backups enabled")
    if args.hypothesis_selection and (root == canonical_root or not args.e0_phase3 or not args.e0_development_root):
        parser.error("--hypothesis-selection requires a copied Phase 3 runtime and separate development evidence")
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
        if args.authorize_response_repair:
            with get_platform_adapter().host_lock(root / "state/codex-orchestrator.lock"), (
                get_platform_adapter().host_lock(root / "state/controller.lock")
            ):
                require_continuous_authority(paths)
                status = load_json(root / "state/STATUS.json")
                if (status.get("status") != "AWAITING_AGENT_TURN"
                        or (status.get("pending_slot") or {}).get("slot_id") != args.authorize_response_repair):
                    raise RuntimeError("INTEGRITY_FAILURE:repair slot is not the current pending turn")
                service_slot(
                    root, status, cli, supervisor_args, retry=False, authorize_response_repair=True,
                    expected_dev_seeds=args.expected_dev_seeds,
                )
            print(json.dumps({"status": "RESPONSE_REPAIR_AUTHORIZED", "slot_id": args.authorize_response_repair}))
            return 0
        result = drive(
            root, cli, supervisor_args, max_cycles=max_cycles, max_turns=max_turns,
            retry=args.retry_confirmed_failure, wait_for_quota_reset=args.wait_for_quota_reset,
            continuous=args.continuous, runtime_paths=paths,
            sync_drive=not args.no_auto_sync_drive, sync_git=not args.no_auto_git_backup,
            isolated_e0_development=args.isolated_e0_development,
            e0_development_root=args.e0_development_root, e0_review=args.e0_review, e0_phase3=args.e0_phase3,
            e0_publication=args.e0_publication,
            hypothesis_selection=args.hypothesis_selection,
        )
        print(json.dumps(result))
    except (OSError, ValueError, RuntimeError) as exc:
        print(json.dumps({"status": str(exc).split(":", 1)[0], "reason": str(exc)}))
        return 0 if args.continuous and str(exc).split(":", 1)[0] in {RESPONSE_INVALID, "UNKNOWN_OUTCOME"} else 1
    return 0 if result["status"] in {"COMPLETE", "TURN_LIMIT", "STOPPED"} or (
        args.continuous and (
            result["status"] in {RESPONSE_INVALID, "UNKNOWN_OUTCOME"}
            or (result["status"] in {"SCIENTIFIC_HOLD", "WAIT_PROTOCOL"}
                and result.get("verified_protocol_wait") is True)
        )
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
