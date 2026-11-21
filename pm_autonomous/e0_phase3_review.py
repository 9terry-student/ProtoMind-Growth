"""Submit Phase 3 synthetic evidence through the existing read-only Reviewer transport."""
from datetime import datetime
from pathlib import Path
import re
import time

from .adapters import get_platform_adapter
from .core import digest, load_json, once_write_json, sha_file, utc_now_iso
from .e0_development_fixture import check_stop, require
from .seed_audit_job import _attempts, _dispatch_evidence
from .slots import PM_ROLE_SCHEMAS


def native_start(attempt):
    path = attempt / "SPAWN_INTENT.json"
    if not path.is_file():
        return None
    body = load_json(path)
    require(isinstance(body, dict) and body.get("status") in {"STARTING", "NATIVE_CREATION_FAILED"},
            "invalid native Reviewer start state")
    keys = {"status", "start", "attempt", "dispatch_sha256", "prompt_sha256"}
    if body["status"] == "NATIVE_CREATION_FAILED":
        keys.add("error_type")
        error = body.get("error_type")
        require(isinstance(error, str) and re.fullmatch("[A-Za-z]+Error", error),
                "invalid native Reviewer creation error")
    require(body.keys() == keys and body["attempt"] == attempt.name
            and body["dispatch_sha256"] == sha_file(attempt / "DISPATCH.json")
            and body["prompt_sha256"] == sha_file(attempt / "prompt.txt")
            and isinstance(body["start"], str), "native Reviewer start binding")
    try:
        require(datetime.fromisoformat(body["start"]).utcoffset() is not None, "untimed native Reviewer start")
    except ValueError as exc:
        raise RuntimeError("INTEGRITY_FAILURE:invalid Reviewer start timestamp") from exc
    return body


def verify_native_exit(attempt):
    body = native_start(attempt)
    exit_path = attempt / "PROCESS_EXIT.json"
    start = attempt / "SPAWN_INTENT.json"
    require(body and body["status"] == "STARTING" and exit_path.is_file(), "missing native Reviewer start or exit")
    require(load_json(exit_path).get("spawn_sha256") == sha_file(start), "Reviewer exit not bound to native start")


def review_phase3(point: Path, job: dict, stop: Path, cli: str | None):
    from .codex_orchestrator import (
        ENVELOPE, CodexQuotaExhausted, _decode_response, _save_quota_wait, _wait_after_rejected_turn,
        _wait_from_disk, launch_turn, observe_quota, role_dispatch_prompt,
    )

    from .e0_phase3_development import stop_boundary

    check_stop(stop)
    adapter = get_platform_adapter()
    measurement = load_json(point / "MEASUREMENT.json")
    binding = {"task_id": job["task_id"], "intent_sha256": digest(job),
               "measurement_sha256": sha_file(point / "MEASUREMENT.json")}
    summary = measurement["summary"]
    recalculate = summary["status"] == "RECALCULATED"
    rows, qualification_rows, access_rows = [], [], []
    if recalculate:
        qualification = load_json(point / "qualify.json")["result"]
        for episode in qualification["episodes"]:
            passed = [item for item in episode["reviewed"] if item["verified"]]
            rows.append([episode["index"], episode["arm"], episode["action"],
                         [item["rule_sha256"] for item in passed]])
            for item in passed:
                qualification_rows.append([episode["index"], episode["arm"], item["rule_sha256"],
                                           item["formation_gain"],
                                           [[case["seed"], case["side"], case["gain"]] for case in item["heldout"]]])
        replay = load_json(point / "replay.json")["result"]
        access_rows = [[item["rule_sha256"], item["seed"], item["deny_action"], item["allow_action"], item["gain"]]
                       for item in replay["reuse_rows"]]
    review_summary = {k: v for k, v in summary.items() if k not in
                      {"action_difference_from_A", "endpoint_positive_by_arm", "endpoint_differences_from_A"}}
    recount = (
        "In findings, return an object with exactly paired_action_differences, endpoint_positive_by_arm and "
        "independent_assessment. The first two are integer-valued objects by arm, with A excluded only from "
        "paired_action_differences. Calculate both independently from the supplied rows and record your "
        "assessment of the science in the third field. Count a positive endpoint once per (index, arm) if "
        "any independently verified rule has a reuse row with different actions and gain over 0.0025. "
        if recalculate else "Report the documented failure and check that no scientific conclusion follows. "
    )
    request = {
        "source": binding,
        "prompt": (
            "Independently audit the fixed synthetic E0 Phase 3 development evidence. "
            "Require no execution authority and return python_source equal to pass. "
            "Episode rows contain pair index, arm, action and full verified-rule hashes. Qualification rows "
            "contain the episode, full hash, formation gain, and held-out seed/side/gain rows. "
            "Access rows contain rule hash, new seed, deny action, allow action and same-action MSE gain. "
            "Independently assess the limits of the design. "
            "A_FORM changes wording/order. A_CONTENT changes the competing forecast with the intervention fixed. "
            "Prior Phase 2 A/F actions matched for all eight observations. "
            "Phase 3 uses a separate structural checker and public synthetic inputs only. "
            "The candidate formal endpoint is a verified rule that changes action and improves same-action MSE "
            "by more than 0.0025 on new data under controlled access. Three comparisons use exact McNemar and Holm. "
            "The plan assumes 240 complete independent pairs and discordance probabilities 0.25/0.05. "
            "Assess evidence for semantic contribution, natural reuse, baseline superiority and force of inference. "
            "Return NEEDS_MORE_EVIDENCE when the formal claims remain unconfirmed. "
            f"{recount} Sealed stage hashes: {measurement['stage_receipts']!r}. Other findings: {review_summary!r}. "
            f"Episode rows: {rows!r}. Qualification rows: {qualification_rows!r}. Access rows: {access_rows!r}."
        ),
    }
    prompt = role_dispatch_prompt("reviewer", request, PM_ROLE_SCHEMAS["reviewer"], ENVELOPE)
    directory = point / "reviewer"
    attempts = _attempts(directory)
    receipt = point / "INDEPENDENT_REVIEW.json"
    for index, attempt in enumerate(attempts, 1):
        if index > 1:
            _wait_from_disk(attempt / "QUOTA_WAIT.json", binding, require_receipt=True, require_rejection=True)
        if index < len(attempts):
            verify_native_exit(attempt)
            require(_dispatch_evidence(attempt, binding, prompt)[3] == "CODEX_QUOTA",
                    "review retry lacks completed quota rejection")
    attempt = attempts[-1] if attempts else directory / "attempt-01"
    dispatch = attempt / "DISPATCH.json"
    fresh = not dispatch.is_file()
    if fresh:
        launch_proof = ("events.jsonl", "stderr.log", "SPAWN_INTENT.json", "PROCESS_EXIT.json")
        require(not receipt.exists() and not any((attempt / name).exists() for name in launch_proof),
                "unbound Phase 3 review")
        if cli is None:
            return None
        sandbox = attempt / "sandbox"
        sandbox.mkdir(parents=True, exist_ok=True)
        require(not any(sandbox.iterdir()), "reviewer sandbox has content")
        wait = attempt / "QUOTA_WAIT.json"
        if wait.exists():
            pending = _wait_from_disk(wait, binding, require_receipt=True)
            if time.time() < pending.plan["not_before_unix"]:
                raise pending
        try:
            quota = observe_quota(cli, sandbox, stop)
        except CodexQuotaExhausted as exc:
            _save_quota_wait(wait, binding, exc)
            raise
        with stop_boundary(adapter, stop):
            once_write_json(attempt / "transport_schema.json", ENVELOPE)
            (attempt / "prompt.txt").write_bytes(prompt.encode("utf-8"))
            once_write_json(dispatch, {"binding": binding, "quota": quota, "cli_sha256": sha_file(cli),
                                       "prompt_sha256": sha_file(attempt / "prompt.txt"), "created_at": utc_now_iso()})
    streams = (attempt / "events.jsonl", attempt / "stderr.log")
    start = attempt / "SPAWN_INTENT.json"
    spawn = native_start(attempt)
    unstarted = not (attempt / "PROCESS_EXIT.json").exists() and (
        spawn is None or spawn["status"] == "NATIVE_CREATION_FAILED")
    if unstarted:
        require(all(not path.exists() or path.stat().st_size == 0 for path in streams),
                "nonempty stream without a successful Reviewer spawn")
    if unstarted:
        require(not receipt.exists(), "review receipt without a launch")
        _dispatch_evidence(attempt, binding, prompt, require_exit=False)
        if cli is None:
            return None
        require(load_json(dispatch)["cli_sha256"] == sha_file(cli), "reviewer executable changed before launch")
        if not fresh:
            observe_quota(cli, attempt / "sandbox", stop)
        with stop_boundary(adapter, stop):
            # Streams are opened before the spawn marker. Empty preparations can be recreated safely.
            # A confirmed Popen failure is also known to have created no child.
            for path in (*streams, start):
                path.unlink(missing_ok=True)
        launch_turn(cli, attempt, 210, stop, start_guard=lambda: stop_boundary(adapter, stop))
    if start.exists() and not (attempt / "PROCESS_EXIT.json").is_file():
        raise RuntimeError("UNKNOWN_OUTCOME:Reviewer may have started and has no confirmed process exit")
    verify_native_exit(attempt)
    thread, answer, usage, category = _dispatch_evidence(attempt, binding, prompt)
    require(load_json(dispatch)["prompt_sha256"] == sha_file(attempt / "prompt.txt"), "review prompt digest")
    if category == "CODEX_QUOTA" and not receipt.exists() and cli is not None:
        if len(attempts) >= 3:
            raise RuntimeError("WAIT_PROTOCOL:Phase 3 Reviewer exhausted its confirmed retry bound")
        _wait_after_rejected_turn(cli, attempt, binding, stop=stop)
    if category != "COMPLETED":
        raise RuntimeError(f"{category}:Phase 3 Reviewer dispatch has no completed answer")
    response = _decode_response(answer, ENVELOPE)
    require(set(response) == set(PM_ROLE_SCHEMAS["reviewer"]["required"])
            and isinstance(thread, str) and thread and thread != job["predecessor"]["review_thread"] and usage
            and response["verdict"] in {"PASS", "NEEDS_MORE_EVIDENCE", "REJECT"}
            and response["python_source"] == "pass"
            and isinstance(response["next_question"], str) and response["next_question"].strip()
            and all(isinstance(response[key], (str, list, dict)) and response[key]
                    for key in ("findings", "limitations")), "Phase 3 reviewer output or independence")
    recount_status = "NOT_APPLICABLE"
    if recalculate:
        findings = response["findings"]
        keys = {"paired_action_differences", "endpoint_positive_by_arm", "independent_assessment"}
        require(isinstance(findings, dict) and set(findings) == keys
                and isinstance(findings["independent_assessment"], str) and findings["independent_assessment"].strip(),
                "missing independent Reviewer recount")
        matches = (digest(findings["paired_action_differences"]) == digest(summary["action_difference_from_A"])
                   and digest(findings["endpoint_positive_by_arm"]) == digest(summary["endpoint_positive_by_arm"]))
        recount_status = "AGREED" if matches else "INDEPENDENT_REVIEW_MISMATCH"
    output = {"schema": "pm_e0_phase3_independent_review_v1", **binding, "thread_id": thread, "usage": usage,
              "recount_status": recount_status, "response": response, "dispatch_sha256": sha_file(dispatch),
              "verdict": "REJECT" if recount_status == "INDEPENDENT_REVIEW_MISMATCH" else response["verdict"],
              "events_sha256": sha_file(attempt / "events.jsonl"), "spawn_sha256": sha_file(start),
              "process_exit_sha256": sha_file(attempt / "PROCESS_EXIT.json"), "execution_authorized": False}
    with stop_boundary(adapter, stop):
        once_write_json(receipt, output)
    return output
