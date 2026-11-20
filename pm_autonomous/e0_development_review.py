"""Bind a separate Codex Reviewer turn to the sealed E0 evidence."""
from pathlib import Path
import re

from .core import digest, load_json, sha_file, utc_now_iso
from .e0_development_fixture import check_stop, create_or_verify, require
from .slots import PM_ROLE_SCHEMAS, RoleSlotLedger


VERDICTS = {"PASS", "NEEDS_MORE_EVIDENCE", "REJECT"}


def independent_review(point: Path, task: dict, result: dict, stop: Path, cli: str | None):
    from .codex_orchestrator import (
        ENVELOPE, _decode_response, _read_attempt, launch_turn, observe_quota, role_dispatch_prompt,
    )

    binding = {"task_id": task["task_id"], "intent_sha256": digest(task),
               "review_input_sha256": sha_file(point / "review.json"),
               "raw_measurement_sha256": sha_file(point / "measure.json"),
               "ledger_sha256": sha_file(point / "events.jsonl")}
    summary = {k: v for k, v in result.items() if k != "qualification_events"}
    raw = load_json(point / "measure.json")["result"]
    pairs = []
    for i in range(8):
        a = raw["episodes"][f"{i}-A"]
        question = a[2]["payload"]["selected"]
        pairs.append({"index": i, "origin": question["source"], "question_id": question["id"],
                      "question_intervention": question["interventions"], "state": a[1]["payload"]["state_sha256"],
                      "core_policy_input_sha256": a[4]["payload"]["policy_input_sha256"],
                      "actions": {arm: raw["episodes"][f"{i}-{arm}"][4]["payload"]["action"] for arm in "ABCDEF"}})
    scoring = []
    for episode, events in result["qualification_events"].items():
        if not events[0]["payload"]["verified"]:
            continue
        rule = raw["episodes"][episode][-1]["payload"]["candidate"]["rule"]
        a, t = rule["action"], rule["target"]
        rows = next(row for row in raw["qualification_inputs"] if row["episode"] == episode)
        def outcomes(samples):
            return [[r["observation"][rule["sensor"]], r["truth"][t],
                     r["deny"]["predictions"]["routed"][a][t], r["allow"]["predictions"]["routed"][a][t],
                     r["deny"]["action"], r["allow"]["action"]] for r in samples]
        scoring.append({"episode": episode, "rule": rule, "heldout": outcomes(rows["heldout"]),
                        "reuse": outcomes(rows["reuse_pairs"])})
    prompt = (
        "Independently review synthetic ProtoMind E0 instrumentation. You are separate from development. "
        "Return verdict PASS, NEEDS_MORE_EVIDENCE, or REJECT. Address actual Core question generation, "
        "action effects, independent rule verification, paired reuse effects, whether random or direct error "
        "explains the result, and independent recalculation. Treat these as engineering observations. "
        "There is no authority to approve the scientific contract or release the hold. "
        "Use the literal python_source 'pass' because the response is a receipt, not executable reviewer code. "
        "Scoring rows contain sensor, truth, blocked prediction, allowed prediction, blocked action and allowed action. "
        "Qualification requires a positive formation comparison, both sides of the cut, and mean heldout MSE gain "
        "over 0.0025. Paired reuse uses new observations. "
        f"Evidence binding {binding!r}. Recomputed summary {summary!r}. "
        f"Paired question and action rows {pairs!r}. Verified per-candidate scoring rows {scoring!r}."
    )
    packet = {"prompt": prompt, "source": binding}
    dispatch_prompt = role_dispatch_prompt("reviewer", packet, PM_ROLE_SCHEMAS["reviewer"], ENVELOPE)
    receipt = point / "INDEPENDENT_REVIEW.json"
    slots = RoleSlotLedger(point)
    index = point / "REVIEWER_SLOT.json"
    existing = list(slots.slots_dir.iterdir()) if slots.slots_dir.is_dir() else []
    if not index.exists() and not existing:
        require(not receipt.exists(), "unbound reviewer receipt")
        if cli is None:
            return None
        check_stop(stop)
        slot = slots.allocate(cycle_id=task["task_id"], role="reviewer", request=packet,
                              provenance={"scope": "E0_SYNTHETIC_DEVELOPMENT", **binding})
        existing = [slot]
    require(len(existing) == 1 and re.fullmatch("[0-9a-f]{32}", existing[0].name), "reviewer slot ambiguity")
    slot = existing[0]
    job = slots.verify_slot_binding(slot)
    require(job["role"] == "reviewer" and job["cycle_id"] == task["task_id"] and
            job["provenance"] == {"scope": "E0_SYNTHETIC_DEVELOPMENT", **binding} and
            load_json(slot / "REQUEST.json") == {"schema": "pm_role_request_v2", "role": "reviewer", **packet},
            "reviewer packet drift")
    create_or_verify(index, {"slot_id": slot.name, **binding})
    state = slots.snapshot(slot)
    attempt = slot / "CODEX_CLI/attempt-01"
    dispatch = attempt / "DISPATCH.json"
    prompt_path = attempt / "prompt.txt"
    if not dispatch.exists():
        require(not receipt.exists() and not (attempt / "events.jsonl").exists() and not state.get("result"),
                "missing reviewer dispatch")
        if cli is None:
            return None
        check_stop(stop)
        sandbox = attempt / "sandbox"
        sandbox.mkdir(parents=True, exist_ok=True)
        require(not any(sandbox.iterdir()), "review sandbox is not empty")
        quota = observe_quota(cli, sandbox)
        check_stop(stop)
        if state.get("intent"):
            slots.verify_intent(slot, state)
        else:
            slots.claim_intent(slot, execution_mode="E0_INDEPENDENT_CODEX_REVIEW")
        create_or_verify(attempt / "transport_schema.json", ENVELOPE)
        if not prompt_path.exists():
            prompt_path.write_bytes(dispatch_prompt.encode("utf-8"))
        require(prompt_path.read_bytes() == dispatch_prompt.encode("utf-8"), "review prompt drift")
        create_or_verify(dispatch, {"binding": binding, "quota": quota, "slot_id": slot.name,
                                    "prompt_sha256": sha_file(prompt_path), "created_at": utc_now_iso()})
        launch_turn(cli, attempt, 180, stop)

    dispatch_body = load_json(dispatch)
    quota = dispatch_body["quota"]
    credits = quota["credits"]
    slots.verify_intent(slot, slots.snapshot(slot))
    require(dispatch_body["binding"] == binding and dispatch_body["slot_id"] == slot.name
            and dispatch_body["prompt_sha256"] == sha_file(prompt_path)
            and prompt_path.read_bytes() == dispatch_prompt.encode("utf-8")
            and load_json(attempt / "transport_schema.json") == ENVELOPE
            and quota["source"] == "codex_app_server:account/rateLimits/read"
            and quota["spend_control_reached"] is False and credits["hasCredits"] is False
            and credits["unlimited"] is False and str(credits["balance"]) in {"0", "0.0", "0.00"},
            "reviewer transport or billing drift")
    exit_path = attempt / "PROCESS_EXIT.json"
    if not exit_path.is_file():
        require(not receipt.exists() and not state.get("result"), "review receipt without exit proof")
        return None
    thread, answer, usage, category = _read_attempt(attempt)
    require(category == "COMPLETED" and isinstance(thread, str) and bool(thread) and bool(usage),
            "reviewer has no completed independent turn")
    response = _decode_response(answer, ENVELOPE)
    require(set(response) == set(PM_ROLE_SCHEMAS["reviewer"]["required"])
            and response["verdict"] in VERDICTS and response["python_source"].strip() == "pass"
            and isinstance(response["next_question"], str) and response["next_question"].strip()
            and all(isinstance(response[key], (str, list, dict)) and response[key]
                    for key in ("findings", "limitations")),
            "unexpected reviewer response")
    check_stop(stop)
    if (slot / "RESULT_CAPSULE.json").is_file():
        capsule = slots.load_verified_result(slot)
    else:
        capsule = slots.commit_result(slot, response=response, thread_id=thread,
                                      execution_provenance="LIVE_CODEX_SLOT_AGENT")
    require(capsule["thread_id"] == thread and capsule["response"] == response, "reviewer capsule drift")
    outcome = {**binding, "verdict": response["verdict"], "thread_id": thread, "response": response,
               "slot_id": slot.name, "usage": usage, "capsule_sha256": sha_file(slot / "RESULT_CAPSULE.json"),
               "dispatch_sha256": sha_file(dispatch), "events_sha256": sha_file(attempt / "events.jsonl"),
               "process_exit_sha256": sha_file(exit_path), "execution_authorized": False}
    create_or_verify(receipt, outcome)
    return outcome
