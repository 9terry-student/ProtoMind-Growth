"""Synthetic execution of one verified E0 development task in a copied runtime."""

from pathlib import Path
from subprocess import TimeoutExpired

from .adapters import get_platform_adapter
from .core import atomic_write_json, digest, load_json, once_write_json, sha_file
from .isolation import run_isolated_source
from .seed_audit_job import job_dir
from .supervisor import default_runtime_paths


CYCLE_ID = "ag-1acbffce20092ea8"
TASK_ID = "dev-72360ed7061ab312d131a641"
CONTRACT = "pm_e0_self_inquiry_v1"
FIXTURE = "pm_e0_measurement_fixture_v1"
WORKER = "E0_SYNTHETIC_CONTRACT_VALIDATOR"
SOURCE = Path(__file__).with_name("e0_fixture_policy.py")
SCHEMA = "pm_e0_isolated_development_v1"
NEEDS_MORE_EVIDENCE = "NEEDS_MORE_EVIDENCE"


def _require(condition, reason):
    if not condition:
        raise RuntimeError(f"INTEGRITY_FAILURE:E0 fixture:{reason}")


def run_development(paths, selection, stop, progress):
    """Use the existing driver selection and the CPU isolation adapter on public data."""
    root = paths.research_root.resolve()
    canonical = default_runtime_paths().research_root.resolve()
    _require(root != canonical and root.parent != canonical.parent and not root.is_relative_to(canonical.parent / "research"),
             "development runtime must be a disposable copy")
    task = load_json(root / "program/development" / f"{TASK_ID}.json")
    _require(selection.get("development_task_id") == task.get("task_id") == TASK_ID
             and selection.get("development_task_sha256") == digest(task)
             and selection.get("development_contract") == task.get("contract") == CONTRACT
             and selection.get("execution_authorized") is task.get("execution_authorized") is False
             and task.get("scope") == "ISOLATED_ENGINEERING_ONLY", "unauthorized task")
    point = job_dir(root, task)
    _require(not point.exists() or not any(p.is_symlink() for p in point.rglob("*")),
             "development artifact symlink")
    adapter = get_platform_adapter()
    source = SOURCE.read_text(encoding="utf-8")
    binding = {"schema": SCHEMA, "task_id": TASK_ID, "task_sha256": digest(task), "fixture": FIXTURE,
               "worker": WORKER, "policy_sha256": sha_file(SOURCE), "validator_sha256": sha_file(__file__),
               "execution_authorized": False}
    state_path = point / "STATE.json"
    validation = point / "VALIDATION.json"

    def check_stop():
        if stop.exists():
            raise RuntimeError("STOPPED:stop requested before E0 fixture stage")

    def stage(state):
        receipt = {**binding, "status": state}
        atomic_write_json(state_path, receipt)
        progress(receipt)

    def artifact_hashes():
        cpu = point / "cpu"
        return {p.relative_to(cpu).as_posix(): sha_file(p) for p in sorted(cpu.rglob("*")) if p.is_file()}

    def run(label, packet):
        check_stop()
        work = point / "cpu" / label
        input_path = work / "PUBLIC_INPUT.json"
        output_path = work / "RESULT.json"
        once_write_json(input_path, packet)
        output = run_isolated_source(source=source, input_path=input_path, output_path=output_path,
                                     work_dir=work, adapter=adapter, timeout=5)
        return output["result"], sha_file(input_path)

    with adapter.host_lock(point / "development.lock"):
        check_stop()
        once_write_json(point / "TASK.json", binding)
        if validation.is_file():
            evidence = load_json(validation)
            _require(all(evidence.get(key) == value for key, value in binding.items())
                     and evidence.get("verdict") == NEEDS_MORE_EVIDENCE
                     and evidence.get("evidence_sha256") == digest(evidence["events"])
                     and evidence.get("cpu_artifacts") == artifact_hashes(), "completed fixture evidence drift")
        else:
            stage("DEVELOPMENT_WORKER_SELECTED")
            stage("DEVELOPMENT_RUNNING")
            try:
                events = _exercise(run)
            except TimeoutExpired as exc:
                stage("DEVELOPMENT_FIXTURE_TIMEOUT")
                raise RuntimeError("WAIT_RESOURCE:synthetic E0 policy timed out") from exc
            check_stop()
            evidence = {**binding, "events": events, "evidence_sha256": digest(events),
                        "cpu_artifacts": artifact_hashes(), "verdict": NEEDS_MORE_EVIDENCE,
                        "review_status": "INDEPENDENT_REVIEW_PENDING",
                        "official_seeds_issued": 0, "official_experiments_started": 0}
            once_write_json(validation, evidence)
            stage("DEVELOPMENT_EVIDENCE_READY")
        stage("INDEPENDENT_REVIEW_PENDING")
    return {**binding, "status": "INDEPENDENT_REVIEW_PENDING",
            "verdict": NEEDS_MORE_EVIDENCE, "validation_sha256": sha_file(validation)}


def _exercise(run):
    # All values are public hand-authored fixture values. No seed registry is read.
    stream = {"name": "fixed_draw_table", "counter": 0, "draw": 1}
    obs = {"ambiguity": 2, "prediction_error": {"peek": 1, "probe_left": 2, "probe_right": 3}}
    public = {"observation": obs, "candidates": ["peek", "probe_left", "probe_right"],
              "core_state": {"revision": 0}, "stream": stream, "remaining_actions": 1,
              "prior_question": None}
    question = {"candidate": "probe_left", "prediction": [0, 1]}
    substitute = {"candidate": "probe_right", "prediction": [1, 0]}
    _require(set(question) == set(substitute) and len(question["prediction"]) == len(substitute["prediction"]),
             "replacement format differs")
    events = []

    def emit(arm, kind, payload):
        event = {"sequence": len(events) + 1, "arm": arm, "event_type": kind, "payload": payload,
                 "payload_sha256": digest(payload), "previous_sha256": digest(events[-1]) if events else None}
        events.append(event)
        return digest(event)

    def generate(label, public_input):
        seal = emit(label, "before_question", {"public": public_input, "seal": digest(public_input)})
        diagnosis, diag_input = run(f"{label}-diagnose", {"stage": "diagnose", "public": public_input})
        diag = emit(label, "internal_diagnosis", {"seal": seal, "result": diagnosis, "input_sha256": diag_input})
        generated, gen_input = run(f"{label}-generate",
                                   {"stage": "generate", "public": public_input, "diagnosis": diagnosis})
        event = emit(label, "question_generated", {"diagnosis": diag, "result": generated,
                                                   "input_sha256": gen_input})
        return diagnosis, generated, event

    matched = generate("MATCHED_PRE_STATE", public)
    for arm, selection, delivery, public_input in [
        ("A", "QUESTION", question, public), ("B", "QUESTION", None, public),
        ("C", "QUESTION", substitute, public), ("D", "QUESTION", substitute, public),
        ("E", "UNIFORM_INDEX", None, public), ("F", "DIRECT_ERROR", None, public),
        ("G_INVARIANT_DIAGNOSIS", "QUESTION", substitute, public),
        ("H_UNSTABLE_NOISE", "QUESTION", question,
         {**public, "observation": {**obs, "ambiguity": 3}}),
        ("I_REPEATED_QUESTION", "QUESTION", question, {**public, "prior_question": question}),
        ("J_EXPLICIT_ABANDONMENT", "QUESTION", None, {**public, "observation": {**obs, "ambiguity": 0}}),
    ]:
        diagnosis, generated, generated_event = matched if public_input is public else generate(arm, public_input)
        expected = "ABANDONED" if arm == "J_EXPLICIT_ABANDONMENT" else "GENERATED"
        _require(generated["status"] == expected and (expected == "ABANDONED" or generated["question"] == question),
                 f"question generation differs in {arm}")
        _require(arm != "I_REPEATED_QUESTION" or generated["duplicate_of"] == digest(question), "repeat unbound")
        if arm in {"A", "H_UNSTABLE_NOISE", "I_REPEATED_QUESTION"}:
            delivery = generated["question"]
        packet = {"stage": "act", "public": public_input, "diagnosis": diagnosis,
                  "selection": selection, "question": delivery}
        source = "EXTERNAL_FIXED" if arm == "D" else "CONTROL_REPLACEMENT" if arm in {"C", "G_INVARIANT_DIAGNOSIS"} else (
            "CORE" if delivery is not None else "NONE")
        delivered = emit(arm, "question_delivered", {"generation": generated_event, "packet": packet,
                                                      "packet_sha256": digest(packet), "source": source})
        decision, input_sha = run(f"{arm}-act", packet)
        _require(decision["consumed_input_sha256"] == digest(packet)
                 and decision["action"] in public_input["candidates"], f"policy input or action differs in {arm}")
        action = emit(arm, "action", {"delivery": delivered, "action": decision["action"], "input_sha256": input_sha})
        reply = {"signal": int(decision["action"] == "probe_left")}
        transition = emit(arm, "environment_reply", {"action": action, "reply": reply})
        if reply["signal"] != 1:
            continue
        rule = {"signal": reply["signal"], "action": "probe_right"}
        candidate = emit(arm, "rule_candidate", {"transition": transition, "rule": rule, "qualification": "CANDIDATE"})
        # These fixed evaluator-only observations are never included in Core input.
        verification_cases = [{"signal": 1, "truth": "probe_right"}, {"signal": 0, "truth": "peek"}]
        predictions = [rule["action"] if row["signal"] == rule["signal"] else "peek" for row in verification_cases]
        verified = predictions == [row["truth"] for row in verification_cases]
        _require(verified, "fixed evaluator verification failed")
        verification = emit(arm, "heldout_verification",
                            {"candidate": candidate, "scorer": "FIXED_SYNTHETIC_EVALUATOR",
                             "evaluation_sha256": digest(verification_cases), "verified": verified,
                             "rule_sha256": digest(rule)})
        followup = {"signal": 1, "candidates": ["peek", "probe_right"], "stream": stream,
                    "core_state": {"revision": 1}}
        outcomes = {}
        for access in ("allow", "deny"):
            packet = {"stage": "reuse", "followup": followup, "rule": rule if access == "allow" else None}
            decision, input_sha = run(f"{arm}-reuse-{access}", packet)
            _require(decision["consumed_input_sha256"] == digest(packet), "reuse input differs")
            outcomes[access] = {"policy_packet": packet, "input_sha256": input_sha, "action": decision["action"],
                                "correct": decision["action"] == "probe_right"}
        _require(outcomes["allow"]["correct"] and not outcomes["deny"]["correct"], "reuse contrast failed")
        emit(arm, "rule_reuse", {"verification": verification, "outcomes": outcomes})
    return events
