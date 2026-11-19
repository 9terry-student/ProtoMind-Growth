"""Supervisor verification of saved P18 single-probe observations."""

from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import re
from stat import S_IWRITE
import subprocess
import tempfile

from .blind_env import FROZEN_V101_CONFIRMATION_SEEDS
from .core import RuntimePaths, canonical, digest, load_json, sha_file
from .research_runner import RESEARCH_HARNESS_CODE, inspect_research_source, verify_research_agreement
from .seed_protocol import SINGLE_PROBE_MAPPING, replay_values, score_development_protocol, validate_development_protocol
from .slots import RoleSlotLedger, blind_research_reviewer_prompt, blind_reviewer_port_id

RECEIPT = "INDEPENDENT_EMPIRICAL_VERIFICATION.json"
HOLD_RECEIPT = "INDEPENDENT_EMPIRICAL_VERIFICATION_HOLD.json"
LEGACY_CYCLE = "ag-b7be09d0b67a0573"
LEGACY_BACKUP = "6492cae5d0315a132dd8c1eaa78d6d6d7a72f543"
LEGACY_EXECUTIONS = {
    "executor": "9bcc0010a135f943db75bfa9879fd3f28a704cdb32569bfefc9cc7f2876fc919",
    "reviewer": "b0074538b447ee41bec3e1df83b6be023c25dd12fd98acf9550694ceb43c069a",
}
ARMS = ("minimax", "outcome_count")
WORLDS = ("primary", "control")


class EmpiricalVerificationHold(RuntimeError):
    def __init__(self, receipt: dict):
        self.receipt = receipt
        super().__init__("INTEGRITY_FAILURE:p18_independent_empirical:" + ",".join(receipt["violations"]))


def _require(condition, detail):
    if not condition:
        raise RuntimeError(f"INTEGRITY_FAILURE:p18_independent_empirical:{detail}")


def _same(value, expected, detail):
    _require(canonical(value) == canonical(expected), detail)


def _verified_slot(slots, cycle, role, work, payload, proposal):
    from .codex_orchestrator import ENVELOPE, EXECUTOR_SCHEMA, _decode_response, read_turn, role_dispatch_prompt

    recorded = load_json(cycle / "roles" / work.name / f"{role}-SLOT_RECEIPT.json")
    slot_id = recorded["slot_id"]
    _require(re.fullmatch(r"[0-9a-f]{32}", slot_id), f"{role}:slot_id")
    slot = slots.slots_dir / slot_id
    _require(slot.resolve().parent == slots.slots_dir.resolve(), f"{role}:slot_path")
    cap = slots.load_verified_result(slot)
    provenance = "LIVE_CODEX_SLOT_AGENT"
    _require(cap["role"] == role and cap["cycle_id"] == cycle.name
             and cap["execution_provenance"] == provenance
             and cap["response"] == payload, f"{role}:slot_result_binding")
    for key in ("ledger_hash", "response_sha256", "execution_provenance", "subagent_conversation_id"):
        _require(recorded[key] == cap[key], f"{role}:slot_receipt:{key}")
    request = load_json(slot / "REQUEST.json")
    _require((role == "director" or request["source"]["proposal_sha256"] == digest(proposal))
             and request["source"]["cycle_id"] == cycle.name
             and load_json(slot / "INTENT.json")["execution_mode"] == provenance, f"{role}:slot_intent")
    attempt_dir = slot / "CODEX_CLI"
    completions = list(attempt_dir.glob("attempt-*/COMPLETION.json"))
    _require(len(completions) == 1, f"{role}:single_completed_role_turn_required")
    attempt = completions[0].parent
    dispatched = load_json(attempt / "DISPATCH.json")
    completion = load_json(completions[0])
    transport = load_json(attempt / "transport_schema.json")
    schema = load_json(slot / "OUTPUT_SCHEMA.json")
    prompt = (attempt / "prompt.txt").read_text(encoding="utf-8")
    _require(schema == request["output_schema"]
             and transport == (EXECUTOR_SCHEMA if role == "executor" else ENVELOPE)
             and prompt == role_dispatch_prompt(role, request, schema, transport), f"{role}:dispatch_prompt")
    binding = {
        "slot_id": slot_id,
        "request_sha256": sha_file(slot / "REQUEST.json"),
        "intent_sha256": sha_file(slot / "INTENT.json"),
        "prompt_digest": digest(prompt),
    }
    events = attempt / "events.jsonl"
    thread, answer, usage, category = read_turn(events)
    _require(category == "COMPLETED" and thread == cap["subagent_conversation_id"]
             and _decode_response(answer, transport) == payload
             and type(load_json(attempt / "PROCESS_EXIT.json")["returncode"]) is int
             and load_json(attempt / "PROCESS_EXIT.json")["returncode"] == 0
             and dispatched["source"] == "codex exec --json"
             and dispatched["binding"] == binding, f"{role}:Codex_process_binding")
    _same(completion, {**binding, "thread_id": thread, "usage": usage,
                       "response_sha256": cap["response_sha256"], "events_sha256": sha_file(events)},
          f"{role}:Codex_completion_binding")
    return request, {"slot_id": slot_id, "thread_id": thread, "ledger_hash": cap["ledger_hash"],
                     "request_sha256": cap["request_sha256"], "completion_sha256": sha_file(completions[0]),
                     "response_sha256": cap["response_sha256"]}


def _verify_execution(work, artifacts, result, source, input_sha, budget, legacy_execution_hash):
    receipt = work / "EXECUTION.json"
    _require(receipt.is_file(), f"{work.name}:missing_subprocess_receipt")
    execution = load_json(receipt)
    intent = load_json(work / "SUBPROCESS_INTENT.json")
    script = work / "experiment_script.py"
    stdout = work / "_stdout.log"
    harness = work / "_research_harness.py"
    harness_hash = sha_file(harness)
    elapsed = execution["elapsed_seconds"]
    _require(script.read_bytes() == source.encode("utf-8")
             and intent["source_digest"] == digest(source)
             and intent["input_sha256"] == execution["input_sha256"] == result["input_sha256"] == input_sha
             and execution["source_sha256"] == sha_file(script)
             and execution["stdout_sha256"] == sha_file(stdout), f"{work.name}:subprocess_binding")
    _require(type(execution["returncode"]) is int and execution["returncode"] == 0
             and execution["timed_out_reason"] is None
             and type(elapsed) in (int, float) and math.isfinite(elapsed) and 0 < elapsed <= budget
             and type(intent["budget_seconds"]) in (int, float)
             and elapsed <= intent["budget_seconds"] <= budget, f"{work.name}:subprocess_failure_or_budget")
    _same(_read_last_json_line(stdout), result, f"{work.name}:result_stdout")
    actual_files = sorted(p for p in artifacts.rglob("*") if p.is_file())
    _require(all(not p.is_symlink() and artifacts.resolve() in p.resolve().parents for p in actual_files),
             f"{work.name}:artifact_path")
    manifest = {p.relative_to(artifacts).as_posix(): sha_file(p) for p in actual_files}
    if legacy_execution_hash is None:
        observation_path = work / "_input_observation.json"
        observation = load_json(observation_path)
        _require(execution.get("role_reads_restricted") is True
                 and execution.get("harness_sha256") == harness_hash
                 and harness.read_text(encoding="utf-8") == RESEARCH_HARNESS_CODE
                 and execution.get("artifact_sha256") == manifest
                 and execution.get("input_observation_sha256") == sha_file(observation_path)
                 and observation["input_sha256"] == input_sha
                 and type(observation["input_open_count"]) is int and observation["input_open_count"] > 0,
                 f"{work.name}:artifact_or_read_isolation_evidence")
    else:
        _require(sha_file(receipt) == legacy_execution_hash
                 and harness_hash == "d704616cab4ab7266840b5045b9adc954abb0033ff54495cbcbcdd1701832b98",
                 f"{work.name}:historical_execution_drift")
    _require(execution["artifact_count"] == len(manifest), f"{work.name}:artifact_count")
    return {
        "subprocess_receipt_sha256": sha_file(receipt), "subprocess_intent_sha256": sha_file(work / "SUBPROCESS_INTENT.json"),
        "source_sha256": sha_file(script), "harness_sha256": harness_hash, "stdout_sha256": sha_file(stdout),
        "elapsed_seconds": elapsed, "artifact_sha256": manifest,
        **({"input_observation_sha256": execution["input_observation_sha256"]} if legacy_execution_hash is None else {}),
    }


def _read_last_json_line(path):
    lines = path.read_bytes().splitlines()
    _require(lines, "missing_subprocess_stdout")
    return json.loads(lines[-1])


def _expected_traces(draws, world):
    swap, shift, truth = (draws[key] for key in ("action_swap", "symbol_shift", "truth"))
    cut1, cut2 = (8, 9) if world == "primary" else (4, 7)
    predictions = [[0, 0] for _ in range(10)]
    for candidate, row in enumerate(predictions):
        row[swap] = (int(candidate >= 5) + shift) % 3
        row[1 - swap] = (int(candidate >= cut1) + int(candidate >= cut2) + shift) % 3
    buckets = [[sum(row[action] == symbol for row in predictions) for symbol in range(3)] for action in range(2)]
    rankings = [[max(counts), sum(count > 0 for count in counts)] for counts in buckets]
    actions = {
        "minimax": min(range(2), key=lambda action: (rankings[action][0], action)),
        "outcome_count": min(range(2), key=lambda action: (-rankings[action][1], action)),
    }
    traces = {}
    for arm, action in actions.items():
        observation = predictions[truth][action]
        survivors = [index for index, row in enumerate(predictions) if row[action] == observation]
        traces[arm] = {"physical_action": action, "abstract_action": int(action != swap),
                       "bucket_counts": buckets, "ranking_statistics": rankings, "reset_observation": 3,
                       "observation": observation, "survivors": survivors, "score": int(len(survivors) <= 5)}
    return traces


def _artifact(role_root, result, key, files):
    value = result["raw_artifacts"][key]
    path = Path(value)
    path = path if path.is_absolute() else role_root / path
    normalized = path.resolve()
    _require(role_root.resolve() in normalized.parents and path.is_file(), f"artifact_path:{key}")
    relative = normalized.relative_to(role_root.resolve()).as_posix()
    _require(files.get(relative) == sha_file(path), f"artifact_sha256:{key}")
    return path


def _verify_observations(cycle, protocol, seeds, packet, results, evidence):
    ex, rev = (results[role] for role in ("executor", "reviewer"))
    ex_root, rev_root = cycle / "raw_artifacts", cycle / "reviewer_raw_artifacts"
    ex_files, rev_files = (evidence[role]["artifact_sha256"] for role in ("executor", "reviewer"))
    ex_rows = load_json(_artifact(ex_root, ex, "per_seed_results", ex_files))
    rev_rows = load_json(_artifact(rev_root, rev, "per_seed_results", rev_files))
    _require(type(ex_rows) is list and type(rev_rows) is list
             and len(ex_rows) == len(rev_rows) == len(seeds), "incomplete_seed_rows")
    marks = ex["checkpoint_manifest"]
    unit_keys = {f"{index:02}-{world}-{arm}" for index in range(len(seeds)) for world in WORLDS for arm in ARMS}
    _require(unit_keys <= marks.keys() and unit_keys | {"per_seed_results", "progress"} <= ex["raw_artifacts"].keys(),
             "incomplete_executor_checkpoints")
    _require(marks.keys() <= ex["raw_artifacts"].keys(), "unbound_executor_checkpoints")
    for key in ex["raw_artifacts"].keys() - unit_keys:
        path = _artifact(ex_root, ex, key, ex_files)
        if key in marks:
            _require(marks[key] == sha_file(path), f"checkpoint_sha256:{key}")
    unencoded = []
    primary = {arm: [] for arm in ARMS}
    control = {arm: [] for arm in ARMS}
    effects = []
    for index, (seed, ex_row, rev_row) in enumerate(zip(seeds, ex_rows, rev_rows, strict=True)):
        draws = replay_values(seed, protocol["replay_contract"]["draws"])
        traces = {world: _expected_traces(draws, world) for world in WORLDS}
        unencoded.append({"seed": seed, "worlds": {
            world: {arm: (trace["observation"] - draws["symbol_shift"]) % 3 for arm, trace in world_traces.items()}
            for world, world_traces in traces.items()
        }})
        for world, scores in (("primary", primary), ("control", control)):
            for arm, expected in traces[world].items():
                key = f"{index:02}-{world}-{arm}"
                unit = _artifact(ex_root, ex, key, ex_files)
                _require(marks[key] == sha_file(unit), f"checkpoint_sha256:{key}")
                binding = {"input_sha256": ex["input_sha256"], "code_sha256": evidence["executor"]["source_sha256"],
                           "arm": arm, "world": world, "draws": draws, "position": index, "seed": seed}
                payload = {"binding": binding, "trace": expected}
                _same(load_json(unit), {"payload": payload, "payload_sha256": digest(payload)}, f"executor_trace:{key}")
                ranks = expected["ranking_statistics"]
                _same(rev_row[world][arm], {
                    "action": expected["physical_action"], "abstract_action": ("balanced", "diverse")[expected["abstract_action"]],
                    "counts": expected["bucket_counts"], "largest_bucket": [pair[0] for pair in ranks],
                    "nonempty_count": [pair[1] for pair in ranks], "rule": arm,
                    **{field: expected[field] for field in ("observation", "reset_observation", "score", "survivors")},
                }, f"reviewer_trace:{key}")
                scores[arm].append(expected["score"])
        effect = primary["minimax"][-1] - primary["outcome_count"][-1]
        effects.append(effect)
        _same(ex_row, {"seed": seed, "draws": draws, "worlds": traces, "paired_effect": effect}, f"executor_row:{index}")
        _same({"seed": rev_row["seed"], "draws": rev_row["draws"]}, {"seed": seed, "draws": draws}, f"reviewer_seed:{index}")
    _require(all(all(scores) for scores in control.values()), "control_failure")
    if "unencoded_observations" in ex["raw_artifacts"]:
        path = _artifact(ex_root, ex, "unencoded_observations", ex_files)
        _same(load_json(path), unencoded, "unencoded_observations")

    references = {name: {"baseline_commit": packet["baseline_commit"], "module": name}
                  for name in packet["gradient_ownership_contract"]["frozen_modules"]}
    reviewer_refs = {name: {**ref, "reference_kind": "unloaded_logical_baseline_reference"} for name, ref in references.items()}
    rev_marks = rev["checkpoint_manifest"]
    required_references = {f"reviewer_{phase}_reference_checkpoint.json" for phase in ("pre", "post")}
    reviewer_paths = {key: _artifact(rev_root, rev, key, rev_files) for key in rev["raw_artifacts"]}
    named_hashes = {path.name: sha_file(path) for path in reviewer_paths.values()}
    _require(required_references <= rev_marks.keys() and len(named_hashes) == len(reviewer_paths),
             "incomplete_reviewer_checkpoints")
    _require(all(named_hashes.get(name) == value for name, value in rev_marks.items()), "reviewer_checkpoint_sha256")
    for phase in ("pre", "post"):
        path = reviewer_paths[f"{phase}_reference_checkpoint"]
        _require(path.name == f"reviewer_{phase}_reference_checkpoint.json", f"reviewer_reference_path:{phase}")
        _same(load_json(path), reviewer_refs, f"reviewer_reference:{phase}")
        for role, refs in (("executor", references), ("reviewer", reviewer_refs)):
            audit = results[role]["gradient_ownership_audit"]
            for name, ref in refs.items():
                _require(audit["modules"][name][f"{phase}_sha256"] == digest(ref), f"{role}:{phase}:{name}")
            claimed_code = (audit["fixed_experiment_code"][f"{phase}_sha256"] if role == "executor"
                            else audit[f"experiment_code_{phase}_sha256"])
            _require(claimed_code == evidence[role]["source_sha256"], f"{role}:{phase}:source_reference")

    for result in (ex, rev):
        _same(result["metrics"]["paired_effects"], effects, "paired_effects")
    _same(ex["metrics"]["primary_scores"], primary, "executor_primary_scores")
    _same(rev["metrics"]["arm_scores"], primary, "reviewer_primary_scores")
    _same(rev["metrics"]["seed_order"], seeds, "reviewer_seed_order")
    _same(ex["ablations"]["deterministic_control"]["scores"], control, "executor_control_scores")
    _same(rev["ablations"]["deterministic_control"]["arm_scores"], control, "reviewer_control_scores")
    _require(ex["metrics"]["run_valid"] is True and ex["metrics"]["seed_count"] == rev["metrics"]["n"] == len(seeds)
             and ex["ablations"]["deterministic_control"]["all_passed"] is True
             and rev["ablations"]["deterministic_control"]["passed"] is True
             and rev["metrics"]["control_contributes_statistical_observations"] is False, "report_validity")
    decision = score_development_protocol(protocol, ex, rev)
    _same(ex["metrics"]["one_sided_exact_binomial_p"], decision["one_sided_p"], "executor_p_value")
    _same(rev["metrics"]["one_sided_exact_p"], decision["one_sided_p"], "reviewer_p_value")
    _require(all(result["metrics"]["wins"] == decision["wins"]
                 and result["metrics"]["minimum_wins"] == decision["minimum_wins"]
                 and result["metrics"]["ties"] == effects.count(0)
                 and result["metrics"]["losses"] == effects.count(-1) for result in (ex, rev)), "report_counts")
    return {"registered_decision": decision, "traces_per_role": len(unit_keys),
            "primary_scores": {arm: sum(scores) for arm, scores in primary.items()},
            "world_pairs": len(seeds), "logical_reference_checkpoints_verified": len(required_references)}


def _legacy_snapshot(paths, cycle, roles):
    """Bind older raw artifacts and slots to the GitHub snapshot made before this verifier."""
    prefix = "research_snapshots/antigravity"
    manifest = json.loads(subprocess.check_output(
        ["git", "-C", str(paths.repo_root), "show", f"{LEGACY_BACKUP}:{prefix}/SNAPSHOT_SHA256_MANIFEST.json"]
    ))["files"]
    targets = {f"cycles/{cycle.name}/{p.relative_to(cycle).as_posix()}": p
               for p in cycle.rglob("*") if p.is_file() and p.name not in {RECEIPT, HOLD_RECEIPT}}
    for data in roles.values():
        slot = paths.research_root / "slots" / data["slot_id"]
        targets.update({p.relative_to(paths.research_root).as_posix(): p
                        for p in slot.rglob("*") if p.is_file() and not p.name.endswith(("-shm", "-wal"))})
    # Only the archived inputs to verification are immutable. Status and coordination can advance.
    targets.pop(f"cycles/{cycle.name}/COORDINATION_CLAIM.json", None)
    for relative, path in targets.items():
        if relative in manifest or "roles/critic/" not in relative:
            _require(manifest.get(relative, {}).get("sha256") == sha_file(path), f"historical_snapshot:{relative}")


def _write_receipt(path, receipt):
    """Publish a complete immutable record, including across an interrupted or repeated call."""
    raw = (canonical(receipt) + "\n").encode("utf-8")
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent.parent, prefix=".p18-verification-", delete=False) as stream:
            temp = Path(stream.name)
        try:
            with temp.open("wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(temp, path)
            except FileExistsError:
                pass
        finally:
            temp.unlink()
    _require(path.read_bytes() == raw, f"immutable_receipt_drift:{path.name}")
    path.chmod(path.stat().st_mode & ~S_IWRITE)


def verify_saved_empirical_observations(
    paths: RuntimePaths, cycle: Path, *, executor_work: Path, reviewer_work: Path,
) -> dict:
    """Check locked inputs, distinct runs, both raw traces and budgets, without running either experiment."""
    cycle_paths = {"proposal": cycle / "PROPOSAL.json", "input": cycle / "INPUT.json",
                   "development_protocol": cycle / "DEVELOPMENT_PROTOCOL.json",
                   "executor_result": cycle / "EXECUTOR_RESULT.json", "reviewer_result": cycle / "REVIEWER_RESULT.json"}
    try:
        proposal = load_json(cycle_paths["proposal"])
        protocol = load_json(cycle_paths["development_protocol"])
        hashes = {key: sha_file(path) for key, path in cycle_paths.items()}
        _require(digest(proposal["replay_contract"]) == SINGLE_PROBE_MAPPING, "unsupported_replay_mapping")
        _same(protocol, {**validate_development_protocol(proposal), "proposal_sha256": hashes["proposal"]}, "unlocked_protocol")
        packet = load_json(cycle_paths["input"])
        _require(packet["cycle_id"] == cycle.name and packet["hypothesis_id"] == proposal["hypothesis_id"]
                 and packet["baseline_commit"] == proposal["baseline_commit"] == paths.baseline_commit
                 and packet["gradient_ownership_contract"] == proposal["gradient_ownership_contract"]
                 and packet["development_protocol_sha256"] == hashes["development_protocol"], "input_binding")
        seeds = packet["dev_seeds"]
        batches = load_json(paths.research_root / "authority/DEV_SEED_REGISTRY.json")["batches"]
        confirmation = set(load_json(paths.research_root / "authority/SEED_REGISTRY.json")["seeds"]) | set(FROZEN_V101_CONFIRMATION_SEEDS)
        purpose = f"{proposal['hypothesis_id']}:{cycle.name}"
        _require(type(seeds) is list and all(type(seed) is int and seed >= 0 for seed in seeds)
                 and len(seeds) == len(set(seeds)) == protocol["dev_seed_count"]
                 and set(seeds).isdisjoint(confirmation | set(packet["excluded_confirmation_seeds"]))
                 and [batch["seeds"] for batch in batches if batch["purpose"] == purpose] == [seeds]
                 and not any(set(seeds) & set(batch["seeds"]) for batch in batches if batch["purpose"] != purpose),
                 "seed_registry_binding")
        results = {role: load_json(cycle_paths[f"{role}_result"]) for role in ("executor", "reviewer")}
        agreement = verify_research_agreement(
            executor_result=results["executor"], reviewer_result=results["reviewer"],
            contract=proposal["gradient_ownership_contract"], training=proposal["training"],
            new_gradient=proposal["new_gradient"], proposal=proposal, require_p18_audits=True,
        )
        reports = agreement["p18_audit"]
        _require(reports["all_channels_clean"] and reports["empirical_vs_formal"]["verification_domain"] == "EMPIRICAL",
                 "channel_or_domain_failure")
        _require(reports["executor_empirical_observation_reported"] is False
                 and reports["reviewer_independent_empirical_observation_claimed"] is True,
                 "invalid_role_observation_attestation")
        ex_code = load_json(cycle / ("EXECUTOR_CODE.json" if executor_work.name == "executor" else
                                    f"EXECUTOR_REPAIR{'_2' if executor_work.name.endswith('-2') else ''}_CODE.json"))
        rev_code = load_json(cycle / ("REVIEW.json" if reviewer_work.name == "reviewer" else "REVIEW_REPAIR.json"))
        _require(not proposal["training"] and not proposal["new_gradient"], "checkpoints_outside_scope")
        slots = RoleSlotLedger(paths.research_root)
        requests, evidence = {}, {}
        for role, work, payload, artifacts in (
            ("executor", executor_work, ex_code, cycle / "raw_artifacts"),
            ("reviewer", reviewer_work, rev_code, cycle / "reviewer_raw_artifacts"),
        ):
            _require(list(work.parent.glob(f"{role}*/SUBPROCESS_INTENT.json")) == [work / "SUBPROCESS_INTENT.json"],
                     f"{role}:duplicate_or_missing_execution_intent")
            source = payload["python_source"]
            inspect_research_source(source, proposal=proposal)
            requests[role], evidence[role] = _verified_slot(slots, cycle, role, work, payload, proposal)
            evidence[role].update(_verify_execution(work, artifacts, results[role], source, hashes["input"],
                                                    protocol["wall_seconds"], LEGACY_EXECUTIONS.get(role)
                                                    if cycle.name == LEGACY_CYCLE else None))
        if cycle.name == LEGACY_CYCLE:
            _legacy_snapshot(paths, cycle, evidence)
        combined = math.fsum(run["elapsed_seconds"] for run in evidence.values())
        _require(combined <= protocol["wall_seconds"] and not results["executor"].get("execution_recovery_audit"),
                 "combined_budget_or_unaccounted_execution")
        ex, rev = evidence["executor"], evidence["reviewer"]
        _require(ex["slot_id"] != rev["slot_id"] and ex["thread_id"] != rev["thread_id"]
                 and ast.dump(ast.parse(ex_code["python_source"])) != ast.dump(ast.parse(rev_code["python_source"]))
                 and requests["reviewer"]["source"]["executor_source_sha256"] == digest(ex_code["python_source"]),
                 "role_independence")
        observations = _verify_observations(cycle, protocol, seeds, packet, results, evidence)
        reviewer_prompt = requests["reviewer"]["prompt"]
        contract_lines = [line.removeprefix("Contracts=") for line in reviewer_prompt.splitlines() if line.startswith("Contracts=")]
        _require(len(contract_lines) == 1, "reviewer_contract_packet")
        reviewer_contract = json.loads(contract_lines[0])
        violations = []
        if rev_code["verdict"] != "VERIFIED_RESEARCH":
            violations.append("reviewer_slot_verdict_not_verified_research")
        expected_port_id = blind_reviewer_port_id(proposal)
        if reviewer_contract.get("port_id") != expected_port_id:
            violations.append("reviewer_received_director_implementation_in_contracts_port_id")
        if cycle.name != LEGACY_CYCLE and reviewer_prompt != blind_research_reviewer_prompt(proposal):
            violations.append("reviewer_packet_outside_preregistered_fields")
        if "ExecutorSourceForStaticAuditOnly=" in reviewer_prompt or ex_code["python_source"] in reviewer_prompt:
            violations.append("reviewer_received_executor_source")
        receipt = {
            "schema": "pm_p18_supervisor_empirical_verification_v1", "cycle_id": cycle.name,
            "hypothesis_id": proposal["hypothesis_id"], "hypothesis_origin": proposal["hypothesis_origin"],
            "initialization_regime": proposal["initialization_regime"],
            "independent_core_discovery_eligible": reports["independent_core_discovery_eligible"],
            "executor_empirical_observation_reported": reports["executor_empirical_observation_reported"],
            "reviewer_independent_empirical_observation_claimed": reports["reviewer_independent_empirical_observation_claimed"],
            "reviewer_slot_verdict": rev_code["verdict"],
            "independent_empirical_verification_confirmed": not violations, "violations": violations,
            "bindings_sha256": hashes, "role_evidence": evidence, "ordered_seeds_sha256": digest(seeds),
            "observation_checks": observations, "preregistered_budget_seconds": protocol["wall_seconds"],
            "combined_role_wall_seconds": round(combined, 3),
        }
        if cycle.name == LEGACY_CYCLE:
            receipt["historical_evidence_commit"] = LEGACY_BACKUP
        target = cycle / (HOLD_RECEIPT if violations else RECEIPT)
        _require(not (cycle / (RECEIPT if violations else HOLD_RECEIPT)).exists(), "conflicting_verification_outcome")
        _write_receipt(target, receipt)
        if violations:
            raise EmpiricalVerificationHold(receipt)
        return receipt
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"INTEGRITY_FAILURE:p18_independent_empirical:invalid_saved_evidence:{exc}") from exc
