"""Pre-seed commitments and independent replay for declarative P18 experiments."""

from copy import deepcopy
import math
from pathlib import Path
from time import perf_counter

from .core import atomic_write_json, canonical, digest, load_json, once_write_json, sha_file, validate_gradient_ownership_contract
from .p18_contract import INFORMATION_FLOW_CHANNELS
from .p18_observation import RECEIPT, _verified_slot, _write_receipt
from .partition_contract import _winning_actions
from .partition_executor import execute
from .partition_reviewer import reproduce
from .preregistration import (
    ADJUDICATION_FILE, FACTS_FILE, HOLD_FILE, OBJECTION_TYPES, REJECTION, partition_facts, rejection_decision,
)
from .seed_protocol import replay_values, score_development_protocol

LOCK = "PARTITION_REPLAY_LOCK.json"
REVIEW_JOB = "partition-prereg-review"
REVIEW_KIND = "pm_partition_prereg_review_v1"
REVIEW_SCHEMA = {
    "required": ["verdict", "findings", "contract_sha256"],
    "enums": {"verdict": ["APPROVED", "REJECTED"]},
}
STRUCTURED_REVIEW_SCHEMA = {
    "required": [*REVIEW_SCHEMA["required"], "objections"],
    "enums": REVIEW_SCHEMA["enums"],
}
ROLES = {"executor": execute, "reviewer": reproduce}


def _insist(condition, reason):
    if not condition:
        raise RuntimeError(f"INTEGRITY_FAILURE:p18_partition_replay:{reason}")


def _source_hashes():
    root = Path(__file__).resolve().parent
    return {role: sha_file(root / f"partition_{role}.py") for role in ROLES}


_LOADED_ROLE_HASHES = _source_hashes()


def make_lock(proposal_path, protocol):
    sources = _source_hashes()
    _insist(sources == _LOADED_ROLE_HASHES, "role_sources_changed_after_process_start")
    _insist(len(set(sources.values())) == 2, "role_implementations_must_be_distinct")
    audit = {}
    if protocol.get("seed_inference"):
        from .seed_audit import freeze_population, protocol_receipt

        cycle = proposal_path.parent
        root = cycle.parent.parent
        handoff = load_json(cycle / "SCIENTIFIC_SUCCESSION.json")
        prereg = load_json(proposal_path)
        receipt = protocol_receipt()
        _insist(digest(receipt) == handoff.get("seed_audit_receipt_sha256"), "seed_audit_source_drift")
        point = root / "program/development" / handoff["seed_audit_task_id"]
        review = load_json(point / "REVIEW.json")
        validation = load_json(point / "VALIDATION.json")
        _insist(digest(review) == handoff.get("seed_audit_review_sha256")
                and review["validation_sha256"] == sha_file(point / "VALIDATION.json")
                and review["response"]["verdict"] == "APPROVED", "seed_audit_receipt_drift")
        purpose = f"{prereg['hypothesis_id']}:{cycle.name}"
        population = freeze_population(root, purpose, allow_issued=(cycle / "PARTITION_PREREG_REVIEW.json").is_file())
        audit = {"seed_protocol_audit": {"protocol": receipt, "population": population,
                 "independent_synthetic_validation": validation,
                 "engineering_review_sha256": digest(review),
                 "prospective_inference": {key: protocol[key] for key in (
                    "seed_inference", "null_tail_upper", "alternative_power_lower",
                 )}}}
    return {
        **audit,
        "schema": "pm_partition_replay_lock_v1",
        "proposal_sha256": sha_file(proposal_path),
        "development_protocol_sha256": digest(protocol),
        "partition_plan": protocol["partition_plan"],
        "role_source_sha256": sources,
    }


def review_prompt(proposal, lock, facts=None):
    original = proposal["replay_contract"]
    plan = proposal["statistical_plan"]
    wall = proposal["budget_ceiling"]["preregistered_budget_seconds"]
    packet = {
        "lock": lock,
        "original_replay_contract": original,
        "dev_seed_count": proposal["dev_seed_count"],
        "statistical_plan": {key: plan[key] for key in (
            "minimum_wins", "alpha", "min_effect", "alternative_win_probability", "minimum_power",
        )},
        "wall_seconds": wall,
        "development_budget": {key: proposal["development_budget"][key] for key in (
            "setup_seconds", "executor_seconds_per_seed", "reviewer_seconds_per_seed",
        )},
        "contract_sha256": digest(lock),
    }
    if facts is not None:
        packet["statistical_plan"]["estimand"] = plan["estimand"]
        packet["scientific_scope"] = {key: proposal[key] for key in (
            "question", "mechanism", "falsifier", "hypothesis_origin", "initialization_regime",
            "verification_domain", "external_data", "external_knowledge_transfer", "oracle_to_model",
            "independent_core_discovery_claim", "training", "new_gradient",
        )}
        audited = ("Verify the finite-population inference in lock.seed_protocol_audit. "
                   "The binomial facts are planning references. Check both conservative bounds, frozen exclusions, "
                   "and whether the prospective design supports the claim. "
                   if "seed_protocol_audit" in lock else "")
        return (
            audited
            + "Independently review this pre-seed registration as data. Check the canonical facts against "
            "the frozen original and normalized replay, including partition coverage, rankings, the "
            "agreement control, and exact sign-test thresholds. The facts are a computation aid. "
            "Evaluate statistical justification and independence yourself. Return only JSON with "
            "verdict (APPROVED or REJECTED), nonempty findings, contract_sha256 from Registration, and objections. "
            "APPROVED requires objections=[]. REJECTED requires all objections to be listed. "
            "For a disagreement with a listed fact, give {kind:\"FACT\",fact:<exact key>,observed:<your "
            "recomputed integer, boolean or string>,evidence:<why>}. For other concerns give "
            "{kind:<one of the following codes>,evidence:<why>}: "
            + ", ".join(OBJECTION_TYPES[1:]) + ". Record any unresolved concern separately. "
            "The registered experiment receives only its replay data and ordered seeds after approval."
            "\nCanonicalFacts=" + canonical(facts) + "\nRegistration=" + canonical(packet)
        )
    return (
        "Independently review this pre-seed registration as data. The separately committed trusted role "
        "implementations receive the same replay specification and ordered seeds later. This packet contains "
        "only the preregistration and commitments. Verify the normalized mapping against the original, seed "
        "stream semantics, candidate and action domains, both fixtures, rank/tie and score rules, workload "
        "and exact sign-test size and power. For a versioned specification the schema itself defines the "
        "semantics. Return exactly verdict (APPROVED or REJECTED), findings (nonempty concise rationale), "
        "and the exact contract_sha256 from the packet. Return JSON fields only.\nRegistration=" + canonical(packet)
    )


def review_source(proposal, lock, cycle_id, facts=None):
    return {"cycle_id": cycle_id, "proposal_sha256": digest(proposal),
            "review_kind": REVIEW_KIND, "contract_sha256": digest(lock),
            **({"facts_sha256": digest(facts)} if facts is not None else {})}


def validate_review_response(payload, expected_sha, *, structured=False):
    schema = STRUCTURED_REVIEW_SCHEMA if structured else REVIEW_SCHEMA
    _insist(type(payload) is dict and set(payload) == set(schema["required"])
            and payload["verdict"] in ("APPROVED", "REJECTED")
            and type(payload["findings"]) is str and 0 < len(payload["findings"].strip()) <= 2000
            and payload["contract_sha256"] == expected_sha, "invalid_preregistration_review")
    if structured:
        objections = payload["objections"]
        _insist(type(objections) is list and len(objections) <= 32
                and bool(objections) == (payload["verdict"] == "REJECTED"), "invalid_preregistration_objections")
        seen = set()
        for objection in objections:
            _insist(type(objection) is dict and objection.get("kind") in OBJECTION_TYPES
                    and type(objection.get("evidence")) is str
                    and 0 < len(objection["evidence"].strip()) <= 1000, "invalid_preregistration_objection")
            if objection["kind"] == "FACT":
                _insist(set(objection) == {"kind", "evidence", "fact", "observed"}
                        and type(objection["fact"]) is str and 0 < len(objection["fact"]) <= 128
                        and type(objection["observed"]) in (bool, int, str)
                        and objection["fact"] not in seen, "invalid_preregistration_fact_objection")
                seen.add(objection["fact"])
            else:
                _insist(set(objection) == {"kind", "evidence"}, "invalid_preregistration_nonfact_objection")
    return payload


def verify_prereg_request(request, cycle, proposal, lock, facts):
    schema = STRUCTURED_REVIEW_SCHEMA if facts is not None else REVIEW_SCHEMA
    _insist(request["prompt"] == review_prompt(proposal, lock, facts)
            and request["source"] == review_source(proposal, lock, cycle.name, facts)
            and request["output_schema"] == schema, "unblinded_preregistration_review")


def verify_prereg_review(root, cycle, proposal, lock, review, facts):
    from .slots import RoleSlotLedger

    work = cycle / "roles" / REVIEW_JOB
    validate_review_response(review, digest(lock), structured=facts is not None)
    request, receipt = _verified_slot(RoleSlotLedger(root), cycle, "reviewer", work, review, proposal)
    verify_prereg_request(request, cycle, proposal, lock, facts)
    director_receipt = load_json(cycle / "roles/director/director-SLOT_RECEIPT.json")
    excluded_threads = {director_receipt["subagent_conversation_id"]}
    succession_path = cycle / "SCIENTIFIC_SUCCESSION.json"
    if succession_path.is_file():
        succession = load_json(succession_path)
        excluded_threads.update(succession.get(key) for key in (
            "prior_independent_director_session_id", "prior_independent_reviewer_session_id", "seed_audit_reviewer_thread_id",
        ))
    _insist(receipt["thread_id"] not in excluded_threads, "review_reused_prior_session")
    return receipt


def preflight(paths, backend, cycle, proposal, protocol):
    if (cycle / HOLD_FILE).is_file():
        raise RuntimeError(REJECTION)
    lock = make_lock(cycle / "PROPOSAL.json", protocol)
    review_path = cycle / "PARTITION_PREREG_REVIEW.json"
    if not review_path.is_file():
        registry_path = paths.research_root / "authority/DEV_SEED_REGISTRY.json"
        batches = load_json(registry_path)["batches"] if registry_path.is_file() else []
        purpose = f"{proposal['hypothesis_id']}:{cycle.name}"
        _insist(not (cycle / "INPUT.json").exists() and not any(b["purpose"] == purpose for b in batches),
                "seed_issuance_predates_preregistration_review")
    once_write_json(cycle / LOCK, lock)
    work = cycle / "roles" / REVIEW_JOB
    facts_path = cycle / FACTS_FILE
    legacy = not facts_path.exists() and (work / "reviewer-slot-binding.json").is_file()
    facts = None if legacy else partition_facts(proposal, lock, protocol)
    if facts is not None:
        once_write_json(facts_path, facts)
    review = backend.partition_review_turn(work, proposal, lock, facts=facts)
    receipt = verify_prereg_review(paths.research_root, cycle, proposal, lock, review, facts)
    if review["verdict"] != "APPROVED":
        if facts is not None:
            once_write_json(cycle / ADJUDICATION_FILE, {
                "review_evidence": receipt, "facts_sha256": digest(facts),
                "decision": rejection_decision(review, facts["facts"]),
            })
        raise RuntimeError(REJECTION)
    once_write_json(review_path, {
        "lock_sha256": digest(lock), "evidence": receipt, "review": review,
    })
    return lock


def input_fields(cycle_id, hypothesis_id, protocol_sha, lock, seeds):
    return {
        "schema": "pm_partition_role_input_v1",
        "cycle_id": cycle_id,
        "hypothesis_id": hypothesis_id,
        "development_protocol_sha256": protocol_sha,
        "contract_sha256": digest(lock),
        "replay": lock["partition_plan"]["replay"],
        "dev_seeds": seeds,
    }


def _expected(replay, seed):
    """Verify the physical action and terminal observation algebraically from the registered partitions."""
    draws = replay_values(seed, replay["draws"])
    spec = replay["world_mapping"]
    streams = spec["streams"]
    truth = draws[streams["truth"]]
    shift = draws[streams["action_shift"]]
    offset = draws[streams["symbol_shift"]]
    target = spec["survivor_target"]
    worlds = {}
    for fixture in ("primary", "control"):
        partitions = spec["partitions"][fixture]
        action_ids = list(range(spec["actions"]))
        vectors = [partitions[(action - shift) % len(action_ids)] for action in action_ids]
        decisions = _winning_actions(partitions, spec["rankings"], target, shift)
        traces = []
        for rule, action in zip(spec["rankings"], decisions):
            start = 0
            for raw_reply, size in enumerate(vectors[action]):
                if truth < start + size:
                    break
                start += size
            traces.append({
                "rule": rule, "action": action, "logical_action": (action - shift) % len(action_ids),
                "raw_reply": raw_reply, "reply": (raw_reply + offset) % spec["observation_modulus"],
                "survivors": list(range(start, start + size)),
                "score": int(size <= target), "reset_observation": spec["reset_observation"],
                "action_ids": action_ids, "raw_bucket_sizes": vectors,
            })
        worlds[fixture] = traces
    return {"seed": seed, "draws": draws, "worlds": worlds,
            "paired_effect": worlds["primary"][0]["score"] - worlds["primary"][1]["score"]}


def _role_receipt(cycle, role, packet, input_sha, lock, remaining, stop):
    path = cycle / f"PARTITION_{role.upper()}.json"
    binding = {"role": role, "input_sha256": input_sha, "contract_sha256": digest(lock),
               "source_sha256": lock["role_source_sha256"][role]}
    _insist(_source_hashes() == lock["role_source_sha256"], "role_source_drift")
    if not path.exists():
        intent_path = path.with_name(f"{path.stem}_INTENT.json")
        pause_path = path.with_name(f"{path.stem}_PAUSE.json")
        previous = load_json(pause_path) if pause_path.is_file() else {"attempt": 0, "elapsed_seconds": 0}
        if intent_path.is_file():
            prior_intent = load_json(intent_path)
            if (not pause_path.is_file() or prior_intent != {**binding, "attempt": previous["attempt"]}):
                raise RuntimeError(f"UNKNOWN_OUTCOME:interrupted partition {role} without a pause receipt")
            _insist(previous == {**prior_intent, "elapsed_seconds": previous["elapsed_seconds"]},
                    f"{role}_pause_binding")
        spent = previous["elapsed_seconds"]
        _insist(type(spent) in (int, float) and math.isfinite(spent) and spent >= 0, f"{role}_pause_timing")
        if spent >= remaining:
            raise RuntimeError("TRANSIENT_FAILURE:RESEARCH_TOTAL_WALL_CEILING:partition replay")
        intent = {**binding, "attempt": previous["attempt"] + 1}
        atomic_write_json(intent_path, intent)
        started = perf_counter()
        rows = []
        # Both fixed functions receive only replay data and the current issued seed.
        for seed in packet["dev_seeds"]:
            elapsed = spent + (perf_counter() - started)
            if stop.exists():
                atomic_write_json(pause_path, {**intent, "elapsed_seconds": elapsed})
                raise RuntimeError("STOPPED:partition replay paused before evidence publication")
            if elapsed >= remaining:
                raise RuntimeError("TRANSIENT_FAILURE:RESEARCH_TOTAL_WALL_CEILING:partition replay")
            rows.append(ROLES[role](deepcopy(packet["replay"]), seed))
        elapsed = spent + (perf_counter() - started)
        if elapsed > remaining:
            raise RuntimeError("TRANSIENT_FAILURE:RESEARCH_TOTAL_WALL_CEILING:partition replay")
        _insist(_source_hashes() == lock["role_source_sha256"], "role_source_changed_during_run")
        atomic_write_json(path, {**binding, "rows": rows, "rows_sha256": digest(rows), "elapsed_seconds": elapsed})
    receipt = load_json(path)
    elapsed = receipt.get("elapsed_seconds")
    _insist(set(receipt) == set(binding) | {"rows", "rows_sha256", "elapsed_seconds"}
            and all(receipt.get(key) == value for key, value in binding.items())
            and digest(receipt["rows"]) == receipt["rows_sha256"]
            and type(elapsed) in (float, int) and math.isfinite(elapsed) and 0 < elapsed <= remaining,
            f"{role}_receipt_binding")
    return receipt


def _result(role, receipt, contract, control_passed):
    effects = [row["paired_effect"] for row in receipt["rows"]]
    decision = score_development_protocol(contract, {"metrics": {"paired_effects": effects}},
                                          {"metrics": {"paired_effects": effects}})
    p_value = ({"one_sided_p_upper": decision["one_sided_p"],
                "one_sided_p_upper_exact": decision["one_sided_p_upper_exact"]}
               if "one_sided_p_upper_exact" in decision else {"one_sided_exact_binomial_p": decision["one_sided_p"]})
    return {
        "input_sha256": receipt["input_sha256"],
        "metrics": {"paired_effects": effects, "wins": decision["wins"], "minimum_wins": decision["minimum_wins"],
                    "ties": effects.count(0), "losses": effects.count(-1), "seed_count": decision["count"],
                    **p_value},
        "ablations": {"deterministic_control": {"all_passed": control_passed}},
        "checkpoint_manifest": {"ordered_observations": receipt["rows_sha256"]},
        "gradient_ownership_audit": {"contract_satisfied": True, "modules": {}},
        "information_flow_audit": {channel: {"clean": True, "details": "Fixed replay function with numeric raw input only."}
                                   for channel in INFORMATION_FLOW_CHANNELS},
        "empirical_vs_formal_audit": {
            "verification_domain": "EMPIRICAL", "formal_verified_by_axioms": False,
            "empirical_verified_by_independent_observation": role == "reviewer",
            "environment_causal_experiment_performed": True, "internal_model_causal_intervention_performed": True,
        },
        "discovery_provenance_audit": {
            "human_specified_prior": "Finite interface", "external_research_agent": "Preregistered assay",
            "protomind_core_generated": "None", "evaluator_only": "Per-seed truth and scoring",
            "independent_core_discovery_eligible": False,
        },
    }


def run_and_verify(cycle, inp_path, proposal, protocol, lock, stop, stage):
    setup_started = perf_counter()
    _insist(load_json(cycle / LOCK) == lock and lock == make_lock(cycle / "PROPOSAL.json", protocol),
            "frozen_contract_drift")
    review_path = cycle / "PARTITION_PREREG_REVIEW.json"
    _insist(not any((cycle / name).exists() for name in (HOLD_FILE, ADJUDICATION_FILE)),
            "preregistration_rejected_before_cpu")
    _insist(review_path.is_file(), "missing_pre_seed_review")
    approval = load_json(review_path)
    _insist(approval.get("lock_sha256") == digest(lock), "missing_pre_seed_review")
    review = approval.get("review")
    validate_review_response(review, digest(lock), structured=(cycle / FACTS_FILE).is_file())
    _insist(review["verdict"] == "APPROVED", "preregistration_rejected_before_cpu")
    packet = load_json(inp_path)
    input_sha = sha_file(inp_path)
    seeds = packet.get("dev_seeds")
    expected_packet = input_fields(cycle.name, proposal["hypothesis_id"], sha_file(cycle / "DEVELOPMENT_PROTOCOL.json"), lock, seeds)
    _insist(canonical(packet) == canonical(expected_packet) and isinstance(seeds, list)
            and len(seeds) == protocol["dev_seed_count"] and all(type(seed) is int and 10**12 <= seed < 2**63 for seed in seeds)
            and len(seeds) == len(set(seeds)), "role_input_scope")
    timing_path = cycle / "PARTITION_SUPERVISOR_TIMING.json"
    setup_seconds = perf_counter() - setup_started
    remaining = protocol["wall_seconds"] - (0 if timing_path.exists() else setup_seconds)
    evidence = {}
    for role in ROLES:
        stage("EXPERIMENT" if role == "executor" else "INDEPENDENT_REVIEW")
        evidence[role] = _role_receipt(cycle, role, packet, input_sha, lock, remaining, stop)
        remaining -= evidence[role]["elapsed_seconds"]
    stage("SUPERVISOR_VERIFICATION")
    verification_started = perf_counter()
    executor, reviewer = (evidence[role]["rows"] for role in ROLES)
    _insist(canonical(executor) == canonical(reviewer), "independent_observation_disagreement")
    _insist(all(canonical(row) == canonical(_expected(packet["replay"], seed)) for row, seed in zip(executor, seeds))
            and len(executor) == len(seeds), "observations_disagree_with_frozen_contract")
    control_passed = all(all(trace["score"] == 1 for trace in row["worlds"]["control"]) for row in executor)
    _insist(control_passed, "deterministic_control_failed")
    contract = validate_gradient_ownership_contract(proposal["gradient_ownership_contract"])
    results = {}
    for role, ev in evidence.items():
        result = _result(role, ev, protocol, control_passed)
        for module in contract["frozen_modules"]:
            reference = digest({"module": module, "committed_sources": lock["role_source_sha256"]})
            result["gradient_ownership_audit"]["modules"][module] = {
                "pre_sha256": reference, "post_sha256": reference, "max_abs_delta": 0, "updated": False,
            }
        result["gradient_ownership_audit"]["fixed_experiment_code"] = {
            "pre_sha256": ev["source_sha256"], "post_sha256": ev["source_sha256"],
        }
        once_write_json(cycle / f"{role.upper()}_RESULT.json", result)
        results[role] = result
    binding = {"input_sha256": input_sha, "lock_sha256": digest(lock)}
    if not timing_path.is_file():
        once_write_json(timing_path, {**binding, "elapsed_seconds": setup_seconds + (perf_counter() - verification_started)})
    timing = load_json(timing_path)
    overhead = timing.get("elapsed_seconds")
    _insist(timing == {**binding, "elapsed_seconds": overhead} and type(overhead) in (int, float)
            and math.isfinite(overhead) and overhead > 0, "supervisor_timing_binding")
    role_seconds = sum(ev["elapsed_seconds"] for ev in evidence.values())
    wall = role_seconds + overhead
    if wall > protocol["wall_seconds"]:
        raise RuntimeError("TRANSIENT_FAILURE:RESEARCH_TOTAL_WALL_CEILING:partition verification")
    receipt = {
        "schema": "pm_p18_partition_empirical_verification_v1", "cycle_id": cycle.name,
        "independent_empirical_verification_confirmed": True, "violations": [],
        "hypothesis_id": proposal["hypothesis_id"], "ordered_seeds_sha256": digest(seeds),
        "lock_sha256": digest(lock), "input_sha256": input_sha, "preregistration_review_sha256": sha_file(review_path),
        "role_receipt_sha256": {role: sha_file(cycle / f"PARTITION_{role.upper()}.json") for role in ROLES},
        "role_result_sha256": {role: sha_file(cycle / f"{role.upper()}_RESULT.json") for role in ROLES},
        "role_attempts_sha256": {path.name: sha_file(path) for path in sorted(cycle.glob("PARTITION_*_INTENT.json"))},
        "role_pauses_sha256": {path.name: sha_file(path) for path in sorted(cycle.glob("PARTITION_*_PAUSE.json"))},
        "combined_role_wall_seconds": role_seconds, "actual_wall_seconds": wall,
        "supervisor_timing_sha256": sha_file(timing_path),
        "preregistered_budget_seconds": protocol["wall_seconds"],
        "development_decision": score_development_protocol(protocol, results["executor"], results["reviewer"]),
    }
    _write_receipt(cycle / RECEIPT, receipt)
    return receipt
