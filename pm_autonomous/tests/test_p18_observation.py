"""Exercise Supervisor receipt admission using synthetic slots, processes, and raw data."""

from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from contextlib import closing
from math import comb

import pytest

from pm_autonomous import codex_orchestrator as worker, p18_observation as verify, succession
from pm_autonomous.adapters import get_platform_adapter
from pm_autonomous.core import Ledger, atomic_write_json, canonical, digest, load_json, sha_file
from pm_autonomous.p18_contract import INFORMATION_FLOW_CHANNELS
from pm_autonomous.research_runner import RESEARCH_HARNESS_CODE, run_research_source
from pm_autonomous.seed_protocol import replay_values, validate_development_protocol
from pm_autonomous.slots import RoleSlotLedger, blind_research_reviewer_prompt, blind_reviewer_port_id, code_prompt
from pm_autonomous.tests.test_p18_theory_creation import _p18_proposal


def _slot(fixture, role, payload, leak, extra_payload):
    slots = RoleSlotLedger(fixture.paths.research_root)
    proposal = fixture.proposal
    contract = {"research_mode": True, "port_id": proposal["implementation"] if leak else proposal["hypothesis_id"]}
    source = {"cycle_id": fixture.cycle.name, "proposal_sha256": digest(proposal)}
    if role == "reviewer":
        source["executor_source_sha256"] = digest(fixture.sources["executor"])
    prompt = (blind_research_reviewer_prompt(proposal) if role == "reviewer" and not leak
              else code_prompt(proposal, contract, role))
    request = {"prompt": prompt + extra_payload, "source": source, "output_schema": {"required": list(payload)}}
    slot = slots.allocate(cycle_id=fixture.cycle.name, role=role, request=request, timeout_seconds=60, provenance={})
    provenance = "LIVE_CODEX_SLOT_AGENT"
    atomic_write_json(slot / "OUTPUT_SCHEMA.json", request["output_schema"])
    slots.claim_intent(slot, execution_mode=provenance)
    thread = str(uuid4())
    capsule = slots.commit_result(slot, response=payload, execution_provenance=provenance, subagent_conversation_id=thread)
    short_receipt = {key: capsule[key] for key in
                     ("slot_id", "ledger_hash", "response_sha256", "execution_provenance", "subagent_conversation_id")}
    atomic_write_json(fixture.cycle / "roles" / role / f"{role}-SLOT_RECEIPT.json", short_receipt)
    attempt = slot / "CODEX_CLI/attempt-01"
    attempt.mkdir(parents=True)
    transport = worker.EXECUTOR_SCHEMA if role == "executor" else worker.ENVELOPE
    prompt = worker.role_dispatch_prompt(role, load_json(slot / "REQUEST.json"), request["output_schema"], transport)
    binding = {"slot_id": slot.name, "intent_sha256": capsule["intent_sha256"],
               "request_sha256": capsule["request_sha256"], "prompt_digest": digest(prompt)}
    json_out = payload if role == "executor" else {"response_json": canonical(payload)}
    usage = {"output_tokens": 42}
    events = [
        {"type": "thread.started", "thread_id": thread}, {"type": "turn.started"},
        {"type": "item.completed", "item": {"type": "agent_message", "text": canonical(json_out)}},
        {"type": "turn.completed", "usage": usage},
    ]
    events_path = attempt / "events.jsonl"
    events_path.write_text("\n".join(map(canonical, events)) + "\n", encoding="utf-8")
    (attempt / "prompt.txt").write_text(prompt, encoding="utf-8")
    atomic_write_json(attempt / "transport_schema.json", transport)
    atomic_write_json(attempt / "PROCESS_EXIT.json", {"returncode": 0})
    atomic_write_json(attempt / "DISPATCH.json", {"binding": binding, "source": "codex exec --json"})
    atomic_write_json(attempt / "COMPLETION.json", {**binding, "thread_id": thread, "usage": usage,
                      "response_sha256": capsule["response_sha256"], "events_sha256": sha_file(events_path)})


def _observations(fixture):
    """Build test data directly from the named buckets, independent of the Supervisor selection code."""
    ex_rows, rev_rows, effects = [], [], []
    artifacts = {"executor": {}, "reviewer": {}}
    checkpoints = {"executor": {}, "reviewer": {}}
    score_tables = {world: {arm: [] for arm in verify.ARMS} for world in verify.WORLDS}
    for index, seed in enumerate(fixture.seeds):
        draws = replay_values(seed, fixture.proposal["replay_contract"]["draws"])
        swap, shift, truth = (draws[key] for key in ("action_swap", "symbol_shift", "truth"))
        ex, rev = {}, {"seed": seed, "draws": draws}
        for world in verify.WORLDS:
            balanced = [list(range(5)), list(range(5, 10)), []]
            diverse = [list(range(8)), [8], [9]] if world == "primary" else [list(range(4)), list(range(4, 7)), list(range(7, 10))]
            physical_buckets = [balanced, diverse] if swap == 0 else [diverse, balanced]
            rotated = [tuple(buckets[(symbol - shift) % 3] for symbol in range(3)) for buckets in physical_buckets]
            counts = [[len(bucket) for bucket in buckets] for buckets in rotated]
            ranks = [[max(row), sum(bool(value) for value in row)] for row in counts]
            ex[world] = {}
            rev[world] = {}
            for arm in verify.ARMS:
                action = swap if world == "primary" and arm == "minimax" else 1 - swap
                observation, survivors = next((symbol, group) for symbol, group in enumerate(rotated[action]) if truth in group)
                score = int(len(survivors) <= 5)
                score_tables[world][arm].append(score)
                common = {"observation": observation, "survivors": survivors, "score": score, "reset_observation": 3}
                ex[world][arm] = {
                    **common, "physical_action": action, "abstract_action": int(action != swap),
                    "bucket_counts": counts, "ranking_statistics": ranks,
                }
                rev[world][arm] = {
                    **common, "action": action, "abstract_action": "balanced" if action == swap else "diverse",
                    "counts": counts, "largest_bucket": [r[0] for r in ranks], "nonempty_count": [r[1] for r in ranks], "rule": arm,
                }
                unit = {"binding": {"input_sha256": fixture.input_sha, "code_sha256": fixture.source_hashes["executor"],
                                    "seed": seed, "position": index, "draws": draws, "world": world, "arm": arm},
                        "trace": ex[world][arm]}
                key = f"{index:02}-{world}-{arm}"
                path = fixture.artifacts["executor"] / f"{key}.json"
                atomic_write_json(path, {"payload": unit, "payload_sha256": digest(unit)})
                artifacts["executor"][key] = str(path)
                checkpoints["executor"][key] = sha_file(path)
        effect = ex["primary"]["minimax"]["score"] - ex["primary"]["outcome_count"]["score"]
        effects.append(effect)
        ex_rows.append({"seed": seed, "draws": draws, "worlds": ex, "paired_effect": effect})
        rev_rows.append(rev)

    results = {}
    for role, rows in (("executor", ex_rows), ("reviewer", rev_rows)):
        root = fixture.artifacts[role]
        path = root / "per_seed_results.json"
        atomic_write_json(path, rows)
        artifacts[role]["per_seed_results"] = str(path)
        frozen = {}
        for name in fixture.proposal["gradient_ownership_contract"]["frozen_modules"]:
            ref = {"baseline_commit": fixture.paths.baseline_commit, "module": name}
            if role == "reviewer":
                ref["reference_kind"] = "unloaded_logical_baseline_reference"
            frozen[name] = ref
        audit = {"contract_satisfied": True, "modules": {
            name: {"pre_sha256": digest(ref), "post_sha256": digest(ref), "role": "frozen",
                   "updated": False, "max_abs_delta": 0} for name, ref in frozen.items()
        }}
        source = fixture.source_hashes[role]
        if role == "reviewer":
            audit.update(experiment_code_pre_sha256=source, experiment_code_post_sha256=source)
            for phase in ("pre", "post"):
                ref_path = root / f"reviewer_{phase}_reference_checkpoint.json"
                atomic_write_json(ref_path, frozen)
                artifacts[role][f"{phase}_reference_checkpoint"] = str(ref_path)
                checkpoints[role][ref_path.name] = sha_file(ref_path)
        else:
            audit["fixed_experiment_code"] = {"pre_sha256": source, "post_sha256": source}
            progress = root / "PROGRESS.json"
            atomic_write_json(progress, {"stage": "synthetic"})
            artifacts[role]["progress"] = str(progress)
        n, wins, ties = len(fixture.seeds), effects.count(1), effects.count(0)
        p = sum(comb(n, k) for k in range(wins, n + 1)) / 2**n
        metrics = {"paired_effects": effects.copy(), "wins": wins, "ties": ties, "losses": 0, "minimum_wins": 17}
        control = score_tables["control"]
        if role == "executor":
            metrics.update(primary_scores=score_tables["primary"], seed_count=n, run_valid=True, one_sided_exact_binomial_p=p)
            ablation = {"all_passed": True, "scores": control}
        else:
            metrics.update(arm_scores=score_tables["primary"], n=n, seed_order=fixture.seeds,
                           control_contributes_statistical_observations=False, one_sided_exact_p=p)
            ablation = {"passed": True, "arm_scores": control}
        results[role] = {
            "input_sha256": fixture.input_sha, "metrics": metrics, "raw_artifacts": artifacts[role],
            "checkpoint_manifest": checkpoints[role], "gradient_ownership_audit": audit,
            "ablations": {"deterministic_control": ablation},
            "information_flow_audit": {channel: {"clean": True, "details": "Synthetic fixture"} for channel in INFORMATION_FLOW_CHANNELS},
            "discovery_provenance_audit": {"independent_core_discovery_eligible": False, "human_specified_prior": [],
                                           "external_research_agent": ["fixture"], "protomind_core_generated": [], "evaluator_only": []},
            "empirical_vs_formal_audit": {"verification_domain": "EMPIRICAL", "formal_verified_by_axioms": False,
                                           "environment_causal_experiment_performed": True,
                                           "internal_model_causal_intervention_performed": False,
                                           "empirical_verified_by_independent_observation": role == "reviewer"},
        }
    return results


def _execution(fixture, role, seconds):
    work = fixture.works[role]
    result = fixture.results[role]
    atomic_write_json(fixture.cycle / f"{role.upper()}_RESULT.json", result)
    stdout = work / "_stdout.log"
    atomic_write_json(stdout, result)
    atomic_write_json(work / "SUBPROCESS_INTENT.json", {
        "source_digest": digest(fixture.sources[role]), "input_sha256": fixture.input_sha, "budget_seconds": 60,
    })
    attestation = work / "_input_observation.json"
    if not attestation.exists():
        atomic_write_json(attestation, {"input_open_count": 1, "input_sha256": fixture.input_sha})
    hashes = {p.name: sha_file(p) for p in fixture.artifacts[role].glob("*.json")}
    atomic_write_json(work / "EXECUTION.json", {
        "input_sha256": fixture.input_sha, "source_sha256": fixture.source_hashes[role],
        "elapsed_seconds": seconds, "returncode": 0, "timed_out_reason": None,
        "stdout_sha256": sha_file(stdout), "artifact_count": len(hashes), "artifact_sha256": hashes,
        "harness_sha256": sha_file(work / "_research_harness.py"), "role_reads_restricted": True,
        "input_observation_sha256": sha_file(attestation),
    })


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    paths = SimpleNamespace(research_root=tmp_path / "research", baseline_commit="a" * 40)
    cycle = paths.research_root / "experiments/ag-synthetic"
    cycle.mkdir(parents=True)
    mapping = {"algorithm": "PM_SHA256_DRAW_V1", "draws": {"action_swap": 2, "symbol_shift": 3, "truth": 10},
               "world_mapping": "Synthetic one-probe primary/control partition fixture."}
    monkeypatch.setattr(verify, "SINGLE_PROBE_MAPPING", digest(mapping))
    proposal = _p18_proposal(
        paths.baseline_commit, hypothesis_id="H-SYNTHETIC", verification_domain="EMPIRICAL",
        initialization_regime="EXTERNALLY_INITIALIZED", hypothesis_origin="EXTERNAL_RESEARCH_AGENT",
        independent_core_discovery_claim=False, training=False, new_gradient=False, implementation="PRIVATE DIRECTOR GUIDE",
        replay_contract=mapping, dev_seed_count=24, data_split="Development seeds: 24.",
        gradient_ownership_contract={"trainable_modules": [], "frozen_modules": ["synthetic_model"],
                                     "forbidden_gradient_paths": ["truth"], "update_rule": "none",
                                     "verification_method": "unchanged logical references"},
        budget_ceiling={"preregistered_budget_seconds": 60},
        development_budget={"setup_seconds": 2, "executor_seconds_per_seed": 0.2, "reviewer_seconds_per_seed": 0.2, "rationale": "Synthetic"},
        statistical_plan={"minimum_wins": 17, "alpha": 0.05, "min_effect": 0, "minimum_power": 0.8,
                          "alternative_win_probability": 0.8, "estimand": "Fixture primary paired effect."},
    )
    atomic_write_json(cycle / "PROPOSAL.json", proposal)
    atomic_write_json(cycle / "DEVELOPMENT_PROTOCOL.json", {
        **validate_development_protocol(proposal), "proposal_sha256": sha_file(cycle / "PROPOSAL.json"),
    })
    seeds = list(range(101, 125))
    registry = paths.research_root / "authority"
    atomic_write_json(registry / "DEV_SEED_REGISTRY.json", {"batches": [{"purpose": f"H-SYNTHETIC:{cycle.name}", "seeds": seeds}]})
    atomic_write_json(registry / "SEED_REGISTRY.json", {"seeds": [900]})
    atomic_write_json(cycle / "INPUT.json", {
        "cycle_id": cycle.name, "hypothesis_id": proposal["hypothesis_id"], "baseline_commit": paths.baseline_commit,
        "development_protocol_sha256": sha_file(cycle / "DEVELOPMENT_PROTOCOL.json"), "dev_seeds": seeds,
        "excluded_confirmation_seeds": [900], "gradient_ownership_contract": proposal["gradient_ownership_contract"],
    })
    works = {role: tmp_path / "work" / role for role in ("executor", "reviewer")}
    sources = {"executor": "from pathlib import Path\nimport sys\nraw = Path(sys.argv[1]).read_bytes()\n",
               "reviewer": "import pathlib, sys\nwith pathlib.Path(sys.argv[1]).open('rb') as f:\n    packet = f.read()\n"}
    for role, work in works.items():
        work.mkdir(parents=True)
        (work / "experiment_script.py").write_bytes(sources[role].encode())
        (work / "_research_harness.py").write_bytes(RESEARCH_HARNESS_CODE.encode())
    artifacts = {"executor": cycle / "raw_artifacts", "reviewer": cycle / "reviewer_raw_artifacts"}
    fixture = SimpleNamespace(paths=paths, cycle=cycle, works=works, artifacts=artifacts, proposal=proposal,
                              sources=sources, seeds=seeds, input_sha=sha_file(cycle / "INPUT.json"),
                              source_hashes={role: sha_file(work / "experiment_script.py") for role, work in works.items()})
    fixture.results = _observations(fixture)
    return fixture


def _seal(fixture, *, leak=False, verdict="VERIFIED_RESEARCH", executor_seconds=4, reviewer_seconds=3, extra_payload=""):
    ex = {"summary": "Synthetic experiment.", "python_source": fixture.sources["executor"]}
    rev = {"verdict": verdict, "findings": ["Synthetic findings."], "limitations": ["Fixture only."],
           "next_question": "Synthetic follow-up?", "python_source": fixture.sources["reviewer"]}
    for role, filename, payload, seconds in (
        ("executor", "EXECUTOR_CODE.json", ex, executor_seconds), ("reviewer", "REVIEW.json", rev, reviewer_seconds)
    ):
        atomic_write_json(fixture.cycle / filename, payload)
        _slot(fixture, role, payload, leak and role == "reviewer", extra_payload if role == "reviewer" else "")
        _execution(fixture, role, seconds)


def _verify(fixture):
    return verify.verify_saved_empirical_observations(
        fixture.paths, fixture.cycle, executor_work=fixture.works["executor"], reviewer_work=fixture.works["reviewer"],
    )


def test_full_verification_receipt_is_immutable_and_resumes(evidence, monkeypatch):
    _seal(evidence)
    result = evidence.cycle / "EXECUTOR_RESULT.json"
    original = sha_file(result)
    path = evidence.cycle / verify.RECEIPT
    with monkeypatch.context() as fail_publish:
        def dropped_link(*args):
            raise KeyboardInterrupt("interrupted before immutable publication")
        fail_publish.setattr(verify.os, "link", dropped_link)
        with pytest.raises(KeyboardInterrupt):
            _verify(evidence)
    assert not path.exists()
    first = _verify(evidence)
    saved = sha_file(path)
    assert first["independent_empirical_verification_confirmed"] is True
    assert first["executor_empirical_observation_reported"] is False
    assert first["reviewer_independent_empirical_observation_claimed"] is True
    assert first["observation_checks"]["traces_per_role"] == 96
    assert not first["independent_core_discovery_eligible"]
    assert first == _verify(evidence)
    assert sha_file(result) == original and sha_file(path) == saved
    assert not (evidence.cycle / verify.HOLD_RECEIPT).exists()


@pytest.mark.parametrize(("fault", "reason"), [
    ("false_claim", "incomplete_seed_rows"),
    ("numeric_mismatch", "research_metric_mismatch"),
    ("resealed_trace_mismatch", "reviewer_trace"),
    ("tamper", "artifact_or_read_isolation_evidence"),
    ("no_raw_input", "artifact_or_read_isolation_evidence"),
    ("over_budget", "combined_budget"),
    ("duplicate", "duplicate_or_missing_execution_intent"),
    ("interrupted_execution", "missing_subprocess_receipt"),
    ("missing_intent", "duplicate_or_missing_execution_intent"),
    ("seed_overlap", "seed_registry_binding"),
])
def test_evidence_failure_leaves_no_confirmation(evidence, fault, reason):
    rows_path = Path(evidence.results["reviewer"]["raw_artifacts"]["per_seed_results"])
    if fault == "false_claim":
        atomic_write_json(rows_path, load_json(rows_path)[:-1])
    elif fault == "numeric_mismatch":
        effects = evidence.results["reviewer"]["metrics"]["paired_effects"]
        effects[0] = -1
    elif fault == "resealed_trace_mismatch":
        rows = load_json(rows_path)
        rows[0]["primary"]["minimax"]["observation"] = 99
        atomic_write_json(rows_path, rows)
    elif fault == "no_raw_input":
        atomic_write_json(evidence.works["reviewer"] / "_input_observation.json", {"input_sha256": evidence.input_sha, "input_open_count": 0})
    elif fault == "seed_overlap":
        atomic_write_json(evidence.paths.research_root / "authority/SEED_REGISTRY.json", {"seeds": [evidence.seeds[0]]})
    _seal(evidence, reviewer_seconds=57 if fault == "over_budget" else 3)
    if fault == "tamper":
        rows_path.write_bytes(rows_path.read_bytes() + b" ")
    elif fault == "duplicate":
        atomic_write_json(evidence.works["reviewer"].parent / "reviewer-duplicate/SUBPROCESS_INTENT.json", {})
    elif fault == "interrupted_execution":
        (evidence.works["reviewer"] / "EXECUTION.json").unlink()
    elif fault == "missing_intent":
        (evidence.works["reviewer"] / "SUBPROCESS_INTENT.json").unlink()
    with pytest.raises(RuntimeError, match=reason):
        _verify(evidence)
    assert not (evidence.cycle / verify.RECEIPT).exists()


@pytest.mark.parametrize(("leak", "verdict", "reason"), [
    (True, "VERIFIED_RESEARCH", "reviewer_received_director_implementation"),
    (False, "REJECTED", "reviewer_slot_verdict_not_verified_research"),
    (False, "INCOMPLETE_TIMEOUT", "reviewer_slot_verdict_not_verified_research"),
])
def test_numbers_alone_cannot_clear_review_hold(evidence, leak, verdict, reason):
    _seal(evidence, leak=leak, verdict=verdict)
    with pytest.raises(RuntimeError, match=reason):
        _verify(evidence)
    hold = load_json(evidence.cycle / verify.HOLD_RECEIPT)
    assert not hold["independent_empirical_verification_confirmed"]
    assert hold["observation_checks"]["world_pairs"] == 24
    assert not (evidence.cycle / verify.RECEIPT).exists()


@pytest.mark.parametrize("reads_input", [True, False])
def test_restricted_subprocess_attests_actual_input_opens(tmp_path, reads_input):
    inp = tmp_path / "input.json"
    atomic_write_json(inp, {})
    source = "import json, sys\nfrom pathlib import Path\n"
    if reads_input:
        source += "Path(sys.argv[1]).read_bytes()\n"
    source += 'print(json.dumps({"input_sha256": sys.argv[2]}))\n'
    work = tmp_path / "work"
    run_research_source(
        source=source, input_path=inp, output_path=tmp_path / "result.json", work_dir=work,
        artifacts_dir=tmp_path / "artifacts", repo_root=Path(__file__).resolve().parents[2],
        baseline_root=tmp_path, adapter=get_platform_adapter(), require_torch=False, restrict_role_reads=True,
    )
    observed = work / "_input_observation.json"
    assert load_json(observed) == {"input_open_count": int(reads_input), "input_sha256": sha_file(inp)}
    assert load_json(work / "EXECUTION.json")["input_observation_sha256"] == sha_file(observed)


def test_reviewer_allowlist_hides_director_and_executor_private_inputs(evidence):
    proposal = {
        **evidence.proposal, "implementation_request": "DIRECTOR_PRIVATE_METHOD",
        "output_contract": "DIRECTOR_PRIVATE_OUTPUT", "mechanism": "DIRECTOR_PRIVATE_MECHANISM",
        "prior_knowledge_inventory": {"secret": "PRIOR_RESULTS"},
        "development_budget": {**evidence.proposal["development_budget"], "rationale": "DIRECTOR_PRIVATE_COST_NOTES"},
    }
    prompt = blind_research_reviewer_prompt(proposal)
    assert blind_reviewer_port_id(proposal) in prompt
    assert "DIRECTOR_PRIVATE" not in prompt and "PRIVATE DIRECTOR GUIDE" not in prompt
    assert "PRIOR_RESULTS" not in prompt and "Fixture primary paired effect." in prompt
    assert "Synthetic one-probe primary/control partition fixture." in prompt


def test_extra_executor_metrics_block_even_when_trace_is_correct(evidence):
    _seal(evidence, extra_payload="\nExecutorMetrics={\"wins\":20}")
    with pytest.raises(verify.EmpiricalVerificationHold, match="reviewer_packet_outside_preregistered_fields"):
        _verify(evidence)
    assert not (evidence.cycle / verify.RECEIPT).exists()


def test_empirical_succession_preserves_held_evidence_and_journals_once(evidence, monkeypatch):
    root, proposed = evidence.paths.research_root, evidence.proposal
    cycle = evidence.cycle
    evidence.paths.workspaces_root = cycle.parents[2] / "workspaces"
    slots = RoleSlotLedger(root)
    provenance = "LIVE_CODEX_SLOT_AGENT"
    with closing(Ledger(root / "registry/events.sqlite")) as ledger:
        ledger.add("FAILURE_REVISION", {"cycle_id": cycle.name, "error": succession.EMPIRICAL_PREDECESSOR_ERROR})
        slot = slots.allocate(cycle_id=cycle.name, role="director", request={
            "prompt": "Synthetic Director", "source": {}, "output_schema": {"required": list(proposed)},
        }, provenance={})
        slots.claim_intent(slot, execution_mode=provenance)
        cap = slots.commit_result(slot, response=proposed, execution_provenance=provenance,
                                  subagent_conversation_id=str(uuid4()))
        atomic_write_json(cycle / "roles/director/director-SLOT_RECEIPT.json",
                          {"slot_id": slot.name, "ledger_hash": cap["ledger_hash"]})
        hold = {
            "reviewer_slot_verdict": "REJECTED", "independent_empirical_verification_confirmed": False,
            "violations": ["reviewer_slot_verdict_not_verified_research",
                           "reviewer_received_director_implementation_in_contracts_port_id"],
            "role_evidence": {"reviewer": {"ledger_hash": "synthetic"}},
            "bindings_sha256": {"input": evidence.input_sha, "proposal": sha_file(cycle / "PROPOSAL.json")},
        }
        marker = cycle / verify.HOLD_RECEIPT
        atomic_write_json(marker, hold)
        saved = sha_file(marker)
        monkeypatch.setattr(succession, "require_continuous_authority", lambda _: None)
        def reject_saved_checks(*args, **kwargs):
            if sha_file(marker) != saved:
                raise RuntimeError("INTEGRITY_FAILURE:hold drift")
            raise verify.EmpiricalVerificationHold(hold)
        monkeypatch.setattr(verify, "verify_saved_empirical_observations", reject_saved_checks)
        state = {"status": "INTEGRITY_FAILURE", "reason": succession.EMPIRICAL_PREDECESSOR_ERROR,
                 "cycle_path": str(cycle)}
        child, record = succession.journal_successor(evidence.paths, cycle.name, state, ledger)
        assert child != cycle and not (child / "INPUT.json").exists()
        assert record["schema"] == succession.EMPIRICAL_SUCCESSION
        assert record["held_verification_receipt_sha256"] == saved == sha_file(marker)
        assert (child, record) == succession.journal_successor(evidence.paths, cycle.name, state, ledger)
        assert ledger.records(succession.EVENT) == [record]
        assert succession.verify_successor(evidence.paths, child, ledger) == record
        atomic_write_json(marker, {"tampered": True})
        with pytest.raises(RuntimeError, match="hold drift"):
            succession.verify_successor(evidence.paths, child, ledger)

@pytest.mark.parametrize(("fault", "reason"), [
    (None, None),
    ("tampered_supplementary_observations", "unencoded_observations"),
    ("tampered_supplementary_digest", "reviewer_checkpoint_sha256"),
    ("missing_required_checkpoint", "incomplete_executor_checkpoints"),
])
def test_supplements_are_verified_without_replacing_required_checkpoints(evidence, fault, reason):
    executor, reviewer = (evidence.results[role] for role in ("executor", "reviewer"))
    for key in ("per_seed_results", "progress"):
        executor["checkpoint_manifest"][key] = sha_file(executor["raw_artifacts"][key])
    unencoded = evidence.artifacts["executor"] / "unencoded.json"
    rows = load_json(executor["raw_artifacts"]["per_seed_results"])
    optional = [
        {"seed": row["seed"], "worlds": {
            world: {arm: (trace["observation"] - row["draws"]["symbol_shift"]) % 3 for arm, trace in traces.items()}
            for world, traces in row["worlds"].items()
        }} for row in rows
    ]
    if fault == "tampered_supplementary_observations":
        optional[0]["worlds"]["primary"]["minimax"] = 99
    atomic_write_json(unencoded, optional)
    executor["raw_artifacts"]["unencoded_observations"] = str(unencoded)
    executor["checkpoint_manifest"]["unencoded_observations"] = sha_file(unencoded)
    reviewer_rows = Path(reviewer["raw_artifacts"]["per_seed_results"])
    reviewer["checkpoint_manifest"][reviewer_rows.name] = (
        "0" * 64 if fault == "tampered_supplementary_digest" else sha_file(reviewer_rows)
    )
    if fault == "missing_required_checkpoint":
        executor["checkpoint_manifest"].pop("00-primary-minimax")
    _seal(evidence)
    if reason:
        with pytest.raises(RuntimeError, match=reason):
            _verify(evidence)
        assert not (evidence.cycle / verify.RECEIPT).exists()
    else:
        assert _verify(evidence)["independent_empirical_verification_confirmed"]
