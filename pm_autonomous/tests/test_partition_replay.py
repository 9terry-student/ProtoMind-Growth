"""Regression tests for bounded P18 replay and pre-seed controls."""

from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

from pm_autonomous import partition_runtime as runtime
from pm_autonomous.codex_orchestrator import _replay_protocol_now_supported, _validate_director_development
from pm_autonomous.core import atomic_write_json, digest, load_json, sha_file
from pm_autonomous.p18_contract import audit_input_payload
from pm_autonomous.partition_executor import execute
from pm_autonomous.partition_reviewer import reproduce
from pm_autonomous.research_runner import verify_research_agreement
from pm_autonomous.seed_protocol import validate_development_protocol
from pm_autonomous.slots import validate_slot_response

SNAPSHOTS = Path(__file__).resolve().parents[2] / "research_snapshots/antigravity/cycles"
C18 = SNAPSHOTS / "ag-c475b793092854c5"
C19 = SNAPSHOTS / "ag-f193b65195fe4639"


def _protocol(proposal):
    return validate_development_protocol(proposal, partition_required=True)


def _proposal19():
    return load_json(C19 / "PROPOSAL.json")


def _native():
    proposal = _proposal19()
    proposal["replay_contract"] = _protocol(proposal)["partition_plan"]["replay"]
    return proposal


def test_c18_matches_both_archived_replays():
    proposal = load_json(C18 / "PROPOSAL.json")
    replay = _protocol(proposal)["partition_plan"]["replay"]
    seeds = load_json(C18 / "INPUT.json")["dev_seeds"]
    ex = load_json(C18 / "raw_artifacts/per_seed_results.json")
    rev = load_json(C18 / "reviewer_raw_artifacts/reviewer_per_seed_results.json")
    reproduced = []
    for index, seed in enumerate(seeds):
        actual = execute(replay, seed)
        assert actual == reproduce(replay, seed)
        assert actual["draws"] == ex[index]["draws"] == rev[index]["draws"]
        assert actual["paired_effect"] == ex[index]["paired_effect"]
        for fixture, traces in actual["worlds"].items():
            for trace in traces:
                old_ex = ex[index]["worlds"][fixture][trace["rule"]]
                old_rev = rev[index][fixture][trace["rule"]]
                assert trace["action"] == old_ex["physical_action"] == old_rev["action"]
                for key in ("score", "survivors", "reset_observation"):
                    assert trace[key] == old_ex[key] == old_rev[key]
                assert trace["reply"] == old_ex["observation"] == old_rev["observation"]
        reproduced.append(actual["paired_effect"])
    assert reproduced.count(1) == 20
    assert reproduced.count(0) == 4


def test_c19_original_contract_and_finite_fixture():
    path = C19 / "PROPOSAL.json"
    before = sha_file(path)
    proposal = load_json(path)
    protocol = _protocol(proposal)
    replay = protocol["partition_plan"]["replay"]
    spec = replay["world_mapping"]
    assert replay["draws"] == {"truth": 64, "swap": 2, "offset": 16}
    assert spec["partitions"] == {"primary": [[8] * 8, [9] + [5] * 11],
                                  "control": [[8] * 8, [5] * 12 + [4]]}
    assert (spec["reset_observation"], spec["survivor_target"], spec["rankings"]) == (
        16, 5, ["threshold_mass", "minimax"])
    assert (protocol["dev_seed_count"], protocol["statistical_plan"]["minimum_wins"], protocol["wall_seconds"]) == (16, 12, 20)
    assert protocol["projected_wall_seconds"] == pytest.approx(8.8)
    assert protocol["exact_null_tail"] == Fraction(2517, 65536)
    assert protocol["alternative_power"] > .90
    assert protocol["partition_plan"]["fixture_win_fraction"] == "55/64"
    assert sha_file(path) == before


def test_native_contract_can_change_actions_and_exercises_physical_ties():
    proposal = _native()
    replay = proposal["replay_contract"]
    replay["draws"]["swap"] = 3
    spec = replay["world_mapping"]
    spec["actions"] = 3
    for partitions in spec["partitions"].values():
        partitions.append([8] * 8)
    plan = _protocol(proposal)["partition_plan"]
    found = set()
    for seed in range(24):
        row = execute(plan["replay"], seed)
        assert row == reproduce(plan["replay"], seed)
        swap = row["draws"]["swap"]
        found.add(swap)
        assert row["worlds"]["primary"][1]["action"] == min(swap, (2 + swap) % 3)
    assert found == {0, 1, 2}


@pytest.mark.parametrize(("path", "value", "reason"), [
    (("algorithm",), "exec", "missing canonical replay contract"),
    (("python_source",), "__import__('os')", "invalid_replay"),
    (("draws", "swap"), True, "invalid canonical replay"),
    (("draws", "truth"), 63, "invalid_stream_moduli"),
    (("world_mapping", "schema"), "pm_partition_replay_v2", "unsupported_replay_mapping"),
    (("world_mapping", "candidates"), True, "invalid_candidates"),
    (("world_mapping", "observation_modulus"), 65, "invalid_observation_modulus"),
    (("world_mapping", "reset_observation"), 15, "invalid_reset_observation"),
    (("world_mapping", "survivor_target"), 64, "invalid_survivor_target"),
    (("world_mapping", "rankings"), ["exec", "minimax"], "unsupported_ranking"),
    (("world_mapping", "tie_break"), "random", "unsupported_ranking"),
    (("world_mapping", "streams", "symbol_shift"), "truth", "invalid_stream_labels"),
    (("world_mapping", "partitions", "primary", 0), [0, 64], "invalid_bucket_partition"),
    (("world_mapping", "partitions", "control", 0), [64], "control_must_change_one"),
    (("world_mapping", "partitions", "control", 1), [6] * 10 + [4], "control_does_not_agree"),
])
def test_unknown_or_invalid_operations_fail_closed(path, value, reason):
    proposal = _native()
    parent = proposal["replay_contract"]
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = value
    with pytest.raises(RuntimeError, match=reason):
        _protocol(proposal)


@pytest.mark.parametrize(("field", "value", "reason"), [
    ("minimum_wins", 11, "cannot meet preregistered size and power"),
    ("alternative_win_probability", .99, "alternative_exceeds_fixture_win_probability"),
    ("min_effect", 1, "unattainable_binary_effect"),
])
def test_stats_unsupported_before_any_execution(field, value, reason):
    proposal = _native()
    proposal["statistical_plan"][field] = value
    with pytest.raises(RuntimeError, match=reason):
        _protocol(proposal)


@pytest.fixture
def execution(tmp_path):
    cycle = tmp_path / "ag-test"
    proposal = _native()
    protocol = _protocol(proposal)
    atomic_write_json(cycle / "PROPOSAL.json", proposal)
    atomic_write_json(cycle / "DEVELOPMENT_PROTOCOL.json", protocol)
    lock = runtime.make_lock(cycle / "PROPOSAL.json", protocol)
    atomic_write_json(cycle / runtime.LOCK, lock)
    atomic_write_json(cycle / "PARTITION_PREREG_REVIEW.json", {
        "lock_sha256": digest(lock),
        "review": {"verdict": "APPROVED", "findings": "Synthetic approval", "contract_sha256": digest(lock)},
    })
    inp = cycle / "INPUT.json"
    packet = runtime.input_fields(cycle.name, proposal["hypothesis_id"], sha_file(cycle / "DEVELOPMENT_PROTOCOL.json"),
                                  lock, list(range(10**12, 10**12 + 16)))
    atomic_write_json(inp, packet)
    return SimpleNamespace(cycle=cycle, inp=inp, proposal=proposal, protocol=protocol, lock=lock,
                           packet=packet, stop=tmp_path / "STOP_REQUEST.json")


def _execute(f, stage=lambda _: None):
    return runtime.run_and_verify(f.cycle, f.inp, f.proposal, f.protocol, f.lock, f.stop, stage)


def test_identical_allowed_input_and_stop_between_roles(execution, monkeypatch):
    f = execution
    calls = {"executor": [], "reviewer": []}
    for role, fn in runtime.ROLES.items():
        def spy(replay, seed, *, role=role, fn=fn):
            calls[role].append((replay, seed))
            return fn(replay, seed)
        monkeypatch.setitem(runtime.ROLES, role, spy)

    def stop_after_executor(stage):
        if stage == "INDEPENDENT_REVIEW":
            raise RuntimeError("STOPPED:test boundary")

    with pytest.raises(RuntimeError, match="STOPPED"):
        _execute(f, stop_after_executor)
    assert calls["reviewer"] == []
    first = sha_file(f.cycle / "PARTITION_EXECUTOR.json")
    result = _execute(f)
    assert result["independent_empirical_verification_confirmed"]
    assert result["development_decision"]["count"] == 16
    assert sha_file(f.cycle / "PARTITION_EXECUTOR.json") == first
    assert calls["executor"] == calls["reviewer"]
    assert len(calls["executor"]) == 16
    assert result == _execute(f)
    verified = verify_research_agreement(
        executor_result=load_json(f.cycle / "EXECUTOR_RESULT.json"),
        reviewer_result=load_json(f.cycle / "REVIEWER_RESULT.json"),
        contract=f.proposal["gradient_ownership_contract"], training=False, new_gradient=False,
        proposal=f.proposal, require_p18_audits=True,
    )
    assert verified["p18_audit"]["all_channels_clean"]


def test_clean_mid_role_pause_and_budget_receipt(execution, monkeypatch):
    f = execution
    original = runtime.ROLES["executor"]

    def stop_after_first(replay, seed):
        f.stop.touch()
        return original(replay, seed)

    monkeypatch.setitem(runtime.ROLES, "executor", stop_after_first)
    with pytest.raises(RuntimeError, match="STOPPED"):
        _execute(f)
    pause = load_json(f.cycle / "PARTITION_EXECUTOR_PAUSE.json")
    assert pause["elapsed_seconds"] > 0
    f.stop.unlink()
    monkeypatch.setitem(runtime.ROLES, "executor", original)
    result = _execute(f)
    assert result["combined_role_wall_seconds"] > pause["elapsed_seconds"]
    assert load_json(f.cycle / "PARTITION_EXECUTOR_INTENT.json")["attempt"] == 2


def test_abrupt_exit_without_receipt_holds(execution, monkeypatch):
    def interrupt(*_):
        raise KeyboardInterrupt()

    monkeypatch.setitem(runtime.ROLES, "executor", interrupt)
    with pytest.raises(KeyboardInterrupt):
        _execute(execution)
    with pytest.raises(RuntimeError, match="UNKNOWN_OUTCOME"):
        _execute(execution)


@pytest.mark.parametrize("artifact", ["INPUT.json", runtime.LOCK, "PARTITION_EXECUTOR.json", "REVIEWER_RESULT.json"])
def test_tamper_or_leak_blocks_verified_outcome(execution, artifact):
    f = execution
    _execute(f)
    target = f.cycle / artifact
    data = load_json(target)
    data["executor_result"] = "private"
    atomic_write_json(target, data)
    with pytest.raises(RuntimeError, match="INTEGRITY_FAILURE"):
        _execute(f)


def test_both_roles_agreeing_on_wrong_measurement_are_rejected(execution, monkeypatch):
    def wrong(replay, seed):
        row = execute(replay, seed)
        row["worlds"]["primary"][0]["reply"] ^= 1
        return row

    for role in runtime.ROLES:
        monkeypatch.setitem(runtime.ROLES, role, wrong)
    with pytest.raises(RuntimeError, match="observations_disagree_with_frozen_contract"):
        _execute(execution)
    assert not (execution.cycle / runtime.RECEIPT).exists()


def test_role_disagreement_is_rejected(execution, monkeypatch):
    def wrong(replay, seed):
        row = reproduce(replay, seed)
        row["paired_effect"] = 42
        return row

    monkeypatch.setitem(runtime.ROLES, "reviewer", wrong)
    with pytest.raises(RuntimeError, match="independent_observation_disagreement"):
        _execute(execution)


def test_prereg_review_schema_and_input_scope(execution):
    f = execution
    prompt = runtime.review_prompt(f.proposal, f.lock)
    assert str(f.packet["dev_seeds"][0]) not in prompt
    assert "executor_result" not in prompt and "python_source" not in prompt
    source = runtime.review_source(f.proposal, f.lock, f.cycle.name)
    request = {"source": source, "output_schema": runtime.REVIEW_SCHEMA, "prompt": prompt}
    reply = {"verdict": "APPROVED", "findings": "Independent dry review", "contract_sha256": digest(f.lock)}
    assert validate_slot_response("reviewer", request, reply) == reply
    with pytest.raises(RuntimeError, match="invalid_preregistration_review"):
        validate_slot_response("reviewer", request, {**reply, "python_source": "return 1"})
    with pytest.raises(RuntimeError, match="invalid_preregistration_review"):
        validate_slot_response("reviewer", request, {**reply, "contract_sha256": "wrong"})
    with pytest.raises(RuntimeError, match="partition_input_outside_frozen_fields"):
        audit_input_payload({**f.packet, "executor_result": {"metrics": 1}}, f.proposal)


def test_preregistration_must_precede_input_or_registry(execution):
    f = execution
    (f.cycle / "PARTITION_PREREG_REVIEW.json").unlink()
    paths = SimpleNamespace(research_root=f.cycle.parent)
    with pytest.raises(RuntimeError, match="seed_issuance_predates_preregistration_review"):
        runtime.preflight(paths, object(), f.cycle, f.proposal, f.protocol)
    f.inp.unlink()
    atomic_write_json(paths.research_root / "authority/DEV_SEED_REGISTRY.json", {"batches": [
        {"purpose": f"{f.proposal['hypothesis_id']}:{f.cycle.name}", "seeds": [1]},
    ]})
    with pytest.raises(RuntimeError, match="seed_issuance_predates_preregistration_review"):
        runtime.preflight(paths, object(), f.cycle, f.proposal, f.protocol)


def test_only_compatible_old_wait_is_resumable(execution):
    old = {"reason": "WAIT_PROTOCOL:p18_independent_empirical:unsupported_replay_mapping"}
    assert _replay_protocol_now_supported(C19, old)
    assert not _replay_protocol_now_supported(C19, {"reason": "WAIT_PROTOCOL:independent_preregistration_review_rejected"})
    f = execution
    pending = deepcopy(f.proposal)
    pending["replay_contract"]["world_mapping"]["schema"] = "unsupported"
    atomic_write_json(f.cycle / "PROPOSAL.json", pending)
    assert not _replay_protocol_now_supported(f.cycle, old)

def test_director_response_shape_gets_correction_before_registration():
    proposal = _native()
    proposal["replay_contract"]["mapping_details"] = "Extraneous prose"
    with pytest.raises(RuntimeError, match="invalid_replay:expected exactly algorithm, draws, world_mapping"):
        _validate_director_development(proposal)


def test_unsupported_director_protocol_can_be_archived_and_still_cannot_execute():
    proposal = _native()
    proposal["replay_contract"]["world_mapping"]["schema"] = "pm_partition_replay_v99"
    _validate_director_development(proposal)
    with pytest.raises(RuntimeError, match="WAIT_PROTOCOL:.*unsupported_replay_mapping"):
        _protocol(proposal)

def test_seed_count_validation_ignores_dotted_baseline_versions():
    proposal = _native()
    proposal["data_split"] = "Development seeds: 16. Exclude frozen v0.10.1 seeds."
    assert _protocol(proposal)["dev_seed_count"] == 16
    proposal["data_split"] += " Draw 24 fresh development seeds."
    with pytest.raises(RuntimeError, match="conflicting development seed count"):
        _protocol(proposal)
