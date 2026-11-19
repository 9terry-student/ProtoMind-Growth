"""Archive-backed and synthetic tests for a rejected pre-seed review."""

from fractions import Fraction
from pathlib import Path
import shutil
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pm_autonomous import partition_runtime as runtime, succession
from pm_autonomous.core import Ledger, atomic_write_json, digest, load_json, sha_file
from pm_autonomous.program_supervisor import SELECTION_FILE
from pm_autonomous.preregistration import (
    ADJUDICATION_FILE, CONTRACT, FACTS_FILE, HOLD_FILE, INDEPENDENCE, INSUFFICIENT, MISREAD, REJECTION,
    partition_facts, rejection_decision,
)
from pm_autonomous.seed_protocol import validate_development_protocol
from pm_autonomous.slots import validate_slot_response

HISTORY = Path(__file__).resolve().parents[2] / "research_snapshots/antigravity"
C22 = "ag-8772fb7becd67f27"


@pytest.fixture
def rejected(tmp_path, monkeypatch):
    root = tmp_path / "research"
    cycle = root / "experiments" / C22
    shutil.copytree(HISTORY / "cycles" / C22, cycle)
    (cycle / HOLD_FILE).unlink(missing_ok=True)  # Exercise the pre-transition archive.
    checkpoint = root / "checkpoints/antigravity" / C22
    shutil.copytree(HISTORY / "checkpoints" / C22, checkpoint)
    state = load_json(checkpoint / "PREREGISTRATION_REVIEW.json")["state"]
    state["cycle_path"] = str(cycle)
    state["completed_cycles"] = 0
    atomic_write_json(checkpoint / "PREREGISTRATION_REVIEW.json", {
        "cycle_id": C22, "agent_id": "antigravity", "stage": "PREREGISTRATION_REVIEW", "state": state,
    })
    roles = {}
    for receipt in cycle.glob("roles/*/*-SLOT_RECEIPT.json"):
        slot = load_json(receipt)["slot_id"]
        roles[receipt.parent.name] = root / "slots" / slot
        shutil.copytree(HISTORY / "slots" / slot, root / "slots" / slot)
    registry = root / "authority/DEV_SEED_REGISTRY.json"
    atomic_write_json(registry, {"schema": "pm_dev_seed_registry_v1", "batches": []})
    paths = SimpleNamespace(research_root=root, workspaces_root=tmp_path / "workspaces", agent_id="antigravity")
    monkeypatch.setattr(succession, "require_continuous_authority", lambda _: None)
    ledger = Ledger(root / "registry/events.sqlite")
    ledger.add("FAILURE_REVISION", {"cycle_id": C22, "status": "WAIT_PROTOCOL", "error": REJECTION})
    try:
        yield paths, cycle, state, roles, registry, ledger
    finally:
        ledger.close()


def test_c22_independent_count_action_coverage_and_exact_test(rejected):
    paths, cycle, _, _, _, ledger = rejected
    hold = succession.inspect_prereg_rejection(paths, C22, ledger)
    fact = hold["canonical_facts"]["facts"]
    assert fact["control.action.0.bucket_size_histogram"] == "5:24"
    assert fact["control.action.1.bucket_size_histogram"] == "4:30"
    assert fact["control.action.1.candidate_total"] == 120
    assert fact["control.action.1.covers_all_candidates"] is True
    for shift, action in ((0, 1), (1, 0)):
        prefix = f"control.shift.{shift}."
        assert fact[prefix + "first_physical_action"] == fact[prefix + "second_physical_action"] == action
        assert fact[prefix + "first_all_pass"] and fact[prefix + "second_all_pass"]
    assert Fraction(fact["primary.strict_win_fraction"]) == Fraction(19, 20)
    assert fact["statistics.null_tail"] == "9/256"
    assert Fraction(fact["statistics.alternative_power"]) == Fraction(24134536953, 25600000000)
    assert hold["rejection"]["categories"] == [MISREAD]
    assert [(x["observed"], x["verified"]) for x in hold["rejection"]["fact_comparisons"]] == [(24, 30), (96, 120)]

    proposal = load_json(cycle / "PROPOSAL.json")
    proposal["replay_contract"]["world_mapping"]["partitions"]["control"][1] = [4] * 24
    with pytest.raises(RuntimeError, match="invalid_bucket_partition"):
        validate_development_protocol(proposal, partition_required=True)


def test_preregistration_rejection_refuses_unbound_program_selection(rejected):
    paths, cycle, _, _, _, ledger = rejected
    atomic_write_json(cycle / SELECTION_FILE, {"schema": "pm_program_selection_v1"})
    with pytest.raises(RuntimeError, match="program selection receipt drift"):
        succession.inspect_prereg_rejection(paths, C22, ledger)


def test_contrary_facts_do_not_clear_independence_or_real_contract_objections():
    fact = "control.action.1.bucket_count"
    mismatch = {"kind": "FACT", "fact": fact, "observed": 24, "evidence": "Reported count"}
    response = {"verdict": "REJECTED", "findings": "Synthetic finding", "objections": [mismatch]}
    assert rejection_decision(response, {fact: 30})["categories"] == [MISREAD]
    assert rejection_decision(response, {fact: 24})["categories"] == [CONTRACT]
    assert rejection_decision(response, {})["categories"] == [INSUFFICIENT]
    response["objections"].append({"kind": INDEPENDENCE, "evidence": "Independent evidence required"})
    assert rejection_decision(response, {fact: 30})["categories"] == [INDEPENDENCE]
    assert rejection_decision({"verdict": "REJECTED", "findings": "Unstructured evidence"}, {fact: 30})[
        "categories"
    ] == [INSUFFICIENT]


def test_succession_exact_authorization_crash_recovery_and_no_old_replay(rejected, monkeypatch):
    paths, cycle, state, roles, _, ledger = rejected
    preserved = {p: sha_file(p) for directory in [cycle, *roles.values()]
                 for p in directory.rglob("*") if p.is_file()}
    hold = succession.inspect_prereg_rejection(paths, C22, ledger)
    sha = digest(hold)
    with pytest.raises(RuntimeError, match="explicit succession"):
        succession.journal_successor(paths, C22, state, ledger)
    with pytest.raises(RuntimeError, match="explicit succession"):
        succession.journal_successor(paths, C22, state, ledger, prereg_rejection_sha256="0" * 64)

    class Killed(BaseException):
        pass

    with monkeypatch.context() as edits:
        edits.setattr(ledger, "add", Mock(side_effect=Killed))
        with pytest.raises(Killed):
            succession.journal_successor(paths, C22, state, ledger, prereg_rejection_sha256=sha)
    child, receipt = succession.journal_successor(paths, C22, state, ledger, prereg_rejection_sha256=sha)
    assert child != cycle
    assert not (child / "roles").exists()
    assert ledger.records(succession.EVENT) == [receipt]
    assert succession.journal_successor(paths, C22, state, ledger, prereg_rejection_sha256=sha) == (child, receipt)
    assert succession.verify_successor(paths, child, ledger) == receipt
    assert all(sha_file(path) == expected for path, expected in preserved.items())
    assert hold == load_json(cycle / HOLD_FILE)
    assert hold["rejection"]["verdict"] == "REJECTED"
    backend = Mock()
    with pytest.raises(RuntimeError, match=REJECTION):
        runtime.preflight(paths, backend, cycle, {}, {})
    backend.partition_review_turn.assert_not_called()
    with pytest.raises(RuntimeError, match="preregistration_rejected_before_cpu"):
        proposal = load_json(cycle / "PROPOSAL.json")
        protocol = validate_development_protocol(proposal, partition_required=True)
        runtime.run_and_verify(cycle, cycle / "INPUT.json", proposal, protocol, load_json(cycle / runtime.LOCK),
                               cycle / "stop", Mock())
    assert not (cycle / "INPUT.json").exists()


def test_successor_rejects_late_ledger_slot_or_seed_drift(rejected):
    paths, cycle, state, roles, registry, ledger = rejected
    sha = digest(succession.inspect_prereg_rejection(paths, C22, ledger))
    raw = next(roles[runtime.REVIEW_JOB].glob("CODEX_CLI/attempt-*/response.json"))
    original = raw.read_bytes()
    raw.write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="raw role response drift"):
        succession.inspect_prereg_rejection(paths, C22, ledger)
    raw.write_bytes(original)
    atomic_write_json(registry, {"schema": "pm_dev_seed_registry_v1", "batches": [
        {"purpose": f"unexpected-hypothesis:{C22}", "seeds": [10**12]},
    ]})
    with pytest.raises(RuntimeError, match="seeds already issued"):
        succession.inspect_prereg_rejection(paths, C22, ledger)
    atomic_write_json(registry, {"schema": "pm_dev_seed_registry_v1", "batches": []})
    atomic_write_json(cycle / "PARTITION_EXECUTOR_INTENT.json", {})
    with pytest.raises(RuntimeError, match="UNKNOWN_OUTCOME"):
        succession.inspect_prereg_rejection(paths, C22, ledger)
    (cycle / "PARTITION_EXECUTOR_INTENT.json").unlink()
    ledger.add("UNRELATED", {})
    with pytest.raises(RuntimeError, match="not the current ledger head"):
        succession.journal_successor(paths, C22, state, ledger, prereg_rejection_sha256=sha)


def test_fresh_review_freezes_only_new_preregistration_and_holds_on_rejection(rejected, monkeypatch):
    paths, old, _, roles, _, _ = rejected
    child = paths.research_root / "experiments/ag-fresh"
    proposal = load_json(old / "PROPOSAL.json")
    proposal.update(question="Fresh preregistered question", hypothesis_id="H-FRESH")
    atomic_write_json(child / "PROPOSAL.json", proposal)
    secret = load_json(next(roles[runtime.REVIEW_JOB].glob("CODEX_CLI/attempt-*/response.json")))["findings"]
    protocol = validate_development_protocol(proposal, partition_required=True)
    lock = runtime.make_lock(child / "PROPOSAL.json", protocol)
    facts = partition_facts(proposal, lock, protocol)
    request = {"prompt": runtime.review_prompt(proposal, lock, facts),
               "source": runtime.review_source(proposal, lock, child.name, facts),
               "output_schema": runtime.STRUCTURED_REVIEW_SCHEMA}
    assert "Fresh preregistered question" in request["prompt"]
    assert "control.action.1.bucket_count" in request["prompt"]
    assert secret not in request["prompt"]
    assert str(10**12 + 151) not in request["prompt"]
    assert roles[runtime.REVIEW_JOB].name not in request["prompt"]
    review = {"verdict": "REJECTED", "findings": "Other scientific issue",
              "contract_sha256": digest(lock), "objections": [{"kind": CONTRACT, "evidence": "Unjustified estimand"}]}
    assert validate_slot_response("reviewer", request, review) == review
    with pytest.raises(RuntimeError, match="invalid_preregistration_objections"):
        validate_slot_response("reviewer", request, {**review, "verdict": "APPROVED"})
    backend = SimpleNamespace(partition_review_turn=Mock(return_value=review))
    monkeypatch.setattr(runtime, "verify_prereg_review", Mock(return_value={"synthetic": True}))
    with pytest.raises(RuntimeError, match=REJECTION):
        runtime.preflight(paths, backend, child, proposal, protocol)
    assert backend.partition_review_turn.call_count == 1
    assert load_json(child / FACTS_FILE) == facts
    assert load_json(child / ADJUDICATION_FILE)["decision"]["categories"] == [CONTRACT]
    assert not (child / "PARTITION_PREREG_REVIEW.json").exists()
    assert not (child / "INPUT.json").exists()
