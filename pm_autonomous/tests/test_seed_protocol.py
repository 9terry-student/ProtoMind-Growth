from pathlib import Path
from uuid import uuid4

import pytest

from pm_autonomous.core import Ledger, atomic_write_json, load_json, sha_file
from pm_autonomous.engine import AntigravityResearchEngine, record_development_input_hold
from pm_autonomous.seed_protocol import replay_values, score_development_protocol, validate_development_protocol
from pm_autonomous.slots import RoleSlotLedger
from pm_autonomous.succession import EVENT, journal_successor, verify_successor
from pm_autonomous.tests.test_codex_continuous import _workspace
from pm_autonomous.tests.test_codex_orchestrator import _legacy_attempt
from pm_autonomous.tests.test_p18_theory_creation import _p18_proposal
from pm_autonomous import codex_orchestrator as worker


@pytest.mark.parametrize("bad", [
    {"dev_seed_count": None}, {"dev_seed_count": 3}, {"min_eligible_plans": 2}, {"replay_contract": None},
    {"data_split": "Development seeds: 8. 24 fresh development seeds."},
    {"budget_ceiling": {"preregistered_budget_seconds": 20}},
    {"statistical_plan": {"minimum_wins": 4, "estimand": "effect", "alpha": .05,
                          "min_effect": .2, "alternative_win_probability": .9, "minimum_power": .8}},
])
def test_reject_before_issuance(tmp_path, monkeypatch, bad):
    paths, _ = _workspace(tmp_path, monkeypatch)
    cycle = paths.research_root / "experiments/ag-fixture"
    engine = AntigravityResearchEngine(paths, continuous_codex=True)
    before = {p.name: sha_file(p) for p in (paths.research_root / "authority").glob("*REGISTRY.json")}
    with pytest.raises(RuntimeError, match="WAIT_PROTOCOL:seed_contract"):
        engine._build_research_port_and_input(
            proposal=_p18_proposal(paths.baseline_commit, **({"budget_ceiling": {"preregistered_budget_seconds": 150}} | bad)),
            cycle_dir=cycle, memory={},
        )
    assert not cycle.exists()
    assert before == {p.name: sha_file(p) for p in (paths.research_root / "authority").glob("*REGISTRY.json")}


def test_issuance_and_statistical_binding(tmp_path, monkeypatch):
    paths, _ = _workspace(tmp_path, monkeypatch)
    cycle = paths.research_root / "experiments/ag-fixture"
    proposal = _p18_proposal(paths.baseline_commit, budget_ceiling={"preregistered_budget_seconds": 150})
    atomic_write_json(cycle / "PROPOSAL.json", proposal)
    runner = AntigravityResearchEngine(paths, continuous_codex=True)
    _, path = runner._build_research_port_and_input(proposal=proposal, cycle_dir=cycle, memory={})
    inp = load_json(path)
    assert len(set(inp["dev_seeds"])) == 8
    assert not set(inp["dev_seeds"]) & set(inp["excluded_confirmation_seeds"])
    assert inp["development_protocol_sha256"] == sha_file(cycle / "DEVELOPMENT_PROTOCOL.json")
    assert runner._build_research_port_and_input(proposal=proposal, cycle_dir=cycle, memory={})[1] == path
    receipt = validate_development_protocol(proposal)
    both = {"metrics": {"paired_effects": [0.9] * 7 + [0.2]}}
    assert score_development_protocol(receipt, both, both)["wins"] == 7
    atomic_write_json(path, {**inp, "dev_seeds": inp["dev_seeds"][:-1]})
    with pytest.raises(RuntimeError, match="INTEGRITY_FAILURE:issued development seeds"):
        runner._build_research_port_and_input(proposal=proposal, cycle_dir=cycle, memory={})


def test_protocol_successor_keeps_old_issuance_and_receipts(tmp_path, monkeypatch):
    paths, _ = _workspace(tmp_path, monkeypatch)
    root = paths.research_root
    held = root / "experiments/ag-protocol-fixture"
    proposal = _p18_proposal(paths.baseline_commit, hypothesis_id="H-PROTOCOL-HELD")
    proposal.pop("dev_seed_count")
    seeds = [10**12 + 1, 10**12 + 2, 10**12 + 3]
    atomic_write_json(held / "PROPOSAL.json", proposal)
    atomic_write_json(held / "INPUT.json", {"dev_seeds": seeds})
    from pm_autonomous.slots import PM_ROLE_SCHEMAS
    slots = RoleSlotLedger(root)

    def allocate(role, **extra):
        schema = PM_ROLE_SCHEMAS[role]
        slot = slots.allocate(cycle_id=held.name, role=role, request={
            "prompt": "Synthetic fixture", "output_schema": schema, **extra,
        }, provenance={})
        slots.claim_intent(slot, execution_mode="LIVE_CODEX_SLOT_AGENT")
        atomic_write_json(slot / "OUTPUT_SCHEMA.json", schema)
        return slot

    original = allocate("executor")
    import json
    _legacy_attempt(original, json.dumps({"response_json": r'{"python_source":"\0"}'}))
    status = {"status": "AWAITING_AGENT_TURN", "pending_slot": {
        "slot_id": original.name, "slot_dir": str(original), "cycle_id": held.name, "role": "executor",
    }}
    worker.service_slot(root, status, "unused", [], retry=False, authorize_response_repair=True)
    authorization = load_json(original / "CODEX_CLI/attempt-01/RESPONSE_REPAIR_AUTHORIZATION.json")
    for role, slot, payload in (
        ("director", allocate("director"), proposal),
        ("executor", allocate("executor", response_repair_of=authorization),
         {"summary": "synthetic", "python_source": "pass"}),
    ):
        cap = slots.commit_result(slot, response=payload, execution_provenance="LIVE_CODEX_SLOT_AGENT",
                                  subagent_conversation_id=str(uuid4()))
        atomic_write_json(held / "roles" / role / f"{role}-SLOT_RECEIPT.json",
                          {"slot_id": slot.name, "ledger_hash": cap["ledger_hash"]})
    record_development_input_hold(held, 24, original.name)
    atomic_write_json(root / "authority/DEV_SEED_REGISTRY.json", {"batches": [{
        "purpose": f"{proposal['hypothesis_id']}:{held.name}", "seeds": seeds, "min_eligible_plans": 0,
    }]})
    before = {p: sha_file(p) for p in held.rglob("*") if p.is_file()}
    db = Ledger(root / "registry/events.sqlite")
    try:
        db.add("FAILURE_REVISION", {"cycle_id": held.name, "status": "WAIT_PROTOCOL"})
        state = {"status": "WAIT_PROTOCOL", "cycle_path": str(held)}
        successor, context = journal_successor(paths, held.name, state, db)
        assert journal_successor(paths, held.name, state, db)[0] == successor
        assert db.records(EVENT) == [context]
        assert successor != held and verify_successor(paths, successor, db) == context
        assert all(sha_file(p) == value for p, value in before.items())
        atomic_write_json(held / "INPUT.json", {"dev_seeds": []})
        with pytest.raises(RuntimeError, match="INTEGRITY_FAILURE:protocol hold"):
            verify_successor(paths, successor, db)
    finally:
        db.close()



def test_windows_atomic_status_retries_transient_sharing_violation(tmp_path, monkeypatch):
    from pm_autonomous import core

    replace = core.os.replace
    attempts = []

    def briefly_busy(src, dst):
        attempts.append(dst)
        if len(attempts) == 1:
            exc = PermissionError("synthetic Windows sharing violation")
            exc.winerror = 32
            raise exc
        return replace(src, dst)

    monkeypatch.setattr(core.os, "replace", briefly_busy)
    target = tmp_path / "state.json"
    atomic_write_json(target, {"status": "WAIT_RESET"})
    assert attempts == [target, target]
    assert load_json(target)["status"] == "WAIT_RESET"
    assert not list(tmp_path.glob("*.tmp"))



def test_seed_draws_replay_without_order_or_implementation_dependencies():
    draws = {"hidden": 3, "offset": 16}
    first = replay_values(1000000000000, draws)
    assert first == replay_values(1000000000000, dict(reversed(tuple(draws.items()))))
    assert 0 <= first["hidden"] < 3 and 0 <= first["offset"] < 16
    assert first == {"hidden": 1, "offset": 11}
