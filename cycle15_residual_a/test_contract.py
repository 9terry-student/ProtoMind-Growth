"""Track A edge cases and tamper tests. Historical files are read only."""
import json
from pathlib import Path
import sys

import pytest

from pm_autonomous.c15_lock import PRIMARY, STATUSES
from pm_autonomous.c15_lock_custody import seal

from .audit import edge_cases
from .custody import BLOCKED, public_receipt, request_release
from .propagation import archive_incidents, dependencies
from .trust import ROLE_READ, authorize, canonical, digest, reconcile_unknown, stage_one, verify_manifest


def test_complete_dependency_inventory():
    table = dependencies()
    assert len(table) == len(PRIMARY) + 36
    assert set(PRIMARY) <= set(table)
    assert all(bool(row.inputs) and bool(row.arms) for row in table.values())
    assert table["full_change_B"].inputs == {"pre_B", "post_B"}
    assert table["M_at_S1"].inputs == {"post_A", "post_B"}
    assert table["S_at_M1"].inputs == {"B_revalidation"}
    assert table["full_minus_fixed:11/fixed"].track == "one"
    assert edge_cases()["precedence"] == STATUSES


@pytest.mark.parametrize("case,status", [
    ("seven_plus_late", "INTEGRITY_FAILURE"),
    ("eligibility_and_oracle", "INTEGRITY_FAILURE"),
    ("zero_sst_and_checkpoint_tamper", "INTEGRITY_FAILURE"),
    ("partial_measurement_and_missed_gate", "INDETERMINATE_MEASUREMENT"),
    ("cpu_overrun_with_outputs", "BUDGET_FAILURE"),
])
def test_compound_cases(case, status):
    assert edge_cases()["cases"][case]["bundle_status"] == status


def test_partial_instruments_do_not_erase_independent_gate_miss():
    result = edge_cases()["cases"]["partial_measurement_and_missed_gate"]["estimands"]
    assert result["full_post_A"]["primary_gate"] == "MISSED"
    assert result["S_at_M1"]["primary_gate"] == "UNASSESSED"
    assert result["M_at_S1"]["primary_gate"] == "MET"
    assert result["B_revalidation:01/00"]["status"] == "VALID_PASS"


def test_historical_world_pass_does_not_apply_aggregate_threshold_per_world():
    result = edge_cases()["historical_full_post_A"]
    assert result["primary_gate"] == "MISSED"
    assert result["status"] == "VALID_REJECT"
    assert result["raw_mean"] == pytest.approx(.41603560342694934)
    assert all(row["eligibility"] == "ELIGIBLE" and row["calculation"] == "COMPUTABLE"
               for row in result["worlds"].values())


def test_honest_shortage_and_mismatch():
    records = [(str(i), i, True) for i in range(7)]
    assert [r.code for r in archive_incidents(records, [r[0] for r in records], 8, "w")] == ["archive_shortage"]
    assert [r.code for r in archive_incidents(records[::-1], [], 8, "w")] == ["archive_receipt_mismatch"]
    assert len(archive_incidents(records + [("late", 8, True)], ["late"], 8, "w")) == 3


def terminal():
    prior = {"status": "UNKNOWN_OUTCOME", "intent_sha256": "a"*64, "run_id": "run-1"}
    audit = {"schema": "c15-terminal-audit-v1", "intent_sha256": "a"*64, "run_id": "run-1",
             "terminal_manifest_sha256": "b"*64, "terminal_meter_sha256": "c"*64, "verified_status": "VALID_REJECT"}
    return prior, audit


def test_terminal_receipt_reconciliation_never_relaunches():
    prior, audit = terminal()
    payload = canonical(audit)
    result = reconcile_unknown(prior, payload, digest(payload))
    assert result["original_status"] == prior["status"] == "UNKNOWN_OUTCOME"
    assert result["reconciled_status"] == "VALID_REJECT"
    assert not result["relaunch_allowed"]
    assert edge_cases()["cases"]["unknown_then_trusted_receipt"]["reconciled_status"] == "VALID_REJECT"


@pytest.mark.parametrize("key,value", [("intent_sha256", "1"*64), ("run_id", "other"), ("terminal_meter_sha256", "")])
def test_reject_unrelated_or_incomplete_receipt(key, value):
    prior, audit = terminal()
    payload = canonical(audit | {key: value})
    with pytest.raises(ValueError):
        reconcile_unknown(prior, payload, digest(payload))


@pytest.fixture
def envelope(tmp_path):
    world, name = "c15-v2-fixture-00", "two-11-post.json"
    contract = {"supervisor_id": "fixture", "runtime": {"python": sys.version},
                "source_sha256": {"source": "1"*64}, "spec_sha256": "2"*64, "intent_sha256": "3"*64}
    source = tmp_path / "source"
    (source / world).mkdir(parents=True)
    checkpoint = canonical({"schema": "pm_c15_checkpoint_candidate_3", "arm": "11", "phase": "post",
                            "world": world, "state": {}})
    (source / world / name).write_bytes(checkpoint)
    manifest = {"schema": "c15-synthetic-supervisor-v1", "contract": contract.copy(), "members": [
        {"world": world, "name": name, "track": "two", "arm": "11", "stage": "post", "sha256": digest(checkpoint)}]}
    return source, world, name, manifest, contract


def test_concurrent_replacement_requires_supervisor_pin(envelope, tmp_path):
    source, world, name, manifest, contract = envelope
    raw = canonical(manifest)
    pin = digest(raw)
    assert stage_one(raw, pin, contract, source, tmp_path / "correct", world, name)
    changed = json.loads((source / world / name).read_bytes())
    changed["state"] = {"different": True}
    data = canonical(changed)
    (source / world / name).write_bytes(data)
    with pytest.raises(ValueError, match="checkpoint disagrees"):
        stage_one(raw, pin, contract, source, tmp_path / "bad-checkpoint", world, name)
    manifest["members"][0]["sha256"] = digest(data)
    with pytest.raises(ValueError, match="manifest digest mismatch"):
        stage_one(canonical(manifest), pin, contract, source, tmp_path / "bad-manifest", world, name)


@pytest.mark.parametrize("key,value", [("source_sha256", {"source": "4"*64}), ("intent_sha256", "4"*64),
                                      ("spec_sha256", "4"*64), ("runtime", {"python": "other"}),
                                      ("supervisor_id", "worker")])
def test_provenance_requires_expected_contract(envelope, key, value):
    _, _, _, manifest, contract = envelope
    manifest["contract"][key] = value
    raw = canonical(manifest)
    with pytest.raises(ValueError, match="provenance"):
        verify_manifest(raw, digest(raw), contract)


@pytest.mark.parametrize("key,value", [("world", "../outside"), ("track", "unknown"),
                                      ("arm", "outside"), ("stage", "completion"), ("name", "../two-11-post.json")])
def test_reject_invalid_member_binding(envelope, key, value):
    _, _, _, manifest, contract = envelope
    manifest["members"][0][key] = value
    raw = canonical(manifest)
    with pytest.raises(ValueError, match="binding"):
        verify_manifest(raw, digest(raw), contract)


@pytest.mark.parametrize("role", ROLE_READ)
def test_forbidden_role_resources(role):
    for forbidden in {"oracle", "private_world", "official_ledger_read", "history_registry", "sealed_assignments"}:
        if forbidden in ROLE_READ[role]:
            authorize(role, forbidden)
        else:
            with pytest.raises(PermissionError):
                authorize(role, forbidden)


def test_custody_inert_commitments_and_approval():
    partitions = {p: [f"c15-custody-fixture-{p}-{i}" for i in range(5)]
                  for p in ("development", "confirmation", "reproduction")}
    history = {key: [f"c15-custody-fixture-prior-{key}"] for key in ("development", "confirmation", "followup")}
    public, _ = seal(history, partitions, "a"*64)
    index = public_receipt("a"*64, digest(canonical(history)), public, "synthetic-reviewer")
    approval = {"scope": "SYNTHETIC_INTERFACE_ONLY", "partition": "confirmation", "role": "confirm_executor",
                "recipient": "fixture-executor", "commitment": public["confirmation"], "lock_sha256": "a"*64,
                "inventory_commitment_sha256": index["inventory_commitment_sha256"]}
    receipt = request_release(index, "confirmation", "confirm_executor", "fixture-executor", approval)
    assert receipt["official_status"] == BLOCKED
    assert receipt["official_seed_release"] is False
    with pytest.raises(PermissionError):
        request_release(index, "confirmation", "confirm_executor", "other", approval)
    partitions["reproduction"][0] = history["confirmation"][0]
    with pytest.raises(ValueError, match="prior world reuse"):
        seal(history, partitions, "a"*64)
