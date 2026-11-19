from fractions import Fraction
from hashlib import sha256
from itertools import accumulate
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from pm_autonomous.core import (
    CONTINUOUS_AUTONOMOUS_AUTHORITY_ID, Ledger, atomic_write_json, digest, load_json, sha_file,
)
from pm_autonomous.inquiry import cycle_goal_snapshot, inquiry_cycle_evidence, inquiry_summary
from pm_autonomous.roles import CodexSlotBackend
from pm_autonomous.seed_protocol import validate_development_protocol
from pm_autonomous.slots import AwaitingAgentTurn
from pm_autonomous.succession import PARTITION_POWER_HOLD, PREREGISTRATION_SUCCESSION, journal_successor, verify_successor


REPO = Path(__file__).resolve().parents[2]
DOCS = REPO / "docs"
HISTORY = REPO / "research_snapshots/antigravity"
C21 = "ag-94d8efa143414624"


def test_constitution_regression_and_mirror():
    revision = load_json(DOCS / "RESEARCH_CONSTITUTION_REVISION.json")
    current = (DOCS / "RESEARCH_CONSTITUTION.md").read_bytes()
    previous = (HISTORY / "authority/RESEARCH_CONSTITUTION.md").read_bytes().replace(b"\r\n", b"\n")
    old_blob = sha1_git_blob(previous)
    assert old_blob == revision["previous_git_blob"] == "d4ef7270aa08c1100a3e1fc6bbb9e0258d631e71"
    assert current == (DOCS / "PROTOMIND_LONG_TERM_MASTER_PLAN.md").read_bytes()
    assert sha256(current).hexdigest() == revision["sha256"]
    old_prefix, old_sections = previous.split(b"### P18.", 1)
    prefix, sections = current.split(b"### P18.", 1)
    assert prefix == old_prefix
    old_p18 = old_sections.split(b"\n---", 1)[0]
    new_p18 = sections.split(b"\n---", 1)[0]
    assert set(old_p18.splitlines()) <= set(new_p18.splitlines())
    assert b"### P19." not in current
    assert "내재적 탐구 동기".encode() in new_p18
    assert "지식과 추론 도구".encode() in new_p18
    assert "가설 창조와 지식 체계 재구성".encode() in new_p18
    assert b"Autonomous Scientific Inquiry" in current
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "research_snapshots/antigravity/authority/RESEARCH_CONSTITUTION.md"],
                   cwd=REPO, check=True)


def sha1_git_blob(content):
    from hashlib import sha1

    return sha1(f"blob {len(content)}".encode() + bytes(1) + content).hexdigest()


def test_new_director_receives_bound_goal_and_legacy_goal_is_retained(tmp_path):
    goal = {"authority_id": CONTINUOUS_AUTONOMOUS_AUTHORITY_ID}
    legacy = tmp_path / "legacy.json"
    atomic_write_json(legacy, goal)
    assert cycle_goal_snapshot(REPO, legacy, goal) == goal

    cycle = tmp_path / "experiments/ag-inquiry"
    snapshot_path = cycle / "GOAL_SNAPSHOT.json"
    snapshot = cycle_goal_snapshot(REPO, snapshot_path, goal)
    assert snapshot["constitution_revision"]["revision"] == "2026-11-19-p18-inquiry"
    assert snapshot["constitution_p18"].startswith("### P18.")
    assert cycle_goal_snapshot(tmp_path, snapshot_path, goal) == snapshot
    with pytest.raises(AwaitingAgentTurn) as pending:
        CodexSlotBackend(tmp_path).director_turn(cycle / "roles/director", {"goal": snapshot})
    request = load_json(Path(pending.value.slot_dir) / "REQUEST.json")
    assert request["source"]["goal_sha256"] == digest(snapshot)
    assert request["source"]["constitution_revision"] == snapshot["constitution_revision"]["revision"]
    assert "causal contribution" in request["prompt"]
    atomic_write_json(snapshot_path, {**snapshot, "constitution_p18": "tampered"})
    with pytest.raises(RuntimeError, match="INTEGRITY_FAILURE:frozen Director goal drift"):
        cycle_goal_snapshot(REPO, snapshot_path, goal)


def test_role_labels_candidate_selection_and_leakage_do_not_credit_core_discovery():
    reviewed = {
        "cycle_id": "ag-external", "hypothesis_origin": "EXTERNAL_RESEARCH_AGENT",
        "reviewer_verdict": "VERIFIED_RESEARCH", "metrics": {"wins": 8, "minimum_wins": 7},
        "budget_audit": {"budget_exceeded": False},
        "empirical_replay_provenance": "INDEPENDENT_TRUSTED_PARTITION_IMPLEMENTATIONS",
        "core_generated_discoveries": {"question": "asserted by role", "count": 8},
    }
    claimed = {
        **reviewed, "cycle_id": "ag-claimed", "hypothesis_origin": "PROTOMIND_CORE_GENERATED",
        "independent_core_discovery_eligible": True, "discovery_tier": "HUMAN_UNKNOWN_DISCOVERY",
    }
    rejected = {**reviewed, "cycle_id": "ag-rejected", "reviewer_verdict": "REJECTED"}
    evaluator = {**reviewed, "cycle_id": "ag-oracle", "hypothesis_origin": "EVALUATOR_ONLY"}
    summary = inquiry_summary([reviewed, claimed, rejected, evaluator], {"revisions": 42})
    assert summary["verified_external_development_success_cycles"] == ["ag-external"]
    assert summary["verified_supplied_candidate_selection_cycles"] == ["ag-external"]
    assert summary["core_generated_questions"] == summary["core_generated_hypotheses"] == 0
    assert summary["core_generated_verified_knowledge"] == summary["human_unknown_discoveries"] == 0
    assert summary["failed_core_inquiry_attempts"] is None
    assert inquiry_cycle_evidence(partition_replay=True, external_transfer=False)["candidate_selection"] == (
        "EXTERNALLY_SUPPLIED_PARTITION_RULE"
    )
    assert inquiry_cycle_evidence(partition_replay=False, external_transfer=True)["information_flow"] == (
        "EXTERNAL_KNOWLEDGE_TRANSFER"
    )


def test_c21_hold_math_and_idempotent_unissued_succession(tmp_path, monkeypatch):
    from pm_autonomous import succession

    root = tmp_path / "research"
    held = root / "experiments" / C21
    shutil.copytree(HISTORY / "cycles" / C21, held, copy_function=shutil.copyfile)
    pointer = load_json(held / "roles/director/director-SLOT_RECEIPT.json")
    slot_id = pointer["slot_id"]
    shutil.copytree(HISTORY / "slots" / slot_id, root / "slots" / slot_id, copy_function=shutil.copyfile)
    checkpoint = root / "checkpoints/antigravity" / C21
    shutil.copytree(HISTORY / "checkpoints" / C21, checkpoint, copy_function=shutil.copyfile)
    atomic_write_json(root / "authority/DEV_SEED_REGISTRY.json", {"batches": []})
    held_state = {"status": "WAIT_PROTOCOL", "reason": PARTITION_POWER_HOLD,
                  "stage": "VALIDATE_PROPOSAL", "cycle_path": str(held)}
    proposal = load_json(held / "PROPOSAL.json")
    first, second = proposal["replay_contract"]["world_mapping"]["partitions"]["primary"]

    def passing_truths(buckets):
        edges = list(accumulate(buckets, initial=0))
        return {truth for start, end in zip(edges, edges[1:]) if end - start <= 5 for truth in range(start, end)}

    assert passing_truths(first) - passing_truths(second) == set(range(6, 14))
    assert Fraction(len(passing_truths(first) - passing_truths(second)), sum(first)) == Fraction(2, 5)
    with pytest.raises(RuntimeError, match=PARTITION_POWER_HOLD):
        validate_development_protocol(proposal, partition_required=True)

    paths = SimpleNamespace(research_root=root, workspaces_root=tmp_path / "workspaces", agent_id="antigravity")
    monkeypatch.setattr(succession, "require_continuous_authority", lambda p: None)
    before = {p: sha_file(p) for d in (held, checkpoint) for p in d.rglob("*") if p.is_file()}
    ledger = Ledger(root / "registry/events.sqlite")
    try:
        ledger.add("FAILURE_REVISION", {"cycle_id": C21, "status": "WAIT_PROTOCOL", "error": PARTITION_POWER_HOLD})
        child, receipt = journal_successor(paths, C21, held_state, ledger)
        assert child != held and receipt["schema"] == PREREGISTRATION_SUCCESSION
        assert receipt["fixture_strict_win_fraction"] == "2/5"
        assert journal_successor(paths, C21, held_state, ledger) == (child, receipt)
        assert verify_successor(paths, child, ledger) == receipt
        assert all(sha_file(p) == value for p, value in before.items())
        atomic_write_json(held / "INPUT.json", {"dev_seeds": []})
        with pytest.raises(RuntimeError, match="UNKNOWN_OUTCOME:held partition has post-Director evidence"):
            verify_successor(paths, child, ledger)
    finally:
        ledger.close()
