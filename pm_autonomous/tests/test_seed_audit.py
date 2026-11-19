
from fractions import Fraction
from math import comb
from pathlib import Path
import json
import shutil
import subprocess

import pytest

from pm_autonomous import blind_env, seed_audit_job
from pm_autonomous.core import canonical, load_json, once_write_json
from pm_autonomous.partition_runtime import make_lock
from pm_autonomous.seed_audit import (
    INFERENCE, MAX_SEED, MIN_SEED, binomial_tail, collision_bound, freeze_population,
    inference_bounds, protocol_receipt,
)
from pm_autonomous.seed_protocol import score_development_protocol, validate_development_protocol

REPO = Path(__file__).resolve().parents[2]
C23 = REPO / "research_snapshots/antigravity/cycles/ag-40546fd1d78ebad6"


def test_independent_node_vectors_and_worlds():
    receipt = protocol_receipt()
    test = seed_audit_job.validation(load_json(C23 / "PROPOSAL.json")["replay_contract"], receipt)
    assert test["vectors_verified"] == 6 and test["synthetic_pairs_verified"] == 65


@pytest.mark.parametrize("seed,label", [
    ("01000000000000", "truth"), ("1000000000000:truth", "truth"),
    ("9223372036854775808", "truth"), (1000000000000, "truth"), ("1000000000000", "truth\n"),
    ("1000000000000", "truth:shift"), ("1000000000000", "trüth"), ("999999999999", "truth"),
])
def test_independent_input_encoding_refuses_ambiguous_or_out_of_range(seed, label):
    result = subprocess.run(
        [shutil.which("node"), str(REPO / "tools/verify_seed_replay.mjs"), "vectors"],
        input=canonical([{"seed_decimal": seed, "label": label, "modulus": 64}]),
        encoding="utf-8", capture_output=True, check=False,
    )
    assert result.returncode != 0 and "Invalid seed, label or modulus" in result.stderr


def test_original_lock_and_conservative_prospective_score(tmp_path):
    proposal = load_json(C23 / "PROPOSAL.json")
    original = tmp_path / "PROPOSAL.json"
    once_write_json(original, proposal)
    previous = validate_development_protocol(proposal, partition_required=True)
    assert make_lock(original, previous) == load_json(C23 / "PARTITION_REPLAY_LOCK.json")
    assert "seed_inference" not in previous
    proposal["seed_inference"] = INFERENCE
    current = validate_development_protocol(proposal, partition_required=True)
    outcome = {"metrics": {"paired_effects": [1] * 12 + [0, -1, 0, 0]}}
    scored = score_development_protocol(current, outcome, outcome)
    assert scored["passes"] and scored["wins"] == 12
    upper, lower = inference_bounds(16, 12, Fraction(17, 20))
    assert Fraction(scored["one_sided_p_upper_exact"]) == upper == Fraction(2517, 65536) + collision_bound(16)
    assert lower == Fraction(24142117644089606557, 26214400000000000000) - collision_bound(16)
    proposal["statistical_plan"]["alpha"] = 2517 / 65536
    with pytest.raises(RuntimeError, match="finite-population"):
        validate_development_protocol(proposal, partition_required=True)


def test_bound_against_exact_hypergeometric():
    for size in range(8, 16):
        for wins in range(size + 1):
            for sample in (3, 5):
                for threshold in range(sample + 1):
                    finite = Fraction(sum(comb(wins, k) * comb(size - wins, sample - k)
                                          for k in range(threshold, sample + 1)), comb(size, sample))
                    iid = binomial_tail(sample, threshold, Fraction(wins, size))
                    assert abs(finite - iid) <= collision_bound(sample, size)


def test_ordered_batch_resume_never_filters_or_reissues(tmp_path, monkeypatch):
    registry = tmp_path / "authority/DEV_SEED_REGISTRY.json"
    registry.parent.mkdir()
    confirmation = registry.with_name("SEED_REGISTRY.json")
    confirmation.write_text(json.dumps({"seeds": [MIN_SEED + 1]}))
    frozen = min(blind_env.FROZEN_V101_CONFIRMATION_SEEDS)
    candidates = iter([MIN_SEED - 1, frozen, MIN_SEED + 1, MAX_SEED, MAX_SEED, MIN_SEED, MIN_SEED + 2])
    seen = []

    def draw(bits):
        assert bits == 63
        seed = next(candidates)
        seen.append(seed)
        return seed

    monkeypatch.setattr(blind_env.secrets, "randbits", draw)
    purpose = "hypothesis:ag-fixed"
    options = {"registry_path": registry, "purpose": purpose, "existing_exclude": [MIN_SEED + 1]}
    frozen_population = freeze_population(tmp_path, purpose)
    assert blind_env.generate_disjoint_dev_seeds(3, **options, resume_registered_batch=True) == [
        MAX_SEED, MIN_SEED, MIN_SEED + 2,
    ]
    saved = registry.read_bytes()
    assert len(seen) == 7
    assert freeze_population(tmp_path, purpose, allow_issued=True) == frozen_population
    with pytest.raises(RuntimeError, match="unexpected development batch"):
        freeze_population(tmp_path, purpose)
    assert blind_env.generate_disjoint_dev_seeds(3, **options, resume_registered_batch=True) == [
        MAX_SEED, MIN_SEED, MIN_SEED + 2,
    ]
    with pytest.raises(RuntimeError, match="already issued"):
        blind_env.generate_disjoint_dev_seeds(3, **options)
    with pytest.raises(RuntimeError, match="registered development seed batch differs"):
        blind_env.generate_disjoint_dev_seeds(2, **options, resume_registered_batch=True)
    assert registry.read_bytes() == saved and len(seen) == 7
    proposal = load_json(C23 / "PROPOSAL.json")
    proposal["min_eligible_plans"] = 1
    with pytest.raises(RuntimeError, match="unfiltered"):
        validate_development_protocol(proposal, partition_required=True)


def test_duplicate_labels_and_nonstandard_json_are_rejected():
    from pm_autonomous.codex_orchestrator import _strict_json

    with pytest.raises(ValueError):
        _strict_json('{"draws":{"truth":64,"truth":8}}')
    proposal = load_json(C23 / "PROPOSAL.json")
    proposal["replay_contract"]["world_mapping"]["streams"]["symbol_shift"] = "truth"
    with pytest.raises(RuntimeError, match="invalid_stream_labels"):
        validate_development_protocol(proposal, partition_required=True)


def test_audit_response_is_bound_to_an_independent_terminal_turn(tmp_path, monkeypatch):
    from pm_autonomous import codex_orchestrator

    replay = load_json(C23 / "PROPOSAL.json")["replay_contract"]
    task = seed_audit_job.task_document(
        {"held_cycle_id": "ag-example", "predecessor_ledger_hash": "fixture"}, replay,
    )
    point = seed_audit_job.job_dir(tmp_path, task)
    thread = "00000000-0000-4000-a000-000000000001"
    monkeypatch.setattr(seed_audit_job, "validation", lambda *_: {"synthetic_pairs_verified": 65})
    monkeypatch.setattr(codex_orchestrator, "observe_quota", lambda *_: {
        "source": "codex_app_server:account/rateLimits/read", "spend_control_reached": False,
        "credits": {"hasCredits": False, "unlimited": False, "balance": "0"},
    })

    def launch(_cli, attempt, _timeout, _stop):
        audit_sha = load_json(attempt / "DISPATCH.json")["binding"]["audit_sha256"]
        response = {"verdict": "APPROVED", "audit_sha256": audit_sha, "findings": "Fixture response."}
        events = [
            {"type": "thread.started", "thread_id": thread},
            {"type": "turn.started"},
            {"type": "item.completed", "item": {"type": "agent_message",
                                               "text": canonical({"response_json": canonical(response)})}},
            {"type": "turn.completed", "usage": {}},
        ]
        (attempt / "events.jsonl").write_text("\n".join(map(canonical, events)), encoding="utf-8")
        once_write_json(attempt / "PROCESS_EXIT.json", {"returncode": 0})

    monkeypatch.setattr(codex_orchestrator, "launch_turn", launch)
    seed_audit_job.service_review(tmp_path, task, set(), __file__)
    review = load_json(point / "REVIEW.json")
    assert review["response"]["verdict"] == "APPROVED" and not review["execution_authorized"]
    assert seed_audit_job.completed_review(tmp_path, task, set()) == review
    # Reopening the stage neither re-dispatches nor changes its receipt.
    monkeypatch.setattr(codex_orchestrator, "launch_turn", lambda *_: pytest.fail("repeat dispatch"))
    seed_audit_job.service_review(tmp_path, task, set(), __file__)
    with pytest.raises(RuntimeError, match="reused"):
        seed_audit_job.completed_review(tmp_path, task, {thread})
    (point / "attempt-01/PROCESS_EXIT.json").unlink()
    with pytest.raises(RuntimeError, match="UNKNOWN_OUTCOME"):
        seed_audit_job.completed_review(tmp_path, task, set())


@pytest.mark.parametrize("verdict", ["REJECTED", "APPROVED"])
def test_program_keeps_rejection_and_recovers_separate_audit_boundary(tmp_path, monkeypatch, verdict):
    from pm_autonomous import program_supervisor as program
    from pm_autonomous.core import Ledger, RuntimePaths
    from pm_autonomous.preregistration import INDEPENDENCE, INSUFFICIENT, REJECTION
    from pm_autonomous.seed_audit_job import REVIEW_EVENT, TASK_EVENT, job_dir

    paths = RuntimePaths(tmp_path, tmp_path / "broker", tmp_path / "workspaces", tmp_path, tmp_path)
    paths.ensure_dirs()
    held = tmp_path / "experiments/ag-original"
    original = load_json(C23 / "PROPOSAL.json")
    once_write_json(held / "PROPOSAL.json", original)
    baseline = (held / "PROPOSAL.json").read_bytes()
    statuses = tmp_path / "state/STATUS.json"
    status = {"cycle_path": str(held), "stage": "PREREGISTRATION_REVIEW", "status": "WAIT_PROTOCOL",
              "reason": REJECTION, "completed_cycles": 0, "agent_id": paths.agent_id,
              "git_branch": paths.agent_branch, "kaggle_prefix": paths.kaggle_prefix}
    once_write_json(statuses, status)
    once_write_json(tmp_path / f"checkpoints/{paths.agent_id}/{held.name}/PREREGISTRATION_REVIEW.json",
                    {"state": status})
    db = tmp_path / "registry/events.sqlite"
    ledger = Ledger(db)
    ledger.add("FAILURE_REVISION", {"cycle_id": held.name, "error": REJECTION, "status": "WAIT_PROTOCOL"})
    snapshot = tmp_path / "registry/events_snapshot.jsonl"
    ledger.export_jsonl(snapshot)
    prefix = snapshot.read_bytes()
    hold = {
        "held_cycle_id": held.name, "held_proposal_sha256": "proposal", "checkpoint_sha256": "checkpoint",
        "predecessor_ledger_hash": ledger.verify(),
        "director": {"thread_id": "director"}, "reviewer": {"thread_id": "reviewer"},
        "rejection": {"categories": [INDEPENDENCE, INSUFFICIENT], "verdict": "REJECTED"},
    }
    ledger.close()
    monkeypatch.setattr(program, "require_continuous_authority", lambda *_: None)
    monkeypatch.setattr(program.ResearchMemoryManager, "verify_lineage", lambda *_: 0)
    monkeypatch.setattr(program, "_verify_parked_slots", lambda *_: None)
    monkeypatch.setattr(program, "inspect_prereg_rejection", lambda *_: hold)
    supervisor = program.ResearchProgramSupervisor(paths)

    real_export = Ledger.export_jsonl

    def interrupted(*_):
        raise KeyboardInterrupt("before portable ledger export")

    monkeypatch.setattr(Ledger, "export_jsonl", interrupted)
    with pytest.raises(KeyboardInterrupt):
        supervisor.advance(status, held)
    assert snapshot.read_bytes() == prefix and load_json(statuses) == status
    monkeypatch.setattr(Ledger, "export_jsonl", real_export)
    stage = supervisor.advance(status, held)
    task = stage["seed_audit_task"]
    assert not task["execution_authorized"] and stage["excluded_threads"] == {"director", "reviewer"}
    review = {"thread_id": "unrelated-auditor", "response": {"verdict": verdict}}
    monkeypatch.setattr(program, "completed_review", lambda *_: review)
    once_write_json(job_dir(tmp_path, task) / "REVIEW.json", review)
    action = supervisor.advance(status, held)
    ledger = Ledger(db)
    try:
        assert len(ledger.records(TASK_EVENT)) == len(ledger.records(REVIEW_EVENT)) == 1
        assert ledger.records("CYCLE_COMPLETED") == []
        if verdict == "APPROVED":
            successor = tmp_path / f"experiments/{action['successor_cycle_id']}"
            assert successor != held and not action["execution_authorized"]
            assert program.verify_program_successor(paths, successor, ledger) == action
            assert not (successor / "INPUT.json").exists()
            assert load_json(statuses)["status"] == "SUCCESSOR_READY"
        else:
            assert action["seed_audit_rejected"] and load_json(statuses) == status
            assert not ledger.records(program.EVENT)
    finally:
        ledger.close()
    assert snapshot.read_bytes().startswith(prefix)
    assert (held / "PROPOSAL.json").read_bytes() == baseline and not (held / "INPUT.json").exists()
