"""Regressions for the read-only research path at a held experimental boundary."""

from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import pytest

from pm_autonomous import hypothesis_selection as hypotheses
from pm_autonomous.broker import ResourceBroker
from pm_autonomous.core import Ledger, atomic_write_json, load_json
from pm_autonomous.supervisor import default_runtime_paths


def candidate(label, op=hypotheses.ANALYSIS, *, priority=3, refs=None):
    return {
        "mechanism": label, "novelty_basis": "Discriminate a different prediction from the historical interpretation.",
        "plan": {
            **{key: f"{label}: {key}" for key in hypotheses.PLAN - {
                "lineage", "resource_ceiling", "requested_permission",
            }},
            "lineage": refs or ["memory:fixture"], "requested_permission": op,
            "resource_ceiling": {"cpu_seconds": 1 if op in {hypotheses.REUSE, hypotheses.FORECAST} else 0, "paid": False},
        },
        "design": {key: f"Predesign {key}" for key in hypotheses.DESIGN},
        "scores": {"information_gain": priority, "verification": 3, "novelty": 2, "cost": 0},
        "formal_protocol": {key: f"Draft {key}" for key in hypotheses.FORMAL} if op == hypotheses.CONFIRMATORY else None,
    }


@pytest.fixture
def selection(tmp_path, monkeypatch):
    root = tmp_path / "research"
    paths = replace(default_runtime_paths(), research_root=root, broker_root=tmp_path / "broker")
    stop = root / "state/STOP_REQUEST.json"
    work = tmp_path / "development"
    frontier = {"held_failure_hash": "b" * 64, "held_checkpoint_sha256": "c" * 64}
    atomic_write_json(root / "state/STATUS.json", {"status": "SCIENTIFIC_HOLD", "cycle_path": "ag-test"})
    audit = {"git_head": hypotheses.PHASE4, "code_audit_verdict": "REJECT", "sources": {}}
    audit_response = {"binding": {"sources": {}}}
    monkeypatch.setattr(hypotheses, "pinned_json", lambda _, checksum: {
        hypotheses.AUDIT_SHA: audit_response,
        hypotheses.AUDIT_BINDING_SHA: audit,
        hypotheses.ANALYSIS_SHA: {"formal_independent_pairs": 0, "mechanism_action_differences": {"FORECAST": 0}},
    }[checksum])
    monkeypatch.setattr(hypotheses, "memory_packet", lambda *_: {
        "entries": {"memory:fixture": "stored evidence"}, "revision": 23,
    })
    stages = []

    def run():
        return hypotheses.advance_selection(paths, work, frontier, stop, "codex", lambda name, _: stages.append(name),
                                            development={"status": "NO_ELIGIBLE_DEVELOPMENT"})

    return SimpleNamespace(run=run, paths=paths, stop=stop, work=work, stages=stages)


def test_followup_uses_independent_rejection_and_does_not_redispatch(selection, monkeypatch):
    calls, cache = [], {}

    def turn(_cli, point, role, prompt, _schema, _stop):
        if point in cache:
            return cache[point]
        calls.append((role, prompt))
        if role == "research director":
            if sum(r == role for r, _ in calls) == 1:
                batch = [candidate("first", priority=4), candidate("alternative")]
            else:
                assert "baseline is sampled after the outcome" in prompt
                batch = [candidate("revised", priority=4, refs=["previous-review"]), candidate("revised alternative")]
            cache[point] = {"thread_id": f"director-{len(calls)}", "answer": {"candidates": batch, "no_new_information": None}}
            return cache[point]
        rejected = sum(r == role for r, _ in calls) == 1
        return {
            "thread_id": f"reviewer-{len(calls)}",
            "answer": {
                "decision": "REJECT" if rejected else "PASS",
                "failure_codes": ["INVALID_DESIGN"] if rejected else [],
                "findings": "The baseline is sampled after the outcome." if rejected else "The baseline is fixed.",
                "next_question": "Can a pre-outcome baseline distinguish the mechanisms?",
                "counts": None,
            },
        }

    monkeypatch.setattr(hypotheses, "turn", turn)
    assert selection.run()["status"] == "HYPOTHESIS_EVALUATION"
    assert len(calls) == 1
    rejected = selection.run()
    assert rejected["verdict"] == "REJECT" and rejected["execution_authorized"] is False
    revised = selection.run()
    assert revised["status"] == "HYPOTHESIS_EVALUATION" and revised["session"] != rejected["session"]
    accepted = selection.run()
    assert accepted["followed_review_failure"] and accepted["verdict"] == "PASS"
    assert selection.run()["status"] == "HYPOTHESIS_EVALUATION"
    assert selection.run()["verdict"] == "PASS"
    assert selection.run()["reused"] is True
    assert [role for role, _ in calls] == ["research director", "research reviewer", "research director",
                                           "research reviewer", "research reviewer"]


def test_confirmatory_draft_cannot_dispatch_experiment(selection, monkeypatch):
    def turn(_cli, _point, role, _prompt, _schema, _stop):
        if role == "research director":
            return {"thread_id": "director", "answer": {"no_new_information": None, "candidates": [
                candidate("new confirmatory design", hypotheses.CONFIRMATORY, priority=4),
                candidate("known archived result", hypotheses.FORECAST),
            ]}}
        return {"thread_id": "reviewer", "answer": {"decision": "PASS", "failure_codes": [],
                "findings": "The draft is internally consistent.", "next_question": "Which unissued seeds qualify?",
                "counts": None}}

    # A completed role is normally read back from its original transcript.
    monkeypatch.setattr(hypotheses, "turn", turn)
    work = selection.work / "program/hypothesis-selection"
    first = selection.run()
    assert first["eligibility"] == "REVIEW_DRAFT_ONLY"
    out = selection.run()
    assert out["status"] == "NO_ELIGIBLE_EXECUTION" and out["execution_authorized"] is False
    assert not (work / out["session"] / "PROBE.json").exists()
    assert selection.run()["status"] == "NO_NEW_INFORMATION"
    assert not (selection.paths.research_root / "registry").exists()
    assert not (selection.paths.research_root / "slots").exists()
    memory = selection.paths.research_root / f"memory/continuous-hypotheses/{out['session']}.json"
    assert load_json(memory)["outcome"]["formal_independent_pairs"] == 0
    outcome = work / out["session"] / "OUTCOME.json"
    atomic_write_json(outcome, {**load_json(outcome), "formal_independent_pairs": 1})
    with pytest.raises(RuntimeError, match="development custody"):
        selection.run()


def test_stop_prevents_source_only_dispatch(selection, monkeypatch):
    monkeypatch.setattr(hypotheses, "turn", lambda *_: pytest.fail("STOP must prevent role dispatch"))
    atomic_write_json(selection.stop, {"reason": "test operator stop"})
    with pytest.raises(RuntimeError, match="STOPPED"):
        selection.run()


def test_resource_broker_and_unsettled_probe_never_rerun(tmp_path, monkeypatch):
    paths = replace(default_runtime_paths(), broker_root=tmp_path / "broker")
    point, stop = tmp_path / "point", tmp_path / "state/STOP_REQUEST.json"
    adapter = hypotheses.get_platform_adapter()
    monkeypatch.setattr(hypotheses, "get_platform_adapter", lambda: adapter)
    monkeypatch.setattr(adapter, "observe_cpu", lambda: SimpleNamespace(to_dict=lambda: {"available": True}))
    rows = [[1, 3, "natural", 1, 1, True], [1, 4, "natural", 2, 1, True],
            [1, 3, "blocked", 1, 1, False]]
    reads = []
    monkeypatch.setattr(hypotheses, "archive_rows", lambda: reads.append(True) or rows)
    proposal = candidate("Archived use", hypotheses.REUSE, refs=["phase4-audit:3"])
    plan = hypotheses.choose([proposal], set(), set())[1]
    with closing(Ledger(point / "events.sqlite")) as ledger:
        out = hypotheses.probe(paths, point, ledger, plan, "design-sha", stop)
        assert out["counts"]["natural.used.unchanged.rows"] == 1
        assert out["counts"]["natural.used.changed.seeds"] == 1
        assert hypotheses.probe(paths, point, ledger, plan, "design-sha", stop) == out
        with closing(ResourceBroker(paths.broker_root / "ledger/leases.sqlite", adapter)) as broker:
            assert broker.db.execute("select state, actual from leases").fetchall() == [("RELEASED", out["cpu_seconds"])]
        # A committed measurement may be resumed, but a lost receipt cannot silently cause replay.
        (point / "PROBE_PENDING.json").unlink()
        with pytest.raises(FileNotFoundError):
            hypotheses.probe(paths, point, ledger, plan, "design-sha", stop)
    assert len(reads) == 1

def test_minimum_plan_requires_falsifier_and_strict_permissions():
    primary, alternative = candidate("primary"), candidate("alternative")
    answer = {"candidates": [primary, alternative], "no_new_information": None}
    hypotheses.validate_candidates(answer, {"memory:fixture": ""})
    primary["plan"]["falsification"] = ""
    with pytest.raises(RuntimeError, match="falsifier"):
        hypotheses.validate_candidates(answer, {"memory:fixture": ""})
    primary["plan"]["falsification"] = "Reject after observing a matched rank reversal."
    primary["plan"]["requested_permission"] = "RUN_OFFICIAL"
    with pytest.raises(RuntimeError, match="permission"):
        hypotheses.validate_candidates(answer, {"memory:fixture": ""})
