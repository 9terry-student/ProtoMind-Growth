from pathlib import Path
import sqlite3

import pytest

from pm_autonomous.adapters import get_platform_adapter
from pm_autonomous.adapters.base import CpuObservation
from pm_autonomous.blind_env import FROZEN_V101_CONFIRMATION_SEEDS
from pm_autonomous.continuous_core_discovery import available_families, verify_contract
from pm_autonomous.continuous_portfolio import CORE_CASES, CORE_TRACK, METHOD_TRACK
from pm_autonomous.continuous_research import _init_continuous_memory, run_continuous_cpu_research
from pm_autonomous.core import Ledger, atomic_write_json, load_json, sha_file
from pm_autonomous.tests.test_continuous_research import (
    _deterministic_experiment_source, _make_held_e0_runtime, _proposal_template,
)

DRAFT = {
    "case": "knowledge_revision_routing",
    "direction": "treatment_worse",
    "prior_cycle_id": "cc-000000000000",
    "question": "Does retained verified knowledge become harmful after contrary experience under a reversal?",
    "hypothesis": "Routed predictions suffer under reversal because committed knowledge stays in the prediction path.",
    "rival_hypothesis": "Additional experience keeps the stable routed model competitive with pooled predictions.",
    "mechanism": "The knowledge guard skips committed claims while predictions continue to route through them.",
    "prior_evidence_link": "The prior observation-only experiment falsified the predicted question benefit.",
    "distinguishing_prediction": "The stale rule effect occurs after learning, with action selection and experience fixed.",
    "falsifier_rationale": "No consistent directional MSE disadvantage after contrary experience falsifies the effect.",
}


def established_lane(tmp_path):
    paths = _make_held_e0_runtime(tmp_path)
    lane = paths.research_root / "continuous_cpu"
    memory = _init_continuous_memory(paths)
    ledger = Ledger(lane / "registry/events.sqlite")
    rows = []
    try:
        for index in range(9):
            row = {"cycle_id": f"cc-{index:012x}", "hypothesis_id": f"H-ARCHIVED-{index}",
                   "completed_at": f"{index:02d}", "research_topic": "G", "assessment": "FALSIFIED",
                   "allocation_track": METHOD_TRACK, "next_experiment": "Test a distinct mechanism."}
            if index % 3 == 0:
                row.update(research_topic="A", allocation_track=CORE_TRACK,
                           core_intervention={"case": CORE_CASES[index // 3]},
                           hypothesis_origin="HOST_DEVELOPMENT_PROTOCOL")
            rows.append(row)
            ledger.add("CYCLE_COMPLETED", row)
        tip = ledger.verify()
    finally:
        ledger.close()
    atomic_write_json(lane / "memory/LATEST.json", {**memory, "revision": 9, "completed_cycles": rows})
    return paths, lane, rows, tip


def grant_cpu(monkeypatch):
    monkeypatch.setattr(type(get_platform_adapter()), "observe_cpu",
                        lambda _self: CpuObservation(True, 1, 2 ** 24, "isolated fixture admission"))


@pytest.mark.parametrize("case", ["knowledge_revision_routing", "question_priority_regret"])
def test_review_wait_and_resume_executes_new_core_assay(tmp_path, monkeypatch, case):
    grant_cpu(monkeypatch)
    paths, lane, prior, tip = established_lane(tmp_path)
    calls = []
    counter = 0

    def roles(*, role_dir, prompt, **_):
        nonlocal counter
        calls.append(role_dir.name)
        assert "FALSIFIED" in prompt and "class InquiryCore" in prompt
        if role_dir.name == "core-contract-director":
            return DRAFT | {"case": case}
        assert role_dir.name == "core-contract-review"
        counter += 1
        if counter == 1:
            raise RuntimeError("WAIT_RESOURCE: before review dispatch")
        return {"verdict": "ACCEPT", "reason": "Fixture permits the declared single-variable intervention."}

    first = run_continuous_cpu_research(paths, max_cycles=1, mirror_drive=False, role_runner=roles)
    assert first["status"] == "WAIT_RESOURCE"
    cycle = Path(first["current_cycle"])
    before = sha_file(lane / "memory/LATEST.json")
    assert not (cycle / "CORE_PREREGISTRATION.json").exists()
    assert not (cycle / "INPUT.json").exists()
    assert sha_file(lane / "memory/LATEST.json") == before
    result = run_continuous_cpu_research(paths, max_cycles=1, mirror_drive=False, role_runner=roles)
    assert result["status"] == "COMPLETE"
    assert calls == ["core-contract-director", "core-contract-review", "core-contract-review"]
    memory = load_json(lane / "memory/LATEST.json")
    assert memory["completed_cycles"][:-1] == prior and memory["revision"] == 10
    row = memory["completed_cycles"][-1]
    assert row["hypothesis_origin"] == "CODEX_DIRECTOR" and row["allocation_track"] == CORE_TRACK
    assert row["core_intervention"]["case"] == case and case not in available_families(memory["completed_cycles"], [])
    packet = load_json(cycle / "INPUT.json")
    assert packet["core_contract"] == load_json(cycle / "CORE_PREREGISTRATION.json")
    assert not set(packet["dev_seeds"]) & set(FROZEN_V101_CONFIRMATION_SEEDS)
    receipt = load_json(cycle / "VERIFICATION_RECEIPT.json")
    assert receipt["deterministic_replay_matched"]
    assert receipt["workers"][0]["artifact_sha256"] == receipt["workers"][1]["artifact_sha256"]
    metrics = load_json(cycle / "EXECUTOR_RESULT.json")["per_seed"]
    assert all("treatment_prediction_mse" in r["diagnostics"] for r in metrics)
    with sqlite3.connect(lane / "registry/events.sqlite") as db:
        assert db.execute("SELECT hash FROM events WHERE seq=9").fetchone()[0] == tip
        assert db.execute("SELECT COUNT(*) FROM events WHERE kind='CYCLE_COMPLETED'").fetchone()[0] == 10


@pytest.mark.parametrize("draft_rejected", [False, True])
def test_rejected_contract_uses_method_without_core_seeds(tmp_path, monkeypatch, draft_rejected):
    grant_cpu(monkeypatch)
    paths, lane, prior, _ = established_lane(tmp_path)
    calls = []

    def roles(*, role_dir, role, **_):
        calls.append(role_dir.name)
        if role_dir.name == "core-contract-director":
            return DRAFT | ({"case": "noisy_threshold"} if draft_rejected else {})
        if role_dir.name == "core-contract-review":
            return {"verdict": "HOLD", "reason": "Direction unsupported by the proposed mechanism."}
        plan = load_json(role_dir.parent.parent / "PORTFOLIO.json")
        if role == "director":
            return _proposal_template(1, plan["parent_hypothesis_id"]) | {"research_topic": plan["selected_topic"]}
        if role == "executor":
            return {"summary": "fixture", "python_source": _deterministic_experiment_source(0.12)}
        return dict.fromkeys(["summary", "control_analysis", "falsification_result", "theory_update",
                              "limitations", "next_experiment"], "fixture") | {
                                  "assessment": "SUPPORTED", "information_value": "material",
                              }

    assert run_continuous_cpu_research(paths, max_cycles=1, mirror_drive=False, role_runner=roles)["status"] == "COMPLETE"
    memory = load_json(lane / "memory/LATEST.json")
    row = memory["completed_cycles"][-1]
    assert memory["completed_cycles"][:-1] == prior
    assert row["allocation_track"] == METHOD_TRACK
    assert row["core_contract_hold"]["stage"] == ("director" if draft_rejected else "independent_review")
    assert ("core-contract-review" in calls) != draft_rejected
    cycle = lane / "cycles" / row["cycle_id"]
    assert "core_contract" not in load_json(cycle / "INPUT.json")
    assert not (cycle / "CORE_PREREGISTRATION.json").exists()


def test_preregistration_survives_seed_failure_and_binds_review(tmp_path, monkeypatch):
    from pm_autonomous import continuous_research

    grant_cpu(monkeypatch)
    paths, lane, prior, _ = established_lane(tmp_path)
    issued = []
    calls = []

    def roles(*, role_dir, **_):
        calls.append(role_dir.name)
        if role_dir.name == "core-contract-director":
            return DRAFT
        assert role_dir.name == "core-contract-review"
        return {"verdict": "ACCEPT", "reason": "The proposed readout contrast matches the two frozen worlds."}

    original = continuous_research.generate_disjoint_dev_seeds

    def pause(*args, **kwargs):
        cycle = next(p for p in (lane / "cycles").iterdir() if (p / "CORE_PREREGISTRATION.json").is_file())
        assert not (cycle / "INPUT.json").exists()
        issued.append(cycle)
        raise RuntimeError("WAIT_RESOURCE: seed registry temporarily unavailable")

    monkeypatch.setattr(continuous_research, "generate_disjoint_dev_seeds", pause)
    status = run_continuous_cpu_research(paths, max_cycles=1, mirror_drive=False, role_runner=roles)
    assert status["status"] == "WAIT_RESOURCE" and len(issued) == 1
    cycle = issued[0]
    registration = cycle / "CORE_PREREGISTRATION.json"
    assert load_json(lane / "memory/LATEST.json")["completed_cycles"] == prior
    before = sha_file(registration)
    monkeypatch.setattr(continuous_research, "generate_disjoint_dev_seeds", original)
    assert run_continuous_cpu_research(paths, max_cycles=1, mirror_drive=False, role_runner=roles)["status"] == "COMPLETE"
    assert calls == ["core-contract-director", "core-contract-review"]
    assert sha_file(registration) == before
    atomic_write_json(cycle / "roles/core-contract-review/RESULT.json", {"verdict": "HOLD", "reason": "tamper fixture"})
    with pytest.raises(RuntimeError, match="preregistration binding drift"):
        verify_contract(cycle, load_json(registration))
