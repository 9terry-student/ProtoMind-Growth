"""Tests for ContraMamba-style continuous isolated-CPU autonomous research recovery."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List

import pytest

from pm_autonomous import codex_orchestrator
from pm_autonomous.adapters import get_platform_adapter
from pm_autonomous.adapters.base import CpuObservation
from pm_autonomous.blind_env import FROZEN_V101_CONFIRMATION_SEEDS
from pm_autonomous.codex_orchestrator import CodexQuotaExhausted, drive
from pm_autonomous.continuous_research import (
    HELD_OFFICIAL_CYCLE_IDS,
    HELD_OFFICIAL_HYPOTHESIS_IDS,
    _quota_wait_path,
    run_continuous_cpu_research,
    validate_continuous_proposal,
    validate_critic_output,
)
from pm_autonomous.continuous_portfolio import CORE_TRACK, METHOD_TRACK, assess_information, select_topic
from pm_autonomous.core import (
    CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
    Ledger,
    ResearchMemoryManager,
    RuntimePaths,
    atomic_write_json,
    load_json,
    sha_file,
    utc_now_iso,
)


@pytest.fixture(autouse=True)
def isolated_test_cpu_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    # Most fixtures explicitly exercise the retained local path with an isolated broker.
    monkeypatch.setenv("PM_CONTINUOUS_CPU_BACKEND", "local")
    # Live host load is shared with the scheduled worker; these fixtures run small subprocesses.
    monkeypatch.setattr(type(get_platform_adapter()), "observe_cpu",
                        lambda self: CpuObservation(True, 1, 2 ** 24, "test fixture"))


@pytest.fixture
def stable_method_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    # These tests exercise transport, recovery and immutable records with fixture
    # role responses, so keep their protocol topic and parent fixed to the fixture.
    def choose(completed, _failures):
        return {"schema": "pm_continuous_portfolio_v1", "selected_topic": "B",
                "reason": "method-fixture",
                "parent_hypothesis_id": completed[-1]["hypothesis_id"] if completed else "BASE-MEM-REV23"}

    monkeypatch.setattr("pm_autonomous.continuous_research.select_topic", choose)


def _make_held_e0_runtime(tmp_path: Path) -> RuntimePaths:
    """Create a realistic isolated research root with official E0 SCIENTIFIC_HOLD & Rev.23 memory."""
    ws = tmp_path / "workspace"
    research_root = ws / "research"
    broker_root = ws / "broker"
    workspaces_root = ws / "workspaces"
    repo_root = Path(__file__).resolve().parents[2]

    for d in (
        research_root / "state",
        research_root / "registry",
        research_root / "authority",
        research_root / "memory",
        research_root / "experiments" / "ag-1acbffce20092ea8",
        research_root / "experiments" / "ag-5115468e18894f26",
        broker_root / "ledger",
        workspaces_root,
    ):
        d.mkdir(parents=True, exist_ok=True)

    # Seed official ongoing continuous grant matching production schema
    scope_doc = research_root / "authority" / "USER_AUTHORITY_SCOPE.md"
    scope_doc.write_text("# Ongoing Continuous Autonomous Research Grant\n", encoding="utf-8")
    atomic_write_json(
        research_root / "authority" / "AUTHORITY_REGISTRY.json",
        {
            "schema": 3,
            "charter": "P01-P18",
            "agent_id": "test-continuous-agent",
            "active_authority_id": CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
            "top_level_objective_change_authority": "USER_ONLY",
            "authorities": [
                {
                    "id": CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
                    "ongoing_grant": True,
                    "derivative_only": False,
                    "oracle_to_model": False,
                    "paid_or_quota_bypass": False,
                    "scope": "Ongoing full autonomous ProtoMind research under P01-P18.",
                }
            ],
            "sources": [
                {
                    "classification": "current_user_continuous_autonomous_grant",
                    "path": str(scope_doc),
                    "sha256": sha_file(scope_doc),
                }
            ],
        },
    )

    # Seed official held E0 STATUS.json & hold files
    atomic_write_json(
        research_root / "state" / "GOAL.json",
        {
            "agent_id": "test-continuous-agent",
            "authority_id": CONTINUOUS_AUTONOMOUS_AUTHORITY_ID,
            "charter": "P01-P18",
            "objective": "Autonomous scientific theory creation in isolated synthetic CPU worlds (P01-P18).",
            "updated_at": utc_now_iso(),
        },
    )
    atomic_write_json(
        research_root / "state" / "STATUS.json",
        {
            "status": "SCIENTIFIC_HOLD",
            "cycle_path": str(research_root / "experiments" / "ag-1acbffce20092ea8"),
            "completed_cycles": 15,
            "reason": "SCIENTIFIC_HOLD:E0 diagnostic causal reuse held",
            "updated_at": utc_now_iso(),
        },
    )
    atomic_write_json(
        research_root / "experiments" / "ag-1acbffce20092ea8" / "SCIENTIFIC_HOLD.json",
        {"cycle_id": "ag-1acbffce20092ea8", "status": "SCIENTIFIC_HOLD"},
    )
    atomic_write_json(
        research_root / "experiments" / "ag-5115468e18894f26" / "PROTECTED.json",
        {"cycle_id": "ag-5115468e18894f26", "status": "PROTECTED"},
    )

    # Seed official ledger and verified ResearchMemory
    ledger = Ledger(research_root / "registry" / "events.sqlite")
    ledger.add("OFFICIAL_BASELINE", {"cycle_id": "ag-1acbffce20092ea8", "status": "SCIENTIFIC_HOLD"})
    ledger.export_jsonl(research_root / "registry" / "events_snapshot.jsonl")
    ledger.close()

    seed_mem = {
        "revisions": 0,
        "confirmed_facts": [
            {"fact": "Baseline isolated CPU sandbox verified", "status": "CONFIRMED", "scope": "synthetic_cpu"}
        ],
        "cycle_evaluations": [],
        "next_questions": ["Compare active inquiry probes against passive sampling in synthetic worlds."],
    }
    atomic_write_json(research_root / "memory" / "revision-000000.json", seed_mem)
    atomic_write_json(research_root / "memory" / "LATEST.json", seed_mem)

    return RuntimePaths(
        repo_root=repo_root,
        baseline_root=repo_root,
        research_root=research_root,
        broker_root=broker_root,
        workspaces_root=workspaces_root,
        agent_id="test-continuous-agent",
    )


def _deterministic_experiment_source(effect_size: float, *, trigger_falsifier: bool = False, controls_ok: bool = True) -> str:
    """Return a clean, deterministic, sandbox-safe CPU experiment script."""
    return f"""
import hashlib
import json
import math
import random
import statistics
import sys
from pathlib import Path

raw = Path(sys.argv[1]).read_bytes()
expected_sha = sys.argv[2]
assert hashlib.sha256(raw).hexdigest() == expected_sha
data = json.loads(raw.decode("utf-8"))
seeds = data["dev_seeds"]

per_seed = []
t_vals = []
c_vals = []
wins = ties = losses = 0

for s in seeds:
    rng_c = random.Random(s * 17 + 3)
    rng_t = random.Random(s * 17 + 3)
    # Matched synthetic world: noisy linear signal recovery
    world = [rng_c.gauss(0.0, 1.0) for _ in range(32)]
    control_score = 0.55 + 0.04 * (sum(world) / len(world))
    treatment_score = control_score + {effect_size!r} + 0.005 * math.sin(s % 19)
    delta = treatment_score - control_score
    if delta > 1e-12:
        wins += 1
    elif delta < -1e-12:
        losses += 1
    else:
        ties += 1
    t_vals.append(treatment_score)
    c_vals.append(control_score)
    per_seed.append({{
        "seed": int(s),
        "observations": len(world),
        "treatment": treatment_score,
        "control": control_score,
        "delta": delta,
    }})

t_mean = statistics.fmean(t_vals)
c_mean = statistics.fmean(c_vals)
out = {{
    "input_sha256": expected_sha,
    "treatment_metrics": {{"accuracy": t_mean, "std": round(statistics.pstdev(t_vals), 6)}},
    "control_metrics": {{"accuracy": c_mean, "std": round(statistics.pstdev(c_vals), 6)}},
    "comparison": {{
        "primary_metric": "accuracy",
        "higher_is_better": True,
        "treatment_mean": t_mean,
        "control_mean": c_mean,
        "delta": t_mean - c_mean,
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }},
    "per_seed": per_seed,
    "falsifier_triggered": {trigger_falsifier!r},
    "falsifier_detail": "delta checked against preregistered threshold 0.05",
    "controls_passed": {controls_ok!r},
}}
print(json.dumps(out))
""".strip()


def _proposal_template(idx: int, parent_id: str) -> Dict[str, Any]:
    return {
        "hypothesis_id": f"H-PM-CONT-{idx:03d}-SYNTH-MECHANISM",
        "parent_hypothesis_id": parent_id,
        "follow_up_rationale": f"Follows directly from {parent_id} empirical comparison on cycle {idx - 1}.",
        "question": f"Does adaptive active-probe mechanism #{idx} improve concept recovery over passive sampling?",
        "hypothesis": f"Mechanism #{idx} raises mean accuracy by >= 0.05 across disjoint dev seeds.",
        "competing_hypothesis": f"Passive random sampling matches mechanism #{idx} under equal probe budget.",
        "mechanism": f"Information-gain probe weighting variant #{idx} with zero oracle access.",
        "treatment_arm": f"Active information-gain policy variant #{idx} on synthetic 32-dim worlds.",
        "control_arm": f"Matched passive random policy variant #{idx} on identical synthetic worlds.",
        "falsifier": "Trigger falsifier if mean accuracy delta < 0.05 or wins <= losses.",
        "claim_limit": "Scoped strictly to synthetic CPU worlds; no confirmation-seed or LLM-scale claim.",
        "metrics_plan": ["accuracy", "delta", "wins_ties_losses"],
        "dev_seed_count": 6,
        "budget_seconds": 30,
        "research_topic": "B",
        "generator_spec": "Matched seed-driven Gaussian observations",
        "novelty_rationale": f"Distinct fixture intervention {idx}",
    }


@pytest.mark.usefixtures("stable_method_fixture")
def test_four_cycle_autonomous_loop_and_official_e0_preservation(tmp_path: Path) -> None:
    paths = _make_held_e0_runtime(tmp_path)

    # Snapshot official files before continuous run
    official_files = [
        paths.research_root / "state" / "STATUS.json",
        paths.research_root / "experiments" / "ag-1acbffce20092ea8" / "SCIENTIFIC_HOLD.json",
        paths.research_root / "experiments" / "ag-5115468e18894f26" / "PROTECTED.json",
        paths.research_root / "memory" / "LATEST.json",
        paths.research_root / "registry" / "events_snapshot.jsonl",
    ]
    before_hashes = {p: sha_file(p) for p in official_files}

    director_prompts: List[str] = []
    cycle_counter = {"n": 0}

    def stub_role_runner(*, role_dir: Path, role: str, prompt: str, transport: Dict[str, Any]) -> Dict[str, Any]:
        if role == "director":
            director_prompts.append(prompt)
            cycle_counter["n"] += 1
            n = cycle_counter["n"]
            parent = "BASE-MEM-REV23" if n == 1 else f"H-PM-CONT-{n - 1:03d}-SYNTH-MECHANISM"
            return _proposal_template(n, parent)
        if role == "executor":
            n = cycle_counter["n"]
            # Cycle 3 triggers falsifier to test falsified -> follow-up cycle 4!
            is_falsified = n == 3
            return {
                "summary": f"Synthetic CPU experiment for cycle {n}",
                "python_source": _deterministic_experiment_source(
                    -0.02 if is_falsified else 0.09 + 0.01 * n,
                    trigger_falsifier=is_falsified,
                ),
            }
        if role == "critic":
            n = cycle_counter["n"]
            return {
                "assessment": "FALSIFIED" if n == 3 else "SUPPORTED",
                "summary": f"Verified empirical outcome for cycle {n}.",
                "control_analysis": "Matched control arm passed sanity checks on identical seeds.",
                "falsification_result": "Falsifier triggered on cycle 3." if n == 3 else "Falsifier not triggered.",
                "theory_update": f"Updated mechanism understanding after cycle {n}.",
                "limitations": "Synthetic CPU worlds only.",
                "next_experiment": f"FOLLOWUP_TARGET_AFTER_CYCLE_{n}: test counter-mechanism {n + 1}.",
                "information_value": "material",
            }
        raise AssertionError(f"unexpected role {role}")

    out = run_continuous_cpu_research(
        paths,
        max_cycles=4,
        mirror_drive=False,
        role_runner=stub_role_runner,
    )

    assert out["status"] == "COMPLETE"
    assert out["completed_cycles"] == 4
    assert out["memory_revision"] == 4
    assert out["official_e0_hold_preserved"] is True

    # Verify official E0 SCIENTIFIC_HOLD, Cycle 15, memory, and ledger are 100% untouched!
    for p, h in before_hashes.items():
        assert sha_file(p) == h, f"Official file mutated: {p}"

    # Verify memory lineage, 4 distinct hypotheses, follow-up linkage, and real empirical results
    lane_mem = load_json(paths.research_root / "continuous_cpu" / "memory" / "LATEST.json")
    assert len(lane_mem["completed_cycles"]) == 4
    hids = [c["hypothesis_id"] for c in lane_mem["completed_cycles"]]
    parents = [c["parent_hypothesis_id"] for c in lane_mem["completed_cycles"]]
    assert len(set(hids)) == 4
    assert parents == [
        "BASE-MEM-REV23",
        "H-PM-CONT-001-SYNTH-MECHANISM",
        "H-PM-CONT-002-SYNTH-MECHANISM",
        "H-PM-CONT-003-SYNTH-MECHANISM",
    ]
    assert lane_mem["completed_cycles"][2]["assessment"] == "FALSIFIED"
    assert lane_mem["completed_cycles"][3]["assessment"] == "SUPPORTED"

    # Verify Director on cycle 4 saw cycle 3's falsification & next_experiment recommendation!
    assert "FOLLOWUP_TARGET_AFTER_CYCLE_3" in director_prompts[3]
    assert "H-PM-CONT-003-SYNTH-MECHANISM" in director_prompts[3]

    # Verify all dev seeds across cycles are disjoint from FROZEN_V101_CONFIRMATION_SEEDS
    dev_reg = load_json(paths.research_root / "continuous_cpu" / "authority" / "DEV_SEED_REGISTRY.json")
    all_dev_seeds = [s for batch in dev_reg["batches"] for s in batch["seeds"]]
    assert len(all_dev_seeds) == 24
    assert len(set(all_dev_seeds)) == 24
    assert set(all_dev_seeds).isdisjoint(set(FROZEN_V101_CONFIRMATION_SEEDS))

    # Verify hash-chained ledger integrity
    ledger = Ledger(paths.research_root / "continuous_cpu" / "registry" / "events.sqlite")
    try:
        ledger.verify()
        assert len(ledger.records("CYCLE_COMPLETED")) == 4
    finally:
        ledger.close()


@pytest.mark.usefixtures("stable_method_fixture")
def test_executor_automatic_bounded_repair_without_user_approval(tmp_path: Path) -> None:
    paths = _make_held_e0_runtime(tmp_path)
    exec_calls = {"n": 0}

    def role_runner(*, role_dir: Path, role: str, prompt: str, transport: Dict[str, Any]) -> Dict[str, Any]:
        if role == "director":
            return _proposal_template(1, "BASE-MEM-REV23")
        if role == "executor":
            exec_calls["n"] += 1
            if exec_calls["n"] == 1:
                # Forbidden import triggers AST sandbox rejection -> automatic repair turn!
                return {"summary": "bad attempt", "python_source": "import socket\nprint('{}')\n"}
            assert "PREVIOUS SCRIPT FAILED" in prompt
            return {"summary": "repaired script", "python_source": _deterministic_experiment_source(0.11)}
        return {
            "assessment": "SUPPORTED",
            "summary": "Repaired script succeeded deterministically.",
            "control_analysis": "Control passed.",
            "falsification_result": "Not triggered.",
            "theory_update": "Confirmed.",
            "limitations": "Synthetic CPU.",
            "next_experiment": "Test noise sensitivity.",
            "information_value": "material",
        }

    out = run_continuous_cpu_research(paths, max_cycles=1, mirror_drive=False, role_runner=role_runner)
    assert out["status"] == "COMPLETE"
    assert exec_calls["n"] == 2
    cycle_dirs = list((paths.research_root / "continuous_cpu" / "cycles").glob("cc-*"))
    assert len(cycle_dirs) == 1
    assert (cycle_dirs[0] / "EXECUTOR_ERROR.json").is_file()
    verify = load_json(cycle_dirs[0] / "VERIFICATION_RECEIPT.json")
    assert verify["attempt"] == 2
    assert verify["deterministic_replay_matched"] is True


def test_scientific_honesty_and_scope_firewall() -> None:
    # Honesty invariant: falsifier_triggered=True cannot become SUPPORTED
    critic_out = validate_critic_output(
        {
            "assessment": "SUPPORTED",
            "summary": "s",
            "control_analysis": "c",
            "falsification_result": "f",
            "theory_update": "t",
            "limitations": "l",
            "next_experiment": "n",
        },
        result={"falsifier_triggered": True, "controls_passed": True},
    )
    assert critic_out["assessment"] == "FALSIFIED"

    critic_ctrl = validate_critic_output(
        {
            "assessment": "SUPPORTED",
            "summary": "s",
            "control_analysis": "c",
            "falsification_result": "f",
            "theory_update": "t",
            "limitations": "l",
            "next_experiment": "n",
        },
        result={"falsifier_triggered": False, "controls_passed": False},
    )
    assert critic_ctrl["assessment"] == "INCONCLUSIVE"

    # Scope firewall blocks held official E0 hypothesis
    held_prop = _proposal_template(1, "BASE-MEM-REV23")
    held_prop["hypothesis_id"] = next(iter(HELD_OFFICIAL_HYPOTHESIS_IDS))
    with pytest.raises(RuntimeError, match="FORBIDDEN_OPERATION"):
        validate_continuous_proposal(
            held_prop, prior_hypothesis_ids=set(), prior_fingerprints=set(), expected_parent_id="BASE-MEM-REV23"
        )

    # Scope firewall blocks held cycle ID reference
    held_ref = _proposal_template(2, "BASE-MEM-REV23")
    held_ref["question"] = f"Resume {next(iter(HELD_OFFICIAL_CYCLE_IDS))} with new seeds?"
    with pytest.raises(ValueError, match="restricted scope"):
        validate_continuous_proposal(
            held_ref, prior_hypothesis_ids=set(), prior_fingerprints=set(), expected_parent_id="BASE-MEM-REV23"
        )

    # Anti-duplication blocks repeated hypothesis_id
    p1 = _proposal_template(1, "BASE-MEM-REV23")
    with pytest.raises(ValueError, match="duplicate hypothesis_id"):
        validate_continuous_proposal(
            p1, prior_hypothesis_ids={p1["hypothesis_id"]}, prior_fingerprints=set(), expected_parent_id="BASE-MEM-REV23"
        )


@pytest.mark.usefixtures("stable_method_fixture")
def test_quota_auto_wait_and_zero_duplicate_mid_cycle_resume(tmp_path: Path) -> None:
    paths = _make_held_e0_runtime(tmp_path)
    calls: List[str] = []
    quota_mode = {"exhaust": True}

    def role_runner(*, role_dir: Path, role: str, prompt: str, transport: Dict[str, Any]) -> Dict[str, Any]:
        calls.append(role)
        if role == "director":
            return _proposal_template(1, "BASE-MEM-REV23")
        if role == "executor":
            return {"summary": "ok", "python_source": _deterministic_experiment_source(0.10)}
        if role == "critic":
            if quota_mode["exhaust"]:
                plan = {
                    "reset_at_unix": int(time.time()) + 600,
                    "not_before_unix": int(time.time()) + 601,
                    "reset_at_utc": "2099-01-01T00:00:00+00:00",
                }
                raise CodexQuotaExhausted(plan, {"source": "test"})
            return {
                "assessment": "SUPPORTED",
                "summary": "Resumed cleanly after quota reset.",
                "control_analysis": "Passed.",
                "falsification_result": "Not triggered.",
                "theory_update": "Confirmed.",
                "limitations": "Synthetic CPU.",
                "next_experiment": "Next step.",
                "information_value": "material",
            }
        raise AssertionError(role)

    # First run: Director + Executor succeed, Critic hits quota -> WAIT_RESET
    r1 = run_continuous_cpu_research(paths, max_cycles=1, wait_for_quota_reset=False, mirror_drive=False, role_runner=role_runner)
    assert r1["status"] == "WAIT_RESET"
    assert calls == ["director", "executor", "critic"]
    assert _quota_wait_path(paths).is_file()

    # Second run before reset time: ZERO role calls made!
    r2 = run_continuous_cpu_research(paths, max_cycles=1, wait_for_quota_reset=False, mirror_drive=False, role_runner=role_runner)
    assert r2["status"] == "WAIT_RESET"
    assert calls == ["director", "executor", "critic"]

    # Simulate reset timestamp passing -> resumes at Critic ONLY (no duplicate Director/Executor!)
    qp = _quota_wait_path(paths)
    qdata = load_json(qp)
    qdata["plan"]["not_before_unix"] = int(time.time()) - 5
    atomic_write_json(qp, qdata)
    quota_mode["exhaust"] = False

    r3 = run_continuous_cpu_research(paths, max_cycles=1, wait_for_quota_reset=False, mirror_drive=False, role_runner=role_runner)
    assert r3["status"] == "COMPLETE"
    assert r3["completed_cycles"] == 1
    assert calls == ["director", "executor", "critic", "critic"]


def test_user_stop_request_honored(tmp_path: Path) -> None:
    paths = _make_held_e0_runtime(tmp_path)
    atomic_write_json(paths.research_root / "state" / "STOP_REQUEST.json", {"reason": "user stop"})
    called = {"count": 0}

    def should_not_run(**_kwargs: Any) -> Dict[str, Any]:
        called["count"] += 1
        return {}

    out = run_continuous_cpu_research(paths, max_cycles=2, mirror_drive=False, role_runner=should_not_run)
    assert out["status"] == "STOPPED"
    assert called["count"] == 0


def test_codex_orchestrator_drive_continuous_cpu_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = _make_held_e0_runtime(tmp_path)
    official_status_before = sha_file(paths.research_root / "state" / "STATUS.json")

    def fake_lane(runtime_paths: RuntimePaths, **kwargs: Any) -> Dict[str, Any]:
        assert kwargs["remote_new_cycles_only"] is True
        return {
            "status": "COMPLETE",
            "completed_cycles": 1,
            "last_hypothesis_id": "H-PM-CONT-001-TEST",
            "last_assessment": "SUPPORTED",
            "last_next_experiment": "Follow up",
            "memory_revision": 1,
            "reason": "ok",
            "auto_resume": None,
        }

    monkeypatch.setattr("pm_autonomous.continuous_research.run_continuous_cpu_research", fake_lane)
    res = drive(
        paths.research_root,
        cli="codex",
        supervisor_args=[],
        max_cycles=1,
        max_turns=None,
        retry=False,
        continuous=True,
        runtime_paths=paths,
        sync_drive=False,
        sync_git=False,
        continuous_cpu_research=True,
    )
    assert res["status"] == "COMPLETE"
    assert res["lane"] == "continuous_cpu"
    assert res["official_e0_hold_preserved"] is True
    # Official STATUS.json (held E0) must remain completely untouched
    assert sha_file(paths.research_root / "state" / "STATUS.json") == official_status_before
    driver = load_json(paths.research_root / "state" / "CODEX_DRIVER_STATUS.json")
    assert driver["lane"] == "continuous_cpu"
    assert driver["completed_cycles"] == 1


@pytest.mark.usefixtures("stable_method_fixture")
def test_numpy_import_allowed_in_sandbox_without_torch(tmp_path: Path) -> None:
    """Verify authorized NumPy works inside research_runner sandbox on Windows when require_torch=False."""
    paths = _make_held_e0_runtime(tmp_path)
    numpy_script = """
import hashlib, json, sys
from pathlib import Path
import numpy as np

raw = Path(sys.argv[1]).read_bytes()
expected_sha = sys.argv[2]
assert hashlib.sha256(raw).hexdigest() == expected_sha
data = json.loads(raw.decode("utf-8"))
seeds = data["dev_seeds"]
per_seed, t_vals, c_vals = [], [], []
for s in seeds:
    rng = np.random.default_rng(s)
    w = rng.normal(0.0, 1.0, size=16)
    c = float(np.mean(w ** 2))
    t = c * 0.7
    t_vals.append(t)
    c_vals.append(c)
    per_seed.append({"seed": int(s), "observations": len(w), "treatment": t, "control": c, "delta": t - c})
t_mean, c_mean = float(np.mean(t_vals)), float(np.mean(c_vals))
print(json.dumps({
    "input_sha256": expected_sha,
    "treatment_metrics": {"mse": t_mean},
    "control_metrics": {"mse": c_mean},
    "comparison": {
        "primary_metric": "mse",
        "higher_is_better": False,
        "treatment_mean": t_mean,
        "control_mean": c_mean,
        "delta": t_mean - c_mean,
        "wins": len(seeds), "ties": 0, "losses": 0,
    },
    "per_seed": per_seed,
    "falsifier_triggered": False,
    "falsifier_detail": "numpy sandbox run passed",
    "controls_passed": True,
}))
""".strip()

    def runner(*, role_dir: Path, role: str, prompt: str, transport: Dict[str, Any]) -> Dict[str, Any]:
        if role == "director":
            return _proposal_template(1, "BASE-MEM-REV23")
        if role == "executor":
            return {"summary": "numpy sandbox check", "python_source": numpy_script}
        return {
            "assessment": "SUPPORTED",
            "summary": "NumPy ran deterministically on attempt 1.",
            "control_analysis": "Matched control passed.",
            "falsification_result": "Not triggered.",
            "theory_update": "Confirmed.",
            "limitations": "Synthetic CPU.",
            "next_experiment": "Proceed.",
            "information_value": "material",
        }

    out = run_continuous_cpu_research(paths, max_cycles=1, mirror_drive=False, role_runner=runner)
    assert out["status"] == "COMPLETE"
    cdir = next((paths.research_root / "continuous_cpu" / "cycles").glob("cc-*"))
    assert load_json(cdir / "VERIFICATION_RECEIPT.json")["attempt"] == 1


def test_portfolio_breaks_legacy_streak_and_allocates_all_topics() -> None:
    history = [{"research_topic": "C", "hypothesis_id": f"c-{i}", "assessment": "SUPPORTED",
                "information_value": "material", "completed_at": f"{i:04d}"} for i in range(91)]
    selections = []
    for trial in range(21):
        choice = select_topic(history, [])
        selections.append(choice["selected_topic"])
        assert choice["reserved_core_slot"] == (trial % 3 == 0)
        if trial >= 9 and choice["reserved_core_slot"]:
            assert choice["reason"] == "reserved_core_no_unused_contract"
        expected_parent = next((row["hypothesis_id"] for row in reversed(history)
                                if row["research_topic"] == choice["selected_topic"]), "BASE-MEM-REV23")
        assert choice["parent_hypothesis_id"] == expected_parent
        history.append({"research_topic": choice["selected_topic"], "hypothesis_id": f"new-{trial}",
                        "assessment": "SUPPORTED", "information_value": "material",
                        "completed_at": f"{trial+500:04d}", "allocation_track": choice["allocation_track"]})
    assert selections.count("A") == 3 and selections[:9:3] == ["A"] * 3
    assert set(selections[:12]) == set("ABCDEFG")


def test_portfolio_reconsiders_low_yield_even_with_supported_verdicts() -> None:
    history = [{"research_topic": "C", "hypothesis_id": f"c-{i}", "assessment": "SUPPORTED",
                "information_audit": {"level": "low"}, "completed_at": str(i)} for i in range(4)]
    history[-1]["allocation_track"] = METHOD_TRACK
    choice = select_topic(history, [])
    assert choice["reason"] == "method_recent_low_yield"
    assert not choice["candidates"]["C"]["eligible"]
    assert choice["selected_topic"] != "C"
    assert select_topic(history, [{"allocation_track": CORE_TRACK}, {"allocation_track": METHOD_TRACK}])[
        "allocation_track"] == CORE_TRACK


def test_information_does_not_equate_zero_variance_with_invalidity() -> None:
    record = {"hypothesis_id": "H-PM-CODEX-C-REFLECTION-NEW", "assessment": "SUPPORTED"}
    result = {"controls_passed": True, "per_seed": [{"delta": 0.125}] * 8}
    assert assess_information(record, result, [])["level"] == "candidate"
    prior = [{"hypothesis_id": f"H-PM-CODEX-C-REFLECTION-OLD-{i}"} for i in range(3)]
    assert assess_information(record, result, prior)["level"] == "low"
    assert record["assessment"] == "SUPPORTED"


@pytest.mark.usefixtures("stable_method_fixture")
def test_verified_worker_rejects_matching_placeholders(tmp_path: Path) -> None:
    paths = _make_held_e0_runtime(tmp_path)
    response = _deterministic_experiment_source(0.1)
    cycle_calls = []

    def role_runner(*, role_dir: Path, role: str, prompt: str, transport: Dict[str, Any]) -> Dict[str, Any]:
        cycle_calls.append(role)
        if role == "director":
            return _proposal_template(1, "BASE-MEM-REV23")
        if role == "executor":
            source = response if role_dir.name.endswith("repair-1") else response.replace(
                '"observations": len(world)', '"observations": 0')
            return {"summary": "test measurement contract", "python_source": source}
        return {
            "assessment": "SUPPORTED", "information_value": "material", "summary": "Matched assay.",
            "control_analysis": "Controls passed.", "falsification_result": "Threshold survived.",
            "theory_update": "Limited update.", "limitations": "Synthetic assay.", "next_experiment": "Change the noise.",
        }

    outcome = run_continuous_cpu_research(paths, max_cycles=1, mirror_drive=False, role_runner=role_runner)
    assert outcome["status"] == "COMPLETE"
    assert cycle_calls == ["director", "executor", "executor", "critic"]
    folder = next((paths.research_root / "continuous_cpu" / "cycles").iterdir())
    assert "no evaluated observations" in load_json(folder / "EXECUTOR_ERROR.json")["error"]
    verification = load_json(folder / "VERIFICATION_RECEIPT.json")
    assert verification["attempt"] == 2
    for worker in verification["workers"]:
        assert set(worker["environment"]["threads"].values()) == {"1"}
        assert all(pool["num_threads"] == 1 for pool in worker["environment"]["native_pools"])


@pytest.mark.parametrize("case", ["noisy_threshold", "shifted_observations", "distractor_competition"])
def test_trusted_core_slot_executes_actual_causal_assay(tmp_path: Path, monkeypatch, case: str) -> None:
    paths = _make_held_e0_runtime(tmp_path)
    monkeypatch.setattr("pm_autonomous.continuous_research.select_topic",
                        lambda completed, failures: select_topic(completed, failures) | {"core_case": case})

    def unexpected_role(**_kwargs):
        pytest.fail("the pinned assay was unexpectedly delegated to a provider role")

    result = run_continuous_cpu_research(paths, max_cycles=1, mirror_drive=False, role_runner=unexpected_role)
    assert result["status"] == "COMPLETE"
    lane = paths.research_root / "continuous_cpu"
    cycle = next((lane / "cycles").glob("cc-*"))
    proposal = load_json(cycle / "PROPOSAL.json")
    evidence = load_json(cycle / "EXPERIMENT_RECORD.json")
    receipt = load_json(cycle / "VERIFICATION_RECEIPT.json")
    measured = load_json(cycle / "EXECUTOR_RESULT.json")
    assert proposal["research_topic"] == "A"
    assert evidence["hypothesis_origin"] == "HOST_DEVELOPMENT_PROTOCOL"
    assert evidence["allocation_track"] == CORE_TRACK
    assert evidence["core_intervention"]["case"] == case
    assert measured["controls_passed"] is True
    assert evidence["assessment"] == ("FALSIFIED" if measured["falsifier_triggered"] else "SUPPORTED")
    hashes = {worker["artifact_sha256"]["core_causal_trace.json"] for worker in receipt["workers"]}
    assert hashes == {evidence["core_intervention"]["trace_sha256"]}
    assert sum(row["core_trace"]["same_state_trials"] for row in measured["per_seed"]) == 224
    trace = [row["core_trace"] for row in measured["per_seed"]]
    assert measured["treatment_metrics"]["changed_roots"] == sum(row["action_changes"] > 0 for row in trace)
    assert measured["treatment_metrics"]["substitution_changed_roots"] == sum(
        row["substitution_changes"] > 0 for row in trace) > 0
    # A true null effect on removal is scientifically meaningful. What
    # must vary is the independently sampled held-out world outcomes.
    assert len({(row["treatment"], row["control"]) for row in measured["per_seed"]}) > 1


def test_ambiguous_executor_is_preserved_without_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pm_autonomous.continuous_research import _codex_role_turn
    from uuid import uuid4

    paths = _make_held_e0_runtime(tmp_path)
    role_dir = paths.research_root / "roles" / "executor"
    attempt = role_dir / "attempt-01"
    attempt.mkdir(parents=True)
    atomic_write_json(attempt / "DISPATCH.json", {"role": "executor"})
    events = attempt / "events.jsonl"
    events.write_text(json.dumps({"type": "thread.started", "thread_id": str(uuid4())}) +
                      '\n{"type":"turn.started"}\n', encoding="utf-8")
    (role_dir / "attempt-02" / "sandbox").mkdir(parents=True)
    before = {p.name: sha_file(p) for p in attempt.iterdir()}

    def unsafe(*_args, **_kwargs):
        pytest.fail("ambiguous outcome should not reach admission or dispatch")

    monkeypatch.setattr(codex_orchestrator, "observe_quota", unsafe)
    monkeypatch.setattr(codex_orchestrator, "launch_turn", unsafe)
    for _ in range(3):
        with pytest.raises(RuntimeError, match="UNKNOWN_OUTCOME:preserved unresolved executor"):
            _codex_role_turn(paths=paths, cli="codex", role_dir=role_dir, role="executor",
                             prompt="must not be spent", transport=codex_orchestrator.EXECUTOR_SCHEMA)
    assert {p.name: sha_file(p) for p in attempt.iterdir()} == before
    assert sorted(p.name for p in role_dir.iterdir()) == ["attempt-01", "attempt-02"]


def test_verified_turn_recovers_and_confirmed_quota_sandbox_is_reused(tmp_path, monkeypatch):
    from pm_autonomous.continuous_research import _codex_role_turn
    from uuid import uuid4

    paths = _make_held_e0_runtime(tmp_path)
    role_dir = paths.research_root / "roles" / "executor"
    first = role_dir / "attempt-01"
    second = role_dir / "attempt-02"
    first.mkdir(parents=True)
    (second / "sandbox").mkdir(parents=True)
    atomic_write_json(first / "DISPATCH.json", {"role": "executor"})
    atomic_write_json(first / "PROCESS_EXIT.json", {"returncode": 1})
    thread_start = {"type": "thread.started", "thread_id": str(uuid4())}
    turn_start = {"type": "turn.started"}
    error = {"type": "turn.failed", "error": {"message": "usage limit reached"}}
    (first / "events.jsonl").write_text("\n".join(map(json.dumps, (thread_start, turn_start, error))),
                                      encoding="utf-8")
    calls = []
    payload = {"summary": "verified executor", "python_source": "print(1)"}

    def launch(_cli, attempt, **_kwargs):
        calls.append(attempt)
        assert attempt == second
        answer = {"type": "item.completed", "item": {"type": "agent_message", "text": json.dumps(payload)}}
        done = {"type": "turn.completed", "usage": {"output_tokens": 4}}
        (attempt / "events.jsonl").write_text("\n".join(map(json.dumps, (thread_start, turn_start, answer, done))),
                                            encoding="utf-8")
        atomic_write_json(attempt / "PROCESS_EXIT.json", {"returncode": 0})

    monkeypatch.setattr(codex_orchestrator, "observe_quota", lambda *_: {"admitted": True})
    monkeypatch.setattr(codex_orchestrator, "launch_turn", launch)
    args = dict(paths=paths, cli="codex", role_dir=role_dir, role="executor",
                prompt="fixture", transport=codex_orchestrator.EXECUTOR_SCHEMA)
    assert _codex_role_turn(**args) == payload
    # Simulate a crash before canonical role result restoration; the native
    # receipt and verified stream are enough to restore it without relaunching.
    (role_dir / "RESULT.json").unlink()
    assert _codex_role_turn(**args) == payload
    assert calls == [second]




def test_codex_role_usage_aggregates_from_existing_receipts_only(tmp_path: Path) -> None:
    from pm_autonomous.continuous_research import _codex_usage_by_role
    from pm_autonomous.core import atomic_write_json

    for role, inp, cached, out in (
        ("director", 100, 40, 20),
        ("executor", 180, 60, 75),
        ("executor-repair-1", 80, 10, 25),
        ("critic", 120, 30, 45),
    ):
        p = tmp_path / "roles" / role / "attempt-01" / "COMPLETION.json"
        atomic_write_json(p, {
            "usage": {"input_tokens": inp, "cached_input_tokens": cached, "output_tokens": out},
            "thread_id": "test-role-receipt",
        })
    atomic_write_json(tmp_path / "roles/executor/attempt-02/COMPLETION.json", {
        "usage": {"input_tokens": 40, "cached_input_tokens": 41, "output_tokens": 1},
    })
    measured = _codex_usage_by_role(tmp_path)
    assert measured["director"] == {
        "turns": 1, "input_tokens": 100, "cached_input_tokens": 40, "output_tokens": 20}
    assert measured["executor"] == {
        "turns": 2, "input_tokens": 260, "cached_input_tokens": 70, "output_tokens": 100}
    assert measured["critic"] == {
        "turns": 1, "input_tokens": 120, "cached_input_tokens": 30, "output_tokens": 45}


@pytest.mark.usefixtures("stable_method_fixture")
@pytest.mark.parametrize("handoff_phase", [None, "primary", "replay"])
def test_remote_cpu_receipts_recover_without_local_execution(tmp_path, monkeypatch, handoff_phase):
    from itertools import count
    import subprocess
    import sys
    from pm_autonomous import continuous_research as lane
    from pm_autonomous.providers import kaggle_adapter as kaggle
    from pm_autonomous.providers.continuous_kaggle import ContinuousKaggleController

    paths = _make_held_e0_runtime(tmp_path)
    monkeypatch.delenv("PM_CONTINUOUS_CPU_BACKEND")  # Exercise the production default.
    monkeypatch.delenv("PM_REMOTE_SUBMISSION_APPROVAL", raising=False)
    auth_available = True

    def account(self):
        if not auth_available:
            raise RuntimeError("WAIT_CREDENTIALS:fixture account unavailable")
        return "exampleuser"

    monkeypatch.setattr(kaggle.KaggleCliCpuTransport, "authenticated_owner", account)
    clock = count(10000, 301)
    read_provider = ContinuousKaggleController.read_provider
    monkeypatch.setattr(ContinuousKaggleController, "read_provider", staticmethod(
        lambda *args, **kw: read_provider(*args, now=next(clock), **kw)))
    monkeypatch.setattr(kaggle.shutil, "which", lambda _name: "/unused/fake-kaggle")
    monkeypatch.setattr(lane, "resolve_research_python", lambda **kwargs: pytest.fail("local interpreter probe"))
    monkeypatch.setattr(lane.ResourceBroker, "acquire", lambda *args, **kwargs: pytest.fail("local CPU lease"))
    originals = lane.run_research_source
    calls, jobs, observed, downloads, worker_wrappers = [], {}, {}, [], []
    popen = subprocess.Popen

    def check_host_child(argv, *args, **kwargs):
        if Path(argv[0]).stem.lower().startswith("python"):
            assert len(argv) == 2 and Path(argv[1]).name == "wrapper.py", "unexpected local experiment child"
            worker_wrappers.append(argv[1])
        return popen(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", check_host_child)
    block = "submit"

    def only_remote(**kwargs):
        assert kwargs["execution_backend"] == "kaggle"
        return originals(**kwargs)

    def push(self, manifest, path):
        name = manifest["kernel_ref"]
        assert name not in jobs
        jobs[name] = path.read_text(encoding="utf-8")
        if handoff_phase == ("primary" if len(jobs) == 1 else "replay"):
            _request_test_handoff(paths)
        if len(jobs) == 1:
            raise TimeoutError("submission response deliberately lost")
        return {"accepted": True, "kernel_ref": manifest["kernel_ref"]}

    def status(self, manifest):
        if block == "connection":
            raise TimeoutError("connection lost during execution")
        if block == "missing_status":
            return {}
        return {"state": "RUNNING" if block == "running" else "COMPLETE",
                "kernel_ref": manifest["kernel_ref"]}

    def download(self, manifest, dest, names):
        name = manifest["kernel_ref"]
        downloads.append(name)
        if block == "download":
            raise OSError("temporary result download failure")
        script_dir = tmp_path / name.rsplit("/", 1)[1]
        script_dir.mkdir()
        wrapper = script_dir / "wrapper.py"
        # Same generated kernel, with the provider's output directory redirected to the fixture.
        wrapper.write_text(jobs[name].replace('Path("/kaggle/working")', f"Path({str(script_dir)!r})"),
                           encoding="utf-8")
        proc = subprocess.run([sys.executable, str(wrapper)], cwd=script_dir, capture_output=True,
                              timeout=25, check=False)
        assert proc.returncode == 0, proc.stderr.decode(errors="replace")
        for filename in names:
            (dest / filename).write_bytes((script_dir / filename).read_bytes())
        observed[name] = load_json(dest / "pm_remote_result.json")
        if block == "after_download":
            lane._stop_path(paths).touch()

    def role_runner(*, role, **kwargs):
        calls.append(role)
        if role == "director":
            return _proposal_template(1, "BASE-MEM-REV23")
        if role == "executor":
            source = _deterministic_experiment_source(0.1)
            source += '\n(Path(sys.argv[3]) / "trace.json").write_text("[1,2,3]")'
            return {"summary": "fixture", "python_source": source}
        return {
            "assessment": "SUPPORTED", "information_value": "material", "summary": "Matched assay.",
            "control_analysis": "Controls passed.", "falsification_result": "Threshold survived.",
            "theory_update": "Limited update.", "limitations": "Synthetic assay.", "next_experiment": "Change noise.",
        }

    monkeypatch.setattr(lane, "run_research_source", only_remote)
    monkeypatch.setattr(kaggle.KaggleCliCpuTransport, "push", push)
    monkeypatch.setattr(kaggle.KaggleCliCpuTransport, "status", status)
    monkeypatch.setattr(kaggle.KaggleCliCpuTransport, "download", download)

    def tick():
        return run_continuous_cpu_research(
            paths, max_cycles=1, mirror_drive=False, role_runner=role_runner, remote_new_cycles_only=True,
        )

    assert tick()["status"] == "REMOTE_UNKNOWN_OUTCOME"
    if handoff_phase == "primary":
        assert not (paths.research_root / "continuous_cpu/state/HANDOFF_READY.json").exists()
    monkeypatch.setenv("PM_CONTINUOUS_CPU_BACKEND", "local")
    auth_available = False
    block = "connection"
    assert tick()["status"] == "REMOTE_UNKNOWN_OUTCOME"
    block = "missing_status"
    assert tick()["status"] == "REMOTE_UNKNOWN_OUTCOME"
    block = "running"
    assert tick()["status"] == "WAIT_RESOURCE"
    assert len(jobs) == 1 and calls == ["director", "executor"]

    cycle = next((paths.research_root / "continuous_cpu" / "cycles").iterdir())
    intent_path = (paths.workspaces_root / "continuous_cpu" / cycle.name
                   / "attempt-1/run1/remote-primary/_remote_kaggle/SUBMIT_INTENT.json")
    original_intent = intent_path.read_bytes()
    intent = load_json(intent_path)
    intent_path.write_bytes(b"{")
    with pytest.raises(RuntimeError, match="INTEGRITY_FAILURE:malformed remote CPU submission evidence"):
        tick()
    intent["manifest"]["kernel_ref"] = intent["manifest"]["kernel_ref"].replace("exampleuser/", "differentowner/")
    atomic_write_json(intent_path, intent)
    with pytest.raises(RuntimeError, match="INTEGRITY_FAILURE:remote CPU submission intent drift"):
        tick()
    intent_path.write_bytes(original_intent)

    block = "download"
    assert tick()["status"] == "REMOTE_UNKNOWN_OUTCOME"
    block = "after_download"
    assert tick()["status"] == "STOPPED"
    assert not (cycle / "WORKER-1-primary.json").exists()
    assert not (cycle / "COMPLETED.json").exists()
    lane._stop_path(paths).unlink()
    block = "complete"
    assert tick()["status"] == "WAIT_CREDENTIALS"  # Primary recovered, Replay awaits linked credentials.
    assert len(jobs) == 1 and calls == ["director", "executor"]
    assert len(downloads) == 2
    auth_available = True
    assert tick()["status"] == ("HANDOFF_READY" if handoff_phase else "COMPLETE")
    if handoff_phase:
        assert tick()["status"] == "HANDOFF_READY"
    assert len(downloads) == 3
    assert len(jobs) == 2 and calls == ["director", "executor", "critic"]
    assert len(set(worker_wrappers)) == 2
    folder = next((paths.research_root / "continuous_cpu" / "cycles").iterdir())
    verification = load_json(folder / "VERIFICATION_RECEIPT.json")
    assert verification["execution_backend"] == "kaggle"
    assert load_json(folder / "ORIGIN.json")["cpu_execution_backend"] == "kaggle"
    assert verification["combined_wall_seconds"] <= verification["combined_budget_seconds"] <= 60
    assert verification["deterministic_replay_matched"] is True
    for run, worker in enumerate(("primary", "replay"), 1):
        work = paths.workspaces_root / "continuous_cpu" / folder.name / "attempt-1"
        work = work / ("run1" if run == 1 else "run2_verify") / ("remote-" + worker)
        receipt = load_json(folder / f"WORKER-1-{worker}.json")
        execution = load_json(work / "EXECUTION.json")
        observation = work / "_input_observation.json"
        artifact = folder / f"artifacts_attempt_1_run{run}" / ("remote-" + worker) / "trace.json"
        assert receipt["execution_sha256"] == sha_file(work / "EXECUTION.json")
        assert receipt["observation_sha256"] == execution["input_observation_sha256"] == sha_file(observation)
        assert receipt["environment"] == load_json(observation)["environment"]
        assert receipt["artifact_sha256"] == execution["artifact_sha256"] == {"trace.json": sha_file(artifact)}
        assert receipt["input_sha256"] == execution["input_sha256"] == sha_file(folder / "INPUT.json")

    # The same scientific payload cannot authorize altered downloaded results or artifacts.
    manifest = next(iter(observed))
    envelope = observed[manifest]
    primary = paths.workspaces_root / "continuous_cpu" / folder.name / "attempt-1/run1/remote-primary/_remote_kaggle"
    package = {**load_json(primary / "PACKAGE.json"), "job_sha256": envelope["job_sha256"]}
    for tampered in ({**envelope, "result_sha256": "0" * 64},
                     {**envelope, "observation_b64": "e30="},
                     {**envelope, "artifacts_b64": {"trace.json": "W10="}},
                     {**envelope, "artifacts_b64": {}}):
        with pytest.raises(RuntimeError, match="INTEGRITY_FAILURE"):
            kaggle._verify_cpu_result(tampered, package)


def test_compact_retry_keeps_science_and_reduces_only_failed_source_context():
    from pm_autonomous.continuous_research import _compact_executor_failure, _executor_prompt

    proposal = _proposal_template(1, "BASE-MEM-REV23")
    source = "# implementation context\n" * 400 + "bad =\n"
    error = SyntaxError("invalid syntax", ("experiment_script.py", 401, 6, "bad ="))
    old = _executor_prompt(proposal=proposal, input_schema={}, repair_error={
        "previous_source": source, "error": str(error), "attempt": 1,
    })
    compact = _compact_executor_failure(source, error, 1)
    new = _executor_prompt(proposal=proposal, input_schema={}, repair_error=compact)
    assert new.split("\nPROPOSAL:\n")[1] == old.split("\nPROPOSAL:\n")[1]
    assert compact["category"] == "SYNTAX" and "bad =" in compact["source_excerpt"]
    assert len(new.encode()) < len(old.encode()) * 0.5



@pytest.mark.usefixtures("stable_method_fixture")
def test_executor_does_not_retry_identical_static_failure(tmp_path, monkeypatch):
    from pm_autonomous import continuous_research as lane

    paths = _make_held_e0_runtime(tmp_path)
    calls = []
    monkeypatch.setattr(lane, "resolve_research_python", lambda **kw: pytest.fail("failed source reached CPU"))

    def role_runner(*, role, role_dir, **kwargs):
        calls.append(role)
        if role == "director":
            return _proposal_template(1, "BASE-MEM-REV23")
        if role == "executor":
            if role_dir.name == "executor-repair-1":
                lane._stop_path(paths).write_text("{}")
            return {"summary": "same invalid source", "python_source": "import os"}
        pytest.fail("failed experiment reached Critic")

    outcome = run_continuous_cpu_research(paths, max_cycles=1, mirror_drive=False, role_runner=role_runner)
    assert outcome["status"] == "STOPPED"
    assert calls == ["director", "executor", "executor"]
    folder = next((paths.research_root / "continuous_cpu/cycles").iterdir())
    failure = load_json(folder / "EXECUTOR_ERROR.json")
    assert failure["category"] == "FORBIDDEN_OPERATION"
    assert "previous_source" not in failure
    assert load_json(folder / "TECHNICAL_FAILURE.json")["error"].endswith("unchanged failed source")


def test_worker_environments_match_only_ignores_native_pool_enumeration_order():
    from pm_autonomous.continuous_research import _worker_environments_match

    blas = {"internal_api": "openblas", "version": "0.3.27", "num_threads": 1}
    omp = {"internal_api": "openmp", "version": None, "num_threads": 1}
    primary = {"python": "3.13", "numpy": "2.1.3", "torch": "2.11.0+cpu", "native_pools": [blas, omp]}
    replay = {**primary, "native_pools": [omp, blas]}
    assert _worker_environments_match(primary, replay)
    assert not _worker_environments_match(primary, {**replay, "numpy": "2.2.0"})
    assert not _worker_environments_match(primary, {**replay, "native_pools": [omp, {**blas, "num_threads": 2}]})
    assert not _worker_environments_match(primary, {**replay, "native_pools": [omp, {**blas, "version": "0.3.29"}]})
    assert not _worker_environments_match(primary, {**replay, "native_pools": [omp, blas, blas]})



def test_existing_cycle_backend_is_recovered_without_current_configuration(tmp_path, monkeypatch):
    from pm_autonomous.continuous_research import _cycle_cpu_backend

    cycle = tmp_path / "cycles" / "cc-legacy"
    workspace = tmp_path / "workspaces"
    origin = {"cycle_id": cycle.name}
    monkeypatch.setenv("PM_CONTINUOUS_CPU_BACKEND", "kaggle")
    assert _cycle_cpu_backend(cycle, workspace, origin) == "local"
    assert _cycle_cpu_backend(cycle, workspace, {**origin, "cpu_execution_backend": "local"}) == "local"

    pending = workspace / "continuous_cpu" / cycle.name / "attempt-1/run1/remote-primary/_remote_kaggle"
    atomic_write_json(pending / "SUBMIT_INTENT.json", {})
    monkeypatch.setenv("PM_CONTINUOUS_CPU_BACKEND", "local")
    assert _cycle_cpu_backend(cycle, workspace, origin) == "kaggle"
    with pytest.raises(RuntimeError, match="INTEGRITY_FAILURE:saved CPU backend conflicts with remote intent"):
        _cycle_cpu_backend(cycle, workspace, {**origin, "cpu_execution_backend": "local"})
    atomic_write_json(cycle / "CPU_EXECUTION_BACKEND.json", {"backend": "kaggle"})
    assert _cycle_cpu_backend(cycle, workspace, origin) == "kaggle"
    with pytest.raises(RuntimeError, match="INTEGRITY_FAILURE:conflicting cycle CPU backend"):
        _cycle_cpu_backend(cycle, workspace, {**origin, "cpu_execution_backend": "local"})


@pytest.mark.parametrize(("override", "reason"), [
    ("", "UNKNOWN_REMOTE_CPU_BACKEND"),
    ("cloudrun", "CLOUDRUN_BUDGET_AND_IMAGE_NOT_VERIFIED"),
    ("invalid", "UNKNOWN_REMOTE_CPU_BACKEND"),
    ("local", "LOCAL_CPU_DISABLED_FOR_NEW_AUTONOMOUS_CYCLES"),
])
def test_new_cycle_with_unsupported_backend_does_not_dispatch(tmp_path, monkeypatch, override, reason):
    paths = _make_held_e0_runtime(tmp_path)
    monkeypatch.setenv("PM_CONTINUOUS_CPU_BACKEND", override)

    def unexpected(**kwargs):
        pytest.fail("unsupported backend dispatched a role")

    outcome = run_continuous_cpu_research(
        paths, max_cycles=1, mirror_drive=False, role_runner=unexpected, remote_new_cycles_only=True,
    )
    assert outcome["status"] == "WAIT_RESOURCE"
    assert outcome["reason"] == f"WAIT_RESOURCE:{reason}"
    lane = paths.research_root / "continuous_cpu"
    assert not list((lane / "cycles").iterdir())


def _request_test_handoff(paths):
    path = paths.research_root / "continuous_cpu/state/HANDOFF_REQUEST.json"
    atomic_write_json(path, {"schema": "pm_cpu_handoff_request_v1", "request_id": "a" * 32})
    return path


@pytest.fixture
def handoff_fixture(monkeypatch):
    from pm_autonomous import continuous_research as lane

    monkeypatch.delenv("PM_CONTINUOUS_CPU_BACKEND", raising=False)
    monkeypatch.setattr(lane.ResourceBroker, "acquire", lambda *a, **kw: pytest.fail("local lease"))
    monkeypatch.setattr(lane, "resolve_research_python", lambda **kw: pytest.fail("local interpreter"))
    monkeypatch.setattr(lane, "run_research_source", lambda **kw: pytest.fail("local experiment"))
    workers = []

    def worker(*, name, input_sha, seeds, run_options, **kwargs):
        assert run_options["execution_backend"] == "kaggle"
        workers.append(name)
        result = {
            "input_sha256": input_sha, "treatment_metrics": {"score": 0.75}, "control_metrics": {"score": 0.5},
            "comparison": {"primary_metric": "score", "higher_is_better": True, "treatment_mean": 0.75,
                           "control_mean": 0.5, "delta": 0.25, "wins": len(seeds), "ties": 0, "losses": 0},
            "per_seed": [{"seed": seed, "observations": 32, "treatment": 0.75, "control": 0.5, "delta": 0.25}
                         for seed in seeds],
            "falsifier_triggered": False, "falsifier_detail": "known fixture", "controls_passed": True,
        }
        lane.validate_experiment_result(result, expected_input_sha256=input_sha, expected_seed_count=len(seeds),
                                        expected_seeds=seeds)
        return result, {"input_sha256": input_sha, "elapsed_seconds": 1.0,
                        "environment": {"native_pools": []}, "artifact_sha256": {}}

    monkeypatch.setattr(lane, "_run_portfolio_worker", worker)

    def role_response(role):
        if role == "director":
            return _proposal_template(1, "BASE-MEM-REV23")
        if role == "executor":
            return {"summary": "handoff fixture", "python_source": _deterministic_experiment_source(0.1)}
        return {"assessment": "SUPPORTED", "information_value": "material", "summary": "Fixture result.",
                "control_analysis": "Matched.", "falsification_result": "Threshold survived.",
                "theory_update": "Synthetic only.", "limitations": "Fixture.", "next_experiment": "Vary noise."}

    return workers, role_response


@pytest.mark.usefixtures("stable_method_fixture")
@pytest.mark.parametrize("phase", ["director", "executor_saved", "cycle_completed",
                                  "ledger_committed", "memory_committed", "before_ready"])
def test_quiescent_handoff_repairs_persisted_checkpoints_without_role_or_memory_duplication(
    tmp_path, monkeypatch, handoff_fixture, phase,
):
    from pm_autonomous import continuous_research as lane

    paths = _make_held_e0_runtime(tmp_path)
    root = paths.research_root / "continuous_cpu"
    workers, response = handoff_fixture
    calls = []
    injected = False

    def request_once(crash=False):
        nonlocal injected
        if not injected:
            injected = True
            _request_test_handoff(paths)
            if crash:
                raise KeyboardInterrupt

    def roles(*, role, **kwargs):
        calls.append(role)
        if phase == "director" and role == "director":
            request_once()
        return response(role)

    save = lane.once_write_json
    update = lane.atomic_write_json
    status = lane._write_lane_status
    append_memory = lane._append_continuous_memory

    def save_once(path, value):
        save(path, value)
        if phase == "executor_saved" and path.name == "EXECUTOR_CODE.json":
            request_once()

    def write_atomic(path, value):
        if (phase == "memory_committed" and path.name == "STATE.json"
                and value.get("completed_cycles") == 1 and value.get("current_cycle") is None):
            request_once(crash=True)
        if phase == "before_ready" and path.name == "HANDOFF_READY.json" and not (root / "state/CRASH_INJECTED").exists():
            (root / "state/CRASH_INJECTED").touch()
            raise KeyboardInterrupt
        return update(path, value)

    def report(*args, **kwargs):
        result = status(*args, **kwargs)
        if phase in {"cycle_completed", "before_ready"} and kwargs["status_label"] == "CYCLE_COMPLETED":
            request_once()
        return result

    def append(*args, **kwargs):
        if phase == "ledger_committed":
            assert not (root / "memory/revision-000001.json").exists() or injected
            request_once(crash=True)
        return append_memory(*args, **kwargs)

    monkeypatch.setattr(lane, "once_write_json", save_once)
    monkeypatch.setattr(lane, "atomic_write_json", write_atomic)
    monkeypatch.setattr(lane, "_write_lane_status", report)
    monkeypatch.setattr(lane, "_append_continuous_memory", append)

    def tick():
        return run_continuous_cpu_research(paths, mirror_drive=False, role_runner=roles, remote_new_cycles_only=True)

    if phase in {"ledger_committed", "memory_committed", "before_ready"}:
        with pytest.raises(KeyboardInterrupt):
            tick()
        assert not (root / "state/HANDOFF_READY.json").exists()

    assert tick()["status"] == "HANDOFF_READY"
    assert tick()["status"] == "HANDOFF_READY"
    assert calls == ["director", "executor", "critic"]
    assert workers == ["primary", "replay"]
    ready_path = root / "state/HANDOFF_READY.json"
    proof = load_json(ready_path)
    assert proof["state_sha256"] == sha_file(root / "state/STATE.json")
    assert proof["memory_sha256"] == sha_file(root / "memory/LATEST.json")
    assert proof["memory_revision"] == 1 and proof["undispatched_cycle"] is None
    assert len(list((root / "cycles").iterdir())) == 1
    assert len(load_json(root / "memory/LATEST.json")["completed_cycles"]) == 1
    db = Ledger(root / "registry/events.sqlite")
    try:
        assert db.verify() == proof["ledger_tail_sha256"]
        assert len(db.records("CYCLE_COMPLETED")) == 1
    finally:
        db.close()

    with get_platform_adapter().host_lock(root / "state/continuous-cpu.lock"):
        pass


@pytest.mark.usefixtures("stable_method_fixture")
def test_handoff_reservation_is_preserved_and_reused_on_cancel(tmp_path, monkeypatch, handoff_fixture):
    from pm_autonomous import continuous_research as lane

    paths = _make_held_e0_runtime(tmp_path)
    root = paths.research_root / "continuous_cpu"
    workers, response = handoff_fixture
    select = lane.select_topic

    def select_then_request(*args):
        _request_test_handoff(paths)
        return select(*args)

    monkeypatch.setattr(lane, "select_topic", select_then_request)
    calls = []

    def roles(*, role, **kwargs):
        calls.append(role)
        return response(role)

    def tick():
        return run_continuous_cpu_research(
            paths, max_cycles=1, mirror_drive=False, role_runner=roles, remote_new_cycles_only=True,
        )

    assert tick()["status"] == "HANDOFF_READY"
    ready = load_json(root / "state/HANDOFF_READY.json")
    assert ready["undispatched_cycle"]
    cycle = root / "cycles" / ready["undispatched_cycle"]
    origin_sha = sha_file(cycle / "ORIGIN.json")
    assert load_json(cycle / "ORIGIN.json")["cpu_execution_backend"] == "kaggle"
    assert calls == workers == []
    (root / "state/HANDOFF_REQUEST.json").unlink()
    assert tick()["status"] == "COMPLETE"
    assert calls == ["director", "executor", "critic"] and workers == ["primary", "replay"]
    assert sha_file(cycle / "ORIGIN.json") == origin_sha
    assert (cycle / "COMPLETED.json").is_file()


@pytest.mark.usefixtures("stable_method_fixture")
def test_handoff_releases_both_driver_locks_and_excludes_a_duplicate_scheduler(
    tmp_path, monkeypatch, handoff_fixture,
):
    from pm_autonomous import continuous_research as lane

    paths = _make_held_e0_runtime(tmp_path)
    root = paths.research_root / "continuous_cpu"
    workers, response = handoff_fixture
    calls = []
    saved_lane = lane.run_continuous_cpu_research
    options = dict(cli="codex", supervisor_args=[], max_cycles=None, max_turns=None, retry=False,
                   continuous=True, runtime_paths=paths, sync_drive=False, continuous_cpu_research=True)

    def roles(*, role, **kwargs):
        calls.append(role)
        if role == "executor":
            _request_test_handoff(paths)
            with pytest.raises(RuntimeError, match="ALREADY_RUNNING"):
                drive(paths.research_root, **options)
        return response(role)

    monkeypatch.setattr(lane, "run_continuous_cpu_research",
                        lambda runtime_paths, **kwargs: saved_lane(runtime_paths, role_runner=roles, **kwargs))
    assert drive(paths.research_root, **options)["status"] == "HANDOFF_READY"
    assert drive(paths.research_root, **options)["status"] == "HANDOFF_READY"
    assert calls == ["director", "executor", "critic"] and workers == ["primary", "replay"]
    driver = load_json(paths.research_root / "state/CODEX_DRIVER_STATUS.json")
    assert driver["running"] is False
    adapter = get_platform_adapter()
    with adapter.host_lock(paths.research_root / "state/codex-orchestrator.lock"):
        with adapter.host_lock(root / "state/continuous-cpu.lock"):
            assert (root / "state/HANDOFF_READY.json").is_file()



@pytest.mark.usefixtures("stable_method_fixture")
@pytest.mark.parametrize("replacement_fails", [False, True])
def test_numpy_worker_recovery_keeps_original_and_never_calls_executor_again(
    tmp_path, monkeypatch, handoff_fixture, replacement_fails,
):
    import base64
    from hashlib import sha256
    from pm_autonomous import continuous_research as lane
    from pm_autonomous.providers.kaggle_adapter import _cpu_runtime
    from pm_autonomous.research_runner import RESEARCH_HARNESS_CODE

    paths = _make_held_e0_runtime(tmp_path)
    workers, response = handoff_fixture
    saved_worker = lane._run_portfolio_worker
    roles = []
    submitted = set()
    cycle_root = paths.research_root / "continuous_cpu"

    def run_role(*, role, **kwargs):
        roles.append(role)
        return response(role)

    def run_worker(*, attempt, name, **kwargs):
        submitted.add((attempt, name))
        if attempt == 1 or replacement_fails:
            raise RuntimeError("WAIT_RESOURCE:remote worker ended without verified evidence")
        return saved_worker(name=name, **kwargs)

    def run():
        return lane.run_continuous_cpu_research(paths, role_runner=run_role, max_cycles=1, mirror_drive=False)

    monkeypatch.setattr(lane, "_run_portfolio_worker", run_worker)
    assert run()["status"] == "WAIT_RESOURCE"
    cycle = next((cycle_root / "cycles").iterdir())
    code = load_json(cycle / "EXECUTOR_CODE.json")
    source_sha = sha256(code["python_source"].encode()).hexdigest()
    input_sha = sha_file(cycle / "INPUT.json")
    prior = paths.workspaces_root / "continuous_cpu" / cycle.name / "attempt-1/run1/remote-primary/_remote_kaggle"
    prior.mkdir(parents=True)
    package = {"input_sha256": input_sha, "source_sha256": source_sha, "harness_sha256": "0" * 64}
    job_sha = sha256(json.dumps(package, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    kernel_ref = "synthetic/original"
    original = {
        "PACKAGE.json": package,
        "SUBMIT_INTENT.json": {"no_resubmit": True, "manifest": {"job_sha256": job_sha, "kernel_ref": kernel_ref}},
        "SUBMIT_RESULT.json": {"accepted": True, "kernel_ref": kernel_ref, "version": 1},
        "COLLECTED.json": {"schema": "pm_remote_cpu_result_v2", "job_sha256": job_sha,
                           "failure": "REMOTE_WORKER_DID_NOT_VERIFY"},
    }
    for name, data in original.items():
        atomic_write_json(prior / name, data)
    hashes = {name: sha_file(prior / name) for name in original}
    plan = {
        "schema": "pm_remote_cpu_numpy_recovery_v1",
        "cycle_id": cycle.name,
        "input_sha256": input_sha,
        "source_sha256": source_sha,
        "prior_intent_sha256": hashes["SUBMIT_INTENT.json"],
        "prior_acknowledgement_sha256": hashes["SUBMIT_RESULT.json"],
        "prior_failure_sha256": hashes["COLLECTED.json"],
        "replacement_harness_sha256": sha256(RESEARCH_HARNESS_CODE.encode()).hexdigest(),
        "replacement_runtime_sha256": sha256(base64.b64decode(_cpu_runtime())).hexdigest(),
        "replacement_primary_limit": 1,
        "reproduction": {"category": "sandbox_access", "old_harness_sha256": "0" * 64,
                         "image_digest": "1" * 64, "exact_package_reproduction_sha256": "2" * 64,
                         "kaggle_probe_sha256": "3" * 64, "fixed_pair_sha256": "4" * 64},
    }
    plan_path = cycle / "REMOTE_CPU_RECOVERY.json"
    atomic_write_json(plan_path, {**plan, "replacement_primary_limit": 2})
    with pytest.raises(RuntimeError, match="INTEGRITY_FAILURE"):
        lane._verify_numpy_recovery(cycle, paths.workspaces_root, input_sha, "kaggle")
    atomic_write_json(plan_path, plan)
    status = run()["status"]
    assert sha_file(cycle / "INPUT.json") == input_sha
    assert load_json(cycle / "EXECUTOR_CODE-repair-1.json") == code
    assert all(sha_file(prior / name) == sha for name, sha in hashes.items())
    assert not (cycle / "WORKER-1-primary.json").exists()
    if replacement_fails:
        assert status == "WAIT_RESOURCE"
        assert run()["status"] == "WAIT_RESOURCE"
        assert submitted == {(1, "primary"), (2, "primary")}
        assert roles == ["director", "executor"]
        assert not (cycle / "COMPLETED.json").exists()
    else:
        assert status == "COMPLETE"
        assert submitted == {(1, "primary"), (2, "primary"), (2, "replay")}
        assert roles == ["director", "executor", "critic"]
        assert workers == ["primary", "replay"]
        verified = load_json(cycle / "VERIFICATION_RECEIPT.json")
        assert verified["attempt"] == 2
        assert verified["remote_recovery_sha256"] == sha_file(plan_path)
        assert (cycle / "COMPLETED.json").is_file()


def test_numpy_rng_preloads_under_split_prefix_without_widening_sandbox(tmp_path):
    import ast
    import os
    import subprocess
    import sys
    from pm_autonomous.research_runner import CPU_THREAD_ENV, RESEARCH_HARNESS_CODE, inspect_research_source

    work = tmp_path / "work"
    artifacts = tmp_path / "artifacts"
    work.mkdir()
    artifacts.mkdir()
    input_path = tmp_path / "INPUT.json"
    atomic_write_json(input_path, {"seed": 123})
    private = tmp_path / "unapproved.txt"
    private.write_text("isolated sentinel", encoding="utf-8")
    script = work / "experiment_script.py"
    harness = work / "_research_harness.py"
    # Match Linux split-prefix behavior: the interpreter's site-packages are not
    # in the read roots, even when this fixture is hosted on Windows.
    env = {**os.environ, **CPU_THREAD_ENV, "PM_CONTINUOUS_CPU_CONTRACT": "1", "PM_REQUIRE_TORCH": "0",
           "PM_RESEARCH_READ_ROOTS": json.dumps([str(work), str(artifacts)]),
           "PM_RESEARCH_READ_FILES": json.dumps([str(input_path)])}
    env.pop("PYTHONPATH", None)
    env.pop("PM_CONTINUOUS_CORE_SOURCE", None)
    argv = [sys.executable, "-X", "utf8", str(harness), str(script), str(input_path),
            sha_file(input_path), str(work), str(artifacts)]

    def run(source, harness_code=RESEARCH_HARNESS_CODE):
        inspect_research_source(source)
        script.write_text(source, encoding="utf-8")
        harness.write_text(harness_code, encoding="utf-8")
        observation = work / "_input_observation.json"
        observation.unlink(missing_ok=True)
        return subprocess.run(argv, cwd=work, env=env, capture_output=True, text=True, timeout=15)

    rng = (
        "import json, sys, numpy as np\nfrom pathlib import Path\n"
        "packet = json.loads(Path(sys.argv[1]).read_bytes())\n"
        "print(np.random.Generator(np.random.PCG64DXSM(packet['seed'])).normal(size=8).tolist())\n"
    )
    previous = RESEARCH_HARNESS_CODE.replace("    import numpy.random\n", "", 1)
    failed = run(rng, previous)
    assert failed.returncode != 0 and "RESEARCH_READ_OUTSIDE_SANDBOX" in failed.stderr
    assert "numpy/random/" in failed.stderr.replace("\\", "/")
    with_rng, replay = run(rng), run(rng)
    assert with_rng.returncode == replay.returncode == 0
    assert ast.literal_eval(with_rng.stdout) == ast.literal_eval(replay.stdout)
    receipt = load_json(work / "_input_observation.json")
    assert receipt["input_sha256"] == sha_file(input_path)
    assert receipt["environment"]["python"] and receipt["environment"]["numpy"]
    assert receipt["environment"]["threads"] == CPU_THREAD_ENV
    assert all(p["num_threads"] == 1 for p in receipt["environment"]["native_pools"])

    for extra, expected in (
        (f"\nPath({str(private)!r}).read_text()", "RESEARCH_READ_OUTSIDE_SANDBOX"),
        (f"\nPath({str(private)!r}).write_text('changed')", "RESEARCH_WRITE_OUTSIDE_SANDBOX"),
        ("\nsys.audit('ctypes.dlopen', 'fixture')", "RESEARCH_SIDE_EFFECT_DENIED"),
        ("\nsys.audit('socket.connect', None)", "RESEARCH_SIDE_EFFECT_DENIED"),
        ("\nsys.audit('subprocess.Popen', None)", "RESEARCH_SIDE_EFFECT_DENIED"),
    ):
        denied = run(rng + extra)
        assert denied.returncode != 0 and expected in denied.stderr
        assert not (work / "_input_observation.json").exists()
    for name in ("socket", "ctypes", "subprocess"):
        with pytest.raises(RuntimeError, match="FORBIDDEN_OPERATION"):
            inspect_research_source(f"import {name}")
    assert private.read_text(encoding="utf-8") == "isolated sentinel"
