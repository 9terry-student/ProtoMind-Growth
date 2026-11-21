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
from pm_autonomous.continuous_portfolio import select_topic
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
    # Live host load is shared with the scheduled worker; these fixtures have
    # a separate lease database and run real, small CPU subprocesses.
    monkeypatch.setattr(type(get_platform_adapter()), "observe_cpu",
                        lambda self: CpuObservation(True, 1, 2 ** 24, "test fixture"))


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


@pytest.mark.parametrize(("count", "assessment", "reason"), [
    (4, "INCONCLUSIVE", "four_consecutive_unresolved"),
    (8, "SUPPORTED", "eight_consecutive_low_information"),
])
def test_portfolio_switch_keeps_branch_lineage(count: int, assessment: str, reason: str) -> None:
    history = [{"research_topic": "B", "hypothesis_id": f"b-{i}", "assessment": assessment,
                "information_value": "low", "completed_at": str(i + 1)} for i in range(count)]
    history[:0] = [
        {"research_topic": "A", "hypothesis_id": "a-0", "completed_at": "0"},
        {"research_topic": "C", "hypothesis_id": "c-0", "completed_at": "0"},
        {"research_topic": "G", "hypothesis_id": "g-0", "completed_at": "0"},
    ]
    choice = select_topic(history, [])
    assert choice["selected_topic"] == "C"
    assert choice["parent_hypothesis_id"] == "c-0"
    assert choice["previous_global_hypothesis_id"] == f"b-{count - 1}"
    assert choice["reason"] == reason
    assert choice["candidates"]["B"]["eligible"] is False
    history[-1]["assessment"] = "SUPPORTED"
    history[-1]["information_value"] = "material"
    assert select_topic(history, [])["selected_topic"] == "B"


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

