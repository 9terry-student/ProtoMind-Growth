import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from track_b_v05.core import independent
from track_b_v06.experiment import load_v05_frozen_checkpoint
from track_b_v06.loop import ContinuousPlanningLoop as OriginalLoop, load_v06_checkpoint
from track_b_v07.controller import ActiveRelationProbe
from track_b_v07.experiment import ROOT, evaluation_seed, trajectory_digest
from track_b_v07.loop import ContinuousPlanningLoop


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def make(condition="E", cls=ContinuousPlanningLoop, **kwargs):
    model, cells, edges, path, sha = load_v05_frozen_checkpoint(0, ROOT / "evidence/formal")
    return cls(condition, model, cells, edges, path, sha, 1333101,
               static_warmup_episodes=16, validate_every_episodes=4, **kwargs)


def test_numeric_agent_boundary():
    source = (ROOT / "track_b_v07/controller.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden = {"simulator", "execute", "RelationWorld", "collect", "audit_regime_invalid_edges"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert not forbidden.intersection(x.name for x in node.names)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert node.value not in {"E5", "E5-Changed", "E5-Null", "E5-Shift"}
    assert "oracle" not in {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}


@pytest.mark.parametrize("condition", ["A", "B", "C", "D"])
def test_legacy_conditions_match_original(condition):
    schedule = [("E5", 4), ("E5-Changed", 4)]
    old = make(condition, OriginalLoop)
    expected = old.run_schedule(schedule)
    new = make(condition)
    actual = new.run_schedule(schedule)
    assert expected["episode_logs"] == actual["episode_logs"]
    assert trajectory_digest(old) == trajectory_digest(new)
    assert expected["monitor_summary"] == actual["monitor_summary"]


def test_probes_act_within_budget_and_preserve_goals_and_weights():
    loop = make()
    result = loop.run_schedule([("E5", 4), ("E5-Changed", 8)])
    assert result["metrics"]["probe_action_changes"] > 0
    assert result["metrics"]["targeted_transition_hits"] > 0
    assert result["metrics"]["probe_actions"] <= 4 * 12
    for ep in loop.episodes:
        assert len(ep.actions) == 12
    for log in loop.episode_logs:
        probes = [p for p in loop.prober.logs if p["episode"] == log["episode_index"]]
        assert len(probes) <= 4
        assert all(p["step"] >= log["horizon"] for p in probes)
    assert result["integrity"]["model_unchanged"]
    assert result["integrity"]["original_edge_weights_intact"]
    for rec in loop.monitor.records.values():
        for state in rec.state_history[1:]:
            assert state["original_weights_intact"]
        ids = rec.evidence_ids
        if ids.get("selection_ids") and ids.get("confirmation_ids"):
            independent(ids["selection_ids"], ids["confirmation_ids"])


@pytest.mark.parametrize("condition", ["E", "E_random", "E_no_uncertainty", "E_no_online"])
def test_exact_resume_and_reject_wrong_protocol(condition, tmp_path):
    schedule = [("E5", 4), ("E5-Changed", 8), ("E5", 4)]
    full = make(condition)
    reference = full.run_schedule(schedule)
    part = make(condition)
    checkpoint = tmp_path / "part.pt"
    part.run_schedule(schedule, checkpoint_path=checkpoint, stop_after_episodes=7)
    resumed = make(condition)
    actual = resumed.run_schedule(schedule, checkpoint_path=checkpoint, resume=True)
    assert actual["episode_logs"] == reference["episode_logs"]
    assert actual["probe"] == reference["probe"]
    assert actual["monitor_summary"] == reference["monitor_summary"]
    assert trajectory_digest(full) == trajectory_digest(resumed)
    wrong = make(condition, probe_budget=2)
    with pytest.raises(ValueError, match="configuration mismatch"):
        wrong.run_schedule(schedule, checkpoint_path=checkpoint, resume=True)
    bad = tmp_path / "bad.pt"
    bad.write_bytes(checkpoint.read_bytes() + b"corrupt")
    bad.with_suffix(".integrity.json").write_bytes(checkpoint.with_suffix(".integrity.json").read_bytes())
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        load_v06_checkpoint(bad)


def test_no_probe_ablation_has_identical_trajectories():
    d, e = make("D"), make("E_no_probe")
    schedule = [("E5", 4), ("E5-Changed", 8)]
    rd, re = d.run_schedule(schedule), e.run_schedule(schedule)
    assert trajectory_digest(d) == trajectory_digest(e)
    assert rd["episode_logs"] == re["episode_logs"]


def test_seed_ranges_are_disjoint():
    # Include simulator reset, warmup, and evaluator-audit seeds, not just base IDs.
    def derived(stage):
        seeds = set()
        for i in range(6):
            for s in range(3):
                base = (45000 + (8101, 9301, 10901)[s] + 1000*i
                        if stage == "v06" else evaluation_seed(stage, i, s))
                seeds.update([base, base+1000, base+2000, base+50000])
                seeds.update(base+10000+17*ep for ep in range(60))
        return seeds
    old, dev, confirm = map(derived, ("v06", "development", "confirmation"))
    assert not (old & dev or old & confirm or dev & confirm)


def test_probe_config_and_random_rng_roundtrip():
    with pytest.raises(ValueError):
        ActiveRelationProbe(1, budget=3)
    probe = ActiveRelationProbe(17, "random")
    state = probe.state_dict()
    value = probe.rng.integers(1000000)
    probe.load_state_dict(state)
    assert probe.rng.integers(1000000) == value
