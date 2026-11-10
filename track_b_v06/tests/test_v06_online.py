"""Unit and integration tests for ProtoMind Track B v0.6 Online Relation Validation & Adaptive Planning."""
import ast
from pathlib import Path
import numpy as np
import pytest
import torch

from track_b_origin.persistence import load_checkpoint
from track_b_origin.representation import initial
from track_b_origin.world_model import WorldModel
from track_b_v05.core import Edge, independent
from track_b_v05.environment import Episode, collect, simulator
from track_b_v05.planning import Prediction
from track_b_v06.controller import AdaptiveGraphController, model_sha256
from track_b_v06.loop import ContinuousPlanningLoop, file_sha256, load_v06_checkpoint
from track_b_v06.monitor import OnlineRelationMonitor, edge_weights_digest


FORMAL_CKPT = Path("/tmp/drive_evidence/formal/E5_seed0/runs/E5-m157-e8101/graph_checkpoint.pt")


def _load_fixture_checkpoint():
    if FORMAL_CKPT.exists():
        ckpt = load_checkpoint(FORMAL_CKPT, "cpu")
        model = WorldModel("cpu")
        model.restore(ckpt["model"])
        cells = tuple(ckpt["bank"].live.values())
        edges = ckpt["graph"].approved(cells)
        return model, cells, edges, FORMAL_CKPT, file_sha256(FORMAL_CKPT)
    raise FileNotFoundError(f"Expected baseline checkpoint at {FORMAL_CKPT}")


def test_no_simulator_or_hardcoded_edge_in_monitor_and_controller():
    """Verify monitor.py and controller.py have no simulator imports, env names, or hardcoded pairs."""
    pkg_dir = Path(__file__).resolve().parent.parent
    forbidden_imports = {"simulator", "RelationWorld", "SensorWorld", "scenarios", "execute"}
    forbidden_strings = {"E5", "E5-Null", "E5-Shift", "E5-Changed"}

    for fname in ("monitor.py", "controller.py"):
        fpath = pkg_dir / fname
        source = fpath.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(fpath))

        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    assert alias.name not in forbidden_imports, f"Forbidden import {alias.name} in {fname}"
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert node.value not in forbidden_strings, f"Forbidden env name {node.value} in {fname}"
            elif isinstance(node, ast.Tuple) and len(node.elts) == 2:
                vals = [
                    elt.value
                    for elt in node.elts
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, int)
                ]
                assert vals != [0, 2], f"Hardcoded pair (0, 2) found in {fname}"
                assert vals != [1, 3], f"Hardcoded pair (1, 3) found in {fname}"


def test_episode_disjoint_evidence_enforcement():
    """Verify candidate selection and confirmation splits must be strictly episode-disjoint."""
    model, cells, edges, _, _ = _load_fixture_checkpoint()
    base_pred = Prediction(model, cells)
    monitor = OnlineRelationMonitor(cells, edges, initial_status="ACTIVE")

    eps = tuple(collect("E5", 41001, "test/overlap", 12))
    # Passing overlapping episodes to validate_static must fail independent() check
    with pytest.raises(ValueError, match="Overlapping evidence episodes"):
        monitor.validate_static(base_pred, eps[:8], eps[4:])


def test_relation_suspension_and_weight_immutability():
    """Verify suspension masks invalid relations, changes predictions/plans, and preserves weights."""
    model, cells, edges, _, _ = _load_fixture_checkpoint()
    initial_model_hash = model_sha256(model)
    initial_edge_hashes = {e.identity: edge_weights_digest(e) for e in edges}

    monitor = OnlineRelationMonitor(
        cells,
        edges,
        initial_status="ACTIVE",
        min_eval_rows=6,
        min_eval_episodes=4,
    )
    controller = AdaptiveGraphController(model, cells, monitor=monitor)

    # Find an initial state where active edge 1 is used in the chosen plan or changes the chosen sequence
    env = simulator("E5", 8101 + 8001 + 2)
    candidates = [(a, b) for a in range(5) for b in range(5)]
    test_start = None
    for _ in range(15):
        s = initial(env.reset())
        plan_active = controller.plan(s, candidates, axis=2, goal=0.65)
        if 1 in plan_active["edges"] or plan_active["actions"] == (2, 2):
            test_start = s
            if 1 in plan_active["edges"]:
                break
    assert test_start is not None

    pred_before, _, _ = controller.rollout(test_start, candidates)
    plan_before = controller.plan(test_start, candidates, axis=2, goal=0.65)

    # Feed regime-changed episodes where relation 1 degrades
    changed_eps = tuple(collect("E5-Changed", 52001, "test/changed", 36))
    for ep in changed_eps:
        monitor.observe_episode(ep)
    summary = monitor.validate_online(Prediction(model, cells))
    controller.sync_with_monitor(step=monitor.total_steps_observed)

    assert monitor.records[1].status == "SUSPENDED"
    assert (1, 1) in controller.predictor.masked
    assert summary["total_suspensions"] >= 1

    # Verify rollout predictions and planned outcome/actions change after suspension
    pred_after, _, _ = controller.rollout(test_start, candidates)
    plan_after = controller.plan(test_start, candidates, axis=2, goal=0.65)
    assert float(np.max(np.abs(pred_before - pred_after))) > 1e-4
    assert plan_before["actions"] != plan_after["actions"] or not np.allclose(
        plan_before["predicted"], plan_after["predicted"]
    )

    # Verify original model and all original edge weights are completely untouched
    assert model_sha256(model) == initial_model_hash
    assert monitor.verify_all_integrity()
    for e_id, orig_hash in initial_edge_hashes.items():
        assert edge_weights_digest(monitor.records[e_id].original_edge) == orig_hash


def test_pending_revalidation_and_reactivation_recovery():
    """Verify ACTIVE -> SUSPENDED -> PENDING_REVALIDATION -> ACTIVE lifecycle and conservative masking."""
    model, cells, edges, ckpt_path, ckpt_sha = _load_fixture_checkpoint()
    loop = ContinuousPlanningLoop(
        condition="D",
        model=model,
        cells=cells,
        approved_edges=edges,
        source_checkpoint_path=ckpt_path,
        source_checkpoint_sha256=ckpt_sha,
        seed=19001,
        validate_every_episodes=4,
        static_warmup_episodes=16,
    )
    res = loop.run_schedule([("E5", 12), ("E5-Changed", 24), ("E5", 24)])
    hist = res["monitor_summary"]["relations"]["1"]["state_history"]
    states_visited = [ev["next_state"] for ev in hist]

    assert "ACTIVE" in states_visited
    assert "SUSPENDED" in states_visited
    assert "PENDING_REVALIDATION" in states_visited
    assert res["monitor_summary"]["total_suspensions"] >= 1
    assert res["monitor_summary"]["total_reactivations"] >= 1
    assert res["integrity"]["model_unchanged"] is True
    assert res["integrity"]["original_edge_weights_intact"] is True

    # Verify that every transition with both selection and confirmation IDs is episode-disjoint
    for rec in loop.monitor.records.values():
        sel_ids = rec.evidence_ids.get("selection_ids", ())
        conf_ids = rec.evidence_ids.get("confirmation_ids", ())
        if sel_ids and conf_ids:
            independent(sel_ids, conf_ids)


def test_checkpoint_and_exact_resume_integrity(tmp_path):
    """Verify stopping mid-run and resuming from checkpoint reproduces identical state and results."""
    model1, cells1, edges1, ckpt_path, ckpt_sha = _load_fixture_checkpoint()
    schedule = [("E5", 6), ("E5-Changed", 6)]

    # 1. Uninterrupted reference run
    torch.manual_seed(157)
    full_loop = ContinuousPlanningLoop(
        condition="D",
        model=model1,
        cells=cells1,
        approved_edges=edges1,
        source_checkpoint_path=ckpt_path,
        source_checkpoint_sha256=ckpt_sha,
        seed=29001,
        validate_every_episodes=4,
        static_warmup_episodes=16,
    )
    full_ckpt = tmp_path / "full.pt"
    full_res = full_loop.run_schedule(schedule, checkpoint_path=full_ckpt)

    # 2. Interrupted run stopped at episode 6, then resumed in a fresh instance
    model2, cells2, edges2, _, _ = _load_fixture_checkpoint()
    torch.manual_seed(157)
    part_ckpt = tmp_path / "part.pt"
    loop_stop = ContinuousPlanningLoop(
        condition="D",
        model=model2,
        cells=cells2,
        approved_edges=edges2,
        source_checkpoint_path=ckpt_path,
        source_checkpoint_sha256=ckpt_sha,
        seed=29001,
        validate_every_episodes=4,
        static_warmup_episodes=16,
    )
    stop_res = loop_stop.run_schedule(schedule, checkpoint_path=part_ckpt, stop_after_episodes=6)
    assert stop_res["stopped_early"] is True
    assert stop_res["completed_episodes"] == 6
    assert part_ckpt.exists()
    assert part_ckpt.with_suffix(".integrity.json").exists()

    model3, cells3, edges3, _, _ = _load_fixture_checkpoint()
    loop_resume = ContinuousPlanningLoop(
        condition="D",
        model=model3,
        cells=cells3,
        approved_edges=edges3,
        source_checkpoint_path=ckpt_path,
        source_checkpoint_sha256=ckpt_sha,
        seed=29001,
        validate_every_episodes=4,
        static_warmup_episodes=16,
    )
    resumed_res = loop_resume.run_schedule(schedule, checkpoint_path=part_ckpt, resume=True)

    assert resumed_res["integrity"]["experience_sha256"] == full_res["integrity"]["experience_sha256"]
    assert resumed_res["integrity"]["model_sha256_final"] == full_res["integrity"]["model_sha256_final"]
    assert resumed_res["metrics"]["goal_success_count"] == full_res["metrics"]["goal_success_count"]
    assert np.isclose(resumed_res["metrics"]["one_step_mse"], full_res["metrics"]["one_step_mse"])
    assert np.isclose(
        resumed_res["metrics"]["final_goal_error_mean"], full_res["metrics"]["final_goal_error_mean"]
    )

    # Verify corrupting the checkpoint file triggers integrity error
    bad_ckpt = tmp_path / "corrupt.pt"
    bad_ckpt.write_bytes(part_ckpt.read_bytes() + b"corrupt")
    bad_ckpt.with_suffix(".integrity.json").write_text(
        part_ckpt.with_suffix(".integrity.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Checkpoint SHA-256 mismatch"):
        load_v06_checkpoint(bad_ckpt, "cpu")
