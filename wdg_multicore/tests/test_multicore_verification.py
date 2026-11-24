"""Comprehensive Verification Suite (Tests A through H) for Multi-Core Adapters.

Development-only verification suite. Uses fresh development seeds (77xxxx / 88xxxx);
never touches official confirmation seeds or existing WDG-01a/b evidence.
"""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import secrets
import sqlite3
import sys
import time

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = Path(__file__).resolve().parents[1]
VENDOR_ROOT = PKG_ROOT / "vendor"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wdg_multicore.contract import (
    ADAPTER_EXPOSED,
    INCOMPATIBLE,
    LEVEL_1_NATIVE,
    NATIVE_SUPPORTED,
    NOT_IMPLEMENTED,
    ORIGIN_CORE,
    ORIGIN_EVALUATOR_ONLY,
    ORIGIN_EXTERNAL_AGENT,
    ORIGIN_HUMAN_PRIOR,
    CheckpointIntegrityError,
    InformationLeakageError,
    ObservationEnvelope,
    ProvenanceViolationError,
    TransformIncompatibilityError,
    UnsupportedCapabilityError,
    canonical_digest,
    evaluate_shared_world_compatibility,
    validate_provenance_record,
)
from wdg_multicore.isolation import (
    EVALUATOR_ONLY_MODULES,
    SealedEvaluationRegistry,
    sign_evaluator_receipt,
    utc_now_iso,
)
from wdg_multicore.p18_adapter import (
    P18_NATIVE_WORLD_SCHEMA,
    P18H004Adapter,
    default_p18_prior_manifest,
)
from wdg_multicore.role_workers import launch_role_worker
from wdg_multicore.track_b_adapter import (
    TRACK_B_NATIVE_WORLD_SCHEMA,
    TrackBV1010Adapter,
    default_track_b_prior_manifest,
)

WDG01A_WORLD_SCHEMA = {
    "name": "wdg01a_discrete_2bit_2act_automaton",
    "sensor_dim": 2,
    "sensor_dtype": "int_binary",
    "action_count": 2,
    "outcome_dim": 2,
    "outcome_dtype": "int_binary",
    "stateful_transition": True,
    "requires_candidate_menu": False,
    "requires_repeat_calibration": False,
    "independent_evaluator": True,
}


def _p18_dev_config() -> dict:
    return {
        "budget": 80,
        "menus": 5,
        "candidates": 6,
        "calibration_contexts": 8,
        "route_contexts": 6,
        "holdout": 16,
        "goal_count": 8,
        "repeats": 2,
    }


def _p18_generate_dev_data(seed: int = 770101):
    """Collect public P18 dev data through the isolated evaluator subprocess (never importing world.py)."""
    cfg = _p18_dev_config()
    with launch_role_worker("p18_evaluator") as ev:
        opened = ev.call("open", seed=seed, family="C", variant="native", config=cfg)
        menus = []
        # Pre-collect menus & all (candidate, action) query lookup via separate fresh evaluator calls?
        # Even better: return a live helper function or evaluate via evaluator subprocess directly!
        return cfg, opened


def _tb_generate_dev_episodes(seed: int = 880101, count: int = 12, length: int = 12, world_type: str = "blind"):
    """Collect public Track B dev episodes through the isolated evaluator subprocess."""
    with launch_role_worker("track_b_evaluator") as ev:
        opened = ev.call(
            "open",
            seed=seed,
            world_type=world_type,
            strength="E2" if world_type == "cross_axis" else None,
            null_world=False,
            holdout_count=6,
            holdout_horizon=3,
        )
        kinds = ["old"] * 4 + ["A"] * 4 + ["B"] * 4 + ["ABC"] * max(0, count - 12)
        eps = []
        for i in range(count):
            ep = ev.call(
                "collect_episode",
                kind=kinds[i % len(kinds)],
                ep_seed=seed + 100 + i,
                index=i,
                length=length,
            )
            eps.append(ep)
        return opened, eps


# ==============================================================================
# TEST A — Original Functionality Preservation (Bit-Exact Equivalence)
# ==============================================================================
def test_a_p18_original_functionality_preserved():
    """Direct original P18 H004 Learner/Inquiry/choose vs P18H004Adapter must match identically."""
    p18_path = str(VENDOR_ROOT / "p18_h004")
    if p18_path not in sys.path:
        sys.path.insert(0, p18_path)
    from p18_open_concept_h004.learner import Inquiry, Learner, choose, goal_plan

    cfg = _p18_dev_config()
    seed = 770101
    learner_seed = 771001

    # 1. Direct raw Core execution talking to isolated evaluator #1
    with launch_role_worker("p18_evaluator") as ev1:
        opened1 = ev1.call("open", seed=seed, family="C", variant="native", config=cfg)
        init_rows = opened1["initial_rows"]
        holdout_x = opened1["holdout_x"]
        goal_x = opened1["goal_contexts"]

        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        raw_rng = np.random.default_rng(learner_seed)
        raw_learner = Learner(learner_seed)
        raw_history = copy.deepcopy(init_rows)
        raw_inquiry = Inquiry(learner_seed, raw_history)
        raw_learner.update(raw_history, cold=True)
        raw_selections = []
        raw_scores_list = []
        for _ in range(3):
            menu = ev1.call("menu")
            xs = np.asarray(menu["observations"], dtype=np.float64)
            sel, sc, _, _ = choose("VOI_COMBINED", xs, raw_learner, raw_history, raw_inquiry, raw_rng)
            raw_selections.append(sel)
            raw_scores_list.append(sc)
            resp = ev1.call("act", candidate_idx=sel[0], action=sel[1])
            raw_history.append([menu["observations"][sel[0]], sel[1], resp["y"]])
            raw_learner.update(raw_history, cold=False)
        raw_pred = raw_learner.predict(np.asarray(holdout_x, dtype=np.float64))
        raw_goal_pred = raw_learner.predict(np.asarray(goal_x, dtype=np.float64).reshape(-1, 3)).reshape(2, len(goal_x), 3, 2)
        raw_plan_shared = goal_plan(raw_goal_pred[0])

    # 2. Adapter execution talking to identical isolated evaluator #2
    with launch_role_worker("p18_evaluator") as ev2:
        opened2 = ev2.call("open", seed=seed, family="C", variant="native", config=cfg)
        adapter = P18H004Adapter(arm="VOI_COMBINED")
        manifest = default_p18_prior_manifest(arm="VOI_COMBINED")
        adapter.initialize(manifest, learner_seed)
        adapter.observe(ObservationEnvelope(step=0, payload={"kind": "initial_calibration", "rows": copy.deepcopy(opened2["initial_rows"])}))
        ad_selections = []
        ad_scores_list = []
        for step in range(3):
            menu = ev2.call("menu")
            adapter.observe(ObservationEnvelope(step=step + 1, payload={"kind": "candidate_menu", "observations": menu["observations"]}))
            q = adapter.propose_question()
            ad_selections.append(q["selected"])
            ad_scores_list.append(np.asarray(q["scores"]))
            sel = q["selected"]
            resp = ev2.call("act", candidate_idx=sel[0], action=sel[1])
            adapter.update_from_evidence({"x": menu["observations"][sel[0]], "action": sel[1], "y": resp["y"]})
        ad_pred_out = adapter.predict_before_observation({"observations": opened2["holdout_x"], "goal_contexts": opened2["goal_contexts"]})

    assert ad_selections == raw_selections
    for a_sc, r_sc in zip(ad_scores_list, raw_scores_list):
        assert np.array_equal(a_sc, r_sc)
    assert np.array_equal(np.asarray(ad_pred_out["predictions"]["shared"]), raw_pred[0])
    assert np.array_equal(np.asarray(ad_pred_out["predictions"]["independent"]), raw_pred[1])
    assert ad_pred_out["goal_plans"]["shared"] == raw_plan_shared


@pytest.mark.parametrize("learner_kind,world_type", [
    ("v101_learner", "blind"),
    ("cross_axis_sparse", "cross_axis"),
])
def test_a_track_b_original_functionality_preserved(learner_kind: str, world_type: str):
    """Direct original Track B v0.10.10 Learner/CrossAxisLearner + planner.choose vs Adapter must match identically."""
    tb_path = str(VENDOR_ROOT / "track_b_v1010")
    if tb_path not in sys.path:
        sys.path.insert(0, tb_path)
    from track_b_origin.representation import initial
    from track_b_origin.world_model import WorldModel
    from track_b_v05.environment import Episode
    from track_b_v101.learner import Learner
    from track_b_v101.planner import choose
    from tools.v1010_models import CrossAxisLearner

    _, eps = _tb_generate_dev_episodes(880101 if world_type == "blind" else 880201, count=12, world_type=world_type)
    seed = 881001

    # 1. Direct raw Core execution
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    wm_raw = WorldModel("cpu")
    if learner_kind == "v101_learner":
        raw_learner = Learner("growth", wm_raw, (), (), seed)
    else:
        raw_learner = CrossAxisLearner(wm_raw, (), (), seed, mode="sparse")
    for e in eps:
        ep_obj = Episode(
            e["identity"],
            initial(np.asarray(e["start_obs"], dtype=np.float32)),
            np.asarray(e["actions"], dtype=np.int64),
            np.asarray(e["outcomes"], dtype=np.float32),
        )
        raw_learner.observe(ep_obj)
    test_hist = initial(np.asarray(eps[-1]["start_obs"], dtype=np.float32))
    test_seq = np.asarray([[0, 1, 2], [4, 3, 2], [1, 3, 4]], dtype=np.int64)
    raw_rollout = raw_learner.rollout_sequences(test_hist, test_seq, -1)
    raw_action = int(choose(raw_learner, test_hist, 2, 1, 0.45, source=-1))

    # 2. Adapter execution
    adapter = TrackBV1010Adapter(learner_kind=learner_kind, condition="growth")
    manifest = default_track_b_prior_manifest(learner_kind=learner_kind, condition="growth")
    adapter.initialize(manifest, seed)
    for i, e in enumerate(eps):
        adapter.observe(ObservationEnvelope(step=i, payload=e))
    ad_rollout = np.asarray(
        adapter.predict_before_observation({
            "mode": "rollout",
            "start_obs": eps[-1]["start_obs"],
            "sequences": test_seq.tolist(),
        })["predictions"],
        dtype=np.float32,
    )
    ad_plan = adapter.choose_intervention({
        "start_obs": eps[-1]["start_obs"],
        "horizon": 2,
        "axis": 1,
        "goal": 0.45,
    })

    assert np.array_equal(ad_rollout, raw_rollout)
    assert ad_plan["chosen_action"] == raw_action
    assert sorted(adapter.learner.discovered.keys()) == sorted(raw_learner.discovered.keys())
    assert np.array_equal(adapter.learner.gamma, raw_learner.gamma)
    assert np.array_equal(adapter.learner.driver_axis, raw_learner.driver_axis)
    assert np.array_equal(adapter.learner.node_lut, raw_learner.node_lut)


# ==============================================================================
# TEST B — Knowledge State Lineage & Relation Lifecycle Correspondence
# ==============================================================================
def test_b_knowledge_lineage_p18_and_track_b():
    # P18 lineage via isolated evaluator
    cfg = _p18_dev_config()
    with launch_role_worker("p18_evaluator") as ev:
        opened = ev.call("open", seed=770102, family="C", variant="native", config=cfg)
        p18 = P18H004Adapter(arm="VOI_COMBINED")
        init_res = p18.initialize(default_p18_prior_manifest("VOI_COMBINED"), 771002)
        assert init_res["knowledge_revision"] == 0
        rev1 = p18.observe(ObservationEnvelope(step=0, payload={"kind": "initial_calibration", "rows": opened["initial_rows"]}))
        assert rev1["revision"] == 1
        assert rev1["parent_revision"] == 0
        assert rev1["parent_state_sha256"] == init_res["knowledge_state_sha256"]
        assert rev1["state_sha256"] != init_res["knowledge_state_sha256"]

        menu = ev.call("menu")
        p18.observe(ObservationEnvelope(step=1, payload={"kind": "candidate_menu", "observations": menu["observations"]}))
        q = p18.propose_question()
        sel = q["selected"]
        resp = ev.call("act", candidate_idx=sel[0], action=sel[1])
        rev2 = p18.update_from_evidence({
            "x": menu["observations"][sel[0]],
            "action": sel[1],
            "y": resp["y"],
            "diagnostic_observations": opened["holdout_x"][:4],
        })
        assert rev2["revision"] == 2
        assert rev2["parent_state_sha256"] == rev1["state_sha256"]
        assert rev2["trigger_question_sha256"] == q["question_sha256"]
        assert rev2["mean_abs_prediction_shift"] is not None and rev2["mean_abs_prediction_shift"] >= 0.0

    # Track B lineage (verify episode count, grow cadence, relation state, and event correspondence)
    _, eps = _tb_generate_dev_episodes(880102, count=16, world_type="blind")
    tb = TrackBV1010Adapter("v101_learner", "growth")
    tb_init = tb.initialize(default_track_b_prior_manifest("v101_learner", "growth"), 881002)
    assert tb_init["knowledge_revision"] == 0
    prev_sha = tb_init["knowledge_state_sha256"]
    for i, e in enumerate(eps):
        rev = tb.observe(ObservationEnvelope(step=i, payload=e))
        assert rev["revision"] == i + 1
        assert rev["parent_state_sha256"] == prev_sha
        prev_sha = rev["state_sha256"]
    snap_meta = tb.take_native_snapshot()
    assert snap_meta["step"] == 16
    kr = tb.export_knowledge_revision()
    assert kr["relation_state"]["stored_relation_slots"] == sorted(tb.learner.discovered.keys())
    assert kr["relation_state"]["use_outcome_node"] == bool(tb.learner.use_outcome_node)
    assert "NOT an autonomous concept discovery count" in kr["relation_state"]["note"]


# ==============================================================================
# TEST C — Question Origin Separation & Unsupported API Rejection
# ==============================================================================
def test_c_question_origin_and_rejection():
    cfg = _p18_dev_config()
    with launch_role_worker("p18_evaluator") as ev:
        opened = ev.call("open", seed=770103, family="C", variant="native", config=cfg)
        menu0 = ev.call("menu")["observations"]
        init_rows = opened["initial_rows"]

    # P18 model-driven vs RANDOM vs open-ended vs external intervention
    p18_voi = P18H004Adapter("VOI_COMBINED")
    p18_voi.initialize(default_p18_prior_manifest("VOI_COMBINED"), 771003)
    p18_voi.observe(ObservationEnvelope(step=0, payload={"kind": "initial_calibration", "rows": copy.deepcopy(init_rows)}))
    p18_voi.observe(ObservationEnvelope(step=1, payload={"kind": "candidate_menu", "observations": menu0}))
    q_voi = p18_voi.propose_question()
    assert q_voi["selection_origin"] == ORIGIN_CORE
    assert q_voi["menu_origin"] == ORIGIN_EVALUATOR_ONLY
    assert q_voi["formula_origin"] == ORIGIN_HUMAN_PRIOR
    assert q_voi["open_ended_generation"] == NOT_IMPLEMENTED

    # Open-ended request explicitly returns NOT_IMPLEMENTED
    open_q = p18_voi.propose_question({"open_ended": True})
    assert open_q["status"] == NOT_IMPLEMENTED

    # RANDOM arm selection is HUMAN_SPECIFIED_PRIOR, never PROTOMIND_CORE_GENERATED
    p18_rand = P18H004Adapter("RANDOM")
    p18_rand.initialize(default_p18_prior_manifest("RANDOM"), 771003)
    p18_rand.observe(ObservationEnvelope(step=0, payload={"kind": "initial_calibration", "rows": copy.deepcopy(init_rows)}))
    p18_rand.observe(ObservationEnvelope(step=1, payload={"kind": "candidate_menu", "observations": menu0}))
    q_rand = p18_rand.propose_question()
    assert q_rand["selection_origin"] == ORIGIN_HUMAN_PRIOR

    # External selection must stay EXTERNAL_RESEARCH_AGENT and reject CORE claim
    ext_act = p18_voi.choose_intervention({"external_selection": [0, 1]})
    assert ext_act["origin"] == ORIGIN_EXTERNAL_AGENT
    with pytest.raises(ProvenanceViolationError):
        p18_voi.choose_intervention({"external_selection": [0, 1], "claim_origin": ORIGIN_CORE})

    # Track B: propose_question is NOT_IMPLEMENTED; strict raises; planner.choose NEVER reclassified as question
    tb = TrackBV1010Adapter("v101_learner", "growth")
    tb.initialize(default_track_b_prior_manifest("v101_learner", "growth"), 881003)
    tb_q = tb.propose_question()
    assert tb_q["status"] == NOT_IMPLEMENTED
    assert tb_q["origin"] is None
    with pytest.raises(UnsupportedCapabilityError):
        tb.propose_question({"strict": True})
    with pytest.raises(ProvenanceViolationError):
        tb.propose_question({"claim_origin": ORIGIN_CORE})
    with pytest.raises(ProvenanceViolationError):
        tb.choose_intervention({
            "start_obs": [0.0] * 6,
            "horizon": 2,
            "axis": 0,
            "goal": 0.5,
            "classify_as_core_question": True,
        })
    plan = tb.choose_intervention({"start_obs": [0.0] * 6, "horizon": 2, "axis": 0, "goal": 0.5})
    assert plan["is_core_self_question"] is False
    assert plan["kind"] == "GOAL_DIRECTED_PLANNING_ACTION"
    assert plan["goal_origin"] == ORIGIN_EXTERNAL_AGENT
    assert plan["action_selection_origin"] == ORIGIN_CORE


# ==============================================================================
# TEST D — Pre-Observation Prediction Sealing & Tamper/Replay Verification
# ==============================================================================
def test_d_pre_prediction_sealing_and_immutability(tmp_path: Path):
    key = secrets.token_bytes(32)
    reg = SealedEvaluationRegistry(tmp_path / "sealed.sqlite", key)
    bundle = {
        "core_track": "P18_H004",
        "core_source_sha256": "a" * 64,
        "world_seal": "b" * 64,
        "evaluator_sha256": "c" * 64,
        "observed_history_sha256": "d" * 64,
        "knowledge_revision": 2,
        "knowledge_state_sha256": "e" * 64,
        "predictions": {"holdout": {"shared": [[0.1, 0.2]]}},
        "evaluation_level": LEVEL_1_NATIVE,
        "origin_summary": {"predictions": ORIGIN_CORE},
    }
    sealed = reg.lock_prediction(bundle)
    req = reg.begin_evaluation(sealed["lock_sha256"])

    # Evaluator signs result AFTER lock timestamp
    result_body = {
        "lock_sha256": req["lock_sha256"],
        "attempt": req["attempt"],
        "world_seal": req["world_seal"],
        "evaluator_sha256": req["evaluator_sha256"],
        "evaluated_at": utc_now_iso(),
        "metrics": {"shared": {"mse": 0.01}},
    }
    receipt = sign_evaluator_receipt(result_body, key)
    accepted = reg.accept_receipt(req, receipt)
    assert accepted["metrics"]["shared"]["mse"] == 0.01

    # Duplicate evaluation on same lock must fail closed
    with pytest.raises(ValueError, match="duplicate|completed"):
        reg.begin_evaluation(sealed["lock_sha256"])

    # Direct SQLite UPDATE/DELETE on journal must fail closed due to triggers
    conn = sqlite3.connect(tmp_path / "sealed.sqlite")
    with pytest.raises(sqlite3.IntegrityError, match="sealed journal"):
        conn.execute("UPDATE journal SET body = X'00' WHERE seq = 1")
    with pytest.raises(sqlite3.IntegrityError, match="sealed journal"):
        conn.execute("DELETE FROM journal WHERE seq = 1")
    conn.close()


# ==============================================================================
# TEST E — Memory Preservation: Partial Snapshot vs Full Adapter Checkpoint
# ==============================================================================
def test_e_p18_memory_preservation_partial_vs_full(tmp_path: Path):
    cfg = _p18_dev_config()
    seed = 771004
    manifest = default_p18_prior_manifest("VOI_COMBINED")

    with launch_role_worker("p18_evaluator") as ev_base:
        opened = ev_base.call("open", seed=770104, family="C", variant="native", config=cfg)
        init_rows = opened["initial_rows"]
        holdout_x = opened["holdout_x"]

        # Train base adapter for cold + 2 steps
        base = P18H004Adapter("VOI_COMBINED")
        base.initialize(manifest, seed)
        base.observe(ObservationEnvelope(step=0, payload={"kind": "initial_calibration", "rows": copy.deepcopy(init_rows)}))
        for s in range(2):
            m = ev_base.call("menu")
            base.observe(ObservationEnvelope(step=s + 1, payload={"kind": "candidate_menu", "observations": m["observations"]}))
            sel = base.propose_question()["selected"]
            r = ev_base.call("act", candidate_idx=sel[0], action=sel[1])
            base.update_from_evidence({"x": m["observations"][sel[0]], "action": sel[1], "y": r["y"]})

        pre_pred = base.predict_before_observation({"observations": holdout_x})["predictions"]
        w_ckpt = tmp_path / "p18_weights_only.pt"
        f_ckpt = tmp_path / "p18_adapter_full.pt"
        base.save_checkpoint(w_ckpt, mode="weights_only")
        base.save_checkpoint(f_ckpt, mode="adapter_full")

        # Continue base for 2 more steps (reference continuation) and record menus/responses
        cont_steps = []
        for s in range(2, 4):
            m = ev_base.call("menu")
            base.observe(ObservationEnvelope(step=s + 1, payload={"kind": "candidate_menu", "observations": m["observations"]}))
            sel = base.propose_question()["selected"]
            r = ev_base.call("act", candidate_idx=sel[0], action=sel[1])
            cont_steps.append((m["observations"], sel, r["y"]))
            base.update_from_evidence({"x": m["observations"][sel[0]], "action": sel[1], "y": r["y"]})
        base_after_pred = base.predict_before_observation({"observations": holdout_x})["predictions"]

    # 1) Weights-only restore: immediate prediction matches, BUT post-restore training diverges (no optimizer state/history)
    w_restored = P18H004Adapter("VOI_COMBINED")
    w_restored.initialize(manifest, seed + 999)
    w_restored.load_checkpoint(w_ckpt, mode="weights_only")
    w_imm_pred = w_restored.predict_before_observation({"observations": holdout_x})["predictions"]
    assert np.array_equal(np.asarray(w_imm_pred["shared"]), np.asarray(pre_pred["shared"]))
    for m_obs, sel, y in cont_steps:
        w_restored.update_from_evidence({"x": m_obs[sel[0]], "action": sel[1], "y": y})
    w_after_pred = w_restored.predict_before_observation({"observations": holdout_x})["predictions"]
    assert not np.allclose(np.asarray(w_after_pred["shared"]), np.asarray(base_after_pred["shared"]), atol=1e-5)

    # 2) Adapter-full restore: BOTH immediate prediction AND 2-step continued learning match bit-exactly!
    f_restored = P18H004Adapter("VOI_COMBINED")
    f_restored.initialize(manifest, seed + 999)
    f_restored.load_checkpoint(f_ckpt, mode="adapter_full")
    f_imm_pred = f_restored.predict_before_observation({"observations": holdout_x})["predictions"]
    assert np.array_equal(np.asarray(f_imm_pred["shared"]), np.asarray(pre_pred["shared"]))
    for idx, (m_obs, expected_sel, y) in enumerate(cont_steps):
        f_restored.observe(ObservationEnvelope(step=idx + 3, payload={"kind": "candidate_menu", "observations": m_obs}))
        sel = f_restored.propose_question()["selected"]
        assert sel == expected_sel
        f_restored.update_from_evidence({"x": m_obs[sel[0]], "action": sel[1], "y": y})
    f_after_pred = f_restored.predict_before_observation({"observations": holdout_x})["predictions"]
    assert np.array_equal(np.asarray(f_after_pred["shared"]), np.asarray(base_after_pred["shared"]))
    assert np.array_equal(np.asarray(f_after_pred["independent"]), np.asarray(base_after_pred["independent"]))
    assert f_restored.export_knowledge_revision()["knowledge_state_sha256"] == base.export_knowledge_revision()["knowledge_state_sha256"]


@pytest.mark.parametrize("learner_kind,world_type", [
    ("v101_learner", "blind"),
    ("cross_axis_sparse", "cross_axis"),
])
def test_e_track_b_memory_preservation_partial_vs_full(tmp_path: Path, learner_kind: str, world_type: str):
    _, eps = _tb_generate_dev_episodes(880104 if world_type == "blind" else 880204, count=16, world_type=world_type)
    seed = 881004
    manifest = default_track_b_prior_manifest(learner_kind, "growth")

    base = TrackBV1010Adapter(learner_kind, "growth")
    base.initialize(manifest, seed)
    for i in range(8):
        base.observe(ObservationEnvelope(step=i, payload=eps[i]))

    test_ctx = {
        "mode": "rollout",
        "start_obs": eps[0]["start_obs"],
        "sequences": [[0, 1, 2], [3, 4, 1], [2, 0, 4]],
    }
    pre_pred = np.asarray(base.predict_before_observation(test_ctx)["predictions"], dtype=np.float32)

    snap_ckpt = tmp_path / f"tb_{learner_kind}_snap.pt"
    full_ckpt = tmp_path / f"tb_{learner_kind}_full.pt"
    base.save_checkpoint(snap_ckpt, mode="native_snapshot_only")
    base.save_checkpoint(full_ckpt, mode="adapter_full")

    # Continue base for 8 more episodes (triggers 2 grow() cycles)
    for i in range(8, 16):
        base.observe(ObservationEnvelope(step=i, payload=eps[i]))
    base_after_pred = np.asarray(base.predict_before_observation(test_ctx)["predictions"], dtype=np.float32)
    base_after_plan = base.choose_intervention({"start_obs": eps[0]["start_obs"], "horizon": 2, "axis": 1, "goal": 0.4})

    # 1) Native snapshot-only restore: lacks fit/hold/ep_base/discovered/optimizer/rng/cross_matrix -> continuation diverges!
    s_restored = TrackBV1010Adapter(learner_kind, "growth")
    s_restored.initialize(manifest, seed + 999)
    s_restored.load_checkpoint(snap_ckpt, mode="native_snapshot_only")
    assert len(s_restored.learner.fit) == 0  # confirms fit buffer NOT restored by native snapshot
    for i in range(8, 16):
        s_restored.observe(ObservationEnvelope(step=i, payload=eps[i]))
    s_after_pred = np.asarray(s_restored.predict_before_observation(test_ctx)["predictions"], dtype=np.float32)
    assert not np.array_equal(s_after_pred, base_after_pred)

    # 2) Adapter-full restore: BOTH immediate prediction AND 8-episode continuation match bit-exactly!
    f_restored = TrackBV1010Adapter(learner_kind, "growth")
    f_restored.initialize(manifest, seed + 999)
    f_restored.load_checkpoint(full_ckpt, mode="adapter_full")
    f_imm_pred = np.asarray(f_restored.predict_before_observation(test_ctx)["predictions"], dtype=np.float32)
    assert np.array_equal(f_imm_pred, pre_pred)
    for i in range(8, 16):
        f_restored.observe(ObservationEnvelope(step=i, payload=eps[i]))
    f_after_pred = np.asarray(f_restored.predict_before_observation(test_ctx)["predictions"], dtype=np.float32)
    f_after_plan = f_restored.choose_intervention({"start_obs": eps[0]["start_obs"], "horizon": 2, "axis": 1, "goal": 0.4})
    assert np.array_equal(f_after_pred, base_after_pred)
    assert f_after_plan["chosen_action"] == base_after_plan["chosen_action"]
    assert f_restored.export_knowledge_revision()["knowledge_state_sha256"] == base.export_knowledge_revision()["knowledge_state_sha256"]


# ==============================================================================
# TEST F — Information Leakage & Separate-Process Isolation Audit
# ==============================================================================
def test_f_ast_and_process_information_isolation():
    # 1. Static AST audit: neither adapter nor learner vendor modules import any evaluator-only module
    files_to_audit = [
        PKG_ROOT / "p18_adapter.py",
        PKG_ROOT / "track_b_adapter.py",
        *sorted((VENDOR_ROOT / "p18_h004").rglob("*.py")),
        *sorted((VENDOR_ROOT / "track_b_v1010").rglob("*.py")),
    ]
    for fp in files_to_audit:
        tree = ast.parse(fp.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in EVALUATOR_ONLY_MODULES, f"{fp} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module not in EVALUATOR_ONLY_MODULES, f"{fp} from-imports {node.module}"

    # 2. Separate-process runtime audit + active forbidden import probing
    for role, probes in (
        ("p18_learner", ["p18_open_concept_h004.world", "p18_open_concept_h004.evaluator", "wdg01a.generator"]),
        ("track_b_learner", ["track_b_v101.worlds", "track_b_v101.generalized_driver_world", "tools.v1010_world", "wdg01a.evaluator_worker"]),
    ):
        with launch_role_worker(role) as worker:
            audit = worker.call("audit_isolation")
            assert audit["isolated"] is True
            assert audit["loaded_evaluator_modules"] == []
            assert audit["importable_evaluator_modules"] == []
            for mod in probes:
                with pytest.raises(RuntimeError, match="InformationLeakageError|Blocked forbidden"):
                    worker.call("probe_forbidden_import", module=mod)


# ==============================================================================
# TEST G — Cost Accounting & Instrumentation Overhead Separation
# ==============================================================================
def test_g_cost_accounting_and_overhead_separation():
    cfg = _p18_dev_config()
    with launch_role_worker("p18_evaluator") as ev:
        opened = ev.call("open", seed=770105, family="C", variant="native", config=cfg)
        p18 = P18H004Adapter("VOI_COMBINED")
        p18.initialize(default_p18_prior_manifest("VOI_COMBINED"), 771005)
        p18.observe(ObservationEnvelope(step=0, payload={"kind": "initial_calibration", "rows": opened["initial_rows"]}))
        menu0 = ev.call("menu")["observations"]
        p18.observe(ObservationEnvelope(step=1, payload={"kind": "candidate_menu", "observations": menu0}))
        sel = p18.propose_question()["selected"]
        resp = ev.call("act", candidate_idx=sel[0], action=sel[1])
        p18.update_from_evidence({"x": menu0[sel[0]], "action": sel[1], "y": resp["y"]})
    p18_rec = p18.resource_receipt()
    assert p18_rec["core_cpu_seconds"] > 0.0
    assert p18_rec["instrumentation_overhead_cpu_seconds"] >= 0.0
    assert p18_rec["peak_rss_bytes"] > 0
    assert p18_rec["native_core_cost"]["parameters"] == 247
    assert p18_rec["counts"]["queries"] == 1

    _, eps = _tb_generate_dev_episodes(880105, count=8, world_type="blind")
    tb = TrackBV1010Adapter("v101_learner", "growth")
    tb.initialize(default_track_b_prior_manifest("v101_learner", "growth"), 881005)
    for i, e in enumerate(eps):
        tb.observe(ObservationEnvelope(step=i, payload=e))
    tb_rec = tb.resource_receipt()
    assert tb_rec["core_cpu_seconds"] > 0.0
    assert tb_rec["peak_rss_bytes"] > 0
    assert tb_rec["native_core_budget"]["replay_rows"] > 0


# ==============================================================================
# TEST H — Fail-Closed Failure Modes & Shared-World Incompatibility
# ==============================================================================
def test_h_failures_and_incompatibility(tmp_path: Path):
    # 1. Information leakage injection fails closed
    with pytest.raises(InformationLeakageError):
        ObservationEnvelope(step=0, payload={"kind": "candidate_menu", "observations": [[0.1, 0.2, 0.3]], "world_truth": {"k": 2.0}})
    with pytest.raises(InformationLeakageError):
        ObservationEnvelope(step=0, payload={"identity": "e/0", "start_obs": [0.0] * 6, "actions": [0], "outcomes": [[0.0] * 6], "true_relations": {}})

    # 2. Corrupted checkpoint fails closed
    p18 = P18H004Adapter("VOI_COMBINED")
    p18.initialize(default_p18_prior_manifest("VOI_COMBINED"), 771006)
    ckpt_path = tmp_path / "tampered.pt"
    p18.save_checkpoint(ckpt_path, mode="adapter_full")
    env = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    env["sha256"] = "0" * 64
    torch.save(env, ckpt_path)
    with pytest.raises(CheckpointIntegrityError, match="SHA-256 mismatch"):
        p18.load_checkpoint(ckpt_path, mode="adapter_full")

    # 3. Shared-world incompatibility between P18, Track B, and WDG-01a
    c_p18_wdg = evaluate_shared_world_compatibility(WDG01A_WORLD_SCHEMA, P18_NATIVE_WORLD_SCHEMA, transform_name="wdg01a_to_p18")
    assert c_p18_wdg.status == INCOMPATIBLE
    with pytest.raises(TransformIncompatibilityError):
        c_p18_wdg.require_compatible()

    c_tb_wdg = evaluate_shared_world_compatibility(WDG01A_WORLD_SCHEMA, TRACK_B_NATIVE_WORLD_SCHEMA, transform_name="wdg01a_to_track_b")
    assert c_tb_wdg.status == INCOMPATIBLE

    c_p18_tb = evaluate_shared_world_compatibility(P18_NATIVE_WORLD_SCHEMA, TRACK_B_NATIVE_WORLD_SCHEMA, transform_name="p18_to_track_b")
    assert c_p18_tb.status == INCOMPATIBLE

    # Leaky transform rejected even if shapes match!
    c_leaky = evaluate_shared_world_compatibility(
        P18_NATIVE_WORLD_SCHEMA,
        P18_NATIVE_WORLD_SCHEMA,
        transform_name="p18_leaky_transform",
        leaks_hidden_truth=True,
    )
    assert c_leaky.status == INCOMPATIBLE

    # Valid native invertible transform passes
    c_native_rot = evaluate_shared_world_compatibility(
        P18_NATIVE_WORLD_SCHEMA,
        P18_NATIVE_WORLD_SCHEMA,
        transform_name="p18_native_orthogonal_rotation_swap",
        invertible_sensor_bijection=True,
        invertible_action_bijection=True,
    )
    assert c_native_rot.status == "COMPATIBLE"

    # 4. Tampered HMAC receipt & wrong-world receipt fail closed
    key = secrets.token_bytes(32)
    reg = SealedEvaluationRegistry(tmp_path / "fail_closed.sqlite", key)
    sealed = reg.lock_prediction({
        "core_track": "TRACK_B_V0_10_10",
        "core_source_sha256": "1" * 64,
        "world_seal": "2" * 64,
        "evaluator_sha256": "3" * 64,
        "observed_history_sha256": "4" * 64,
        "knowledge_revision": 1,
        "knowledge_state_sha256": "5" * 64,
        "predictions": {"holdout_terminals": {"h00": [0.0] * 6}},
        "evaluation_level": LEVEL_1_NATIVE,
        "origin_summary": {"predictions": ORIGIN_CORE},
    })
    req = reg.begin_evaluation(sealed["lock_sha256"])
    good_body = {
        "lock_sha256": req["lock_sha256"],
        "attempt": req["attempt"],
        "world_seal": req["world_seal"],
        "evaluator_sha256": req["evaluator_sha256"],
        "evaluated_at": utc_now_iso(),
        "holdout_mse": 0.05,
    }
    bad_mac = sign_evaluator_receipt(good_body, key)
    bad_mac["result"]["holdout_mse"] = 0.0001  # tampered after signing!
    with pytest.raises(ValueError, match="receipt authentication failed"):
        reg.accept_receipt(req, bad_mac)

    wrong_world_body = {**good_body, "world_seal": "f" * 64}
    wrong_world_receipt = sign_evaluator_receipt(wrong_world_body, key)
    with pytest.raises(ValueError, match="world_seal mismatch"):
        reg.accept_receipt(req, wrong_world_receipt)
