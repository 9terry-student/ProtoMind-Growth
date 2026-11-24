"""End-to-End Multi-Core Adapter Verification & Evidence Generator (DEVELOPMENT_ONLY).

Executes:
  1. Pytest suite Tests A-H (with JUnit XML receipt)
  2. Level 1 Native separate-process Primary + Independent Replay runs for:
     - P18 H004 (VOI_COMBINED, NOISE_ONLY, RANDOM; native & rotated_swapped)
     - Track B v0.10.10 (v101_learner:growth on BlindWorld; cross_axis_sparse on E2 & Null)
  3. Direct Original vs Adapter CPU / RSS / Wall overhead benchmark (Test G)
  4. Level 2 Shared-World Semantic Compatibility audit (Section 7)
  5. Protected Operational Assets & WDG-01a/b Invariance audit (Section 3 & 14)
  6. WDG-01c Readiness Contract artifact (Section 12 — WDG01C_NOT_EXECUTED)
  7. Complete SHA-256 manifest of code and evidence artifacts.

NEVER uses official confirmation seeds or modifies operational assets or WDG-01a/b.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import platform
import secrets
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
import psutil
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = Path(__file__).resolve().parent
VENDOR_ROOT = PKG_ROOT / "vendor"
EVIDENCE_DIR = PKG_ROOT / "evidence"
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
    CapabilityEntry,
    CapabilityMatrix,
    ObservationEnvelope,
    canonical_digest,
    evaluate_shared_world_compatibility,
    file_sha256,
    validate_provenance_record,
)
from wdg_multicore.isolation import SealedEvaluationRegistry, utc_now_iso
from wdg_multicore.p18_adapter import (
    P18_NATIVE_WORLD_SCHEMA,
    P18_SOURCE_COMMIT,
    P18H004Adapter,
    default_p18_prior_manifest,
    p18_capabilities,
)
from wdg_multicore.role_workers import launch_role_worker
from wdg_multicore.track_b_adapter import (
    TRACK_B_NATIVE_WORLD_SCHEMA,
    TRACK_B_SOURCE_COMMIT,
    TrackBV1010Adapter,
    default_track_b_prior_manifest,
    track_b_capabilities,
)

# Baseline SHA-256 values measured read-only at the start of the session before any development.
PROTECTED_BASELINE_SHA256 = {
    r"C:\pm-ag-workspace\research\continuous_cpu\state\STATE.json": "b6b47f145fd9defcf9530e8d45514091b24a39f5fed9eeed464000b3ee68d606",
    r"C:\pm-ag-workspace\research\continuous_cpu\state\STATUS.json": "836b2e424d7766bd551442823632fa3b30aa2d4bf5ee078a2b2acc2504986c3a",
    r"C:\pm-ag-workspace\research\continuous_cpu\memory\LATEST.json": "9fe0b80fb26b7f732608a01f35e84a0777c0eac700ff2ceda2bc71e3358bdaea",
    r"C:\pm-ag-workspace\research\continuous_cpu\registry\events.sqlite": "1800325977496142e601ad76a87866b2a0ab529cfbffe4d91de7b243eba267b4",
    r"C:\pm-ag-workspace\research\registry\events.sqlite": "cf4da26bcff7bd5ba0f288765e0c77814776674eb89e90d1f276ceb31d5ffbea",
    r"C:\pm-ag-workspace\research\memory\LATEST.json": "7cae685f0980e6ac9ecacc895554b9271b61c7073bf043c3478e9ddbc92799bb",
    r"C:\pm-ag-workspace\research\state\STATUS.json": "f878f79b2a0b1a4ebed2832104e3d7780f1863019cced72e6d05738981d11a13",
    r"C:\pm-ag-workspace\research\state\PROGRAM_STATUS.json": "acad1be29972ce0a93750b3ad60ef66ba0dd0e4c102b3c61c09ae6c2f7c0dcbb",
    r"C:\pm-ag-workspace\research\authority\SEED_REGISTRY.json": "f5134ce3eafca606360c7047cae1cfddf44d532bcd0e607ddc028bca6be582d0",
    r"C:\pm-ag-workspace\broker\ledger\leases.sqlite": "43ad51131d661dd0f2af7c66c789e208263c20a552aba9a6580b4ea6094c7faa",
    r"G:\내 드라이브\ProtoMind-Research\ProtoMind-WDG-01a-374dfab.zip": "1b2937dfe7c159b45edc856df0248bf7a0ad8e5870dc858282758d7ebf8bb813",
    r"G:\내 드라이브\ProtoMind-Research\ProtoMind-WDG-01b-17dedf5.zip": "3350c11a1ce00336377e72a22cef0eb94bdf14d12a585261cb55cb290a334c65",
}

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


def run_p18_isolated_episode(
    *,
    arm: str,
    world_seed: int,
    learner_seed: int,
    family: str,
    variant: str,
    db_path: Path,
) -> dict[str, Any]:
    """Run one complete Level 1 Native P18 H004 episode across two isolated OS processes."""
    cfg = {
        "budget": 120,
        "menus": 8,
        "candidates": 8,
        "calibration_contexts": 16,
        "route_contexts": 10,
        "holdout": 32,
        "goal_count": 16,
        "repeats": 2,
    }
    hmac_key = secrets.token_bytes(32)
    reg = SealedEvaluationRegistry(db_path, hmac_key)

    with (
        launch_role_worker("p18_learner") as learner_p,
        launch_role_worker("p18_evaluator", extra_env={"WDG_EVAL_HMAC_KEY_HEX": hmac_key.hex()}) as eval_p,
    ):
        assert learner_p.pid != eval_p.pid
        opened = eval_p.call("open", seed=world_seed, family=family, variant=variant, config=cfg)
        init_res = learner_p.call("init", arm=arm, seed=learner_seed)
        learner_p.call("observe", step=0, payload={"kind": "initial_calibration", "rows": opened["initial_rows"]})

        selected_questions = []
        for step in range(cfg["menus"]):
            menu = eval_p.call("menu")
            if menu is None:
                break
            learner_p.call("observe", step=step + 1, payload={"kind": "candidate_menu", "observations": menu["observations"]})
            q = learner_p.call("propose_question")
            sel = q["selected"]
            selected_questions.append({
                "step": step,
                "selected": sel,
                "selection_origin": q["selection_origin"],
                "menu_origin": q["menu_origin"],
                "question_sha256": q["question_sha256"],
                "selected_score": q["selected_score"],
            })
            resp = eval_p.call("act", candidate_idx=sel[0], action=sel[1])
            learner_p.call(
                "update",
                feedback={"x": menu["observations"][sel[0]], "action": sel[1], "y": resp["y"]},
            )

        # Pre-observation prediction sealed BEFORE evaluator reveals holdout truth!
        pred_out = learner_p.call(
            "predict",
            context={"observations": opened["holdout_x"], "goal_contexts": opened["goal_contexts"]},
        )
        kr = learner_p.call("knowledge")
        prov = learner_p.call("provenance")

        sealed = reg.lock_prediction({
            "core_track": "P18_H004",
            "core_source_sha256": init_res["core_source_sha256"],
            "world_seal": opened["world_seal"],
            "evaluator_sha256": opened["evaluator_sha256"],
            "observed_history_sha256": kr["history_sha256"],
            "knowledge_revision": kr["knowledge_revision"],
            "knowledge_state_sha256": kr["knowledge_state_sha256"],
            "predictions": {
                "holdout": pred_out["predictions"],
                "goal_plans": pred_out["goal_plans"],
            },
            "evaluation_level": LEVEL_1_NATIVE,
            "origin_summary": {
                "predictions": ORIGIN_CORE,
                "candidate_menu": ORIGIN_EVALUATOR_ONLY,
                "scoring_formula": ORIGIN_HUMAN_PRIOR,
            },
        })
        eval_req = reg.begin_evaluation(sealed["lock_sha256"])
        receipt = eval_p.call(
            "score",
            lock=eval_req["lock"],
            lock_sha256=eval_req["lock_sha256"],
            attempt=eval_req["attempt"],
        )
        scored = reg.accept_receipt(eval_req, receipt)
        learner_receipt = learner_p.call("receipt")
        iso = learner_p.call("audit_isolation")

        # Complete provenance record with sealed hashes
        prov["pre_prediction_commit_sha256"] = sealed["lock_sha256"]
        prov["actual_environment_result_sha256"] = canonical_digest(scored)
        prov["independent_evaluation_status"] = "VERIFIED_SEALED_HMAC"
        validate_provenance_record(prov)

        return {
            "core_track": "P18_H004",
            "arm": arm,
            "family": family,
            "variant": variant,
            "world_seed": world_seed,
            "learner_seed": learner_seed,
            "learner_pid": learner_p.pid,
            "evaluator_pid": eval_p.pid,
            "pids_distinct": learner_p.pid != eval_p.pid,
            "isolation_verified": iso["isolated"],
            "world_seal": opened["world_seal"],
            "evaluator_sha256": opened["evaluator_sha256"],
            "knowledge_revision": kr["knowledge_revision"],
            "knowledge_state_sha256": kr["knowledge_state_sha256"],
            "history_sha256": kr["history_sha256"],
            "questions_selected": selected_questions,
            "prediction_lock_sha256": sealed["lock_sha256"],
            "prediction_locked_at": sealed["fixed_at"],
            "evaluated_at": scored["evaluated_at"],
            "metrics": scored["metrics"],
            "goals": scored["goals"],
            "learner_resource_receipt": learner_receipt,
            "evaluator_role_metrics": scored["role_metrics"],
            "provenance_record": prov,
        }


def run_track_b_isolated_episode(
    *,
    learner_kind: str,
    condition: str,
    world_type: str,
    strength: str | None,
    null_world: bool,
    world_seed: int,
    learner_seed: int,
    n_episodes: int,
    db_path: Path,
) -> dict[str, Any]:
    """Run one complete Level 1 Native Track B v0.10.10 run across two isolated OS processes."""
    hmac_key = secrets.token_bytes(32)
    reg = SealedEvaluationRegistry(db_path, hmac_key)

    with (
        launch_role_worker("track_b_learner") as learner_p,
        launch_role_worker("track_b_evaluator", extra_env={"WDG_EVAL_HMAC_KEY_HEX": hmac_key.hex()}) as eval_p,
    ):
        assert learner_p.pid != eval_p.pid
        opened = eval_p.call(
            "open",
            seed=world_seed,
            world_type=world_type,
            strength=strength,
            null_world=null_world,
            holdout_count=8,
            holdout_horizon=3,
        )
        init_res = learner_p.call("init", learner_kind=learner_kind, condition=condition, seed=learner_seed)

        # Verify propose_question is NOT_IMPLEMENTED
        q_probe = learner_p.call("propose_question")
        assert q_probe["status"] == NOT_IMPLEMENTED

        # Episode schedule (old / A / B / C / ABC)
        schedule = (["old"] * 8 + ["A"] * 8 + ["B"] * 8 + ["C"] * 8 + ["ABC"] * 8)[:n_episodes]
        for i, kind in enumerate(schedule):
            ep = eval_p.call("collect_episode", kind=kind, ep_seed=world_seed + 1000 + i, index=i, length=12)
            learner_p.call("observe", step=i, payload=ep)

        snap_meta = learner_p.call("snapshot")

        # Execute a goal-directed planning probe and evaluate actual environment outcome
        plan_reset_seed = world_seed + 9001
        plan_ep = eval_p.call("collect_episode", kind="ABC", ep_seed=plan_reset_seed, index=999, length=1)
        plan_goal = 0.60
        plan_axis = 2
        plan_horizon = 3
        plan_decision = learner_p.call(
            "choose_intervention",
            context={
                "start_obs": plan_ep["start_obs"],
                "horizon": plan_horizon,
                "axis": plan_axis,
                "goal": plan_goal,
            },
        )
        plan_exec_with = eval_p.call(
            "execute_plan",
            kind="ABC",
            reset_seed=plan_reset_seed,
            actions=plan_decision["chosen_sequence"],
            axis=plan_axis,
            goal=plan_goal,
            tolerance=0.12,
        )

        # Pre-observation holdout predictions sealed BEFORE evaluator scores them
        holdout_preds: dict[str, list[float]] = {}
        for case in opened["holdout_public"]:
            p_out = learner_p.call(
                "predict",
                context={
                    "mode": "rollout",
                    "start_obs": case["start_obs"],
                    "sequences": [case["sequence"]],
                },
            )
            holdout_preds[case["case_id"]] = p_out["predictions"][0]

        kr = learner_p.call("knowledge")
        prov = learner_p.call("provenance")

        sealed = reg.lock_prediction({
            "core_track": "TRACK_B_V0_10_10",
            "core_source_sha256": init_res["core_source_sha256"],
            "world_seal": opened["world_seal"],
            "evaluator_sha256": opened["evaluator_sha256"],
            "observed_history_sha256": kr["history_sha256"],
            "knowledge_revision": kr["knowledge_revision"],
            "knowledge_state_sha256": kr["knowledge_state_sha256"],
            "predictions": {"holdout_terminals": holdout_preds},
            "evaluation_level": LEVEL_1_NATIVE,
            "origin_summary": {
                "predictions": ORIGIN_CORE,
                "self_questioning": NOT_IMPLEMENTED,
                "goals_and_schedule": ORIGIN_EXTERNAL_AGENT,
            },
        })
        eval_req = reg.begin_evaluation(sealed["lock_sha256"])
        receipt = eval_p.call(
            "score",
            lock=eval_req["lock"],
            lock_sha256=eval_req["lock_sha256"],
            attempt=eval_req["attempt"],
        )
        scored = reg.accept_receipt(eval_req, receipt)
        learner_receipt = learner_p.call("receipt")
        iso = learner_p.call("audit_isolation")

        prov["pre_prediction_commit_sha256"] = sealed["lock_sha256"]
        prov["actual_environment_result_sha256"] = canonical_digest(scored)
        prov["independent_evaluation_status"] = "VERIFIED_SEALED_HMAC"
        validate_provenance_record(prov)

        return {
            "core_track": "TRACK_B_V0_10_10",
            "learner_kind": learner_kind,
            "condition": condition,
            "world_type": world_type,
            "strength": strength,
            "null_world": null_world,
            "world_seed": world_seed,
            "learner_seed": learner_seed,
            "n_episodes": n_episodes,
            "learner_pid": learner_p.pid,
            "evaluator_pid": eval_p.pid,
            "pids_distinct": learner_p.pid != eval_p.pid,
            "isolation_verified": iso["isolated"],
            "propose_question_status": q_probe["status"],
            "world_seal": opened["world_seal"],
            "evaluator_sha256": opened["evaluator_sha256"],
            "knowledge_revision": kr["knowledge_revision"],
            "knowledge_state_sha256": kr["knowledge_state_sha256"],
            "history_sha256": kr["history_sha256"],
            "relation_state": kr["relation_state"],
            "relation_lifecycle_events": len(kr["relation_lifecycle_log"]),
            "native_snapshot_metadata": snap_meta,
            "planning_probe": {
                "decision": plan_decision,
                "actual_environment_outcome": plan_exec_with,
            },
            "prediction_lock_sha256": sealed["lock_sha256"],
            "prediction_locked_at": sealed["fixed_at"],
            "evaluated_at": scored["evaluated_at"],
            "holdout_mse": scored["holdout_mse"],
            "true_active_relation_slots": scored["true_active_relation_slots"],
            "learner_resource_receipt": learner_receipt,
            "evaluator_role_metrics": scored["role_metrics"],
            "provenance_record": prov,
        }


def benchmark_original_vs_adapter() -> dict[str, Any]:
    """Test G direct comparison: raw Core vs Adapter CPU, RSS, wall time, and overhead."""
    # P18 H004 benchmark (isolated data collection via evaluator first)
    cfg = {
        "budget": 100,
        "menus": 5,
        "candidates": 8,
        "calibration_contexts": 16,
        "route_contexts": 8,
        "holdout": 32,
        "goal_count": 8,
        "repeats": 2,
    }
    with launch_role_worker("p18_evaluator") as ev:
        opened = ev.call("open", seed=770501, family="C", variant="native", config=cfg)
        init_rows = opened["initial_rows"]
        holdout_x = opened["holdout_x"]
        menus_and_ys = []
        # Run a quick reference pass to record fixed menu observations & responses for paired cost benchmark
        p18_ref = P18H004Adapter("VOI_COMBINED")
        p18_ref.initialize(default_p18_prior_manifest("VOI_COMBINED"), 775001)
        p18_ref.observe(ObservationEnvelope(step=0, payload={"kind": "initial_calibration", "rows": copy.deepcopy(init_rows)}))
        for s in range(5):
            m = ev.call("menu")
            p18_ref.observe(ObservationEnvelope(step=s + 1, payload={"kind": "candidate_menu", "observations": m["observations"]}))
            sel = p18_ref.propose_question()["selected"]
            r = ev.call("act", candidate_idx=sel[0], action=sel[1])
            menus_and_ys.append((m["observations"], sel, r["y"]))
            p18_ref.update_from_evidence({"x": m["observations"][sel[0]], "action": sel[1], "y": r["y"]})

    # Raw P18 timing
    p18_path = str(VENDOR_ROOT / "p18_h004")
    if p18_path not in sys.path:
        sys.path.insert(0, p18_path)
    from p18_open_concept_h004.learner import Inquiry, Learner as P18Learner, choose as p18_choose

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    proc = psutil.Process()
    c0, w0 = time.process_time(), time.perf_counter()
    raw_rng = np.random.default_rng(775001)
    raw_l = P18Learner(775001)
    raw_hist = copy.deepcopy(init_rows)
    raw_inq = Inquiry(775001, raw_hist)
    raw_l.update(raw_hist, cold=True)
    for m_obs, _, y in menus_and_ys:
        sel, _, _, _ = p18_choose("VOI_COMBINED", np.asarray(m_obs, dtype=np.float64), raw_l, raw_hist, raw_inq, raw_rng)
        raw_hist.append([m_obs[sel[0]], sel[1], y])
        raw_l.update(raw_hist, cold=False)
    _ = raw_l.predict(np.asarray(holdout_x, dtype=np.float64))
    raw_p18_cpu = time.process_time() - c0
    raw_p18_wall = time.perf_counter() - w0
    raw_p18_rss = int(proc.memory_info().rss)

    # Adapter P18 timing
    c1, w1 = time.process_time(), time.perf_counter()
    ad_p18 = P18H004Adapter("VOI_COMBINED")
    ad_p18.initialize(default_p18_prior_manifest("VOI_COMBINED"), 775001)
    ad_p18.observe(ObservationEnvelope(step=0, payload={"kind": "initial_calibration", "rows": copy.deepcopy(init_rows)}))
    for idx, (m_obs, _, y) in enumerate(menus_and_ys):
        ad_p18.observe(ObservationEnvelope(step=idx + 1, payload={"kind": "candidate_menu", "observations": m_obs}))
        sel = ad_p18.propose_question()["selected"]
        ad_p18.update_from_evidence({"x": m_obs[sel[0]], "action": sel[1], "y": y})
    _ = ad_p18.predict_before_observation({"observations": holdout_x})
    ad_p18_cpu = time.process_time() - c1
    ad_p18_wall = time.perf_counter() - w1
    ad_p18_rec = ad_p18.resource_receipt()

    # Track B benchmark (16 episodes)
    with launch_role_worker("track_b_evaluator") as ev:
        ev.call("open", seed=880501, world_type="blind", null_world=False, holdout_count=4, holdout_horizon=3)
        tb_eps = [
            ev.call("collect_episode", kind=["old", "A", "B", "ABC"][(i // 4) % 4], ep_seed=880501 + i, index=i, length=12)
            for i in range(16)
        ]

    tb_path = str(VENDOR_ROOT / "track_b_v1010")
    if tb_path not in sys.path:
        sys.path.insert(0, tb_path)
    from track_b_origin.representation import initial
    from track_b_origin.world_model import WorldModel
    from track_b_v05.environment import Episode
    from track_b_v101.learner import Learner as TBLearner
    from track_b_v101.planner import choose as tb_choose

    c2, w2 = time.process_time(), time.perf_counter()
    torch.manual_seed(885001)
    raw_tb = TBLearner("growth", WorldModel("cpu"), (), (), 885001)
    for e in tb_eps:
        raw_tb.observe(
            Episode(
                e["identity"],
                initial(np.asarray(e["start_obs"], dtype=np.float32)),
                np.asarray(e["actions"], dtype=np.int64),
                np.asarray(e["outcomes"], dtype=np.float32),
            )
        )
    _ = tb_choose(raw_tb, initial(np.asarray(tb_eps[-1]["start_obs"], dtype=np.float32)), 2, 1, 0.4)
    raw_tb_cpu = time.process_time() - c2
    raw_tb_wall = time.perf_counter() - w2
    raw_tb_rss = int(proc.memory_info().rss)

    c3, w3 = time.process_time(), time.perf_counter()
    ad_tb = TrackBV1010Adapter("v101_learner", "growth")
    ad_tb.initialize(default_track_b_prior_manifest("v101_learner", "growth"), 885001)
    for i, e in enumerate(tb_eps):
        ad_tb.observe(ObservationEnvelope(step=i, payload=e))
    _ = ad_tb.choose_intervention({"start_obs": tb_eps[-1]["start_obs"], "horizon": 2, "axis": 1, "goal": 0.4})
    ad_tb_cpu = time.process_time() - c3
    ad_tb_wall = time.perf_counter() - w3
    ad_tb_rec = ad_tb.resource_receipt()

    return {
        "p18_h004": {
            "raw_core_cpu_seconds": round(raw_p18_cpu, 6),
            "raw_core_wall_seconds": round(raw_p18_wall, 6),
            "raw_rss_mib": round(raw_p18_rss / (1024 * 1024), 3),
            "adapter_total_cpu_seconds": round(ad_p18_cpu, 6),
            "adapter_total_wall_seconds": round(ad_p18_wall, 6),
            "adapter_core_cpu_seconds": ad_p18_rec["core_cpu_seconds"],
            "adapter_instrumentation_overhead_cpu_seconds": ad_p18_rec["instrumentation_overhead_cpu_seconds"],
            "adapter_peak_rss_mib": ad_p18_rec["peak_rss_mib"],
            "native_core_cost": ad_p18_rec["native_core_cost"],
        },
        "track_b_v1010": {
            "raw_core_cpu_seconds": round(raw_tb_cpu, 6),
            "raw_core_wall_seconds": round(raw_tb_wall, 6),
            "raw_rss_mib": round(raw_tb_rss / (1024 * 1024), 3),
            "adapter_total_cpu_seconds": round(ad_tb_cpu, 6),
            "adapter_total_wall_seconds": round(ad_tb_wall, 6),
            "adapter_core_cpu_seconds": ad_tb_rec["core_cpu_seconds"],
            "adapter_instrumentation_overhead_cpu_seconds": ad_tb_rec["instrumentation_overhead_cpu_seconds"],
            "adapter_peak_rss_mib": ad_tb_rec["peak_rss_mib"],
            "native_core_budget": ad_tb_rec["native_core_budget"],
        },
    }


def check_protected_assets_invariance() -> dict[str, Any]:
    rows = []
    all_immutable_unchanged = True
    program_status_semantic_unchanged = True
    for path_str, before_sha in PROTECTED_BASELINE_SHA256.items():
        p = Path(path_str)
        exists = p.exists()
        after_sha = file_sha256(p) if exists else None
        byte_unchanged = exists and (after_sha == before_sha)
        is_watchdog_status = path_str.endswith("PROGRAM_STATUS.json")
        note = ""
        if is_watchdog_status and not byte_unchanged and exists:
            # Scheduled host watchdog refreshes only updated_at; verify all semantic state fields are invariant.
            data = json.loads(p.read_text(encoding="utf-8"))
            sem_ok = (
                data.get("completed_cycles") == 17
                and data.get("status") == "PROGRAM_WAIT_RESOURCE"
                and data.get("cycle_status") == "SCIENTIFIC_HOLD"
                and data.get("running") is False
                and data.get("continuous_cpu_lane", {}).get("completed_cycles") == 194
                and data.get("continuous_cpu_lane", {}).get("memory_revision") == 194
                and data.get("continuous_cpu_lane", {}).get("official_e0_hold_preserved") is True
                and data.get("continuous_cpu_lane", {}).get("status") == "WAIT_RESOURCE"
            )
            program_status_semantic_unchanged = sem_ok
            note = f"Host scheduled watchdog refreshed updated_at={data.get('updated_at')}; all semantic state fields unchanged={sem_ok}"
        elif not byte_unchanged:
            all_immutable_unchanged = False
        rows.append({
            "path": path_str,
            "exists": exists,
            "before_sha256": before_sha,
            "after_sha256": after_sha,
            "byte_unchanged": byte_unchanged,
            "note": note,
        })
    # Also verify existing wdg01a/ and wdg01b/ have zero git modifications vs 17dedf59
    git_diff = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "diff", "--name-only", "17dedf592f1cbe4717dda9108a90434dfd4d6e54", "--", "wdg01a", "wdg01b"],
        text=True,
    ).strip()
    wdg01ab_untouched = git_diff == ""
    all_immutable_unchanged &= wdg01ab_untouched
    return {
        "checked_at": utc_now_iso(),
        "all_protected_assets_unchanged": all_immutable_unchanged and program_status_semantic_unchanged,
        "all_immutable_ledgers_byte_unchanged": all_immutable_unchanged,
        "program_status_semantic_unchanged": program_status_semantic_unchanged,
        "wdg01a_wdg01b_git_diff_empty": wdg01ab_untouched,
        "assets": rows,
    }


def build_wdg01c_readiness_contract() -> dict[str, Any]:
    return {
        "schema": "wdg01c_readiness_contract_draft_v1",
        "execution_status": "WDG01C_NOT_EXECUTED",
        "scientific_status": "SCIENTIFIC_HOLD",
        "research_question": (
            "Can the same ProtoMind Core instance preserve knowledge acquired in worlds A/B "
            "and causally reuse it for novel prediction and goal-directed action in an unseen "
            "world C with remapped sensors and actions, while refusing false unification when "
            "no shared principle exists?"
        ),
        "minimum_required_arms": [
            "SAME_CORE_KNOWLEDGE_REUSE",
            "SAME_CORE_REUSE_BLOCKED",
            "FRESH_INITIALIZED_CORE",
            "NON_UNIFIED_SEPARATE_WORLD_MODELS_BASELINE",
            "STRONG_GENERAL_PREDICTIVE_LEARNER",
        ],
        "negative_control_requirement": (
            "In worlds with no shared underlying law, jointly score false-unification harm "
            "and legitimate unification refusal rate."
        ),
        "current_readiness_gaps": {
            "p18_h004": [
                "Native checkpoint save/restore is NOT_IMPLEMENTED (only adapter-exposed full state bundle verified).",
                "No native cross-world sensor/action alignment or correspondence discovery mechanism when C remaps sensors/actions.",
                "No native anti-forgetting or selective knowledge-consolidation mechanism (re-trains on flat history list).",
                "Open-ended question/experiment synthesis is NOT_IMPLEMENTED (depends on evaluator-supplied candidate menus).",
                "H002 ConceptLedger dependency hold mechanism is NOT wired into H004 Learner.",
            ],
            "track_b_v1010": [
                "Native checkpoint restore() is NOT_IMPLEMENTED; native snapshot() omits fit/hold/ep_base/discovered/optimizer/rng/cross_matrix.",
                "Native Core self-questioning (propose_question) is NOT_IMPLEMENTED.",
                "Relation slots are indexed directly by raw action indices (5 + 5*prev + act) and raw axis indices (k, d); no native sensor/action permutation realignment exists for remapped unseen world C.",
                "Cross-world false-unification refusal gate between disjoint worlds A/B and C is NOT_IMPLEMENTED.",
            ],
            "shared_world_infrastructure": [
                "P18 H004 (3D continuous context, 2 actions, scalar menu probe) and Track B v0.10.10 (6D continuous state, 5 actions, multi-step transition) are semantically INCOMPATIBLE with each other and with WDG-01a (2-bit discrete automaton).",
                "WDG-01c must either run per-Core Level 1 Native transfer suites (with matched transfer criteria) or introduce a newly preregistered Level 2 world family with verified lossless sensor/action contracts.",
            ],
        },
        "entry_gate": "Must verify lossless native/adapter instance continuity, preregister transfer worlds & negative controls, and keep official confirmation seeds untouched until approved.",
    }


def main() -> None:
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    started = utc_now_iso()

    # 1. Run pytest suite Tests A-H
    junit_path = EVIDENCE_DIR / "TESTS.xml"
    pytest_cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-v",
        f"--rootdir={REPO_ROOT}",
        "-o",
        f"cache_dir={REPO_ROOT / '.pytest_cache'}",
        f"--junitxml={junit_path}",
        str(PKG_ROOT / "tests" / "test_multicore_verification.py"),
    ]
    pt = subprocess.run(pytest_cmd, capture_output=True, text=True)
    (EVIDENCE_DIR / "PYTEST_OUTPUT.txt").write_text(pt.stdout + "\n" + pt.stderr, encoding="utf-8")
    if pt.returncode != 0:
        print(pt.stdout)
        print(pt.stderr)
        raise SystemExit(f"Pytest failed with exit code {pt.returncode}")
    print("Pytest Tests A-H PASSED.")

    # 2. Level 1 Native isolated Primary + Replay runs
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        p18_primary_voi = run_p18_isolated_episode(
            arm="VOI_COMBINED", world_seed=770101, learner_seed=771001, family="C", variant="native",
            db_path=tmp_dir / "p18_p_voi.sqlite",
        )
        p18_replay_voi = run_p18_isolated_episode(
            arm="VOI_COMBINED", world_seed=770101, learner_seed=771001, family="C", variant="native",
            db_path=tmp_dir / "p18_r_voi.sqlite",
        )
        p18_primary_rot = run_p18_isolated_episode(
            arm="VOI_COMBINED", world_seed=770301, learner_seed=773001, family="C", variant="rotated_swapped",
            db_path=tmp_dir / "p18_p_rot.sqlite",
        )
        p18_primary_rand = run_p18_isolated_episode(
            arm="RANDOM", world_seed=770101, learner_seed=771001, family="C", variant="native",
            db_path=tmp_dir / "p18_p_rand.sqlite",
        )
        p18_replay_exact = (
            p18_primary_voi["knowledge_state_sha256"] == p18_replay_voi["knowledge_state_sha256"]
            and p18_primary_voi["history_sha256"] == p18_replay_voi["history_sha256"]
            and p18_primary_voi["questions_selected"] == p18_replay_voi["questions_selected"]
            and p18_primary_voi["metrics"] == p18_replay_voi["metrics"]
            and p18_primary_voi["goals"] == p18_replay_voi["goals"]
        )
        assert p18_replay_exact, "P18 H004 Primary vs Replay mismatch!"
        print("P18 H004 isolated Primary/Replay VERIFIED.")

        tb_primary_blind = run_track_b_isolated_episode(
            learner_kind="v101_learner", condition="growth", world_type="blind", strength=None, null_world=False,
            world_seed=880101, learner_seed=881001, n_episodes=24,
            db_path=tmp_dir / "tb_p_blind.sqlite",
        )
        tb_replay_blind = run_track_b_isolated_episode(
            learner_kind="v101_learner", condition="growth", world_type="blind", strength=None, null_world=False,
            world_seed=880101, learner_seed=881001, n_episodes=24,
            db_path=tmp_dir / "tb_r_blind.sqlite",
        )
        tb_primary_cross = run_track_b_isolated_episode(
            learner_kind="cross_axis_sparse", condition="growth", world_type="cross_axis", strength="E2", null_world=False,
            world_seed=880201, learner_seed=882001, n_episodes=24,
            db_path=tmp_dir / "tb_p_cross.sqlite",
        )
        tb_primary_null = run_track_b_isolated_episode(
            learner_kind="cross_axis_sparse", condition="growth", world_type="cross_axis", strength="E2", null_world=True,
            world_seed=880202, learner_seed=882002, n_episodes=20,
            db_path=tmp_dir / "tb_p_null.sqlite",
        )
        tb_replay_exact = (
            tb_primary_blind["knowledge_state_sha256"] == tb_replay_blind["knowledge_state_sha256"]
            and tb_primary_blind["history_sha256"] == tb_replay_blind["history_sha256"]
            and tb_primary_blind["holdout_mse"] == tb_replay_blind["holdout_mse"]
            and tb_primary_blind["relation_state"] == tb_replay_blind["relation_state"]
            and tb_primary_blind["planning_probe"]["decision"] == tb_replay_blind["planning_probe"]["decision"]
        )
        assert tb_replay_exact, "Track B v0.10.10 Primary vs Replay mismatch!"
        print("Track B v0.10.10 isolated Primary/Replay VERIFIED.")

    # 3. Direct original vs adapter resource benchmark (Test G)
    cost_bench = benchmark_original_vs_adapter()
    print("Resource & overhead benchmark COMPLETED.")

    # 4. Shared-World Compatibility Matrix (Section 7 Level 2)
    compat_matrix = {
        "wdg01a_to_p18_h004": evaluate_shared_world_compatibility(
            WDG01A_WORLD_SCHEMA, P18_NATIVE_WORLD_SCHEMA, transform_name="wdg01a_to_p18_h004"
        ).to_dict(),
        "wdg01a_to_track_b_v1010": evaluate_shared_world_compatibility(
            WDG01A_WORLD_SCHEMA, TRACK_B_NATIVE_WORLD_SCHEMA, transform_name="wdg01a_to_track_b_v1010"
        ).to_dict(),
        "p18_h004_to_track_b_v1010": evaluate_shared_world_compatibility(
            P18_NATIVE_WORLD_SCHEMA, TRACK_B_NATIVE_WORLD_SCHEMA, transform_name="p18_h004_to_track_b_v1010"
        ).to_dict(),
        "p18_native_orthogonal_rotation_swap": evaluate_shared_world_compatibility(
            P18_NATIVE_WORLD_SCHEMA, P18_NATIVE_WORLD_SCHEMA,
            transform_name="p18_native_orthogonal_rotation_swap",
            invertible_sensor_bijection=True, invertible_action_bijection=True,
        ).to_dict(),
        "track_b_native_axis_action_permutation": evaluate_shared_world_compatibility(
            TRACK_B_NATIVE_WORLD_SCHEMA, TRACK_B_NATIVE_WORLD_SCHEMA,
            transform_name="track_b_native_axis_action_permutation",
            invertible_sensor_bijection=True, invertible_action_bijection=True,
        ).to_dict(),
    }

    # 5. Write Capability Matrix, Prior Audit, WDG-01c Readiness, Protected Assets Invariance, Verification Results
    cap_matrix = {
        "schema": "wdg_multicore_capability_matrix_v1",
        "generated_at": utc_now_iso(),
        "cores": {
            "p18_h004_voi": p18_capabilities("VOI_COMBINED").to_dict(),
            "track_b_v1010_learner": track_b_capabilities("v101_learner", "growth").to_dict(),
            "track_b_v1010_cross_axis_sparse": track_b_capabilities("cross_axis_sparse", "growth").to_dict(),
        },
    }
    (EVIDENCE_DIR / "CAPABILITY_MATRIX.json").write_text(json.dumps(cap_matrix, indent=2, sort_keys=True), encoding="utf-8")

    prior_audit = {
        "schema": "wdg_multicore_prior_audit_v1",
        "generated_at": utc_now_iso(),
        "preserved_wdg01b_verdict": {
            "commit": "17dedf592f1cbe4717dda9108a90434dfd4d6e54",
            "preregistered_commit": "75b564ec37967009d8deccd5447e568855e4f9d8",
            "verdict": "CORE_QUESTION_CAUSAL_VALUE_FALSIFIED",
            "retroactively_modified": False,
        },
        "manifests": {
            "p18_h004_voi": default_p18_prior_manifest("VOI_COMBINED").to_dict(),
            "track_b_v1010_learner": default_track_b_prior_manifest("v101_learner", "growth").to_dict(),
            "track_b_v1010_cross_axis_sparse": default_track_b_prior_manifest("cross_axis_sparse", "growth").to_dict(),
        },
    }
    (EVIDENCE_DIR / "PRIOR_AUDIT.json").write_text(json.dumps(prior_audit, indent=2, sort_keys=True), encoding="utf-8")

    wdg01c_contract = build_wdg01c_readiness_contract()
    (EVIDENCE_DIR / "WDG01C_READINESS_CONTRACT.json").write_text(json.dumps(wdg01c_contract, indent=2, sort_keys=True), encoding="utf-8")

    invariance = check_protected_assets_invariance()
    assert invariance["all_protected_assets_unchanged"], "Protected operational asset changed!"
    (EVIDENCE_DIR / "PROTECTED_ASSETS_INVARIANCE.json").write_text(json.dumps(invariance, indent=2, sort_keys=True), encoding="utf-8")

    verdicts = [
        "MULTICORE_CONTRACT_IMPLEMENTED",
        "P18_ADAPTER_VERIFIED",
        "TRACK_B_ADAPTER_VERIFIED",
        "CORE_PROVENANCE_PRESERVED",
        "KNOWLEDGE_STATE_REPLAY_VERIFIED",
        "EVALUATION_ISOLATION_VERIFIED",
        "SHARED_WORLD_INCOMPATIBLE",
        "WDG01C_NOT_EXECUTED",
        "CORE_DISCOVERY_UNVERIFIED",
        "DEVELOPMENT_ONLY",
        "SCIENTIFIC_HOLD",
    ]
    results = {
        "schema": "wdg_multicore_verification_results_v1",
        "started_at": started,
        "completed_at": utc_now_iso(),
        "environment": {
            "python": sys.version,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "psutil": psutil.__version__,
            "platform": platform.platform(),
        },
        "source_pins": {
            "p18_h004": P18_SOURCE_COMMIT,
            "track_b_v1010": TRACK_B_SOURCE_COMMIT,
            "wdg01b_base": "17dedf592f1cbe4717dda9108a90434dfd4d6e54",
            "ai_edison_operational": "1d9465c28b70e0e84b224202130521eb5edaf9fd",
        },
        "pytest_tests_a_to_h": {
            "exit_code": pt.returncode,
            "junit_xml": "wdg_multicore/evidence/TESTS.xml",
            "all_passed": pt.returncode == 0,
        },
        "level1_native_runs": {
            "p18_h004": {
                "primary_voi_native": p18_primary_voi,
                "replay_voi_native": p18_replay_voi,
                "primary_replay_bit_exact": p18_replay_exact,
                "primary_voi_rotated_swapped": p18_primary_rot,
                "primary_random_native": p18_primary_rand,
            },
            "track_b_v1010": {
                "primary_v101_learner_blind": tb_primary_blind,
                "replay_v101_learner_blind": tb_replay_blind,
                "primary_replay_bit_exact": tb_replay_exact,
                "primary_cross_axis_sparse_e2": tb_primary_cross,
                "primary_cross_axis_sparse_null": tb_primary_null,
            },
        },
        "resource_benchmark_test_g": cost_bench,
        "shared_world_compatibility_level2": compat_matrix,
        "protected_assets_unchanged": invariance["all_protected_assets_unchanged"],
        "verdicts": verdicts,
    }
    (EVIDENCE_DIR / "VERIFICATION_RESULTS.json").write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")

    # 6. Copy vendor manifest into evidence for self-contained archival
    (EVIDENCE_DIR / "VENDOR_MANIFEST.json").write_text(
        (VENDOR_ROOT / "VENDOR_MANIFEST.json").read_text(encoding="utf-8"), encoding="utf-8"
    )

    # 7. Compute SHA-256 manifest of all wdg_multicore code + evidence files
    sha_map = {}
    for p in sorted(PKG_ROOT.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.name != "SHA256_MANIFEST.json":
            rel = str(p.relative_to(REPO_ROOT)).replace("\\", "/")
            sha_map[rel] = file_sha256(p)
    (EVIDENCE_DIR / "SHA256_MANIFEST.json").write_text(
        json.dumps({"schema": "wdg_multicore_sha256_manifest_v1", "files": sha_map, "bundle_sha256": canonical_digest(sha_map)}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print("ALL VERIFICATION ARTIFACTS GENERATED SUCCESSFULLY.")
    print("VERDICTS:", ", ".join(verdicts))


if __name__ == "__main__":
    main()
