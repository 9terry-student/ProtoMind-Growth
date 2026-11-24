"""Staged Experiment Orchestrator for P18 H009 (Compositional Concept Formation & Cumulative Discovery).

Executes Phases 1, 2, 3, and 4 using separate-process PrivateEvaluatorClient with:
- Pre-execution individual seed overlap audit against all prior H001-H008 seeds (+ quarantined 771105)
- ProcessPoolExecutor(max_workers=8) with deterministic single-threaded PyTorch
- Full cost accounting (param_count, wall_cpu_s, peak_rss_kb, n_queries, n_revisions)
- Pre-evaluation prediction lock SHA-256 receipts & full-state checkpoint digests
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import os
import re
import sys
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import psutil

from p18_wdg02_h009.core import (
    CompositionalCore,
    FailureContentCore,
    HighFanoutSharedCore,
)
from p18_wdg02_h009.operations import (
    JournaledEvaluator, atomic_json, checkpoint, digest, record, set_attempt,
)
from p18_wdg02_h009.rivals import (
    FanoutBaselineAdapter,
    ModularNeuralRival,
    ReplayNeuralWithRevision,
)


PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parent
PROTOCOL_PATH = PKG_DIR / "H009_PROTOCOL.json"
FOREIGN_COMP_OFFSET = 503
FOREIGN_FM_OFFSET = 20001


def _load_protocol() -> Dict[str, Any]:
    return json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def audit_h009_seeds(protocol: Dict[str, Any]) -> Dict[str, Any]:
    """Individually audit EVERY H009 seed against all prior repository files + quarantined 771105."""
    h009_seeds: List[int] = []
    for phase, ph in protocol["phases"].items():
        for slist in ph["families"].values():
            roots = [int(s) for s in slist]
            h009_seeds.extend(roots)
            if phase == "phase1":
                h009_seeds.extend(s + FOREIGN_COMP_OFFSET for s in roots)
            if phase == "phase3":
                h009_seeds.extend(s + FOREIGN_FM_OFFSET for s in roots)

    dup_internal = len(h009_seeds) != len(set(h009_seeds))
    prior_seeds: set[int] = {771105}
    scanned = 0
    num_re = re.compile(r"\b\d{4,7}\b")

    for root, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", "p18_wdg02_h009", ".pytest_cache")]
        for fn in files:
            if not fn.endswith((".json", ".jsonl", ".csv", ".py", ".md", ".txt")):
                continue
            fp = Path(root) / fn
            try:
                txt = fp.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            scanned += 1
            for m in num_re.findall(txt):
                prior_seeds.add(int(m))

    authority = Path("C:/pm-ag-workspace/research/authority")
    drive = Path("G:/내 드라이브/ProtoMind-Archive")
    registries = [authority / name for name in ("SEED_REGISTRY.json", "DEV_SEED_REGISTRY.json")]
    archives = sorted(drive.glob("p18_wdg*_20261124/*.zip"))
    verified_sources = {}
    clashing_sources = {}
    planned = set(h009_seeds)
    for fp in registries + archives:
        if not fp.is_file():
            continue
        found = set()
        if fp.suffix == ".zip":
            with zipfile.ZipFile(fp) as archive:
                for entry in archive.infolist():
                    if Path(entry.filename).suffix.lower() in {".json", ".jsonl", ".csv", ".md", ".txt", ".py"}:
                        found.update(map(int, num_re.findall(archive.read(entry).decode("utf-8", "ignore"))))
        else:
            found.update(map(int, num_re.findall(fp.read_text(encoding="utf-8"))))
        matches = sorted(planned & found)
        if matches:
            clashing_sources[str(fp)] = matches
        prior_seeds.update(found)
        verified_sources[str(fp)] = _sha256_file(fp)
    overlaps = sorted(planned & prior_seeds)
    result = {
        "total_h009_seeds": len(h009_seeds),
        "distinct_h009_seeds": len(set(h009_seeds)),
        "internal_duplicates": dup_internal,
        "scanned_prior_files": scanned,
        "prior_distinct_integers": len(prior_seeds),
        "quarantined_771105_checked": (771105 in prior_seeds),
        "overlaps_count": len(overlaps),
        "overlaps": overlaps,
        "seed_values": sorted(h009_seeds),
        "additional_source_sha256": verified_sources,
        "additional_source_overlaps": clashing_sources,
        "passed": (not dup_internal and len(overlaps) == 0),
    }
    return result


# =============================================================================
# PHASE 1 WORKER (H9-B / H9-D / H9-E / H9-F)
# =============================================================================


def _measure_run(fn):
    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    res = fn()
    dt = time.perf_counter() - wall_start
    cpu = time.process_time() - cpu_start
    mem = psutil.Process().memory_info()
    rss = float(getattr(mem, "peak_wset", mem.rss) / 1024.0)
    record("fit_predict_plan_cost", {"fn": fn.__name__, "wall_seconds": dt, "process_cpu_seconds": cpu,
                                     "worker_lifetime_peak_working_set_kib": rss})
    return res, float(dt), rss


def _run_phase1_world(task: Tuple[int, str, Dict[str, Any], str]) -> Dict[str, Any]:
    seed, family, budgets, out_dir_str = task
    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)

    A_steps = int(budgets["A_steps"])
    B_steps = int(budgets["B_steps"])
    C_steps = int(budgets["C_steps"])
    n_goals = int(budgets["n_goals"])
    horizon = int(budgets["goal_horizon"])
    ho_n = int(budgets["holdout_n"])

    with JournaledEvaluator() as ev:
        opened = ev.call({"op": "open_comp", "seed": seed, "family": family})
        sid = opened["sid"]
        rows_A = ev.call({"op": "comp_sample_stage", "sid": sid, "stage": "A", "n_steps": A_steps})["rows"]
        rows_B = ev.call({"op": "comp_sample_stage", "sid": sid, "stage": "B", "n_steps": B_steps})["rows"]
        rows_C = ev.call({"op": "comp_sample_stage", "sid": sid, "stage": "C", "n_steps": C_steps})["rows"]
        ho_resp = ev.call({"op": "comp_get_holdout_inputs", "sid": sid, "stage": "C", "n": ho_n})
        ho_key = ho_resp["holdout_key"]
        ho_inputs = ho_resp["inputs"]
        goals_C = ev.call({"op": "comp_get_goals", "sid": sid, "stage": "C", "n_goals": n_goals, "horizon": horizon})["goals"]

        # Also prepare foreign concepts from a distinct partner world (seed + FOREIGN_COMP_OFFSET) for CONTENT_SWAP!
        f_open = ev.call({"op": "open_comp", "seed": seed + FOREIGN_COMP_OFFSET, "family": "H9_COMP_ABC"})
        f_sid = f_open["sid"]
        f_rows_A = ev.call({"op": "comp_sample_stage", "sid": f_sid, "stage": "A", "n_steps": A_steps})["rows"]
        f_rows_B = ev.call({"op": "comp_sample_stage", "sid": f_sid, "stage": "B", "n_steps": B_steps})["rows"]
        foreign_core = CompositionalCore(seed=seed + FOREIGN_COMP_OFFSET, arm="COMPOSITION_FULL")
        foreign_core.learn_stage("A", f_rows_A)
        foreign_core.learn_stage("B", f_rows_B)
        foreign_nodes = [foreign_core.concept_bank[cid] for cid in foreign_core._active_atomic_cids()]
        ev.call({"op": "close_session", "sid": f_sid})

        arms_out: Dict[str, Any] = {}
        post_interventions_out: Dict[str, Any] = {}

        # Core-family arms
        core_arms = [
            "COMPOSITION_FULL",
            "COMPOSITION_BLOCK",
            "STATIC_WITH_REVISION",
            "FIXED_COMPOSITION",
            "RANDOM_COMPOSITION",
            "CONTENT_SWAP",
        ]
        for arm in core_arms:
            def _exec_arm(arm_name=arm):
                c = CompositionalCore(seed=seed, arm=arm_name)
                sum_a = c.learn_stage("A", rows_A)
                sum_b = c.learn_stage("B", rows_B)
                # For CONTENT_SWAP: replace A/B concepts with foreign-world concepts BEFORE C discovery!
                if arm_name == "CONTENT_SWAP":
                    local_cids = c._active_atomic_cids()
                    for idx, cid in enumerate(local_cids):
                        if idx < len(foreign_nodes):
                            c.swap_concept(cid, foreign_nodes[idx])
                sum_c = c.learn_stage("C", rows_C)
                preds, holds = c.predict_holdout("C", ho_inputs)
                seqs = [c.plan_goal("C", g["x0"], g["reward_weights"], g["target"], g["horizon"]) for g in goals_C]
                return c, sum_a, sum_b, sum_c, preds, holds, seqs

            (core_obj, sum_a, sum_b, sum_c, preds, holds, seqs), cpu_s, peak_kb = _measure_run(_exec_arm)
            sc = ev.call({"op": "comp_score_holdout", "sid": sid, "holdout_key": ho_key, "preds": preds, "holds": holds})
            gs = ev.call({"op": "comp_score_goals", "sid": sid, "stage": "C", "action_seqs": seqs})
            arms_out[arm] = {
                "mse": sc["mse"],
                "ident_mse": sc["ident_mse"],
                "per_channel_mse": sc["per_channel_mse"],
                "hold_rate_all": sc["hold_rate_all"],
                "hold_rate_unident": sc["hold_rate_unident"],
                "hold_rate_ident": sc["hold_rate_ident"],
                "goal_mean_regret": gs["mean_regret"],
                "goal_mean_return": gs["mean_return"],
                "prediction_lock_sha256": sc["prediction_lock_sha256"],
                "full_state_digest": core_obj.full_state_digest(),
                "param_count": core_obj.param_count("C"),
                "wall_cpu_s": cpu_s,
                "peak_rss_kb": peak_kb,
                "n_queries": core_obj.n_queries_total,
                "n_revisions": len(core_obj.revision_history),
                "n_concepts": len(core_obj.concept_bank),
                "n_edges": len(core_obj.concept_edges),
                "compositional_approved": bool(sum_c["compositional_approved"]),
                "used_parent_cids": sum_c["used_parent_cids"],
                "concept_edges": copy.deepcopy(core_obj.concept_edges),
            }

            # Post-Discovery Causal Interventions on COMPOSITION_FULL!
            if arm == "COMPOSITION_FULL":
                sealed_post_c = core_obj.seal_full_state()
                checkpoint("phase1_full_c", sealed_post_c)
                atomic_cids = core_obj._active_atomic_cids()
                c1_cid = atomic_cids[0] if len(atomic_cids) >= 1 else None
                c2_cid = atomic_cids[1] if len(atomic_cids) >= 2 else None

                # 1. INF_BLOCK_RELEVANT: block c1 AFTER discovery (should hurt y0,y1 while preserving y2!)
                c_blk = CompositionalCore.restore_full_state(sealed_post_c)
                if c1_cid is not None:
                    c_blk.block_concept(c1_cid)
                p_b, h_b = c_blk.predict_holdout("C", ho_inputs)
                s_b = ev.call({"op": "comp_score_holdout", "sid": sid, "holdout_key": ho_key, "preds": p_b, "holds": h_b})
                post_interventions_out["INF_BLOCK_RELEVANT"] = {
                    "mse": s_b["mse"],
                    "per_channel_mse": s_b["per_channel_mse"],
                    "delta_mse": s_b["mse"] - sc["mse"],
                    "delta_y01_mse": float(np.mean(s_b["per_channel_mse"][:2]) - np.mean(sc["per_channel_mse"][:2])),
                    "delta_y2_mse": float(s_b["per_channel_mse"][2] - sc["per_channel_mse"][2]),
                }

                # 2. INF_BLOCK_UNRELATED: inject & block an unrelated unreferenced concept (must have 0 effect!)
                c_unr = CompositionalCore.restore_full_state(sealed_post_c)
                c_unr.block_concept("unrelated_phantom_cid")
                p_u, h_u = c_unr.predict_holdout("C", ho_inputs)
                s_u = ev.call({"op": "comp_score_holdout", "sid": sid, "holdout_key": ho_key, "preds": p_u, "holds": h_u})
                post_interventions_out["INF_BLOCK_UNRELATED"] = {
                    "mse": s_u["mse"],
                    "per_channel_mse": s_u["per_channel_mse"],
                    "delta_mse": s_u["mse"] - sc["mse"],
                }

                # 3. INF_CONTENT_SWAP: swap learned concepts with foreign concepts AFTER discovery
                c_swp = CompositionalCore.restore_full_state(sealed_post_c)
                for idx, cid in enumerate(atomic_cids):
                    if idx < len(foreign_nodes):
                        c_swp.swap_concept(cid, foreign_nodes[idx])
                p_s, h_s = c_swp.predict_holdout("C", ho_inputs)
                s_s = ev.call({"op": "comp_score_holdout", "sid": sid, "holdout_key": ho_key, "preds": p_s, "holds": h_s})
                post_interventions_out["INF_CONTENT_SWAP"] = {
                    "mse": s_s["mse"],
                    "per_channel_mse": s_s["per_channel_mse"],
                    "delta_mse": s_s["mse"] - sc["mse"],
                }

                # 4. INF_PERTURB_CONCEPT: perturb learned concepts AFTER discovery
                c_prt = CompositionalCore.restore_full_state(sealed_post_c)
                for cid in atomic_cids:
                    c_prt.perturb_concept(cid, noise_scale=0.80)
                p_p, h_p = c_prt.predict_holdout("C", ho_inputs)
                s_p = ev.call({"op": "comp_score_holdout", "sid": sid, "holdout_key": ho_key, "preds": p_p, "holds": h_p})
                post_interventions_out["INF_PERTURB_CONCEPT"] = {
                    "mse": s_p["mse"],
                    "per_channel_mse": s_p["per_channel_mse"],
                    "delta_mse": s_p["mse"] - sc["mse"],
                }

                # 5. INF_RESTORE_ORIGINAL: restore from sealed full-state checkpoint (must match EXACTLY!)
                c_rst = CompositionalCore.restore_full_state(sealed_post_c)
                p_r, h_r = c_rst.predict_holdout("C", ho_inputs)
                s_r = ev.call({"op": "comp_score_holdout", "sid": sid, "holdout_key": ho_key, "preds": p_r, "holds": h_r})
                post_interventions_out["INF_RESTORE_ORIGINAL"] = {
                    "mse": s_r["mse"],
                    "delta_mse": s_r["mse"] - sc["mse"],
                    "exact_digest_match": (c_rst.full_state_digest() == sealed_post_c["digest"]),
                }

        # Neural rivals (H9-D)
        for r_arm, cls in [
            ("REPLAY_NEURAL_WITH_REVISION", ReplayNeuralWithRevision),
            ("MODULAR_NEURAL", ModularNeuralRival),
        ]:
            def _exec_rival(r_cls=cls):
                m = r_cls(seed=seed)
                m.learn_stage("A", rows_A)
                m.learn_stage("B", rows_B)
                m.learn_stage("C", rows_C)
                preds, holds = m.predict_holdout("C", ho_inputs)
                seqs = [m.plan_goal("C", g["x0"], g["reward_weights"], g["target"], g["horizon"]) for g in goals_C]
                return m, preds, holds, seqs

            (m_obj, preds, holds, seqs), cpu_s, peak_kb = _measure_run(_exec_rival)
            sc = ev.call({"op": "comp_score_holdout", "sid": sid, "holdout_key": ho_key, "preds": preds, "holds": holds})
            gs = ev.call({"op": "comp_score_goals", "sid": sid, "stage": "C", "action_seqs": seqs})
            arms_out[r_arm] = {
                "mse": sc["mse"],
                "ident_mse": sc["ident_mse"],
                "per_channel_mse": sc["per_channel_mse"],
                "hold_rate_all": sc["hold_rate_all"],
                "hold_rate_unident": sc["hold_rate_unident"],
                "hold_rate_ident": sc["hold_rate_ident"],
                "goal_mean_regret": gs["mean_regret"],
                "goal_mean_return": gs["mean_return"],
                "prediction_lock_sha256": sc["prediction_lock_sha256"],
                "param_count": m_obj.param_count("C"),
                "wall_cpu_s": cpu_s,
                "peak_rss_kb": peak_kb,
                "n_queries": m_obj.n_queries_total,
                "n_revisions": len(m_obj.revision_history),
            }

        # Evaluator-only ORACLE_STRUCTURE upper bound
        orc = ev.call({"op": "comp_oracle_eval", "sid": sid, "stage": "C", "holdout_key": ho_key})
        arms_out["ORACLE_STRUCTURE"] = {
            "mse": orc["mse"],
            "ident_mse": orc["ident_mse"],
            "per_channel_mse": orc["per_channel_mse"],
            "param_count": orc["param_count"],
            "wall_cpu_s": 0.0,
            "peak_rss_kb": 0.0,
            "n_queries": C_steps,
            "evaluator_only": True,
        }

        ev.call({"op": "close_session", "sid": sid})

    rec = {
        "phase": "phase1",
        "seed": seed,
        "family": family,
        "arms": arms_out,
        "post_discovery_interventions": post_interventions_out,
    }
    (out_dir / f"{family}_{seed}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


# =============================================================================
# PHASE 2 WORKER (H9-A HIGH-FANOUT / FEW-SHOT SHARED FACTOR BOUNDARY)
# =============================================================================


def _run_phase2_world(task: Tuple[int, str, List[int], List[int], int, int, str]) -> Dict[str, Any]:
    seed, family, K_grid, n_post_grid, n_pre, holdout_n, out_dir_str = task
    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    max_n_post = max(n_post_grid)
    arms = [
        "CORE_SHARED_REVISION",
        "INDEP_RIDGE_REV",
        "MULTI_OUTPUT_RIDGE",
        "FIXED_LOWRANK_REV",
        "HIERARCHICAL_SHRINKAGE",
        "MULTITASK_NEURAL_REV",
    ]

    cells: List[Dict[str, Any]] = []
    with JournaledEvaluator() as ev:
        for K in K_grid:
            opened = ev.call(
                {
                    "op": "open_fanout",
                    "seed": seed,
                    "family": family,
                    "K": K,
                    "n_pre": n_pre,
                    "max_n_post": max_n_post,
                    "holdout_n": holdout_n,
                }
            )
            sid = opened["sid"]
            pre_rows = opened["pre_rows"]
            post_rows = opened["post_rows"]
            ho_inputs = opened["holdout_inputs"]

            for arm in arms:
                def _fit_pre_arm(a_name=arm):
                    if a_name == "CORE_SHARED_REVISION":
                        m = HighFanoutSharedCore(seed=seed, K=K)
                    else:
                        m = FanoutBaselineAdapter(seed=seed, arm=a_name, K=K)
                    m.fit_pre(pre_rows)
                    return m

                model, pre_cpu, pre_kb = _measure_run(_fit_pre_arm)
                for n_post in n_post_grid:
                    sub_post = post_rows[:n_post]  # STRICTLY n_post input-state steps!

                    def _adapt_and_pred():
                        info = model.adapt_post(sub_post)
                        preds = model.predict_batch(ho_inputs)
                        return info, preds

                    (info, preds), ad_cpu, ad_kb = _measure_run(_adapt_and_pred)
                    sc = ev.call({"op": "fanout_score", "sid": sid, "preds": preds.tolist()})
                    cells.append(
                        {
                            "seed": seed,
                            "family": family,
                            "K": K,
                            "n_post_steps": n_post,
                            "arm": arm,
                            "mse": sc["mse"],
                            "private_subset_mse": sc["private_subset_mse"],
                            "invariant_subset_mse": sc["invariant_subset_mse"],
                            "prediction_lock_sha256": sc["prediction_lock_sha256"],
                            "route": info.get("route", ""),
                            "alignment": info.get("alignment", None),
                            "param_count": model.param_count(),
                            "wall_cpu_s": pre_cpu + ad_cpu,
                            "peak_rss_kb": max(pre_kb, ad_kb),
                            "n_queries": n_pre + n_post,
                        }
                    )
            ev.call({"op": "close_session", "sid": sid})

    rec = {"phase": "phase2", "seed": seed, "family": family, "cells": cells}
    (out_dir / f"{family}_{seed}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


# =============================================================================
# PHASE 3 WORKER (H9-C HYPOTHESIS-RE-EXECUTING FAILURE MEMORY)
# =============================================================================


def _run_phase3_world(task: Tuple[int, str, Dict[str, Any], str]) -> Dict[str, Any]:
    seed, family, budgets, out_dir_str = task
    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    A_steps = int(budgets["A_steps"])
    C_steps = int(budgets["C_steps"])
    D_q = int(budgets["D_menu_queries"])
    D_menu_size = int(budgets["D_menu_size"])
    ho_n = int(budgets["holdout_n"])

    arms = [
        "FAILURE_CONTENT_FULL",
        "FAILURE_CONTENT_BLOCK",
        "FAILURE_CONTENT_SHUFFLED",
        "FAILURE_EXISTS_ONLY",
        "GLOBAL_LEVERAGE",
        "RANDOM_QUERY",
        "PERMANENT_REJECTION",
        "EXPERIENCE_REPLAY",
    ]

    with JournaledEvaluator() as ev:
        opened = ev.call(
            {
                "op": "open_fm",
                "seed": seed,
                "family": family,
                "A_steps": A_steps,
                "C_steps": C_steps,
                "D_menu_size": D_menu_size,
                "holdout_n": ho_n,
            }
        )
        sid = opened["sid"]
        rows_A = opened["rows_A"]
        rows_C = opened["rows_C"]
        menu_D = opened["menu_D"]
        ho_inputs = opened["holdout_inputs"]

        # Build authentic foreign failure memory from partner seed+1 (opposite ref_dir_idx!)
        p_open = ev.call(
            {
                "op": "open_fm",
                "seed": seed + FOREIGN_FM_OFFSET,
                "family": "H9C_FM_MULTI_DIR",
                "A_steps": A_steps,
                "C_steps": C_steps,
                "D_menu_size": D_menu_size,
                "holdout_n": 20,
            }
        )
        p_core = FailureContentCore(seed=seed + FOREIGN_FM_OFFSET, arm="FAILURE_CONTENT_FULL")
        p_core.learn_stage_a(p_open["rows_A"])
        p_core.learn_stage_c(p_open["rows_C"])
        foreign_fm = copy.deepcopy(p_core.failure_memory)
        ev.call({"op": "close_session", "sid": p_open["sid"]})

        arms_out: Dict[str, Any] = {}
        for arm in arms:
            def _run_fm_arm(a_name=arm):
                c = FailureContentCore(seed=seed, arm=a_name)
                c.learn_stage_a(rows_A)
                c_info = c.learn_stage_c(rows_C)
                if a_name == "FAILURE_CONTENT_SHUFFLED":
                    c.inject_shuffled_failure_memory(foreign_fm)
                queried_ids: List[int] = []
                q_set: set[int] = set()
                for _step in range(D_q):
                    mid = c.select_next_menu_query(menu_D, q_set)
                    q_set.add(mid)
                    queried_ids.append(mid)
                    obs = ev.call({"op": "fm_query_d", "sid": sid, "menu_id": mid})
                    c.observe_d_and_update({"x": obs["x"], "a": obs["a"], "y": obs["y"]})
                preds = c.predict_d_batch(ho_inputs)
                return c, c_info, queried_ids, preds

            (c_obj, c_info, queried_ids, preds), cpu_s, peak_kb = _measure_run(_run_fm_arm)
            sc = ev.call({"op": "fm_score_d", "sid": sid, "preds": preds.tolist(), "queried_ids": queried_ids})
            arms_out[arm] = {
                "mse": sc["mse"],
                "ref_dir_query_rate": sc["ref_dir_query_rate"],
                "distractor_query_rate": sc["distractor_query_rate"],
                "prediction_lock_sha256": sc["prediction_lock_sha256"],
                "refuted_in_c": bool(c_info["refuted"]),
                "c_refutation_lock_sha256": c_info["locked_pre_refutation_sha256"],
                "reapproved_in_d": bool(c_obj.used_reapproved_predictor),
                "reapproved_hyp_id": c_obj.reapproved_hyp_id,
                "param_count": c_obj.param_count(),
                "wall_cpu_s": cpu_s,
                "peak_rss_kb": peak_kb,
                "n_queries": A_steps + C_steps + D_q,
            }

        ev.call({"op": "close_session", "sid": sid})

    rec = {"phase": "phase3", "seed": seed, "family": family, "arms": arms_out}
    (out_dir / f"{family}_{seed}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


# =============================================================================
# PHASE 4 WORKER (CONTINUOUS A -> B -> C -> D CUMULATIVE DISCOVERY, H9-F)
# =============================================================================


def _run_phase4_world(task: Tuple[int, str, Dict[str, Any], str]) -> Dict[str, Any]:
    seed, family, budgets, out_dir_str = task
    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    A_steps = int(budgets["A_steps"])
    B_steps = int(budgets["B_steps"])
    C_steps = int(budgets["C_steps"])
    D_steps = int(budgets["D_steps"])
    n_goals = int(budgets["n_goals"])
    horizon = int(budgets["goal_horizon"])
    ho_n = int(budgets["holdout_n"])

    with JournaledEvaluator() as ev:
        opened = ev.call({"op": "open_comp", "seed": seed, "family": family})
        sid = opened["sid"]
        rows_A = ev.call({"op": "comp_sample_stage", "sid": sid, "stage": "A", "n_steps": A_steps})["rows"]
        rows_B = ev.call({"op": "comp_sample_stage", "sid": sid, "stage": "B", "n_steps": B_steps})["rows"]
        rows_C = ev.call({"op": "comp_sample_stage", "sid": sid, "stage": "C", "n_steps": C_steps})["rows"]
        rows_D = ev.call({"op": "comp_sample_stage", "sid": sid, "stage": "D", "n_steps": D_steps})["rows"]

        ho_C_resp = ev.call({"op": "comp_get_holdout_inputs", "sid": sid, "stage": "C", "n": ho_n})
        ho_D_resp = ev.call(
            {
                "op": "comp_get_holdout_inputs",
                "sid": sid,
                "stage": "D",
                "n": ho_n,
                "unseen_quadrant_only": (family == "H9D_UNSEEN_COMBO"),
            }
        )
        goals_D = ev.call({"op": "comp_get_goals", "sid": sid, "stage": "D", "n_goals": n_goals, "horizon": horizon})["goals"]

        arms_out: Dict[str, Any] = {}

        # Continuous A -> B -> C -> D (NEVER branched from B for D; checkpoints used ONLY for causal ablation forks!)
        # 1. CUMULATIVE_FULL (single continuous core A -> B -> C -> D)
        def _exec_full():
            c = CompositionalCore(seed=seed, arm="COMPOSITION_FULL")
            c.learn_stage("A", rows_A)
            c.learn_stage("B", rows_B)
            sealed_ab = c.seal_full_state()
            checkpoint("phase4_full_ab", sealed_ab)
            sum_c = c.learn_stage("C", rows_C)
            sealed_abc = c.seal_full_state()
            checkpoint("phase4_full_abc", sealed_abc)
            # Zero-shot evaluation on D holdout BEFORE seeing D data (critical for H9D_UNSEEN_COMBO!)
            zs_preds, zs_holds = c.predict_holdout("C", ho_D_resp["inputs"])
            record("pre_d_prediction_lock", {"model_digest": sealed_abc["digest"], "preds": zs_preds, "holds": zs_holds}, durable=True)
            sum_d = c.learn_continuous_stage_d(rows_D, prev_stage="C")
            checkpoint("phase4_full_abcd", c.seal_full_state())
            preds_c, holds_c = c.predict_holdout("C", ho_C_resp["inputs"])
            preds_d, holds_d = c.predict_holdout("D", ho_D_resp["inputs"])
            seqs_d = [c.plan_goal("D", g["x0"], g["reward_weights"], g["target"], g["horizon"]) for g in goals_D]
            return c, sealed_ab, sealed_abc, sum_c, sum_d, zs_preds, zs_holds, preds_c, holds_c, preds_d, holds_d, seqs_d

        (c_full, sealed_ab, sealed_abc, sum_c, sum_d, zs_p, zs_h, pc, hc, pd, hd, seqs_d), cpu_f, kb_f = _measure_run(_exec_full)
        sc_c = ev.call({"op": "comp_score_holdout", "sid": sid, "holdout_key": ho_C_resp["holdout_key"], "preds": pc, "holds": hc})
        sc_zs = ev.call({"op": "comp_score_holdout", "sid": sid, "holdout_key": ho_D_resp["holdout_key"], "preds": zs_p, "holds": zs_h})
        sc_d = ev.call({"op": "comp_score_holdout", "sid": sid, "holdout_key": ho_D_resp["holdout_key"], "preds": pd, "holds": hd})
        gs_d = ev.call({"op": "comp_score_goals", "sid": sid, "stage": "D", "action_seqs": seqs_d})
        arms_out["CUMULATIVE_FULL"] = {
            "stage_c_mse": sc_c["mse"],
            "stage_d_zeroshot_mse": sc_zs["mse"],
            "stage_d_mse": sc_d["mse"],
            "stage_d_per_channel_mse": sc_d["per_channel_mse"],
            "stage_d_y01_mse": float(np.mean(sc_d["per_channel_mse"][:2])),
            "stage_d_y2_preserved_mse": float(sc_d["per_channel_mse"][2]),
            "stage_d_goal_regret": gs_d["mean_regret"],
            "prediction_lock_sha256": sc_d["prediction_lock_sha256"],
            "full_state_digest_ab": sealed_ab["digest"],
            "full_state_digest_abc": sealed_abc["digest"],
            "full_state_digest_abcd": c_full.full_state_digest(),
            "c_comp_approved": bool(sum_c["compositional_approved"]),
            "c_used_parents": sum_c["used_parent_cids"],
            "d_shift_detected": bool(sum_d["shift_detected"]),
            "d_revised_upstream_cid": sum_d["revised_upstream_cid"],
            "d_preserved_channels": sum_d["preserved_channels"],
            "param_count": c_full.param_count("D"),
            "wall_cpu_s": cpu_f,
            "peak_rss_kb": kb_f,
            "n_queries": c_full.n_queries_total,
            "n_revisions": len(c_full.revision_history),
        }

        # Identify c1 discovered in A
        c1_cid = None
        for cid in c_full.concept_order:
            if c_full.concept_bank[cid].discovered_stage == "A":
                c1_cid = cid
                break

        # 2. PRE_DISCOVERY_BLOCK_C1 (H9-F: blocks c1 BEFORE C starts -> prevents compositional discovery of c3!)
        def _exec_pre_blk():
            c = CompositionalCore.restore_full_state(sealed_ab)
            if c1_cid is not None:
                c.block_concept(c1_cid)
            sc_l = c.learn_stage("C", rows_C)
            zs_p2, zs_h2 = c.predict_holdout("C", ho_D_resp["inputs"])
            record("pre_d_prediction_lock", {"arm": "PRE_DISCOVERY_BLOCK_C1", "preds": zs_p2, "holds": zs_h2}, durable=True)
            sd_l = c.learn_continuous_stage_d(rows_D, prev_stage="C")
            pc2, hc2 = c.predict_holdout("C", ho_C_resp["inputs"])
            pd2, hd2 = c.predict_holdout("D", ho_D_resp["inputs"])
            seqs2 = [c.plan_goal("D", g["x0"], g["reward_weights"], g["target"], g["horizon"]) for g in goals_D]
            return c, sc_l, sd_l, zs_p2, zs_h2, pc2, hc2, pd2, hd2, seqs2

        (c_pre, sc_l, sd_l, zs_p2, zs_h2, pc2, hc2, pd2, hd2, seqs2), cpu_p, kb_p = _measure_run(_exec_pre_blk)
        r_c2 = ev.call({"op": "comp_score_holdout", "sid": sid, "holdout_key": ho_C_resp["holdout_key"], "preds": pc2, "holds": hc2})
        r_zs2 = ev.call({"op": "comp_score_holdout", "sid": sid, "holdout_key": ho_D_resp["holdout_key"], "preds": zs_p2, "holds": zs_h2})
        r_d2 = ev.call({"op": "comp_score_holdout", "sid": sid, "holdout_key": ho_D_resp["holdout_key"], "preds": pd2, "holds": hd2})
        g_d2 = ev.call({"op": "comp_score_goals", "sid": sid, "stage": "D", "action_seqs": seqs2})
        arms_out["PRE_DISCOVERY_BLOCK_C1"] = {
            "stage_c_mse": r_c2["mse"],
            "stage_d_zeroshot_mse": r_zs2["mse"],
            "stage_d_mse": r_d2["mse"],
            "stage_d_per_channel_mse": r_d2["per_channel_mse"],
            "stage_d_y01_mse": float(np.mean(r_d2["per_channel_mse"][:2])),
            "stage_d_y2_preserved_mse": float(r_d2["per_channel_mse"][2]),
            "stage_d_goal_regret": g_d2["mean_regret"],
            "prediction_lock_sha256": r_d2["prediction_lock_sha256"],
            "c_comp_approved": bool(sc_l["compositional_approved"]),
            "c_used_parents": sc_l["used_parent_cids"],
            "param_count": c_pre.param_count("D"),
            "wall_cpu_s": cpu_p,
            "peak_rss_kb": kb_p,
            "n_queries": c_pre.n_queries_total,
        }

        # 3. POST_DISCOVERY_BLOCK_C1 (H9-F: lets C discover c3 normally, THEN blocks c1 at inference/D time!)
        def _exec_post_blk():
            c = CompositionalCore.restore_full_state(sealed_abc)
            if c1_cid is not None:
                c.block_concept(c1_cid)
            pc3, hc3 = c.predict_holdout("C", ho_C_resp["inputs"])
            zs_p3, zs_h3 = c.predict_holdout("C", ho_D_resp["inputs"])
            record("pre_d_prediction_lock", {"arm": "POST_DISCOVERY_BLOCK_C1", "preds": zs_p3, "holds": zs_h3}, durable=True)
            sd_l3 = c.learn_continuous_stage_d(rows_D, prev_stage="C")
            pd3, hd3 = c.predict_holdout("D", ho_D_resp["inputs"])
            seqs3 = [c.plan_goal("D", g["x0"], g["reward_weights"], g["target"], g["horizon"]) for g in goals_D]
            return c, sd_l3, zs_p3, zs_h3, pc3, hc3, pd3, hd3, seqs3

        (c_pst, sd_l3, zs_p3, zs_h3, pc3, hc3, pd3, hd3, seqs3), cpu_po, kb_po = _measure_run(_exec_post_blk)
        r_c3 = ev.call({"op": "comp_score_holdout", "sid": sid, "holdout_key": ho_C_resp["holdout_key"], "preds": pc3, "holds": hc3})
        r_zs3 = ev.call({"op": "comp_score_holdout", "sid": sid, "holdout_key": ho_D_resp["holdout_key"], "preds": zs_p3, "holds": zs_h3})
        r_d3 = ev.call({"op": "comp_score_holdout", "sid": sid, "holdout_key": ho_D_resp["holdout_key"], "preds": pd3, "holds": hd3})
        g_d3 = ev.call({"op": "comp_score_goals", "sid": sid, "stage": "D", "action_seqs": seqs3})
        arms_out["POST_DISCOVERY_BLOCK_C1"] = {
            "stage_c_mse": r_c3["mse"],
            "stage_d_zeroshot_mse": r_zs3["mse"],
            "stage_d_mse": r_d3["mse"],
            "stage_d_per_channel_mse": r_d3["per_channel_mse"],
            "stage_d_y01_mse": float(np.mean(r_d3["per_channel_mse"][:2])),
            "stage_d_y2_preserved_mse": float(r_d3["per_channel_mse"][2]),
            "stage_d_goal_regret": g_d3["mean_regret"],
            "prediction_lock_sha256": r_d3["prediction_lock_sha256"],
            "param_count": c_pst.param_count("D"),
            "wall_cpu_s": cpu_po,
            "peak_rss_kb": kb_po,
            "n_queries": c_pst.n_queries_total,
        }

        # 4. RESTORE_C1_PRE_C (H9-F: blocks c1 then restores c1 BEFORE C -> must fully restore discovery!)
        def _exec_restore():
            c = CompositionalCore.restore_full_state(sealed_ab)
            if c1_cid is not None:
                c.block_concept(c1_cid)
                c.unblock_concept(c1_cid)
            sc_lr = c.learn_stage("C", rows_C)
            zs_pr, zs_hr = c.predict_holdout("C", ho_D_resp["inputs"])
            record("pre_d_prediction_lock", {"arm": "RESTORE_C1_PRE_C", "preds": zs_pr, "holds": zs_hr}, durable=True)
            c.learn_continuous_stage_d(rows_D, prev_stage="C")
            pcr, hcr = c.predict_holdout("C", ho_C_resp["inputs"])
            pdr, hdr = c.predict_holdout("D", ho_D_resp["inputs"])
            seqsr = [c.plan_goal("D", g["x0"], g["reward_weights"], g["target"], g["horizon"]) for g in goals_D]
            return c, sc_lr, zs_pr, zs_hr, pcr, hcr, pdr, hdr, seqsr

        (c_rst, sc_lr, zs_pr, zs_hr, pcr, hcr, pdr, hdr, seqsr), cpu_r, kb_r = _measure_run(_exec_restore)
        r_cr = ev.call({"op": "comp_score_holdout", "sid": sid, "holdout_key": ho_C_resp["holdout_key"], "preds": pcr, "holds": hcr})
        r_zsr = ev.call({"op": "comp_score_holdout", "sid": sid, "holdout_key": ho_D_resp["holdout_key"], "preds": zs_pr, "holds": zs_hr})
        r_dr = ev.call({"op": "comp_score_holdout", "sid": sid, "holdout_key": ho_D_resp["holdout_key"], "preds": pdr, "holds": hdr})
        g_dr = ev.call({"op": "comp_score_goals", "sid": sid, "stage": "D", "action_seqs": seqsr})
        arms_out["RESTORE_C1_PRE_C"] = {
            "stage_c_mse": r_cr["mse"],
            "stage_d_zeroshot_mse": r_zsr["mse"],
            "stage_d_mse": r_dr["mse"],
            "stage_d_per_channel_mse": r_dr["per_channel_mse"],
            "stage_d_goal_regret": g_dr["mean_regret"],
            "exact_restore_match_d": abs(r_dr["mse"] - sc_d["mse"]) < 1e-9,
            "c_comp_approved": bool(sc_lr["compositional_approved"]),
            "param_count": c_rst.param_count("D"),
            "wall_cpu_s": cpu_r,
            "peak_rss_kb": kb_r,
            "n_queries": c_rst.n_queries_total,
        }

        # 5. STATIC_WITH_REVISION + Neural Rivals (REPLAY_NEURAL_WITH_REVISION, MODULAR_NEURAL)
        for arm_name, factory in [
            ("STATIC_WITH_REVISION", lambda: CompositionalCore(seed=seed, arm="STATIC_WITH_REVISION")),
            ("REPLAY_NEURAL_WITH_REVISION", lambda: ReplayNeuralWithRevision(seed=seed)),
            ("MODULAR_NEURAL", lambda: ModularNeuralRival(seed=seed)),
        ]:
            def _exec_other(mk=factory):
                m = mk()
                m.learn_stage("A", rows_A)
                m.learn_stage("B", rows_B)
                m.learn_stage("C", rows_C)
                zsp, zsh = m.predict_holdout("C", ho_D_resp["inputs"])
                record("pre_d_prediction_lock", {"arm": arm_name, "preds": zsp, "holds": zsh}, durable=True)
                m.learn_continuous_stage_d(rows_D, prev_stage="C")
                p_c, h_c = m.predict_holdout("C", ho_C_resp["inputs"])
                p_d, h_d = m.predict_holdout("D", ho_D_resp["inputs"])
                sq_d = [m.plan_goal("D", g["x0"], g["reward_weights"], g["target"], g["horizon"]) for g in goals_D]
                return m, zsp, zsh, p_c, h_c, p_d, h_d, sq_d

            (m_o, zsp, zsh, p_c, h_c, p_d, h_d, sq_d), cpu_o, kb_o = _measure_run(_exec_other)
            rco = ev.call({"op": "comp_score_holdout", "sid": sid, "holdout_key": ho_C_resp["holdout_key"], "preds": p_c, "holds": h_c})
            rzso = ev.call({"op": "comp_score_holdout", "sid": sid, "holdout_key": ho_D_resp["holdout_key"], "preds": zsp, "holds": zsh})
            rdo = ev.call({"op": "comp_score_holdout", "sid": sid, "holdout_key": ho_D_resp["holdout_key"], "preds": p_d, "holds": h_d})
            gdo = ev.call({"op": "comp_score_goals", "sid": sid, "stage": "D", "action_seqs": sq_d})
            arms_out[arm_name] = {
                "stage_c_mse": rco["mse"],
                "stage_d_zeroshot_mse": rzso["mse"],
                "stage_d_mse": rdo["mse"],
                "stage_d_per_channel_mse": rdo["per_channel_mse"],
                "stage_d_y01_mse": float(np.mean(rdo["per_channel_mse"][:2])),
                "stage_d_y2_preserved_mse": float(rdo["per_channel_mse"][2]),
                "stage_d_goal_regret": gdo["mean_regret"],
                "prediction_lock_sha256": rdo["prediction_lock_sha256"],
                "param_count": m_o.param_count("D"),
                "wall_cpu_s": cpu_o,
                "peak_rss_kb": kb_o,
                "n_queries": m_o.n_queries_total,
                "n_revisions": len(m_o.revision_history),
            }

        ev.call({"op": "close_session", "sid": sid})

    rec = {"phase": "phase4", "seed": seed, "family": family, "arms": arms_out}
    (out_dir / f"{family}_{seed}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


# =============================================================================
# CLI ENTRYPOINT
# =============================================================================


def _run_world_attempt(fn, task, out_dir, fingerprint):
    seed, family = task[:2]
    key = f"{family}_{seed}"
    attempt = out_dir / "attempts" / f"{key}_{uuid.uuid4().hex[:12]}"
    attempt.mkdir(parents=True)
    set_attempt(attempt)
    record("start_world", {"seed": seed, "family": family, "fingerprint": fingerprint}, durable=True)
    cpu0 = time.process_time()
    try:
        result = fn((*task, str(attempt)))
        record("finish_world", {"process_cpu_seconds": time.process_time() - cpu0}, durable=True)
        artifacts = {p.name: _sha256_file(p) for p in attempt.iterdir() if p.is_file()}
        receipt = {"fingerprint": fingerprint, "attempt": attempt.name,
                   "artifacts": artifacts, "result": result}
        atomic_json(out_dir / f"{key}.json", receipt)
    except BaseException as error:
        record("world_failed", {"error": repr(error)}, durable=True)
        raise


def run_phase(phase_name: str, out_root: Path, max_workers: int = 8) -> Dict[str, Any]:
    protocol = _load_protocol()
    compute = protocol["compute_policy"]
    if not 1 <= max_workers <= compute["max_workers"]:
        raise ValueError("worker count exceeds H009 compute policy")
    ph_cfg = protocol["phases"][phase_name]
    out_dir = out_root / f"{phase_name}_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    benchmark_files = sorted((*PKG_DIR.glob("*.py"), PROTOCOL_PATH))
    code = {p.name: _sha256_file(p) for p in benchmark_files}
    environment = {k: os.environ.get(k) for k in
                   ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    fingerprint = digest({"code": code, "environment": environment, "python": sys.version})
    order = list(protocol["phases"])
    if order.index(phase_name):
        previous = out_root / f"{order[order.index(phase_name) - 1]}_v1" / "COMPLETE.json"
        if not previous.is_file() or json.loads(previous.read_text())["fingerprint"] != fingerprint:
            raise RuntimeError("Previous H009 phase has no compatible completion receipt")
    with (out_dir / "ACTIVE.lock").open("x") as lock:
        lock.write(str(os.getpid()))
    try:
        seed_audit_path = out_root / "SEED_AUDIT.json"
        if seed_audit_path.is_file():
            seed_audit = json.loads(seed_audit_path.read_text())
        else:
            seed_audit = {"fingerprint": fingerprint, **audit_h009_seeds(protocol)}
            atomic_json(seed_audit_path, seed_audit)
        if not seed_audit["passed"] or seed_audit["fingerprint"] != fingerprint:
            raise RuntimeError("Missing matching, passing seed audit; see SEED_AUDIT.json")
        return _execute_phase(phase_name, ph_cfg, compute, out_dir, fingerprint, code, environment, max_workers)
    finally:
        (out_dir / "ACTIVE.lock").unlink()


def _execute_phase(phase_name, ph_cfg, compute, out_dir, fingerprint, code, environment, workers):
    fn = globals()[f"_run_{phase_name}_world"]
    if phase_name == "phase2":
        args = (ph_cfg["K_grid"], ph_cfg["n_post_grid"], ph_cfg["n_pre_steps"], ph_cfg["holdout_n"])
    else:
        args = (ph_cfg["stage_budgets"],)
    pending = []
    verified = []
    for family, seeds in ph_cfg["families"].items():
        for seed in seeds:
            path = out_dir / f"{family}_{seed}.json"
            if path.is_file():
                rec = json.loads(path.read_text())
                source = out_dir / "attempts" / rec["attempt"]
                if rec["fingerprint"] != fingerprint or not all(
                    _sha256_file(source / name) == sha for name, sha in rec["artifacts"].items()
                ):
                    raise RuntimeError(f"Existing evidence differs from the run contract: {path}")
                verified.append(path.name)
            else:
                pending.append((seed, family, *args))
    run_id = uuid.uuid4().hex[:12]
    run_path = out_dir / f"RUN_{run_id}.json"
    atomic_json(run_path, {"pid": os.getpid(), "fingerprint": fingerprint, "code": code,
                           "environment": environment, "started_unix": time.time(), "workers": workers,
                           "pending": [list(t[:2]) for t in pending], "preserved": verified})
    t0 = time.perf_counter()
    errors = []
    if pending:
        pool = concurrent.futures.ProcessPoolExecutor(max_workers=workers)
        futures = {pool.submit(_run_world_attempt, fn, t, out_dir, fingerprint): t[:2] for t in pending}
        try:
            for future in concurrent.futures.as_completed(futures, timeout=compute["max_phase_wall_seconds"]):
                try:
                    future.result()
                except Exception as exc:
                    import traceback
                    errors.append({"world": futures[future], "traceback": traceback.format_exc()})
                    print(f"[H009] {phase_name} {futures[future]} FAILED: {exc}", flush=True)
        except TimeoutError:
            errors.append({"timeout_seconds": compute["max_phase_wall_seconds"]})
            for future in futures:
                future.cancel()
            for child in reversed(psutil.Process().children(recursive=True)):
                try:
                    child.terminate()
                except psutil.NoSuchProcess:
                    pass
        finally:
            pool.shutdown(cancel_futures=True)
    all_results = sorted(p.name for p in out_dir.glob("H9*.json"))
    complete = {"phase": phase_name, "fingerprint": fingerprint, "worlds_completed": len(all_results),
                "result_files": all_results, "elapsed_wall_s": time.perf_counter() - t0,
                "worlds_expected": len(pending) + len(verified), "errors": errors}
    atomic_json(out_dir / f"RESULT_{run_id}.json", complete)
    if errors or complete["worlds_completed"] != complete["worlds_expected"]:
        raise RuntimeError(f"{phase_name} incomplete; see {out_dir}")
    if not (out_dir / "COMPLETE.json").exists():
        atomic_json(out_dir / "COMPLETE.json", complete)
    print(f"[H009] {phase_name}: {len(all_results)} worlds in {complete['elapsed_wall_s']:.1f}s", flush=True)
    return complete


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["phase1", "phase2", "phase3", "phase4", "all"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    phases = ["phase1", "phase2", "phase3", "phase4"] if args.phase == "all" else [args.phase]
    for ph in phases:
        run_phase(ph, args.out, max_workers=args.workers)


if __name__ == "__main__":
    main()
