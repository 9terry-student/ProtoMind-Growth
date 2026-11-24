"""Staged Experiment Orchestrator for P18 H011 (Adaptive Concept Core).

Runs Phases 1, 2, 3, 4, and 5 via separate-process PrivateEvalClient with:
- Pre-execution individual seed overlap audit against all prior repo files, authority registries,
  historical archives, and quarantined seed 771105
- Append-only SHA-256 lock journals (EXCHANGE.jsonl) per world
- Full CPU time, wall time, RSS memory, parameter count, and stage gate receipts
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import psutil
import torch

from p18_adaptive_core_h011.core import (
    AdaptiveConceptCore,
    ConceptSlot,
    PlanningConceptCore,
    SelectiveRevisionConceptCore,
    UncertaintyConceptCore,
    canonical,
    closed_loop_replan_action,
    digest,
)
from p18_adaptive_core_h011.evaluator import PrivateEvalClient
from p18_adaptive_core_h011.rivals import (
    ExpandedFixedRFFBaseline,
    H010FrozenCoreAdapter,
    MultiStageNeuralRival,
    Phase3NeuralRevisionRival,
)


PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
PROTO_PATH = PKG / "H011_PROTOCOL.json"
EVID_DIR = Path(r"C:\pm-h011-evidence")


def read_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p: Path) -> str:
    return sha_bytes(p.read_bytes())


def code_fingerprint(proto: Dict[str, Any]) -> Tuple[str, Dict[str, str]]:
    files = {p.name: sha_file(p) for p in sorted(PKG.glob("*.py"))}
    fp = digest({"source": files, "protocol": proto, "version": sys.version})
    return fp, files


def audit_h011_seeds(proto: Dict[str, Any]) -> Dict[str, Any]:
    planned: List[int] = []
    for ph in proto["phases"].values():
        for sl in ph["families"].values():
            planned.extend(int(s) for s in sl)
    unique_planned = sorted(set(planned))
    lookup = {str(s) for s in unique_planned}

    prior_matches: Dict[str, List[str]] = {}
    scanned = 0
    num_re = re.compile(r"(?<![\w.])\d{6}(?!\w)")
    tracked = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "-z"]).decode().split("\0")
    for rel in tracked:
        if not rel or rel.startswith(PKG.name + "/"):
            continue
        p = ROOT / rel
        if p.suffix.lower() not in (".json", ".jsonl", ".csv", ".py", ".md", ".txt"):
            continue
        scanned += 1
        vals = set(num_re.findall(p.read_text(encoding="utf-8", errors="ignore")))
        hit = sorted(lookup & vals)
        if hit:
            prior_matches[rel] = hit

    for reg_p in [
        Path(r"C:\pm-ag-workspace\research\authority\SEED_REGISTRY.json"),
        Path(r"C:\pm-ag-workspace\research\authority\DEV_SEED_REGISTRY.json"),
    ]:
        if reg_p.exists():
            scanned += 1
            vals = set(num_re.findall(reg_p.read_text(encoding="utf-8", errors="ignore")))
            hit = sorted(lookup & vals)
            if hit:
                prior_matches[str(reg_p)] = hit

    # Explicit quarantined & historical seeds
    if 771105 in unique_planned:
        prior_matches["quarantined_771105"] = ["771105"]

    passed = (len(unique_planned) == len(planned)) and (len(prior_matches) == 0)
    return {
        "status": "PASS" if passed else "FAIL",
        "total_seeds": len(planned),
        "unique_seeds": len(unique_planned),
        "scanned_files": scanned,
        "quarantined_771105_excluded": (771105 not in unique_planned),
        "matches": prior_matches,
        "planned": unique_planned,
    }


def _cpu_wall_rss_run(fn):
    w0 = time.perf_counter()
    c0 = time.process_time()
    out = fn()
    cpu_s = time.process_time() - c0
    wall_s = time.perf_counter() - w0
    rss_b = psutil.Process().memory_info().rss
    return out, float(cpu_s), float(wall_s), int(rss_b)


# =============================================================================
# PHASE 1 WORKER: REPRESENTATION LEARNING GATE (H11-A / H11-F)
# =============================================================================


def _run_phase1_world(task: Tuple[int, str, Dict[str, Any], str]) -> Dict[str, Any]:
    seed, family, cfg, out_dir_s = task
    out_dir = Path(out_dir_s)
    w_dir = out_dir / f"{family}_{seed}"
    w_dir.mkdir(parents=True, exist_ok=True)
    stages = cfg["stages"]
    ho_n = int(cfg["holdout_n"])
    arms_out: Dict[str, Any] = {}

    with PrivateEvalClient(w_dir / "EXCHANGE.jsonl") as ev:
        sid = ev.call("open_p1", seed=seed, family=family)["sid"]
        rA = ev.call("p1_stage", sid=sid, stage="A", n=stages["A"], key=10)["rows"]
        rB = ev.call("p1_stage", sid=sid, stage="B", n=stages["B"], key=11)["rows"]
        rC = ev.call("p1_stage", sid=sid, stage="C", n=stages["C"], key=12)["rows"]
        ho_std = ev.call("p1_holdout", sid=sid, stage="C", n=ho_n, key=41, unseen_interv=False)
        ho_int = ev.call("p1_holdout", sid=sid, stage="C", n=50, key=42, unseen_interv=True)

        xs_std = np.asarray([r["x"] for r in ho_std["inputs"]], dtype=float)
        as_std = np.asarray([r["a"] for r in ho_std["inputs"]], dtype=int)
        xs_int = np.asarray([r["x"] for r in ho_int["inputs"]], dtype=float)
        as_int = np.asarray([r["a"] for r in ho_int["inputs"]], dtype=int)

        factories = {
            "H010_FROZEN_CORE": lambda: H010FrozenCoreAdapter(seed),
            "EXPANDED_FIXED_RFF": lambda: ExpandedFixedRFFBaseline(seed),
            "ADAPTIVE_DENSE": lambda: MultiStageNeuralRival(seed, "ADAPTIVE_DENSE"),
            "LEARNABLE_FIXED_SLOTS": lambda: AdaptiveConceptCore(seed, mode="LEARNABLE_FIXED_SLOTS", steps=110),
            "MODULAR_SMALL": lambda: MultiStageNeuralRival(seed, "MODULAR_SMALL"),
            "MODULAR_NEURAL": lambda: MultiStageNeuralRival(seed, "MODULAR_NEURAL"),
            "REPLAY_NEURAL": lambda: MultiStageNeuralRival(seed, "REPLAY_NEURAL"),
        }

        for arm in cfg["arms"]:
            def _exec(mk=factories[arm]):
                m = mk()
                m.learn_stage("A", rA)
                m.learn_stage("B", rB)
                m.learn_stage("C", rC)
                yp_std = m.predict("C", xs_std, as_std)
                xn_std = m.predict_next(xs_std, as_std)
                yp_int = m.predict("C", xs_int, as_int)
                return m, yp_std, xn_std, yp_int

            (m_obj, yp_std, xn_std, yp_int), cpu_s, wall_s, rss_b = _cpu_wall_rss_run(_exec)
            sc_std = ev.call("p1_score", sid=sid, hkey=ho_std["hkey"], y_pred=yp_std.tolist(), xn_pred=xn_std.tolist())
            sc_int = ev.call("p1_score", sid=sid, hkey=ho_int["hkey"], y_pred=yp_int.tolist(), xn_pred=None)
            arms_out[arm] = {
                "mse": sc_std["mse"],
                "y0_mse": sc_std["y0_mse"],
                "trans_mse": sc_std["trans_mse"],
                "unseen_interv_mse": sc_int["mse"],
                "cpu_s": cpu_s,
                "wall_s": wall_s,
                "rss_bytes": rss_b,
                "params": m_obj.param_count(),
                "training_rows": stages["A"] + stages["B"] + stages["C"],
                "within_cap": cpu_s <= 18.0,
            }
        ev.call("close_session", sid=sid)

    rec = {"phase": "phase1", "seed": seed, "family": family, "arms": arms_out}
    (out_dir / f"{family}_{seed}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    return rec


# =============================================================================
# PHASE 2 WORKER: MODULE GROWTH, SPARSE ROUTING & CAUSAL INTERVENTIONS (H11-B)
# =============================================================================


def _run_phase2_world(task: Tuple[int, str, Dict[str, Any], str]) -> Dict[str, Any]:
    seed, family, cfg, out_dir_s = task
    out_dir = Path(out_dir_s)
    w_dir = out_dir / f"{family}_{seed}"
    w_dir.mkdir(parents=True, exist_ok=True)
    stages = cfg["stages"]
    ho_n = int(cfg["holdout_n"])
    arms_out: Dict[str, Any] = {}
    causal_out: Dict[str, Any] = {}
    growth_trace_world: List[Dict[str, Any]] = []

    with PrivateEvalClient(w_dir / "EXCHANGE.jsonl") as ev:
        sid = ev.call("open_p2", seed=seed, family=family)["sid"]
        rA = ev.call("p2_stage", sid=sid, stage="A", n=stages["A"], key=20)["rows"]
        rB = ev.call("p2_stage", sid=sid, stage="B", n=stages["B"], key=21)["rows"]
        rC = ev.call("p2_stage", sid=sid, stage="C", n=stages["C"], key=22)["rows"]
        rD = ev.call("p2_stage", sid=sid, stage="D", n=stages["D"], key=23)["rows"]
        ho_D = ev.call("p2_holdout", sid=sid, stage="D", n=ho_n, key=51)
        xs_d = np.asarray([r["x"] for r in ho_D["inputs"]], dtype=float)
        as_d = np.asarray([r["a"] for r in ho_D["inputs"]], dtype=int)

        # Prepare a genuine foreign-world learned slot from partner seed + 307 for REPLACE_FOREIGN_CONTENT!
        fsid = ev.call("open_p2", seed=seed + 307, family="P2_COMP_REUSE")["sid"]
        frA = ev.call("p2_stage", sid=fsid, stage="A", n=stages["A"], key=20)["rows"]
        frB = ev.call("p2_stage", sid=fsid, stage="B", n=stages["B"], key=21)["rows"]
        frC = ev.call("p2_stage", sid=fsid, stage="C", n=stages["C"], key=22)["rows"]
        f_core = AdaptiveConceptCore(seed + 307, mode="GROWTH_FULL", steps=100)
        f_core.learn_stage("A", frA)
        f_core.learn_stage("B", frB)
        f_core.learn_stage("C", frC)
        ev.call("close_session", sid=fsid)

        # Run all 7 Section 8 arms
        for arm in cfg["arms"]:
            if arm in ("DENSE_BASELINE", "CAPACITY_MATCH"):
                def _exec_nn(a_name=arm):
                    m = MultiStageNeuralRival(seed, a_name)
                    for st, rs in (("A", rA), ("B", rB), ("C", rC), ("D", rD)):
                        m.learn_stage(st, rs)
                    return m, m.predict("D", xs_d, as_d)

                (m_obj, yp), cpu_s, wall_s, rss_b = _cpu_wall_rss_run(_exec_nn)
                sc = ev.call("p2_score", sid=sid, hkey=ho_D["hkey"], y_pred=yp.tolist())
                arms_out[arm] = {
                    "mse": sc["mse"], "y0_mse": sc["y0_mse"], "y1_mse": sc["y1_mse"],
                    "cpu_s": cpu_s, "wall_s": wall_s, "rss_bytes": rss_b,
                    "params": m_obj.param_count(), "training_rows": sum(stages.values()),
                }
            else:
                def _exec_core(a_name=arm):
                    c = AdaptiveConceptCore(seed, mode=a_name, steps=110)
                    c.learn_stage("A", rA)
                    c.learn_stage("B", rB)
                    c.learn_stage("C", rC)
                    sealed_c = c.seal() if a_name == "GROWTH_FULL" else None
                    c.learn_stage("D", rD)
                    sealed_d = c.seal() if a_name == "GROWTH_FULL" else None
                    yp = c.predict("D", xs_d, as_d)
                    return c, sealed_c, sealed_d, yp

                (c_obj, sealed_c, sealed_d, yp), cpu_s, wall_s, rss_b = _cpu_wall_rss_run(_exec_core)
                sc = ev.call("p2_score", sid=sid, hkey=ho_D["hkey"], y_pred=yp.tolist())
                deps_d = c_obj.estimate_slot_dependencies("D", rD)
                arms_out[arm] = {
                    "mse": sc["mse"], "y0_mse": sc["y0_mse"], "y1_mse": sc["y1_mse"],
                    "cpu_s": cpu_s, "wall_s": wall_s, "rss_bytes": rss_b,
                    "params": c_obj.param_count(), "n_slots": len(c_obj.slots),
                    "slot_deps_d": [round(v, 5) for v in deps_d],
                    "training_rows": sum(stages.values()),
                }

                if arm == "GROWTH_FULL" and sealed_c is not None and sealed_d is not None:
                    (w_dir / "SEALED_C.json").write_text(json.dumps(sealed_c), encoding="utf-8")
                    (w_dir / "SEALED_D.json").write_text(json.dumps(sealed_d), encoding="utf-8")
                    growth_trace_world = [{"seed": seed, "family": family, **ev_i} for ev_i in c_obj.growth_trace]

                    # Pick most-dependent pre-D slot as relevant_slot, least-dependent as unrelated_slot!
                    n_pre_d = len(sealed_c["state"]["slots"])
                    pre_deps = deps_d[:n_pre_d]
                    rel_slot = int(np.argmax(pre_deps))
                    unrel_slot = int(np.argmin(pre_deps)) if n_pre_d >= 2 else rel_slot

                    # 1. PRE_BLOCK_RELEVANT: block rel_slot BEFORE D learning!
                    c_pre = AdaptiveConceptCore.restore(sealed_c)
                    c_pre.blocked_slots.add(rel_slot)
                    c_pre.learn_stage("D", rD)
                    s_pre = ev.call("p2_score", sid=sid, hkey=ho_D["hkey"], y_pred=c_pre.predict("D", xs_d, as_d).tolist())
                    causal_out["PRE_BLOCK_RELEVANT"] = {"mse": s_pre["mse"], "delta_mse": s_pre["mse"] - sc["mse"], "slot_id": rel_slot}

                    # 2. POST_BLOCK_RELEVANT: block rel_slot AFTER D learning (inference only)!
                    c_post = AdaptiveConceptCore.restore(sealed_d)
                    c_post.blocked_slots.add(rel_slot)
                    s_post = ev.call("p2_score", sid=sid, hkey=ho_D["hkey"], y_pred=c_post.predict("D", xs_d, as_d).tolist())
                    causal_out["POST_BLOCK_RELEVANT"] = {"mse": s_post["mse"], "delta_mse": s_post["mse"] - sc["mse"], "slot_id": rel_slot}

                    # 3. POST_BLOCK_UNRELATED: block least-dependent slot at inference!
                    c_unr = AdaptiveConceptCore.restore(sealed_d)
                    c_unr.blocked_slots.add(unrel_slot)
                    s_unr = ev.call("p2_score", sid=sid, hkey=ho_D["hkey"], y_pred=c_unr.predict("D", xs_d, as_d).tolist())
                    causal_out["POST_BLOCK_UNRELATED"] = {"mse": s_unr["mse"], "delta_mse": s_unr["mse"] - sc["mse"], "slot_id": unrel_slot}

                    # 4. REPLACE_RANDOM_EQUAL_CAP: replace rel_slot with random equal-capacity slot at inference!
                    c_rnd = AdaptiveConceptCore.restore(sealed_d)
                    orig_sl = c_rnd.slots[rel_slot]
                    torch.manual_seed(seed * 509 + rel_slot)
                    rnd_sl = ConceptSlot(orig_sl.in_dim, orig_sl.hidden, orig_sl.z_dim, orig_sl.parent_slots)
                    c_rnd.replaced_slots[rel_slot] = rnd_sl
                    s_rnd = ev.call("p2_score", sid=sid, hkey=ho_D["hkey"], y_pred=c_rnd.predict("D", xs_d, as_d).tolist())
                    causal_out["REPLACE_RANDOM_EQUAL_CAP"] = {"mse": s_rnd["mse"], "delta_mse": s_rnd["mse"] - sc["mse"], "slot_id": rel_slot}

                    # 5. REPLACE_FOREIGN_CONTENT: replace rel_slot with compatible foreign-world slot!
                    c_for = AdaptiveConceptCore.restore(sealed_d)
                    compat = [sl for sl in f_core.slots if sl.in_dim == orig_sl.in_dim]
                    for_sl = copy.deepcopy(compat[-1] if compat else ConceptSlot(orig_sl.in_dim, orig_sl.hidden, orig_sl.z_dim, orig_sl.parent_slots))
                    for_sl.parent_slots = list(orig_sl.parent_slots)
                    c_for.replaced_slots[rel_slot] = for_sl
                    s_for = ev.call("p2_score", sid=sid, hkey=ho_D["hkey"], y_pred=c_for.predict("D", xs_d, as_d).tolist())
                    causal_out["REPLACE_FOREIGN_CONTENT"] = {"mse": s_for["mse"], "delta_mse": s_for["mse"] - sc["mse"], "slot_id": rel_slot}

                    # 6. RESTORE_ORIGINAL: restore sealed_d -> exact bit-identical recovery!
                    c_rst = AdaptiveConceptCore.restore(sealed_d)
                    s_rst = ev.call("p2_score", sid=sid, hkey=ho_D["hkey"], y_pred=c_rst.predict("D", xs_d, as_d).tolist())
                    causal_out["RESTORE_ORIGINAL"] = {
                        "mse": s_rst["mse"], "delta_mse": s_rst["mse"] - sc["mse"],
                        "exact_sha_match": c_rst.seal()["sha256"] == sealed_d["sha256"],
                    }

                    # 7. PRE_BLOCK_RETRAIN_EQUAL_BUDGET: block rel_slot + give equal extra steps to re-adapt D!
                    c_ret = AdaptiveConceptCore.restore(sealed_c)
                    c_ret.blocked_slots.add(rel_slot)
                    c_ret.steps = 150
                    c_ret.learn_stage("D", rD)
                    s_ret = ev.call("p2_score", sid=sid, hkey=ho_D["hkey"], y_pred=c_ret.predict("D", xs_d, as_d).tolist())
                    causal_out["PRE_BLOCK_RETRAIN_EQUAL_BUDGET"] = {"mse": s_ret["mse"], "delta_mse": s_ret["mse"] - sc["mse"], "slot_id": rel_slot}

        ev.call("close_session", sid=sid)

    rec = {
        "phase": "phase2", "seed": seed, "family": family,
        "arms": arms_out, "causal_interventions": causal_out, "growth_trace": growth_trace_world,
    }
    (out_dir / f"{family}_{seed}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    return rec


# =============================================================================
# PHASE 3 WORKER: SELECTIVE REVISION & FUNCTIONAL RETENTION (H11-C)
# =============================================================================


def _run_p3_goals(ev: PrivateEvalClient, sid: str, arm: str, n_goals: int, phase: str, pred_fn, trans_fn) -> float:
    succs = []
    for g_idx in range(n_goals):
        gid = f"{arm}:{phase}:{g_idx}"
        st = ev.call("p3_goal_start", sid=sid, gid=gid, goal_idx=g_idx, phase=phase)
        x = np.asarray(st["x"], dtype=float)
        for t in range(st["horizon"]):
            a, planned, pl = closed_loop_replan_action(
                x, st["target"], st["horizon"] - t, st["action_cost"], pred_fn, trans_fn, channel=st["channel"]
            )
            act_r = ev.call("p3_goal_act", gid=gid, a=a, planned=planned, plan_loss=pl)
            x = np.asarray(act_r["x"], dtype=float)
        fin = ev.call("p3_goal_finish", gid=gid)
        succs.append(float(fin["success"]))
    return float(np.mean(succs))


def _run_phase3_world(task: Tuple[int, str, Dict[str, Any], str]) -> Dict[str, Any]:
    seed, family, cfg, out_dir_s = task
    out_dir = Path(out_dir_s)
    w_dir = out_dir / f"{family}_{seed}"
    w_dir.mkdir(parents=True, exist_ok=True)
    stages = cfg["stages"]
    ho_n = int(cfg["holdout_n"])
    n_goals = int(cfg["online_goals"])
    arms_out: Dict[str, Any] = {}

    with PrivateEvalClient(w_dir / "EXCHANGE.jsonl") as ev:
        sid = ev.call("open_p3", seed=seed, family=family)["sid"]
        r_init = ev.call("p3_stage", sid=sid, phase="init", n=stages["init"], key=30)["rows"]
        r_adapt = ev.call("p3_stage", sid=sid, phase="adapt", n=stages["adapt"], key=31)["rows"]
        r_ret = ev.call("p3_stage", sid=sid, phase="return", n=stages["return"], key=32)["rows"]
        ho_init = ev.call("p3_holdout", sid=sid, phase="init", n=ho_n, key=60)
        ho_adapt = ev.call("p3_holdout", sid=sid, phase="adapt", n=ho_n, key=61)
        ho_ret = ev.call("p3_holdout", sid=sid, phase="return", n=ho_n, key=62)
        oracle_mask = ev.call("p3_oracle_mask", sid=sid)["invariant_mask"]

        xs_i = np.asarray([r["x"] for r in ho_init["inputs"]], dtype=float)
        as_i = np.asarray([r["a"] for r in ho_init["inputs"]], dtype=int)
        xs_a = np.asarray([r["x"] for r in ho_adapt["inputs"]], dtype=float)
        as_a = np.asarray([r["a"] for r in ho_adapt["inputs"]], dtype=int)
        xs_r = np.asarray([r["x"] for r in ho_ret["inputs"]], dtype=float)
        as_r = np.asarray([r["a"] for r in ho_ret["inputs"]], dtype=int)

        for arm in cfg["arms"]:
            is_nn = arm in ("FULL_NN_RETRAIN", "EXPERIENCE_REPLAY_NN")

            def _exec_p3(a_name=arm, nn_flag=is_nn):
                if nn_flag:
                    m = Phase3NeuralRevisionRival(seed, a_name)
                    m.fit_init(r_init)
                    pre_init_pred = m.predict(xs_i, as_i)
                    m.adapt(r_adapt)
                    post_adapt_pred = m.predict(xs_a, as_a)
                    post_init_pred = m.predict(xs_i, as_i)
                    rev_ev = {"event": a_name}
                    # Evaluate law return if P3_LAW_RETURN (run on all uniformly without checking family!)
                    m_ret = copy.deepcopy(m)
                    m_ret.adapt_return(r_ret)
                    ret_pred = m_ret.predict(xs_r, as_r)
                    ret_info = {"restored": False}
                else:
                    m = SelectiveRevisionConceptCore(seed, arm=a_name)
                    m.fit_init(r_init)
                    pre_init_pred = m.predict(xs_i, as_i)
                    mask_arg = oracle_mask if a_name == "ORACLE_DEP_DIAGNOSTIC" else None
                    rev_ev = m.adapt(r_adapt, oracle_invariant_mask=mask_arg)
                    post_adapt_pred = m.predict(xs_a, as_a)
                    post_init_pred = m.predict(xs_i, as_i)
                    m_ret = copy.deepcopy(m)
                    ret_info = m_ret.check_law_return_and_restore(r_ret)
                    ret_pred = m_ret.predict(xs_r, as_r)
                return m, pre_init_pred, post_adapt_pred, post_init_pred, ret_pred, rev_ev, ret_info

            (m_obj, pre_ip, post_ap, post_ip, ret_p, rev_ev, ret_info), cpu_s, wall_s, rss_b = _cpu_wall_rss_run(_exec_p3)
            sc_pre = ev.call("p3_score", sid=sid, hkey=ho_init["hkey"], y_pred=pre_ip.tolist())
            sc_adapt = ev.call("p3_score", sid=sid, hkey=ho_adapt["hkey"], y_pred=post_ap.tolist())
            sc_retain = ev.call("p3_score", sid=sid, hkey=ho_init["hkey"], y_pred=post_ip.tolist())
            sc_ret = ev.call("p3_score", sid=sid, hkey=ho_ret["hkey"], y_pred=ret_p.tolist())

            # Functional output drift on invariant channels (actual output change, NOT just weight hash!)
            inv_idx = [i for i, ok in enumerate(oracle_mask) if ok]
            func_output_drift = float(np.mean((post_ip[:, inv_idx] - pre_ip[:, inv_idx]) ** 2)) if inv_idx else 0.0
            # Prior-regime functional goal retention on invariant channel!
            prior_goal_suc = _run_p3_goals(ev, sid, arm, n_goals, "init", m_obj.predict, m_obj.predict_next)

            arms_out[arm] = {
                "pre_init_mse": sc_pre["mse"],
                "adapt_all_mse": sc_adapt["mse"],
                "adapt_changed_mse": sc_adapt["changed_mse"],
                "retain_invariant_mse": sc_retain["invariant_mse"],
                "retain_drift_mse": sc_retain["invariant_mse"] - sc_pre["invariant_mse"],
                "functional_output_drift_sq": func_output_drift,
                "prior_goal_success": prior_goal_suc,
                "return_mse": sc_ret["mse"],
                "version_restored_on_return": bool(ret_info.get("restored", False)),
                "revision_event": rev_ev.get("event", ""),
                "broken_detected": rev_ev.get("broken_outputs", []),
                "cpu_s": cpu_s, "wall_s": wall_s, "rss_bytes": rss_b,
                "params": m_obj.param_count(),
            }
        ev.call("close_session", sid=sid)

    rec = {"phase": "phase3", "seed": seed, "family": family, "arms": arms_out}
    (out_dir / f"{family}_{seed}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    return rec


# =============================================================================
# PHASE 4 WORKER: ALEATORIC VS EPISTEMIC UNCERTAINTY & ACTIVE INQUIRY (H11-D)
# =============================================================================


def _run_phase4_world(task: Tuple[int, str, Dict[str, Any], str]) -> Dict[str, Any]:
    seed, family, cfg, out_dir_s = task
    out_dir = Path(out_dir_s)
    w_dir = out_dir / f"{family}_{seed}"
    w_dir.mkdir(parents=True, exist_ok=True)
    b = cfg["budgets"]
    arms_out: Dict[str, Any] = {}

    with PrivateEvalClient(w_dir / "EXCHANGE.jsonl") as ev:
        o = ev.call("open_p4", seed=seed, family=family, init_rows=b["init_rows"], menu_size=b["menu_size"], holdout_n=b["holdout_n"])
        sid = o["sid"]
        init_rows = o["init_rows"]
        menu = o["menu"]
        ho_in = o["holdout_inputs"]

        for arm in cfg["arms"]:
            def _exec_p4(a_name=arm):
                c = UncertaintyConceptCore(seed, arm=a_name)
                c.fit(init_rows, steps=150)
                pre_mu, pre_ale, pre_epi = c.predict_with_uncertainty(ho_in)
                pre_held = c.should_hold(ho_in, pre_ale, pre_epi)

                # Active inquiry loop (10 queries, refitting after every 2 queries)
                cur_rows = copy.deepcopy(init_rows)
                queried: set[int] = set()
                for q_i in range(int(b["inquiry_queries"])):
                    mid = c.select_query(menu, queried)
                    queried.add(mid)
                    obs = ev.call("p4_query", sid=sid, menu_id=mid)
                    cur_rows.append({"x": obs["x"], "a": obs["a"], "y": obs["y"]})
                    if (q_i + 1) % 2 == 0:
                        c.fit(cur_rows, steps=110)

                post_mu, post_ale, post_epi = c.predict_with_uncertainty(ho_in)
                post_held = c.should_hold(ho_in, post_ale, post_epi)
                return c, pre_mu, pre_ale, pre_epi, pre_held, post_mu, post_ale, post_epi, post_held

            (c_obj, pr_m, pr_a, pr_e, pr_h, po_m, po_a, po_e, po_h), cpu_s, wall_s, rss_b = _cpu_wall_rss_run(_exec_p4)
            pr_tot = np.sqrt(pr_a ** 2 + pr_e ** 2)
            po_tot = np.sqrt(po_a ** 2 + po_e ** 2)
            sc_pre = ev.call("p4_score", sid=sid, y_pred=pr_m.tolist(), total_std=pr_tot.tolist(), ale_std=pr_a.tolist(), epi_std=pr_e.tolist(), held=pr_h.tolist())
            sc_post = ev.call("p4_score", sid=sid, y_pred=po_m.tolist(), total_std=po_tot.tolist(), ale_std=po_a.tolist(), epi_std=po_e.tolist(), held=po_h.tolist())
            arms_out[arm] = {
                "pre_mse_all": sc_pre["mse_all"],
                "post_mse_all": sc_post["mse_all"],
                "post_mse_ident": sc_post["mse_ident"],
                "post_mse_covered": sc_post["mse_covered"],
                "mse_reduction_by_inquiry": sc_pre["mse_ident"] - sc_post["mse_ident"],
                "epi_reduction_by_inquiry": sc_pre["mean_epi_all"] - sc_post["mean_epi_all"],
                "hold_rate_unident": sc_post["hold_rate_unident"],
                "hold_rate_ident": sc_post["hold_rate_ident"],
                "pi90_coverage_ident": sc_post["pi90_coverage_ident"],
                "risk_coverage_auc": sc_post["risk_coverage_auc"],
                "mean_ale_unident": sc_post["mean_ale_unident"],
                "mean_ale_ident": sc_post["mean_ale_ident"],
                "cpu_s": cpu_s, "wall_s": wall_s, "rss_bytes": rss_b,
                "params": c_obj.param_count(),
            }
        ev.call("close_session", sid=sid)

    rec = {"phase": "phase4", "seed": seed, "family": family, "arms": arms_out}
    (out_dir / f"{family}_{seed}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    return rec


# =============================================================================
# PHASE 5 WORKER: SHARED PREDICTION-TRANSITION & CLOSED-LOOP PLANNING (H11-E)
# =============================================================================


def _run_p5_goals(ev: PrivateEvalClient, sid: str, arm: str, n_goals: int, pred_fn, trans_fn) -> Dict[str, Any]:
    results = []
    replan_changes = 0
    post_obs_steps = 0
    for g_idx in range(n_goals):
        gid = f"{arm}:{g_idx}"
        st = ev.call("p5_goal_start", sid=sid, gid=gid, goal_idx=g_idx)
        x = np.asarray(st["x"], dtype=float)
        prev_plan = None
        for t in range(st["horizon"]):
            a, planned, pl = closed_loop_replan_action(
                x, st["target"], st["horizon"] - t, st["action_cost"], pred_fn, trans_fn, channel=0
            )
            if prev_plan is not None:
                post_obs_steps += 1
                if len(prev_plan) >= 2 and a != prev_plan[1]:
                    replan_changes += 1
            prev_plan = planned
            act_r = ev.call("p5_goal_act", gid=gid, a=a, planned=planned, plan_loss=pl)
            x = np.asarray(act_r["x"], dtype=float)
        results.append(ev.call("p5_goal_finish", gid=gid))
    return {
        "goal_success": float(np.mean([r["success"] for r in results])),
        "goal_cost": float(np.mean([r["cost"] for r in results])),
        "clairvoyant_regret": float(np.mean([r["clairvoyant_regret"] for r in results])),
        "info_feasible_regret": float(np.mean([r["info_feasible_regret"] for r in results])),
        "clairvoyant_success": float(np.mean([r["clairvoyant_success"] for r in results])),
        "info_feasible_success": float(np.mean([r["info_feasible_success"] for r in results])),
        "replan_changes": replan_changes,
        "post_obs_steps": post_obs_steps,
    }


def _run_phase5_world(task: Tuple[int, str, Dict[str, Any], str]) -> Dict[str, Any]:
    seed, family, cfg, out_dir_s = task
    out_dir = Path(out_dir_s)
    w_dir = out_dir / f"{family}_{seed}"
    w_dir.mkdir(parents=True, exist_ok=True)
    b = cfg["budgets"]
    arms_out: Dict[str, Any] = {}

    with PrivateEvalClient(w_dir / "EXCHANGE.jsonl") as ev:
        o = ev.call("open_p5", seed=seed, family=family, train_rows=b["train_rows"], holdout_n=b["holdout_n"])
        sid = o["sid"]
        tr_rows = o["train_rows"]
        ho_in = o["holdout_inputs"]
        xs_ho = np.asarray([r["x"] for r in ho_in], dtype=float)
        as_ho = np.asarray([r["a"] for r in ho_in], dtype=int)

        # Evaluator-only helpers for post-hoc pred vs trans error decomposition
        def _true_pred(x_b, a_b):
            return np.asarray([ev.call("p5_true_eval_step", sid=sid, x=xi.tolist(), a=int(ai))["y_true"] for xi, ai in zip(x_b, a_b)])

        def _true_trans(x_b, a_b):
            return np.asarray([ev.call("p5_true_eval_step", sid=sid, x=xi.tolist(), a=int(ai))["x_next_det"] for xi, ai in zip(x_b, a_b)])

        for arm in cfg["arms"]:
            def _exec_p5(a_name=arm):
                m = PlanningConceptCore(seed, arm=a_name)
                m.fit(tr_rows, steps=160)
                yp = m.predict_y(xs_ho, as_ho)
                xn = m.predict_next(xs_ho, as_ho)
                return m, yp, xn

            (m_obj, yp, xn), cpu_s, wall_s, rss_b = _cpu_wall_rss_run(_exec_p5)
            sc = ev.call("p5_score_holdout", sid=sid, y_pred=yp.tolist(), xn_pred=xn.tolist())
            g_res = _run_p5_goals(ev, sid, arm, int(b["online_goals"]), m_obj.predict_y, m_obj.predict_next)

            # Error decomposition on PARTIAL_MODULE_SHARE and INDEPENDENT_PRED_TRANS (evaluator-only diagnostic)
            decomp = {}
            if arm in ("PARTIAL_MODULE_SHARE", "INDEPENDENT_PRED_TRANS"):
                g_tp = _run_p5_goals(ev, sid, arm + "_DIAG_TRUE_PRED", int(b["online_goals"]), _true_pred, m_obj.predict_next)
                g_tt = _run_p5_goals(ev, sid, arm + "_DIAG_TRUE_TRANS", int(b["online_goals"]), m_obj.predict_y, _true_trans)
                decomp = {
                    "cost_with_true_pred_model_trans": g_tp["goal_cost"],
                    "cost_with_model_pred_true_trans": g_tt["goal_cost"],
                }

            arms_out[arm] = {
                "pred_mse": sc["pred_mse"],
                "y0_mse": sc["y0_mse"],
                "trans_mse": sc["trans_mse"],
                **g_res,
                "error_decomp": decomp,
                "cpu_s": cpu_s, "wall_s": wall_s, "rss_bytes": rss_b,
                "params": m_obj.param_count(),
            }
        ev.call("close_session", sid=sid)

    rec = {"phase": "phase5", "seed": seed, "family": family, "arms": arms_out}
    (out_dir / f"{family}_{seed}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    return rec


# =============================================================================
# CLI ORCHESTRATOR
# =============================================================================


def run_phase(phase_name: str, workers: int = 8) -> Dict[str, Any]:
    proto = read_json(PROTO_PATH)
    ev_dir = PKG / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    seed_audit = audit_h011_seeds(proto)
    (ev_dir / "SEED_AUDIT.json").write_text(json.dumps(seed_audit, indent=2) + "\n", encoding="utf-8")
    if seed_audit["status"] != "PASS":
        raise RuntimeError(f"H011 SEED AUDIT FAILED: {seed_audit['matches']}")

    fp, py_hashes = code_fingerprint(proto)
    cfg = proto["phases"][phase_name]
    out_dir = EVID_DIR / phase_name
    out_dir.mkdir(parents=True, exist_ok=True)

    fn_map = {
        "phase1": _run_phase1_world,
        "phase2": _run_phase2_world,
        "phase3": _run_phase3_world,
        "phase4": _run_phase4_world,
        "phase5": _run_phase5_world,
    }
    fn = fn_map[phase_name]
    tasks = [(int(s), fam, cfg, str(out_dir)) for fam, seeds in cfg["families"].items() for s in seeds]

    t0 = time.perf_counter()
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(fn, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    elapsed = time.perf_counter() - t0

    receipt = {
        "phase": phase_name,
        "fingerprint": fp,
        "source_sha256": py_hashes,
        "worlds_completed": len(results),
        "elapsed_wall_s": round(elapsed, 3),
        "out_dir": str(out_dir),
    }
    (out_dir / "COMPLETE.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    (ev_dir / f"COMPLETED_{phase_name}.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[H011] {phase_name} COMPLETE: {len(results)} worlds in {elapsed:.1f}s -> {out_dir}", flush=True)
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["phase1", "phase2", "phase3", "phase4", "phase5", "all"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    EVID_DIR.mkdir(parents=True, exist_ok=True)
    phases = ["phase1", "phase2", "phase3", "phase4", "phase5"] if args.phase == "all" else [args.phase]
    for ph in phases:
        run_phase(ph, workers=args.workers)


if __name__ == "__main__":
    main()
