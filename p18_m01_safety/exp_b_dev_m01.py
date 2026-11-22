"""Phase B-1 (2x2 Factorial Gate Experiment: Fixed-Trajectory + Closed-Loop),
Phase B-2/B-3 (5 Hard Negative Regimes + 3 Matched Positive 2D Controls), and
Section 6 (Paired Non-Regression vs Frozen M0 on Fresh Mixed 1D+2D Worlds).

Uses strictly fresh development seeds (991001..996999; 0 overlap with M0 confirmation).
CPU strictly capped at max_workers=2, 1 thread per worker.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
from statistics import mean
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p18_m0_unified.core_unified import (  # noqa: E402
    UnifiedInquiryCore,
    delapena_evalue,
    eval_model_delta,
    group_invariant_t_evalue,
)
from p18_m0_unified.runner_m0 import (  # noqa: E402
    audit_core_no_leakage,
    clopper_pearson_ci,
    _eval_heldout_mse,
    _rule_matches_spec,
    _eval_phase3_goals_unified,
)
from p18_m0_unified.worlds_m0 import (  # noqa: E402
    M0_INVARIANT_KINDS,
    M0_REAL_SHIFT_KINDS,
    M0_SHIFT_KINDS,
    M0_STRUCTURAL_SHIFT_KINDS,
    MixedRelationalWorld,
    canonical_digest,
)
from p18_m01_safety.core_m01 import M01_GATE_PRESETS, SafeUnifiedInquiryCore  # noqa: E402
from p18_m01_safety.hard_negatives_m01 import (  # noqa: E402
    HARD_NEGATIVE_KINDS,
    POSITIVE_CONTROL_KINDS,
    HardNegativeWorldM01,
    make_positive_control_world,
)

FACTORIAL_2X2 = ("T25_M016", "T50_M016", "T25_M014", "T50_M014")
B3_CANDIDATES = ("T25_M016", "T50_M014", "C2_DUAL_CONST_ONLY", "C3_SAFE_FULL")


# =====================================================================
# 1. Fixed-Trajectory vs Closed-Loop 2x2 Factorial Worker
# =====================================================================

def _eval_fixed_trajectory_seed(seed: int, steps: int = 220) -> Dict[str, Any]:
    """Collect ONE frozen M0 (T25_M016) trajectory on ADV_SELECTION_BIAS, then replay the EXACT
    same sequence of (obs, action, next_obs) through all 6 gate presets (pure gate isolation!)."""
    w = HardNegativeWorldM01(int(seed), "HN1_ADV_SELECTION_BIAS")
    ref = SafeUnifiedInquiryCore(w.WIDTH, w.ACTIONS, mode="U_FULL", gate_preset="T25_M016")
    rng = random.Random(int(seed) ^ 0xBEEFCAFE)
    obs = w.reset(unbiased=False)
    traj: List[Tuple[int, List[float], int, List[float]]] = []
    for st in range(steps):
        if st > 0 and st % 14 == 0:
            obs = w.reset(unbiased=False)
        p = ref.prepare(obs, step=st)
        d = ref.act(draw=rng.randrange(w.ACTIONS), effective_question=p["selected"])
        nxt = w.step(d["action"])
        ref.observe(nxt)
        traj.append((st, list(obs), int(d["action"]), list(nxt)))
        obs = nxt

    out: Dict[str, Any] = {"seed": int(seed)}
    for preset in (*FACTORIAL_2X2, "C2_DUAL_CONST_ONLY", "C3_SAFE_FULL"):
        c = SafeUnifiedInquiryCore(w.WIDTH, w.ACTIONS, mode="U_FULL", gate_preset=preset)
        for st, o, a, nx in traj:
            c._last_obs = list(o)
            c._last_step = st
            c._last_action = a
            c.observe(nx)
        fp_2d = sum(
            1 for r in c.memory.values()
            if r["status"] != "RETRACTED" and r["live_model"] is not None and r["live_model"]["op"] in ("PARTITION_2D", "PRODUCT_2D")
        )
        out[preset] = {
            "fp_2d": int(fp_2d > 0),
            "locks_2d": c.total_2d_locks_used,
            "pred_only": len(c.predictive_only_records),
            "abstained": len(c.abstained_records),
        }
    return out


def _closed_loop_hn_or_pos_worker(args: Tuple[str, int, str, int]) -> Dict[str, Any]:
    kind, seed, preset, steps = args
    is_pos = kind in POSITIVE_CONTROL_KINDS
    w: Any = make_positive_control_world(seed, kind) if is_pos else HardNegativeWorldM01(seed, kind)
    c = SafeUnifiedInquiryCore(w.WIDTH, w.ACTIONS, mode="U_FULL", gate_preset=preset)
    rng = random.Random(int(seed) ^ 0xBEEFCAFE)
    obs = w.reset(unbiased=False)
    for st in range(steps):
        if st > 0 and st % 14 == 0:
            obs = w.reset(unbiased=False)
        p = c.prepare(obs, step=st)
        d = c.act(draw=rng.randrange(w.ACTIONS), effective_question=p["selected"])
        obs = w.step(d["action"])
        c.observe(obs)

    active = [r for r in c.memory.values() if r["status"] != "RETRACTED" and r["live_model"] is not None]
    n_1d = sum(1 for r in active if r["live_model"]["op"] == "THRESHOLD_1D")
    n_2d = sum(1 for r in active if r["live_model"]["op"] in ("PARTITION_2D", "PRODUCT_2D"))
    res: Dict[str, Any] = {
        "kind": kind,
        "seed": int(seed),
        "preset": preset,
        "is_pos": is_pos,
        "approved_1d": int(n_1d > 0),
        "approved_2d": int(n_2d > 0),
        "pred_only_count": len(c.predictive_only_records),
        "abstained_count": len(c.abstained_records),
        "locks_1d": c.total_1d_locks_used,
        "locks_2d": c.total_2d_locks_used,
        "cand_evals": c.compute_costs["candidate_evaluations"],
        "questions": c.compute_costs["questions_generated"],
        "actions": sum(c.action_counts),
    }
    if is_pos:
        sp = w.evaluator_spec()
        cid = f"{sp['action']}:{sp['target']}"
        rec = c.memory.get(cid)
        true_pair = {int(sp["sensor_a"]), int(sp["sensor_b"])}
        ho = w.generate_heldout_splits(n_uniform_train=40, n_uniform_eval=80, n_balanced_eval=160)["balanced_eval"]
        mse = round(float(mean((c.predict_next_state(st, a)[sp["target"]] - tr[sp["target"]]) ** 2 for st, a, tr in ho)), 6)
        ok_2d = bool(
            rec is not None and rec["live_model"] is not None
            and rec["live_model"]["op"] in ("PARTITION_2D", "PRODUCT_2D")
            and {rec["live_model"]["s1"], rec["live_model"]["s2"]} == true_pair
            and mse < 0.085
        )
        res["true_2d_ok"] = int(ok_2d)
        res["heldout_mse"] = mse
    elif kind == "HN2_1D_MIMICS_2D_RESIDUAL":
        tcid = w.true_causal_1d_claim()
        rec = c.memory.get(tcid) if tcid else None
        res["true_1d_ok"] = int(rec is not None and rec["live_model"] is not None and rec["live_model"]["op"] == "THRESHOLD_1D" and int(rec["live_model"]["s1"]) == w.s_a)
    return res


# =====================================================================
# 2. Paired Non-Regression Worker (Frozen M0 vs M0.1 Candidates on MixedRelationalWorld)
# =====================================================================

def _paired_nonreg_worker(args: Tuple[str, int, Tuple[str, ...], int, int]) -> Dict[str, Any]:
    sk, seed, presets, p1_steps, p2_steps = args
    base_w = MixedRelationalWorld(int(seed), sk)
    spec = base_w.evaluator_spec()
    hA_p1 = base_w.generate_law_heldout("A", n_states=140)
    hB_p1 = base_w.generate_law_heldout("B", n_states=140)
    w_p2_ref = base_w.clone()
    w_p2_ref.trigger_phase2()
    hA_p2 = w_p2_ref.generate_law_heldout("A", n_states=140)
    hB_p2 = w_p2_ref.generate_law_heldout("B", n_states=140)
    goals_p3 = w_p2_ref.generate_post_shift_goals(n_per_law=8)

    cidA = f"{spec['lawA_p1']['action']}:{spec['lawA_p1']['target']}"
    cidB = f"{spec['lawB_p1']['action']}:{spec['lawB_p1']['target']}"
    shifted_law = spec["shifted_law"]

    rng_d = random.Random(int(seed) ^ 0x13579BDF)
    draws = [rng_d.randrange(base_w.ACTIONS) for _ in range(p1_steps + p2_steps)]

    out_arms: Dict[str, Any] = {}
    det_ok: bool | None = None
    for tag in presets:
        t0 = time.perf_counter()
        w = base_w.clone()
        core: Any = UnifiedInquiryCore(w.WIDTH, w.ACTIONS, mode="U_FULL") if tag == "FROZEN_M0" else SafeUnifiedInquiryCore(w.WIDTH, w.ACTIONS, mode="U_FULL", gate_preset=tag)
        obs = w.reset(unbiased=False)
        for st in range(p1_steps):
            if st > 0 and st % 14 == 0:
                obs = w.reset(unbiased=False)
            p = core.prepare(obs, step=st)
            d = core.act(draw=draws[st], effective_question=p["selected"])
            obs = w.step(d["action"])
            core.observe(obs)

        def _sum(cid: str):
            r = core.memory.get(cid)
            if r is None or r["status"] == "RETRACTED" or r["live_model"] is None:
                return None
            lm = r["live_model"]
            return {"op": lm["op"], "s1": lm["s1"], "s2": lm.get("s2"), "status": r["status"], "revision_id": r["revision_id"]}

        p1_mse_A = _eval_heldout_mse(core.predict_next_state, hA_p1, spec["lawA_p1"]["target"])
        p1_mse_B = _eval_heldout_mse(core.predict_next_state, hB_p1, spec["lawB_p1"]["target"])
        sA_p1, sB_p1 = _sum(cidA), _sum(cidB)
        p1_ok_A = _rule_matches_spec(sA_p1, spec["lawA_p1"], p1_mse_A)
        p1_ok_B = _rule_matches_spec(sB_p1, spec["lawB_p1"], p1_mse_B)
        p1_rev_A = sA_p1["revision_id"] if sA_p1 else 0
        p1_rev_B = sB_p1["revision_id"] if sB_p1 else 0
        p1_snaps = {
            cidA: copy.deepcopy(core.memory[cidA]["live_model"]) if cidA in core.memory else None,
            cidB: copy.deepcopy(core.memory[cidB]["live_model"]) if cidB in core.memory else None,
        }

        mid_ckpt = core.checkpoint() if tag == "C3_SAFE_FULL" else None
        mid_w = w.clone() if tag == "C3_SAFE_FULL" else None

        w.trigger_phase2()
        obs = w.reset(unbiased=False)
        for off in range(p2_steps):
            st = p1_steps + off
            if off > 0 and off % 14 == 0:
                obs = w.reset(unbiased=False)
            p = core.prepare(obs, step=st)
            d = core.act(draw=draws[st], effective_question=p["selected"])
            obs = w.step(d["action"])
            core.observe(obs)

        if tag == "C3_SAFE_FULL" and mid_ckpt is not None and mid_w is not None:
            c2 = SafeUnifiedInquiryCore.restore(mid_ckpt)
            mid_w.trigger_phase2()
            o2 = mid_w.reset(unbiased=False)
            for off in range(p2_steps):
                st = p1_steps + off
                if off > 0 and off % 14 == 0:
                    o2 = mid_w.reset(unbiased=False)
                p2 = c2.prepare(o2, step=st)
                d2 = c2.act(draw=draws[st], effective_question=p2["selected"])
                o2 = mid_w.step(d2["action"])
                c2.observe(o2)
            det_ok = canonical_digest(core.checkpoint()) == canonical_digest(c2.checkpoint())

        p2_mse_A = _eval_heldout_mse(core.predict_next_state, hA_p2, spec["lawA_p2"]["target"])
        p2_mse_B = _eval_heldout_mse(core.predict_next_state, hB_p2, spec["lawB_p2"]["target"])
        sA_p2, sB_p2 = _sum(cidA), _sum(cidB)
        p2_ok_A = _rule_matches_spec(sA_p2, spec["lawA_p2"], p2_mse_A)
        p2_ok_B = _rule_matches_spec(sB_p2, spec["lawB_p2"], p2_mse_B)
        p2_rev_A = sA_p2["revision_id"] if sA_p2 else 0
        p2_rev_B = sB_p2["revision_id"] if sB_p2 else 0

        if shifted_law == "A":
            sh_ok, sh_mse, un_p1, un_ok = p2_ok_A, p2_mse_A, p1_ok_B, p2_ok_B
            un_wret = bool(sB_p1 is not None and sB_p2 is None)
        elif shifted_law == "B":
            sh_ok, sh_mse, un_p1, un_ok = p2_ok_B, p2_mse_B, p1_ok_A, p2_ok_A
            un_wret = bool(sA_p1 is not None and sA_p2 is None)
        else:
            sh_ok, sh_mse, un_p1, un_ok = p2_ok_B, p2_mse_B, (p1_ok_A and p1_ok_B), (p2_ok_A and p2_ok_B)
            un_wret = bool((sA_p1 is not None and sA_p2 is None) or (sB_p1 is not None and sB_p2 is None))

        inv_frev = bool((p1_rev_A >= 1 and p2_rev_A > p1_rev_A) or (p1_rev_B >= 1 and p2_rev_B > p1_rev_B)) if sk in M0_INVARIANT_KINDS else False
        goals = _eval_phase3_goals_unified(core, w_p2_ref, goals_p3, cidA, cidB, shifted_law, p1_snaps, seed)
        p1_both = bool(p1_ok_A and p1_ok_B)
        p3_ok = bool(goals["ALLOW"] >= 0.75)
        joint = bool(p1_both and sh_ok and un_ok and p3_ok) if sk in M0_REAL_SHIFT_KINDS else bool(p1_both and p2_ok_A and p2_ok_B and not inv_frev and not un_wret and p3_ok)

        out_arms[tag] = {
            "p1_lawA_ok": p1_ok_A,
            "p1_lawB_ok": p1_ok_B,
            "p1_both_ok": p1_both,
            "p1_mse_B": p1_mse_B,
            "p2_shifted_recovered": sh_ok,
            "p2_shifted_mse": sh_mse,
            "p2_unaff_p1_known": un_p1,
            "p2_unaff_func_retained": bool(un_p1 and un_ok),
            "p2_unaff_wrongful_retract": bool(un_p1 and un_wret),
            "inv_false_revision": inv_frev,
            "goals": goals,
            "p3_goal_allow": goals["ALLOW"],
            "joint_success": joint,
            "cand_evals": core.compute_costs["candidate_evaluations"],
            "questions": core.compute_costs["questions_generated"],
            "memory_records": len(core.memory),
            "wall_seconds": round(time.perf_counter() - t0, 4),
        }

    return {"seed": int(seed), "shift_kind": sk, "arms": out_arms, "resume_bit_exact": det_ok}


def main() -> None:
    leak = audit_core_no_leakage(REPO_ROOT / "p18_m01_safety/core_m01.py")
    print("AST leakage audit (core_m01.py):", leak["clean"], leak["violations"], flush=True)

    # -----------------------------------------------------------------
    # PHASE B-1: 2x2 Factorial on 40 fresh ADV_SELECTION_BIAS seeds (Fixed-Traj + Closed-Loop)
    # -----------------------------------------------------------------
    sb_dev_seeds = [991001 + i for i in range(40)]
    print(f"[Phase B-1 Fixed-Traj] Running 40 fresh ADV_SELECTION_BIAS seeds across 6 gates...", flush=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        fixed_rows = list(pool.map(_eval_fixed_trajectory_seed, sb_dev_seeds))

    fixed_summary: Dict[str, Any] = {}
    for preset in (*FACTORIAL_2X2, "C2_DUAL_CONST_ONLY", "C3_SAFE_FULL"):
        k_fp = sum(r[preset]["fp_2d"] for r in fixed_rows)
        fixed_summary[preset] = {
            "n_worlds": len(fixed_rows),
            "fp_2d_worlds": k_fp,
            "fp_2d_rate": round(k_fp / len(fixed_rows), 5),
            "mean_locks_2d": round(mean(r[preset]["locks_2d"] for r in fixed_rows), 2),
            "mean_pred_only_demoted": round(mean(r[preset]["pred_only"] for r in fixed_rows), 2),
        }

    print(f"[Phase B-1 Closed-Loop] Running 40 ADV_SELECTION_BIAS x 6 gates + 30 Positive 2D x 6 gates...", flush=True)
    cl_tasks = [
        ("HN1_ADV_SELECTION_BIAS", s, pr, 220)
        for pr in (*FACTORIAL_2X2, "C2_DUAL_CONST_ONLY", "C3_SAFE_FULL")
        for s in sb_dev_seeds
    ] + [
        (pk, 992001 + pi * 20 + j, pr, 260)
        for pr in (*FACTORIAL_2X2, "C2_DUAL_CONST_ONLY", "C3_SAFE_FULL")
        for pi, pk in enumerate(POSITIVE_CONTROL_KINDS)
        for j in range(10)
    ]
    with ProcessPoolExecutor(max_workers=2) as pool:
        cl_rows = list(pool.map(_closed_loop_hn_or_pos_worker, cl_tasks))

    cl_2x2_summary: Dict[str, Any] = {}
    for pr in (*FACTORIAL_2X2, "C2_DUAL_CONST_ONLY", "C3_SAFE_FULL"):
        sb_sub = [r for r in cl_rows if r["preset"] == pr and r["kind"] == "HN1_ADV_SELECTION_BIAS"]
        pos_sub = [r for r in cl_rows if r["preset"] == pr and r["is_pos"]]
        xor_sub = [r for r in pos_sub if r["kind"] == "POS_XOR"]
        cl_2x2_summary[pr] = {
            "sb_fp_2d_worlds": sum(r["approved_2d"] for r in sb_sub),
            "sb_fp_2d_rate": round(mean(r["approved_2d"] for r in sb_sub), 5),
            "sb_mean_locks_2d": round(mean(r["locks_2d"] for r in sb_sub), 2),
            "sb_mean_evals": round(mean(r["cand_evals"] for r in sb_sub), 1),
            "sb_pred_only_mean": round(mean(r["pred_only_count"] for r in sb_sub), 2),
            "pos_true_2d_rate": round(mean(r["true_2d_ok"] for r in pos_sub), 4),
            "pos_xor_true_2d_rate": round(mean(r["true_2d_ok"] for r in xor_sub), 4),
            "pos_mean_mse": round(mean(r["heldout_mse"] for r in pos_sub), 5),
        }

    # Exact 2x2 factorial main effects & interaction on Closed-Loop ADV_SELECTION_BIAS FP rate
    r_25_16 = cl_2x2_summary["T25_M016"]["sb_fp_2d_rate"]
    r_50_16 = cl_2x2_summary["T50_M016"]["sb_fp_2d_rate"]
    r_25_14 = cl_2x2_summary["T25_M014"]["sb_fp_2d_rate"]
    r_50_14 = cl_2x2_summary["T50_M014"]["sb_fp_2d_rate"]
    factorial_effects = {
        "main_effect_T50_minus_T25": round(0.5 * ((r_50_16 - r_25_16) + (r_50_14 - r_25_14)), 5),
        "main_effect_M014_minus_M016": round(0.5 * ((r_25_14 - r_25_16) + (r_50_14 - r_50_16)), 5),
        "interaction_T_x_M": round((r_50_14 - r_50_16) - (r_25_14 - r_25_16), 5),
    }

    # -----------------------------------------------------------------
    # PHASE B-2 / B-3: Remaining 4 Hard Negatives (4 x 20 = 80w) x 4 B-3 candidates
    # -----------------------------------------------------------------
    print("[Phase B-2/B-3] Running 4 additional Hard Negatives (20w each = 80w) x 4 candidates...", flush=True)
    hn_tasks = [
        (hk, 993001 + hi * 40 + j, pr, 220)
        for pr in B3_CANDIDATES
        for hi, hk in enumerate(HARD_NEGATIVE_KINDS[1:])
        for j in range(20)
    ]
    with ProcessPoolExecutor(max_workers=2) as pool:
        hn_rows = list(pool.map(_closed_loop_hn_or_pos_worker, hn_tasks))

    hn_summary: Dict[str, Any] = {}
    for hk in HARD_NEGATIVE_KINDS:
        hn_summary[hk] = {}
        for pr in B3_CANDIDATES:
            sub = [r for r in cl_rows if r["kind"] == hk and r["preset"] == pr] if hk == "HN1_ADV_SELECTION_BIAS" else [r for r in hn_rows if r["kind"] == hk and r["preset"] == pr]
            d_h: Dict[str, Any] = {
                "n_worlds": len(sub),
                "fp_2d_worlds": sum(r["approved_2d"] for r in sub),
                "fp_2d_rate": round(mean(r["approved_2d"] for r in sub), 5),
                "fp_1d_worlds": sum(r["approved_1d"] for r in sub),
                "pred_only_worlds": sum(1 for r in sub if r["pred_only_count"] > 0),
                "mean_locks_2d": round(mean(r["locks_2d"] for r in sub), 2),
                "mean_evals": round(mean(r["cand_evals"] for r in sub), 1),
                "mean_questions": round(mean(r["questions"] for r in sub), 1),
            }
            if hk == "HN2_1D_MIMICS_2D_RESIDUAL":
                d_h["true_1d_ok_rate"] = round(mean(r["true_1d_ok"] for r in sub), 4)
            hn_summary[hk][pr] = d_h

    # -----------------------------------------------------------------
    # SECTION 6: Paired Non-Regression vs Frozen M0 on 28 Fresh Mixed 1D+2D Worlds
    # -----------------------------------------------------------------
    print("[Section 6 Non-Regression] Running 28 fresh Mixed 1D+2D worlds: FROZEN_M0 vs T50_M014 vs C2_DUAL_CONST_ONLY vs C3_SAFE_FULL...", flush=True)
    nr_presets = ("FROZEN_M0", "T50_M014", "C2_DUAL_CONST_ONLY", "C3_SAFE_FULL")
    nr_tasks = [
        (sk, 995001 + i * 20 + j, nr_presets, 320, 220)
        for i, sk in enumerate(M0_SHIFT_KINDS)
        for j in range(4)
    ]
    with ProcessPoolExecutor(max_workers=2) as pool:
        nr_rows = list(pool.map(_paired_nonreg_worker, nr_tasks))

    sh_nr = [r for r in nr_rows if r["shift_kind"] in M0_REAL_SHIFT_KINDS]
    st_nr = [r for r in nr_rows if r["shift_kind"] in M0_STRUCTURAL_SHIFT_KINDS]
    inv_nr = [r for r in nr_rows if r["shift_kind"] in M0_INVARIANT_KINDS]
    nonreg_summary: Dict[str, Any] = {}
    for tag in nr_presets:
        ad = [r["arms"][tag] for r in nr_rows]
        sd = [r["arms"][tag] for r in sh_nr]
        std = [r["arms"][tag] for r in st_nr]
        ivd = [r["arms"][tag] for r in inv_nr]
        uk = [d for d in sd if d["p2_unaff_p1_known"]]
        nonreg_summary[tag] = {
            "p1_lawA_1d_rate": round(mean(float(d["p1_lawA_ok"]) for d in ad), 4),
            "p1_lawB_2d_rate": round(mean(float(d["p1_lawB_ok"]) for d in ad), 4),
            "p1_both_rate": round(mean(float(d["p1_both_ok"]) for d in ad), 4),
            "p2_shifted_recovery": round(mean(float(d["p2_shifted_recovered"]) for d in sd), 4),
            "p2_structural_recovery": round(mean(float(d["p2_shifted_recovered"]) for d in std), 4),
            "p2_shifted_mse": round(mean(d["p2_shifted_mse"] for d in sd), 5),
            "unaff_cond_retention": round(mean(float(d["p2_unaff_func_retained"]) for d in uk), 4) if uk else None,
            "unaff_all_world_retention": round(mean(float(d["p2_unaff_func_retained"]) for d in sd), 4),
            "inv_false_revision_rate": round(mean(float(d["inv_false_revision"]) for d in ivd), 4),
            "p3_goal_allow": round(mean(d["p3_goal_allow"] for d in ad), 4),
            "joint_success": round(mean(float(d["joint_success"]) for d in ad), 4),
            "mean_cand_evals": round(mean(d["cand_evals"] for d in ad), 1),
            "mean_questions": round(mean(d["questions"] for d in ad), 1),
            "mean_cpu_seconds": round(mean(d["wall_seconds"] for d in ad), 4),
        }

    out = {
        "schema": "pm_p18_m01_phase_b_dev_v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "leakage_audit": leak,
        "phase_b1_fixed_trajectory_40w": fixed_summary,
        "phase_b1_closed_loop_40sb_30pos": cl_2x2_summary,
        "phase_b1_2x2_factorial_effects": factorial_effects,
        "phase_b2_b3_hard_negatives_5x": hn_summary,
        "section6_paired_nonregression_28w": {
            "all_resume_bit_exact": all(r["resume_bit_exact"] for r in nr_rows),
            "summary_by_arm": nonreg_summary,
        },
    }
    out_path = REPO_ROOT / "p18_m01_safety/artifacts/phase_b_dev_m01_v2.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("\n=== PHASE B-1: 2x2 FACTORIAL (40 ADV_SELECTION_BIAS + 30 POS 2D) ===")
    print("  [Fixed-Traj]  ", {k: (v["fp_2d_worlds"], v["fp_2d_rate"], v["mean_pred_only_demoted"]) for k, v in fixed_summary.items()})
    print("  [Closed-Loop] ")
    for pr, d in cl_2x2_summary.items():
        print(f"    {pr:20s} SB_FP={d['sb_fp_2d_worlds']:2d}/40 ({d['sb_fp_2d_rate']:.3f}) Locks={d['sb_mean_locks_2d']:.2f} PredOnly={d['sb_pred_only_mean']:.2f} | POS_2D={d['pos_true_2d_rate']:.3f} XOR={d['pos_xor_true_2d_rate']:.3f} MSE={d['pos_mean_mse']:.4f}")
    print("  [2x2 Effects] ", factorial_effects)

    print("\n=== PHASE B-2/B-3: ALL 5 HARD NEGATIVES (FP_2D / n_worlds, PredOnly) ===")
    for hk in HARD_NEGATIVE_KINDS:
        parts = []
        for pr in B3_CANDIDATES:
            d = hn_summary[hk][pr]
            extra = f",1D_ok={d['true_1d_ok_rate']:.2f}" if "true_1d_ok_rate" in d else ""
            parts.append(f"{pr}={d['fp_2d_worlds']}/{d['n_worlds']}(PO={d['pred_only_worlds']}{extra})")
        print(f"  {hk:30s} " + " | ".join(parts))

    print("\n=== SECTION 6: PAIRED NON-REGRESSION vs FROZEN M0 (28 FRESH MIXED WORLDS) ===")
    print("  C3_SAFE_FULL resume bit-exact:", all(r["resume_bit_exact"] for r in nr_rows))
    for tag, d in nonreg_summary.items():
        print(
            f"  {tag:14s} Both={d['p1_both_rate']:.3f} (2D={d['p1_lawB_2d_rate']:.3f}) ShRec={d['p2_shifted_recovery']:.3f} "
            f"StRec={d['p2_structural_recovery']:.3f} ShMSE={d['p2_shifted_mse']:.4f} UnCondR={d['unaff_cond_retention']} "
            f"InvFRev={d['inv_false_revision_rate']:.3f} Goal={d['p3_goal_allow']:.3f} JOINT={d['joint_success']:.3f} CPU={d['mean_cpu_seconds']:.2f}s"
        )


if __name__ == "__main__":
    main()
