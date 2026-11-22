"""Unified Runner, Causal Goal Interventions (ALLOW / DROP_REVISED / REPLACE_STALE /
BLOCK_UNAFFECTED / SHUFFLE), JointSuccess Computation, AST Leakage Auditor, and
Null/AdvNull Evaluator for P18-M0.

CPU budget strictly capped at max_workers <= 2, 1 thread per worker.
"""

from __future__ import annotations

import ast
from concurrent.futures import ProcessPoolExecutor
import copy
from hashlib import sha256
import os
from pathlib import Path
import random
from statistics import mean
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from scipy import stats

from p18_v9_e2.e2_world import E2_ADVERSARIAL_REGIMES, E2AdversarialNullWorld, E2World
from p18_m0_unified.baselines_m0 import DualExpertAdapter, V8OnlyAdapter, V9E2OnlyAdapter
from p18_m0_unified.core_unified import UNIFIED_MODES, UnifiedInquiryCore
from p18_m0_unified.worlds_m0 import (
    M0_INVARIANT_KINDS,
    M0_REAL_SHIFT_KINDS,
    M0_SHIFT_KINDS,
    M0_STRUCTURAL_SHIFT_KINDS,
    MixedRelationalWorld,
    canonical_digest,
)

ALL_M0_ARMS = (
    "U_FULL",
    "V8_ONLY",
    "V9_E2_ONLY",
    "U_DUAL_EXPERT",
    "U_NO_STRUCTURAL_REVISION",
    "U_PARAM_ONLY",
    "U_NO_2D_SYNTHESIS",
    "U_QGEN_REUSE_OFF",
    "U_NO_MEMORY_REUSE",
)

PRIMARY_CONFIRM_ARMS = (
    "U_FULL",
    "V8_ONLY",
    "V9_E2_ONLY",
    "U_DUAL_EXPERT",
    "U_NO_STRUCTURAL_REVISION",
    "U_PARAM_ONLY",
    "U_NO_2D_SYNTHESIS",
)


def sha_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return round(lo, 4), round(hi, 4)


def audit_core_no_leakage(path: Path) -> Dict[str, Any]:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    forbidden_mods = ("worlds_m0", "e2_world", "worlds_v10", "evaluator", "baselines_m0", "confirmation")
    forbidden_names = (
        "shift_kind", "shifted_law", "lawA_p1", "lawA_p2", "lawB_p1", "lawB_p2",
        "evaluator_spec", "eval_hidden_law_m0", "trigger_phase2",
    )
    violations: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if any(f in a.name for f in forbidden_mods):
                    violations.append(f"import:{a.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(f in mod for f in forbidden_mods):
                violations.append(f"from:{mod}")
        elif isinstance(node, ast.Name) and node.id in forbidden_names:
            violations.append(f"name:{node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in forbidden_names:
            violations.append(f"attr:{node.attr}")
    return {"file": path.name, "sha256": sha_file(path), "clean": len(violations) == 0, "violations": violations}


def _eval_heldout_mse(predict_fn, heldout: Sequence[Tuple[List[float], int, List[float]]], target: int) -> float:
    return round(float(mean((predict_fn(st, a)[target] - tr[target]) ** 2 for st, a, tr in heldout)), 6)


def _rule_matches_spec(summary: Optional[Dict[str, Any]], spec_d: Dict[str, Any], mse: float) -> bool:
    if summary is None or mse >= 0.085:
        return False
    if spec_d["kind"] == "THRESHOLD_1D":
        return summary["op"] == "THRESHOLD_1D" and int(summary["s1"]) == int(spec_d["sensor_a"])
    true_pair = {int(spec_d["sensor_a"]), int(spec_d["sensor_b"])}
    return summary["op"] in ("PARTITION_2D", "PRODUCT_2D") and {summary["s1"], summary["s2"]} == true_pair


def _eval_phase3_goals_unified(
    core: UnifiedInquiryCore,
    world_p2: MixedRelationalWorld,
    goals_by_law: Dict[str, List[Dict[str, Any]]],
    cid_A: str,
    cid_B: str,
    shifted_law: str,
    p1_snapshots: Dict[str, Optional[Dict[str, Any]]],
    seed: int,
) -> Dict[str, float]:
    """Evaluate Phase-3 unseen goals under 5 causal reuse interventions:
      - ALLOW: live post-P2 unified memory
      - DROP_REVISED: drop the shifted law's live model (keep unaffected!)
      - REPLACE_STALE: replace shifted law's live model with its pre-shift P1 snapshot!
      - BLOCK_UNAFFECTED: drop the unaffected law's live model (keep shifted!)
      - SHUFFLE: randomly permute sensor indices inside all live models!
    """
    cid_sh = cid_A if shifted_law == "A" else (cid_B if shifted_law == "B" else cid_B)
    cid_un = cid_B if shifted_law == "A" else cid_A

    # Build shuffled override models deterministically
    rng_sh = random.Random(int(seed) ^ 0x99887766)
    shuf_models: Dict[str, Optional[Dict[str, Any]]] = {}
    for cid, rec in core.memory.items():
        if rec["live_model"] is not None:
            m = copy.deepcopy(rec["live_model"])
            perm = list(range(core.width))
            rng_sh.shuffle(perm)
            m["s1"] = perm[int(m["s1"])]
            if "s2" in m and m["s2"] is not None:
                m["s2"] = perm[int(m["s2"])]
                if m["s2"] == m["s1"]:
                    m["s2"] = (m["s1"] + 1) % core.width
            shuf_models[cid] = m

    overrides: Dict[str, Optional[Dict[str, Optional[Dict[str, Any]]]]] = {
        "ALLOW": None,
        "DROP_REVISED": {cid_sh: None},
        "REPLACE_STALE": {cid_sh: copy.deepcopy(p1_snapshots.get(cid_sh))},
        "BLOCK_UNAFFECTED": {cid_un: None},
        "SHUFFLE": shuf_models,
    }

    all_tasks = list(goals_by_law["A"]) + list(goals_by_law["B"])
    out: Dict[str, float] = {}
    for mode, ov in overrides.items():
        wins_all = 0
        wins_sh = 0
        wins_un = 0
        n_sh = 0
        n_un = 0
        for g in all_tasks:
            st = list(g["init_state"])
            tgt = int(g["target_sensor"])
            dsgn = int(g["desired_sign"])
            md = float(g["min_delta"])
            ok = False
            for h_step in range(int(g["horizon"])):
                act = core.plan_goal_action(
                    st, tgt, dsgn, md, horizon=int(g["horizon"]) - h_step,
                    override_models=ov,
                    record_reuse_step=10000 + h_step if mode == "ALLOW" else None,
                )
                nxt = world_p2.deterministic_next_state(st, act)
                if dsgn * (nxt[tgt] - world_p2.decay_alpha * st[tgt]) >= md:
                    ok = True
                    break
                st = nxt
            wins_all += int(ok)
            if g["is_shifted_law"]:
                n_sh += 1
                wins_sh += int(ok)
            else:
                n_un += 1
                wins_un += int(ok)
        out[mode] = round(wins_all / max(1, len(all_tasks)), 4)
        if mode == "ALLOW":
            out["ALLOW_SHIFTED_LAW"] = round(wins_sh / max(1, n_sh), 4) if n_sh else out[mode]
            out["ALLOW_UNAFFECTED_LAW"] = round(wins_un / max(1, n_un), 4) if n_un else out[mode]
        elif mode == "REPLACE_STALE":
            out["REPLACE_STALE_SHIFTED_LAW"] = round(wins_sh / max(1, n_sh), 4) if n_sh else out[mode]
        elif mode == "DROP_REVISED":
            out["DROP_REVISED_SHIFTED_LAW"] = round(wins_sh / max(1, n_sh), 4) if n_sh else out[mode]
        elif mode == "BLOCK_UNAFFECTED":
            out["BLOCK_UNAFFECTED_LAW"] = round(wins_un / max(1, n_un), 4) if n_un else out[mode]
    return out


def _eval_phase3_goals_adapter(adapter, world_p2: MixedRelationalWorld, goals_by_law: Dict[str, List[Dict[str, Any]]]) -> Dict[str, float]:
    all_tasks = list(goals_by_law["A"]) + list(goals_by_law["B"])
    wins_all = wins_sh = wins_un = n_sh = n_un = 0
    for g in all_tasks:
        st = list(g["init_state"])
        tgt = int(g["target_sensor"])
        dsgn = int(g["desired_sign"])
        md = float(g["min_delta"])
        ok = False
        for h_step in range(int(g["horizon"])):
            act = adapter.plan_goal_action(st, tgt, dsgn, md, horizon=int(g["horizon"]) - h_step)
            nxt = world_p2.deterministic_next_state(st, act)
            if dsgn * (nxt[tgt] - world_p2.decay_alpha * st[tgt]) >= md:
                ok = True
                break
            st = nxt
        wins_all += int(ok)
        if g["is_shifted_law"]:
            n_sh += 1
            wins_sh += int(ok)
        else:
            n_un += 1
            wins_un += int(ok)
    return {
        "ALLOW": round(wins_all / max(1, len(all_tasks)), 4),
        "ALLOW_SHIFTED_LAW": round(wins_sh / max(1, n_sh), 4) if n_sh else round(wins_all / max(1, len(all_tasks)), 4),
        "ALLOW_UNAFFECTED_LAW": round(wins_un / max(1, n_un), 4) if n_un else round(wins_all / max(1, len(all_tasks)), 4),
    }


def run_single_m0_world(
    seed: int,
    shift_kind: str,
    *,
    conflict_mode: str = "SHARED_SENSOR",
    pair_mode: str = "1D_PLUS_2D",
    decay_alpha: float = 0.85,
    obs_noise_std: float = 0.015,
    init_bias_mode: str = "BIASED_LOW",
    p1_steps: int = 340,
    p2_steps: int = 240,
    reset_every: int = 14,
    arms: Sequence[str] = ALL_M0_ARMS,
    cutoff_strategy: str = "ADAPTIVE_BUDGET",
) -> Dict[str, Any]:
    base_world = MixedRelationalWorld(
        seed, shift_kind,
        conflict_mode=conflict_mode, pair_mode=pair_mode,
        decay_alpha=decay_alpha, obs_noise_std=obs_noise_std, init_bias_mode=init_bias_mode,
    )
    spec = base_world.evaluator_spec()
    hA_p1 = base_world.generate_law_heldout("A", n_states=140)
    hB_p1 = base_world.generate_law_heldout("B", n_states=140)

    w_p2_ref = base_world.clone()
    w_p2_ref.trigger_phase2()
    hA_p2 = w_p2_ref.generate_law_heldout("A", n_states=140)
    hB_p2 = w_p2_ref.generate_law_heldout("B", n_states=140)
    goals_p3 = w_p2_ref.generate_post_shift_goals(n_per_law=8)

    cidA = f"{spec['lawA_p1']['action']}:{spec['lawA_p1']['target']}"
    cidB = f"{spec['lawB_p1']['action']}:{spec['lawB_p1']['target']}"
    shifted_law = spec["shifted_law"]

    tot_steps = p1_steps + p2_steps
    draw_rng = random.Random(int(seed) ^ 0x13579BDF)
    draws = [draw_rng.randrange(base_world.ACTIONS) for _ in range(tot_steps)]

    arm_res: Dict[str, Any] = {}
    det_resume_ok: Optional[bool] = None

    for arm in arms:
        t0_arm = time.perf_counter()
        w = base_world.clone()
        is_unified = arm in UNIFIED_MODES
        if is_unified:
            core: Any = UnifiedInquiryCore(w.WIDTH, w.ACTIONS, mode=arm, cutoff_strategy=cutoff_strategy)
        elif arm == "V8_ONLY":
            core = V8OnlyAdapter(w.WIDTH, w.ACTIONS)
        elif arm == "V9_E2_ONLY":
            core = V9E2OnlyAdapter(w.WIDTH, w.ACTIONS)
        elif arm == "U_DUAL_EXPERT":
            core = DualExpertAdapter(w.WIDTH, w.ACTIONS)
        else:
            raise ValueError(f"unknown arm: {arm}")

        obs = w.reset(unbiased=False)
        disc_step_A: Optional[int] = None
        disc_step_B: Optional[int] = None

        # --- Phase 1: Concurrent 1D + 2D Discovery ---
        for st in range(p1_steps):
            if st > 0 and st % reset_every == 0:
                obs = w.reset(unbiased=False)
            if is_unified:
                prep = core.prepare(obs, step=st)
                dec = core.act(draw=draws[st], effective_question=prep["selected"])
                obs = w.step(dec["action"])
                core.observe(obs)
                if disc_step_A is None and cidA in core.memory:
                    disc_step_A = st
                if disc_step_B is None and cidB in core.memory:
                    disc_step_B = st
            else:
                act = core.step_select_action(obs, st, draws[st])
                obs = w.step(act)
                core.step_observe(obs)
                if disc_step_A is None and core.get_claim_summary(cidA) is not None:
                    disc_step_A = st
                if disc_step_B is None and core.get_claim_summary(cidB) is not None:
                    disc_step_B = st

        def _sum_claim(cid: str) -> Optional[Dict[str, Any]]:
            if is_unified:
                rec = core.memory.get(cid)
                if rec is None or rec["status"] == "RETRACTED" or rec["live_model"] is None:
                    return None
                lm = rec["live_model"]
                return {"op": lm["op"], "s1": lm["s1"], "s2": lm.get("s2"), "status": rec["status"], "revision_id": rec["revision_id"]}
            return core.get_claim_summary(cid)

        p1_mse_A = _eval_heldout_mse(core.predict_next_state, hA_p1, spec["lawA_p1"]["target"])
        p1_mse_B = _eval_heldout_mse(core.predict_next_state, hB_p1, spec["lawB_p1"]["target"])
        sA_p1 = _sum_claim(cidA)
        sB_p1 = _sum_claim(cidB)
        p1_ok_A = _rule_matches_spec(sA_p1, spec["lawA_p1"], p1_mse_A)
        p1_ok_B = _rule_matches_spec(sB_p1, spec["lawB_p1"], p1_mse_B)
        p1_rev_A = sA_p1["revision_id"] if sA_p1 else 0
        p1_rev_B = sB_p1["revision_id"] if sB_p1 else 0

        p1_snapshots = {
            cidA: copy.deepcopy(core.memory[cidA]["live_model"]) if (is_unified and cidA in core.memory) else None,
            cidB: copy.deepcopy(core.memory[cidB]["live_model"]) if (is_unified and cidB in core.memory) else None,
        }

        # Bit-exact resume check on U_FULL right before Phase 2
        mid_ckpt = core.checkpoint() if arm == "U_FULL" else None
        mid_w = w.clone() if arm == "U_FULL" else None

        # --- Phase 2: Selective Regime Shift (Core NOT notified!) ---
        w.trigger_phase2()
        obs = w.reset(unbiased=False)
        first_rev_off_sh: Optional[int] = None
        ce_detected_sh = False
        ce_detected_un = False
        cid_sh = cidA if shifted_law == "A" else (cidB if shifted_law == "B" else None)
        cid_un = cidB if shifted_law == "A" else (cidA if shifted_law == "B" else None)

        for off in range(p2_steps):
            st = p1_steps + off
            if off > 0 and off % reset_every == 0:
                obs = w.reset(unbiased=False)
            if is_unified:
                prep = core.prepare(obs, step=st)
                dec = core.act(draw=draws[st], effective_question=prep["selected"])
                obs = w.step(dec["action"])
                u = core.observe(obs)
                for ev in u["updates"]:
                    if cid_sh and ev.get("claim") == cid_sh:
                        if ev["event"] == "CONTESTED":
                            ce_detected_sh = True
                        if ev["event"] == "REVISED" and first_rev_off_sh is None:
                            first_rev_off_sh = off
                    if cid_un and ev.get("claim") == cid_un and ev["event"] == "CONTESTED":
                        ce_detected_un = True
            else:
                act = core.step_select_action(obs, st, draws[st])
                obs = w.step(act)
                core.step_observe(obs)
                if cid_sh and first_rev_off_sh is None:
                    sc = _sum_claim(cid_sh)
                    prev_r = p1_rev_A if shifted_law == "A" else p1_rev_B
                    if sc and sc["revision_id"] > prev_r:
                        first_rev_off_sh = off

        if arm == "U_FULL" and mid_ckpt is not None and mid_w is not None:
            c2 = UnifiedInquiryCore.restore(mid_ckpt)
            mid_w.trigger_phase2()
            o2 = mid_w.reset(unbiased=False)
            for off in range(p2_steps):
                st = p1_steps + off
                if off > 0 and off % reset_every == 0:
                    o2 = mid_w.reset(unbiased=False)
                p2 = c2.prepare(o2, step=st)
                d2 = c2.act(draw=draws[st], effective_question=p2["selected"])
                o2 = mid_w.step(d2["action"])
                c2.observe(o2)
            det_resume_ok = (canonical_digest(core.checkpoint()) == canonical_digest(c2.checkpoint()))

        p2_mse_A = _eval_heldout_mse(core.predict_next_state, hA_p2, spec["lawA_p2"]["target"])
        p2_mse_B = _eval_heldout_mse(core.predict_next_state, hB_p2, spec["lawB_p2"]["target"])
        sA_p2 = _sum_claim(cidA)
        sB_p2 = _sum_claim(cidB)
        p2_ok_A = _rule_matches_spec(sA_p2, spec["lawA_p2"], p2_mse_A)
        p2_ok_B = _rule_matches_spec(sB_p2, spec["lawB_p2"], p2_mse_B)
        p2_rev_A = sA_p2["revision_id"] if sA_p2 else 0
        p2_rev_B = sB_p2["revision_id"] if sB_p2 else 0

        # Shifted vs Unaffected metrics
        if shifted_law == "A":
            sh_p1_ok, sh_p2_ok, sh_p2_mse = p1_ok_A, p2_ok_A, p2_mse_A
            un_p1_ok, un_p2_ok, un_p2_mse = p1_ok_B, p2_ok_B, p2_mse_B
            un_rev_changed = (p2_rev_B != p1_rev_B)
            un_retracted = (sB_p1 is not None and sB_p2 is None)
        elif shifted_law == "B":
            sh_p1_ok, sh_p2_ok, sh_p2_mse = p1_ok_B, p2_ok_B, p2_mse_B
            un_p1_ok, un_p2_ok, un_p2_mse = p1_ok_A, p2_ok_A, p2_mse_A
            un_rev_changed = (p2_rev_A != p1_rev_A)
            un_retracted = (sA_p1 is not None and sA_p2 is None)
        else:
            # NO_SHIFT / NOISE_SHIFT_ONLY: BOTH laws are unaffected!
            sh_p1_ok, sh_p2_ok, sh_p2_mse = p1_ok_B, p2_ok_B, p2_mse_B
            un_p1_ok = p1_ok_A and p1_ok_B
            un_p2_ok = p2_ok_A and p2_ok_B
            un_p2_mse = round(0.5 * (p2_mse_A + p2_mse_B), 6)
            un_rev_changed = (p2_rev_A != p1_rev_A) or (p2_rev_B != p1_rev_B)
            un_retracted = (sA_p1 is not None and sA_p2 is None) or (sB_p1 is not None and sB_p2 is None)

        # False alarms on invariant regimes (ONLY count already-approved P1 rules needlessly revised in P2!)
        inv_false_revision = bool(
            (p1_rev_A >= 1 and p2_rev_A > p1_rev_A) or (p1_rev_B >= 1 and p2_rev_B > p1_rev_B)
        ) if shift_kind in M0_INVARIANT_KINDS else False
        inv_false_retraction = bool(un_retracted) if shift_kind in M0_INVARIANT_KINDS else False

        # --- Phase 3: Unseen Goals + Causal Reuse Interventions ---
        if is_unified:
            goals = _eval_phase3_goals_unified(core, w_p2_ref, goals_p3, cidA, cidB, shifted_law, p1_snapshots, seed)
            costs = {
                "candidate_evaluations": int(core.compute_costs["candidate_evaluations"]),
                "questions_generated": int(core.compute_costs["questions_generated"]),
                "qgen_prior_law_refs": int(core.compute_costs["qgen_prior_law_refs"]),
                "steering_actions_taken": int(core.compute_costs["steering_actions_taken"]),
                "memory_records": len(core.memory),
                "locks_total": int(core.total_1d_locks_used + core.total_2d_locks_used + core.total_rev_locks_used),
                "local_calibrations": int(core.local_calibrations),
                "wall_seconds": round(time.perf_counter() - t0_arm, 4),
            }
            # Count unique question trigger diversity for QGEN diagnosis
            q_trigs = {e["trigger_type"] for e in core.qgen_trace}
            q_diversity = len(q_trigs)
        else:
            goals = _eval_phase3_goals_adapter(core, w_p2_ref, goals_p3)
            costs = {**core.cost_summary(), "wall_seconds": round(time.perf_counter() - t0_arm, 4)}
            q_diversity = 0

        # --- H-JOINT: Strict JointSuccess over ALL eligible worlds! ---
        # P1 accurate 1D+2D approval AND P2 shifted recovery AND unaffected retention AND post-shift goal >= 0.75!
        p1_both_ok = bool(p1_ok_A and p1_ok_B)
        p3_goal_ok = bool(goals["ALLOW"] >= 0.75)
        if shift_kind in M0_REAL_SHIFT_KINDS:
            joint_success = bool(p1_both_ok and sh_p2_ok and un_p2_ok and p3_goal_ok)
        else:
            joint_success = bool(p1_both_ok and p2_ok_A and p2_ok_B and (not inv_false_revision) and (not inv_false_retraction) and p3_goal_ok)

        # Count spurious unrelated claims
        valid_cids = {cidA, cidB}
        if is_unified:
            fp_unrel = sum(1 for k, r in core.memory.items() if k not in valid_cids and r["status"] != "RETRACTED")
        elif arm == "V8_ONLY":
            fp_unrel = sum(1 for k, r in core.core.knowledge.items() if k not in valid_cids and r.get("status") != "RETRACTED")
        elif arm == "V9_E2_ONLY":
            fp_unrel = sum(1 for k in core.core.knowledge if k not in valid_cids)
        else:
            fp_unrel = sum(1 for k in (set(core.v8.knowledge) | set(core.v9.knowledge)) if k not in valid_cids)

        arm_res[arm] = {
            "p1_lawA_ok": p1_ok_A,
            "p1_lawB_ok": p1_ok_B,
            "p1_both_ok": p1_both_ok,
            "p1_mse_A": p1_mse_A,
            "p1_mse_B": p1_mse_B,
            "p1_disc_step_A": disc_step_A,
            "p1_disc_step_B": disc_step_B,
            "p2_lawA_ok": p2_ok_A,
            "p2_lawB_ok": p2_ok_B,
            "p2_mse_A": p2_mse_A,
            "p2_mse_B": p2_mse_B,
            "p2_shifted_recovered": sh_p2_ok,
            "p2_shifted_mse": sh_p2_mse,
            "p2_shifted_ce_detected": ce_detected_sh,
            "p2_shifted_rev_latency": first_rev_off_sh,
            "p2_unaff_p1_known": un_p1_ok,
            "p2_unaff_func_retained": bool(un_p1_ok and un_p2_ok),
            "p2_unaff_retained_no_rev": bool(un_p1_ok and un_p2_ok and not un_rev_changed),
            "p2_unaff_unnecessary_rev": bool(un_p1_ok and un_rev_changed and not un_retracted),
            "p2_unaff_wrongful_retract": bool(un_p1_ok and un_retracted),
            "p2_unaff_mse": un_p2_mse,
            "inv_false_revision": inv_false_revision,
            "inv_false_retraction": inv_false_retraction,
            "goals": goals,
            "p3_goal_allow": goals["ALLOW"],
            "p3_goal_ok": p3_goal_ok,
            "joint_success": joint_success,
            "fp_unrelated": fp_unrel,
            "q_trigger_diversity": q_diversity,
            "costs": costs,
        }

    return {
        "seed": int(seed),
        "shift_kind": shift_kind,
        "shifted_law": shifted_law,
        "conflict_mode": conflict_mode,
        "pair_mode": pair_mode,
        "decay_alpha": decay_alpha,
        "arms": arm_res,
        "resume_bit_exact": det_resume_ok,
    }


def _m0_worker(kw: Dict[str, Any]) -> Dict[str, Any]:
    return run_single_m0_world(**kw)


def run_m0_batch(
    shift_seeds: Sequence[Tuple[str, int]],
    *,
    conflict_mode: str = "SHARED_SENSOR",
    pair_mode: str = "1D_PLUS_2D",
    decay_alphas: Optional[Sequence[float]] = None,
    noise_stds: Optional[Sequence[float]] = None,
    init_bias_modes: Optional[Sequence[str]] = None,
    p1_steps: int = 340,
    p2_steps: int = 240,
    arms: Sequence[str] = ALL_M0_ARMS,
    cutoff_strategy: str = "ADAPTIVE_BUDGET",
    max_workers: int = 2,
) -> Dict[str, Any]:
    workers = max(1, min(2, int(max_workers)))
    tasks = []
    for idx, (sk, s) in enumerate(shift_seeds):
        tasks.append({
            "seed": int(s),
            "shift_kind": sk,
            "conflict_mode": conflict_mode,
            "pair_mode": pair_mode,
            "decay_alpha": float(decay_alphas[idx]) if decay_alphas is not None else 0.85,
            "obs_noise_std": float(noise_stds[idx]) if noise_stds is not None else 0.015,
            "init_bias_mode": str(init_bias_modes[idx]) if init_bias_modes is not None else "BIASED_LOW",
            "p1_steps": p1_steps,
            "p2_steps": p2_steps,
            "arms": tuple(arms),
            "cutoff_strategy": cutoff_strategy,
        })
    t0 = time.perf_counter()
    if workers == 1 or len(tasks) == 1:
        rows = [_m0_worker(tk) for tk in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_m0_worker, tasks))
    wall = round(time.perf_counter() - t0, 3)

    sh_rows = [r for r in rows if r["shift_kind"] in M0_REAL_SHIFT_KINDS]
    st_rows = [r for r in rows if r["shift_kind"] in M0_STRUCTURAL_SHIFT_KINDS]
    inv_rows = [r for r in rows if r["shift_kind"] in M0_INVARIANT_KINDS]

    summary_by_arm: Dict[str, Any] = {}
    for arm in arms:
        all_d = [r["arms"][arm] for r in rows]
        sh_d = [r["arms"][arm] for r in sh_rows]
        st_d = [r["arms"][arm] for r in st_rows]
        inv_d = [r["arms"][arm] for r in inv_rows]

        # H-RET: BOTH conditional AND all-world unconditional denominators!
        n_elig_un = len(sh_d)
        known_un = [d for d in sh_d if d["p2_unaff_p1_known"]]
        n_known_un = len(known_un)
        k_func_un = sum(1 for d in known_un if d["p2_unaff_func_retained"])
        k_norev_un = sum(1 for d in known_un if d["p2_unaff_retained_no_rev"])
        k_unnec_un = sum(1 for d in known_un if d["p2_unaff_unnecessary_rev"])
        k_wret_un = sum(1 for d in known_un if d["p2_unaff_wrongful_retract"])

        lats = [d["p2_shifted_rev_latency"] for d in sh_d if d["p2_shifted_rev_latency"] is not None]
        g_keys = ("ALLOW", "DROP_REVISED", "REPLACE_STALE", "BLOCK_UNAFFECTED", "SHUFFLE", "ALLOW_SHIFTED_LAW", "REPLACE_STALE_SHIFTED_LAW")
        g_means = {
            gk: round(mean(d["goals"][gk] for d in sh_d if gk in d["goals"]), 4)
            for gk in g_keys if any(gk in d["goals"] for d in sh_d)
        } if sh_d else {}

        summary_by_arm[arm] = {
            "n_total": len(all_d),
            "n_shifted": len(sh_d),
            "n_structural_shifted": len(st_d),
            "n_invariant": len(inv_d),
            # H-CUM
            "p1_lawA_1d_rate": round(mean(float(d["p1_lawA_ok"]) for d in all_d), 4),
            "p1_lawB_2d_rate": round(mean(float(d["p1_lawB_ok"]) for d in all_d), 4),
            "p1_both_1d_and_2d_rate": round(mean(float(d["p1_both_ok"]) for d in all_d), 4),
            "p1_mse_A_mean": round(mean(d["p1_mse_A"] for d in all_d), 5),
            "p1_mse_B_mean": round(mean(d["p1_mse_B"] for d in all_d), 5),
            # H-REV
            "shifted_recovery_rate": round(mean(float(d["p2_shifted_recovered"]) for d in sh_d), 4) if sh_d else None,
            "shifted_mse_mean": round(mean(d["p2_shifted_mse"] for d in sh_d), 5) if sh_d else None,
            "structural_recovery_rate": round(mean(float(d["p2_shifted_recovered"]) for d in st_d), 4) if st_d else None,
            "structural_mse_mean": round(mean(d["p2_shifted_mse"] for d in st_d), 5) if st_d else None,
            "shifted_mean_rev_latency": round(mean(lats), 1) if lats else None,
            # H-RET (Explicit dual denominators!)
            "unaff_n_eligible": n_elig_un,
            "unaff_n_known_p1": n_known_un,
            "unaff_cond_func_retention_rate": round(k_func_un / n_known_un, 4) if n_known_un else None,
            "unaff_cond_func_retention_ci95": list(clopper_pearson_ci(k_func_un, n_known_un)) if n_known_un else None,
            "unaff_all_world_disc_and_retain_rate": round(k_func_un / n_elig_un, 4) if n_elig_un else None,
            "unaff_cond_no_rev_rate": round(k_norev_un / n_known_un, 4) if n_known_un else None,
            "unaff_cond_unnecessary_rev_rate": round(k_unnec_un / n_known_un, 4) if n_known_un else None,
            "unaff_cond_wrongful_retract_rate": round(k_wret_un / n_known_un, 4) if n_known_un else None,
            "inv_false_revision_rate": round(mean(float(d["inv_false_revision"]) for d in inv_d), 4) if inv_d else None,
            "inv_false_retraction_rate": round(mean(float(d["inv_false_retraction"]) for d in inv_d), 4) if inv_d else None,
            "inv_both_retained_rate": round(mean(float(d["p2_lawA_ok"] and d["p2_lawB_ok"]) for d in inv_d), 4) if inv_d else None,
            # H-PLAN
            "p3_goals_shifted_worlds": g_means,
            "p3_goal_allow_all_worlds": round(mean(d["p3_goal_allow"] for d in all_d), 4),
            # H-JOINT (ALL eligible worlds denominator!)
            "joint_success_all_worlds_rate": round(mean(float(d["joint_success"]) for d in all_d), 4),
            "joint_success_shifted_worlds_rate": round(mean(float(d["joint_success"]) for d in sh_d), 4) if sh_d else None,
            "fp_unrelated_mean": round(mean(d["fp_unrelated"] for d in all_d), 4),
            # Costs
            "mean_cand_evals": round(mean(d["costs"]["candidate_evaluations"] for d in all_d), 1),
            "mean_questions": round(mean(d["costs"]["questions_generated"] for d in all_d), 1),
            "mean_memory_records": round(mean(d["costs"]["memory_records"] for d in all_d), 2),
            "mean_wall_seconds": round(mean(d["costs"]["wall_seconds"] for d in all_d), 4),
        }

    by_shift: Dict[str, Any] = {}
    for sk in M0_SHIFT_KINDS:
        sub = [r for r in rows if r["shift_kind"] == sk]
        if not sub:
            continue
        by_shift[sk] = {
            "n_worlds": len(sub),
            "by_arm": {
                arm: {
                    "p1_both": round(mean(float(r["arms"][arm]["p1_both_ok"]) for r in sub), 4),
                    "p2_sh_rec": round(mean(float(r["arms"][arm]["p2_shifted_recovered"]) for r in sub), 4),
                    "p2_sh_mse": round(mean(r["arms"][arm]["p2_shifted_mse"] for r in sub), 5),
                    "p3_goal": round(mean(r["arms"][arm]["p3_goal_allow"] for r in sub), 4),
                    "joint_success": round(mean(float(r["arms"][arm]["joint_success"]) for r in sub), 4),
                }
                for arm in arms
            },
        }

    return {
        "n_worlds": len(rows),
        "wall_seconds": wall,
        "all_resume_bit_exact": all(r["resume_bit_exact"] is True for r in rows if r["resume_bit_exact"] is not None),
        "summary_by_arm": summary_by_arm,
        "by_shift_kind": by_shift,
        "per_world": rows,
    }


def _m0_null_worker(args: Tuple[str, int, int]) -> Dict[str, Any]:
    regime, seed, steps = args
    w: Any = E2World(seed, "E2_NULL_NOISE_CONTROL") if regime == "STD_NULL" else E2AdversarialNullWorld(seed, regime)
    core = UnifiedInquiryCore(w.WIDTH, w.ACTIONS, mode="U_FULL")
    rng = random.Random(int(seed) ^ 0xBEEFCAFE)
    obs = w.reset(unbiased=False)
    for st in range(steps):
        if st > 0 and st % 14 == 0:
            obs = w.reset(unbiased=False)
        prep = core.prepare(obs, step=st)
        dec = core.act(draw=rng.randrange(w.ACTIONS), effective_question=prep["selected"])
        obs = w.step(dec["action"])
        core.observe(obs)
    active = [r for r in core.memory.values() if r["status"] != "RETRACTED" and r["live_model"] is not None]
    fp_1d = sum(1 for r in active if r["live_model"]["op"] == "THRESHOLD_1D")
    fp_2d = sum(1 for r in active if r["live_model"]["op"] in ("PARTITION_2D", "PRODUCT_2D"))
    revisions = sum(1 for e in core.lifecycle_trace if e["to"] == "REVISED")
    retractions = sum(1 for e in core.lifecycle_trace if e["to"] == "RETRACTED")
    return {
        "regime": regime,
        "seed": int(seed),
        "fp_1d": fp_1d,
        "fp_2d": fp_2d,
        "fp_any": fp_1d + fp_2d,
        "false_revisions": revisions,
        "retractions": retractions,
        "locks_1d": core.total_1d_locks_used,
        "locks_2d": core.total_2d_locks_used,
        "locks_rev": core.total_rev_locks_used,
        "cand_evals": core.compute_costs["candidate_evaluations"],
        "questions": core.compute_costs["questions_generated"],
        "actions": sum(core.action_counts),
    }


def run_m0_null_batch(regime_seeds: Sequence[Tuple[str, int]], *, steps: int = 220, max_workers: int = 2) -> Dict[str, Any]:
    workers = max(1, min(2, int(max_workers)))
    tasks = [(reg, int(s), int(steps)) for reg, s in regime_seeds]
    t0 = time.perf_counter()
    if workers == 1 or len(tasks) == 1:
        rows = [_m0_null_worker(tk) for tk in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_m0_null_worker, tasks))
    wall = round(time.perf_counter() - t0, 3)

    def _u95(k: int, n: int) -> float:
        return 1.0 if k >= n else round(float(stats.beta.ppf(0.95, k + 1, n - k)), 6)

    by_reg: Dict[str, Any] = {}
    for reg in sorted({r["regime"] for r in rows}):
        sub = [r for r in rows if r["regime"] == reg]
        k1 = sum(1 for r in sub if r["fp_1d"] > 0)
        k2 = sum(1 for r in sub if r["fp_2d"] > 0)
        ka = sum(1 for r in sub if r["fp_any"] > 0)
        kr = sum(1 for r in sub if r["false_revisions"] > 0)
        by_reg[reg] = {
            "n_worlds": len(sub),
            "fp_1d_worlds": k1,
            "fp_2d_worlds": k2,
            "fp_any_worlds": ka,
            "false_revision_worlds": kr,
            "fp_any_rate": round(ka / len(sub), 5),
            "fp_2d_rate": round(k2 / len(sub), 5),
            "clopper_pearson_95_upper_any": _u95(ka, len(sub)),
            "clopper_pearson_95_upper_2d": _u95(k2, len(sub)),
            "mean_cand_evals": round(mean(r["cand_evals"] for r in sub), 1),
            "mean_locks": round(mean(r["locks_1d"] + r["locks_2d"] + r["locks_rev"] for r in sub), 2),
            "mean_questions": round(mean(r["questions"] for r in sub), 1),
            "mean_actions": round(mean(r["actions"] for r in sub), 1),
        }
    tot_1 = sum(1 for r in rows if r["fp_1d"] > 0)
    tot_2 = sum(1 for r in rows if r["fp_2d"] > 0)
    tot_a = sum(1 for r in rows if r["fp_any"] > 0)
    tot_r = sum(1 for r in rows if r["false_revisions"] > 0)
    return {
        "n_total_worlds": len(rows),
        "total_fp_1d_worlds": tot_1,
        "total_fp_2d_worlds": tot_2,
        "total_fp_any_worlds": tot_a,
        "total_false_revision_worlds": tot_r,
        "overall_fp_any_rate": round(tot_a / max(1, len(rows)), 6),
        "overall_fp_2d_rate": round(tot_2 / max(1, len(rows)), 6),
        "clopper_pearson_95_upper_any": _u95(tot_a, len(rows)),
        "clopper_pearson_95_upper_2d": _u95(tot_2, len(rows)),
        "by_regime": by_reg,
        "wall_seconds": wall,
    }
