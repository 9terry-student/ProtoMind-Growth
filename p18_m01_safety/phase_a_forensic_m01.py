"""Phase A — Post-Hoc Forensic Audit of P18-M0 G10 Failure (STRICTLY FORENSIC_ONLY).

Read-only verification of frozen P18-M0 confirmation artifacts:
  - p18_m0_unified/core_unified.py
  - p18_m0_unified/runner_m0.py
  - p18_m0_unified/confirmation_m0.py
  - p18_m0_unified/artifacts/CONFIRMATION_FREEZE_M0.json
  - p18_m0_unified/artifacts/CONFIRMATION_RESULT_M0.json

Replays ONLY the frozen M0 ADV_SELECTION_BIAS seeds under frozen UnifiedInquiryCore
to forensically trace all 9 required causal/statistical steps on the exact 2 false-2D worlds.
NEVER uses M0 confirmation seeds for M0.1 development calibration or M0.1 confirmation claims.
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import mean
import sys
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p18_v9_e2.e2_world import E2AdversarialNullWorld  # noqa: E402
from p18_m0_unified.core_unified import (  # noqa: E402
    UnifiedInquiryCore,
    delapena_evalue,
    eval_model_delta,
    group_invariant_t_evalue,
)


def _sha(p: Path) -> str:
    return sha256(p.read_bytes()).hexdigest()


def _forensic_replay_seed(seed: int, steps: int = 220) -> Dict[str, Any]:
    """Full step-by-step forensic trace of frozen M0 UnifiedInquiryCore on one ADV_SELECTION_BIAS seed."""
    w = E2AdversarialNullWorld(int(seed), "ADV_SELECTION_BIAS")
    core = UnifiedInquiryCore(w.WIDTH, w.ACTIONS, mode="U_FULL")
    rng = random.Random(int(seed) ^ 0xBEEFCAFE)
    obs = w.reset(unbiased=False)

    lock_snapshots: List[Dict[str, Any]] = []
    e_trajectories: Dict[str, List[Dict[str, Any]]] = {}
    q_triggers_by_claim: Dict[str, List[str]] = {}
    steering_modes: Dict[str, int] = {}

    for st in range(steps):
        if st > 0 and st % 14 == 0:
            obs = w.reset(unbiased=False)
        prep = core.prepare(obs, step=st)
        sel = prep["selected"]
        dec = core.act(draw=rng.randrange(w.ACTIONS), effective_question=sel)
        dm = dec["decision_mode"]
        steering_modes[dm] = steering_modes.get(dm, 0) + 1
        if sel is not None:
            q_cid = f"{sel['target_action']}:{sel['target_sensor']}"
            q_triggers_by_claim.setdefault(q_cid, []).append(sel["trigger_type"])

        prev_locks = set(core.locked_discovery.keys())
        nxt = w.step(dec["action"])
        u = core.observe(nxt)

        # Capture brand-new locks with exploratory fit details
        for cid, lk in core.locked_discovery.items():
            if cid not in prev_locks:
                X, y, _ = core._claim_xy(lk["action"], lk["target"])
                const_mse = float(np.mean((y - float(np.mean(y))) ** 2)) if len(y) else 0.0
                lock_snapshots.append({
                    "lock_step": st,
                    "claim": cid,
                    "kind": lk["kind"],
                    "n_exploratory": len(y),
                    "const_mse": round(const_mse, 5),
                    "baseline": copy.deepcopy(lk["baseline"]),
                    "candidate": copy.deepcopy(lk["candidate"]),
                    "world_high_var_sensors": [w.s_a, w.s_b],
                })

        # Track step-by-step e-value trajectory for any active 2D lock
        for cid, lk in core.locked_discovery.items():
            if lk["kind"] == "2D" and lk["action"] == dec["action"] and st > lk["lock_step"]:
                diffs = lk["prospective_diffs"]
                m = len(diffs)
                if m >= 1:
                    et = group_invariant_t_evalue(diffs, tau=0.8) if m >= 2 else 1.0
                    ed = delapena_evalue(diffs, scale=0.25)
                    p_base = sum(lk["prospective_base_sq"]) / m
                    p_cand = sum(lk["prospective_cand_sq"]) / m
                    e_trajectories.setdefault(cid, []).append({
                        "step": st,
                        "m_disagree": m,
                        "last_diff": diffs[-1],
                        "quads": list(lk["prospective_quads"]),
                        "et": round(et, 3),
                        "ed": round(ed, 3),
                        "p_base": round(p_base, 5),
                        "p_cand": round(p_cand, 5),
                    })

        # Also record final approval snapshot
        for ev in u["updates"]:
            if ev["event"] == "APPROVED_2D":
                cid = ev["claim"]
                e_trajectories.setdefault(cid, []).append({"step": st, "event": "APPROVED_2D", "evidence": core.memory[cid]["prospective_evidence"]})

        obs = nxt

    approved_2d = {
        cid: copy.deepcopy(rec)
        for cid, rec in core.memory.items()
        if rec["status"] != "RETRACTED" and rec["live_model"] is not None and rec["live_model"]["op"] in ("PARTITION_2D", "PRODUCT_2D")
    }

    # Independent post-approval out-of-sample & causal-intervention audit!
    post_audit: Dict[str, Any] = {}
    for cid, rec in approved_2d.items():
        lm = rec["live_model"]
        a = int(rec["action"])
        t = int(rec["target"])
        rng_ev = random.Random(int(seed) ^ 0x55551111)

        # (8) Independent out-of-sample observational states (same ADV_SELECTION_BIAS noise)
        # (9) True causal interventional evaluation: E[y | do(s1, s2)] = 0.0 EXACTLY!
        obs_cand_sq, obs_const_sq = [], []
        interv_cand_sq, interv_const_sq = [], []
        quad_means_true_eval: Dict[int, List[float]] = {0: [], 1: [], 2: [], 3: []}
        for _ in range(400):
            st_ev = [rng_ev.uniform(-0.9, 0.9) for _ in range(w.WIDTH)]
            # True causal delta in ADV_SELECTION_BIAS is 0.0 (plus action steering if a is steering action)
            true_causal_delta = 0.0
            if a == w.act_sa_lo and t == w.s_a:
                true_causal_delta = -w.STEER_STEP
            elif a == w.act_sa_hi and t == w.s_a:
                true_causal_delta = w.STEER_STEP
            elif a == w.act_sb_lo and t == w.s_b:
                true_causal_delta = -w.STEER_STEP
            elif a == w.act_sb_hi and t == w.s_b:
                true_causal_delta = w.STEER_STEP

            scale = 0.75 if (st_ev[w.s_a] >= 0.0 and st_ev[w.s_b] >= 0.0) else 0.15
            y_noisy = true_causal_delta + rng_ev.gauss(0.0, scale)
            pred_c = eval_model_delta(lm, st_ev)
            obs_cand_sq.append((y_noisy - pred_c) ** 2)
            obs_const_sq.append((y_noisy - 0.0) ** 2)
            interv_cand_sq.append((true_causal_delta - pred_c) ** 2)
            interv_const_sq.append((true_causal_delta - 0.0) ** 2)
            q_i = ((1 if st_ev[lm["s1"]] >= lm["cut1"] else 0) << 1) | (1 if st_ev[lm["s2"]] >= lm["cut2"] else 0)
            quad_means_true_eval[q_i].append(y_noisy)

        post_audit[cid] = {
            "approved_model": lm,
            "approval_step": rec["approval_step"],
            "prospective_evidence": rec["prospective_evidence"],
            "world_high_var_sensors": [w.s_a, w.s_b],
            "matched_high_var_pair": {lm["s1"], lm["s2"]} == {w.s_a, w.s_b},
            "indep_obs_cand_mse": round(mean(obs_cand_sq), 5),
            "indep_obs_zero_const_mse": round(mean(obs_const_sq), 5),
            "cand_worse_than_zero_const_on_indep_obs": mean(obs_cand_sq) > mean(obs_const_sq),
            "causal_interv_cand_mse": round(mean(interv_cand_sq), 5),
            "causal_interv_zero_const_mse": round(mean(interv_const_sq), 5),
            "indep_quad_empirical_means": {str(k): round(mean(v), 4) for k, v in quad_means_true_eval.items() if v},
        }

    return {
        "seed": int(seed),
        "fp_2d_count": len(approved_2d),
        "cand_evals": core.compute_costs["candidate_evaluations"],
        "questions": core.compute_costs["questions_generated"],
        "locks_1d": core.total_1d_locks_used,
        "locks_2d": core.total_2d_locks_used,
        "steering_modes": steering_modes,
        "lock_snapshots": lock_snapshots,
        "e_trajectories": e_trajectories,
        "q_triggers_by_claim": {k: {t: v.count(t) for t in sorted(set(v))} for k, v in q_triggers_by_claim.items()},
        "post_approval_audit": post_audit,
    }


def main() -> None:
    freeze = json.loads((REPO_ROOT / "p18_m0_unified/artifacts/CONFIRMATION_FREEZE_M0.json").read_text(encoding="utf-8"))
    result = json.loads((REPO_ROOT / "p18_m0_unified/artifacts/CONFIRMATION_RESULT_M0.json").read_text(encoding="utf-8"))
    core_src = (REPO_ROOT / "p18_m0_unified/core_unified.py").read_text(encoding="utf-8")

    # 1. Verify frozen M0 baseline facts read-only
    std_null = result["std_null_300_worlds"]
    adv_null = result["adv_null_120_worlds"]
    sb_reg = adv_null["by_regime"]["ADV_SELECTION_BIAS"]
    verified_m0_facts = {
        "m0_freeze_sha256": _sha(REPO_ROOT / "p18_m0_unified/artifacts/CONFIRMATION_FREEZE_M0.json"),
        "m0_result_sha256": _sha(REPO_ROOT / "p18_m0_unified/artifacts/CONFIRMATION_RESULT_M0.json"),
        "m0_core_sha256": _sha(REPO_ROOT / "p18_m0_unified/core_unified.py"),
        "m0_gates_passed": f"{result['gates_passed_count']}/{result['gates_total_count']}",
        "m0_g10_status": result["gates"]["G10_adv_null_robustness"],
        "std_null_fp_any": f"{std_null['total_fp_any_worlds']}/{std_null['n_total_worlds']}",
        "std_null_mean_cand_evals": std_null["by_regime"]["STD_NULL"]["mean_cand_evals"],
        "adv_null_fp_any": f"{adv_null['total_fp_any_worlds']}/{adv_null['n_total_worlds']}",
        "adv_selection_bias_fp_2d": f"{sb_reg['fp_2d_worlds']}/{sb_reg['n_worlds']}",
        "adv_selection_bias_mean_cand_evals": sb_reg["mean_cand_evals"],
        "m0_2d_delapena_threshold_in_code": "ed >= 25.0" in core_src,
        "m0_2d_pcand_ceiling_in_code": "p_cand < 0.16" in core_src,
    }

    # 2. Forensic replay of all 20 frozen M0 ADV_SELECTION_BIAS seeds (FORENSIC_ONLY)
    sb_seeds = freeze["seeds"]["adv_null_by_regime"]["ADV_SELECTION_BIAS"]
    failed_traces = []
    all_seed_summary = []
    for s in sb_seeds:
        tr = _forensic_replay_seed(int(s), steps=freeze["protocol"]["null_steps"])
        all_seed_summary.append({
            "seed": int(s), "fp_2d": tr["fp_2d_count"], "cand_evals": tr["cand_evals"],
            "locks_2d": tr["locks_2d"], "questions": tr["questions"],
        })
        if tr["fp_2d_count"] > 0:
            failed_traces.append(tr)

    report = {
        "schema": "pm_p18_m01_phase_a_forensic_audit_v1",
        "epistemic_label": "FORENSIC_ONLY_DO_NOT_REUSE_M0_CONFIRMATION_SEEDS_FOR_M01_CLAIMS",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "verified_m0_facts": verified_m0_facts,
        "adv_selection_bias_20_seed_summary": all_seed_summary,
        "failed_world_forensic_traces": failed_traces,
        "a2_null_hypothesis_specification": {
            "H0_locked_prediction": (
                "Given a fixed exploratory 1D baseline f_1D and fixed exploratory 2D candidate f_2D locked at t_lock, "
                "E[(y - f_1D(x))^2 - (y - f_2D(x))^2 - delta_comp | F_{t-1}] <= 0 on future samples from the "
                "SAME distribution. CRITICAL FAILURE MODE EXPOSED BY FORENSICS: Under heteroscedastic selection bias "
                "(variance spike in one quadrant), exploratory outliers corrupt f_1D into predicting a nonzero mean "
                "on low-variance zero-mean quadrants, while f_2D predicts ~0 there and a fake spike in the noisy "
                "quadrant. Prospective sampling on the corrupted-f_1D quadrants yields D_k > 0 against f_1D EVEN "
                "THOUGH f_2D is WORSE than CONSTANT(0) overall and has ZERO true causal effect!"
            ),
            "H0_no_true_2D_causal_relation": (
                "Under controlled intervention do(s1, s2) across all 4 quadrants (breaking observational selection bias), "
                "E[y | do(s1, s2)] is invariant across quadrants (no true 2D mean interaction). Passing D_k against "
                "a corrupted locked 1D baseline does NOT reject H0_no_true_2D_causal_relation."
            ),
            "core_epistemic_approval_taxonomy": {
                "CAUSAL_VERIFIED": (
                    "2D candidate prospectively beats BOTH locked 1D baseline AND locked CONSTANT baseline "
                    "(dual baseline e-process), confirms its claimed peak-effect quadrant directly under active "
                    "steering intervention across >= 3 quadrants (including both high-effect and low-effect quadrants), "
                    "and satisfies low residual MSE across prospective quadrants."
                ),
                "PREDICTIVE_ONLY": (
                    "Candidate improves prediction over a corrupted/imperfect baseline on observational states "
                    "but fails balanced interventional quadrant confirmation or fails to beat CONSTANT baseline."
                ),
                "UNCERTAIN_HOLD_OR_ABSTAIN": (
                    "Insufficient or contradictory prospective evidence; retained in Hold or rejected without "
                    "promoting into Live causal memory."
                ),
            },
        },
    }

    out_path = REPO_ROOT / "p18_m01_safety/artifacts/phase_a_forensic_m01.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("=== PHASE A FORENSIC AUDIT COMPLETE (FORENSIC_ONLY) ===")
    print("Verified M0 facts:", verified_m0_facts)
    print(f"Replayed 20 M0 ADV_SELECTION_BIAS seeds -> {len(failed_traces)} false-2D worlds reproduced:")
    for tr in failed_traces:
        print(f"\n--- FAILED SEED {tr['seed']} (locks_2d={tr['locks_2d']}, evals={tr['cand_evals']}) ---")
        for ls in tr["lock_snapshots"]:
            print("  LOCK:", ls["lock_step"], ls["claim"], ls["kind"], "const_mse=", ls["const_mse"], "base=", ls["baseline"], "cand=", ls["candidate"])
        for cid, pa in tr["post_approval_audit"].items():
            print("  APPROVED:", cid, "op=", pa["approved_model"]["op"], "sensors=", (pa["approved_model"]["s1"], pa["approved_model"]["s2"]), "high_var_pair=", pa["world_high_var_sensors"], "matched=", pa["matched_high_var_pair"])
            print("    leaves/coef:", pa["approved_model"].get("leaves", pa["approved_model"].get("coef")))
            print("    prosp_ev:", pa["prospective_evidence"])
            print("    indep_obs_mse(cand vs zero):", pa["indep_obs_cand_mse"], "vs", pa["indep_obs_zero_const_mse"], "WORSE_THAN_ZERO:", pa["cand_worse_than_zero_const_on_indep_obs"])
            print("    causal_interv_mse(cand vs zero):", pa["causal_interv_cand_mse"], "vs", pa["causal_interv_zero_const_mse"])
            print("    e_traj (first 3 & last 3):", tr["e_trajectories"].get(cid, [])[:3], "...", tr["e_trajectories"].get(cid, [])[-3:])


if __name__ == "__main__":
    main()
