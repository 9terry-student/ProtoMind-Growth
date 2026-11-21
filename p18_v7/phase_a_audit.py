"""Phase A Independent Audit for P18-v7 (READ-ONLY on v5/v6 code — ZERO modifications).

Executes:
  1. Gate 0.1: Direct Monte Carlo audit of v6's group_invariant_t_evalue under exploratory
     intercept-bias + side imbalance (testing whether E[z_i]=0 holds under H0!).
  2. Gate 0.2: 6-regime Adversarial Null stress-test of untouched core_v6_3 (20 worlds x 6 = 120 runs).
  3. Phase A.2: Fair head-to-head mechanism comparison of untouched core_v5 vs core_v6_3 on the
     EXACT same 16 fresh dev worlds (Safe Discovery Yield + step-budget breakdown).
  4. Phase A.3: 5-way failure taxonomy of SHIFT_CUTOFF on untouched core_v6_3 (16 fresh SHIFT_CUTOFF worlds).
  5. Phase A.4: Fairness audit of v6's H and I baselines (measuring action starvation & sample counts).
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
from statistics import mean
import sys
import time
from typing import Any, Dict, List

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p18_self_inquiry.core_v5 import SelfInquiryCoreV5  # noqa: E402
from p18_self_inquiry.worlds import NullNoiseWorld, ProceduralInquiryWorld  # noqa: E402
from p18_v6.core_v6_3 import (  # noqa: E402
    SelfInquiryCoreV6,
    deliver_question_v6,
    group_invariant_t_evalue,
)
from p18_v6.runner_v6 import _evaluate_heldout  # noqa: E402
from p18_v7.adversarial_nulls import ADVERSARIAL_REGIMES, AdversarialNullWorld  # noqa: E402

ART_DIR = REPO_ROOT / "p18_v7/artifacts"


def audit_gate0_exploratory_bias_mc() -> Dict[str, Any]:
    """Demonstrate mathematically & numerically how exploratory intercept bias + side imbalance
    violates E[future_signed_z] = 0 under H0 in v6's group_invariant_t_evalue."""
    rng = random.Random(20261122)
    threshold = 100.0  # nominal alpha = 0.01
    n_trials = 1000
    results = {}
    for scenario, bias_std, p_high in (
        ("ideal_zero_bias_balanced", 0.0, 0.50),
        ("exploratory_n7_intercept_bias_balanced", 0.25, 0.50),
        ("exploratory_n7_intercept_bias_imbalanced_85_15", 0.25, 0.85),
        ("exploratory_n7_fixed_bias_0.30_imbalanced_90_10", 0.30, 0.90),
    ):
        rej_signed_z = 0
        rej_paired_w = 0
        for _ in range(n_trials):
            # Under H0: y_t = alpha + eps (ZERO x_s effect!). Exploratory fit has error mu_err!
            if "fixed_bias" in scenario:
                mu_err = bias_std
            else:
                mu_err = rng.gauss(0.0, bias_std) if bias_std > 0 else 0.0
            zs: List[float] = []
            lo_r: List[float] = []
            hi_r: List[float] = []
            ws: List[float] = []
            hit_z = False
            hit_w = False
            for _step in range(25):
                side = 1 if rng.random() < p_high else 0
                r = mu_err + rng.gauss(0.0, 0.35)
                z = r if side == 1 else -r
                zs.append(z)
                (hi_r if side == 1 else lo_r).append(r)
                while len(ws) < min(len(lo_r), len(hi_r)):
                    idx = len(ws)
                    ws.append(hi_r[idx] - lo_r[idx])
                if not hit_z and len(zs) >= 4 and group_invariant_t_evalue(zs, tau=5.5) >= threshold:
                    hit_z = True
                if not hit_w and len(ws) >= 4 and group_invariant_t_evalue(ws, tau=5.5) >= threshold:
                    hit_w = True
            if hit_z:
                rej_signed_z += 1
            if hit_w:
                rej_paired_w += 1
        results[scenario] = {
            "n_trials": n_trials,
            "nominal_alpha": 0.01,
            "signed_z_fpr": round(rej_signed_z / n_trials, 4),
            "paired_w_fpr": round(rej_paired_w / n_trials, 4),
        }
    return results


def audit_gate0_adversarial_nulls(n_per_regime: int = 20) -> Dict[str, Any]:
    """Run untouched core_v6_3 on all 6 adversarial null regimes (fresh seeds 911000..)."""
    out: Dict[str, Any] = {}
    for r_idx, regime in enumerate(ADVERSARIAL_REGIMES):
        fp_worlds = 0
        total_fp_rules = 0
        q_counts: List[int] = []
        tests_alloc: List[int] = []
        sample_claims: List[str] = []
        for i in range(n_per_regime):
            seed = 911000 + r_idx * 500 + i * 7
            w = AdversarialNullWorld(seed, regime)
            c = SelfInquiryCoreV6(w.WIDTH, w.ACTIONS)
            obs = w.reset()
            q_gen = 0
            for st in range(100):
                if st > 0 and st % 10 == 0:
                    obs = w.reset()
                prep = c.prepare(obs, step=st, generate=True)
                if prep["selected"] is not None:
                    q_gen += 1
                eff, _ = deliver_question_v6("A", prep, st, w.WIDTH, w.ACTIONS)
                dec = c.act(policy="A", draw=st % w.ACTIONS, effective=eff)
                obs = w.step(dec["action"])
                c.observe(obs)
            active_fp = sorted(k for k, r in c.knowledge.items() if r.get("status", "ACTIVE") != "RETRACTED")
            if active_fp:
                fp_worlds += 1
                total_fp_rules += len(active_fp)
                if len(sample_claims) < 5:
                    sample_claims.append(f"seed={seed}:{active_fp}")
            q_counts.append(q_gen)
            tests_alloc.append(c.tests_allocated)
        out[regime] = {
            "n_worlds": n_per_regime,
            "fp_worlds": fp_worlds,
            "world_fpr": round(fp_worlds / n_per_regime, 4),
            "total_fp_rules": total_fp_rules,
            "mean_questions": round(mean(q_counts), 2),
            "mean_tests_allocated": round(mean(tests_alloc), 2),
            "sample_fp_claims": sample_claims,
        }
    return out


def audit_v5_vs_v6_same_worlds(n_worlds: int = 16) -> Dict[str, Any]:
    """Fair head-to-head comparison of untouched v5 vs untouched v6.3 on IDENTICAL fresh dev worlds (912000..)."""
    seeds = [912001 + i * 17 for i in range(n_worlds)]
    res_map: Dict[str, List[Dict[str, Any]]] = {"v5": [], "v6_3": []}
    for seed in seeds:
        ref = ProceduralInquiryWorld(seed, include_noise_trap=True, obs_noise_std=0.012)
        heldout = ref.generate_heldout_eval_set(n_states=40)
        draw_rng = random.Random(seed ^ 0x2468ACE0)
        draws = [draw_rng.randrange(ref.ACTIONS) for _ in range(115)]

        # Run v5
        w5 = ProceduralInquiryWorld(seed, include_noise_trap=True, obs_noise_std=0.012)
        c5 = SelfInquiryCoreV5(w5.WIDTH, w5.ACTIONS)
        obs = w5.reset(unbiased=False)
        for st in range(115):
            if st > 0 and st % 10 == 0:
                obs = w5.reset(unbiased=False)
            p = c5.prepare(obs, step=st, generate=True)
            d = c5.act(policy="A", draw=draws[st], effective=p["selected"])
            obs = w5.step(d["action"])
            c5.observe(obs)
        ev5 = _evaluate_heldout(c5, w5, heldout)
        res_map["v5"].append(ev5)

        # Run v6.3
        w6 = ProceduralInquiryWorld(seed, include_noise_trap=True, obs_noise_std=0.012)
        c6 = SelfInquiryCoreV6(w6.WIDTH, w6.ACTIONS)
        obs = w6.reset(unbiased=False)
        for st in range(115):
            if st > 0 and st % 10 == 0:
                obs = w6.reset(unbiased=False)
            p = c6.prepare(obs, step=st, generate=True)
            e, _ = deliver_question_v6("A", p, st, w6.WIDTH, w6.ACTIONS)
            d = c6.act(policy="A", draw=draws[st], effective=e)
            obs = w6.step(d["action"])
            c6.observe(obs)
        ev6 = _evaluate_heldout(c6, w6, heldout)
        ev6["tests_allocated"] = c6.tests_allocated
        ev6["locked_tests_summary"] = {
            k: {
                "step": lt["locked_at_step"],
                "nZ": len(lt["future_signed_z"]),
                "sides": lt["future_sides"],
                "hits": lt["future_hits"],
                "miss": lt["future_misses"],
                "abnd": lt["abandoned"],
            }
            for k, lt in c6.locked_tests.items()
        }
        res_map["v6_3"].append(ev6)

    summary = {}
    for tag, rows in res_map.items():
        safe_ge1 = mean(float(r["exact_discovered_count"] >= 1 and r["false_positive_count"] == 0) for r in rows)
        safe_2 = mean(float(r["exact_discovered_count"] == 2 and r["false_positive_count"] == 0) for r in rows)
        summary[tag] = {
            "n_worlds": len(rows),
            "law1_rate": round(mean(float(r["law1_discovered"]) for r in rows), 4),
            "law2_rate": round(mean(float(r["law2_discovered"]) for r in rows), 4),
            "both_rate": round(mean(float(r["exact_discovered_count"] == 2) for r in rows), 4),
            "safe_yield_ge1_law_zero_fp": round(safe_ge1, 4),
            "safe_yield_both_laws_zero_fp": round(safe_2, 4),
            "mean_fp": round(mean(r["false_positive_count"] for r in rows), 4),
            "laws_mean_mse": round(mean(r["laws_mean_mse"] for r in rows), 5),
        }
    return {"seeds": seeds, "summary": summary}


def audit_shift_cutoff_taxonomy(n_cutoff_worlds: int = 16) -> Dict[str, Any]:
    """Classify every SHIFT_CUTOFF failure on untouched core_v6_3 into the 5 requested diagnostic causes."""
    cutoff_seeds: List[int] = []
    cand = 913001
    while len(cutoff_seeds) < n_cutoff_worlds:
        w = ProceduralInquiryWorld(cand, include_noise_trap=True, obs_noise_std=0.012)
        if w.shift_kind == "SHIFT_CUTOFF":
            cutoff_seeds.append(cand)
        cand += 11

    taxonomy = Counter()
    details = []
    for seed in cutoff_seeds:
        w = ProceduralInquiryWorld(seed, include_noise_trap=True, obs_noise_std=0.012)
        c = SelfInquiryCoreV6(w.WIDTH, w.ACTIONS)
        draw_rng = random.Random(seed ^ 0x2468ACE0)
        draws = [draw_rng.randrange(w.ACTIONS) for _ in range(175)]
        obs = w.reset(unbiased=False)
        for st in range(115):
            if st > 0 and st % 10 == 0:
                obs = w.reset(unbiased=False)
            p = c.prepare(obs, step=st, generate=True)
            e, _ = deliver_question_v6("A", p, st, w.WIDTH, w.ACTIONS)
            d = c.act(policy="A", draw=draws[st], effective=e)
            obs = w.step(d["action"])
            c.observe(obs)

        sh_name = w.shifted_law_name
        pre_law = w.law1 if sh_name == "law1" else w.law2
        claim = f"{pre_law.action}:{pre_law.target}"
        known_p1 = claim in c.knowledge and c.knowledge[claim]["sensor"] == pre_law.sensor

        w.trigger_regime_shift()
        post_law = w.active_laws()[sh_name]
        heldout_p2 = w.generate_heldout_eval_set(n_states=40)
        obs = w.reset(unbiased=False)

        states_lo_new = 0
        states_hi_new = 0
        states_band = 0
        act_lo_new = 0
        act_hi_new = 0
        act_band = 0
        ce_count = 0
        became_contested = False
        revisions_seen = []
        retractions = 0
        lo_b, hi_b = min(pre_law.cut, post_law.cut), max(pre_law.cut, post_law.cut)

        for off in range(60):
            st = 115 + off
            if off > 0 and off % 10 == 0:
                obs = w.reset(unbiased=False)
            s_val = obs[post_law.sensor]
            if s_val < post_law.cut:
                states_lo_new += 1
            else:
                states_hi_new += 1
            if lo_b <= s_val <= hi_b:
                states_band += 1

            p = c.prepare(obs, step=st, generate=True)
            e, _ = deliver_question_v6("A", p, st, w.WIDTH, w.ACTIONS)
            d = c.act(policy="A", draw=draws[st], effective=e)
            if d["action"] == post_law.action:
                if s_val < post_law.cut:
                    act_lo_new += 1
                else:
                    act_hi_new += 1
                if lo_b <= s_val <= hi_b:
                    act_band += 1
            obs = w.step(d["action"])
            u = c.observe(obs)
            ce_count += len(u["counterexamples"])
            if claim in c.knowledge and c.knowledge[claim].get("status") == "CONTESTED":
                became_contested = True
            for uu in u["updates"]:
                if uu["event"] == "REVISED" and uu["claim"] == claim:
                    revisions_seen.append(uu.get("revision_kind"))
                elif uu["event"] == "RETRACTED" and uu["claim"] == claim:
                    retractions += 1

        ev2 = _evaluate_heldout(c, w, heldout_p2)
        recovered = ev2["laws"][sh_name]["exact_discovered"]
        final_rule = c.knowledge.get(claim)

        if recovered:
            bucket = "RECOVERED"
        elif not known_p1:
            bucket = "F0_NOT_KNOWN_IN_P1"
        elif states_lo_new == 0 or states_hi_new == 0 or states_band == 0:
            bucket = "F1_STATE_NEVER_VISITED_BOTH_SIDES_OR_BAND"
        elif act_band < 2 or act_lo_new < 2 or act_hi_new < 2:
            bucket = "F2_REACHED_BUT_TARGET_ACTION_NOT_CHOSEN_ENOUGH"
        elif final_rule and final_rule.get("sensor") != post_law.sensor and revisions_seen:
            bucket = "F5_WRONG_COMPETING_SENSOR_SELECTED"
        elif revisions_seen or retractions > 0:
            bucket = "F4_REVISED_OR_RETRACTED_BUT_INACCURATE_CUT"
        else:
            bucket = "F3_DISCRIMINATING_OBS_OBTAINED_BUT_VERIFICATION_FAILED"

        taxonomy[bucket] += 1
        details.append({
            "seed": seed,
            "shifted_law": sh_name,
            "known_p1": known_p1,
            "old_cut": round(pre_law.cut, 3),
            "new_cut": round(post_law.cut, 3),
            "states_lo_hi_band": [states_lo_new, states_hi_new, states_band],
            "action_lo_hi_band": [act_lo_new, act_hi_new, act_band],
            "ce_count": ce_count,
            "became_contested": became_contested,
            "revisions_seen": revisions_seen,
            "retractions": retractions,
            "final_sensor_cut_status": (
                [final_rule["sensor"], round(final_rule["cut"], 3), final_rule["status"]]
                if final_rule else None
            ),
            "post_mse": ev2["laws"][sh_name]["mse_routed"],
            "bucket": bucket,
        })

    return {
        "n_cutoff_worlds": n_cutoff_worlds,
        "taxonomy_counts": dict(taxonomy),
        "details": details,
    }


def audit_h_i_baseline_fairness(n_worlds: int = 12) -> Dict[str, Any]:
    """Audit why v6's H and I baselines scored 0.00 Both (checking action starvation < 7 samples)."""
    seeds = [912001 + i * 17 for i in range(n_worlds)]
    arm_stats: Dict[str, Dict[str, Any]] = {}
    for arm in ("A", "B", "H", "I"):
        min_counts = []
        starved_actions_list = []
        max_share_list = []
        law1_action_counts = []
        law2_action_counts = []
        for seed in seeds:
            w = ProceduralInquiryWorld(seed, include_noise_trap=True, obs_noise_std=0.012)
            c = SelfInquiryCoreV6(w.WIDTH, w.ACTIONS)
            obs = w.reset(unbiased=False)
            for st in range(115):
                if st > 0 and st % 10 == 0:
                    obs = w.reset(unbiased=False)
                p = c.prepare(obs, step=st, generate=(arm == "A"))
                e, _ = deliver_question_v6(arm, p, st, w.WIDTH, w.ACTIONS)
                d = c.act(policy=arm, draw=st % w.ACTIONS, effective=e)
                obs = w.step(d["action"])
                c.observe(obs)
            cnts = [sum(1 for row in c.samples if row[2] == a) for a in range(w.ACTIONS)]
            min_counts.append(min(cnts))
            starved_actions_list.append(sum(1 for x in cnts if x < 7))
            max_share_list.append(max(cnts) / 115.0)
            law1_action_counts.append(cnts[w.law1.action])
            law2_action_counts.append(cnts[w.law2.action])
        arm_stats[arm] = {
            "mean_min_action_samples": round(mean(min_counts), 2),
            "mean_starved_actions_lt7": round(mean(starved_actions_list), 2),
            "mean_max_single_action_share": round(mean(max_share_list), 4),
            "mean_law1_action_samples": round(mean(law1_action_counts), 2),
            "mean_law2_action_samples": round(mean(law2_action_counts), 2),
        }
    return arm_stats


def main() -> None:
    t0 = time.perf_counter()
    print("[Phase A] 1/4 Running Gate 0 Exploratory-Bias Monte Carlo Audit...", flush=True)
    mc = audit_gate0_exploratory_bias_mc()
    print("[Phase A] 2/4 Running Gate 0 6-Regime Adversarial Null Stress-Test (120 worlds)...", flush=True)
    adv = audit_gate0_adversarial_nulls(n_per_regime=20)
    print("[Phase A] 3/4 Running Fair v5 vs v6.3 Same-World Safe Discovery Yield Comparison (16 worlds)...", flush=True)
    v5v6 = audit_v5_vs_v6_same_worlds(n_worlds=16)
    print("[Phase A] 4/4 Running SHIFT_CUTOFF 5-Way Failure Taxonomy (16 worlds) & H/I Fairness Audit...", flush=True)
    cutoff_tax = audit_shift_cutoff_taxonomy(n_cutoff_worlds=16)
    hi_audit = audit_h_i_baseline_fairness(n_worlds=12)

    report = {
        "schema": "pm_p18_v7_phase_a_independent_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "gate0_theoretical_audit": {
            "verdict": "THEOREM_PRECONDITIONS_NOT_UNIVERSALLY_MET",
            "v6_0_of_300_classification": "EMPIRICAL_RESULT_ON_IID_GAUSSIAN_NULL_GENERATOR_ONLY",
            "identified_violations": [
                "V1_EXPLORATORY_BIAS_IN_SIGNED_Z: future_signed_z = sign_i * (y_t - (slope_hat*x_t + ic_hat + mid_d)) retains nonzero exploratory intercept/slope error under H0; when side sampling is imbalanced, E[z_i] != 0 and FPR inflates far above alpha.",
                "V2_MAXIMAL_INVARIANT_FILTRATION: Perez-Ortiz et al. (2024) right-Haar t-eprocess requires maximal-invariant filtration G_n and i.i.d. N(0, sigma^2); Core observes raw unnormalized residuals and steers adaptively.",
                "V3_DISTRIBUTIONAL_ROBUSTNESS: Gaussian t-eprocess lacks theoretical guarantee under heavy tails (Student-t2), AR(1) autocorrelation, non-stationary drift, and linear slope confounding.",
                "V4_PHASE2_NOT_COVERED: K_max=10 union bound covers Phase 1 DISCOVERY_EPROCESS (including relocks), but Phase 2 REV:* revisions use heuristic prospective accuracy rather than the e-process.",
            ],
            "exploratory_bias_monte_carlo": mc,
            "adversarial_null_stress_test_v6_3": adv,
        },
        "v5_vs_v6_3_same_worlds_safe_yield": v5v6,
        "shift_cutoff_failure_taxonomy_v6_3": cutoff_tax,
        "h_i_baseline_fairness_audit": hi_audit,
    }
    ART_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ART_DIR / "phase_a_independent_audit.json"
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("\n=== GATE 0 EXPLORATORY BIAS MONTE CARLO ===")
    for k, v in mc.items():
        print(f"  {k:48s}: signed_z_FPR={v['signed_z_fpr']:.4f} | paired_w_FPR={v['paired_w_fpr']:.4f} (alpha=0.01)")

    print("\n=== GATE 0 ADVERSARIAL NULL STRESS-TEST ON UNTOUCHED core_v6_3 (20 worlds/regime) ===")
    for reg, v in adv.items():
        print(f"  {reg:22s}: FP={v['fp_worlds']:2d}/{v['n_worlds']} ({v['world_fpr']:.2%}) rules={v['total_fp_rules']:2d} Q={v['mean_questions']:5.1f} alloc={v['mean_tests_allocated']:.2f}")

    print("\n=== SAME-WORLD FAIR COMPARISON: v5 vs v6.3 (16 fresh worlds) ===")
    for tag, s in v5v6["summary"].items():
        print(f"  {tag:6s}: L1={s['law1_rate']:.2f} L2={s['law2_rate']:.2f} Both={s['both_rate']:.2f} Safe>=1={s['safe_yield_ge1_law_zero_fp']:.2f} SafeBoth={s['safe_yield_both_laws_zero_fp']:.2f} FP={s['mean_fp']:.3f} MSE={s['laws_mean_mse']:.4f}")

    print("\n=== SHIFT_CUTOFF 5-WAY FAILURE TAXONOMY ON core_v6_3 (16 worlds) ===")
    for b, cnt in sorted(cutoff_tax["taxonomy_counts"].items()):
        print(f"  {b:52s}: {cnt:2d}/16")

    print("\n=== H / I BASELINE FAIRNESS AUDIT (ACTION STARVATION CHECK) ===")
    for arm, s in hi_audit.items():
        print(f"  {arm:4s}: min_samples={s['mean_min_action_samples']:5.1f} starved(<7)={s['mean_starved_actions_lt7']:.2f}/6 max_share={s['mean_max_single_action_share']:.2%} L1_act={s['mean_law1_action_samples']:5.1f} L2_act={s['mean_law2_action_samples']:5.1f}")


if __name__ == "__main__":
    main()
