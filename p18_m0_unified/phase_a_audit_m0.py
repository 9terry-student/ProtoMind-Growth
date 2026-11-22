"""Phase A — Independent Code Audit, Negative-Result Re-Analysis (A1),
and Unified Statistical Safety Audit (A2) for P18-M0.

Read-only audit of:
  - p18_v8/core_v8_1.py (and inherited p18_v7/core_v7_1.py, core_v7_2.py)
  - p18_v9_e2/core_e2.py
  - p18_v8/artifacts/CONFIRMATION_RESULT_V8.json

Outputs:
  - p18_m0_unified/artifacts/phase_a_m0_audit.json
"""

from __future__ import annotations

import ast
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from statistics import mean
import sys
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _sha_file(p: Path) -> str:
    return sha256(p.read_bytes()).hexdigest()


def _extract_class_methods(path: Path) -> Dict[str, Any]:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    classes: Dict[str, Dict[str, Any]] = {}
    imports: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                imports.append(a.name)
        elif isinstance(node, ast.ImportFrom):
            imports.append(node.module or "")
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            bases = [ast.unparse(b) for b in node.bases]
            methods = [n.name for n in node.body if isinstance(n, ast.FunctionDef)]
            classes[node.name] = {
                "bases": bases,
                "methods": methods,
                "lineno": node.lineno,
            }
    return {
        "file": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "sha256": _sha_file(path),
        "n_lines": len(src.splitlines()),
        "imports": sorted(set(imports)),
        "classes": classes,
        "has_contested_token": "CONTESTED" in src,
        "has_retracted_token": "RETRACTED" in src,
        "has_local_calib_token": "_try_local_cut_calibration" in src,
        "has_partition_2d_token": "PARTITION_2D" in src,
        "has_product_2d_token": "PRODUCT_2D" in src,
        "has_delapena_token": "delapena" in src.lower(),
    }


def audit_code_fragmentation() -> Dict[str, Any]:
    v8_meta = _extract_class_methods(REPO_ROOT / "p18_v8/core_v8_1.py")
    v71_meta = _extract_class_methods(REPO_ROOT / "p18_v7/core_v7_1.py")
    v72_meta = _extract_class_methods(REPO_ROOT / "p18_v7/core_v7_2.py")
    v9_meta = _extract_class_methods(REPO_ROOT / "p18_v9_e2/core_e2.py")

    # Verify whether E2SynthesisCore inherits from SelfInquiryCoreV8
    e2_bases = v9_meta["classes"].get("E2SynthesisCore", {}).get("bases", [])
    v8_bases = v8_meta["classes"].get("SelfInquiryCoreV8", {}).get("bases", [])
    v9_inherits_v8 = any("V8" in b or "V7" in b for b in e2_bases)

    capability_matrix = [
        {
            "axis": "1_1d_and_2d_relation_discovery",
            "v8_tested": "1D threshold rules (joint OLS + threshold) on Law1 & chained Law2; ZERO 2D synthesis.",
            "v9_tested": "1D threshold (SIMPLE_1D 40/40) + 2D residual synthesis (PARTITION_2D, PRODUCT_2D: 97/120 = 80.8%).",
            "common_mechanism": "Residual-variance-triggered candidate search over numeric sensors with LOO/CV pre-screening.",
            "semantically_equivalent_diff_repr": "v8 fit_joint_ols_threshold (slope+intercept+delta[0,1]) vs v9 _fit_1d_threshold_loo (quiet-alpha residual + m0/m1).",
            "intentionally_excluded_in_v9_static": "Chained Law1->Law2 prerequisite discovery (v9 tested single static law per world).",
            "required_for_unified_m0": "Single unified candidate pipeline discovering 1D and 2D laws concurrently from shared observe() ledger.",
        },
        {
            "axis": "2_candidate_generation_and_locking",
            "v8_tested": "locked_tests dict keyed by candidate_key with sequential alpha_k error-spending allocation.",
            "v9_tested": "locked_candidates dict keyed by claim 'a:t' with separate max_1d_locks=8 & max_2d_locks=12 caps.",
            "common_mechanism": "Strict pre-approval parameter freeze (lock_step) separating exploratory fit from prospective testing.",
            "semantically_equivalent_diff_repr": "v8 locked_tests vs v9 locked_candidates (both lock exploratory params before collecting prospective samples).",
            "intentionally_excluded_in_v9_static": "Multi-candidate Hold competition on a single claim (v9 overwrites single 'a:t' slot).",
            "required_for_unified_m0": "Unified Hold pool supporting concurrent 1D/2D discovery locks AND revision candidates without overwriting Live.",
        },
        {
            "axis": "3_internal_question_generation_and_action_selection",
            "v8_tested": "Directive-free questions (SCOPE_LIMIT, BOUNDARY_CHECK, CUT_REFINE, REFUTATION, PREREQ_REUSE) + 1D steering.",
            "v9_tested": "Structured 2D quadrant-disagreement questions (COMPOSITE_2D_DISCRIMINATION) + 2-sensor quadrant steering.",
            "common_mechanism": "Core-internal numeric question generation driving active sensor steering without oracle hints.",
            "semantically_equivalent_diff_repr": "v8 target_side steering vs v9 target_quadrant 2-sensor steering.",
            "intentionally_excluded_in_v9_static": "BOUNDARY_CHECK, CUT_REFINE, and REFUTATION questions.",
            "required_for_unified_m0": "Single question generator emitting 1D, 2D, boundary-check, and refutation questions with explicit competing_hypotheses.",
        },
        {
            "axis": "4_prospective_approval_and_error_budget",
            "v8_tested": "Matched-time paired W_k with group_invariant_t_evalue + delapena_symmetry_evalue + union-bound alpha_k.",
            "v9_tested": "1D paired W_k + 2D prospective squared-error difference D_k = e1^2 - e2^2 - delta_comp with dual t & de la Pena e-values.",
            "common_mechanism": "Dual parametric (group-invariant t) + non-parametric (de la Pena self-normalized) sequential e-values.",
            "semantically_equivalent_diff_repr": "v8 delapena_symmetry_evalue vs v9 delapena_evalue (same self-normalized supermartingale family).",
            "intentionally_excluded_in_v9_static": "Phase-2 prospective paired-improvement revision gate (v9 had no Phase-2 revision).",
            "required_for_unified_m0": "Explicitly budgeted 1D + 2D discovery e-processes + conservative Hold-vs-Live paired revision gate.",
        },
        {
            "axis": "5_counterexample_detection_and_structural_revision",
            "v8_tested": "ACTIVE -> CONTESTED -> REVISED / RESTORED / RETRACTED, local cut calibration, paired-improvement veto (48.4% P2 recovery; SHIFT_CUTOFF 8/27).",
            "v9_tested": "NOT IMPLEMENTED (0 lines of CONTESTED/RETRACTED/revision logic in core_e2.py).",
            "common_mechanism": "None (architectural disconnect flagged by Argon 2026-11-22 audit).",
            "semantically_equivalent_diff_repr": "None.",
            "intentionally_excluded_in_v9_static": "Entire Phase-2 dynamic refutation subsystem was omitted from static E2 prototype.",
            "required_for_unified_m0": "Unified ACTIVE->CONTESTED->REVISED/RESTORED/RETRACTED lifecycle covering BOTH 1D and 2D rules, separating noise, boundary imprecision, param shift, and structural shift.",
        },
        {
            "axis": "6_functional_knowledge_preservation",
            "v8_tested": "44/44 (100%) conditional functional retention (44/64 = 68.75% all-world), 42/44 strict revision invariance, 0% functional damage.",
            "v9_tested": "Static worlds only (no Phase-2 shift -> preservation under concurrent shift untested).",
            "common_mechanism": "Claim-keyed isolation prevents cross-action weight overwriting, though vulnerable to spurious self-retraction on noise/boundaries.",
            "semantically_equivalent_diff_repr": "None.",
            "intentionally_excluded_in_v9_static": "Non-stationary retention & noise-vs-shift selectivity.",
            "required_for_unified_m0": "Selective counterexample & local cut calibration protecting unaffected 1D/2D rules under both NO_SHIFT, NOISE_SHIFT_ONLY, and concurrent shifts on other laws (including shared-sensor & shared-action worlds).",
        },
        {
            "axis": "7_planning_reuse_of_stored_relations",
            "v8_tested": "Chained prerequisite steering (Law1->Law2) + multi-step BFS goal planner (ALLOW 42.97% vs DENY 0.39%).",
            "v9_tested": "Depth-4 BFS goal planner using 1D+2D knowledge (ALLOW 74.6% vs DROP_2D 45.8%, DENY 46.0%).",
            "common_mechanism": "One-step predictive transition model predict_next_state() rolled out inside BFS planner.",
            "semantically_equivalent_diff_repr": "v8 predict_next_state (routed 1D) vs v9 predict_next_state (routed 1D+2D).",
            "intentionally_excluded_in_v9_static": "Post-revision goal planning comparing revised vs stale models.",
            "required_for_unified_m0": "Single predict_next_state() reading Live 1D+2D records, evaluated under ALLOW / DROP_REVISED / REPLACE_STALE / BLOCK_UNAFFECTED / SHUFFLE.",
        },
        {
            "axis": "8_checkpoint_restore_and_provenance",
            "v8_tested": "Bit-exact SHA-256 checkpoint/restore, revision/parent_revision, origin_question_id, retrieval_log.",
            "v9_tested": "Bit-exact SHA-256 checkpoint/restore, HUMAN_PRIOR_GRAMMAR_DISCLOSURE, PROVENANCE_CORE_SYNTHESIS, synthesis_log.",
            "common_mechanism": "Deterministic JSON-serializable state snapshot + SHA-256 digest verification.",
            "semantically_equivalent_diff_repr": "v8 _checkpoint_view() vs v9 checkpoint().",
            "intentionally_excluded_in_v9_static": "Immutable historical model snapshots + parent_revision lineage + concept_id/depends_on fields.",
            "required_for_unified_m0": "Unified KnowledgeRecord with concept_id, rule_id, depends_on, revision_id, parent_revision, Live/Hold/Snapshot tiers, provenance, validity_scope, and reuse_log (Depth-2 M1 ready).",
        },
    ]

    return {
        "source_files": {"v8": v8_meta, "v7_1": v71_meta, "v7_2": v72_meta, "v9_e2": v9_meta},
        "v9_inherits_v8": v9_inherits_v8,
        "judgment": (
            "Static E2 prototype (v9) was scientifically valid for testing static 2D representation synthesis, "
            "but omitted v8's dynamic refutation/preservation subsystem entirely because E2SynthesisCore was "
            "authored as a standalone class rather than unified with SelfInquiryCoreV8. P18-M0 resolves this "
            "fragmentation by testing whether 1D+2D discovery, selective revision, preservation, and planning "
            "genuinely accumulate inside ONE UnifiedInquiryCore."
        ),
        "capability_matrix_8_axes": capability_matrix,
    }


def _paired_perm_p(diffs: Sequence[float], *, n_perm: int = 10000, seed: int = 18001) -> float:
    arr = np.asarray(diffs, dtype=float)
    obs = float(np.mean(arr))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(arr)))
    null_means = np.mean(signs * arr[None, :], axis=1)
    # Two-sided exact permutation p-value (since reversal was exploratory post-hoc!)
    return round(float((np.sum(np.abs(null_means) >= abs(obs) - 1e-12) + 1) / (n_perm + 1)), 6)


def audit_a1_v8_negative_results() -> Dict[str, Any]:
    raw = json.loads((REPO_ROOT / "p18_v8/artifacts/CONFIRMATION_RESULT_V8.json").read_text(encoding="utf-8"))
    main = raw["main_64_worlds"]
    per_world = main["per_world"]
    s_a = main["summary_by_arm"]["A"]
    s_bq = main["summary_by_arm"]["A_REUSE_BLOCK_QGEN"]

    # 1. Exact shift-kind breakdown for Arm A
    by_sk: Dict[str, Dict[str, Any]] = {}
    for sk in ("SHIFT_INVERT", "SHIFT_SENSOR", "SHIFT_CUTOFF"):
        sub = [w["arms"]["A"]["phase2_refutation"] for w in per_world if w["shift_kind"] == sk]
        rec_k = sum(1 for r in sub if r["shifted_law_recovered"])
        failed = [r for r in sub if not r["shifted_law_recovered"]]
        by_sk[sk] = {
            "n": len(sub),
            "recovered_k": rec_k,
            "recovered_rate": round(rec_k / len(sub), 4),
            "p2_shifted_mse_mean": round(mean(r["shifted_law_mse_post"] for r in sub), 5),
            "mean_local_calibs_p2": round(mean(r.get("local_calibrations_p2", 0) for r in sub), 3),
            "mean_paired_vetoes": round(mean(r.get("p2_paired_vetoes", 0) for r in sub), 3),
            "mean_revisions": round(mean(r.get("revisions_total", 0) for r in sub), 3),
            "failed_mean_paired_vetoes": round(mean(r.get("p2_paired_vetoes", 0) for r in failed), 3) if failed else 0.0,
            "failed_mean_refut_q": round(mean(r.get("refutation_questions_generated", 0) for r in failed), 2) if failed else 0.0,
        }

    # 2. Exact A_REUSE_BLOCK_QGEN vs A paired two-sided tests (post-hoc exploratory!)
    d_both = [float(w["arms"]["A_REUSE_BLOCK_QGEN"]["phase1"]["safe_yield_both"]) - float(w["arms"]["A"]["phase1"]["safe_yield_both"]) for w in per_world]
    d_rec = [float(w["arms"]["A_REUSE_BLOCK_QGEN"]["phase2_refutation"]["shifted_law_recovered"]) - float(w["arms"]["A"]["phase2_refutation"]["shifted_law_recovered"]) for w in per_world]
    d_mse = [float(w["arms"]["A"]["phase2_refutation"]["shifted_law_mse_post"]) - float(w["arms"]["A_REUSE_BLOCK_QGEN"]["phase2_refutation"]["shifted_law_mse_post"]) for w in per_world]
    d_goal = [float(w["arms"]["A_REUSE_BLOCK_QGEN"]["phase2_refutation"]["post_p2_goal_allow_success"]) - float(w["arms"]["A"]["phase2_refutation"]["post_p2_goal_allow_success"]) for w in per_world]

    # 3. Denominator separation for unaffected knowledge retention
    n_total = len(per_world)
    n_known = sum(1 for w in per_world if w["arms"]["A"]["phase2_refutation"]["unaffected_law_was_known"])
    n_func = sum(1 for w in per_world if w["arms"]["A"]["phase2_refutation"]["unaffected_law_was_known"] and w["arms"]["A"]["phase2_refutation"]["unaffected_functional_retained"])
    n_strict = sum(1 for w in per_world if w["arms"]["A"]["phase2_refutation"]["unaffected_law_was_known"] and w["arms"]["A"]["phase2_refutation"]["unaffected_law_retained"])

    return {
        "v8_confirmation_sha256": _sha_file(REPO_ROOT / "p18_v8/artifacts/CONFIRMATION_RESULT_V8.json"),
        "shift_kind_arm_A": by_sk,
        "retention_denominator_separation": {
            "total_eligible_worlds": n_total,
            "p1_unaffected_discovered": n_known,
            "p1_unaffected_discovered_rate": round(n_known / n_total, 4),
            "conditional_functional_retained": f"{n_func}/{n_known}",
            "conditional_functional_retained_rate": round(n_func / n_known, 4),
            "unconditional_all_worlds_discovered_and_retained": f"{n_func}/{n_total}",
            "unconditional_all_worlds_rate": round(n_func / n_total, 4),
            "conditional_strict_revision_unchanged": f"{n_strict}/{n_known}",
            "conditional_strict_rate": round(n_strict / n_known, 4),
            "unnecessary_revisions": n_known - n_strict,
        },
        "block_qgen_reversal_exploratory_audit": {
            "epistemic_status": "POST_HOC_EXPLORATORY_MULTI_METRIC_OBSERVATION_NOT_CAUSAL_PROOF",
            "arm_A_summary": {
                "p1_both_laws_rate": s_a["p1_both_laws_rate"],
                "p2_shifted_recovery_rate": s_a["p2_shifted_recovery_rate"],
                "p2_shifted_mse_mean": s_a["p2_shifted_mse_mean"],
                "p2_post_goal_allow": s_a["p2_post_goal_allow_success"],
                "p2_strict_retention": s_a["p2_unaffected_retention_rate"],
            },
            "arm_BLOCK_QGEN_summary": {
                "p1_both_laws_rate": s_bq["p1_both_laws_rate"],
                "p2_shifted_recovery_rate": s_bq["p2_shifted_recovery_rate"],
                "p2_shifted_mse_mean": s_bq["p2_shifted_mse_mean"],
                "p2_post_goal_allow": s_bq["p2_post_goal_allow_success"],
                "p2_strict_retention": s_bq["p2_unaffected_retention_rate"],
            },
            "paired_two_sided_perm_p_unadjusted": {
                "p1_both_laws_diff": {"mean_diff": round(mean(d_both), 4), "p_two_sided": _paired_perm_p(d_both, seed=18011)},
                "p2_recovery_diff": {"mean_diff": round(mean(d_rec), 4), "p_two_sided": _paired_perm_p(d_rec, seed=18012)},
                "p2_mse_improvement_bq_over_a": {"mean_diff": round(mean(d_mse), 5), "p_two_sided": _paired_perm_p(d_mse, seed=18013)},
                "p2_goal_diff": {"mean_diff": round(mean(d_goal), 4), "p_two_sided": _paired_perm_p(d_goal, seed=18014)},
            },
            "hypothesis_for_m0_diagnostic": (
                "In v8, prereq-reuse questions consumed steering steps on Law1->Law2 before Law1/Law2 "
                "refutation or boundary exploration completed. M0 Phase B-3 directly isolates question "
                "diversity, prior-law reference rate, steering reachability, discovery latency, and revision delay."
            ),
        },
    }


def _t_evalue(xs: Sequence[float], tau: float = 0.8) -> float:
    n = len(xs)
    if n < 2:
        return 1.0
    m = sum(xs) / n
    if m <= 0.0:
        return 0.0
    ss = sum((x - m) ** 2 for x in xs)
    var = max(ss / (n - 1), 1e-8)
    t_sq = (m * m) / (var / n)
    df = n - 1
    log_bf = -0.5 * math.log(1.0 + n * tau * tau) + 0.5 * n * math.log(
        (1.0 + t_sq / df) / (1.0 + t_sq / (df * (1.0 + n * tau * tau)))
    )
    return math.exp(min(log_bf, 50.0))


def _dp_evalue(xs: Sequence[float], scale: float = 0.25) -> float:
    if len(xs) == 0:
        return 1.0
    s_sum = sum(xs)
    v_sum = sum(x * x for x in xs)
    base_lam = 1.0 / max(abs(scale), 0.12)
    vals = [math.exp(min(50.0, (base_lam * m) * s_sum - 0.5 * ((base_lam * m) ** 2) * v_sum)) for m in (0.08, 0.20, 0.45, 1.0, 2.2)]
    return sum(vals) / len(vals)


def audit_a2_unified_statistical_safety(n_trials: int = 400, seed: int = 980001) -> Dict[str, Any]:
    """Monte Carlo + theoretical scope audit of combined 1D + 2D + Phase-2 revision gates."""
    rng = np.random.default_rng(seed)

    def _run_2d_seq(scenario: str) -> Dict[str, Any]:
        fp_t = 0
        fp_dp = 0
        fp_dual = 0
        max_n = 32
        delta_comp = 0.025
        for _ in range(n_trials):
            diffs: List[float] = []
            prev_e = 0.0
            hit_t = hit_dp = hit_dual = False
            for k in range(max_n):
                if scenario == "S1_GAUSSIAN_H0_LOCKED":
                    g = float(rng.choice([-0.8, 0.8]))
                    eps = float(rng.normal(0.0, 0.25))
                    dk = g * eps - delta_comp
                elif scenario == "S2_HEAVY_TAIL_STUDENT_T3":
                    g = float(rng.choice([-0.8, 0.8]))
                    eps = float(rng.standard_t(df=3) * 0.15)
                    dk = g * eps - delta_comp
                elif scenario == "S3_HETEROSCEDASTIC_SYMM":
                    g = float(rng.choice([-1.4, -0.3, 0.3, 1.4]))
                    eps = float(rng.normal(0.0, 0.15 + 0.35 * abs(g)))
                    dk = g * eps - delta_comp
                elif scenario == "S4_TRUE_1D_IMPERFECT_LOCK_BIAS":
                    # Locked 1D model has estimation bias 0.22 -> e1^2 - e2^2 has positive drift +0.0484 - 0.025 = +0.0234!
                    g = float(rng.choice([-0.7, 0.7]))
                    eps = float(rng.normal(0.0, 0.18))
                    dk = 0.0484 + g * eps - delta_comp
                elif scenario == "S5_AR1_AUTOCORRELATED_0_7":
                    g = 0.8  # Adaptive sampling keeps g fixed positive -> AR(1) residuals correlate!
                    eps = 0.7 * prev_e + math.sqrt(1.0 - 0.49) * float(rng.normal(0.0, 0.25))
                    prev_e = eps
                    dk = g * eps - delta_comp
                else:
                    raise ValueError(scenario)
                diffs.append(dk)
                if len(diffs) >= 10:
                    et = _t_evalue(diffs, tau=0.8)
                    ed = _dp_evalue(diffs, scale=0.25)
                    if et >= 2400.0:
                        hit_t = True
                    if ed >= 50.0:
                        hit_dp = True
                    if et >= 2400.0 and ed >= 50.0:
                        hit_dual = True
            fp_t += int(hit_t)
            fp_dp += int(hit_dp)
            fp_dual += int(hit_dual)
        return {
            "n_trials": n_trials,
            "fp_rate_t_only_2400": round(fp_t / n_trials, 5),
            "fp_rate_dp_only_50": round(fp_dp / n_trials, 5),
            "fp_rate_dual_gate": round(fp_dual / n_trials, 5),
        }

    # S6: Combined lock-budget inflation (8x 1D + 12x 2D = 20 locks per world)
    fp_uncapped_20 = 0
    fp_union_capped_20 = 0
    for _ in range(n_trials):
        hit_unc = False
        hit_cap = False
        for _lk in range(20):
            ws = rng.normal(0.0, 0.25, size=18)
            for m in range(6, 19):
                et = _t_evalue(ws[:m], tau=0.8)
                ed = _dp_evalue(ws[:m], scale=0.25)
                if et >= 100.0 and ed >= 10.0:
                    hit_unc = True
                if et >= 2400.0 and ed >= 50.0:
                    hit_cap = True
        fp_uncapped_20 += int(hit_unc)
        fp_union_capped_20 += int(hit_cap)

    # S7: Phase-2 Noise Shift Only (noise std jumps 0.015 -> 0.055, NO law shift)
    fp_naive_rev = 0
    fp_selective_rev = 0
    for _ in range(n_trials):
        errs_sq = (rng.normal(0.0, 0.055, size=24)) ** 2
        if sum(1 for e in errs_sq if e >= 0.05) >= 2:
            fp_naive_rev += 1
        if sum(1 for e in errs_sq if e >= 0.22) >= 2 or sum(1 for e in errs_sq if e >= 0.14) >= 4:
            fp_selective_rev += 1

    return {
        "scenarios_2d_sequential": {
            sc: _run_2d_seq(sc)
            for sc in (
                "S1_GAUSSIAN_H0_LOCKED",
                "S2_HEAVY_TAIL_STUDENT_T3",
                "S3_HETEROSCEDASTIC_SYMM",
                "S4_TRUE_1D_IMPERFECT_LOCK_BIAS",
                "S5_AR1_AUTOCORRELATED_0_7",
            )
        },
        "S6_COMBINED_20_LOCKS_BUDGET_AUDIT": {
            "n_trials": n_trials,
            "locks_per_world": 20,
            "fp_rate_weak_thresh_100_10": round(fp_uncapped_20 / n_trials, 5),
            "fp_rate_union_hardened_2400_50": round(fp_union_capped_20 / n_trials, 5),
        },
        "S7_NOISE_SHIFT_ONLY_STD_0_055": {
            "n_trials": n_trials,
            "naive_ce_trigger_rate_0_05": round(fp_naive_rev / n_trials, 5),
            "selective_ce_trigger_rate_0_22": round(fp_selective_rev / n_trials, 5),
        },
        "proved_vs_empirical_boundary": {
            "proved_anytime_valid": (
                "Under fixed locked candidate vs fixed locked baseline (H0_locked) with conditionally "
                "symmetric zero-mean noise given past filtration F_{k-1}, de la Pena self-normalized "
                "supermartingale satisfies E[E_t] <= 1 (Ville's inequality gives P(sup E_t >= 1/alpha) <= alpha). "
                "Combined across <= K locks via union bound alpha_k summing to <= alpha_world."
            ),
            "empirical_only_not_proved": (
                "1) H0_1D_suffices when locked 1D baseline has estimation bias^2 > delta_comp (S4 shows nonzero FP); "
                "2) AR(1) autocorrelated errors under fixed-sign adaptive steering (S5); "
                "3) Non-stationary drift; "
                "4) Phase-2 revision gates after CONTESTED transition (empirically controlled via Hold-vs-Live "
                "paired improvement + de la Pena e-value, NOT claimed as theoretical anytime-valid FWER)."
            ),
        },
    }


def main() -> None:
    report = {
        "schema": "pm_p18_m0_phase_a_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "code_fragmentation_audit": audit_code_fragmentation(),
        "a1_v8_negative_results": audit_a1_v8_negative_results(),
        "a2_unified_statistical_safety": audit_a2_unified_statistical_safety(n_trials=400),
    }
    out_path = REPO_ROOT / "p18_m0_unified/artifacts/phase_a_m0_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("=== PHASE A INDEPENDENT AUDIT COMPLETE ===")
    cf = report["code_fragmentation_audit"]
    print("v9 inherits v8:", cf["v9_inherits_v8"], "| v9 has CONTESTED:", cf["source_files"]["v9_e2"]["has_contested_token"])
    a1 = report["a1_v8_negative_results"]
    print("v8 SHIFT_CUTOFF:", a1["shift_kind_arm_A"]["SHIFT_CUTOFF"])
    print("v8 Retention:", a1["retention_denominator_separation"])
    print("v8 BLOCK_QGEN exploratory p-vals:", a1["block_qgen_reversal_exploratory_audit"]["paired_two_sided_perm_p_unadjusted"])
    a2 = report["a2_unified_statistical_safety"]
    print("A2 2D seq MC:", a2["scenarios_2d_sequential"])
    print("A2 S6 20-lock budget:", a2["S6_COMBINED_20_LOCKS_BUDGET_AUDIT"])
    print("A2 S7 Noise shift:", a2["S7_NOISE_SHIFT_ONLY_STD_0_055"])
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
