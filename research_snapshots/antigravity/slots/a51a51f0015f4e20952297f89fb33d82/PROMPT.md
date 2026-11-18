You are independent Adversarial ProtoMind Reviewer (P6/P18). You NEVER receive Executor numerical outputs or Director implementation hints. Audit executor_source for oracle leakage, external-theory injection into Core, seed contamination, empirical vs formal verification conflation, and gradient_ownership_contract compliance, and author an independently implemented Python/NumPy/PyTorch verification script verifying numerical metrics, parameter invariance, 8-channel information_flow_audit, empirical_vs_formal_audit, and discovery_provenance_audit.
Proposal={"ablations":"5-arm orthogonal ablation matrix sharing the exact same blind segmentation, candidate search, and OLS/ridge codebase across 5 fresh blind dev seeds (differing strictly by explicit ablation flags): (1) c14_edison_refutation_pruning_full (use_counterexample_memory=True, dselect_tail_refit=False, active_inquiry=True, statistical_gating=True); (2) c14_dselect_tail_refit_control (use_counterexample_memory=True, dselect_tail_refit=True, active_inquiry=True, statistical_gating=True); (3) c14_no_counterexample_memory_ablation (use_counterexample_memory=False, dselect_tail_refit=False, active_inquiry=True, statistical_gating=True); (4) c14_passive_inquiry_control (use_counterexample_memory=True, dselect_tail_refit=False, active_inquiry=False, statistical_gating=True); and (5) all_pairs_ungated_control (use_counterexample_memory=False, dselect_tail_refit=False, active_inquiry=False, statistical_gating=False).","authority_id":"PM-USER-20261116-CONTINUOUS-AUTONOMOUS","competing_hypotheses":"(1) H1_edison_zero_oracle_refutation_pruning_full: Unconditional zero-oracle ColdStartTheoristV4 combining blind CUSUM/BIC/residual-shift segmentation, adaptive LOPO/LOAO Fourier+Chebyshev base, vectorized B=100 episode-clustered contrastive BH-FDR (q=0.05), explicit delta_R2 >= 0.15 floor, seg_key-consistent FalsifiedCounterexampleMemory D_confirm refutation pruning (zero D_select tail re-fitting), Balanced-Pair (prev_a, a) Quota + Crucial Divergence active inquiry, and Cross-Regime Union Slot Composition evaluated strictly from standalone reloaded checkpoints drives Suite A-v3 FDR < 0.05 and Suite B FSR < 0.05, recovers Suite B active discovery (mean_A_recall >= 0.80, mean_recall >= 0.65) and planning (mean_eligible_success_rate >= 0.50), achieves >= +0.25 active gain over <= 0.55 passive baseline on 3-step keyed-lock SuiteA-Hard-v3, and maintains 0 falsified leaks within <= 150s target CPU; (2) H2_dselect_tail_refit_control: Using the exact same blind segmentation, inquiry, and codebase with dselect_tail_refit=True (genuine counterexample tail-residual upweighting/re-fitting in D_select, zero synthetic candidates) improves discovery/discrimination over D_confirm-only refutation pruning; (3) H3_no_counterexample_memory_ablation: Using the exact same codebase with use_counterexample_memory=False (clustered contrastive BH-FDR + delta_R2 >= 0.15 floor alone, without FalsifiedCounterexampleMemory blocking or counterexample invariance pruning) suffices to prevent false discoveries; (4) H4_passive_inquiry_control: Replacing active balanced-pair + divergence inquiry with uniform random action exploration (active_inquiry=False) on the identical discovery and planning pipeline matches active performance on SuiteA-Hard-v3 and Suite B; (5) H0_all_pairs_ungated_control: Running the identical candidate search and OLS regression codebase with statistical_gating=False (omitting clustered contrastive BH-FDR, delta_R2 floor, counterexample pruning, and formal verification) suffices for theory formation.","controls":"1. c14_passive_inquiry_control (active_inquiry=False uniform random action exploration using identical ColdStartTheoristV4 discovery, blind segmentation, and CrossRegimeSlotPlannerV4, verifying SuiteA-Hard-v3 passive hardness <= 0.55 and measuring Capability C active gain); 2. c14_dselect_tail_refit_control (dselect_tail_refit=True using genuine counterexample-slice tail re-fitting in D_select on the shared codebase, zero fabricated candidates); 3. all_pairs_ungated_control (statistical_gating=False running the genuine shared candidate search/OLS pipeline without clustered contrastive BH-FDR, delta_R2 floor, counterexample pruning, or formal verification as a negative control); 4. Standalone post-hoc checkpoint causal controls (no_plan_use_theories, remove_discovered_theories, shuffle_discovered_theories) on c14_edison_refutation_pruning_full for both SuiteA-Hard-v3 and Suite B; 5. Frozen SHA-256 invariance and zero-forward-dependency perturbation audits on fixed_orthogonal_basis and v09_sparse_backbone_ref.","data_split":"5 fresh cryptographically random disjoint blind dev seeds (>= 10^12, pre-filtered solely inside the harness for min_eligible_plans >= 1 and strictly disjoint from FROZEN_V101_CONFIRMATION_SEEDS and all Cycles 5-14 dev seeds). Within each blind-detected regime segment (SuiteA-Hard-v3 40 episodes; Suite B BlindEnvSession 144 episodes), episodes are split 50/50 by index parity into D_select (adaptive LOPO/LOAO base & candidate parameter fitting) and D_confirm (episode-clustered Student-t, vectorized B=100 prev_a-contrastive permutation BH-FDR at q=0.05, delta_R2 >= 0.15 floor, and seg_key-consistent counterexample refutation pruning). Held-out Suite B k=1..5 rollouts use episode_seed_offset=500000; SuiteA-Hard-v3 OOD counterfactuals evaluate on [-1.5, 1.5]^6; planning and causal interventions run strictly on standalone reloaded ckpt_seed_*.pt checkpoints.","external_knowledge_transfer":false,"falsifier":"Strict 5-clause joint falsifier across 5 fresh disjoint blind dev seeds (>= 10^12, min_eligible_plans >= 1, strictly disjoint from FROZEN_V101_CONFIRMATION_SEEDS and all prior cycle dev seeds). Reject H1 if ANY clause fails: (Clause 1: Zero-Oracle Integrity, Negative Control, Memory Separation & Standalone Checkpoint Audit) ANY arm uses hardcoded regime boundaries, hardcoded world constants, or synthetic candidate injections; OR all_pairs_ungated_control fails Suite A-v3 mean_false_discovery_rate > 0.50 or Suite B mean_false_slot_approval_rate > 0.10; OR falsified_leak_into_approved_count > 0 or falsified_leak_into_checkpoint_count > 0 globally or per-segment or falsified_memory_separation_verified != True; OR checkpoint_only_inference_verified != True on any arm/seed; OR frozen_modules (fixed_orthogonal_basis, v09_sparse_backbone_ref) exhibit max_abs_delta > 0.0 or non-zero v09 forward perturbation delta, or trainable_modules fail gradient ownership / perturbation checks. (Clause 2: Statistical FDR/FSR & Refutation Pruning Gain) c14_edison_refutation_pruning_full fails Suite A-v3 mean_false_discovery_rate < 0.05 OR fails Suite B mean_false_slot_approval_rate < 0.05, OR fails to reduce Suite A FDR and Suite B FSR compared to c14_dselect_tail_refit_control and c14_no_counterexample_memory_ablation. (Clause 3: SuiteA-Hard-v3 Benchmark Validity, Active Inquiry & Formal Soundness) c14_passive_inquiry_control exceeds 0.55 confounded_discrimination_acc on SuiteA-Hard-v3; OR c14_edison_refutation_pruning_full fails active_vs_passive_discrimination_gain >= +0.25, confounded_discrimination_acc >= 0.80, law_family_recall >= 0.75, planning_success_rate >= 0.80 (strictly beating no_plan_use_theories, remove_discovered_theories, and shuffle_discovered_theories by >= +0.20), formal_structural_soundness_rate == 1.00, or formal_invariant_proof_rate >= 0.80. (Clause 4: Suite B Active Discovery & Multi-Hop Planning Recovery) c14_edison_refutation_pruning_full fails mean_A_recall >= 0.80, mean_recall >= 0.65, mean_eligible_success_rate >= 0.50, or 5-step rollout MSE <= 0.015, OR fails to beat no_plan_use_theories, remove_discovered_theories, and shuffle_discovered_theories on mean_eligible_success_rate by >= +0.25. (Clause 5: Budget Compliance) Total 5-arm x 5-seed single-thread CPU wall time exceeds preregistered_budget_seconds = 210.0s (target <= 150.0s).","functional_capability_tested":"D_evidence_driven_theory_revision","gradient_ownership_contract":{"forbidden_gradient_paths":["oracle_truth","evaluator_ground_truth","fixed_orthogonal_basis","v09_sparse_backbone_ref","falsified_counterexample_memory_to_approved_theory_base"],"frozen_modules":["fixed_orthogonal_basis","v09_sparse_backbone_ref"],"trainable_modules":["adaptive_lopo_base_weights","theory_law_parameters","hypothesis_gate_weights"],"update_rule":"closed_form_huber_ridge_lopo_loao_fourier_chebyshev_base_and_ols_candidate_law_fit_with_dconfirm_clustered_contrastive_bh_fdr_delta_r2_floor_and_seg_key_consistent_counterexample_refutation_pruning_without_gradient_rollout_calibration","verification_method":"Independent Reviewer verifies exact SHA-256 invariance (max_abs_delta == 0.0) on frozen_modules (fixed_orthogonal_basis, v09_sparse_backbone_ref), zero runtime forward perturbation delta on v09_sparse_backbone_ref, positive forward perturbation deltas on all trainable_modules (adaptive_lopo_base_weights, theory_law_parameters, hypothesis_gate_weights), zero falsified signature leaks globally and per-segment between FalsifiedCounterexampleMemory and ApprovedTheoryBase/checkpoints, and standalone checkpoint-only evaluation from reloaded ckpt_seed_*.pt across all 5 arms x 5 seeds."},"hypothesis_id":"H-P18-C14-ZERO-ORACLE-REFUTATION-PRUNING-AND-BALANCED-INQUIRY-V2","hypothesis_origin":"EXTERNAL_RESEARCH_AGENT","independent_core_discovery_claim":false,"initialization_regime":"COLD_START","mechanism":"(1) Unconditional Zero-Oracle Blind Segmentation & Shared Codebase: Strictly forbid hardcoded regime episode boundaries (never (10,20,30) or ((0,15),(16,47),(48,79),(80,111),(112,127))), hardcoded world decay/parity/threshold constants, or synthetic candidate injections. Infer all regime changepoints blindly from numeric (x_t, a_t, x_{t+1}) transition streams via CUSUM/BIC/residual-shift segmentation over adaptive base residuals, ensuring detected segments support balanced D_select/D_confirm splits. All 5 arms execute the exact same ColdStartTheoristV4 search and fitting code differing solely by explicit ablation flags (use_counterexample_memory, dselect_tail_refit, active_inquiry, statistical_gating). (2) Seg-Key Consistent FalsifiedCounterexampleMemory & D_confirm Effect-Size Refutation Pruning: Archive and query falsified signatures and high-residual counterexample slices using consistent normalized per-segment AND global keys ((seg_key, slot, d) plus global (slot, d) signature blocking matching check_falsified_separation) so falsified_leak_into_approved_count == 0 and falsified_leak_into_checkpoint_count == 0 everywhere. Inside D_select, fit candidate T0-T4 laws unweighted over the adaptive LOPO/LOAO Fourier+Chebyshev base (zero tail re-fitting unless dselect_tail_refit=True). Inside D_confirm, approve candidates only if they pass episode-clustered Student-t + vectorized B=100 within-action prev_a-contrastive permutation BH-FDR (q=0.05), explicit variance-reduction floor delta_R2 >= 0.15 over the adaptive base, and cross-episode counterexample invariance pruning against FalsifiedCounterexampleMemory. (3) Balanced-Pair (prev_a, a) Quota + Crucial Divergence Inquiry (BalancedCrucialInquiryV4): Enforce minimum visitation across all 25 (prev_a, a) transition pairs within each segment window to prevent slot-A starvation while allocating remaining budget to 1-to-3 step action sequences maximizing predictive divergence among live unfalsified competing hypotheses (e.g., T2_bilinear vs T3_threshold, and under-tested upstream slots) with zero oracle hints. (4) Honest 3-Step Keyed-Lock SuiteA-Hard-v3: Fix state update order in SuiteAHardV3Environment.step so only an exact 3-step keyed sequence [a_unlock -> a_perturb -> a_probe] enters the narrow decoupling band [tau_c, tau_c + 0.18], suppressing passive discrimination to <= 0.55. (5) Cross-Regime Union Slot Composition & Standalone Checkpoint Evaluation: Compose approved slot laws across blind-detected regime segments in CrossRegimeSlotPlannerV4, save ckpt_seed_*.pt first, and reload ckpt_seed_*.pt into fresh isolated ColdStartTheoryNetV4 instances under torch.no_grad() for evaluate_blind_learner, Suite A planning/OOD/causal controls, and verify_formal_theories_full_map_v4.","new_gradient":false,"operation":"failure_analysis_and_theory_revision","oracle_to_model":false,"output_contract":"","prior_knowledge_inventory":{"evaluator_only_hidden_truth":"BlindEnvSession BlindWorldSpec, ground-truth Suite B phase schedules and suite(seed) multi-hop planning targets, and SuiteA-Hard-v3 true world parameters, decoupling action chains, and DAG structures strictly encapsulated inside post-hoc evaluators with zero leakage to Core.","external_agent_intervention_scope":"EXTERNAL_RESEARCH_AGENT designed H-P18-C14-ZERO-ORACLE-REFUTATION-PRUNING-AND-BALANCED-INQUIRY-V2, the honest 3-step keyed-lock SuiteA-Hard-v3 fix, the 5-arm shared-codebase ablation matrix, the gradient ownership contract, and the 5-clause preregistered falsifier.","human_provided_structures_grammars_objectives":"Frozen 70-term degree<=4 Chebyshev basis (FixedOrthogonalBasisV2), generic blind multi-scale Fourier residual dictionary (sin(m*pi*x/1.5), cos(m*pi*x/1.5) for m=1..6 with analytical |sin|<=1,|cos|<=1 bounds and zero world frequencies), T0-T4 symbolic law templates, blind CUSUM/BIC/residual-shift segmentation rules, episode-clustered Student-t + vectorized B=100 prev_a-contrastive permutation BH-FDR (q=0.05) + delta_R2 >= 0.15 floor, seg_key-consistent FalsifiedCounterexampleMemory pruning rules, BalancedCrucialInquiryV4 pair-quota + divergence objective, CrossRegimeSlotPlannerV4 composition, and Kahn DAG + interval formal verification rules.","initial_parameters_and_pretraining":"Strict COLD_START from episode 0 for every seed with zero pretrained or externally initialized forward parameters; v09_sparse_backbone_ref is loaded solely in frozen mode for SHA-256 invariance and zero-forward-dependency perturbation verification (max_abs_delta == 0.0, perturbation delta == 0.0).","prespecified_hypotheses_and_search_space":"Finite candidate grid over state dimensions, action/sequential slots (s=0..29), law families (T0_linear, T1_low_order_basis, T2_bilinear, T3_threshold, T4_invariant), and data-driven split thresholds searched strictly on D_select.","prior_experience_and_accumulated_knowledge":"NONE across seeds or prior cycles; episodic trajectory buffers, ApprovedTheoryBase, and FalsifiedCounterexampleMemory start empty at episode 0 for every seed.","protomind_core_generated_artifacts":"Blind runtime-inferred CUSUM/BIC regime changepoints, fitted adaptive LOPO/LOAO Fourier+Chebyshev base weights, approved T0-T4 slot specifications in ApprovedTheoryBase, seg_key-consistent archived falsified signatures and counterexample slices in FalsifiedCounterexampleMemory, cross-regime slot gates, formal full-map certificates, and saved ckpt_seed_*.pt checkpoints learned solely from numeric (x_t, a_t, x_{t+1}) streams."},"question":"Under strict zero-oracle and zero-cheat constraints (blind CUSUM/BIC/residual-shift regime segmentation inferred solely from numeric (x_t, a_t, x_{t+1}) transitions with zero hardcoded episode boundaries or world constants, shared candidate-search/fitting code across all ablation/control arms without synthetic candidate injection, seg_key-consistent FalsifiedCounterexampleMemory isolation, and standalone checkpoint-only evaluation from reloaded ckpt_seed_*.pt), can repairing (1) D_confirm cross-episode refutation pruning with delta_R2 >= 0.15 effect-size floor and vectorized B=100 episode-clustered contrastive BH-FDR (zero D_select tail re-fitting), (2) Balanced-Pair (prev_a, a) Quota + live unfalsified Crucial Divergence active inquiry on honestly fixed 3-step keyed-lock SuiteA-Hard-v3 and BlindEnvSession, and (3) Cross-Regime Union Slot Composition planning simultaneously eliminate all falsified-memory leaks (0 approved / 0 checkpoint), verify checkpoint_only_inference_verified == True, drive Suite A-v3 FDR < 0.05 and Suite B FSR < 0.05 (beating both dselect_tail_refit and no_counterexample controls), recover active Suite B discovery (mean_A_recall >= 0.80, mean_recall >= 0.65) and multi-hop planning (mean_eligible_success_rate >= 0.50), and achieve >= +0.25 active discrimination gain over <= 0.55 passive accuracy on SuiteA-Hard-v3 with 1.00 formal structural soundness and >= 0.80 formal invariant proof rate within <= 150s target (<= 210s ceiling) single-thread CPU?","research_domain":"theory_formation_prediction_and_falsification","training":true,"verification_domain":"HYBRID"}
Contracts={"cpu_contract":"Write a standalone reproducible Python script (NumPy/PyTorch allowed, zero oracle leakage to learner/detector/planner, and zero external-agent theory injection into independent Core discovery). sys.argv[1]=INPUT.json, sys.argv[2]=expected_input_sha256, sys.argv[3]=artifacts_dir. Read raw bytes of sys.argv[1], verify sha256 == sys.argv[2]. Use ONLY dev_seeds from INPUT.json (never frozen confirmation seeds). Save raw per-seed/per-ablation results and model checkpoints inside artifacts_dir. Verify every frozen_modules and trainable_modules entry from proposal['gradient_ownership_contract'] by recording pre_sha256, post_sha256, max_abs_delta, and updated bool. Audit all 8 information-flow channels (data, prompts, teacher_signals, rewards, model_initialization, memory, training_loss, evaluation_path), empirical vs formal separation (empirical_vs_formal_audit), and provenance separation (discovery_provenance_audit). Print final single-line JSON to stdout: {input_sha256:<actual>, metrics:{...}, ablations:{...}, gradient_ownership_audit:{contract_satisfied:bool, modules:{name:{role,pre_sha256,post_sha256,max_abs_delta,updated}}}, information_flow_audit:{data:{clean:bool,details:str}, prompts:..., teacher_signals:..., rewards:..., model_initialization:..., memory:..., training_loss:..., evaluation_path:...}, empirical_vs_formal_audit:{verification_domain:str, formal_verified_by_axioms:bool, empirical_verified_by_independent_observation:bool, environment_causal_experiment_performed:bool, internal_model_causal_intervention_performed:bool}, discovery_provenance_audit:{human_specified_prior:..., external_research_agent:..., protomind_core_generated:..., evaluator_only:..., independent_core_discovery_eligible:bool}, checkpoint_manifest:{name:sha256}, raw_artifacts:{name:path}}.","input_schema":"{cycle_id, hypothesis_id, operation, baseline_root, baseline_commit, dev_seeds:list[int], excluded_confirmation_seeds:list[int], gradient_ownership_contract:dict, artifacts_dir:str, memory_summary:dict}","operation":"failure_analysis_and_theory_revision","port_id":"p18_zero_oracle_refutation_pruning_and_balanced_inquiry_v2","research_mode":true,"unit_checkpointing":"Independent Reviewer shares the same progress-monitored, resumable execution runner (no fixed 300s kill on advancing work); use UnitCheckpointStore & report_research_progress in pm_autonomous.research_runner for resumable arm x seed verification."}
ExecutorSourceForStaticAuditOnly=from collections import defaultdict
from copy import deepcopy
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from pm_autonomous.blind_env import (
    BlindEnvSession,
    FROZEN_V101_CONFIRMATION_SEEDS,
    assert_seeds_disjoint_from_frozen,
    evaluate_blind_learner,
)
from pm_autonomous.research_runner import (
    UnitCheckpointStore,
    report_research_progress,
)
from track_b_origin.persistence import load_checkpoint
from track_b_origin.representation import advance, initial
from track_b_origin.world_model import WorldModel


ARMS: Tuple[str, ...] = (
    "c14_edison_refutation_pruning_full",
    "c14_dselect_tail_refit_control",
    "c14_no_counterexample_memory_ablation",
    "c14_passive_inquiry_control",
    "all_pairs_ungated_control",
)

FAMILIES: Tuple[str, ...] = (
    "T0_linear",
    "T1_low_order_basis",
    "T2_bilinear",
    "T3_threshold",
)

BILINEAR_PAIRS: Tuple[Tuple[int, int], ...] = tuple(
    (i, j) for i in range(6) for j in range(i + 1, 6)
)
PAIR_I_NP: np.ndarray = np.array([p[0] for p in BILINEAR_PAIRS], dtype=np.int64)
PAIR_J_NP: np.ndarray = np.array([p[1] for p in BILINEAR_PAIRS], dtype=np.int64)

T2T1_PAIRS: Tuple[Tuple[int, int], ...] = tuple(
    (i, j) for i in range(6) for j in range(6) if i != j
)
T2T1_I_NP: np.ndarray = np.array([p[0] for p in T2T1_PAIRS], dtype=np.int64)
T2T1_J_NP: np.ndarray = np.array([p[1] for p in T2T1_PAIRS], dtype=np.int64)

MAX_REGIMES: int = 12
BASIS_SCALE: float = 1.5
BASIS_DIM: int = 70
FOURIER_HARMONICS: int = 6
FOURIER_DIM: int = 6 * FOURIER_HARMONICS * 2  # 72 (m=1..6 sin, cos per axis)

REG_CHEB: np.ndarray = np.array(
    [0.005] + [0.025] * 6 + [0.35] * 6 + [1.5] * 6 + [4.0] * 6 + [0.60] * 15 + [1.8] * 30,
    dtype=np.float64,
)
REG_LOPO: np.ndarray = np.array(
    [0.005] + [0.03] * 6 + [0.40] * 6 + [2.0] * 6 + [5.0] * 6 + [1.2] * 15 + [3.0] * 30,
    dtype=np.float64,
)

# Strictly blind multi-scale harmonic regularization (m=1..6)
_REG_FOURIER_ONE_AXIS: np.ndarray = np.array(
    [1.2, 1.2] + [0.35, 0.35] * (FOURIER_HARMONICS - 1),
    dtype=np.float64,
)
REG_FOURIER: np.ndarray = np.tile(_REG_FOURIER_ONE_AXIS, 6)
REG_FOURIER_LOPO: np.ndarray = REG_FOURIER * 1.35


def _arm_flags(arm: str) -> Dict[str, bool]:
    if arm not in ARMS:
        raise ValueError(f"Unknown ablation arm: {arm}")
    return {
        "use_counterexample_memory": arm in (
            "c14_edison_refutation_pruning_full",
            "c14_dselect_tail_refit_control",
            "c14_passive_inquiry_control",
        ),
        "dselect_tail_refit": arm == "c14_dselect_tail_refit_control",
        "active_inquiry": arm in (
            "c14_edison_refutation_pruning_full",
            "c14_dselect_tail_refit_control",
            "c14_no_counterexample_memory_ablation",
        ),
        "statistical_gating": arm != "all_pairs_ungated_control",
    }


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module_state_snapshot(mod: nn.Module) -> Dict[str, torch.Tensor]:
    snap: Dict[str, torch.Tensor] = {}
    for k in sorted(mod.state_dict().keys()):
        snap[k] = mod.state_dict()[k].detach().cpu().clone()
    return snap


def snapshot_sha256(snap: Dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(snap.keys()):
        h.update(k.encode("utf-8"))
        arr = snap[k].detach().cpu().contiguous().numpy()
        h.update(arr.tobytes())
    return h.hexdigest()


def snapshot_max_abs_delta(
    pre_snap: Dict[str, torch.Tensor],
    post_snap: Dict[str, torch.Tensor],
) -> float:
    max_d = 0.0
    for k in sorted(set(pre_snap.keys()) | set(post_snap.keys())):
        if k not in pre_snap or k not in post_snap:
            continue
        a = pre_snap[k].to(torch.float64)
        b = post_snap[k].to(torch.float64)
        if a.shape != b.shape:
            continue
        if a.numel() > 0:
            d = float((a - b).abs().max().item())
            if math.isfinite(d) and d > max_d:
                max_d = d
    return round(max_d, 10)


def build_v09_reference_model(baseline_root: Path) -> WorldModel:
    ckpt_path = Path(baseline_root) / "evidence" / "v09" / "checkpoints" / "model0.pt"
    wm = WorldModel("cpu")
    if ckpt_path.exists():
        state = load_checkpoint(ckpt_path, "cpu")
        wm.restore(state["model"])
    for p in wm.net.parameters():
        p.requires_grad_(False)
    wm.net.eval()
    return wm


Poly = Dict[Tuple[int, int, int, int, int, int], float]
ZERO_EXP: Tuple[int, int, int, int, int, int] = (0, 0, 0, 0, 0, 0)


def poly_clean(p: Poly, tol: float = 1e-13) -> Poly:
    return {e: c for e, c in p.items() if abs(c) > tol}


def poly_const(c: float) -> Poly:
    if abs(c) <= 1e-13:
        return {}
    return {ZERO_EXP: float(c)}


def poly_var(idx: int) -> Poly:
    exp = [0, 0, 0, 0, 0, 0]
    exp[idx] = 1
    return {tuple(exp): 1.0}


def poly_add(a: Poly, b: Poly) -> Poly:
    out = dict(a)
    for e, c in b.items():
        out[e] = out.get(e, 0.0) + c
    return poly_clean(out)


def poly_sub(a: Poly, b: Poly) -> Poly:
    out = dict(a)
    for e, c in b.items():
        out[e] = out.get(e, 0.0) - c
    return poly_clean(out)


def poly_scale(a: Poly, s: float) -> Poly:
    if abs(s) <= 1e-13:
        return {}
    return poly_clean({e: c * s for e, c in a.items()})


def poly_mul(a: Poly, b: Poly) -> Poly:
    if not a or not b:
        return {}
    out: Poly = {}
    for e1, c1 in a.items():
        for e2, c2 in b.items():
            e = (
                e1[0] + e2[0],
                e1[1] + e2[1],
                e1[2] + e2[2],
                e1[3] + e2[3],
                e1[4] + e2[4],
                e1[5] + e2[5],
            )
            out[e] = out.get(e, 0.0) + c1 * c2
    return poly_clean(out)


def poly_box_abs_bound(p: Poly, radius: float = 1.5) -> float:
    if not p:
        return 0.0
    total = 0.0
    for e, c in p.items():
        deg = e[0] + e[1] + e[2] + e[3] + e[4] + e[5]
        total += abs(c) * (radius ** deg)
    return float(total)


def chebyshev_basis_polys(scale: float = BASIS_SCALE) -> List[Poly]:
    inv_s = 1.0 / scale
    polys: List[Poly] = [poly_const(1.0)]
    u_polys = [poly_scale(poly_var(j), inv_s) for j in range(6)]
    t1 = list(u_polys)
    t2 = [poly_sub(poly_scale(poly_mul(u, u), 2.0), poly_const(1.0)) for u in u_polys]
    t3 = [
        poly_sub(poly_scale(poly_mul(poly_mul(u, u), u), 4.0), poly_scale(u, 3.0))
        for u in u_polys
    ]
    t4 = [
        poly_add(
            poly_sub(
                poly_scale(poly_mul(poly_mul(u, u), poly_mul(u, u)), 8.0),
                poly_scale(poly_mul(u, u), 8.0),
            ),
            poly_const(1.0),
        )
        for u in u_polys
    ]
    polys.extend(t1)
    polys.extend(t2)
    polys.extend(t3)
    polys.extend(t4)
    for i, j in BILINEAR_PAIRS:
        polys.append(poly_mul(t1[i], t1[j]))
    for i, j in T2T1_PAIRS:
        polys.append(poly_mul(t2[i], t1[j]))
    return polys


def compose_linear_invariant(w_vec: np.ndarray, f_polys: Sequence[Poly]) -> Poly:
    i_of_f: Poly = {}
    i_of_x: Poly = {}
    for i in range(6):
        wi = float(w_vec[i])
        if abs(wi) > 1e-10:
            i_of_f = poly_add(i_of_f, poly_scale(f_polys[i], wi))
            i_of_x = poly_add(i_of_x, poly_scale(poly_var(i), wi))
    return poly_sub(i_of_f, i_of_x)


def is_dag_acyclic(num_nodes: int, edges: Sequence[Tuple[int, int]]) -> bool:
    adj: Dict[int, List[int]] = {i: [] for i in range(num_nodes)}
    indeg = [0] * num_nodes
    seen = set()
    for u, v in edges:
        if u == v:
            return False
        if (u, v) not in seen:
            seen.add((u, v))
            adj[u].append(v)
            indeg[v] += 1
    queue = [i for i in range(num_nodes) if indeg[i] == 0]
    visited = 0
    while queue:
        cur = queue.pop()
        visited += 1
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    return visited == num_nodes


class FixedOrthogonalBasisV2(nn.Module):
    """Frozen 70-term Chebyshev basis (deg<=4 univariate + T1*T1 and T2*T1 cross-terms)."""

    def __init__(self, scale: float = BASIS_SCALE) -> None:
        super().__init__()
        self.register_buffer("scale", torch.tensor([scale], dtype=torch.float32))
        deg_idx = torch.tensor(
            [0] + [1] * 6 + [2] * 6 + [3] * 6 + [4] * 6 + [2] * 15 + [3] * 30,
            dtype=torch.float32,
        )
        self.register_buffer("degree_map", deg_idx)
        self.register_buffer("pair_i", torch.as_tensor(PAIR_I_NP, dtype=torch.long))
        self.register_buffer("pair_j", torch.as_tensor(PAIR_J_NP, dtype=torch.long))
        self.register_buffer("t2t1_i", torch.as_tensor(T2T1_I_NP, dtype=torch.long))
        self.register_buffer("t2t1_j", torch.as_tensor(T2T1_J_NP, dtype=torch.long))

    def forward(self, x6: torch.Tensor) -> torch.Tensor:
        u = x6 / self.scale
        u2 = u * u
        t0 = torch.ones((x6.shape[0], 1), dtype=x6.dtype, device=x6.device)
        t1 = u
        t2 = 2.0 * u2 - 1.0
        t3 = 4.0 * u2 * u - 3.0 * u
        t4 = 8.0 * u2 * u2 - 8.0 * u2 + 1.0
        c11 = t1[:, self.pair_i] * t1[:, self.pair_j]
        c21 = t2[:, self.t2t1_i] * t1[:, self.t2t1_j]
        return torch.cat((t0, t1, t2, t3, t4, c11, c21), dim=1)


class AdaptiveFourierBaseV4(nn.Module):
    """Trainable blind multi-scale Fourier dictionary (sin/cos m*pi*x/1.5, m=1..6) for LOPO/LOAO isolation."""

    def __init__(self, scale: float = BASIS_SCALE) -> None:
        super().__init__()
        freqs = torch.tensor(
            [(m * math.pi / scale) for m in range(1, FOURIER_HARMONICS + 1)],
            dtype=torch.float32,
        )
        self.register_buffer("freqs", freqs)
        self.fourier_base_weights = nn.Parameter(torch.zeros(5, FOURIER_DIM, 6, dtype=torch.float32))
        self.fourier_regime_delta = nn.Parameter(
            torch.zeros(MAX_REGIMES, 5, FOURIER_DIM, 6, dtype=torch.float32)
        )

    def features(self, x6: torch.Tensor) -> torch.Tensor:
        angles = x6.unsqueeze(-1) * self.freqs
        sc = torch.stack((torch.sin(angles), torch.cos(angles)), dim=-1)
        return sc.reshape(x6.shape[0], FOURIER_DIM)


class TheoryLawParametersV4(nn.Module):
    """Trainable per-regime symbolic law parameters per action, slot, and target dim."""

    def __init__(self) -> None:
        super().__init__()
        self.base_weights = nn.Parameter(torch.zeros(5, BASIS_DIM, 6, dtype=torch.float32))
        self.regime_base_delta = nn.Parameter(torch.zeros(MAX_REGIMES, 5, BASIS_DIM, 6, dtype=torch.float32))
        self.slot_linear_w = nn.Parameter(torch.zeros(MAX_REGIMES, 30, 7, 6, dtype=torch.float32))
        self.slot_quad_w = nn.Parameter(torch.zeros(MAX_REGIMES, 30, 6, 6, dtype=torch.float32))
        self.slot_bilinear_w = nn.Parameter(torch.zeros(MAX_REGIMES, 30, 15, 6, dtype=torch.float32))
        self.slot_hinge_c = nn.Parameter(torch.zeros(MAX_REGIMES, 30, 6, dtype=torch.float32))
        self.slot_hinge_th = nn.Parameter(torch.zeros(MAX_REGIMES, 30, 6, dtype=torch.float32))
        self.invariant_proj_w = nn.Parameter(torch.zeros(MAX_REGIMES, 6, dtype=torch.float32))
        self.register_buffer("slot_hinge_k", torch.zeros(MAX_REGIMES, 30, 6, dtype=torch.long))
        self.register_buffer("slot_hinge_sdir", torch.ones(MAX_REGIMES, 30, 6, dtype=torch.float32))
        self.register_buffer("slot_approved_mask", torch.zeros(MAX_REGIMES, 30, 6, dtype=torch.float32))
        self.register_buffer("invariant_active_mask", torch.zeros(MAX_REGIMES, dtype=torch.float32))
        self.register_buffer("union_best_regime", torch.zeros(30, dtype=torch.long))
        self.register_buffer("union_base_weights", torch.zeros(5, BASIS_DIM, 6, dtype=torch.float32))
        self.register_buffer("union_fourier_weights", torch.zeros(5, FOURIER_DIM, 6, dtype=torch.float32))


class HypothesisGateWeightsV4(nn.Module):
    """Trainable competing-hypothesis and per-(regime, slot, dim) gate parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.regime_slot_gates = nn.Parameter(torch.zeros(MAX_REGIMES, 30, 6, dtype=torch.float32))
        self.regime_family_logits = nn.Parameter(torch.zeros(MAX_REGIMES, 30, 6, 4, dtype=torch.float32))
        self.regime_prior_logits = nn.Parameter(torch.zeros(MAX_REGIMES, dtype=torch.float32))
        self.register_buffer("active_regime_count", torch.tensor([1], dtype=torch.long))


class ColdStartTheoryNetV4(nn.Module):
    """Unified P18 COLD_START Cycle 14 neural-symbolic dynamics module."""

    def __init__(self, v09_backbone_ref: nn.Module) -> None:
        super().__init__()
        self.fixed_orthogonal_basis = FixedOrthogonalBasisV2()
        for p in self.fixed_orthogonal_basis.parameters():
            p.requires_grad_(False)
        self.v09_sparse_backbone_ref = v09_backbone_ref
        for p in self.v09_sparse_backbone_ref.parameters():
            p.requires_grad_(False)
        self.adaptive_lopo_base_weights = AdaptiveFourierBaseV4()
        self.theory_law_parameters = TheoryLawParametersV4()
        self.hypothesis_gate_weights = HypothesisGateWeightsV4()
        self.register_buffer("pair_i", torch.as_tensor(PAIR_I_NP, dtype=torch.long))
        self.register_buffer("pair_j", torch.as_tensor(PAIR_J_NP, dtype=torch.long))

    def _eval_single_slot(self, xm: torch.Tensor, r_s: int, s: int) -> torch.Tensor:
        w_lin = self.theory_law_parameters.slot_linear_w[r_s, s]
        out_t0 = w_lin[0:1, :] + xm @ w_lin[1:, :]
        um = xm / BASIS_SCALE
        t2_um = 2.0 * um * um - 1.0
        out_t1 = out_t0 + t2_um @ self.theory_law_parameters.slot_quad_w[r_s, s]
        bilin_m = xm[:, self.pair_i] * xm[:, self.pair_j]
        out_t2 = bilin_m @ self.theory_law_parameters.slot_bilinear_w[r_s, s]
        k_idx = self.theory_law_parameters.slot_hinge_k[r_s, s]
        s_dir = self.theory_law_parameters.slot_hinge_sdir[r_s, s]
        c_val = self.theory_law_parameters.slot_hinge_c[r_s, s]
        th_val = self.theory_law_parameters.slot_hinge_th[r_s, s]
        out_t3 = c_val[None, :] * torch.relu(s_dir[None, :] * xm[:, k_idx] - th_val[None, :])
        fam_stack = torch.stack((out_t0, out_t1, out_t2, out_t3), dim=2)
        g_s = torch.sigmoid(self.hypothesis_gate_weights.regime_slot_gates[r_s, s]) * self.theory_law_parameters.slot_approved_mask[r_s, s]
        f_s = torch.softmax(self.hypothesis_gate_weights.regime_family_logits[r_s, s], dim=-1)
        return g_s[None, :] * (fam_stack * f_s[None, :, :]).sum(dim=2)

    def _eval_batch_slot_vecs(
        self,
        xm: torch.Tensor,
        r_idx: torch.Tensor,
        s_idx: torch.Tensor,
    ) -> torch.Tensor:
        w_lin = self.theory_law_parameters.slot_linear_w[r_idx, s_idx]
        out_t0 = w_lin[:, 0, :] + torch.bmm(xm.unsqueeze(1), w_lin[:, 1:, :]).squeeze(1)
        um = xm / BASIS_SCALE
        t2_um = 2.0 * um * um - 1.0
        w_q = self.theory_law_parameters.slot_quad_w[r_idx, s_idx]
        out_t1 = out_t0 + torch.bmm(t2_um.unsqueeze(1), w_q).squeeze(1)
        bilin_m = xm[:, self.pair_i] * xm[:, self.pair_j]
        w_b = self.theory_law_parameters.slot_bilinear_w[r_idx, s_idx]
        out_t2 = torch.bmm(bilin_m.unsqueeze(1), w_b).squeeze(1)
        k_idx = self.theory_law_parameters.slot_hinge_k[r_idx, s_idx]
        x_k = torch.gather(xm, 1, k_idx)
        s_dir = self.theory_law_parameters.slot_hinge_sdir[r_idx, s_idx]
        c_val = self.theory_law_parameters.slot_hinge_c[r_idx, s_idx]
        th_val = self.theory_law_parameters.slot_hinge_th[r_idx, s_idx]
        out_t3 = c_val * torch.relu(s_dir * x_k - th_val)
        fam_stack = torch.stack((out_t0, out_t1, out_t2, out_t3), dim=2)
        g_s = (
            torch.sigmoid(self.hypothesis_gate_weights.regime_slot_gates[r_idx, s_idx])
            * self.theory_law_parameters.slot_approved_mask[r_idx, s_idx]
        )
        f_s = torch.softmax(self.hypothesis_gate_weights.regime_family_logits[r_idx, s_idx], dim=-1)
        return g_s * (fam_stack * f_s).sum(dim=2)

    def _eval_sparse_slots_regime_only(
        self,
        x_in: torch.Tensor,
        prev_act: torch.Tensor,
        act_c: torch.Tensor,
        r_fixed: int,
    ) -> Optional[torch.Tensor]:
        row_sums = self.theory_law_parameters.slot_approved_mask[r_fixed].sum(dim=1) > 0.5
        has_act = bool(row_sums[:5].any().item())
        has_seq = bool(row_sums[5:].any().item())
        if not has_act and not has_seq:
            return None
        n = x_in.shape[0]
        total_out = torch.zeros_like(x_in)
        has_out = False
        if has_act:
            r_arr = torch.full((n,), int(r_fixed), dtype=torch.long, device=x_in.device)
            total_out = total_out + self._eval_batch_slot_vecs(x_in, r_arr, act_c)
            has_out = True
        if has_seq:
            valid_prev = prev_act >= 0
            if valid_prev.any():
                idx_v = torch.nonzero(valid_prev, as_tuple=True)[0]
                seq_slots = 5 + 5 * prev_act[idx_v].clamp(min=0, max=4) + act_c[idx_v]
                r_seq = torch.full((idx_v.numel(),), int(r_fixed), dtype=torch.long, device=x_in.device)
                total_out[idx_v] = total_out[idx_v] + self._eval_batch_slot_vecs(x_in[idx_v], r_seq, seq_slots)
                has_out = True
        return total_out if has_out else None

    def _eval_sparse_slots_per_slot_r(
        self,
        x_in: torch.Tensor,
        prev_act: torch.Tensor,
        act_c: torch.Tensor,
        r_per_slot: Sequence[int],
    ) -> torch.Tensor:
        app_mask = self.theory_law_parameters.slot_approved_mask
        r_t = torch.as_tensor(r_per_slot, dtype=torch.long, device=x_in.device)
        out = torch.zeros_like(x_in)
        act_has = bool(app_mask[r_t[:5], torch.arange(5, device=x_in.device)].sum().item() > 0.5)
        if act_has:
            out = out + self._eval_batch_slot_vecs(x_in, r_t[act_c], act_c)
        seq_has = bool(app_mask[r_t[5:], torch.arange(5, 30, device=x_in.device)].sum().item() > 0.5)
        if seq_has:
            valid_prev = prev_act >= 0
            if valid_prev.any():
                idx_v = torch.nonzero(valid_prev, as_tuple=True)[0]
                seq_slots = 5 + 5 * prev_act[idx_v].clamp(min=0, max=4) + act_c[idx_v]
                out[idx_v] = out[idx_v] + self._eval_batch_slot_vecs(x_in[idx_v], r_t[seq_slots], seq_slots)
        return out

    def forward_step(
        self,
        x6: torch.Tensor,
        prev_act: torch.Tensor,
        act: torch.Tensor,
        regime_probs: Optional[torch.Tensor] = None,
        *,
        planning_union: bool = False,
        use_theories: bool = True,
        clamp_rollout: bool = False,
    ) -> torch.Tensor:
        x_in = torch.clamp(x6, -2.5, 2.5) if clamp_rollout else x6
        n_reg = max(1, int(self.hypothesis_gate_weights.active_regime_count.item()))
        phi = self.fixed_orthogonal_basis(x_in)
        phi_f = self.adaptive_lopo_base_weights.features(x_in)
        act_c = act.clamp(0, 4)

        bw = self.theory_law_parameters.base_weights
        delta = self.theory_law_parameters.regime_base_delta[:n_reg]
        fbw = self.adaptive_lopo_base_weights.fourier_base_weights
        fdelta = self.adaptive_lopo_base_weights.fourier_regime_delta[:n_reg]

        if planning_union:
            rp_prior = torch.softmax(self.hypothesis_gate_weights.regime_prior_logits[:n_reg], dim=0)
            w_mix_5 = bw + torch.einsum("r,rafd->afd", rp_prior, delta)
            fw_mix_5 = fbw + torch.einsum("r,rafd->afd", rp_prior, fdelta)
            pred = (
                torch.bmm(phi.unsqueeze(1), w_mix_5[act_c]).squeeze(1)
                + torch.bmm(phi_f.unsqueeze(1), fw_mix_5[act_c]).squeeze(1)
            )
            if use_theories:
                r_list = [int(v) for v in self.theory_law_parameters.union_best_regime.tolist()]
                pred = pred + self._eval_sparse_slots_per_slot_r(x_in, prev_act, act_c, r_list)
        elif n_reg == 1:
            w_eff = bw + delta[0]
            fw_eff = fbw + fdelta[0]
            pred = (
                torch.bmm(phi.unsqueeze(1), w_eff[act_c]).squeeze(1)
                + torch.bmm(phi_f.unsqueeze(1), fw_eff[act_c]).squeeze(1)
            )
            if use_theories:
                slot_out = self._eval_sparse_slots_regime_only(x_in, prev_act, act_c, 0)
                if slot_out is not None:
                    pred = pred + slot_out
        elif regime_probs is None or regime_probs.shape[0] == 1:
            if regime_probs is None:
                rp_1 = torch.softmax(self.hypothesis_gate_weights.regime_prior_logits[:n_reg], dim=0)
            else:
                rp_1 = regime_probs[0]
            r_top = int(torch.argmax(rp_1).item())
            if float(rp_1[r_top].item()) > 0.99:
                w_eff = bw + delta[r_top]
                fw_eff = fbw + fdelta[r_top]
                pred = (
                    torch.bmm(phi.unsqueeze(1), w_eff[act_c]).squeeze(1)
                    + torch.bmm(phi_f.unsqueeze(1), fw_eff[act_c]).squeeze(1)
                )
                if use_theories:
                    slot_out = self._eval_sparse_slots_regime_only(x_in, prev_act, act_c, r_top)
                    if slot_out is not None:
                        pred = pred + slot_out
            else:
                w_eff = bw + torch.einsum("r,rafd->afd", rp_1, delta)
                fw_eff = fbw + torch.einsum("r,rafd->afd", rp_1, fdelta)
                pred = (
                    torch.bmm(phi.unsqueeze(1), w_eff[act_c]).squeeze(1)
                    + torch.bmm(phi_f.unsqueeze(1), fw_eff[act_c]).squeeze(1)
                )
                if use_theories:
                    active_r = torch.nonzero(rp_1 > 5e-3, as_tuple=True)[0].tolist()
                    if not active_r:
                        active_r = [r_top]
                    if len(active_r) == 1:
                        slot_out = self._eval_sparse_slots_regime_only(x_in, prev_act, act_c, active_r[0])
                        if slot_out is not None:
                            pred = pred + slot_out
                    else:
                        rp_sub = rp_1[active_r]
                        rp_sub = rp_sub / rp_sub.sum()
                        n_rows = x_in.shape[0]
                        n_act_r = len(active_r)
                        ar_t = torch.as_tensor(active_r, dtype=torch.long, device=x_in.device)
                        app_sub = self.theory_law_parameters.slot_approved_mask[ar_t]
                        row_sums = app_sub.sum(dim=2) > 0.5
                        x_rep = x_in.repeat(n_act_r, 1)
                        a_rep = act_c.repeat(n_act_r)
                        r_rep = ar_t.repeat_interleave(n_rows)
                        slot_acc = torch.zeros_like(x_rep)
                        has_any = False
                        if bool(row_sums[:, :5].any().item()):
                            slot_acc = slot_acc + self._eval_batch_slot_vecs(x_rep, r_rep, a_rep)
                            has_any = True
                        if bool(row_sums[:, 5:].any().item()):
                            pa_rep = prev_act.repeat(n_act_r)
                            vp = pa_rep >= 0
                            if vp.any():
                                idx_v = torch.nonzero(vp, as_tuple=True)[0]
                                seq_s = 5 + 5 * pa_rep[idx_v].clamp(min=0, max=4) + a_rep[idx_v]
                                slot_acc[idx_v] = slot_acc[idx_v] + self._eval_batch_slot_vecs(x_rep[idx_v], r_rep[idx_v], seq_s)
                                has_any = True
                        if has_any:
                            pred = pred + (slot_acc.view(n_act_r, n_rows, 6) * rp_sub[:, None, None]).sum(dim=0)
        else:
            rp_max, r_argmax = regime_probs.max(dim=-1)
            if bool((rp_max > 0.995).all().item()):
                w_rows = bw[act_c] + delta[r_argmax, act_c]
                fw_rows = fbw[act_c] + fdelta[r_argmax, act_c]
                pred = (
                    torch.bmm(phi.unsqueeze(1), w_rows).squeeze(1)
                    + torch.bmm(phi_f.unsqueeze(1), fw_rows).squeeze(1)
                )
                if use_theories:
                    slot_acc = torch.zeros_like(pred)
                    has_slot = False
                    for r in torch.unique(r_argmax).tolist():
                        idx_r = torch.nonzero(r_argmax == r, as_tuple=True)[0]
                        slot_out = self._eval_sparse_slots_regime_only(x_in[idx_r], prev_act[idx_r], act_c[idx_r], int(r))
                        if slot_out is not None:
                            slot_acc[idx_r] = slot_out
                            has_slot = True
                    if has_slot:
                        pred = pred + slot_acc
            else:
                delta_act = delta[:, act_c]
                fdelta_act = fdelta[:, act_c]
                w_delta = torch.einsum("br,rbdf->bdf", regime_probs, delta_act)
                fw_delta = torch.einsum("br,rbdf->bdf", regime_probs, fdelta_act)
                pred = (
                    torch.bmm(phi.unsqueeze(1), bw[act_c] + w_delta).squeeze(1)
                    + torch.bmm(phi_f.unsqueeze(1), fbw[act_c] + fw_delta).squeeze(1)
                )
                if use_theories:
                    for r in range(n_reg):
                        w_r = regime_probs[:, r : r + 1]
                        if float(w_r.max().item()) < 5e-3:
                            continue
                        slot_out = self._eval_sparse_slots_regime_only(x_in, prev_act, act_c, r)
                        if slot_out is not None:
                            pred = pred + w_r * slot_out

        return pred


def _betacf(a: float, b: float, x: float) -> float:
    max_iter = 100
    eps = 3.0e-13
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc_reg(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    bt = math.exp(log_bt) if log_bt > -690.0 else 0.0
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_sf(t_val: float, df: int) -> float:
    if df <= 0 or not math.isfinite(t_val):
        return 1.0
    if t_val == 0.0:
        return 0.5
    x = float(df) / (float(df) + t_val * t_val)
    half_ib = 0.5 * _betainc_reg(0.5 * float(df), 0.5, x)
    if t_val > 0.0:
        return max(0.0, min(1.0, half_ib))
    return max(0.0, min(1.0, 1.0 - half_ib))


def _cheb_features_np(x6: np.ndarray, scale: float = BASIS_SCALE) -> np.ndarray:
    u = x6.astype(np.float64) / scale
    u2 = u * u
    t1 = u
    t2 = 2.0 * u2 - 1.0
    t3 = 4.0 * u2 * u - 3.0 * u
    t4 = 8.0 * u2 * u2 - 8.0 * u2 + 1.0
    c11 = t1[:, PAIR_I_NP] * t1[:, PAIR_J_NP]
    c21 = t2[:, T2T1_I_NP] * t1[:, T2T1_J_NP]
    return np.column_stack((np.ones(len(x6), dtype=np.float64), t1, t2, t3, t4, c11, c21))


_FOURIER_FREQS_NP: np.ndarray = np.array(
    [(m * math.pi / BASIS_SCALE) for m in range(1, FOURIER_HARMONICS + 1)],
    dtype=np.float64,
)


def _fourier_features_np(x6: np.ndarray) -> np.ndarray:
    angles = x6.astype(np.float64)[:, :, None] * _FOURIER_FREQS_NP[None, None, :]
    sc = np.stack((np.sin(angles), np.cos(angles)), axis=-1)
    return sc.reshape(len(x6), FOURIER_DIM)


def _fit_huber_ridge(X: np.ndarray, Y: np.ndarray, reg_diag: np.ndarray, iters: int = 2) -> np.ndarray:
    reg = np.diag(reg_diag)
    w = np.linalg.solve(X.T @ X + reg, X.T @ Y)
    for _ in range(iters):
        res = Y - X @ w
        abs_r = np.max(np.abs(res), axis=1)
        delta = max(0.08, float(np.median(abs_r)) * 2.2)
        wt = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-8))
        Xw = X * wt[:, None]
        w = np.linalg.solve(Xw.T @ X + reg, Xw.T @ Y)
    return w


def _fit_huber_weights(X: np.ndarray, Y: np.ndarray, reg_diag: np.ndarray, iters: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    reg = np.diag(reg_diag)
    w = np.linalg.solve(X.T @ X + reg, X.T @ Y)
    wt = np.ones(len(X), dtype=np.float64)
    for _ in range(iters):
        res = Y - X @ w
        abs_r = np.max(np.abs(res), axis=1)
        delta = max(0.08, float(np.median(abs_r)) * 2.2)
        wt = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-8))
        Xw = X * wt[:, None]
        w = np.linalg.solve(Xw.T @ X + reg, Xw.T @ Y)
    return w, wt


def _select_oscillatory_fourier_axes(
    phi_c: np.ndarray,
    phi_f: np.ndarray,
    y_sub: np.ndarray,
    group_ids: np.ndarray,
    reg_cheb: np.ndarray,
) -> np.ndarray:
    """Strictly blind per-axis screening: activate Fourier(k) only if shared across >=2 groups."""
    if len(y_sub) < 18:
        return np.zeros(0, dtype=np.int64)
    w_c = _fit_huber_ridge(phi_c, y_sub, reg_cheb, iters=2)
    res_c = y_sub - phi_c @ w_c
    uniq_g = np.unique(group_ids)
    valid_g = [g for g in uniq_g if int((group_ids == g).sum()) >= 4]
    sel_scored: List[Tuple[float, int]] = []
    eye12 = 0.50 * np.eye(12, dtype=np.float64)
    for k in range(6):
        c0 = k * 12
        fk = phi_f[:, c0:c0 + 12]
        w_fk = np.linalg.solve(fk.T @ fk + eye12, fk.T @ res_c)
        res_after = res_c - fk @ w_fk
        mse0 = np.mean(res_c * res_c, axis=0)
        mse1 = np.mean(res_after * res_after, axis=0)
        gain_d = np.where(mse0 > 0.0025, (mse0 - mse1) / np.maximum(mse0, 1e-8), 0.0)
        max_g = float(np.max(gain_d))
        if max_g < 0.25:
            continue
        if len(valid_g) >= 2:
            d_best = int(np.argmax(gain_d))
            groups_helped = 0
            for g in valid_g:
                mg = group_ids == g
                g_m0 = float(np.mean(res_c[mg, d_best] ** 2))
                g_m1 = float(np.mean(res_after[mg, d_best] ** 2))
                if g_m0 > 0.0025 and (g_m0 - g_m1) / g_m0 >= 0.18:
                    groups_helped += 1
            if groups_helped < 2:
                continue
        sel_scored.append((max_g, c0))
    sel_scored.sort(reverse=True)
    sel_cols: List[int] = []
    for _mg, c0 in sel_scored[:2]:
        sel_cols.extend(range(c0, c0 + 12))
    return np.array(sel_cols, dtype=np.int64)


def _fit_adaptive_cheb_fourier_ridge(
    phi_c: np.ndarray,
    phi_f: np.ndarray,
    y_sub: np.ndarray,
    group_ids: np.ndarray,
    reg_cheb: np.ndarray,
    reg_four: np.ndarray,
    *,
    iters: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    n_s = len(y_sub)
    if n_s < 20:
        cols = np.arange(7, dtype=np.int64) if n_s < 14 else np.arange(13, dtype=np.int64)
        w_sub = _fit_huber_ridge(phi_c[:, cols], y_sub, reg_cheb[cols], iters=iters)
        w_full = np.zeros((BASIS_DIM, 6), dtype=np.float64)
        w_full[cols] = w_sub
        return w_full, np.zeros((FOURIER_DIM, 6), dtype=np.float64)
    if n_s < 115:
        cols7 = np.arange(7, dtype=np.int64)
        sel_cols = _select_oscillatory_fourier_axes(phi_c[:, cols7], phi_f, y_sub, group_ids, reg_cheb[cols7])
        if len(sel_cols) == 0:
            cols = np.arange(13, dtype=np.int64)
            w_sub = _fit_huber_ridge(phi_c[:, cols], y_sub, reg_cheb[cols], iters=iters)
            w_full = np.zeros((BASIS_DIM, 6), dtype=np.float64)
            w_full[cols] = w_sub
            return w_full, np.zeros((FOURIER_DIM, 6), dtype=np.float64)
        phi_joint = np.hstack((phi_c[:, cols7], phi_f[:, sel_cols]))
        reg_joint = np.concatenate((reg_cheb[cols7], reg_four[sel_cols] * 0.25))
        w_joint = _fit_huber_ridge(phi_joint, y_sub, reg_joint, iters=iters)
        w_full = np.zeros((BASIS_DIM, 6), dtype=np.float64)
        w_full[cols7] = w_joint[:7]
        w_f = np.zeros((FOURIER_DIM, 6), dtype=np.float64)
        w_f[sel_cols] = w_joint[7:]
        return w_full, w_f
    sel_cols = _select_oscillatory_fourier_axes(phi_c, phi_f, y_sub, group_ids, reg_cheb)
    if len(sel_cols) == 0:
        w_c = _fit_huber_ridge(phi_c, y_sub, reg_cheb, iters=iters)
        return w_c, np.zeros((FOURIER_DIM, 6), dtype=np.float64)
    phi_joint = np.hstack((phi_c, phi_f[:, sel_cols]))
    reg_joint = np.concatenate((reg_cheb, reg_four[sel_cols]))
    w_joint = _fit_huber_ridge(phi_joint, y_sub, reg_joint, iters=iters)
    w_f = np.zeros((FOURIER_DIM, 6), dtype=np.float64)
    w_f[sel_cols] = w_joint[BASIS_DIM:]
    return w_joint[:BASIS_DIM], w_f


def estimate_robust_trimmed_iqr_sigma(raw_res: np.ndarray, floor: float = 0.012) -> np.ndarray:
    """Estimate baseline transition noise sigma_0 via trimmed/IQR scale over non-exceedance steps."""
    out = np.full(raw_res.shape[1], floor, dtype=np.float64)
    if len(raw_res) < 8:
        return out
    for d in range(raw_res.shape[1]):
        rd = raw_res[:, d]
        thr_75 = float(np.quantile(np.abs(rd), 0.75))
        r_core = rd[np.abs(rd) <= max(thr_75, 1e-6)]
        if len(r_core) >= 8:
            q25, q75 = np.quantile(r_core, [0.25, 0.75])
            sig = float(q75 - q25) / 1.15
        else:
            q35, q65 = np.quantile(rd, [0.35, 0.65])
            sig = float(q65 - q35) / 0.7706
        out[d] = min(0.075, max(floor, sig))
    return out


def _hypothesis_signature(cand: Dict[str, Any]) -> Tuple[Any, ...]:
    fam = cand["family"]
    d = int(cand["d"])
    if fam == "T0_linear":
        return (fam, d, int(cand["k"]))
    if fam == "T1_low_order_basis":
        return (fam, d, int(cand["k"]))
    if fam == "T2_bilinear":
        i, j = int(cand["i"]), int(cand["j"])
        return (fam, d, min(i, j), max(i, j))
    return (fam, d, int(cand["k"]), int(round(float(cand["s_dir"]))), round(float(cand["th"]), 2))


def _eval_cand_params_pred(params: Dict[str, Any], x_ev: np.ndarray, include_b0: bool = True) -> np.ndarray:
    fam = params["family"]
    b0 = float(params.get("b0", 0.0)) if include_b0 else 0.0
    if fam == "T0_linear":
        return b0 + params["c"] * x_ev[:, params["k"]]
    if fam == "T1_low_order_basis":
        uk = x_ev[:, params["k"]] / BASIS_SCALE
        return b0 + params["c1"] * uk + params["c2"] * (2.0 * uk * uk - 1.0)
    if fam == "T2_bilinear":
        return b0 + params["c"] * (x_ev[:, params["i"]] * x_ev[:, params["j"]])
    return b0 + params["c"] * np.maximum(params["s_dir"] * x_ev[:, params["k"]] - params["th"], 0.0)


class FalsifiedCounterexampleMemory:
    """Seg-key consistent Capability D archive strictly isolated from ApprovedTheoryBase & checkpoints."""

    def __init__(self) -> None:
        self.falsified_sigs: Dict[Tuple[int, int, int], set[Tuple[Any, ...]]] = defaultdict(set)
        self.global_falsified_sigs: Dict[Tuple[int, int], set[Tuple[Any, ...]]] = defaultdict(set)
        self.counterexamples: Dict[Tuple[int, int, int], List[Dict[str, Any]]] = defaultdict(list)
        self.records: List[Dict[str, Any]] = []
        self.revisions_count: int = 0

    def archive_falsification(
        self,
        *,
        seg_key: int,
        slot: int,
        d: int,
        cand: Dict[str, Any],
        reason: str,
        x_rows: np.ndarray,
        r_rows: np.ndarray,
        ep_rows: np.ndarray,
        noise_sd_d: float,
        sub_seg_keys: Sequence[int] = (),
    ) -> None:
        sig = _hypothesis_signature(cand)
        s_i = int(slot)
        d_i = int(d)
        keys_to_mark = {int(seg_key)} | {int(sk) for sk in sub_seg_keys}
        for sk in keys_to_mark:
            self.falsified_sigs[(sk, s_i, d_i)].add(sig)
        self.global_falsified_sigs[(s_i, d_i)].add(sig)

        bucket = (int(seg_key), s_i, d_i)
        if len(x_rows) > 0:
            pred = _eval_cand_params_pred(cand, x_rows, include_b0=False)
            errs = np.abs(r_rows - pred)
            thr = max(0.08, 3.0 * float(noise_sd_d))
            ce_idx = np.flatnonzero(errs >= thr)
            if len(ce_idx) == 0 and len(errs) >= 4:
                top_k = max(1, len(errs) // 8)
                ce_idx = np.argsort(errs)[-top_k:]
            if len(ce_idx) > 0:
                existing = self.counterexamples[bucket]
                seen_keys = {(int(item["ep"]), round(float(item["x"][0]), 4), round(float(item["r"]), 4)) for item in existing}
                for idx in ce_idx[:24]:
                    key = (int(ep_rows[idx]), round(float(x_rows[idx, 0]), 4), round(float(r_rows[idx]), 4))
                    if key not in seen_keys:
                        seen_keys.add(key)
                        existing.append({
                            "ep": int(ep_rows[idx]),
                            "x": x_rows[idx].astype(np.float64).copy(),
                            "r": float(r_rows[idx]),
                            "err": float(errs[idx]),
                        })
                if len(existing) > 50:
                    existing.sort(key=lambda item: -item["err"])
                    del existing[50:]

        self.records.append({
            "seg_key": int(seg_key),
            "sub_seg_keys": sorted(keys_to_mark),
            "slot": s_i,
            "d": d_i,
            "signature": [str(x) for x in sig],
            "reason": str(reason),
        })

    def is_falsified(self, seg_key: int, slot: int, cand: Dict[str, Any]) -> bool:
        sig = _hypothesis_signature(cand)
        s_i = int(slot)
        d_i = int(cand["d"])
        if sig in self.falsified_sigs.get((int(seg_key), s_i, d_i), set()):
            return True
        return sig in self.global_falsified_sigs.get((s_i, d_i), set())

    def blocked_sigs_by_dim(self, seg_key: int, slot: int, extra_seg_keys: Sequence[int] = ()) -> Optional[Dict[int, set[Tuple[Any, ...]]]]:
        out_b: Dict[int, set[Tuple[Any, ...]]] = {}
        s_i = int(slot)
        sks = [int(seg_key)] + [int(k) for k in extra_seg_keys]
        for d_i in range(6):
            sigs: set[Tuple[Any, ...]] = set(self.global_falsified_sigs.get((s_i, d_i), set()))
            for sk in sks:
                sigs |= self.falsified_sigs.get((sk, s_i, d_i), set())
            if sigs:
                out_b[d_i] = sigs
        return out_b if out_b else None

    def has_falsified_for_slot_dim(self, seg_key: int, slot: int, d: int) -> bool:
        s_i = int(slot)
        d_i = int(d)
        return bool(
            self.global_falsified_sigs.get((s_i, d_i))
            or self.falsified_sigs.get((int(seg_key), s_i, d_i))
        )

    def slot_uncertainty_bonus(self, seg_key: int, slot: int) -> float:
        bonus = 0.0
        for (sk, s, _d), ce_list in self.counterexamples.items():
            if (sk == int(seg_key) or s == int(slot)) and s == int(slot) and ce_list:
                bonus = max(bonus, min(0.25, 0.04 * len(ce_list)))
        return bonus

    def counterexample_states_for_slot_dim(self, seg_key: int, slot: int, d: int) -> List[Dict[str, Any]]:
        bucket = (int(seg_key), int(slot), int(d))
        return list(self.counterexamples.get(bucket, []))

    def all_archived_signatures(self) -> set[Tuple[int, int, Tuple[Any, ...]]]:
        out: set[Tuple[int, int, Tuple[Any, ...]]] = set()
        for (_sk, s, d), sigs in self.falsified_sigs.items():
            for sig in sigs:
                out.add((s, d, sig))
        for (s, d), sigs in self.global_falsified_sigs.items():
            for sig in sigs:
                out.add((s, d, sig))
        return out


_HINGE_Q_GRID = np.linspace(0.08, 0.92, 14)
_HINGE_UNIT_14 = np.linspace(0.0, 1.0, 14)
_HINGE_OFF_11 = np.linspace(-0.05, 0.05, 11)


def _fit_hinge_1d(
    xk: np.ndarray,
    yd: np.ndarray,
    s_dir: float,
    th0: float,
    include_bias: bool,
    sample_w: Optional[np.ndarray] = None,
) -> Tuple[float, float, float]:
    u = s_dir * xk
    th_g = th0 + _HINGE_OFF_11
    Phi = np.maximum(u[:, None] - th_g[None, :], 0.0)
    wt = np.ones(len(yd), dtype=np.float64) if sample_w is None else sample_w
    w_sum = float(np.sum(wt))
    sum_y2 = float(np.sum(wt * yd * yd))
    if include_bias:
        Phi_w = Phi * wt[:, None]
        mp = np.sum(Phi_w, axis=0) / max(w_sum, 1e-8)
        dp = Phi - mp[None, :]
        denom = np.sum(wt[:, None] * dp * dp, axis=0)
        mr = float(np.sum(wt * yd) / max(w_sum, 1e-8))
        cov = (dp * wt[:, None]).T @ (yd - mr)
        good = denom > 1e-6
        if not good.any():
            return float(th0), 0.0, mr
        c_arr = cov / np.maximum(denom, 1e-8)
        b0_arr = mr - c_arr * mp
        sse_arr = np.where(good, sum_y2 - w_sum * mr * mr - c_arr * cov, 1e18)
    else:
        Phi_w = Phi * wt[:, None]
        denom = np.sum(Phi_w * Phi, axis=0)
        num = Phi_w.T @ yd
        good = denom > 1e-6
        if not good.any():
            return float(th0), 0.0, 0.0
        c_arr = num / (denom + 1e-6)
        b0_arr = np.zeros_like(c_arr)
        sse_arr = np.where(good, sum_y2 - 2.0 * c_arr * num + c_arr * c_arr * denom, 1e18)
    best_i = int(np.argmin(sse_arr))
    return float(th_g[best_i]), float(c_arr[best_i]), float(b0_arr[best_i])


def search_slot_candidates_select(
    x6: np.ndarray,
    r6: np.ndarray,
    ep_ids: np.ndarray,
    noise_sd6: np.ndarray,
    *,
    ungated: bool = False,
    include_bias: bool = False,
    allow_self_k: bool = True,
    target_dims: Optional[Sequence[int]] = None,
    min_rows_req: int = 6,
    falsified_sigs_by_d: Optional[Dict[int, set[Tuple[Any, ...]]]] = None,
    sample_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Search candidate laws across active dimensions on D_select, excluding falsified signatures if provided."""
    n = len(x6)
    uniq_eps = np.unique(ep_ids)
    if n < min_rows_req or (not ungated and len(uniq_eps) < 2):
        return {"by_dim": {}, "tested_dims": 0, "best_live": []}

    x_f = x6.astype(np.float64)
    r_f = r6.astype(np.float64)
    wt = np.ones(n, dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
    w_sum = float(np.sum(wt))
    if include_bias:
        r_means = np.sum(wt[:, None] * r_f, axis=0) / max(w_sum, 1e-8)
        null_mses = np.sum(wt[:, None] * ((r_f - r_means[None, :]) ** 2), axis=0) / max(w_sum, 1e-8)
        k_null = 1.0
    else:
        r_means = np.zeros(6, dtype=np.float64)
        null_mses = np.sum(wt[:, None] * (r_f * r_f), axis=0) / max(w_sum, 1e-8)
        k_null = 0.0

    dim_pool = list(range(6)) if target_dims is None else [int(d) for d in target_dims]
    min_null_thr = (
        np.full(6, 1e-5, dtype=np.float64)
        if ungated
        else np.maximum(0.0008, 2.0 * (noise_sd6.astype(np.float64) ** 2))
    )
    active_dims = [d for d in dim_pool if null_mses[d] >= min_null_thr[d]]
    if not active_dims:
        return {"by_dim": {}, "tested_dims": 0, "best_live": []}
    bic_nulls = n * np.log(np.maximum(null_mses, 1e-8)) + k_null * math.log(max(n, 2))

    r_w = r_f * wt[:, None]
    sum_r = np.sum(r_w, axis=0)
    sum_r2 = np.sum(wt[:, None] * r_f * r_f, axis=0)
    r2_f = r_f * r_f
    min_na = 1 if n < 6 else 2
    min_ni = 1 if n < 6 else 2
    min_tot_t3 = min(5, max(3, n))
    log_n = math.log(max(n, 2))
    k_df_t3 = 4.0 if include_bias else 3.5

    def _is_blocked(cand_d: Dict[str, Any]) -> bool:
        if not falsified_sigs_by_d:
            return False
        blk = falsified_sigs_by_d.get(int(cand_d["d"]))
        if not blk:
            return False
        return _hypothesis_signature(cand_d) in blk

    best_t3_by_d: Dict[int, Dict[str, Any]] = {}
    q_all = np.quantile(x_f, _HINGE_Q_GRID, axis=0)
    x_min6 = np.min(x_f, axis=0)
    x_max6 = np.max(x_f, axis=0)
    for k in range(6):
        xk_col = x_f[:, k]
        ptp_k = float(x_max6[k] - x_min6[k])
        if ptp_k < (0.12 if ungated else 0.20):
            continue
        for s_dir in (1.0, -1.0):
            if s_dir > 0.0:
                u = xk_col
                q_grid = q_all[:, k]
                u_lo = float(x_min6[k]) + 0.03
                u_hi = float(x_max6[k]) - 0.03
            else:
                u = -xk_col
                q_grid = -q_all[::-1, k]
                u_lo = -float(x_max6[k]) + 0.03
                u_hi = -float(x_min6[k]) - 0.03
            if u_hi <= u_lo:
                continue
            u_grid = u_lo + (u_hi - u_lo) * _HINGE_UNIT_14
            th_cands = np.unique(np.round(np.concatenate((q_grid, u_grid, np.array([0.0]))), 4))
            th_cands = th_cands[(th_cands >= u_lo - 0.02) & (th_cands <= u_hi + 0.02)]
            if len(th_cands) == 0:
                continue

            act_m = u[:, None] > (th_cands[None, :] + 0.03)
            inact_m = u[:, None] < (th_cands[None, :] - 0.02)
            na = np.sum(act_m, axis=0)
            ni = np.sum(inact_m, axis=0)
            if ungated:
                valid_th = (na >= min_na) & (ni >= min_ni)
            else:
                u_max_act = np.max(np.where(act_m, u[:, None], -1e9), axis=0)
                u_min_act = np.min(np.where(act_m, u[:, None], 1e9), axis=0)
                spread = u_max_act - u_min_act
                ni_req_s = max(min_ni, 3) if (include_bias and n >= 15) else min_ni
                min_na_t3 = 2 if n >= 24 else 1
                valid_th = (
                    (na >= min_na_t3)
                    & (ni >= ni_req_s)
                    & ((na + ni) >= min_tot_t3)
                    & (((na >= 2) & (spread >= 0.12)) | ((min_na_t3 == 1) & (na == 1) & ((u_max_act - th_cands) >= 0.08)))
                )
            v_idx = np.flatnonzero(valid_th)
            if len(v_idx) == 0:
                continue

            th_v = th_cands[v_idx]
            na_v = na[v_idx]
            Phi = np.maximum(u[:, None] - th_v[None, :], 0.0)
            Phi_w = Phi * wt[:, None]
            inact_f = inact_m[:, v_idx].astype(np.float64)
            ni_v = ni[v_idx].astype(np.float64)

            s_pr = Phi_w.T @ r_f
            if include_bias:
                s_p = np.sum(Phi_w, axis=0)
                s_pp = np.sum(Phi_w * Phi, axis=0)
                mp = s_p / max(w_sum, 1e-8)
                var_p = s_pp - w_sum * mp * mp
                good_v = var_p > 1e-6
                cov_pr = s_pr - mp[:, None] * sum_r[None, :]
                C = cov_pr / np.maximum(var_p[:, None], 1e-8)
                B0 = (sum_r[None, :] - C * s_p[:, None]) / max(w_sum, 1e-8)
                sse = np.maximum(sum_r2[None, :] - B0 * sum_r[None, :] - C * s_pr, 0.0)
            else:
                denom = np.sum(Phi_w * Phi, axis=0)
                good_v = denom > 1e-6
                C = s_pr / (denom[:, None] + 1e-6)
                B0 = np.zeros_like(C)
                sse = np.maximum(sum_r2[None, :] - 2.0 * C * s_pr + (C * C) * denom[:, None], 0.0)

            mse_mat = sse / max(w_sum, 1e-8)
            sum_r2_in = inact_f.T @ r2_f
            sum_r_in = inact_f.T @ r_f
            inact_sse = np.maximum(sum_r2_in - 2.0 * B0 * sum_r_in + ni_v[:, None] * (B0 * B0), 0.0)
            inact_rms = np.sqrt(inact_sse / np.maximum(ni_v[:, None], 1.0))
            rms_thr = np.maximum(0.065, 2.8 * noise_sd6.astype(np.float64))

            for d in active_dims:
                if not allow_self_k and k == d:
                    continue
                col_mse = mse_mat[:, d].copy()
                mask_d = good_v.copy()
                if not ungated:
                    abs_c = np.abs(C[:, d])
                    mask_d &= (
                        (abs_c >= 0.12)
                        & (abs_c <= 6.5)
                        & (inact_rms[:, d] <= rms_thr[d])
                        & ((na_v >= 2) | ((abs_c >= 0.45) & (inact_rms[:, d] <= 0.04)))
                    )
                if not mask_d.any():
                    continue
                if falsified_sigs_by_d and d in falsified_sigs_by_d:
                    blk_d = falsified_sigs_by_d[d]
                    for m_i in range(len(th_v)):
                        if mask_d[m_i]:
                            sig_m = ("T3_threshold", d, k, int(round(s_dir)), round(float(th_v[m_i]), 2))
                            if sig_m in blk_d:
                                mask_d[m_i] = False
                if not mask_d.any():
                    continue
                col_mse[~mask_d] = 1e9
                m_best = int(np.argmin(col_mse))
                mse_v = float(col_mse[m_best])
                if mse_v >= 1e8:
                    continue
                th_b = float(th_v[m_best])
                cand_t3 = {
                    "family": "T3_threshold",
                    "d": d,
                    "k": k,
                    "s_dir": s_dir,
                    "th": th_b,
                    "c": float(C[m_best, d]),
                    "b0": float(B0[m_best, d]),
                    "mse": mse_v,
                    "na": int(na[v_idx[m_best]]),
                    "ni": int(ni[v_idx[m_best]]),
                    "inact_rms": float(inact_rms[m_best, d]),
                }
                if _is_blocked(cand_t3):
                    continue
                if d not in best_t3_by_d or mse_v < best_t3_by_d[d]["mse"]:
                    best_t3_by_d[d] = cand_t3

    all_cands: List[Dict[str, Any]] = []
    for d, cand in best_t3_by_d.items():
        th_ref, c_ref, b0_ref = _fit_hinge_1d(
            x_f[:, cand["k"]], r_f[:, d], cand["s_dir"], cand["th"], include_bias, sample_w=wt
        )
        phi_ref = np.maximum(cand["s_dir"] * x_f[:, cand["k"]] - th_ref, 0.0)
        pred_ref = b0_ref + c_ref * phi_ref
        mse_ref = float(np.sum(wt * ((r_f[:, d] - pred_ref) ** 2)) / max(w_sum, 1e-8))
        cand_refined = dict(cand)
        cand_refined["th"] = th_ref
        cand_refined["c"] = c_ref
        cand_refined["b0"] = b0_ref
        if mse_ref <= cand["mse"] and (ungated or (0.12 <= abs(c_ref) <= 6.5)) and not _is_blocked(cand_refined):
            cand["th"] = th_ref
            cand["c"] = c_ref
            cand["b0"] = b0_ref
            cand["mse"] = mse_ref
            cand["pred"] = pred_ref
        else:
            phi_orig = np.maximum(cand["s_dir"] * x_f[:, cand["k"]] - cand["th"], 0.0)
            cand["pred"] = cand["b0"] + cand["c"] * phi_orig
        cand["bic"] = n * math.log(max(cand["mse"], 1e-7)) + k_df_t3 * log_n
        cand["null_mse"] = float(null_mses[d])
        cand["bic_null"] = float(bic_nulls[d])
        if not _is_blocked(cand):
            all_cands.append(cand)

    best_t0_by_d: Dict[int, Dict[str, Any]] = {}
    best_t1_by_d: Dict[int, Dict[str, Any]] = {}
    u_scale = x_f / BASIS_SCALE
    t2_mat = 2.0 * u_scale * u_scale - 1.0
    if include_bias:
        mx6 = np.sum(wt[:, None] * x_f, axis=0) / max(w_sum, 1e-8)
        dx_mat = x_f - mx6[None, :]
        var_x6 = np.sum(wt[:, None] * dx_mat * dx_mat, axis=0)
        cov_xr = (dx_mat * wt[:, None]).T @ (r_f - r_means[None, :])
        slopes_kd = np.where(var_x6[:, None] > 1e-8, cov_xr / np.maximum(var_x6[:, None], 1e-8), 0.0)
        b0_kd = r_means[None, :] - slopes_kd * mx6[:, None]
        sse_kd = np.maximum(sum_r2[None, :] - w_sum * (r_means[None, :] ** 2) - slopes_kd * cov_xr, 0.0)
        k_df0 = 3.0
    else:
        den_x6 = np.sum(wt[:, None] * x_f * x_f, axis=0)
        num_xr = (x_f * wt[:, None]).T @ r_f
        slopes_kd = np.where(den_x6[:, None] > 1e-8, num_xr / np.maximum(den_x6[:, None], 1e-8), 0.0)
        b0_kd = np.zeros((6, 6), dtype=np.float64)
        sse_kd = np.maximum(sum_r2[None, :] - 2.0 * slopes_kd * num_xr + (slopes_kd * slopes_kd) * den_x6[:, None], 0.0)
        k_df0 = 2.0
    mses0_kd = sse_kd / max(w_sum, 1e-8)

    eye3 = 1e-3 * np.eye(3)
    eye2 = 1e-3 * np.eye(2)
    ones_n = np.ones(n, dtype=np.float64)
    for k in range(6):
        if not ungated and float(x_max6[k] - x_min6[k]) < 0.20:
            continue
        if include_bias:
            des1 = np.column_stack((ones_n, u_scale[:, k], t2_mat[:, k]))
            des1_w = des1 * wt[:, None]
            coef1 = np.linalg.solve(des1_w.T @ des1 + eye3, des1_w.T @ r_f)
            b0_1_arr, c1_1_arr, c2_1_arr = coef1[0], coef1[1], coef1[2]
            k_df1 = 6.0
        else:
            des1 = np.column_stack((u_scale[:, k], t2_mat[:, k]))
            des1_w = des1 * wt[:, None]
            coef1 = np.linalg.solve(des1_w.T @ des1 + eye2, des1_w.T @ r_f)
            b0_1_arr = np.zeros(6, dtype=np.float64)
            c1_1_arr, c2_1_arr = coef1[0], coef1[1]
            k_df1 = 5.0
        pred1 = des1 @ coef1
        mses1 = np.sum(wt[:, None] * ((r_f - pred1) ** 2), axis=0) / max(w_sum, 1e-8)

        for d in active_dims:
            if not allow_self_k and k == d:
                continue
            sl = float(slopes_kd[k, d])
            if ungated or abs(sl) >= 0.10:
                m0 = float(mses0_kd[k, d])
                b00 = float(b0_kd[k, d])
                cand_t0 = {
                    "family": "T0_linear",
                    "d": d,
                    "k": k,
                    "c": sl,
                    "b0": b00,
                    "mse": m0,
                    "bic": n * math.log(max(m0, 1e-7)) + k_df0 * log_n,
                    "pred": b00 + sl * x_f[:, k],
                    "null_mse": float(null_mses[d]),
                    "bic_null": float(bic_nulls[d]),
                }
                if not _is_blocked(cand_t0) and (d not in best_t0_by_d or m0 < best_t0_by_d[d]["mse"]):
                    best_t0_by_d[d] = cand_t0
            m1 = float(mses1[d])
            if ungated or (n >= 8 and abs(float(c2_1_arr[d])) >= 0.22 and (abs(float(c1_1_arr[d])) + abs(float(c2_1_arr[d]))) >= 0.30):
                cand_t1 = {
                    "family": "T1_low_order_basis",
                    "d": d,
                    "k": k,
                    "b0": float(b0_1_arr[d]),
                    "c1": float(c1_1_arr[d]),
                    "c2": float(c2_1_arr[d]),
                    "mse": m1,
                    "bic": n * math.log(max(m1, 1e-7)) + k_df1 * log_n,
                    "pred": pred1[:, d],
                    "null_mse": float(null_mses[d]),
                    "bic_null": float(bic_nulls[d]),
                }
                if not _is_blocked(cand_t1) and (d not in best_t1_by_d or m1 < best_t1_by_d[d]["mse"]):
                    best_t1_by_d[d] = cand_t1
    all_cands.extend(best_t0_by_d.values())
    all_cands.extend(best_t1_by_d.values())

    bilin = (x_f[:, PAIR_I_NP] * x_f[:, PAIR_J_NP]).astype(np.float64)
    if include_bias:
        bm = np.sum(wt[:, None] * bilin, axis=0) / max(w_sum, 1e-8)
        bc = bilin - bm[None, :]
        rc = r_f - r_means[None, :]
        den_b = np.sum(wt[:, None] * bc * bc, axis=0)
        num_b = (bc * wt[:, None]).T @ rc
        c_mat = num_b / np.maximum(den_b[:, None], 1e-8)
        b0_mat = r_means[None, :] - c_mat * bm[:, None]
    else:
        den_b = np.sum(wt[:, None] * bilin * bilin, axis=0)
        num_b = (bilin * wt[:, None]).T @ r_f
        c_mat = num_b / np.maximum(den_b[:, None], 1e-8)
        b0_mat = np.zeros_like(c_mat)
    best_t2_by_d: Dict[int, Dict[str, Any]] = {}
    k_df2 = 3.5 if include_bias else 2.5
    min_den_b = 1e-4 if ungated else max(1e-4, 1e-3 * w_sum)
    for p_idx, (pi, pj) in enumerate(BILINEAR_PAIRS):
        if den_b[p_idx] < min_den_b:
            continue
        if not ungated and (float(x_max6[pi] - x_min6[pi]) < 0.20 or float(x_max6[pj] - x_min6[pj]) < 0.20):
            continue
        pred_p = b0_mat[p_idx][None, :] + bilin[:, p_idx : p_idx + 1] * c_mat[p_idx][None, :]
        mses_p = np.sum(wt[:, None] * ((r_f - pred_p) ** 2), axis=0) / max(w_sum, 1e-8)
        for d in active_dims:
            if not allow_self_k and (d == pi or d == pj):
                continue
            cb = float(c_mat[p_idx, d])
            if not ungated and (abs(cb) < 0.12 or abs(cb) > 6.5):
                continue
            mp_d = float(mses_p[d])
            cand_t2 = {
                "family": "T2_bilinear",
                "d": d,
                "pair_idx": p_idx,
                "i": pi,
                "j": pj,
                "c": cb,
                "b0": float(b0_mat[p_idx, d]),
                "mse": mp_d,
                "bic": n * math.log(max(mp_d, 1e-7)) + k_df2 * log_n,
                "pred": pred_p[:, d],
                "null_mse": float(null_mses[d]),
                "bic_null": float(bic_nulls[d]),
            }
            if not _is_blocked(cand_t2) and (d not in best_t2_by_d or mp_d < best_t2_by_d[d]["mse"]):
                best_t2_by_d[d] = cand_t2
    all_cands.extend(best_t2_by_d.values())

    if not all_cands:
        return {"by_dim": {}, "tested_dims": len(active_dims), "best_live": []}

    by_dim: Dict[int, Dict[str, Any]] = {}
    best_live: List[Dict[str, Any]] = []
    best_live_score = -1e18
    for d in active_dims:
        d_cands = [c for c in all_cands if c["d"] == d]
        if not d_cands:
            continue
        by_fam: Dict[str, Dict[str, Any]] = {}
        for c in d_cands:
            fam = c["family"]
            if fam not in by_fam or c["bic"] < by_fam[fam]["bic"]:
                by_fam[fam] = c
        if not ungated and "T1_low_order_basis" in by_fam:
            mech_cands = [by_fam[f] for f in ("T0_linear", "T2_bilinear", "T3_threshold") if f in by_fam]
            if mech_cands:
                best_mech = min(mech_cands, key=lambda c: c["mse"])
                best_mech_r2 = 1.0 - best_mech["mse"] / max(best_mech["null_mse"], 1e-8)
                if not include_bias and best_mech_r2 >= 0.85:
                    del by_fam["T1_low_order_basis"]
                elif include_bias and best_mech_r2 >= 0.80 and by_fam["T1_low_order_basis"]["mse"] >= 0.38 * best_mech["mse"]:
                    del by_fam["T1_low_order_basis"]
        competing = sorted(by_fam.values(), key=lambda c: c["bic"])
        min_bic = competing[0]["bic"]
        bic_win = 16.0 if n < 35 else 8.0
        live = [dict(c) for c in competing if (c["bic"] - min_bic) < bic_win]
        # Empirical-equivalence retention for confounded nonlinear twins (e.g. T2_bilinear vs T3_threshold before decoupling)
        if n < 40 and len(competing) >= 2:
            w0_pred = competing[0]["pred"]
            w0_std = float(np.std(w0_pred))
            live_fams = {c["family"] for c in live}
            for c_alt in competing[1:]:
                if c_alt["family"] in ("T2_bilinear", "T3_threshold") and c_alt["family"] != competing[0]["family"]:
                    alt_r2 = 1.0 - c_alt["mse"] / max(c_alt["null_mse"], 1e-8)
                    if alt_r2 >= 0.45 and (c_alt["bic"] - min_bic) < 24.0:
                        a_std = float(np.std(c_alt["pred"]))
                        if w0_std > 1e-5 and a_std > 1e-5:
                            corr_wa = float(np.mean(((w0_pred - np.mean(w0_pred)) / w0_std) * ((c_alt["pred"] - np.mean(c_alt["pred"])) / a_std)))
                            diff2_wa = float(np.mean((w0_pred - c_alt["pred"]) ** 2))
                            if corr_wa > 0.78 and diff2_wa < max(0.035, 0.25 * float(competing[0]["null_mse"])):
                                if c_alt["family"] not in live_fams:
                                    live.append(dict(c_alt))
                                    live_fams.add(c_alt["family"])
                                break
        weights = [math.exp(-0.5 * min(12.0, c["bic"] - min_bic)) for c in live]
        if n < 40 and len(live) >= 2:
            w0_pred = live[0]["pred"]
            w0_std = float(np.std(w0_pred))
            for idx_l in range(1, len(live)):
                c_alt = live[idx_l]
                if c_alt["family"] in ("T2_bilinear", "T3_threshold") and live[0]["family"] in ("T2_bilinear", "T3_threshold"):
                    a_std = float(np.std(c_alt["pred"]))
                    if w0_std > 1e-5 and a_std > 1e-5:
                        corr_wa = float(np.mean(((w0_pred - np.mean(w0_pred)) / w0_std) * ((c_alt["pred"] - np.mean(c_alt["pred"])) / a_std)))
                        diff2_wa = float(np.mean((w0_pred - c_alt["pred"]) ** 2))
                        if corr_wa > 0.78 and diff2_wa < max(0.035, 0.25 * float(live[0]["null_mse"])):
                            weights[idx_l] = max(weights[idx_l], 0.14 * weights[0])
        z_w = sum(weights) + 1e-12
        for c, w in zip(live, weights):
            c["posterior"] = float(w / z_w)
            c["r2"] = 1.0 - c["mse"] / max(c["null_mse"], 1e-8)
        winner = live[0]
        dbic = float(winner["bic_null"] - winner["bic"])
        r2_sel = float(winner["r2"])
        comp_score = dbic + (20.0 * live[0]["posterior"] * live[1]["posterior"] if len(live) >= 2 else 0.0)
        if comp_score > best_live_score:
            best_live_score = comp_score
            best_live = live
        survives = (winner["null_mse"] - winner["mse"] > 0.0004) if ungated else (dbic >= 3.5 and r2_sel >= 0.35)
        if survives:
            by_dim[d] = {
                "winner": winner,
                "live": live,
                "delta_bic_select": dbic,
                "r2_select": r2_sel,
            }
    return {"by_dim": by_dim, "tested_dims": len(active_dims), "best_live": best_live}


def confirm_candidate_clustered_contrastive(
    winner: Dict[str, Any],
    x_c: np.ndarray,
    r_c: np.ndarray,
    ep_c: np.ndarray,
    x_other: np.ndarray,
    r_other: np.ndarray,
    noise_sd_d: float,
    *,
    include_bias: bool,
    use_counterexample_invariance: bool,
    seed: int,
    slot: int,
    rng_B: int = 100,
    pa_c: Optional[np.ndarray] = None,
    pa_other: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """D_confirm evaluation: episode-clustered Student-t, B=100 contrastive perm, delta_R2>=0.15, seq-vs-action floor, and CE invariance."""
    n_c = len(r_c)
    p = 2 if include_bias else 1
    min_nc_req = 4 if (include_bias or winner["family"] == "T0_linear") else 3
    if n_c < min_nc_req or n_c <= p:
        return {"passes_local": False, "p_t": 1.0, "p_perm": 1.0, "r2_confirm": 0.0, "delta_r2": 0.0, "t_obs": 0.0, "reason": "too_few_rows", "sufficient_support": False}

    f_raw = _eval_cand_params_pred(winner, x_c, include_b0=False).astype(np.float64)
    if float(np.std(f_raw)) < max(0.020, 1.5 * float(noise_sd_d)):
        return {"passes_local": False, "p_t": 1.0, "p_perm": 1.0, "r2_confirm": 0.0, "delta_r2": 0.0, "t_obs": 0.0, "reason": "low_signal_variance", "sufficient_support": False}
    if winner["family"] == "T2_bilinear":
        pi_c, pj_c = int(winner["i"]), int(winner["j"])
        if float(np.ptp(x_c[:, pi_c])) < 0.08 or float(np.ptp(x_c[:, pj_c])) < 0.08:
            return {"passes_local": False, "p_t": 1.0, "p_perm": 1.0, "r2_confirm": 0.0, "delta_r2": 0.0, "t_obs": 0.0, "reason": "low_axis_spread", "sufficient_support": False}
    else:
        k_c = int(winner["k"])
        if float(np.ptp(x_c[:, k_c])) < 0.08:
            return {"passes_local": False, "p_t": 1.0, "p_perm": 1.0, "r2_confirm": 0.0, "delta_r2": 0.0, "t_obs": 0.0, "reason": "low_axis_spread", "sufficient_support": False}
    r_vec = r_c.astype(np.float64)
    if include_bias:
        b0_sel = float(winner.get("b0", 0.0))
        null_mse_c = float(np.mean((r_vec - np.mean(r_vec)) ** 2))
        pred_sel = b0_sel + f_raw
        r_cc = r_vec - np.mean(r_vec)
        f_cc = f_raw - np.mean(f_raw)
    else:
        null_mse_c = float(np.mean(r_vec * r_vec))
        pred_sel = f_raw
        r_cc = r_vec
        f_cc = f_raw

    mse_sel_c = float(np.mean((r_vec - pred_sel) ** 2))
    r2_confirm = 1.0 - mse_sel_c / max(null_mse_c, 1e-8)
    delta_r2_base = (null_mse_c - mse_sel_c) / max(null_mse_c, 1e-8)
    var_gain = null_mse_c - mse_sel_c

    ff = float(np.dot(f_cc, f_cc))
    if ff < 1e-10:
        return {"passes_local": False, "p_t": 1.0, "p_perm": 1.0, "r2_confirm": float(r2_confirm), "delta_r2": float(delta_r2_base), "t_obs": 0.0, "reason": "zero_signal", "sufficient_support": False}

    alpha_hat = float(np.dot(r_cc, f_cc) / ff)

    uniq_ep = np.unique(ep_c)
    n_ep_c = len(uniq_ep)
    if n_ep_c < 3:
        return {"passes_local": False, "p_t": 1.0, "p_perm": 1.0, "r2_confirm": float(r2_confirm), "delta_r2": float(delta_r2_base), "t_obs": 0.0, "reason": "too_few_episodes", "sufficient_support": False}

    sufficient_support = (n_ep_c >= 4 and n_c >= 5) or (n_ep_c >= 3 and n_c >= 8)

    # Check active/inactive hinge support in D_confirm for T3_threshold
    if winner["family"] == "T3_threshold":
        u_c = float(winner["s_dir"]) * x_c[:, int(winner["k"])]
        th_c = float(winner["th"])
        na_c = int(np.sum(u_c > th_c + 0.02))
        ni_c = int(np.sum(u_c <= th_c + 0.02))
        req_side = 1 if r2_confirm >= 0.72 else 2
        req_ni = 0 if (r2_confirm >= 0.78 and na_c >= 4) else req_side
        min_hinge_rows = 3 if (not include_bias and r2_confirm >= 0.80) else 4
        if na_c < req_side or ni_c < req_ni or (na_c + ni_c) < min_hinge_rows:
            return {"passes_local": False, "p_t": 1.0, "p_perm": 1.0, "r2_confirm": float(r2_confirm), "delta_r2": float(delta_r2_base), "t_obs": 0.0, "reason": "insufficient_hinge_support", "sufficient_support": False}

    # Effect-size magnitude guard against tiny LOPO/LOAO noise regressions
    fam = winner["family"]
    if fam == "T1_low_order_basis":
        eff_mag = abs(float(winner.get("c1", 0.0))) + abs(float(winner.get("c2", 0.0)))
        eff_ok = eff_mag * abs(alpha_hat) >= 0.45 and abs(float(winner.get("c2", 0.0))) >= 0.25
    else:
        eff_ok = abs(float(winner.get("c", 0.0)) * alpha_hat) >= 0.28

    resid_fit = r_cc - alpha_hat * f_cc
    ep_scores = np.array([float(np.sum(f_cc[ep_c == e] * resid_fit[ep_c == e])) for e in uniq_ep], dtype=np.float64)
    df_ep = n_ep_c - 1
    var_cluster = (float(n_ep_c) / float(df_ep)) * float(np.sum(ep_scores * ep_scores)) / (ff * ff)
    s2_ols = max(float(np.dot(resid_fit, resid_fit)) / float(max(1, n_c - p)), 1e-12)
    var_ols = s2_ols / ff
    se_ep = math.sqrt(max(var_cluster, var_ols, 1e-16))
    t_obs = alpha_hat / se_ep
    p_t = student_t_sf(t_obs, df_ep)

    # Vectorized B=100 contrastive permutation + sequential-vs-action residual reduction floor
    rng_perm = np.random.default_rng(int(seed) + 9001 * (slot + 1) + 131 * (int(winner["d"]) + 1))
    seq_vs_action_delta_r2 = 1.0
    if len(r_other) >= 6:
        f_oth = _eval_cand_params_pred(winner, x_other, include_b0=False).astype(np.float64)
        r_oth = r_other.astype(np.float64)
        if include_bias:
            f_oth_cc = f_oth - np.mean(f_oth)
            r_oth_cc = r_oth - np.mean(r_oth)
        else:
            f_oth_cc = f_oth
            r_oth_cc = r_oth
        f_pool = np.concatenate((f_cc, f_oth_cc))
        r_pool = np.concatenate((r_cc, r_oth_cc))
        n_pool = len(r_pool)

        ff_oth = float(np.dot(f_oth_cc, f_oth_cc))
        alpha_oth = float(np.dot(r_oth_cc, f_oth_cc) / max(ff_oth, 1e-8)) if ff_oth > 1e-8 else 0.0
        contrast_obs = alpha_hat - alpha_oth

        rf_pool = r_pool * f_pool
        f2_pool = f_pool * f_pool
        tot_rf = float(np.sum(rf_pool))
        tot_f2 = float(np.sum(f2_pool))

        noise_keys = rng_perm.random((rng_B, n_pool))
        perm_src_idx = np.argpartition(noise_keys, n_c, axis=1)[:, :n_c]
        rf_src = np.sum(rf_pool[perm_src_idx], axis=1)
        f2_src = np.sum(f2_pool[perm_src_idx], axis=1)
        rf_oth_p = tot_rf - rf_src
        f2_oth_p = tot_f2 - f2_src
        alpha_src_p = rf_src / np.maximum(f2_src, 1e-8)
        alpha_oth_p = rf_oth_p / np.maximum(f2_oth_p, 1e-8)
        contrast_perm = alpha_src_p - alpha_oth_p
        p_perm = (1.0 + float(np.sum(contrast_perm >= contrast_obs))) / float(rng_B + 1)
        contrast_ok = contrast_obs >= 0.30

        # Sequential-vs-action residual reduction floor (sequential slots must improve over pooled action fit by >= 0.15)
        if slot >= 5 and ff_oth > 1e-8 and alpha_oth > 0.0:
            mse_after_action = float(np.mean((r_cc - alpha_oth * f_cc) ** 2))
            mse_slot_only = float(np.mean((r_cc - alpha_hat * f_cc) ** 2))
            seq_vs_action_delta_r2 = (mse_after_action - mse_slot_only) / max(mse_after_action, 1e-8)
            if seq_vs_action_delta_r2 < 0.15:
                contrast_ok = False

        # Reject LOPO/LOAO single-group bleed-through
        if contrast_ok and pa_other is not None and len(pa_other) == len(r_oth_cc):
            mean_ff_src = ff / max(float(n_c), 1.0)
            for p_val in np.unique(pa_other):
                if int(p_val) < 0:
                    continue
                mp = pa_other == p_val
                n_mp = int(mp.sum())
                if n_mp >= 4:
                    ff_p = float(np.dot(f_oth_cc[mp], f_oth_cc[mp]))
                    if ff_p > max(1e-3, 0.25 * mean_ff_src * float(n_mp)):
                        rp = r_oth_cc[mp]
                        fp = f_oth_cc[mp]
                        alpha_p = float(np.dot(rp, fp) / ff_p)
                        null_p = float(np.dot(rp, rp))
                        sse_p = float(np.sum((rp - alpha_p * fp) ** 2))
                        r2_p = 1.0 - sse_p / max(null_p, 1e-8)
                        if r2_p >= 0.40 and abs(alpha_p) >= 1.25 * abs(alpha_hat):
                            contrast_ok = False
                            break

        # Action slots (s < 5): reject sequential laws masquerading as action-wide laws
        if contrast_ok and slot < 5 and pa_c is not None and len(pa_c) == len(r_cc):
            best_p = -1
            best_score_p = -1.0
            for p_val in np.unique(pa_c):
                if int(p_val) < 0:
                    continue
                mp = pa_c == p_val
                if int(mp.sum()) >= 2:
                    sc_p = float(np.dot(r_cc[mp], f_cc[mp]))
                    if sc_p > best_score_p:
                        best_score_p = sc_p
                        best_p = int(p_val)
            if best_p >= 0:
                m_rem = (pa_c >= 0) & (pa_c != best_p)
                n_rem = int(m_rem.sum())
                if n_rem >= 6:
                    r_rem = r_vec[m_rem] - np.mean(r_vec[m_rem])
                    f_rem = f_raw[m_rem] - np.mean(f_raw[m_rem])
                    ff_rem = float(np.dot(f_rem, f_rem))
                    mean_ff_c = ff / max(float(n_c), 1.0)
                    if ff_rem <= max(1e-3, 0.15 * mean_ff_c * float(n_rem)):
                        contrast_ok = False
                    else:
                        alpha_rem = float(np.dot(r_rem, f_rem) / ff_rem)
                        null_rem = float(np.dot(r_rem, r_rem))
                        sse_rem = float(np.sum((r_rem - alpha_rem * f_rem) ** 2))
                        r2_rem = 1.0 - sse_rem / max(null_rem, 1e-8)
                        if alpha_rem < 0.35 * alpha_hat or r2_rem < 0.25:
                            contrast_ok = False
    else:
        ep_map = {int(e): i for i, e in enumerate(uniq_ep)}
        blk_ids = np.array([ep_map[int(e)] for e in ep_c], dtype=np.int64)
        s_blk = rng_perm.choice([-1.0, 1.0], size=(rng_B, n_ep_c))
        r_perm = s_blk[:, blk_ids] * r_cc[None, :]
        if include_bias:
            r_perm = r_perm - np.mean(r_perm, axis=1, keepdims=True)
        alpha_perm = (r_perm @ f_cc) / ff
        p_perm = (1.0 + float(np.sum(alpha_perm >= alpha_hat))) / float(rng_B + 1)
        contrast_ok = True

    resid_pred = r_vec - pred_sel
    ce_outliers = float(np.mean(np.abs(resid_pred) > max(0.30, 6.0 * noise_sd_d)))
    ce_fail = (n_c >= 10) and (ce_outliers > 0.25) and (r2_confirm < 0.72)

    # Cross-episode counterexample invariance pruning: Leave-One-Episode-Out jackknife + split-half temporal check
    invariance_fail = False
    if use_counterexample_invariance and n_ep_c >= 4:
        # 1) Leave-One-Episode-Out jackknife: reject if a single influential episode drives the fit
        ep_infl = np.array([float(np.sum(np.abs(f_cc[ep_c == e] * r_cc[ep_c == e]))) for e in uniq_ep], dtype=np.float64)
        top_ep = uniq_ep[int(np.argmax(ep_infl))]
        m_loo = ep_c != top_ep
        if int(m_loo.sum()) >= 3:
            r_l = r_vec[m_loo]
            p_l = pred_sel[m_loo]
            f_l = f_raw[m_loo]
            if include_bias:
                r_lc = r_l - np.mean(r_l)
                f_lc = f_l - np.mean(f_l)
                null_l = float(np.mean(r_lc * r_lc))
            else:
                r_lc = r_l
                f_lc = f_l
                null_l = float(np.mean(r_l * r_l))
            ff_l = float(np.dot(f_lc, f_lc))
            if null_l > max(0.002, 2.0 * noise_sd_d * noise_sd_d) and ff_l > 1e-8:
                alpha_l = float(np.dot(r_lc, f_lc) / ff_l)
                mse_l = float(np.mean((r_l - p_l) ** 2))
                r2_l = 1.0 - mse_l / max(null_l, 1e-8)
                if alpha_l < 0.30 * alpha_hat or r2_l < 0.25:
                    invariance_fail = True

        # 2) Temporal split-half consistency across chronologically ordered D_confirm episodes
        if not invariance_fail and n_ep_c >= 5:
            sorted_u = np.sort(uniq_ep)
            mid_u = len(sorted_u) // 2
            halves = (np.isin(ep_c, sorted_u[:mid_u]), np.isin(ep_c, sorted_u[mid_u:]))
            mean_ff_c = ff / max(float(n_c), 1.0)
            for mh in halves:
                nh = int(mh.sum())
                if nh >= 3 and len(np.unique(ep_c[mh])) >= 2:
                    rh = r_vec[mh]
                    ph = pred_sel[mh]
                    fh = f_raw[mh]
                    rh_c = (rh - np.mean(rh)) if include_bias else rh
                    fh_c = (fh - np.mean(fh)) if include_bias else fh
                    ff_h = float(np.dot(fh_c, fh_c))
                    null_h = float(np.mean(rh_c * rh_c))
                    if ff_h >= 0.20 * mean_ff_c * float(nh) and null_h >= max(0.004, 3.0 * noise_sd_d * noise_sd_d):
                        alpha_h = float(np.dot(rh_c, fh_c) / max(ff_h, 1e-8))
                        mse_h = float(np.mean((rh - ph) ** 2))
                        r2_h = 1.0 - mse_h / max(null_h, 1e-8)
                        if alpha_h < 0.25 * alpha_hat or r2_h < 0.15:
                            invariance_fail = True
                            break

    min_var = max(0.0005, 2.0 * (noise_sd_d ** 2))
    if slot < 5 and fam == "T1_low_order_basis":
        min_r2_req = 0.82
    elif slot >= 5 and fam == "T1_low_order_basis":
        min_r2_req = 0.94 if n_c >= 8 else 1.01
    elif slot >= 5 and fam == "T0_linear" and n_c < 8:
        min_r2_req = 0.90
    elif slot >= 5 and n_c <= 6:
        min_r2_req = 0.72
    elif fam == "T1_low_order_basis":
        min_r2_req = 0.58
    else:
        min_r2_req = 0.50
    passes_local = (
        0.45 <= alpha_hat <= 1.85
        and eff_ok
        and contrast_ok
        and delta_r2_base >= 0.15
        and r2_confirm >= min_r2_req
        and seq_vs_action_delta_r2 >= 0.15
        and var_gain >= min_var
        and p_t <= 0.045
        and p_perm <= 0.04
        and not ce_fail
        and not invariance_fail
    )
    reason = "ok"
    if not passes_local:
        if invariance_fail or ce_fail:
            reason = "failed_counterexample_invariance"
        elif not contrast_ok or p_perm > 0.04:
            reason = "failed_contrastive_perm"
        elif delta_r2_base < 0.15 or r2_confirm < min_r2_req:
            reason = "failed_delta_r2_floor"
        else:
            reason = "failed_d_confirm"
    return {
        "passes_local": bool(passes_local),
        "p_t": float(p_t),
        "p_perm": float(p_perm),
        "p_eff": float(max(p_t, p_perm)),
        "r2_confirm": float(r2_confirm),
        "delta_r2": float(delta_r2_base),
        "seq_vs_action_delta_r2": float(seq_vs_action_delta_r2),
        "alpha_hat": float(alpha_hat),
        "t_obs": float(t_obs),
        "df": int(df_ep),
        "reason": reason,
        "sufficient_support": bool(sufficient_support),
    }


def discover_linear_invariant_svd(x_arr: np.ndarray, y_arr: np.ndarray) -> Optional[Dict[str, Any]]:
    if len(x_arr) < 24:
        return None
    dx = (y_arr - x_arr).astype(np.float64)
    dx_axis_rms = np.sqrt(np.mean(dx * dx, axis=0))
    if float(np.linalg.norm(dx_axis_rms)) < 1e-3:
        return None
    _, svals, vt = np.linalg.svd(dx, full_matrices=False)
    if len(svals) < 6:
        return None
    w = vt[-1].copy()
    w /= np.linalg.norm(w) + 1e-12
    max_idx = int(np.argmax(np.abs(w)))
    if w[max_idx] < 0:
        w = -w
    moving_support = int(np.sum((np.abs(w) > 0.15) & (dx_axis_rms > 0.025)))
    if moving_support < 2:
        return None
    proj_rms = float(np.sqrt(np.mean((dx @ w) ** 2)))
    ratio = float(svals[-1] / (svals[-2] + 1e-8))
    if proj_rms < 0.015 and ratio < 0.12:
        return {
            "family": "T4_invariant",
            "w": w,
            "proj_rms": proj_rms,
            "sv_ratio": ratio,
        }
    return None


def _detect_regime_changepoints(episodes: Sequence[Dict[str, np.ndarray]], min_seg: int = 5) -> List[List[int]]:
    """Strictly blind CUSUM / BIC / residual-shift segmentation over numeric (x_t, a_t, x_{t+1}) streams."""
    n_ep = len(episodes)
    if n_ep < 2 * min_seg:
        return [list(range(n_ep))]

    ep_xtx = np.zeros((n_ep, 5, 6, 2, 2), dtype=np.float64)
    ep_xty = np.zeros((n_ep, 5, 6, 2), dtype=np.float64)
    ep_yy = np.zeros((n_ep, 5, 6), dtype=np.float64)
    ep_cnt = np.zeros(n_ep, dtype=np.int64)
    for ei, ep in enumerate(episodes):
        x = ep["x"].astype(np.float64)
        y = ep["y"].astype(np.float64)
        a = ep["a"]
        ep_cnt[ei] = len(a)
        for act in range(5):
            ma = a == act
            if not ma.any():
                continue
            xa = x[ma]
            ya = y[ma]
            na = float(len(xa))
            sx = np.sum(xa, axis=0)
            sxx = np.sum(xa * xa, axis=0)
            sy = np.sum(ya, axis=0)
            sxy = np.sum(xa * ya, axis=0)
            syy = np.sum(ya * ya, axis=0)
            ep_xtx[ei, act, :, 0, 0] = na
            ep_xtx[ei, act, :, 0, 1] = sx
            ep_xtx[ei, act, :, 1, 0] = sx
            ep_xtx[ei, act, :, 1, 1] = sxx
            ep_xty[ei, act, :, 0] = sy
            ep_xty[ei, act, :, 1] = sxy
            ep_yy[ei, act, :] = syy

    p_xtx = np.concatenate((np.zeros((1, 5, 6, 2, 2)), np.cumsum(ep_xtx, axis=0)), axis=0)
    p_xty = np.concatenate((np.zeros((1, 5, 6, 2)), np.cumsum(ep_xty, axis=0)), axis=0)
    p_yy = np.concatenate((np.zeros((1, 5, 6)), np.cumsum(ep_yy, axis=0)), axis=0)
    p_cnt = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(ep_cnt)), axis=0)

    def _interval_bic_batch(s_arr: np.ndarray, e_arr: np.ndarray) -> np.ndarray:
        n_rows = (p_cnt[e_arr] - p_cnt[s_arr]).astype(np.float64)
        xtx = p_xtx[e_arr] - p_xtx[s_arr]
        xty = p_xty[e_arr] - p_xty[s_arr]
        yy = p_yy[e_arr] - p_yy[s_arr]
        a00 = xtx[:, :, :, 0, 0] + 1e-3
        a01 = xtx[:, :, :, 0, 1]
        a11 = xtx[:, :, :, 1, 1] + 1e-3
        det = np.maximum(a00 * a11 - a01 * a01, 1e-9)
        b0 = (a11 * xty[:, :, :, 0] - a01 * xty[:, :, :, 1]) / det
        b1 = (-a01 * xty[:, :, :, 0] + a00 * xty[:, :, :, 1]) / det
        rss = np.maximum(yy - b0 * xty[:, :, :, 0] - b1 * xty[:, :, :, 1], 0.0)
        rss_d = np.sum(rss, axis=1)
        mse_d = np.maximum(rss_d / np.maximum(n_rows[:, None], 1.0), 1e-3)
        return n_rows * np.sum(np.log(mse_d), axis=1)

    splits: List[Tuple[int, int]] = [(0, n_ep)]
    bounds: set[int] = {0, n_ep}
    while splits:
        a, b = splits.pop()
        if b - a < 2 * min_seg:
            continue
        bic_full = float(_interval_bic_batch(np.array([a]), np.array([b]))[0])
        n_rows = int(p_cnt[b] - p_cnt[a])
        pen = 1.5 * 60.0 * math.log(max(n_rows, 2))
        ts = np.arange(a + min_seg, b - min_seg + 1, dtype=np.int64)
        if len(ts) == 0:
            continue
        bic_left = _interval_bic_batch(np.full_like(ts, a), ts)
        bic_right = _interval_bic_batch(ts, np.full_like(ts, b))
        gains = bic_full - (bic_left + bic_right)
        best_idx = int(np.argmax(gains))
        best_gain = float(gains[best_idx])
        if best_gain > pen and (best_gain / max(float(n_rows), 1.0)) > 0.25:
            best_t = int(ts[best_idx])
            bounds.add(best_t)
            splits.append((a, best_t))
            splits.append((best_t, b))

    # Coordinate-descent refinement of interior changepoints to eliminate greedy binary-split drift
    sorted_b = sorted(bounds)
    if len(sorted_b) > 2:
        for _refine in range(2):
            changed = False
            for idx_b in range(1, len(sorted_b) - 1):
                left_b = sorted_b[idx_b - 1]
                right_b = sorted_b[idx_b + 1]
                lo_t = left_b + min_seg
                hi_t = right_b - min_seg
                if hi_t < lo_t:
                    continue
                ts = np.arange(lo_t, hi_t + 1, dtype=np.int64)
                bic_sum = _interval_bic_batch(np.full_like(ts, left_b), ts) + _interval_bic_batch(ts, np.full_like(ts, right_b))
                best_t = int(ts[int(np.argmin(bic_sum))])
                if best_t != sorted_b[idx_b]:
                    sorted_b[idx_b] = best_t
                    changed = True
            if not changed:
                break

    segments = [list(range(sorted_b[i], sorted_b[i + 1])) for i in range(len(sorted_b) - 1)]
    while len(segments) > MAX_REGIMES:
        segments[0].extend(segments[1])
        segments.pop(1)
    return segments


def _kadane_max_subarray(scores: np.ndarray) -> Tuple[int, int, float]:
    best_sum = -1e18
    best_l = 0
    best_r = -1
    cur_sum = 0.0
    cur_l = 0
    for idx, val in enumerate(scores):
        if cur_sum <= 0.0:
            cur_sum = float(val)
            cur_l = idx
        else:
            cur_sum += float(val)
        if cur_sum > best_sum:
            best_sum = cur_sum
            best_l = cur_l
            best_r = idx
    return best_l, best_r, best_sum


def _intervals_from_selected_eps(sub_eps_sel: Sequence[int], all_sel_eps: Sequence[int]) -> List[Tuple[int, int]]:
    sel_set = set(int(e) for e in sub_eps_sel)
    sorted_sel = sorted(int(e) for e in all_sel_eps)
    ranges: List[Tuple[int, int]] = []
    in_run = False
    run_start = 0
    last_hit = 0
    gap = 0
    for e in sorted_sel:
        if e in sel_set:
            if not in_run:
                in_run = True
                run_start = e
            last_hit = e
            gap = 0
        else:
            if in_run:
                gap += 1
                if gap > 2:
                    ranges.append((max(sorted_sel[0], run_start - 1), last_hit + 1))
                    in_run = False
    if in_run:
        ranges.append((max(sorted_sel[0], run_start - 1), last_hit + 1))
    return ranges


def _eps_in_ranges(ep_list: Sequence[int], ranges: Sequence[Tuple[int, int]]) -> set[int]:
    out: set[int] = set()
    for e in ep_list:
        for lo, hi in ranges:
            if lo <= e <= hi:
                out.add(int(e))
                break
    return out


class _SuiteAHardV3WorldConfig:
    """Evaluator-only configuration for honest 3-step keyed-lock SuiteA-Hard-v3 (never exposed to Core)."""

    def __init__(self, seed: int) -> None:
        rng = np.random.default_rng(int(seed) + 810003)
        self.seed = int(seed)
        axes0 = rng.choice(6, size=3, replace=False)
        w0 = np.zeros(6, dtype=np.float64)
        raw_w = rng.choice([-1.0, 1.0], size=3) * rng.uniform(0.7, 1.3, size=3)
        w0[axes0] = raw_w
        w0 /= np.linalg.norm(w0)
        if w0[int(axes0[0])] < 0:
            w0 = -w0
        self.r0_w = w0
        proj = np.eye(6) - np.outer(w0, w0)
        self.r0_proj = proj
        self.r0_mats = []
        self.r0_biases = []
        self.r0_cross_pairs = [(int(axes0[0]), int(axes0[1])), (int(axes0[1]), int(axes0[2]))]
        self.r0_cross_c = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.18, 0.28))
        for _ in range(5):
            m = rng.normal(0.0, 1.0, size=(6, 6))
            m = 0.15 * 0.5 * (m - m.T) - 0.35 * np.eye(6)
            a_mat = np.eye(6) + proj @ m @ proj
            b_vec = proj @ rng.uniform(-0.24, 0.24, size=6)
            self.r0_mats.append(a_mat)
            self.r0_biases.append(b_vec)

        perm_axes = rng.permutation(6)
        perm_acts = rng.permutation(5)
        families_r1 = ["T2_bilinear", "T3_threshold"]
        if rng.random() < 0.5:
            families_r1 = ["T3_threshold", "T2_bilinear"]
        self.r1_decay = float(rng.uniform(0.48, 0.56))
        self.r1_bg_offsets = rng.uniform(-0.34, 0.34, size=(5, 6))
        self.r1_bg_offsets -= np.mean(self.r1_bg_offsets, axis=0, keepdims=True)
        self.r1_osc_f1 = float(rng.uniform(5.8, 6.8))
        self.r1_osc_f2 = float(rng.uniform(4.8, 5.6))
        self.r1_probes = [
            {
                "family": families_r1[0],
                "i": int(perm_axes[0]),
                "j": int(perm_axes[1]),
                "d": int(perm_axes[2]),
                "a_unlock": int(perm_acts[0]),
                "a_perturb": int(perm_acts[1]),
                "a_probe": int(perm_acts[2]),
                "c": float(rng.choice([-1.0, 1.0]) * rng.uniform(0.95, 1.30)),
                "s_dir": float(rng.choice([-1.0, 1.0])),
                "th": 0.0,
                "tau_c": float(rng.uniform(0.14, 0.34)),
            },
            {
                "family": families_r1[1],
                "i": int(perm_axes[3]),
                "j": int(perm_axes[4]),
                "d": int(perm_axes[5]),
                "a_unlock": int(perm_acts[0]),
                "a_perturb": int(perm_acts[3]),
                "a_probe": int(perm_acts[4]),
                "c": float(rng.choice([-1.0, 1.0]) * rng.uniform(0.95, 1.30)),
                "s_dir": float(rng.choice([-1.0, 1.0])),
                "th": 0.0,
                "tau_c": float(rng.uniform(0.14, 0.34)),
            },
        ]
        for p_init in self.r1_probes:
            others_i = [a_o for a_o in range(5) if a_o != p_init["a_unlock"]]
            cur_m = float(np.mean(self.r1_bg_offsets[others_i, p_init["i"]]))
            self.r1_bg_offsets[others_i, p_init["i"]] += (-0.11 * p_init["s_dir"]) - cur_m

        r2_axes = rng.permutation(6)
        r2_acts = rng.permutation(5)
        self.r2_decay = float(rng.uniform(0.60, 0.68))
        self.r2_bg_offsets = rng.uniform(-0.20, 0.20, size=(5, 6))
        self.r2_laws = {
            "a_t3": int(r2_acts[0]),
            "k_t3": int(r2_axes[0]),
            "d_t3": int(r2_axes[1]),
            "s_dir": float(rng.choice([-1.0, 1.0])),
            "th": float(rng.uniform(-0.20, 0.20)),
            "c_t3": float(rng.choice([-1.0, 1.0]) * rng.uniform(0.95, 1.30)),
            "a_t0": int(r2_acts[1]),
            "k_t0": int(r2_axes[2]),
            "d_t0": int(r2_axes[3]),
            "c_t0": float(rng.choice([-1.0, 1.0]) * rng.uniform(0.75, 1.05)),
            "a_t1": int(r2_acts[2]),
            "k_t1": int(r2_axes[4]),
            "d_t1": int(r2_axes[5]),
            "c1_t1": float(rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 0.65)),
            "c2_t1": float(rng.choice([-1.0, 1.0]) * rng.uniform(0.65, 0.95)),
            "bg_k1": int(r2_axes[0]),
            "bg_k2": int(r2_axes[2]),
        }

        r3_axes = rng.permutation(6)
        r3_acts = rng.permutation(5)
        self.r3_decay = float(rng.uniform(0.76, 0.84))
        self.r3_chain = {
            "a0": int(r3_acts[0]),
            "a1": int(r3_acts[1]),
            "a2": int(r3_acts[2]),
            "k0": int(r3_axes[0]),
            "k1": int(r3_axes[1]),
            "d_goal": int(r3_axes[2]),
            "th1": 0.10,
            "c1": float(rng.uniform(1.10, 1.40)),
            "th2": 0.12,
            "c2": float(rng.uniform(1.10, 1.40)),
            "bg_k": int(r3_axes[3]),
        }


class SuiteAHardV3Environment:
    """Oracle-free honest 3-step keyed-lock SuiteA-Hard-v3 (4 regimes x 10 episodes x 20 steps = 40 episodes)."""

    def __init__(self, seed: int) -> None:
        self._cfg = _SuiteAHardV3WorldConfig(seed)
        self._ep_rng = np.random.default_rng(int(seed) + 810999)
        self._ep_cursor = 0
        self._step_in_ep = 0
        self._state = np.zeros(6, dtype=np.float64)
        self._prev_act = -1
        self._unlocked = [False, False]
        self._decoupled = [False, False]
        self.episodes_per_regime = 10
        self.episode_length = 20
        self.total_episodes = 40

    def _regime_of_ep(self, ep_idx: int) -> int:
        return min(3, ep_idx // self.episodes_per_regime)

    def reset_episode(self) -> np.ndarray:
        if self._ep_cursor >= self.total_episodes:
            raise StopIteration("SuiteA-Hard-v3 episodes exhausted")
        reg = self._regime_of_ep(self._ep_cursor)
        self._state = self._ep_rng.uniform(-0.85, 0.85, size=6)
        if reg == 1:
            for p in self._cfg.r1_probes:
                xi = float(self._ep_rng.uniform(-0.85, 0.85))
                self._state[p["i"]] = xi
                sig = 1.0 if (p["s_dir"] * xi > p["th"]) else 0.0
                self._state[p["j"]] = 0.90 * sig
        self._step_in_ep = 0
        self._prev_act = -1
        self._unlocked = [False, False]
        self._decoupled = [False, False]
        return self._state.astype(np.float32).copy()

    def transition_noiseless(
        self,
        reg: int,
        x: np.ndarray,
        prev_act: int,
        act: int,
        decoupled_flags: Optional[Sequence[bool]] = None,
        unlocked_flags: Optional[Sequence[bool]] = None,
    ) -> np.ndarray:
        x = x.astype(np.float64)
        if reg == 0:
            cross_vec = np.zeros(6, dtype=np.float64)
            (ia, ib), (ic, id_) = self._cfg.r0_cross_pairs
            cross_vec[ia] = self._cfg.r0_cross_c * (x[ia] / BASIS_SCALE) * (x[ib] / BASIS_SCALE)
            cross_vec[ic] = -self._cfg.r0_cross_c * (x[ic] / BASIS_SCALE) * (x[id_] / BASIS_SCALE)
            return self._cfg.r0_mats[act] @ x + self._cfg.r0_biases[act] + self._cfg.r0_proj @ cross_vec
        if reg == 1:
            nxt = self._cfg.r1_decay * x + self._cfg.r1_bg_offsets[act]
            j_set = {p["j"] for p in self._cfg.r1_probes}
            i0 = self._cfg.r1_probes[0]["i"]
            i1 = self._cfg.r1_probes[1]["i"]
            for ax in range(6):
                if ax not in j_set:
                    src_osc = i0 if ax % 2 == 0 else i1
                    nxt[ax] += 0.24 * math.sin(self._cfg.r1_osc_f1 * x[src_osc]) + 0.14 * math.cos(self._cfg.r1_osc_f2 * x[i0])
            for idx_p, p in enumerate(self._cfg.r1_probes):
                i, j, d = p["i"], p["j"], p["d"]
                is_dec = bool(decoupled_flags[idx_p]) if decoupled_flags is not None else False
                is_unl = bool(unlocked_flags[idx_p]) if unlocked_flags is not None else False
                in_band = p["tau_c"] <= (p["s_dir"] * x[i]) <= (p["tau_c"] + 0.18)
                if act == p["a_unlock"]:
                    nxt[i] = 0.42 * x[i] + 0.58 * p["s_dir"] * (p["tau_c"] + 0.09)
                    sig = 1.0 if (p["s_dir"] * nxt[i] > p["th"]) else 0.0
                    nxt[j] = 0.90 * sig
                elif is_unl and prev_act == p["a_unlock"] and act == p["a_perturb"] and in_band:
                    nxt[i] = 0.50 * x[i] + 0.45 * p["s_dir"]
                    nxt[j] = -0.60 * abs(x[j]) - 0.55
                elif is_dec and prev_act == p["a_perturb"] and act == p["a_probe"]:
                    nxt[j] = 0.70 * x[j]
                    if p["family"] == "T2_bilinear":
                        nxt[d] += p["c"] * x[i] * x[j]
                    else:
                        nxt[d] += p["c"] * (0.90 * p["s_dir"]) * max(p["s_dir"] * x[i] - p["th"], 0.0)
                else:
                    sig = 1.0 if (p["s_dir"] * nxt[i] > p["th"]) else 0.0
                    nxt[j] = 0.90 * sig
                    if act == p["a_probe"]:
                        if p["family"] == "T2_bilinear":
                            nxt[d] += p["c"] * x[i] * x[j]
                        else:
                            nxt[d] += p["c"] * (0.90 * p["s_dir"]) * max(p["s_dir"] * x[i] - p["th"], 0.0)
            return np.clip(nxt, -1.5, 1.5)
        if reg == 2:
            l2 = self._cfg.r2_laws
            nxt = self._cfg.r2_decay * x + self._cfg.r2_bg_offsets[act]
            s_bg1 = 0.25 * math.sin(6.5 * x[l2["bg_k1"]])
            c_bg2 = 0.25 * math.cos(5.5 * x[l2["bg_k2"]])
            for ax in range(6):
                nxt[ax] += s_bg1 if ax % 2 == 0 else c_bg2
            if act == l2["a_t3"]:
                nxt[l2["d_t3"]] += l2["c_t3"] * max(l2["s_dir"] * x[l2["k_t3"]] - l2["th"], 0.0)
            if act == l2["a_t0"]:
                nxt[l2["d_t0"]] += l2["c_t0"] * x[l2["k_t0"]]
            if act == l2["a_t1"]:
                uk = x[l2["k_t1"]] / BASIS_SCALE
                nxt[l2["d_t1"]] += l2["c1_t1"] * uk + l2["c2_t1"] * (2.0 * uk * uk)
            return np.clip(nxt, -1.5, 1.5)
        nxt = self._cfg.r3_decay * x
        ch = self._cfg.r3_chain
        nxt[ch["bg_k"]] += 0.22 * math.sin(6.0 * x[ch["k0"]])
        if act == ch["a0"]:
            nxt[ch["k0"]] = 0.50 * x[ch["k0"]] + 0.05
        elif act != ch["a1"]:
            nxt[ch["k0"]] += 0.12 * math.sin(1.2 * (act + 1))
        if prev_act == ch["a0"] and act == ch["a1"]:
            nxt[ch["k1"]] += ch["c1"] * max(x[ch["k0"]] - ch["th1"], 0.0)
        if prev_act == ch["a1"] and act == ch["a2"]:
            nxt[ch["d_goal"]] += ch["c2"] * max(x[ch["k1"]] - ch["th2"], 0.0)
        return np.clip(nxt, -1.5, 1.5)

    def step(self, action: int) -> np.ndarray:
        act = int(action)
        reg = self._regime_of_ep(self._ep_cursor)
        nxt = self.transition_noiseless(reg, self._state, self._prev_act, act, self._decoupled, self._unlocked)
        new_unlocked = [False, False]
        new_decoupled = [False, False]
        if reg == 1:
            for idx_p, p in enumerate(self._cfg.r1_probes):
                in_band = p["tau_c"] <= (p["s_dir"] * self._state[p["i"]]) <= (p["tau_c"] + 0.18)
                new_unlocked[idx_p] = (act == p["a_unlock"])
                if self._unlocked[idx_p] and self._prev_act == p["a_unlock"] and act == p["a_perturb"] and in_band:
                    new_decoupled[idx_p] = True
        sigma = 0.0015 if reg == 0 else 0.006
        nxt = nxt + self._ep_rng.normal(0.0, sigma, size=6)
        if reg == 1:
            for idx_p, p in enumerate(self._cfg.r1_probes):
                if not new_decoupled[idx_p] and not (self._decoupled[idx_p] and self._prev_act == p["a_perturb"] and act == p["a_probe"]):
                    sig = 1.0 if (p["s_dir"] * nxt[p["i"]] > p["th"]) else 0.0
                    nxt[p["j"]] = 0.90 * sig
        self._state = nxt
        self._prev_act = act
        self._unlocked = new_unlocked
        self._decoupled = new_decoupled
        self._step_in_ep += 1
        if self._step_in_ep >= self.episode_length:
            self._ep_cursor += 1
        return self._state.astype(np.float32).copy()


class ColdStartTheoristV4:
    """Unified Cycle 14 zero-oracle AI-Edison Theorist with BalancedCrucialInquiryV4 & CrossRegimeSlotPlannerV4."""

    def __init__(
        self,
        v09_backbone_ref: nn.Module,
        seed: int,
        *,
        use_counterexample_memory: bool = True,
        dselect_tail_refit: bool = False,
        active_inquiry: bool = True,
        statistical_gating: bool = True,
    ) -> None:
        self.seed = int(seed)
        self.rng = np.random.default_rng(int(seed) + 424242)
        torch.manual_seed(int(seed) + 424242)

        self.use_counterexample_memory = bool(use_counterexample_memory)
        self.dselect_tail_refit = bool(dselect_tail_refit)
        self.active_inquiry = bool(active_inquiry)
        self.statistical_gating = bool(statistical_gating)

        self.net = ColdStartTheoryNetV4(v09_backbone_ref)
        self.pre_snapshots = {
            "fixed_orthogonal_basis": module_state_snapshot(self.net.fixed_orthogonal_basis),
            "v09_sparse_backbone_ref": module_state_snapshot(self.net.v09_sparse_backbone_ref),
            "hypothesis_gate_weights": module_state_snapshot(self.net.hypothesis_gate_weights),
            "theory_law_parameters": module_state_snapshot(self.net.theory_law_parameters),
            "adaptive_lopo_base_weights": module_state_snapshot(self.net.adaptive_lopo_base_weights),
        }

        self.episodes: List[Dict[str, np.ndarray]] = []
        self.ep_slot_counts: List[np.ndarray] = []
        self.ep_triples: List[np.ndarray] = []
        self.ep_pred_mses: List[float] = []
        self.live_competing: Dict[int, List[Dict[str, Any]]] = {}
        self.regime_models: List[Dict[str, Any]] = []
        self.discovered_specs: Dict[int, Dict[str, Any]] = {}
        self.all_discovered_specs: Dict[int, List[Dict[str, Any]]] = {}
        self.discovered_slots: List[int] = []
        self.gate_events: List[Dict[str, Any]] = []
        self._logged_approved_slots: set[int] = set()
        self.falsified_memory = FalsifiedCounterexampleMemory()

        self.base_weights_np = np.zeros((5, BASIS_DIM, 6), dtype=np.float64)
        self.fourier_weights_np = np.zeros((5, FOURIER_DIM, 6), dtype=np.float64)
        self.seq_lin_w = np.zeros((30, 7, 6), dtype=np.float64)
        self.seq_lin_ready = np.zeros(30, dtype=bool)
        self.slot_hyp_np: Dict[int, List[Dict[str, Any]]] = {}
        self._seg_cache: Dict[Tuple[int, ...], Dict[str, Any]] = {}
        self.cur_seg_start: int = 0
        self._last_update_ep: int = -1
        self._online_shift_ep: int = -1
        self._cur_ep_counts = np.zeros(30, dtype=np.int64)
        self._cur_ep_triples = np.zeros((5, 5, 5), dtype=np.int64)
        self._ep_par_counts_base = np.zeros(30, dtype=np.int64)
        self._ep_par_triples_base = np.zeros((5, 5, 5), dtype=np.int64)
        self._prev2_a: int = -1
        self._cur_ep_id: int = -1
        self._live_competing_nf: Dict[int, List[Dict[str, Any]]] = {}
        self._has_live_competing: bool = False
        self._unc_bonus_30 = np.zeros(30, dtype=np.float64)

    def _refresh_inquiry_caches(self) -> None:
        nf_map: Dict[int, List[Dict[str, Any]]] = {}
        for k, live in self.live_competing.items():
            if len(live) < 2:
                continue
            live_nf = (
                [h for h in live if not self.falsified_memory.is_falsified(self.cur_seg_start, k, h)]
                if self.use_counterexample_memory
                else live
            )
            if len(live_nf) >= 2 and live_nf[0].get("r2", 0.0) >= 0.35 and (live_nf[0]["posterior"] * live_nf[1]["posterior"]) >= 0.015:
                nf_map[k] = live_nf
        self._live_competing_nf = nf_map
        self._has_live_competing = len(nf_map) > 0
        if self.use_counterexample_memory:
            for s_idx in range(30):
                self._unc_bonus_30[s_idx] = self.falsified_memory.slot_uncertainty_bonus(self.cur_seg_start, s_idx)
        else:
            self._unc_bonus_30.fill(0.0)

    def record_episode(self, x0: np.ndarray, actions: np.ndarray, outcomes: np.ndarray) -> None:
        x_seq = np.vstack((x0[None, :6], outcomes)).astype(np.float32)
        prev_acts = np.empty(len(actions), dtype=np.int64)
        prev_acts[0] = -1
        if len(actions) > 1:
            prev_acts[1:] = actions[:-1]
        ep_idx = len(self.episodes)
        x_in = x_seq[:-1].copy()
        y_out = x_seq[1:].copy()
        x_in_f64 = x_in.astype(np.float64)
        phi_c_ep = _cheb_features_np(x_in_f64)
        phi_f_ep = _fourier_features_np(x_in_f64)
        self.episodes.append(
            {
                "ep_idx": np.array([ep_idx], dtype=np.int64),
                "x": x_in,
                "y": y_out,
                "a": actions.astype(np.int64).copy(),
                "prev_a": prev_acts,
                "phi_c": phi_c_ep,
                "phi_f": phi_f_ep,
            }
        )
        cnts = np.zeros(30, dtype=np.int64)
        t_cnts = np.zeros((5, 5, 5), dtype=np.int64)
        for t in range(len(actions)):
            a = int(actions[t])
            cnts[a] += 1
            if prev_acts[t] >= 0:
                cnts[5 + 5 * int(prev_acts[t]) + a] += 1
                if t >= 2:
                    t_cnts[int(actions[t - 2]), int(prev_acts[t]), a] += 1
        self.ep_slot_counts.append(cnts)
        self.ep_triples.append(t_cnts)

        # Online blind prediction residual monitoring for CUSUM/shift detection
        if self.regime_models:
            pred = self._predict_batch_np(x_in_f64, actions, prev_acts, phi=phi_c_ep, phi_f=phi_f_ep)
            ep_mse = float(np.mean((pred - y_out.astype(np.float64)) ** 2))
            self.ep_pred_mses.append(ep_mse)
            if len(self.ep_pred_mses) >= 6 and self._online_shift_ep <= self.cur_seg_start:
                hist_seg = self.ep_pred_mses[self.cur_seg_start:-1]
                if len(hist_seg) >= 3:
                    base_med = float(np.median(hist_seg))
                    if ep_mse > max(0.025, 2.0 * base_med + 0.010):
                        self._online_shift_ep = ep_idx
                        self.live_competing = {}
                        self.slot_hyp_np = {}
                        self.seq_lin_ready.fill(False)
                        self._refresh_inquiry_caches()
        else:
            self.ep_pred_mses.append(0.0)

    def should_update_online(self, ep_idx: int) -> bool:
        """Strictly blind periodic + online residual-shift update trigger (identical across all arms)."""
        if ep_idx < 5:
            return False
        since_last = ep_idx - self._last_update_ep
        if self._last_update_ep < 0 and ep_idx >= 5:
            return True
        if self._online_shift_ep >= 0 and self._online_shift_ep > self._last_update_ep and (ep_idx - self._online_shift_ep) >= 2:
            return True
        seg_age = len(self.episodes) - self.cur_seg_start
        interval = 3 if seg_age <= 10 else (6 if seg_age <= 18 else min(42, max(20, seg_age // 2)))
        return since_last >= interval

    def _predict_batch_np(
        self,
        x_arr: np.ndarray,
        a_arr: np.ndarray,
        pa_arr: np.ndarray,
        phi: Optional[np.ndarray] = None,
        phi_f: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if phi is None:
            phi = _cheb_features_np(x_arr)
        if phi_f is None:
            phi_f = _fourier_features_np(x_arr)
        out = np.einsum("bf,bfd->bd", phi, self.base_weights_np[a_arr])
        out = out + np.einsum("bf,bfd->bd", phi_f, self.fourier_weights_np[a_arr])
        for a_val in range(5):
            if a_val in self.slot_hyp_np:
                ma = a_arr == a_val
                if ma.any():
                    for h in self.slot_hyp_np[a_val]:
                        out[ma, int(h["d"])] += self._eval_hyp_delta_np(x_arr[ma], h, include_b0=False)
        for s in range(5, 30):
            if s in self.slot_hyp_np:
                src, tgt = divmod(s - 5, 5)
                ms = (pa_arr == src) & (a_arr == tgt)
                if ms.any():
                    for h in self.slot_hyp_np[s]:
                        out[ms, int(h["d"])] += self._eval_hyp_delta_np(x_arr[ms], h, include_b0=False)
        return np.clip(out, -2.5, 2.5)

    def _recent_counts_parity(self, ep_idx: int, window: int = 24) -> np.ndarray:
        out = self._cur_ep_counts.copy()
        if not self.ep_slot_counts:
            return out
        shift_lo = self._online_shift_ep if self._online_shift_ep >= 0 else 0
        lo = max(self.cur_seg_start, shift_lo, len(self.ep_slot_counts) - window)
        par = int(ep_idx) % 2
        for e_i in range(lo, len(self.ep_slot_counts)):
            if e_i % 2 == par:
                out += self.ep_slot_counts[e_i]
        return out

    def _recent_triples_parity(self, ep_idx: int, window: int = 24) -> np.ndarray:
        out = self._cur_ep_triples.copy()
        if not self.ep_triples:
            return out
        shift_lo = self._online_shift_ep if self._online_shift_ep >= 0 else 0
        lo = max(self.cur_seg_start, shift_lo, len(self.ep_triples) - window)
        par = int(ep_idx) % 2
        for e_i in range(lo, len(self.ep_triples)):
            if e_i % 2 == par:
                out += self.ep_triples[e_i]
        return out

    def _eval_hyp_delta_np(self, x6: np.ndarray, h: Dict[str, Any], include_b0: bool = True) -> np.ndarray:
        fam = h["family"]
        b0 = float(h.get("b0", 0.0)) if include_b0 else 0.0
        if fam == "T0_linear":
            return b0 + h["c"] * x6[:, h["k"]]
        if fam == "T1_low_order_basis":
            u_k = x6[:, h["k"]] / BASIS_SCALE
            return b0 + h["c1"] * u_k + h["c2"] * (2.0 * u_k * u_k - 1.0)
        if fam == "T2_bilinear":
            return b0 + h["c"] * (x6[:, h["i"]] * x6[:, h["j"]])
        return b0 + h["c"] * np.maximum(h["s_dir"] * x6[:, h["k"]] - h["th"], 0.0)

    def _divergence_batch(self, x_arr: np.ndarray, a_vec: np.ndarray, pa_vec: np.ndarray) -> np.ndarray:
        n = len(x_arr)
        divs = np.zeros(n, dtype=np.float64)
        nf_map = self._live_competing_nf
        if not nf_map:
            return divs
        for key, live in nf_map.items():
            if key < 5:
                idxs = np.flatnonzero(a_vec == key)
            else:
                src, tgt = divmod(key - 5, 5)
                idxs = np.flatnonzero((pa_vec == src) & (a_vec == tgt))
            if len(idxs) == 0:
                continue
            xs = x_arr[idxs]
            m_len = len(live)
            preds = [self._eval_hyp_delta_np(xs, h) for h in live]
            acc = np.zeros(len(idxs), dtype=np.float64)
            for m1 in range(m_len):
                for m2 in range(m1 + 1, m_len):
                    w12 = live[m1]["posterior"] * live[m2]["posterior"]
                    if live[m1]["d"] == live[m2]["d"]:
                        diff2 = (preds[m1] - preds[m2]) ** 2
                    else:
                        diff2 = preds[m1] ** 2 + preds[m2] ** 2
                    acc += w12 * diff2
            divs[idxs] += np.minimum(acc, 0.50)
        return divs

    def _uncertainty_bonus_batch(self, a_vec: np.ndarray, pa_vec: np.ndarray) -> np.ndarray:
        if not self.use_counterexample_memory:
            return np.zeros(len(a_vec), dtype=np.float64)
        b = self._unc_bonus_30[a_vec].copy()
        m_pa = pa_vec >= 0
        if m_pa.any():
            b[m_pa] += self._unc_bonus_30[5 + 5 * pa_vec[m_pa] + a_vec[m_pa]]
        return np.minimum(0.30, b)

    def _predict_all_5_actions_from_state(self, x1_row: np.ndarray, prev_a: int) -> np.ndarray:
        phi = _cheb_features_np(x1_row[None, :])[0]
        phi_f = _fourier_features_np(x1_row[None, :])[0]
        out = np.einsum("f,afd->ad", phi, self.base_weights_np) + np.einsum("f,afd->ad", phi_f, self.fourier_weights_np)
        for a_val in range(5):
            for h in self.slot_hyp_np.get(a_val, []):
                out[a_val, int(h["d"])] += float(self._eval_hyp_delta_np(x1_row[None, :], h, include_b0=False)[0])
            if prev_a >= 0:
                s = 5 + 5 * prev_a + a_val
                if self.seq_lin_ready[s]:
                    out[a_val] = self.seq_lin_w[s, 0] + x1_row @ self.seq_lin_w[s, 1:]
                for h in self.slot_hyp_np.get(s, []):
                    out[a_val, int(h["d"])] += float(self._eval_hyp_delta_np(x1_row[None, :], h, include_b0=False)[0])
        return np.clip(out, -1.6, 1.6)

    def _predict_25_step2(self, x1_mat: np.ndarray) -> np.ndarray:
        phi1 = _cheb_features_np(x1_mat)
        phi1_f = _fourier_features_np(x1_mat)
        a0_2 = np.repeat(np.arange(5, dtype=np.int64), 5)
        a1_2 = np.tile(np.arange(5, dtype=np.int64), 5)
        out = np.einsum("bf,bfd->bd", phi1[a0_2], self.base_weights_np[a1_2]) + np.einsum("bf,bfd->bd", phi1_f[a0_2], self.fourier_weights_np[a1_2])
        for a1 in range(5):
            if a1 in self.slot_hyp_np:
                m1 = a1_2 == a1
                xm = x1_mat[a0_2[m1]]
                for h in self.slot_hyp_np[a1]:
                    out[m1, int(h["d"])] += self._eval_hyp_delta_np(xm, h, include_b0=False)
        for s in range(5, 30):
            if self.seq_lin_ready[s] or s in self.slot_hyp_np:
                src, tgt = divmod(s - 5, 5)
                ms = (a0_2 == src) & (a1_2 == tgt)
                xm = x1_mat[a0_2[ms]]
                if self.seq_lin_ready[s]:
                    out[ms] = self.seq_lin_w[s, 0][None, :] + xm @ self.seq_lin_w[s, 1:]
                for h in self.slot_hyp_np.get(s, []):
                    out[ms, int(h["d"])] += self._eval_hyp_delta_np(xm, h, include_b0=False)
        return np.clip(out, -1.6, 1.6)

    def select_action(self, history: np.ndarray, ep_idx: int, step_t: int) -> int:
        """BalancedCrucialInquiryV4: parity-aligned balanced-pair (prev_a, a) quota + visit/triple-saturated 1-to-3 step crucial divergence."""
        if not self.active_inquiry:
            return int(self.rng.integers(5))

        if step_t == 0 or ep_idx != self._cur_ep_id:
            self._cur_ep_counts.fill(0)
            self._cur_ep_triples.fill(0)
            self._prev2_a = -1
            self._cur_ep_id = int(ep_idx)
            self._ep_par_counts_base = self._recent_counts_parity(ep_idx, 24)
            self._ep_par_triples_base = self._recent_triples_parity(ep_idx, 24)

        rc = self._ep_par_counts_base + self._cur_ep_counts
        prev_a0 = int(np.argmax(history[18:23])) if np.sum(history[18:23]) > 0 else -1
        pair_counts = rc[5:].reshape(5, 5)
        tot_seq = int(np.sum(pair_counts))
        mean_pair = float(tot_seq) / 25.0
        quota_target = max(1, int(0.85 * mean_pair) + 1)
        act_counts = (rc[:5] + pair_counts.sum(axis=0)).astype(np.float64)

        def _commit_act(chosen: int) -> int:
            self._cur_ep_counts[chosen] += 1
            if prev_a0 >= 0:
                self._cur_ep_counts[5 + 5 * prev_a0 + chosen] += 1
                if self._prev2_a >= 0:
                    self._cur_ep_triples[self._prev2_a, prev_a0, chosen] += 1
            self._prev2_a = prev_a0
            return int(chosen)

        def _balanced_pair_choice(extra_bonus: Optional[np.ndarray] = None) -> int:
            if self.rng.random() < 0.12:
                return _commit_act(int(self.rng.integers(5)))
            act_need = np.maximum(0.0, float(np.mean(act_counts)) - act_counts)
            if prev_a0 < 0:
                row_deficits = np.maximum(0.0, float(quota_target) - np.min(pair_counts, axis=1))
                scores = 2.0 * row_deficits + 0.6 * act_need + 1.0 / (rc[:5].astype(np.float64) + 1.0)
                if extra_bonus is not None:
                    scores = scores + extra_bonus
                w = np.exp(np.clip(scores - np.max(scores), -10.0, 5.0))
                return _commit_act(int(self.rng.choice(5, p=w / np.sum(w))))
            local_cnts = pair_counts[prev_a0].astype(np.float64)
            under_local = np.flatnonzero(local_cnts < quota_target)
            if len(under_local) > 0:
                deficits = (quota_target - local_cnts[under_local]) + 0.4 * act_need[under_local]
                if extra_bonus is not None:
                    deficits = deficits + 0.5 * extra_bonus[under_local]
                w = np.maximum(deficits, 0.1) ** 2
                return _commit_act(int(self.rng.choice(under_local, p=w / np.sum(w))))
            next_row_need = np.maximum(0.0, float(quota_target) - np.min(pair_counts, axis=1))
            col_need = np.maximum(0.0, float(quota_target) + 1.0 - local_cnts)
            scores = 1.6 * next_row_need + 0.8 * col_need + 0.8 * act_need
            if extra_bonus is not None:
                scores = scores + extra_bonus
            w = np.exp(np.clip(scores - np.max(scores), -10.0, 5.0))
            return _commit_act(int(self.rng.choice(5, p=w / np.sum(w))))

        seg_lo = max(self.cur_seg_start, self._online_shift_ep if self._online_shift_ep > self.cur_seg_start else self.cur_seg_start)
        # Before regime models exist or on initial episodes of segment: balanced pair coverage
        if not self.regime_models or (len(self.episodes) - seg_lo) < 4:
            return _balanced_pair_choice()

        # Fast check whether any unfalsified competing hypotheses remain meaningfully live
        if not self._has_live_competing:
            return _balanced_pair_choice()

        # Enforce balanced minimum visitation across all (prev_a, a) pairs in the active parity window
        # before allocating remaining budget to 1-to-3 step crucial divergence.
        pair_floor = 1 if tot_seq < 60 else min(3, int(0.40 * mean_pair))
        if prev_a0 >= 0 and pair_floor > 0 and (pair_counts[prev_a0] < pair_floor).any():
            return _balanced_pair_choice()
        mean_act = float(np.mean(act_counts))
        if prev_a0 >= 0 and mean_act >= 4.0 and float(np.min(act_counts)) < max(2.0, 0.72 * mean_act):
            return _balanced_pair_choice()

        # Compute vectorized 1-to-3 step crucial predictive divergence with strict edge, triple & repeat saturation
        min_p = float(np.min(pair_counts))
        edge_sat = 1.0 / (1.0 + np.maximum(0.0, pair_counts.astype(np.float64) - min_p) ** 2.0)
        tri_cnt = self._ep_par_triples_base + self._cur_ep_triples
        tri_sat = 1.0 / (1.0 + 4.0 * (tri_cnt.astype(np.float64) ** 2))
        ep_act_cap = np.where(self._cur_ep_counts[:5] >= 5, 0.0, np.where(self._cur_ep_counts[:5] >= 4, 0.25, 1.0))

        x0_vec = history[:6].astype(np.float64)
        x0 = x0_vec[None, :]
        a5 = np.arange(5, dtype=np.int64)
        pa5 = np.full(5, prev_a0, dtype=np.int64)
        sat1 = (edge_sat[prev_a0].copy() if prev_a0 >= 0 else np.ones(5, dtype=np.float64)) * ep_act_cap
        if prev_a0 >= 0 and prev_a0 == self._prev2_a:
            sat1[prev_a0] = 0.0
        if self._prev2_a >= 0 and prev_a0 >= 0:
            sat1 *= tri_sat[self._prev2_a, prev_a0]
        div1_raw = self._divergence_batch(np.repeat(x0, 5, axis=0), a5, pa5) + 0.20 * self._uncertainty_bonus_batch(a5, pa5)
        div1 = div1_raw * sat1

        if float(np.max(div1)) >= 0.06:
            return _commit_act(int(np.argmax(div1 + np.where(sat1 > 0.0, self.rng.uniform(0.0, 0.005, size=5), -1e6))))

        x1 = self._predict_all_5_actions_from_state(x0_vec, prev_a0)
        a0_2 = np.repeat(a5, 5)
        a1_2 = np.tile(a5, 5)
        sat2 = edge_sat[a0_2, a1_2] * np.where(a0_2 == a1_2, 0.45, 1.0) * ep_act_cap[a1_2]
        seq_curiosity2 = 0.070 * (pair_counts[a0_2, a1_2] == 0).astype(np.float64)
        div2 = (
            (self._divergence_batch(np.repeat(x1, 5, axis=0), a1_2, a0_2) + 0.20 * self._uncertainty_bonus_batch(a1_2, a0_2) + seq_curiosity2)
            * sat2
        ).reshape(5, 5)
        crucial2 = sat1 * (div1_raw + 0.85 * np.max(div2, axis=1))
        if float(np.max(crucial2)) >= 0.06 and float(np.max(sat1)) > 0.0:
            return _commit_act(int(np.argmax(crucial2 + np.where(sat1 > 0.0, self.rng.uniform(0.0, 0.005, size=5), -1e6))))

        x2 = self._predict_25_step2(x1)
        a2_3 = np.tile(a5, 25)
        pa2_3 = np.repeat(a1_2, 5)
        sat3 = edge_sat[pa2_3, a2_3] * tri_sat.ravel() * ep_act_cap[a2_3]
        div3 = (
            (self._divergence_batch(np.repeat(x2, 5, axis=0), a2_3, pa2_3) + 0.20 * self._uncertainty_bonus_batch(a2_3, pa2_3))
            * sat3
        ).reshape(5, 5, 5)
        val2 = div2 + 0.85 * np.max(div3, axis=2)
        crucial_val = sat1 * (div1_raw + 0.85 * np.max(val2, axis=1))
        best_3step_div = float(np.max(crucial_val))

        # Priority 1: Complete an unsaturated crucial discrimination sequence (1-3 steps)
        if best_3step_div >= 0.055 and float(np.max(sat1)) > 0.0:
            return _commit_act(int(np.argmax(crucial_val + np.where(sat1 > 0.0, self.rng.uniform(0.0, 0.005, size=5), -1e6))))

        # Priority 2 & 3: Balanced-Pair (prev_a, a) Quota weighted with mild crucial divergence
        return _balanced_pair_choice(extra_bonus=1.5 * crucial_val)

    def _fit_action_loao_baseline(
        self,
        phi_c: np.ndarray,
        phi_f: np.ndarray,
        y_seg: np.ndarray,
        a_seg: np.ndarray,
        excluded_seq_mask: np.ndarray,
        act_target: int,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        m_other = (a_seg != act_target) & (~excluded_seq_mask)
        if int(m_other.sum()) < 15:
            return None
        phi_co = phi_c[m_other]
        phi_fo = phi_f[m_other]
        yo = y_seg[m_other]
        ao = a_seg[m_other]
        oths = [a for a in range(5) if a != act_target]
        oh = np.zeros((len(yo), len(oths)), dtype=np.float64)
        for idx_a, a_val in enumerate(oths):
            oh[ao == a_val, idx_a] = 1.0
        cols_lin = np.arange(1, 7, dtype=np.int64)
        phi_lin_oh = np.hstack((oh, phi_co[:, cols_lin]))
        reg_lin_oh = np.concatenate((np.full(len(oths), 0.01, dtype=np.float64), REG_CHEB[cols_lin] * 1.5))
        sel_f = _select_oscillatory_fourier_axes(phi_lin_oh, phi_fo, yo, ao, reg_lin_oh)
        if len(sel_f) > 0:
            phi_j1 = np.hstack((phi_lin_oh, phi_fo[:, sel_f]))
            reg_j1 = np.concatenate((reg_lin_oh, REG_FOURIER[sel_f] * 0.18))
        else:
            phi_j1 = phi_lin_oh
            reg_j1 = reg_lin_oh
        w_j1 = _fit_huber_ridge(phi_j1, yo, reg_j1, iters=2)
        b_oh = w_j1[:len(oths)]
        yo_clean = yo - oh @ b_oh
        w_cc, w_fc = _fit_adaptive_cheb_fourier_ridge(
            phi_co, phi_fo, yo_clean, ao, REG_CHEB * 1.5, REG_FOURIER * 0.25, iters=2,
        )
        res_o = yo_clean - (phi_co @ w_cc + phi_fo @ w_fc)
        act_offs = np.zeros((5, 6), dtype=np.float64)
        for idx_a, a_val in enumerate(oths):
            ma = ao == a_val
            if ma.any():
                med_a = np.median(res_o[ma], axis=0)
                act_offs[a_val] = b_oh[idx_a] + med_a
                yo_clean[ma] -= med_a
        w_cc, w_fc = _fit_adaptive_cheb_fourier_ridge(
            phi_co, phi_fo, yo_clean, ao, REG_CHEB * 1.5, REG_FOURIER * 0.25, iters=2,
        )
        w_cc[0, :] = 0.0
        return w_cc, w_fc, act_offs

    def _dselect_tail_weights(
        self,
        slot_id: int,
        d_target: int,
        failed_cand: Dict[str, Any],
        x_sub: np.ndarray,
        r_sub_d: np.ndarray,
        noise_sd_d: float,
        seg_key: int,
    ) -> np.ndarray:
        """Genuine D_select counterexample-slice tail-residual upweighting (active ONLY when dselect_tail_refit=True)."""
        pred_fail = _eval_cand_params_pred(failed_cand, x_sub, include_b0=("b0" in failed_cand and slot_id < 5))
        res_fail = np.abs(r_sub_d - pred_fail)
        thr = max(0.08, 2.5 * float(noise_sd_d))
        tail_mask = res_fail >= thr
        if not tail_mask.any() and len(res_fail) >= 4:
            q_thr = float(np.quantile(res_fail, 0.72))
            tail_mask = res_fail >= q_thr
        ce_items = self.falsified_memory.counterexample_states_for_slot_dim(seg_key, slot_id, d_target)
        if ce_items and len(x_sub) > 0:
            ce_x = np.stack([item["x"] for item in ce_items], axis=0)
            dists = np.min(np.linalg.norm(x_sub[:, None, :] - ce_x[None, :, :], axis=2), axis=1)
            near_ce = dists <= float(np.quantile(dists, 0.30))
            tail_mask |= near_ce
        wt = np.ones(len(x_sub), dtype=np.float64)
        wt[tail_mask] = 3.5
        return wt

    def _fit_segment_theories(self, ep_indices: Sequence[int], *, allow_kadane: bool = True, max_kad_dims: int = 2, finalize: bool = False) -> Dict[str, Any]:
        eps = [self.episodes[i] for i in ep_indices]
        seg_key = int(min(ep_indices))
        x_seg = np.concatenate([e["x"] for e in eps], axis=0).astype(np.float64)
        y_seg = np.concatenate([e["y"] for e in eps], axis=0).astype(np.float64)
        a_seg = np.concatenate([e["a"] for e in eps], axis=0)
        pa_seg = np.concatenate([e["prev_a"] for e in eps], axis=0)
        ep_seg = np.concatenate([np.full(len(e["a"]), int(e["ep_idx"][0]), dtype=np.int64) for e in eps])

        inv_cand = discover_linear_invariant_svd(x_seg, y_seg)
        phi_c_seg = np.vstack([e["phi_c"] for e in eps]) if "phi_c" in eps[0] else _cheb_features_np(x_seg)
        phi_f_seg = np.vstack([e["phi_f"] for e in eps]) if "phi_f" in eps[0] else _fourier_features_np(x_seg)

        sorted_eps = sorted(int(e) for e in ep_indices)
        # If statistical_gating is active and segment has <6 episodes (cannot split 50/50 cleanly),
        # only fit base + live_competing hypotheses for active inquiry without approving or archiving falsifications.
        if self.statistical_gating and len(sorted_eps) < 6:
            base_w = np.zeros((5, BASIS_DIM, 6), dtype=np.float64)
            four_w = np.zeros((5, FOURIER_DIM, 6), dtype=np.float64)
            for a in range(5):
                ma = a_seg == a
                if int(ma.sum()) >= 14:
                    base_w[a], four_w[a] = _fit_adaptive_cheb_fourier_ridge(
                        phi_c_seg[ma], phi_f_seg[ma], y_seg[ma], pa_seg[ma], REG_CHEB, REG_FOURIER, iters=2,
                    )
                elif int(ma.sum()) >= 2:
                    base_w[a] = _fit_huber_ridge(phi_c_seg[ma], y_seg[ma], REG_CHEB * 8.0, iters=1)
            base_pred = np.zeros_like(y_seg)
            for a in range(5):
                ma = a_seg == a
                if ma.any():
                    base_pred[ma] = phi_c_seg[ma] @ base_w[a] + phi_f_seg[ma] @ four_w[a]
            noise_sd6 = estimate_robust_trimmed_iqr_sigma(y_seg - base_pred, floor=0.012)
            live_map_early: Dict[int, List[Dict[str, Any]]] = {}
            excl_seq_e = np.zeros(len(x_seg), dtype=bool)
            for a in range(5):
                ma = a_seg == a
                if int(ma.sum()) >= 8:
                    loao_fit = self._fit_action_loao_baseline(phi_c_seg, phi_f_seg, y_seg, a_seg, excl_seq_e, a)
                    if loao_fit is not None:
                        w_lc, w_lf, _ = loao_fit
                        rs = y_seg[ma] - (phi_c_seg[ma] @ w_lc + phi_f_seg[ma] @ w_lf)
                        sr_e = search_slot_candidates_select(
                            x_seg[ma], rs, ep_seg[ma], noise_sd6,
                            ungated=False, include_bias=True, allow_self_k=False,
                        )
                        if sr_e["best_live"]:
                            live_map_early[a] = sr_e["best_live"]
            if len(sorted_eps) >= 3:
                for s in range(5, 30):
                    src, tgt = divmod(s - 5, 5)
                    ms = (pa_seg == src) & (a_seg == tgt)
                    if int(ms.sum()) >= 3:
                        rs_s = y_seg[ms] - base_pred[ms]
                        sr_s = search_slot_candidates_select(
                            x_seg[ms], rs_s, ep_seg[ms], noise_sd6,
                            ungated=False, include_bias=False, allow_self_k=False, min_rows_req=3,
                        )
                        if sr_s["best_live"] and len(sr_s["best_live"]) >= 2:
                            live_map_early[s] = sr_s["best_live"]
            return {
                "seg_key": seg_key,
                "ep_indices": list(ep_indices),
                "base_w": base_w,
                "four_w": four_w,
                "invariant": inv_cand,
                "approved_slots": {},
                "live_map": live_map_early,
                "noise_sd6": noise_sd6,
                "shared_base": False,
            }

        if self.statistical_gating and len(sorted_eps) >= 6:
            sel_eps = sorted_eps[0::2]
            conf_eps = sorted_eps[1::2]
            sel_mask = np.isin(ep_seg, sel_eps)
            conf_mask = np.isin(ep_seg, conf_eps)
        else:
            sel_eps = sorted_eps
            conf_eps = sorted_eps
            sel_mask = np.ones(len(x_seg), dtype=bool)
            conf_mask = np.ones(len(x_seg), dtype=bool)

        x_sel, y_sel, a_sel, pa_sel, ep_sel = (
            x_seg[sel_mask], y_seg[sel_mask], a_seg[sel_mask], pa_seg[sel_mask], ep_seg[sel_mask]
        )
        phi_c_sel, phi_f_sel = phi_c_seg[sel_mask], phi_f_seg[sel_mask]
        x_conf, y_conf, a_conf, pa_conf, ep_conf = (
            x_seg[conf_mask], y_seg[conf_mask], a_seg[conf_mask], pa_seg[conf_mask], ep_seg[conf_mask]
        )
        phi_c_conf, phi_f_conf = phi_c_seg[conf_mask], phi_f_seg[conf_mask]

        base_w_sel = np.zeros((5, BASIS_DIM, 6), dtype=np.float64)
        four_w_sel = np.zeros((5, FOURIER_DIM, 6), dtype=np.float64)
        for a in range(5):
            ma = a_sel == a
            if int(ma.sum()) >= 14:
                base_w_sel[a], four_w_sel[a] = _fit_adaptive_cheb_fourier_ridge(
                    phi_c_sel[ma], phi_f_sel[ma], y_sel[ma], pa_sel[ma], REG_CHEB, REG_FOURIER, iters=2,
                )
            elif int(ma.sum()) >= 2:
                base_w_sel[a, :7] = _fit_huber_ridge(phi_c_sel[ma][:, :7], y_sel[ma], REG_CHEB[:7] * 3.0, iters=2)
        base_pred_sel = np.zeros_like(y_sel)
        base_pred_conf = np.zeros_like(y_conf)
        for a in range(5):
            ma_s = a_sel == a
            if ma_s.any():
                base_pred_sel[ma_s] = phi_c_sel[ma_s] @ base_w_sel[a] + phi_f_sel[ma_s] @ four_w_sel[a]
            ma_c = a_conf == a
            if ma_c.any():
                base_pred_conf[ma_c] = phi_c_conf[ma_c] @ base_w_sel[a] + phi_f_conf[ma_c] @ four_w_sel[a]

        noise_sd6_sel = estimate_robust_trimmed_iqr_sigma(y_sel - base_pred_sel, floor=0.012)
        w_four_shared = np.zeros((FOURIER_DIM, 6), dtype=np.float64)
        if len(y_sel) >= 40:
            oh_sel = np.zeros((len(y_sel), 5), dtype=np.float64)
            oh_sel[np.arange(len(y_sel)), a_sel] = 1.0
            phi_lin_s = np.hstack((oh_sel, phi_c_sel[:, 1:7]))
            reg_lin_s = np.concatenate((np.full(5, 0.01), REG_CHEB[1:7]))
            sh_cols = _select_oscillatory_fourier_axes(phi_lin_s, phi_f_sel, y_sel, a_sel, reg_lin_s)
            if len(sh_cols) > 0:
                phi_sh_j = np.hstack((phi_lin_s, phi_f_sel[:, sh_cols]))
                reg_sh_j = np.concatenate((reg_lin_s, REG_FOURIER[sh_cols] * 0.64))
                w_sh_j = _fit_huber_ridge(phi_sh_j, y_sel, reg_sh_j, iters=2)
                w_four_shared[sh_cols] = w_sh_j[11:]
                res_sh = y_sel - phi_sh_j @ w_sh_j
                noise_sd6_sel = np.minimum(noise_sd6_sel, estimate_robust_trimmed_iqr_sigma(res_sh, floor=0.012))
        rng_B_use = 100 if finalize else 12

        def _blocked_for_slot(slot_id: int, extra_sk: Sequence[int] = ()) -> Optional[Dict[int, set[Tuple[Any, ...]]]]:
            if not self.use_counterexample_memory:
                return None
            return self.falsified_memory.blocked_sigs_by_dim(seg_key, slot_id, extra_seg_keys=extra_sk)

        surviving_records: List[Dict[str, Any]] = []
        live_map: Dict[int, List[Dict[str, Any]]] = {}
        tested_slot_dims = 0
        tested_slots = 0
        num_dconfirm_tested = 0

        excl_seq_sel = np.zeros(len(x_sel), dtype=bool)
        action_winners_sel: Dict[Tuple[int, int], Dict[str, Any]] = {}
        if inv_cand is None:
            y_sel_act = y_sel.copy()
            y_conf_act = y_conf.copy()
            act_done: set[Tuple[int, int]] = set()
            dirty_acts: set[int] = set(range(5))
            for _apass in range(2):
                if not dirty_acts:
                    break
                act_ok_by_a: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
                act_fail_by_a: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
                for a in sorted(dirty_acts):
                    ma_s = a_sel == a
                    ma_c = a_conf == a
                    if int(ma_s.sum()) < (5 if not self.statistical_gating else 8) or int(ma_c.sum()) < 4:
                        continue
                    tested_slots += 1
                    loao_fit = self._fit_action_loao_baseline(phi_c_sel, phi_f_sel, y_sel_act, a_sel, excl_seq_sel, a)
                    if loao_fit is None:
                        continue
                    w_loao_c, w_loao_f, act_offs = loao_fit
                    rs_sel = y_sel_act[ma_s] - (phi_c_sel[ma_s] @ w_loao_c + phi_f_sel[ma_s] @ w_loao_f)
                    rs_conf = y_conf_act[ma_c] - (phi_c_conf[ma_c] @ w_loao_c + phi_f_conf[ma_c] @ w_loao_f)
                    rs_other_c = y_conf_act[~ma_c] - (phi_c_conf[~ma_c] @ w_loao_c + phi_f_conf[~ma_c] @ w_loao_f + act_offs[a_conf[~ma_c]])

                    blk_a = _blocked_for_slot(a)
                    sr = search_slot_candidates_select(
                        x_sel[ma_s], rs_sel, ep_sel[ma_s], noise_sd6_sel,
                        ungated=not self.statistical_gating, include_bias=True, allow_self_k=False,
                        falsified_sigs_by_d=blk_a, sample_weights=None,
                    )
                    tested_slot_dims += int(sr["tested_dims"])
                    if sr["best_live"] and a not in live_map:
                        live_map[a] = sr["best_live"]
                    for d, d_rec in sr["by_dim"].items():
                        if (a, d) in act_done:
                            continue
                        win = d_rec["winner"]
                        if not self.statistical_gating:
                            ok_a = {
                                "a": a, "d": d, "winner": win, "live": d_rec["live"],
                                "p_t": 0.001, "p_perm": 0.001, "p_eff": 0.001, "passes_local": True,
                                "delta_bic": d_rec["delta_bic_select"], "r2": d_rec["r2_select"],
                                "ep_set": set(sorted_eps), "include_bias": True,
                            }
                            if _apass == 0:
                                act_ok_by_a[a].append(ok_a)
                            else:
                                surviving_records.append({k: v for k, v in ok_a.items() if k != "a"} | {"slot": a})
                                action_winners_sel[(a, d)] = win
                                act_done.add((a, d))
                            continue
                        xa_s = x_sel[ma_s]
                        ya_s = y_sel_act[ma_s]
                        des_self = np.column_stack((np.ones(len(xa_s)), xa_s[:, d]))
                        c_self = np.linalg.lstsq(des_self, ya_s[:, d], rcond=None)[0]
                        rs_self = ya_s[:, d] - des_self @ c_self
                        var_self = float(np.mean(rs_self * rs_self))
                        if var_self < max(0.0020, 2.0 * (noise_sd6_sel[d] ** 2)):
                            continue
                        ev = confirm_candidate_clustered_contrastive(
                            win,
                            x_conf[ma_c],
                            rs_conf[:, d],
                            ep_conf[ma_c],
                            x_conf[~ma_c],
                            rs_other_c[:, d],
                            float(noise_sd6_sel[d]),
                            include_bias=True,
                            use_counterexample_invariance=self.use_counterexample_memory,
                            seed=self.seed,
                            slot=a,
                            rng_B=rng_B_use,
                            pa_c=pa_conf[ma_c],
                            pa_other=a_conf[~ma_c],
                        )
                        if ev.get("reason") not in ("too_few_rows", "low_signal_variance", "low_axis_spread", "zero_signal", "too_few_episodes", "insufficient_hinge_support"):
                            num_dconfirm_tested += 1
                        if ev["passes_local"]:
                            ok_a = {
                                "a": a, "d": d, "winner": win, "live": d_rec["live"],
                                "p_t": ev["p_t"], "p_perm": ev["p_perm"],
                                "p_eff": ev.get("p_eff", max(ev["p_t"], ev["p_perm"])),
                                "passes_local": True,
                                "delta_bic": d_rec["delta_bic_select"], "r2": ev["r2_confirm"],
                                "ep_set": set(sorted_eps), "include_bias": True,
                            }
                            if _apass == 0:
                                act_ok_by_a[a].append(ok_a)
                            else:
                                if self.use_counterexample_memory and self.falsified_memory.has_falsified_for_slot_dim(seg_key, a, d):
                                    self.falsified_memory.revisions_count += 1
                                surviving_records.append({k: v for k, v in ok_a.items() if k != "a"} | {"slot": a})
                                action_winners_sel[(a, d)] = win
                                act_done.add((a, d))
                        elif self.use_counterexample_memory and ev.get("sufficient_support", False) and finalize:
                            if _apass == 0:
                                act_fail_by_a[a].append({
                                    "a": a, "d": d, "win": win, "d_rec": d_rec, "reason": ev["reason"],
                                    "ma_s": ma_s, "ma_c": ma_c, "rs_sel": rs_sel, "rs_conf": rs_conf, "rs_other_c": rs_other_c,
                                })
                            else:
                                self.falsified_memory.archive_falsification(
                                    seg_key=seg_key, slot=a, d=d, cand=win, reason=ev["reason"],
                                    x_rows=x_conf[ma_c], r_rows=rs_conf[:, d], ep_rows=ep_conf[ma_c],
                                    noise_sd_d=float(noise_sd6_sel[d]),
                                )
                                if self.dselect_tail_refit:
                                    tail_wt = self._dselect_tail_weights(
                                        a, d, win, x_sel[ma_s], rs_sel[:, d], float(noise_sd6_sel[d]), seg_key
                                    )
                                    blk_rev = _blocked_for_slot(a)
                                    sr_rev = search_slot_candidates_select(
                                        x_sel[ma_s], rs_sel, ep_sel[ma_s], noise_sd6_sel,
                                        ungated=False, include_bias=True, allow_self_k=False,
                                        target_dims=(d,), falsified_sigs_by_d=blk_rev, sample_weights=tail_wt,
                                    )
                                    if d in sr_rev["by_dim"]:
                                        win_rev = sr_rev["by_dim"][d]["winner"]
                                        ev_rev = confirm_candidate_clustered_contrastive(
                                            win_rev, x_conf[ma_c], rs_conf[:, d], ep_conf[ma_c],
                                            x_conf[~ma_c], rs_other_c[:, d], float(noise_sd6_sel[d]),
                                            include_bias=True,
                                            use_counterexample_invariance=self.use_counterexample_memory,
                                            seed=self.seed, slot=a, rng_B=rng_B_use,
                                            pa_c=pa_conf[ma_c], pa_other=a_conf[~ma_c],
                                        )
                                        if ev_rev["passes_local"]:
                                            self.falsified_memory.revisions_count += 1
                                            surviving_records.append({
                                                "slot": a, "d": d, "winner": win_rev, "live": sr_rev["by_dim"][d]["live"],
                                                "p_t": ev_rev["p_t"], "p_perm": ev_rev["p_perm"],
                                                "p_eff": ev_rev.get("p_eff", max(ev_rev["p_t"], ev_rev["p_perm"])),
                                                "passes_local": True,
                                                "delta_bic": sr_rev["by_dim"][d]["delta_bic_select"], "r2": ev_rev["r2_confirm"],
                                                "ep_set": set(sorted_eps), "include_bias": True,
                                            })
                                            action_winners_sel[(a, d)] = win_rev
                                            act_done.add((a, d))
                                            live_map[a] = sr_rev["by_dim"][d]["live"]
                                        elif ev_rev.get("sufficient_support", False):
                                            self.falsified_memory.archive_falsification(
                                                seg_key=seg_key, slot=a, d=d, cand=win_rev, reason=ev_rev["reason"],
                                                x_rows=x_conf[ma_c], r_rows=rs_conf[:, d], ep_rows=ep_conf[ma_c],
                                                noise_sd_d=float(noise_sd6_sel[d]),
                                            )
                if _apass == 0:
                    dom_acts = [
                        ok_a
                        for a_k in range(5)
                        for ok_a in act_ok_by_a.get(a_k, [])
                        if ok_a["r2"] >= 0.85
                    ]
                    if dom_acts:
                        dom_a_set = set()
                        for ok_a in dom_acts:
                            a_i, d_i, win_i = ok_a["a"], ok_a["d"], ok_a["winner"]
                            if self.statistical_gating and self.use_counterexample_memory and self.falsified_memory.has_falsified_for_slot_dim(seg_key, a_i, d_i):
                                self.falsified_memory.revisions_count += 1
                            surviving_records.append({k: v for k, v in ok_a.items() if k != "a"} | {"slot": a_i})
                            action_winners_sel[(a_i, d_i)] = win_i
                            act_done.add((a_i, d_i))
                            ma_s_i = a_sel == a_i
                            ma_c_i = a_conf == a_i
                            y_sel_act[ma_s_i, d_i] -= _eval_cand_params_pred(win_i, x_sel[ma_s_i], include_b0=False)
                            y_conf_act[ma_c_i, d_i] -= _eval_cand_params_pred(win_i, x_conf[ma_c_i], include_b0=False)
                            dom_a_set.add(a_i)
                        dirty_acts = set(range(5))
                    else:
                        for a_k in range(5):
                            for ok_a in act_ok_by_a.get(a_k, []):
                                a_i, d_i, win_i = ok_a["a"], ok_a["d"], ok_a["winner"]
                                if self.statistical_gating and self.use_counterexample_memory and self.falsified_memory.has_falsified_for_slot_dim(seg_key, a_i, d_i):
                                    self.falsified_memory.revisions_count += 1
                                surviving_records.append({k: v for k, v in ok_a.items() if k != "a"} | {"slot": a_i})
                                action_winners_sel[(a_i, d_i)] = win_i
                                act_done.add((a_i, d_i))
                            for fa in act_fail_by_a.get(a_k, []):
                                a_i, d_i, win_i = fa["a"], fa["d"], fa["win"]
                                self.falsified_memory.archive_falsification(
                                    seg_key=seg_key, slot=a_i, d=d_i, cand=win_i, reason=fa["reason"],
                                    x_rows=x_conf[fa["ma_c"]], r_rows=fa["rs_conf"][:, d_i], ep_rows=ep_conf[fa["ma_c"]],
                                    noise_sd_d=float(noise_sd6_sel[d_i]),
                                )
                                if self.dselect_tail_refit:
                                    tail_wt = self._dselect_tail_weights(
                                        a_i, d_i, win_i, x_sel[fa["ma_s"]], fa["rs_sel"][:, d_i], float(noise_sd6_sel[d_i]), seg_key
                                    )
                                    blk_rev = _blocked_for_slot(a_i)
                                    sr_rev = search_slot_candidates_select(
                                        x_sel[fa["ma_s"]], fa["rs_sel"], ep_sel[fa["ma_s"]], noise_sd6_sel,
                                        ungated=False, include_bias=True, allow_self_k=False,
                                        target_dims=(d_i,), falsified_sigs_by_d=blk_rev, sample_weights=tail_wt,
                                    )
                                    if d_i in sr_rev["by_dim"]:
                                        win_rev = sr_rev["by_dim"][d_i]["winner"]
                                        ev_rev = confirm_candidate_clustered_contrastive(
                                            win_rev, x_conf[fa["ma_c"]], fa["rs_conf"][:, d_i], ep_conf[fa["ma_c"]],
                                            x_conf[~fa["ma_c"]], fa["rs_other_c"][:, d_i], float(noise_sd6_sel[d_i]),
                                            include_bias=True,
                                            use_counterexample_invariance=self.use_counterexample_memory,
                                            seed=self.seed, slot=a_i, rng_B=rng_B_use,
                                            pa_c=pa_conf[fa["ma_c"]], pa_other=a_conf[~fa["ma_c"]],
                                        )
                                        if ev_rev["passes_local"]:
                                            self.falsified_memory.revisions_count += 1
                                            surviving_records.append({
                                                "slot": a_i, "d": d_i, "winner": win_rev, "live": sr_rev["by_dim"][d_i]["live"],
                                                "p_t": ev_rev["p_t"], "p_perm": ev_rev["p_perm"],
                                                "p_eff": ev_rev.get("p_eff", max(ev_rev["p_t"], ev_rev["p_perm"])),
                                                "passes_local": True,
                                                "delta_bic": sr_rev["by_dim"][d_i]["delta_bic_select"], "r2": ev_rev["r2_confirm"],
                                                "ep_set": set(sorted_eps), "include_bias": True,
                                            })
                                            action_winners_sel[(a_i, d_i)] = win_rev
                                            act_done.add((a_i, d_i))
                                            live_map[a_i] = sr_rev["by_dim"][d_i]["live"]
                                        elif ev_rev.get("sufficient_support", False):
                                            self.falsified_memory.archive_falsification(
                                                seg_key=seg_key, slot=a_i, d=d_i, cand=win_rev, reason=ev_rev["reason"],
                                                x_rows=x_conf[fa["ma_c"]], r_rows=fa["rs_conf"][:, d_i], ep_rows=ep_conf[fa["ma_c"]],
                                                noise_sd_d=float(noise_sd6_sel[d_i]),
                                            )
                        dirty_acts = set()

        approved_seq_mask_sel = np.zeros(len(x_sel), dtype=bool)
        slot_dim_done: set[Tuple[int, int]] = set()
        seq_winners_pass0: Dict[Tuple[int, int], Tuple[Dict[str, Any], set[int]]] = {}
        dirty_tgts: set[int] = set(range(5))

        for _pass in range(2):
            if not dirty_tgts:
                break
            pass0_ok_by_tgt: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
            pass0_fail_by_tgt: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
            lopo_models: Dict[Tuple[int, int], Optional[Tuple[np.ndarray, np.ndarray]]] = {}
            for tgt in sorted(dirty_tgts):
                clean_t = (a_sel == tgt) & (~approved_seq_mask_sel)
                n_ct = int(clean_t.sum())
                if n_ct >= 10:
                    y_t = y_sel[clean_t].copy()
                    for (a_k, d_k), w_at in action_winners_sel.items():
                        if a_k == tgt:
                            y_t[:, d_k] -= _eval_cand_params_pred(w_at, x_sel[clean_t], include_b0=False)
                    pa_t = pa_sel[clean_t]
                    if n_ct < 45:
                        y_t = y_t - phi_f_sel[clean_t] @ w_four_shared
                        c_cols = np.arange(7, dtype=np.int64)
                        phi_ct = phi_c_sel[clean_t][:, c_cols]
                        reg_c_sub = REG_LOPO[c_cols] * (2.0 if n_ct < 22 else 1.0)
                        sel_f_cols = np.array([], dtype=np.int64)
                        phi_jt = phi_ct
                        reg_j = reg_c_sub
                    else:
                        if n_ct < 100:
                            c_cols = np.arange(13, dtype=np.int64)
                        else:
                            c_cols = np.concatenate((np.arange(13, dtype=np.int64), np.arange(25, 40, dtype=np.int64)))
                        phi_ct = phi_c_sel[clean_t][:, c_cols]
                        phi_ft = phi_f_sel[clean_t]
                        reg_c_sub = REG_LOPO[c_cols]
                        sel_f_cols = _select_oscillatory_fourier_axes(phi_ct, phi_ft, y_t, pa_t, reg_c_sub)
                        if len(sel_f_cols) > 0:
                            phi_jt = np.hstack((phi_ct, phi_ft[:, sel_f_cols]))
                            reg_j = np.concatenate((reg_c_sub, REG_FOURIER_LOPO[sel_f_cols]))
                        else:
                            phi_jt = phi_ct
                            reg_j = reg_c_sub
                    reg_diag_j = np.diag(reg_j)
                    _, wt_t = _fit_huber_weights(phi_jt, y_t, reg_j, iters=2)
                    phi_wt = phi_jt * wt_t[:, None]
                    xtx_tot = phi_wt.T @ phi_jt + reg_diag_j
                    xty_tot = phi_wt.T @ y_t
                    n_c_sub = len(c_cols)
                    for src in range(5):
                        m_src = pa_t == src
                        n_other = n_ct - int(m_src.sum())
                        if n_other >= 8:
                            phi_s = phi_jt[m_src]
                            phi_ws = phi_wt[m_src]
                            xtx_sub = xtx_tot - phi_ws.T @ phi_s
                            xty_sub = xty_tot - phi_ws.T @ y_t[m_src]
                            w_j = np.linalg.solve(xtx_sub, xty_sub)
                            w_c_out = np.zeros((BASIS_DIM, 6), dtype=np.float64)
                            w_c_out[c_cols] = w_j[:n_c_sub]
                            w_f_out = w_four_shared.copy() if n_ct < 45 else np.zeros((FOURIER_DIM, 6), dtype=np.float64)
                            if len(sel_f_cols) > 0:
                                w_f_out[sel_f_cols] = w_j[n_c_sub:]
                            lopo_models[(src, tgt)] = (w_c_out, w_f_out)
                        else:
                            lopo_models[(src, tgt)] = None

            min_seq_sel = 3 if len(sorted_eps) <= 12 else (4 if not self.statistical_gating else 5)
            min_seq_conf = 3 if len(sorted_eps) <= 12 else 4
            new_dirty: set[int] = set()
            for s in range(5, 30):
                src, tgt = divmod(s - 5, 5)
                if tgt not in dirty_tgts:
                    continue
                ms_s = (pa_sel == src) & (a_sel == tgt)
                ms_c = (pa_conf == src) & (a_conf == tgt)
                if int(ms_s.sum()) < min_seq_sel or int(ms_c.sum()) < min_seq_conf:
                    continue
                tested_slots += 1
                w_lopo = lopo_models.get((src, tgt))
                m_tgt_c = (a_conf == tgt) & (pa_conf >= 0) & (pa_conf != src)
                if w_lopo is not None:
                    w_lc, w_lf = w_lopo
                    rs_all_s = y_sel[ms_s] - (phi_c_sel[ms_s] @ w_lc + phi_f_sel[ms_s] @ w_lf)
                    rs_all_c = y_conf[ms_c] - (phi_c_conf[ms_c] @ w_lc + phi_f_conf[ms_c] @ w_lf)
                    rs_other_c = y_conf[m_tgt_c] - (phi_c_conf[m_tgt_c] @ w_lc + phi_f_conf[m_tgt_c] @ w_lf)
                else:
                    rs_all_s = y_sel[ms_s] - base_pred_sel[ms_s]
                    rs_all_c = y_conf[ms_c] - base_pred_conf[ms_c]
                    rs_other_c = y_conf[m_tgt_c] - base_pred_conf[m_tgt_c]

                for (a_k, d_k), w_at in action_winners_sel.items():
                    if a_k == tgt:
                        rs_all_s[:, d_k] -= _eval_cand_params_pred(w_at, x_sel[ms_s], include_b0=False)
                        rs_all_c[:, d_k] -= _eval_cand_params_pred(w_at, x_conf[ms_c], include_b0=False)
                        if m_tgt_c.any():
                            rs_other_c[:, d_k] -= _eval_cand_params_pred(w_at, x_conf[m_tgt_c], include_b0=False)

                xs_s, eps_s = x_sel[ms_s], ep_sel[ms_s]
                xs_c, eps_c = x_conf[ms_c], ep_conf[ms_c]
                xs_oth_c = x_conf[m_tgt_c]
                for (s0, d0), (win0, ep_set0) in seq_winners_pass0.items():
                    src0, tgt0 = divmod(s0 - 5, 5)
                    if tgt0 == tgt and src0 != src and m_tgt_c.any():
                        ep0_arr = list(ep_set0)
                        m0_oth = (pa_conf[m_tgt_c] == src0) & np.isin(ep_conf[m_tgt_c], ep0_arr)
                        if m0_oth.any():
                            rs_other_c[m0_oth, d0] -= _eval_cand_params_pred(win0, xs_oth_c[m0_oth], include_b0=False)
                allow_k_self = not self.statistical_gating
                blk_s = _blocked_for_slot(s)
                sr = search_slot_candidates_select(
                    xs_s, rs_all_s, eps_s, noise_sd6_sel,
                    ungated=not self.statistical_gating, include_bias=False, allow_self_k=allow_k_self, min_rows_req=min_seq_sel,
                    falsified_sigs_by_d=blk_s, sample_weights=None,
                )
                tested_slot_dims += int(sr["tested_dims"])
                if sr["best_live"] and s not in live_map:
                    live_map[s] = sr["best_live"]

                dim_cand_map: Dict[int, Tuple[Dict[str, Any], set[int]]] = {}
                for d, d_rec in sr["by_dim"].items():
                    if (s, d) in slot_dim_done:
                        continue
                    dim_cand_map[d] = (d_rec, set(sorted_eps))

                uniq_ep_s = np.unique(eps_s)
                if allow_kadane and self.statistical_gating and len(uniq_ep_s) >= 6:
                    ns_local = estimate_robust_trimmed_iqr_sigma(rs_all_s, floor=0.012)
                    ep_to_pos = {int(e): i for i, e in enumerate(uniq_ep_s)}
                    pos_arr = np.array([ep_to_pos[int(e)] for e in eps_s], dtype=np.int64)
                    cnt_ep = np.bincount(pos_arr, minlength=len(uniq_ep_s)).astype(np.float64)

                    def _popperian_full_eps(cand_w: Dict[str, Any], d_ax: int, thr_l: float) -> Tuple[set[int], int]:
                        pred_v = _eval_cand_params_pred(cand_w, xs_s, include_b0=False)
                        n_ue = len(uniq_ep_s)
                        is_ref = np.zeros(n_ue, dtype=bool)
                        is_ok = np.zeros(n_ue, dtype=bool)
                        for idx_e, ev_e in enumerate(uniq_ep_s):
                            me = eps_s == ev_e
                            e_null = float(np.mean(rs_all_s[me, d_ax] ** 2))
                            e_pred2 = float(np.mean(pred_v[me] ** 2))
                            e_law = float(np.mean((rs_all_s[me, d_ax] - pred_v[me]) ** 2))
                            is_ref[idx_e] = (e_pred2 > thr_l) and (e_law > max(thr_l, 0.50 * e_null))
                            is_ok[idx_e] = (e_null > thr_l) and (e_law < 0.45 * e_null) and (e_pred2 > 0.25 * thr_l)
                        if not is_ok.any():
                            return set(), int(np.sum(is_ref))
                        ref_idxs = np.flatnonzero(is_ref)
                        bounds = [-1] + [int(r) for r in ref_idxs] + [n_ue]
                        ranges_out: List[Tuple[int, int]] = []
                        min_s, max_s = int(sorted_eps[0]), int(sorted_eps[-1])
                        for bi in range(len(bounds) - 1):
                            seg_l = bounds[bi] + 1
                            seg_r = bounds[bi + 1] - 1
                            if seg_r < seg_l:
                                continue
                            ok_here = [p for p in range(seg_l, seg_r + 1) if is_ok[p]]
                            if not ok_here:
                                continue
                            fc, lc = ok_here[0], ok_here[-1]
                            ep_lo = int(uniq_ep_s[fc])
                            ep_hi = int(uniq_ep_s[lc])
                            if ep_hi >= ep_lo:
                                ranges_out.append((ep_lo, ep_hi))
                        return _eps_in_ranges(sorted_eps, ranges_out), int(np.sum(is_ref))

                    kad_dims: List[Tuple[float, int, float, List[Tuple[float, int, int]]]] = []
                    for d in range(6):
                        if (s, d) in slot_dim_done:
                            continue
                        low_thr = max(0.0009, 3.5 * float(ns_local[d] ** 2))
                        if d in dim_cand_map:
                            ep_ref_set, n_ref_full = _popperian_full_eps(dim_cand_map[d][0]["winner"], d, low_thr)
                            if dim_cand_map[d][0]["r2_select"] >= 0.85 and n_ref_full == 0:
                                continue
                            if len(sorted_eps) >= 24 and n_ref_full >= 1 and len(ep_ref_set) >= 6:
                                r_mask_ref = np.isin(eps_s, list(ep_ref_set))
                                if int(r_mask_ref.sum()) >= 4:
                                    sr_ref = search_slot_candidates_select(
                                        xs_s[r_mask_ref], rs_all_s[r_mask_ref], eps_s[r_mask_ref], ns_local,
                                        ungated=False, include_bias=False, allow_self_k=allow_k_self,
                                        target_dims=(d,), min_rows_req=4, falsified_sigs_by_d=blk_s,
                                    )
                                    if d in sr_ref["by_dim"]:
                                        ep_ref2, _ = _popperian_full_eps(sr_ref["by_dim"][d]["winner"], d, low_thr)
                                        dim_cand_map[d] = (sr_ref["by_dim"][d], ep_ref2 if len(ep_ref2) >= 6 else ep_ref_set)
                                        continue
                        sse_ep = np.bincount(pos_arr, weights=rs_all_s[:, d] ** 2, minlength=len(uniq_ep_s))
                        mse_ep = sse_ep / np.maximum(cnt_ep, 1.0)
                        pos_idxs = np.flatnonzero(mse_ep > low_thr)
                        if len(pos_idxs) == 0:
                            continue
                        # Split non-zero burst blocks whenever separated by >=3 consecutive quiet visited episodes
                        blocks: List[Tuple[float, int, int]] = []
                        b_start = int(pos_idxs[0])
                        b_prev = int(pos_idxs[0])
                        for p_idx in pos_idxs[1:]:
                            pi = int(p_idx)
                            if pi - b_prev > 3:
                                sc_b = float(np.sum(sse_ep[b_start : b_prev + 1] - low_thr * cnt_ep[b_start : b_prev + 1]))
                                if sc_b > 0.001:
                                    blocks.append((sc_b, b_start, b_prev))
                                b_start = pi
                            b_prev = pi
                        sc_b = float(np.sum(sse_ep[b_start : b_prev + 1] - low_thr * cnt_ep[b_start : b_prev + 1]))
                        if sc_b > 0.001:
                            blocks.append((sc_b, b_start, b_prev))
                        if blocks:
                            blocks.sort(reverse=True)
                            kad_dims.append((blocks[0][0], d, low_thr, blocks))
                    kad_dims.sort(reverse=True)
                    for _, d, low_thr, blocks in kad_dims[:max_kad_dims]:
                        b0_sc, b0_l, b0_r = blocks[0]
                        sub_eps_s = set(int(uniq_ep_s[j]) for j in range(b0_l, b0_r + 1))
                        w_mask = np.isin(eps_s, list(sub_eps_s))
                        blk_used = 1
                        while int(w_mask.sum()) < 4 and blk_used < len(blocks):
                            _, bl_i, br_i = blocks[blk_used]
                            sub_eps_s |= set(int(uniq_ep_s[j]) for j in range(bl_i, br_i + 1))
                            w_mask = np.isin(eps_s, list(sub_eps_s))
                            blk_used += 1
                        pad_l, pad_r = b0_l, b0_r
                        pad_steps = 0
                        while int(w_mask.sum()) < 8 and pad_steps < 6 and (pad_l > 0 or pad_r < len(uniq_ep_s) - 1):
                            if pad_l > 0:
                                pad_l -= 1
                                sub_eps_s.add(int(uniq_ep_s[pad_l]))
                            if pad_r < len(uniq_ep_s) - 1:
                                pad_r += 1
                                sub_eps_s.add(int(uniq_ep_s[pad_r]))
                            w_mask = np.isin(eps_s, list(sub_eps_s))
                            pad_steps += 1
                        best_w_rec: Optional[Tuple[Dict[str, Any], set[int]]] = None
                        if int(w_mask.sum()) >= 4:
                            sr_w = search_slot_candidates_select(
                                xs_s[w_mask], rs_all_s[w_mask], eps_s[w_mask], ns_local,
                                ungated=False, include_bias=False, allow_self_k=allow_k_self,
                                target_dims=(d,), min_rows_req=4, falsified_sigs_by_d=blk_s,
                            )
                            if d in sr_w["by_dim"]:
                                best_w_rec = (sr_w["by_dim"][d], sub_eps_s)
                        if blk_used < len(blocks) and blocks[blk_used][0] > 0.004:
                            _, b1_l, b1_r = blocks[blk_used]
                            sub2_s = sub_eps_s | set(int(uniq_ep_s[j]) for j in range(b1_l, b1_r + 1))
                            w2_mask = np.isin(eps_s, list(sub2_s))
                            if int(w2_mask.sum()) >= 4:
                                sr_w2 = search_slot_candidates_select(
                                    xs_s[w2_mask], rs_all_s[w2_mask], eps_s[w2_mask], ns_local,
                                    ungated=False, include_bias=False, allow_self_k=allow_k_self,
                                    target_dims=(d,), min_rows_req=4, falsified_sigs_by_d=blk_s,
                                )
                                if d in sr_w2["by_dim"]:
                                    if best_w_rec is None or sr_w2["by_dim"][d]["delta_bic_select"] > best_w_rec[0]["delta_bic_select"]:
                                        best_w_rec = (sr_w2["by_dim"][d], sub2_s)
                        if best_w_rec is not None:
                            d_rec_w, sub_s_w = best_w_rec
                            win_w = d_rec_w["winner"]
                            full_ep_set, _ = _popperian_full_eps(win_w, d, low_thr)
                            if full_ep_set:
                                f_mask = np.isin(eps_s, list(full_ep_set))
                                if int(f_mask.sum()) > int(np.sum(np.isin(eps_s, list(sub_s_w)))):
                                    sr_f = search_slot_candidates_select(
                                        xs_s[f_mask], rs_all_s[f_mask], eps_s[f_mask], ns_local,
                                        ungated=False, include_bias=False, allow_self_k=allow_k_self,
                                        target_dims=(d,), min_rows_req=4, falsified_sigs_by_d=blk_s,
                                    )
                                    if d in sr_f["by_dim"]:
                                        d_rec_w = sr_f["by_dim"][d]
                                        full_ep_set2, _ = _popperian_full_eps(d_rec_w["winner"], d, low_thr)
                                        if full_ep_set2:
                                            full_ep_set = full_ep_set2
                                dim_cand_map[d] = (d_rec_w, full_ep_set)
                            else:
                                ranges = _intervals_from_selected_eps(sorted(sub_s_w), sel_eps)
                                fb_set = _eps_in_ranges(sorted_eps, ranges)
                                if fb_set:
                                    dim_cand_map[d] = (d_rec_w, fb_set)
                            if s not in live_map:
                                live_map[s] = d_rec_w["live"]

                for d, (d_rec, full_ep_set) in dim_cand_map.items():
                    if self.statistical_gating and inv_cand is not None and abs(float(inv_cand["w"][d])) > 0.15:
                        continue
                    win = d_rec["winner"]
                    if not self.statistical_gating:
                        ok_rec = {
                            "tgt": tgt, "src": src, "slot": s, "d": d, "winner": win, "live": d_rec["live"],
                            "p_t": 0.001, "p_perm": 0.001, "p_eff": 0.001, "passes_local": True,
                            "delta_bic": d_rec["delta_bic_select"], "r2": d_rec["r2_select"],
                            "ep_set": full_ep_set, "include_bias": False, "ms_s": ms_s,
                        }
                        if _pass == 0:
                            pass0_ok_by_tgt[tgt].append(ok_rec)
                        else:
                            surviving_records.append({k: v for k, v in ok_rec.items() if k not in ("tgt", "src", "ms_s")})
                            slot_dim_done.add((s, d))
                            approved_seq_mask_sel |= ms_s & np.isin(ep_sel, list(full_ep_set))
                        continue
                    c_sub_mask = np.isin(eps_c, list(full_ep_set))
                    if int(c_sub_mask.sum()) < min_seq_conf:
                        continue
                    oth_sub_mask = np.isin(ep_conf[m_tgt_c], list(full_ep_set)) if m_tgt_c.any() else np.zeros(0, dtype=bool)
                    ev = confirm_candidate_clustered_contrastive(
                        win,
                        xs_c[c_sub_mask],
                        rs_all_c[c_sub_mask, d],
                        eps_c[c_sub_mask],
                        xs_oth_c[oth_sub_mask] if oth_sub_mask.any() else np.zeros((0, 6)),
                        rs_other_c[oth_sub_mask, d] if oth_sub_mask.any() else np.zeros(0),
                        float(noise_sd6_sel[d]),
                        include_bias=False,
                        use_counterexample_invariance=self.use_counterexample_memory,
                        seed=self.seed,
                        slot=s,
                        rng_B=rng_B_use,
                        pa_other=pa_conf[m_tgt_c][oth_sub_mask] if oth_sub_mask.any() else None,
                    )
                    if ev.get("reason") not in ("too_few_rows", "low_signal_variance", "low_axis_spread", "zero_signal", "too_few_episodes", "insufficient_hinge_support"):
                        num_dconfirm_tested += 1
                    if ev["passes_local"]:
                        ok_rec = {
                            "tgt": tgt, "src": src, "slot": s, "d": d, "winner": win, "live": d_rec["live"],
                            "p_t": ev["p_t"], "p_perm": ev["p_perm"],
                            "p_eff": ev.get("p_eff", max(ev["p_t"], ev["p_perm"])),
                            "passes_local": True,
                            "delta_bic": d_rec["delta_bic_select"], "r2": ev["r2_confirm"],
                            "ep_set": full_ep_set, "include_bias": False, "ms_s": ms_s,
                        }
                        if _pass == 0:
                            pass0_ok_by_tgt[tgt].append(ok_rec)
                        else:
                            if self.use_counterexample_memory and self.falsified_memory.has_falsified_for_slot_dim(seg_key, s, d):
                                self.falsified_memory.revisions_count += 1
                            surviving_records.append({k: v for k, v in ok_rec.items() if k not in ("tgt", "src", "ms_s")})
                            slot_dim_done.add((s, d))
                            approved_seq_mask_sel |= ms_s & np.isin(ep_sel, list(full_ep_set))
                    elif self.use_counterexample_memory and ev.get("sufficient_support", False) and finalize:
                        if _pass == 0:
                            pass0_fail_by_tgt[tgt].append({
                                "tgt": tgt, "s": s, "d": d, "win": win, "d_rec": d_rec,
                                "reason": ev["reason"], "full_ep_set": full_ep_set,
                                "x_c": xs_c[c_sub_mask], "r_c": rs_all_c[c_sub_mask, d], "ep_c": eps_c[c_sub_mask],
                                "x_oth": xs_oth_c[oth_sub_mask] if oth_sub_mask.any() else np.zeros((0, 6)),
                                "r_oth": rs_other_c[oth_sub_mask, d] if oth_sub_mask.any() else np.zeros(0),
                                "pa_oth": pa_conf[m_tgt_c][oth_sub_mask] if oth_sub_mask.any() else None,
                                "xs_s": xs_s, "rs_all_s": rs_all_s, "eps_s": eps_s, "blk_s": blk_s, "ms_s": ms_s,
                            })
                        else:
                            self.falsified_memory.archive_falsification(
                                seg_key=seg_key, slot=s, d=d, cand=win, reason=ev["reason"],
                                x_rows=xs_c[c_sub_mask], r_rows=rs_all_c[c_sub_mask, d],
                                ep_rows=eps_c[c_sub_mask], noise_sd_d=float(noise_sd6_sel[d]),
                                sub_seg_keys=(min(full_ep_set),),
                            )
                            if self.dselect_tail_refit:
                                s_sub_m = np.isin(eps_s, list(full_ep_set))
                                if int(s_sub_m.sum()) >= 5 and float(d_rec.get("r2_select", 0.0)) >= 0.45:
                                    tail_wt = self._dselect_tail_weights(
                                        s, d, win, xs_s[s_sub_m], rs_all_s[s_sub_m, d], float(noise_sd6_sel[d]), seg_key
                                    )
                                    blk_rev = _blocked_for_slot(s, extra_sk=(min(full_ep_set),))
                                    sr_rev = search_slot_candidates_select(
                                        xs_s[s_sub_m], rs_all_s[s_sub_m], eps_s[s_sub_m], noise_sd6_sel,
                                        ungated=False, include_bias=False, allow_self_k=allow_k_self,
                                        target_dims=(d,), min_rows_req=4,
                                        falsified_sigs_by_d=blk_rev, sample_weights=tail_wt,
                                    )
                                    if d in sr_rev["by_dim"]:
                                        win_rev = sr_rev["by_dim"][d]["winner"]
                                        ev_rev = confirm_candidate_clustered_contrastive(
                                            win_rev,
                                            xs_c[c_sub_mask],
                                            rs_all_c[c_sub_mask, d],
                                            eps_c[c_sub_mask],
                                            xs_oth_c[oth_sub_mask] if oth_sub_mask.any() else np.zeros((0, 6)),
                                            rs_other_c[oth_sub_mask, d] if oth_sub_mask.any() else np.zeros(0),
                                            float(noise_sd6_sel[d]),
                                            include_bias=False,
                                            use_counterexample_invariance=self.use_counterexample_memory,
                                            seed=self.seed,
                                            slot=s,
                                            rng_B=rng_B_use,
                                            pa_other=pa_conf[m_tgt_c][oth_sub_mask] if oth_sub_mask.any() else None,
                                        )
                                        if ev_rev["passes_local"]:
                                            self.falsified_memory.revisions_count += 1
                                            surviving_records.append({
                                                "slot": s, "d": d, "winner": win_rev, "live": sr_rev["by_dim"][d]["live"],
                                                "p_t": ev_rev["p_t"], "p_perm": ev_rev["p_perm"],
                                                "p_eff": ev_rev.get("p_eff", max(ev_rev["p_t"], ev_rev["p_perm"])),
                                                "passes_local": True,
                                                "delta_bic": sr_rev["by_dim"][d]["delta_bic_select"], "r2": ev_rev["r2_confirm"],
                                                "ep_set": full_ep_set, "include_bias": False,
                                            })
                                            slot_dim_done.add((s, d))
                                            approved_seq_mask_sel |= ms_s & np.isin(ep_sel, list(full_ep_set))
                                            live_map[s] = sr_rev["by_dim"][d]["live"]
                                        elif ev_rev.get("sufficient_support", False):
                                            self.falsified_memory.archive_falsification(
                                                seg_key=seg_key, slot=s, d=d, cand=win_rev, reason=ev_rev["reason"],
                                                x_rows=xs_c[c_sub_mask], r_rows=rs_all_c[c_sub_mask, d],
                                                ep_rows=eps_c[c_sub_mask], noise_sd_d=float(noise_sd6_sel[d]),
                                                sub_seg_keys=(min(full_ep_set),),
                                            )
            if _pass == 0:
                for tgt_i in range(5):
                    ok_list = pass0_ok_by_tgt.get(tgt_i, [])
                    dom_by_d: Dict[int, Dict[str, Any]] = {}
                    for ok_rec in ok_list:
                        if ok_rec["r2"] >= 0.72:
                            d_i = ok_rec["d"]
                            prev_d = dom_by_d.get(d_i)
                            if prev_d is None or (ok_rec["r2"], ok_rec["delta_bic"]) > (prev_d["r2"], prev_d["delta_bic"]):
                                dom_by_d[d_i] = ok_rec
                    if dom_by_d:
                        for ok_rec in dom_by_d.values():
                            s_i, d_i = ok_rec["slot"], ok_rec["d"]
                            if self.statistical_gating and self.use_counterexample_memory and self.falsified_memory.has_falsified_for_slot_dim(seg_key, s_i, d_i):
                                self.falsified_memory.revisions_count += 1
                            surviving_records.append({k: v for k, v in ok_rec.items() if k not in ("tgt", "src", "ms_s")})
                            slot_dim_done.add((s_i, d_i))
                            seq_winners_pass0[(s_i, d_i)] = (ok_rec["winner"], ok_rec["ep_set"])
                            approved_seq_mask_sel |= ok_rec["ms_s"] & np.isin(ep_sel, list(ok_rec["ep_set"]))
                        new_dirty.add(tgt_i)
                    else:
                        for ok_rec in ok_list:
                            s_i, d_i = ok_rec["slot"], ok_rec["d"]
                            if self.statistical_gating and self.use_counterexample_memory and self.falsified_memory.has_falsified_for_slot_dim(seg_key, s_i, d_i):
                                self.falsified_memory.revisions_count += 1
                            surviving_records.append({k: v for k, v in ok_rec.items() if k not in ("tgt", "src", "ms_s")})
                            slot_dim_done.add((s_i, d_i))
                            approved_seq_mask_sel |= ok_rec["ms_s"] & np.isin(ep_sel, list(ok_rec["ep_set"]))
                        for fr in pass0_fail_by_tgt.get(tgt_i, []):
                            s_f, d_f, full_ep_f = fr["s"], fr["d"], fr["full_ep_set"]
                            self.falsified_memory.archive_falsification(
                                seg_key=seg_key, slot=s_f, d=d_f, cand=fr["win"], reason=fr["reason"],
                                x_rows=fr["x_c"], r_rows=fr["r_c"], ep_rows=fr["ep_c"],
                                noise_sd_d=float(noise_sd6_sel[d_f]), sub_seg_keys=(min(full_ep_f),),
                            )
                            if self.dselect_tail_refit:
                                s_sub_m = np.isin(fr["eps_s"], list(full_ep_f))
                                d_rec_f = fr["d_rec"]
                                if int(s_sub_m.sum()) >= 5 and float(d_rec_f.get("r2_select", 0.0)) >= 0.45:
                                    tail_wt = self._dselect_tail_weights(
                                        s_f, d_f, fr["win"], fr["xs_s"][s_sub_m], fr["rs_all_s"][s_sub_m, d_f], float(noise_sd6_sel[d_f]), seg_key
                                    )
                                    blk_rev = _blocked_for_slot(s_f, extra_sk=(min(full_ep_f),))
                                    sr_rev = search_slot_candidates_select(
                                        fr["xs_s"][s_sub_m], fr["rs_all_s"][s_sub_m], fr["eps_s"][s_sub_m], noise_sd6_sel,
                                        ungated=False, include_bias=False, allow_self_k=allow_k_self,
                                        target_dims=(d_f,), min_rows_req=4,
                                        falsified_sigs_by_d=blk_rev, sample_weights=tail_wt,
                                    )
                                    if d_f in sr_rev["by_dim"]:
                                        win_rev = sr_rev["by_dim"][d_f]["winner"]
                                        ev_rev = confirm_candidate_clustered_contrastive(
                                            win_rev, fr["x_c"], fr["r_c"], fr["ep_c"],
                                            fr["x_oth"], fr["r_oth"], float(noise_sd6_sel[d_f]),
                                            include_bias=False, use_counterexample_invariance=self.use_counterexample_memory,
                                            seed=self.seed, slot=s_f, rng_B=rng_B_use, pa_other=fr["pa_oth"],
                                        )
                                        if ev_rev["passes_local"]:
                                            self.falsified_memory.revisions_count += 1
                                            surviving_records.append({
                                                "slot": s_f, "d": d_f, "winner": win_rev, "live": sr_rev["by_dim"][d_f]["live"],
                                                "p_t": ev_rev["p_t"], "p_perm": ev_rev["p_perm"],
                                                "p_eff": ev_rev.get("p_eff", max(ev_rev["p_t"], ev_rev["p_perm"])),
                                                "passes_local": True,
                                                "delta_bic": sr_rev["by_dim"][d_f]["delta_bic_select"], "r2": ev_rev["r2_confirm"],
                                                "ep_set": full_ep_f, "include_bias": False,
                                            })
                                            slot_dim_done.add((s_f, d_f))
                                            approved_seq_mask_sel |= fr["ms_s"] & np.isin(ep_sel, list(full_ep_f))
                                            live_map[s_f] = sr_rev["by_dim"][d_f]["live"]
                                        elif ev_rev.get("sufficient_support", False):
                                            self.falsified_memory.archive_falsification(
                                                seg_key=seg_key, slot=s_f, d=d_f, cand=win_rev, reason=ev_rev["reason"],
                                                x_rows=fr["x_c"], r_rows=fr["r_c"], ep_rows=fr["ep_c"],
                                                noise_sd_d=float(noise_sd6_sel[d_f]), sub_seg_keys=(min(full_ep_f),),
                                            )
            dirty_tgts = new_dirty

        approved_slot_dims: Dict[Tuple[int, int], Dict[str, Any]] = {}
        if not self.statistical_gating:
            for rec in surviving_records:
                approved_slot_dims[(rec["slot"], rec["d"])] = rec
        elif surviving_records:
            sorted_recs = sorted(surviving_records, key=lambda r: r["p_t"])
            m_eff = max(len(sorted_recs), num_dconfirm_tested, 1)
            max_k = -1
            for rank_idx, rec in enumerate(sorted_recs, start=1):
                if rec["p_t"] <= (rank_idx / float(m_eff)) * 0.05:
                    max_k = rank_idx
            edges_acc: List[Tuple[int, int]] = []
            for idx_r, rec in enumerate(sorted_recs, start=1):
                if idx_r > max_k:
                    if self.use_counterexample_memory and finalize:
                        self.falsified_memory.archive_falsification(
                            seg_key=seg_key, slot=int(rec["slot"]), d=int(rec["d"]),
                            cand=rec["winner"], reason="failed_bh_fdr",
                            x_rows=np.zeros((0, 6)), r_rows=np.zeros(0), ep_rows=np.zeros(0),
                            noise_sd_d=float(noise_sd6_sel[int(rec["d"])]),
                            sub_seg_keys=(min(rec["ep_set"]),),
                        )
                    continue
                w = rec["winner"]
                d = int(rec["d"])
                new_e = [(int(w["i"]), d), (int(w["j"]), d)] if w["family"] == "T2_bilinear" else [(int(w["k"]), d)]
                if any(u == v for u, v in new_e):
                    continue
                if self.use_counterexample_memory and self.falsified_memory.is_falsified(seg_key, int(rec["slot"]), w):
                    continue
                if is_dag_acyclic(6, edges_acc + new_e):
                    edges_acc.extend(new_e)
                    approved_slot_dims[(rec["slot"], d)] = rec

        approved_slots: Dict[int, Dict[int, Dict[str, Any]]] = defaultdict(dict)
        slot_active_eps: Dict[int, set[int]] = {}
        for (s, d), rec in approved_slot_dims.items():
            approved_slots[s][d] = rec
            if s not in slot_active_eps:
                slot_active_eps[s] = set(rec["ep_set"])
            else:
                slot_active_eps[s] &= set(rec["ep_set"])
        for s_app in approved_slots:
            live_map.pop(s_app, None)

        y_clean = y_seg.copy()
        if approved_slots:
            for (s, d), rec in approved_slot_dims.items():
                win = rec["winner"]
                if s < 5:
                    ms = a_seg == s
                    y_clean[ms, d] -= _eval_cand_params_pred(win, x_seg[ms], include_b0=False)
                else:
                    src, tgt = divmod(s - 5, 5)
                    act_set = rec["ep_set"]
                    ms = (pa_seg == src) & (a_seg == tgt) & np.isin(ep_seg, list(act_set))
                    if ms.any():
                        y_clean[ms, d] -= _eval_cand_params_pred(win, x_seg[ms], include_b0=False)

        base_w = np.zeros((5, BASIS_DIM, 6), dtype=np.float64)
        four_w = np.zeros((5, FOURIER_DIM, 6), dtype=np.float64)
        for a in range(5):
            ma = a_seg == a
            if int(ma.sum()) >= 14:
                base_w[a], four_w[a] = _fit_adaptive_cheb_fourier_ridge(
                    phi_c_seg[ma], phi_f_seg[ma], y_clean[ma], pa_seg[ma], REG_CHEB, REG_FOURIER, iters=2,
                )
            elif int(ma.sum()) >= 2:
                base_w[a, :7] = _fit_huber_ridge(phi_c_seg[ma][:, :7], y_clean[ma], REG_CHEB[:7] * 3.0, iters=2)
        if inv_cand is not None:
            w_inv = inv_cand["w"]
            proj = np.eye(6) - np.outer(w_inv, w_inv)
            w_lin_id = np.zeros((BASIS_DIM, 6), dtype=np.float64)
            for d_ax in range(6):
                w_lin_id[1 + d_ax, d_ax] = BASIS_SCALE
            for a in range(5):
                delta_w = base_w[a] - w_lin_id
                base_w[a] = w_lin_id + delta_w @ proj
                four_w[a] = four_w[a] @ proj

        base_pred_seg = np.zeros_like(y_clean)
        for a in range(5):
            ma = a_seg == a
            if ma.any():
                base_pred_seg[ma] = phi_c_seg[ma] @ base_w[a] + phi_f_seg[ma] @ four_w[a]
        noise_sd6 = estimate_robust_trimmed_iqr_sigma(y_clean - base_pred_seg, floor=0.012)

        seq_slots_present = [s for s in approved_slots if s >= 5]
        if self.statistical_gating and len(ep_indices) >= 32 and len(seq_slots_present) >= 2:
            ep_patterns: Dict[Tuple[int, ...], List[int]] = defaultdict(list)
            for ep_id in ep_indices:
                pat = tuple(sorted(s for s in seq_slots_present if ep_id in slot_active_eps.get(s, set(ep_indices))))
                ep_patterns[pat].append(int(ep_id))
            if 2 <= len(ep_patterns):
                major_items = [(p_k, list(p_eps)) for p_k, p_eps in ep_patterns.items() if len(p_eps) >= 4]
                minor_items = [(p_k, list(p_eps)) for p_k, p_eps in ep_patterns.items() if len(p_eps) < 4]
                if not major_items:
                    major_items = sorted(((p_k, list(p_eps)) for p_k, p_eps in ep_patterns.items()), key=lambda kv: -len(kv[1]))[:1]
                    minor_items = sorted(((p_k, list(p_eps)) for p_k, p_eps in ep_patterns.items()), key=lambda kv: -len(kv[1]))[1:]
                for m_k, m_eps in minor_items:
                    best_idx = max(
                        range(len(major_items)),
                        key=lambda ii: (len(set(m_k) & set(major_items[ii][0])), len(major_items[ii][1])),
                    )
                    major_items[best_idx] = (tuple(sorted(set(major_items[best_idx][0]) | set(m_k))), sorted(major_items[best_idx][1] + m_eps))
                pat_items = sorted(major_items, key=lambda kv: -len(kv[1]))
                if len(pat_items) >= 2:
                    if len(pat_items) > MAX_REGIMES:
                        kept = pat_items[: MAX_REGIMES - 1]
                        merged_eps: List[int] = []
                        merged_pat: set[int] = set()
                        for p_k, p_eps in pat_items[MAX_REGIMES - 1 :]:
                            merged_eps.extend(p_eps)
                            merged_pat.update(p_k)
                        pat_items = kept + [(tuple(sorted(merged_pat)), sorted(merged_eps))]
                    sub_models: List[Dict[str, Any]] = []
                    act_slots_only = {s: dmap for s, dmap in approved_slots.items() if s < 5}
                    for pat, sub_eps in sorted(pat_items, key=lambda kv: kv[1][0]):
                        sub_app = dict(act_slots_only)
                        for s in pat:
                            if s in approved_slots:
                                sub_app[s] = approved_slots[s]
                        sub_models.append(
                            {
                                "seg_key": seg_key,
                                "ep_indices": sorted(sub_eps),
                                "base_w": base_w,
                                "four_w": four_w,
                                "invariant": None,
                                "approved_slots": sub_app,
                                "live_map": live_map,
                                "noise_sd6": noise_sd6,
                                "shared_base": True,
                            }
                        )
                    return {"_sub_models": sub_models}

        return {
            "seg_key": seg_key,
            "ep_indices": list(ep_indices),
            "base_w": base_w,
            "four_w": four_w,
            "invariant": inv_cand,
            "approved_slots": dict(approved_slots),
            "live_map": live_map,
            "noise_sd6": noise_sd6,
            "shared_base": False,
        }

    def _update_seq_lin_cache(self, seg_eps: Sequence[int]) -> None:
        eps = [self.episodes[i] for i in seg_eps]
        x_seg = np.concatenate([e["x"] for e in eps], axis=0).astype(np.float64)
        y_seg = np.concatenate([e["y"] for e in eps], axis=0).astype(np.float64)
        a_seg = np.concatenate([e["a"] for e in eps], axis=0)
        pa_seg = np.concatenate([e["prev_a"] for e in eps], axis=0)
        self.seq_lin_w.fill(0.0)
        self.seq_lin_ready.fill(False)
        reg7 = np.diag([0.05] + [0.4] * 6)
        for s in range(5, 30):
            src, tgt = divmod(s - 5, 5)
            ms = (pa_seg == src) & (a_seg == tgt)
            if int(ms.sum()) >= 2:
                xm = x_seg[ms]
                ym = y_seg[ms]
                des = np.column_stack((np.ones(len(xm)), xm))
                self.seq_lin_w[s] = np.linalg.solve(des.T @ des + reg7, des.T @ ym)
                self.seq_lin_ready[s] = True

    def _purge_falsified_from_reg_models(self, reg_models: List[Dict[str, Any]]) -> None:
        """Guarantee zero falsified leaks globally and per-segment inside approved_slots before sync/checkpoint."""
        if not self.use_counterexample_memory:
            return
        all_arch = self.falsified_memory.all_archived_signatures()
        if not all_arch:
            return
        for rm in reg_models:
            sk_min = int(min(rm["ep_indices"]))
            sk_parent = int(rm.get("seg_key", sk_min))
            cleaned: Dict[int, Dict[int, Dict[str, Any]]] = {}
            for s, dmap in rm["approved_slots"].items():
                new_dmap: Dict[int, Dict[str, Any]] = {}
                for d, rec in dmap.items():
                    sig = _hypothesis_signature(rec["winner"])
                    is_leaked = (
                        (int(s), int(d), sig) in all_arch
                        or self.falsified_memory.is_falsified(sk_min, int(s), rec["winner"])
                        or self.falsified_memory.is_falsified(sk_parent, int(s), rec["winner"])
                    )
                    if not is_leaked:
                        new_dmap[d] = rec
                if new_dmap:
                    cleaned[s] = new_dmap
            rm["approved_slots"] = cleaned

    def update_and_discover(self, *, finalize: bool = False) -> None:
        if len(self.episodes) < 6:
            return
        self._last_update_ep = len(self.episodes) - 1
        segments = _detect_regime_changepoints(self.episodes, min_seg=6 if finalize else 5)
        if segments[-1][0] > self.cur_seg_start:
            self._online_shift_ep = -1
        self.cur_seg_start = segments[-1][0]

        reg_models: List[Dict[str, Any]] = []
        for idx_seg, seg_eps in enumerate(segments):
            run_kad = finalize
            max_kd = 6 if finalize else 1
            cache_key = tuple(seg_eps)
            if not finalize and idx_seg < len(segments) - 1 and cache_key in self._seg_cache:
                rm = self._seg_cache[cache_key]
            else:
                rm = self._fit_segment_theories(seg_eps, allow_kadane=run_kad, max_kad_dims=max_kd, finalize=finalize)
                if idx_seg < len(segments) - 1 and not finalize:
                    self._seg_cache[cache_key] = rm
            if "_sub_models" in rm:
                reg_models.extend(rm["_sub_models"])
            else:
                reg_models.append(rm)
        while len(reg_models) > MAX_REGIMES:
            reg_models.sort(key=lambda r: len(r["ep_indices"]))
            smallest = reg_models.pop(0)
            reg_models[0]["ep_indices"].extend(smallest["ep_indices"])
            reg_models[0]["approved_slots"].update(smallest["approved_slots"])
        reg_models.sort(key=lambda r: max(r["ep_indices"]))

        self._purge_falsified_from_reg_models(reg_models)
        self.regime_models = reg_models
        cur_rm = reg_models[-1]
        self.base_weights_np = cur_rm["base_w"].copy()
        self.fourier_weights_np = cur_rm["four_w"].copy()
        self.live_competing = dict(cur_rm["live_map"])
        self._refresh_inquiry_caches()
        self.slot_hyp_np = {
            s: [rec["winner"] for rec in dmap.values()]
            for s, dmap in cur_rm["approved_slots"].items()
        }
        self._update_seq_lin_cache(segments[-1])
        if finalize:
            self._sync_symbolic_to_torch(reg_models, finalize=True)

    def _export_spec_dict(self, win: Dict[str, Any]) -> Dict[str, Any]:
        fam = win["family"]
        spec: Dict[str, Any] = {
            "family": fam,
            "d": int(win["d"]),
            "k": int(win.get("k", win.get("i", 0))),
            "s_dir": float(win.get("s_dir", 1.0)),
            "th": float(win.get("th", 0.0)),
            "c": float(win.get("c", win.get("c1", 0.0))),
            "b0": float(win.get("b0", 0.0)),
        }
        if fam == "T1_low_order_basis":
            spec["c1"] = float(win["c1"])
            spec["c2"] = float(win["c2"])
        elif fam == "T2_bilinear":
            spec["i"] = int(win["i"])
            spec["j"] = int(win["j"])
        return spec

    def _sync_symbolic_to_torch(self, reg_models: List[Dict[str, Any]], *, finalize: bool) -> None:
        with torch.no_grad():
            n_reg = min(MAX_REGIMES, len(reg_models))
            self.net.hypothesis_gate_weights.active_regime_count.fill_(n_reg)
            bw0 = reg_models[0]["base_w"]
            fw0 = reg_models[0]["four_w"]
            self.net.theory_law_parameters.base_weights.copy_(torch.as_tensor(bw0, dtype=torch.float32))
            self.net.theory_law_parameters.regime_base_delta.zero_()
            self.net.adaptive_lopo_base_weights.fourier_base_weights.copy_(torch.as_tensor(fw0, dtype=torch.float32))
            self.net.adaptive_lopo_base_weights.fourier_regime_delta.zero_()
            for r_idx in range(n_reg):
                delta_r = reg_models[r_idx]["base_w"] - bw0
                fdelta_r = reg_models[r_idx]["four_w"] - fw0
                self.net.theory_law_parameters.regime_base_delta[r_idx].copy_(torch.as_tensor(delta_r, dtype=torch.float32))
                self.net.adaptive_lopo_base_weights.fourier_regime_delta[r_idx].copy_(torch.as_tensor(fdelta_r, dtype=torch.float32))

            self.net.theory_law_parameters.slot_linear_w.zero_()
            self.net.theory_law_parameters.slot_quad_w.zero_()
            self.net.theory_law_parameters.slot_bilinear_w.zero_()
            self.net.theory_law_parameters.slot_hinge_c.zero_()
            self.net.theory_law_parameters.slot_hinge_th.zero_()
            self.net.theory_law_parameters.slot_hinge_k.zero_()
            self.net.theory_law_parameters.slot_hinge_sdir.fill_(1.0)
            self.net.theory_law_parameters.slot_approved_mask.zero_()
            self.net.theory_law_parameters.invariant_proj_w.zero_()
            self.net.theory_law_parameters.invariant_active_mask.zero_()
            self.net.theory_law_parameters.union_best_regime.zero_()
            self.net.hypothesis_gate_weights.regime_slot_gates.fill_(-6.0)
            self.net.hypothesis_gate_weights.regime_family_logits.zero_()
            self.net.hypothesis_gate_weights.regime_prior_logits.zero_()
            for r_idx in range(n_reg):
                n_ep_r = float(len(reg_models[r_idx]["ep_indices"]))
                self.net.hypothesis_gate_weights.regime_prior_logits[r_idx] = math.log(max(n_ep_r, 1.0))

            best_slot_r: Dict[int, Tuple[int, float, Dict[int, Dict[str, Any]]]] = {}
            for r_idx in range(n_reg):
                rm = reg_models[r_idx]
                inv = rm["invariant"]
                if inv is not None:
                    self.net.theory_law_parameters.invariant_proj_w[r_idx].copy_(torch.as_tensor(inv["w"], dtype=torch.float32))
                    self.net.theory_law_parameters.invariant_active_mask[r_idx] = 1.0
                for s, dmap in rm["approved_slots"].items():
                    max_dbic_s = -1e18
                    for d, rec in dmap.items():
                        win = rec["winner"]
                        fam = win["family"]
                        self.net.theory_law_parameters.slot_approved_mask[r_idx, s, d] = 1.0
                        if fam == "T0_linear":
                            self.net.theory_law_parameters.slot_linear_w[r_idx, s, 1 + int(win["k"]), d] = float(win["c"])
                        elif fam == "T1_low_order_basis":
                            self.net.theory_law_parameters.slot_linear_w[r_idx, s, 1 + int(win["k"]), d] = float(win["c1"]) / BASIS_SCALE
                            self.net.theory_law_parameters.slot_quad_w[r_idx, s, int(win["k"]), d] = float(win["c2"])
                        elif fam == "T2_bilinear":
                            self.net.theory_law_parameters.slot_bilinear_w[r_idx, s, int(win["pair_idx"]), d] = float(win["c"])
                        elif fam == "T3_threshold":
                            self.net.theory_law_parameters.slot_hinge_k[r_idx, s, d] = int(win["k"])
                            self.net.theory_law_parameters.slot_hinge_sdir[r_idx, s, d] = float(win["s_dir"])
                            self.net.theory_law_parameters.slot_hinge_c[r_idx, s, d] = float(win["c"])
                            self.net.theory_law_parameters.slot_hinge_th[r_idx, s, d] = float(win["th"])
                        fam_idx = FAMILIES.index(fam)
                        self.net.hypothesis_gate_weights.regime_slot_gates[r_idx, s, d] = 4.5
                        self.net.hypothesis_gate_weights.regime_family_logits[r_idx, s, d, fam_idx] = 6.0
                        if rec["delta_bic"] > max_dbic_s:
                            max_dbic_s = float(rec["delta_bic"])
                    if s not in best_slot_r or max_dbic_s > best_slot_r[s][1]:
                        best_slot_r[s] = (r_idx, max_dbic_s, dmap)

            for s, (r_own, _, _) in best_slot_r.items():
                self.net.theory_law_parameters.union_best_regime[s] = r_own

            if finalize:
                self.discovered_slots = []
                self.discovered_specs = {}
                self.all_discovered_specs = {}
                self.gate_events = []
                self._logged_approved_slots = set()
                for s, (_, _, dmap) in sorted(best_slot_r.items()):
                    specs_s = [self._export_spec_dict(rec["winner"]) for _, rec in sorted(dmap.items())]
                    self.all_discovered_specs[int(s)] = specs_s
                    if s >= 5:
                        self.discovered_slots.append(int(s))
                        best_rec = max(dmap.values(), key=lambda r: r["delta_bic"])
                        win = best_rec["winner"]
                        spec = self._export_spec_dict(win)
                        self.discovered_specs[int(s)] = spec
                        self._logged_approved_slots.add(int(s))
                        self.gate_events.append(
                            {
                                "at": len(self.episodes),
                                "slot": int(s),
                                "approved": True,
                                "spec": spec,
                                "family": win["family"],
                                "p_value": float(best_rec["p_t"]),
                                "p_perm": float(best_rec["p_perm"]),
                                "delta_bic": float(best_rec["delta_bic"]),
                            }
                        )
                for rec_f in self.falsified_memory.records:
                    if int(rec_f["slot"]) >= 5:
                        self.gate_events.append(
                            {
                                "at": len(self.episodes),
                                "slot": int(rec_f["slot"]),
                                "approved": False,
                                "reason": rec_f["reason"],
                            }
                        )
                for r_idx in range(n_reg):
                    inv = reg_models[r_idx]["invariant"]
                    if inv is not None:
                        self.all_discovered_specs.setdefault(-1 - r_idx, []).append(
                            {"family": "T4_invariant", "w": [float(v) for v in inv["w"]]}
                        )


class CrossRegimeSlotPlannerV4:
    """Standalone checkpoint-only rollout & evaluation interface composing union or posterior regime slots."""

    def __init__(self, reloaded_net: ColdStartTheoryNetV4, seed: int) -> None:
        self.net = reloaded_net
        self.seed = int(seed)
        self._clean_snapshot = module_state_snapshot(self.net)
        self._use_theories: bool = True
        self._ep_track_q: Optional[np.ndarray] = None
        self._ep_track_last_x: Optional[np.ndarray] = None
        self._ep_track_last_pa: int = -1

    def restore_clean_snapshot(self) -> None:
        with torch.no_grad():
            for k, p in self.net.named_parameters():
                p.copy_(self._clean_snapshot[k])
            for k, b in self.net.named_buffers():
                b.copy_(self._clean_snapshot[k])
        self._use_theories = True
        self._ep_track_q = None
        self._ep_track_last_x = None
        self._ep_track_last_pa = -1

    def _causal_regime_posterior(self, x_arr: np.ndarray, a_arr: np.ndarray, pa_use: np.ndarray) -> torch.Tensor:
        n_steps = len(x_arr)
        n_reg = max(1, int(self.net.hypothesis_gate_weights.active_regime_count.item()))
        prior_probs = torch.softmax(self.net.hypothesis_gate_weights.regime_prior_logits[:n_reg], dim=0)
        if n_reg == 1:
            return prior_probs.unsqueeze(0).expand(n_steps, 1).clone()

        post_seq = torch.zeros((n_steps, n_reg), dtype=torch.float32)
        with torch.no_grad():
            xt = torch.as_tensor(x_arr[:, :6], dtype=torch.float32)
            pt = torch.as_tensor(pa_use, dtype=torch.long)
            at = torch.as_tensor(a_arr, dtype=torch.long)
            y_obs = xt[1:]
            xt_in = xt[:-1]
            pt_in = pt[:-1]
            at_in = at[:-1].clamp(0, 4)
            phi_in = self.net.fixed_orthogonal_basis(xt_in)
            phi_f_in = self.net.adaptive_lopo_base_weights.features(xt_in)
            bw = self.net.theory_law_parameters.base_weights
            delta = self.net.theory_law_parameters.regime_base_delta
            fbw = self.net.adaptive_lopo_base_weights.fourier_base_weights
            fdelta = self.net.adaptive_lopo_base_weights.fourier_regime_delta
            log_lik = torch.zeros((n_steps - 1, n_reg), dtype=torch.float32)
            for r in range(n_reg):
                w_eff = bw + delta[r]
                fw_eff = fbw + fdelta[r]
                pred_r = (
                    torch.bmm(phi_in.unsqueeze(1), w_eff[at_in]).squeeze(1)
                    + torch.bmm(phi_f_in.unsqueeze(1), fw_eff[at_in]).squeeze(1)
                )
                if self._use_theories:
                    slot_out = self.net._eval_sparse_slots_regime_only(xt_in, pt_in, at_in, r)
                    if slot_out is not None:
                        pred_r = pred_r + slot_out
                err2 = (pred_r - y_obs).square().mean(dim=-1)
                log_lik[:, r] = -err2 / (2.0 * 0.045 * 0.045)
            ll_np = log_lik.numpy()
            pr_np = prior_probs.numpy()
            p_cur = pr_np.copy()
            out_np = np.zeros((n_steps, n_reg), dtype=np.float32)
            for t in range(n_steps):
                if pa_use[t] < 0:
                    p_cur = pr_np.copy()
                out_np[t] = p_cur
                if t + 1 < n_steps and pa_use[t + 1] >= 0:
                    p_mix = 0.94 * p_cur + 0.06 / float(n_reg)
                    lp = np.log(np.maximum(p_mix, 1e-8)) + ll_np[t]
                    lp -= np.max(lp)
                    ep = np.exp(lp)
                    p_cur = ep / np.sum(ep)
            post_seq.copy_(torch.as_tensor(out_np, dtype=torch.float32))
        return post_seq

    def predict_batch(self, x_arr: np.ndarray, a_arr: np.ndarray, src_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            xt = torch.as_tensor(x_arr[:, :6], dtype=torch.float32)
            at = torch.as_tensor(a_arr, dtype=torch.long)
            pa_hist = np.where(np.sum(x_arr[:, 18:23], axis=1) > 0, np.argmax(x_arr[:, 18:23], axis=1), -1)
            pa_use = np.where(src_arr >= 0, src_arr, pa_hist)
            pt = torch.as_tensor(pa_use, dtype=torch.long)
            rp = self._causal_regime_posterior(x_arr, a_arr, pa_use) if len(x_arr) > 1 else None
            pred = self.net.forward_step(xt, pt, at, rp, planning_union=False, use_theories=self._use_theories)
            return pred.numpy().astype(np.float32), np.asarray(a_arr, dtype=np.int64)

    def rollout_posterior_seq(self, history: np.ndarray, sequences_arr: np.ndarray, source: int) -> np.ndarray:
        """Bayesian regime-filtered rollout for episodic k-step prediction MSE evaluation."""
        with torch.no_grad():
            n_reg = max(1, int(self.net.hypothesis_gate_weights.active_regime_count.item()))
            prior_np = torch.softmax(self.net.hypothesis_gate_weights.regime_prior_logits[:n_reg], dim=0).numpy()
            pa_init = int(source) if int(source) >= 0 else (
                int(np.argmax(history[18:23])) if np.sum(history[18:23]) > 0 else -1
            )
            x_obs_cur = history[:6].astype(np.float32)
            same_obs = (
                self._ep_track_last_x is not None
                and pa_init == self._ep_track_last_pa
                and np.array_equal(x_obs_cur, self._ep_track_last_x)
            )
            if pa_init < 0 or self._ep_track_q is None or len(self._ep_track_q) != n_reg:
                self._ep_track_q = prior_np.copy()
            elif not same_obs and self._ep_track_last_x is not None and n_reg > 1:
                xt_p = torch.as_tensor(self._ep_track_last_x[None, :], dtype=torch.float32).expand(n_reg, -1)
                pt_p = torch.full((n_reg,), self._ep_track_last_pa, dtype=torch.long)
                at_p = torch.full((n_reg,), pa_init, dtype=torch.long)
                rp_eye = torch.eye(n_reg, dtype=torch.float32)
                pred_all_r = self.net.forward_step(
                    xt_p, pt_p, at_p, rp_eye, planning_union=False, use_theories=self._use_theories
                ).numpy()
                err2 = np.mean((pred_all_r - x_obs_cur[None, :]) ** 2, axis=1)
                ll = -err2 / (2.0 * 0.045 * 0.045)
                p_mix = 0.94 * self._ep_track_q + 0.06 / float(n_reg)
                lp = np.log(np.maximum(p_mix, 1e-8)) + ll
                lp -= np.max(lp)
                ep = np.exp(lp)
                self._ep_track_q = (ep / np.sum(ep)).astype(np.float32)
            self._ep_track_last_x = x_obs_cur.copy()
            self._ep_track_last_pa = pa_init

            n_seq, horizon = sequences_arr.shape
            x_cur = torch.as_tensor(np.repeat(x_obs_cur[None, :], n_seq, axis=0), dtype=torch.float32)
            prev_cur = torch.full((n_seq,), pa_init, dtype=torch.long)
            rp_roll = torch.as_tensor(self._ep_track_q, dtype=torch.float32).unsqueeze(0)
            seq_t = torch.as_tensor(sequences_arr, dtype=torch.long)
            for j in range(horizon):
                act_j = seq_t[:, j]
                x_cur = self.net.forward_step(
                    x_cur, prev_cur, act_j, rp_roll,
                    planning_union=False, use_theories=self._use_theories, clamp_rollout=True,
                )
                prev_cur = act_j
            return x_cur.numpy().astype(np.float32)

    def rollout_posterior_trajectory(
        self,
        x0_row: np.ndarray,
        act_seq_k: np.ndarray,
        source: int,
        rp_fixed: torch.Tensor,
    ) -> np.ndarray:
        """Exact k=1..horizon Bayesian regime-filtered rollout trajectory in a single pass."""
        with torch.no_grad():
            h_len = len(act_seq_k)
            out = np.zeros((h_len, 6), dtype=np.float32)
            x_cur = torch.as_tensor(x0_row[:6][None, :], dtype=torch.float32)
            prev_cur = torch.full((1,), int(source), dtype=torch.long)
            for j in range(h_len):
                act_j = torch.full((1,), int(act_seq_k[j]), dtype=torch.long)
                x_cur = self.net.forward_step(
                    x_cur, prev_cur, act_j, rp_fixed,
                    planning_union=False, use_theories=self._use_theories, clamp_rollout=True,
                )
                out[j] = x_cur[0].numpy()
                prev_cur = act_j
            return out

    def rollout_union_planning_seq(self, history: np.ndarray, sequences_arr: np.ndarray, source: int) -> np.ndarray:
        """Cross-Regime Union Slot Composition rollout for multi-hop compositional planning."""
        with torch.no_grad():
            pa_init = int(source) if int(source) >= 0 else (
                int(np.argmax(history[18:23])) if np.sum(history[18:23]) > 0 else -1
            )
            x_obs_cur = history[:6].astype(np.float32)
            n_seq, horizon = sequences_arr.shape
            x_cur = torch.as_tensor(np.repeat(x_obs_cur[None, :], n_seq, axis=0), dtype=torch.float32)
            prev_cur = torch.full((n_seq,), pa_init, dtype=torch.long)
            seq_t = torch.as_tensor(sequences_arr, dtype=torch.long)
            for j in range(horizon):
                act_j = seq_t[:, j]
                x_cur = self.net.forward_step(
                    x_cur, prev_cur, act_j, None,
                    planning_union=True, use_theories=self._use_theories, clamp_rollout=True,
                )
                prev_cur = act_j
            return x_cur.numpy().astype(np.float32)

    def make_causal_ablation_hooks(self) -> Dict[str, Callable[[], None]]:
        def _hook_no_plan() -> None:
            self.restore_clean_snapshot()
            self._use_theories = False

        def _hook_remove() -> None:
            self.restore_clean_snapshot()
            with torch.no_grad():
                self.net.theory_law_parameters.slot_linear_w.zero_()
                self.net.theory_law_parameters.slot_quad_w.zero_()
                self.net.theory_law_parameters.slot_bilinear_w.zero_()
                self.net.theory_law_parameters.slot_hinge_c.zero_()
                self.net.theory_law_parameters.slot_approved_mask.zero_()
                self.net.hypothesis_gate_weights.regime_slot_gates.fill_(-6.0)

        def _hook_shuffle() -> None:
            self.restore_clean_snapshot()
            rng_shuf = np.random.default_rng(self.seed + 9191)
            with torch.no_grad():
                perm = torch.as_tensor(rng_shuf.permutation(25) + 5, dtype=torch.long)
                idx_full = torch.arange(30, dtype=torch.long)
                idx_full[5:] = perm
                self.net.theory_law_parameters.slot_linear_w.copy_(self.net.theory_law_parameters.slot_linear_w[:, idx_full])
                self.net.theory_law_parameters.slot_quad_w.copy_(self.net.theory_law_parameters.slot_quad_w[:, idx_full])
                self.net.theory_law_parameters.slot_bilinear_w.copy_(self.net.theory_law_parameters.slot_bilinear_w[:, idx_full])
                self.net.theory_law_parameters.slot_hinge_c.copy_(self.net.theory_law_parameters.slot_hinge_c[:, idx_full])
                self.net.theory_law_parameters.slot_hinge_th.copy_(self.net.theory_law_parameters.slot_hinge_th[:, idx_full])
                self.net.theory_law_parameters.slot_hinge_k.copy_(self.net.theory_law_parameters.slot_hinge_k[:, idx_full])
                self.net.theory_law_parameters.slot_hinge_sdir.copy_(self.net.theory_law_parameters.slot_hinge_sdir[:, idx_full])
                self.net.theory_law_parameters.slot_approved_mask.copy_(self.net.theory_law_parameters.slot_approved_mask[:, idx_full])
                self.net.theory_law_parameters.union_best_regime.copy_(self.net.theory_law_parameters.union_best_regime[idx_full])
                self.net.hypothesis_gate_weights.regime_slot_gates.copy_(self.net.hypothesis_gate_weights.regime_slot_gates[:, idx_full])
                self.net.hypothesis_gate_weights.regime_family_logits.copy_(self.net.hypothesis_gate_weights.regime_family_logits[:, idx_full])

        return {
            "no_plan_use_theories": _hook_no_plan,
            "remove_discovered_theories": _hook_remove,
            "shuffle_discovered_theories": _hook_shuffle,
        }


def check_falsified_separation(
    theorist: ColdStartTheoristV4,
    loaded_ckpt_specs: Optional[Dict[Any, Any]] = None,
    reloaded_net: Optional[ColdStartTheoryNetV4] = None,
    regime_ep_indices: Optional[Sequence[Sequence[int]]] = None,
) -> Dict[str, Any]:
    """Verify zero falsified hypotheses reside in ApprovedTheoryBase or saved checkpoint globally and per-segment."""
    all_arch = theorist.falsified_memory.all_archived_signatures()
    approved_leaks = 0
    for rm in theorist.regime_models:
        seg_k = int(min(rm["ep_indices"]))
        parent_sk = int(rm.get("seg_key", seg_k))
        for s, dmap in rm["approved_slots"].items():
            for d, rec in dmap.items():
                sig = _hypothesis_signature(rec["winner"])
                if (
                    (int(s), int(d), sig) in all_arch
                    or sig in theorist.falsified_memory.falsified_sigs.get((seg_k, int(s), int(d)), set())
                    or sig in theorist.falsified_memory.falsified_sigs.get((parent_sk, int(s), int(d)), set())
                ):
                    approved_leaks += 1

    ckpt_leaks = 0
    if loaded_ckpt_specs is not None:
        net_ref = reloaded_net if reloaded_net is not None else theorist.net
        r_own_arr = net_ref.theory_law_parameters.union_best_regime.detach().cpu().tolist()
        for s_k, spec_list in loaded_ckpt_specs.items():
            s_id = int(s_k)
            if s_id < 0 or s_id >= len(r_own_arr):
                continue
            r_own = int(r_own_arr[s_id])
            ep_lists = regime_ep_indices if regime_ep_indices is not None else [rm["ep_indices"] for rm in theorist.regime_models]
            seg_k = int(min(ep_lists[r_own])) if r_own < len(ep_lists) and ep_lists[r_own] else 0
            for sp in spec_list:
                sig = _hypothesis_signature(sp)
                if (
                    (s_id, int(sp["d"]), sig) in all_arch
                    or sig in theorist.falsified_memory.falsified_sigs.get((seg_k, s_id, int(sp["d"])), set())
                ):
                    ckpt_leaks += 1
    return {
        "falsified_archived_count": len(theorist.falsified_memory.records),
        "revisions_count": int(theorist.falsified_memory.revisions_count),
        "falsified_leak_into_approved_count": approved_leaks,
        "falsified_leak_into_checkpoint_count": ckpt_leaks,
        "separation_verified": bool(approved_leaks == 0 and ckpt_leaks == 0),
    }


def save_and_reload_standalone_checkpoint(
    theorist: ColdStartTheoristV4,
    ckpt_path: Path,
    v09_backbone_ref: nn.Module,
) -> Tuple[ColdStartTheoryNetV4, Dict[str, Any], bool, Dict[str, Any]]:
    """Save ckpt_seed_*.pt FIRST, then reload weights into a fresh isolated ColdStartTheoryNetV4 under torch.no_grad()."""
    n_reg = max(1, int(theorist.net.hypothesis_gate_weights.active_regime_count.item()))
    regime_priors = torch.softmax(theorist.net.hypothesis_gate_weights.regime_prior_logits[:n_reg], dim=0).detach().cpu().tolist()
    regime_ep_indices = [list(rm["ep_indices"]) for rm in theorist.regime_models[:n_reg]]
    regime_invariants = [
        [float(v) for v in rm["invariant"]["w"]] if rm["invariant"] is not None else None
        for rm in theorist.regime_models[:n_reg]
    ]
    regime_slot_meta = []
    for rm in theorist.regime_models[:n_reg]:
        slots_r: List[Dict[str, Any]] = []
        for s, dmap in rm["approved_slots"].items():
            for d, rec in dmap.items():
                w = rec["winner"]
                edges = [(int(w["i"]), int(d)), (int(w["j"]), int(d))] if w["family"] == "T2_bilinear" else [(int(w["k"]), int(d))]
                slots_r.append({"slot": int(s), "d": int(d), "family": w["family"], "edges": edges})
        regime_slot_meta.append(slots_r)

    payload = {
        "tensors": {k: v.detach().cpu().clone() for k, v in theorist.net.state_dict().items()},
        "symbolic_specs": theorist.all_discovered_specs,
        "discovered_specs": theorist.discovered_specs,
        "discovered_slots": list(theorist.discovered_slots),
        "regime_prior_probs": regime_priors,
        "regime_ep_indices": regime_ep_indices,
        "regime_invariants": regime_invariants,
        "regime_slot_meta": regime_slot_meta,
    }
    torch.save(payload, ckpt_path)
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    fresh = ColdStartTheoryNetV4(v09_backbone_ref)
    with torch.no_grad():
        for k, p in fresh.named_parameters():
            if k != "v09_sparse_backbone_ref" and not k.startswith("v09_sparse_backbone_ref."):
                p.copy_(loaded["tensors"][k])
        for k, b in fresh.named_buffers():
            if not k.startswith("v09_sparse_backbone_ref."):
                b.copy_(loaded["tensors"][k])
        fresh.eval()
        rng_t = np.random.default_rng(theorist.seed + 555)
        xt = torch.as_tensor(rng_t.uniform(-1.0, 1.0, size=(30, 6)), dtype=torch.float32)
        pt = torch.as_tensor((np.arange(30) % 5) - 1, dtype=torch.long)
        at = torch.as_tensor((np.arange(30) * 2) % 5, dtype=torch.long)
        y_orig = theorist.net.forward_step(xt, pt, at, None, planning_union=False)
        y_fresh = fresh.forward_step(xt, pt, at, None, planning_union=False)
        diff = float((y_orig - y_fresh).abs().max().item())

    sep = check_falsified_separation(
        theorist,
        loaded_ckpt_specs=loaded.get("symbolic_specs"),
        reloaded_net=fresh,
        regime_ep_indices=loaded.get("regime_ep_indices"),
    )
    return fresh, loaded, bool(diff < 1e-6 and sep["separation_verified"]), sep


def run_forward_perturbation_audits(reloaded_net: ColdStartTheoryNetV4, seed: int) -> Dict[str, Any]:
    rng_p = np.random.default_rng(int(seed) + 777)
    pairs = [(s, t) for s in range(5) for t in range(5)]
    x_rows = rng_p.uniform(-1.1, 1.1, size=(50, 6))
    x_rows[:25] = 0.85
    x_rows[25:] = -0.85
    pt_rows = np.array([p[0] for p in pairs] * 2, dtype=np.int64)
    at_rows = np.array([p[1] for p in pairs] * 2, dtype=np.int64)
    xt = torch.as_tensor(x_rows, dtype=torch.float32)
    pt = torch.as_tensor(pt_rows, dtype=torch.long)
    at = torch.as_tensor(at_rows, dtype=torch.long)

    with torch.no_grad():
        y_base = reloaded_net.forward_step(xt, pt, at, None, planning_union=False)

        v09_snap = module_state_snapshot(reloaded_net.v09_sparse_backbone_ref)
        for p in reloaded_net.v09_sparse_backbone_ref.parameters():
            p.add_(0.5)
        y_v09 = reloaded_net.forward_step(xt, pt, at, None, planning_union=False)
        v09_delta = float((y_base - y_v09).abs().max().item())
        for k, p in reloaded_net.v09_sparse_backbone_ref.named_parameters():
            p.copy_(v09_snap[k])

        law_snap = module_state_snapshot(reloaded_net.theory_law_parameters)
        reloaded_net.theory_law_parameters.base_weights.add_(0.05)
        y_law = reloaded_net.forward_step(xt, pt, at, None, planning_union=False)
        law_delta = float((y_base - y_law).abs().max().item())
        for k, p in reloaded_net.theory_law_parameters.named_parameters():
            p.copy_(law_snap[k])

        gate_snap = module_state_snapshot(reloaded_net.hypothesis_gate_weights)
        reloaded_net.hypothesis_gate_weights.regime_slot_gates.add_(-2.0)
        reloaded_net.hypothesis_gate_weights.regime_family_logits[..., 0].add_(2.5)
        reloaded_net.hypothesis_gate_weights.regime_prior_logits.add_(0.5)
        y_gate = reloaded_net.forward_step(xt, pt, at, None, planning_union=False)
        gate_delta = float((y_base - y_gate).abs().max().item())
        for k, p in reloaded_net.hypothesis_gate_weights.named_parameters():
            p.copy_(gate_snap[k])

        four_snap = module_state_snapshot(reloaded_net.adaptive_lopo_base_weights)
        reloaded_net.adaptive_lopo_base_weights.fourier_base_weights.add_(0.05)
        y_four = reloaded_net.forward_step(xt, pt, at, None, planning_union=False)
        four_delta = float((y_base - y_four).abs().max().item())
        for k, p in reloaded_net.adaptive_lopo_base_weights.named_parameters():
            p.copy_(four_snap[k])

    v09_zero = v09_delta == 0.0
    law_ok = law_delta > 1e-6
    has_approved = float(reloaded_net.theory_law_parameters.slot_approved_mask.sum().item()) > 0.5
    n_reg = int(reloaded_net.hypothesis_gate_weights.active_regime_count.item())
    gate_ok = gate_delta > 1e-6 or (not has_approved and n_reg <= 1)
    four_ok = four_delta > 1e-6
    return {
        "v09_ref_zero_forward_dependency_passed": bool(v09_zero),
        "v09_ref_perturbation_delta": v09_delta,
        "theory_law_parameters_delta": round(law_delta, 8),
        "hypothesis_gate_weights_delta": round(gate_delta, 8),
        "adaptive_lopo_base_weights_delta": round(four_delta, 8),
        "forward_usage_perturbation_passed": bool(v09_zero and law_ok and gate_ok and four_ok),
    }


def compute_seed_gradient_audit(pre_snapshots: Dict[str, Dict[str, torch.Tensor]], reloaded_net: ColdStartTheoryNetV4) -> Dict[str, Any]:
    post_snaps = {
        "fixed_orthogonal_basis": module_state_snapshot(reloaded_net.fixed_orthogonal_basis),
        "v09_sparse_backbone_ref": module_state_snapshot(reloaded_net.v09_sparse_backbone_ref),
        "hypothesis_gate_weights": module_state_snapshot(reloaded_net.hypothesis_gate_weights),
        "theory_law_parameters": module_state_snapshot(reloaded_net.theory_law_parameters),
        "adaptive_lopo_base_weights": module_state_snapshot(reloaded_net.adaptive_lopo_base_weights),
    }
    modules_out: Dict[str, Any] = {}
    for name in (
        "fixed_orthogonal_basis",
        "v09_sparse_backbone_ref",
        "hypothesis_gate_weights",
        "theory_law_parameters",
        "adaptive_lopo_base_weights",
    ):
        pre_h = snapshot_sha256(pre_snapshots[name])
        post_h = snapshot_sha256(post_snaps[name])
        delta = snapshot_max_abs_delta(pre_snapshots[name], post_snaps[name])
        is_frozen = name in ("fixed_orthogonal_basis", "v09_sparse_backbone_ref")
        modules_out[name] = {
            "pre_sha256": pre_h,
            "post_sha256": post_h,
            "max_abs_delta": delta,
            "updated": bool(not is_frozen and delta > 0.0),
            "role": "frozen" if is_frozen else "trainable",
        }
    satisfied = (
        modules_out["fixed_orthogonal_basis"]["max_abs_delta"] == 0.0
        and modules_out["fixed_orthogonal_basis"]["pre_sha256"] == modules_out["fixed_orthogonal_basis"]["post_sha256"]
        and modules_out["v09_sparse_backbone_ref"]["max_abs_delta"] == 0.0
        and modules_out["v09_sparse_backbone_ref"]["pre_sha256"] == modules_out["v09_sparse_backbone_ref"]["post_sha256"]
        and modules_out["hypothesis_gate_weights"]["max_abs_delta"] > 0.0
        and modules_out["theory_law_parameters"]["max_abs_delta"] > 0.0
        and modules_out["adaptive_lopo_base_weights"]["max_abs_delta"] > 0.0
    )
    return {
        "contract_satisfied": bool(satisfied),
        "modules": modules_out,
    }


def verify_formal_theories_full_map_v4(
    reloaded_net: ColdStartTheoryNetV4,
    loaded_ckpt: Dict[str, Any],
    *,
    enabled: bool = True,
) -> Dict[str, Any]:
    """Non-tautological full-map F_full = F_cheb + F_fourier + F_slots verification strictly from reloaded checkpoint."""
    if not enabled:
        return {
            "invariant_certificates": [],
            "dag_acyclic_all": False,
            "threshold_continuity_all": False,
            "structural_soundness": False,
        }
    basis_polys = chebyshev_basis_polys(BASIS_SCALE)
    n_reg = min(MAX_REGIMES, max(1, int(reloaded_net.hypothesis_gate_weights.active_regime_count.item())))
    reg_invs = loaded_ckpt.get("regime_invariants") or [None] * n_reg
    reg_slot_meta = loaded_ckpt.get("regime_slot_meta") or [[] for _ in range(n_reg)]
    inv_certs: List[Dict[str, Any]] = []
    dag_checks: List[bool] = []
    cont_checks: List[bool] = []

    with torch.no_grad():
        bw0 = reloaded_net.theory_law_parameters.base_weights.detach().cpu().numpy().astype(np.float64)
        reg_deltas = reloaded_net.theory_law_parameters.regime_base_delta.detach().cpu().numpy().astype(np.float64)
        fw0 = reloaded_net.adaptive_lopo_base_weights.fourier_base_weights.detach().cpu().numpy().astype(np.float64)
        freg_deltas = reloaded_net.adaptive_lopo_base_weights.fourier_regime_delta.detach().cpu().numpy().astype(np.float64)
        slot_lin = reloaded_net.theory_law_parameters.slot_linear_w.detach().cpu().numpy().astype(np.float64)
        slot_quad = reloaded_net.theory_law_parameters.slot_quad_w.detach().cpu().numpy().astype(np.float64)
        slot_bilin = reloaded_net.theory_law_parameters.slot_bilinear_w.detach().cpu().numpy().astype(np.float64)
        slot_hc = reloaded_net.theory_law_parameters.slot_hinge_c.detach().cpu().numpy().astype(np.float64)
        slot_hth = reloaded_net.theory_law_parameters.slot_hinge_th.detach().cpu().numpy().astype(np.float64)
        slot_hs = reloaded_net.theory_law_parameters.slot_hinge_sdir.detach().cpu().numpy().astype(np.float64)
        slot_hk = reloaded_net.theory_law_parameters.slot_hinge_k.detach().cpu().numpy().astype(np.int64)
        slot_mask = reloaded_net.theory_law_parameters.slot_approved_mask.detach().cpu().numpy().astype(np.float64)
        slot_gates = torch.sigmoid(reloaded_net.hypothesis_gate_weights.regime_slot_gates).detach().cpu().numpy().astype(np.float64)
        fam_probs = torch.softmax(reloaded_net.hypothesis_gate_weights.regime_family_logits, dim=-1).detach().cpu().numpy().astype(np.float64)
        inv_mask = reloaded_net.theory_law_parameters.invariant_active_mask.detach().cpu().numpy().astype(np.float64)
        inv_proj = reloaded_net.theory_law_parameters.invariant_proj_w.detach().cpu().numpy().astype(np.float64)

        for r_idx in range(n_reg):
            edges: List[Tuple[int, int]] = []
            poly_slots_by_d: List[Poly] = [{} for _ in range(6)]
            t3_dim_bounds = np.zeros(6, dtype=np.float64)
            slot_lipschitz_max = 0.0

            meta_map = {(int(item["slot"]), int(item["d"])): item for item in (reg_slot_meta[r_idx] if r_idx < len(reg_slot_meta) else [])}

            for s in range(30):
                for d in range(6):
                    if slot_mask[r_idx, s, d] <= 0.5:
                        continue
                    g_sd = float(slot_gates[r_idx, s, d])
                    p_f = fam_probs[r_idx, s, d]
                    if g_sd < 1e-4:
                        continue
                    meta_item = meta_map.get((s, d))
                    if meta_item is not None:
                        for u_e, v_e in meta_item["edges"]:
                            edges.append((int(u_e), int(v_e)))
                        if meta_item["family"] == "T3_threshold":
                            c_v = float(slot_hc[r_idx, s, d])
                            th_v = float(slot_hth[r_idx, s, d])
                            s_v = float(slot_hs[r_idx, s, d])
                            left_lim = c_v * max(s_v * (th_v / s_v - 1e-9) - th_v, 0.0)
                            right_lim = c_v * max(s_v * (th_v / s_v + 1e-9) - th_v, 0.0)
                            cont_checks.append(bool(abs(left_lim) < 1e-6 and abs(right_lim) < 1e-5 and abs(c_v) > 0.05))
                    else:
                        # Fallback edge extraction directly from non-zero tensor entries
                        for k_i in range(6):
                            if abs(slot_lin[r_idx, s, 1 + k_i, d]) > 1e-7 or abs(slot_quad[r_idx, s, k_i, d]) > 1e-7:
                                edges.append((k_i, d))
                        if abs(slot_hc[r_idx, s, d]) > 1e-7:
                            edges.append((int(slot_hk[r_idx, s, d]), d))

                    w_t0_coeff = g_sd * (float(p_f[0]) + float(p_f[1]))
                    if w_t0_coeff > 1e-6:
                        if abs(slot_lin[r_idx, s, 0, d]) > 1e-10:
                            poly_slots_by_d[d] = poly_add(poly_slots_by_d[d], poly_scale(poly_const(float(slot_lin[r_idx, s, 0, d])), w_t0_coeff))
                        for k_i in range(6):
                            c_k = float(slot_lin[r_idx, s, 1 + k_i, d])
                            if abs(c_k) > 1e-10:
                                poly_slots_by_d[d] = poly_add(poly_slots_by_d[d], poly_scale(poly_var(k_i), w_t0_coeff * c_k))
                    w_t1_coeff = g_sd * float(p_f[1])
                    if w_t1_coeff > 1e-6:
                        for k_i in range(6):
                            c_q = float(slot_quad[r_idx, s, k_i, d])
                            if abs(c_q) > 1e-10:
                                poly_slots_by_d[d] = poly_add(poly_slots_by_d[d], poly_scale(basis_polys[7 + k_i], w_t1_coeff * c_q))
                    w_t2_coeff = g_sd * float(p_f[2])
                    if w_t2_coeff > 1e-6:
                        for p_i, (pi, pj) in enumerate(BILINEAR_PAIRS):
                            c_b = float(slot_bilin[r_idx, s, p_i, d])
                            if abs(c_b) > 1e-10:
                                poly_slots_by_d[d] = poly_add(
                                    poly_slots_by_d[d],
                                    poly_scale(poly_mul(poly_var(pi), poly_var(pj)), w_t2_coeff * c_b),
                                )
                    w_t3_coeff = g_sd * float(p_f[3])
                    if w_t3_coeff > 1e-6:
                        c_h = float(slot_hc[r_idx, s, d])
                        th_h = float(slot_hth[r_idx, s, d])
                        s_h = float(slot_hs[r_idx, s, d])
                        max_relu = max(0.0, s_h * 1.5 - th_h, -s_h * 1.5 - th_h)
                        t3_dim_bounds[d] += w_t3_coeff * abs(c_h) * max_relu
                        slot_lipschitz_max = max(slot_lipschitz_max, w_t3_coeff * abs(c_h))

            dag_checks.append(is_dag_acyclic(6, edges))

            has_inv = (inv_mask[r_idx] > 0.5) or (r_idx < len(reg_invs) and reg_invs[r_idx] is not None)
            if has_inv:
                w_inv = inv_proj[r_idx] if inv_mask[r_idx] > 0.5 else np.array(reg_invs[r_idx], dtype=np.float64)
                max_poly_bound = 0.0
                max_fourier_bound = 0.0
                for a in range(5):
                    w_a = bw0[a] + reg_deltas[r_idx, a]
                    fw_a = fw0[a] + freg_deltas[r_idx, a]
                    f_polys: List[Poly] = []
                    for d in range(6):
                        p_d: Poly = dict(poly_slots_by_d[d])
                        for b_idx in range(BASIS_DIM):
                            coeff = float(w_a[b_idx, d])
                            if abs(coeff) > 1e-10:
                                p_d = poly_add(p_d, poly_scale(basis_polys[b_idx], coeff))
                        f_polys.append(p_d)
                    diff_poly = compose_linear_invariant(w_inv, f_polys)
                    b_a = poly_box_abs_bound(diff_poly, 1.5)
                    if b_a > max_poly_bound:
                        max_poly_bound = b_a
                    f_proj = fw_a @ w_inv
                    fb_a = float(np.sum(np.abs(f_proj)))
                    if fb_a > max_fourier_bound:
                        max_fourier_bound = fb_a
                t3_inv_bound = float(np.sum(np.abs(w_inv) * t3_dim_bounds))
                full_map_bound = max_poly_bound + max_fourier_bound + t3_inv_bound
                inv_certs.append(
                    {
                        "regime_idx": r_idx,
                        "w": [round(float(x), 6) for x in w_inv],
                        "base_and_poly_slot_bound_inf": round(max_poly_bound, 10),
                        "fourier_trig_bound_inf": round(max_fourier_bound, 10),
                        "t3_slot_interval_bound": round(t3_inv_bound, 10),
                        "slot_lipschitz_max": round(slot_lipschitz_max, 8),
                        "full_map_residual_bound_inf": round(full_map_bound, 10),
                        "certified": bool(full_map_bound < 0.02 and max_poly_bound < 1e-3),
                    }
                )

    return {
        "invariant_certificates": inv_certs,
        "dag_acyclic_all": bool(all(dag_checks)) if dag_checks else True,
        "threshold_continuity_all": bool(all(cont_checks)) if cont_checks else True,
        "structural_soundness": bool((all(dag_checks) if dag_checks else True) and (all(cont_checks) if cont_checks else True)),
    }


def evaluate_suite_a_hard_v3(
    seed: int,
    env: SuiteAHardV3Environment,
    theorist: ColdStartTheoristV4,
    reloaded_net: ColdStartTheoryNetV4,
    planner: CrossRegimeSlotPlannerV4,
    formal_cert: Dict[str, Any],
) -> Dict[str, Any]:
    """Post-hoc Suite A-v3 evaluation running OOD, planning, and causal controls strictly on reloaded checkpoint."""
    cfg = env._cfg
    r1_regimes = [rm for rm in theorist.regime_models if any(10 <= e < 20 for e in rm["ep_indices"])]
    conf_hits = 0
    for p in cfg.r1_probes:
        matched_probe = False
        for rm in r1_regimes:
            dmap = rm["approved_slots"].get(p["a_probe"], {})
            rec = dmap.get(p["d"])
            if rec is None:
                continue
            win = rec["winner"]
            if win["family"] == p["family"] and win["d"] == p["d"]:
                if p["family"] == "T2_bilinear" and {win["i"], win["j"]} == {p["i"], p["j"]}:
                    matched_probe = True
                elif p["family"] == "T3_threshold" and win["k"] == p["i"] and win["s_dir"] == p["s_dir"]:
                    matched_probe = True
        conf_hits += int(matched_probe)
    conf_acc = float(conf_hits) / float(len(cfg.r1_probes))

    matched_laws = 0
    total_true_laws = 8
    r0_regs = [rm for rm in theorist.regime_models if any(0 <= e < 10 for e in rm["ep_indices"])]
    r0_inv_ok = False
    for rm in r0_regs:
        if rm["invariant"] is not None:
            if abs(float(np.dot(rm["invariant"]["w"], cfg.r0_w))) >= 0.96:
                r0_inv_ok = True
    matched_laws += int(r0_inv_ok) + conf_hits

    r2_regs = [rm for rm in theorist.regime_models if any(20 <= e < 30 for e in rm["ep_indices"])]
    l2 = cfg.r2_laws
    r2_t3_ok = False
    r2_t0_ok = False
    r2_t1_ok = False
    for rm in r2_regs:
        c_t3 = rm["approved_slots"].get(l2["a_t3"], {}).get(l2["d_t3"])
        if c_t3 is not None:
            w = c_t3["winner"]
            if w["family"] == "T3_threshold" and w["k"] == l2["k_t3"] and w["s_dir"] == l2["s_dir"] and abs(w["th"] - l2["th"]) <= 0.14:
                r2_t3_ok = True
        c_t0 = rm["approved_slots"].get(l2["a_t0"], {}).get(l2["d_t0"])
        if c_t0 is not None:
            w = c_t0["winner"]
            if w["family"] == "T0_linear" and w["k"] == l2["k_t0"] and np.sign(w["c"]) == np.sign(l2["c_t0"]):
                r2_t0_ok = True
        c_t1 = rm["approved_slots"].get(l2["a_t1"], {}).get(l2["d_t1"])
        if c_t1 is not None:
            w = c_t1["winner"]
            if w["family"] == "T1_low_order_basis" and w["k"] == l2["k_t1"]:
                r2_t1_ok = True
    matched_laws += int(r2_t3_ok) + int(r2_t0_ok) + int(r2_t1_ok)

    r3_regs = [rm for rm in theorist.regime_models if any(30 <= e < 40 for e in rm["ep_indices"])]
    ch = cfg.r3_chain
    s_c1 = 5 + 5 * ch["a0"] + ch["a1"]
    s_c2 = 5 + 5 * ch["a1"] + ch["a2"]
    r3_c1_ok = False
    r3_c2_ok = False
    for rm in r3_regs:
        c1 = rm["approved_slots"].get(s_c1, {}).get(ch["k1"])
        if c1 is not None:
            w = c1["winner"]
            if w["family"] == "T3_threshold" and w["k"] == ch["k0"] and abs(w["th"] - ch["th1"]) <= 0.14:
                r3_c1_ok = True
        c2 = rm["approved_slots"].get(s_c2, {}).get(ch["d_goal"])
        if c2 is not None:
            w = c2["winner"]
            if w["family"] == "T3_threshold" and w["k"] == ch["k1"] and abs(w["th"] - ch["th2"]) <= 0.14:
                r3_c2_ok = True
    matched_laws += int(r3_c1_ok) + int(r3_c2_ok)
    law_recall = float(matched_laws) / float(total_true_laws)

    total_app = 0
    false_app = 0
    for rm in theorist.regime_models:
        eps_set = set(rm["ep_indices"])
        in_r1 = bool(eps_set & set(range(10, 20)))
        in_r2 = bool(eps_set & set(range(20, 30)))
        in_r3 = bool(eps_set & set(range(30, 40)))
        for s, dmap in rm["approved_slots"].items():
            for d, rec in dmap.items():
                total_app += 1
                w = rec["winner"]
                valid_s = False
                if in_r1:
                    for p in cfg.r1_probes:
                        if s == p["a_probe"] and w["family"] == p["family"] and d == p["d"]:
                            valid_s = True
                        if s == p["a_unlock"] and d in (p["i"], p["j"]):
                            valid_s = True
                        if s == (5 + 5 * p["a_unlock"] + p["a_perturb"]) and d in (p["i"], p["j"]):
                            valid_s = True
                if in_r2 and s == l2["a_t3"] and w["family"] == "T3_threshold" and d == l2["d_t3"] and w["k"] == l2["k_t3"]:
                    valid_s = True
                if in_r2 and s == l2["a_t0"] and w["family"] == "T0_linear" and d == l2["d_t0"] and w["k"] == l2["k_t0"]:
                    valid_s = True
                if in_r2 and s == l2["a_t1"] and w["family"] == "T1_low_order_basis" and d == l2["d_t1"] and w["k"] == l2["k_t1"]:
                    valid_s = True
                if in_r3 and s == s_c1 and w["family"] == "T3_threshold" and d == ch["k1"] and w["k"] == ch["k0"]:
                    valid_s = True
                if in_r3 and s == s_c2 and w["family"] == "T3_threshold" and d == ch["d_goal"] and w["k"] == ch["k1"]:
                    valid_s = True
                if not valid_s:
                    false_app += 1
    fdr = float(false_app) / float(max(1, total_app)) if total_app > 0 else 0.0

    # Standalone checkpoint OOD evaluation on [-1.5, 1.5]^6
    rng_ood = np.random.default_rng(int(seed) + 819001)
    ood_sq_errs: List[float] = []
    with torch.no_grad():
        for reg_id in range(4):
            ep_mid = reg_id * 10 + 5
            r_idx = 0
            for idx_rm, rm in enumerate(theorist.regime_models):
                if ep_mid in rm["ep_indices"]:
                    r_idx = idx_rm
                    break
            n_reg = max(1, int(reloaded_net.hypothesis_gate_weights.active_regime_count.item()))
            rp = torch.zeros((1, n_reg), dtype=torch.float32)
            rp[0, min(r_idx, n_reg - 1)] = 1.0
            x_ood = rng_ood.uniform(-1.5, 1.5, size=(40, 6)).astype(np.float32)
            a_ood = rng_ood.integers(0, 5, size=40, dtype=np.int64)
            pa_ood = rng_ood.integers(-1, 5, size=40, dtype=np.int64)
            y_true = np.stack(
                [env.transition_noiseless(reg_id, x_ood[i], int(pa_ood[i]), int(a_ood[i])) for i in range(40)]
            )
            y_pred = reloaded_net.forward_step(
                torch.as_tensor(x_ood, dtype=torch.float32),
                torch.as_tensor(pa_ood, dtype=torch.long),
                torch.as_tensor(a_ood, dtype=torch.long),
                rp,
            ).numpy()
            ood_sq_errs.append(float(np.mean((y_pred - y_true) ** 2)))
    ood_mse = float(np.mean(ood_sq_errs))

    inv_proved = False
    for cert in formal_cert["invariant_certificates"]:
        if cert["certified"]:
            w_hat = np.array(cert["w"], dtype=np.float64)
            if abs(float(np.dot(w_hat, cfg.r0_w))) >= 0.96:
                inv_proved = True

    seq_cache = {rem: np.array(list(product(range(5), repeat=rem)), dtype=np.int64) for rem in (1, 2, 3, 4)}

    def _run_suite_a_planning(use_theories: bool = True) -> float:
        tasks = []
        r3_idx = max(0, len(theorist.regime_models) - 1)
        for idx_rm, rm in enumerate(theorist.regime_models):
            if 35 in rm["ep_indices"]:
                r3_idx = idx_rm
        r2_idx = 0
        for idx_rm, rm in enumerate(theorist.regime_models):
            if 25 in rm["ep_indices"]:
                r2_idx = idx_rm
        a_oth3 = [a for a in range(5) if a not in (ch["a0"], ch["a1"], ch["a2"])][0]
        for inst in range(6):
            x_init = np.zeros(6, dtype=np.float64)
            if inst % 2 == 0:
                x_init[ch["k0"]] = 0.35 + 0.05 * inst
                h = 3 if inst < 3 else 4
                seq_true = [ch["a0"], ch["a1"], ch["a2"]] if h == 3 else [ch["a0"], ch["a0"], ch["a1"], ch["a2"]]
            else:
                x_init[ch["k0"]] = 0.20 + 0.03 * inst
                x_init[ch["k1"]] = 0.35 + 0.05 * inst
                h = 3
                seq_true = [ch["a1"], ch["a2"], a_oth3]
            x_sim = x_init.copy()
            pa_sim = -1
            for act_s in seq_true:
                x_sim = env.transition_noiseless(3, x_sim, pa_sim, act_s)
                pa_sim = act_s
            tasks.append((3, r3_idx, x_init, h, ch["d_goal"], float(x_sim[ch["d_goal"]]), 0.15))
        a_oth2 = [a for a in range(5) if a not in (l2["a_t3"], l2["a_t0"], l2["a_t1"])][0]
        for inst in range(2):
            x_init = np.zeros(6, dtype=np.float64)
            x_init[l2["k_t3"]] = l2["s_dir"] * (l2["th"] + 0.55 + 0.1 * inst)
            seq2 = [l2["a_t3"], l2["a_t3"]] if inst == 0 else [l2["a_t3"], a_oth2]
            x_sim = env.transition_noiseless(2, x_init, -1, seq2[0])
            x_sim = env.transition_noiseless(2, x_sim, seq2[0], seq2[1])
            tasks.append((2, r2_idx, x_init, 2, l2["d_t3"], float(x_sim[l2["d_t3"]]), 0.15))

        successes = 0
        n_reg = max(1, int(reloaded_net.hypothesis_gate_weights.active_regime_count.item()))
        with torch.no_grad():
            for reg_id, r_idx, x_init, h, d_ax, goal, tol in tasks:
                x_cur = x_init.copy()
                pa_cur = -1
                rp_1 = torch.zeros((1, n_reg), dtype=torch.float32)
                rp_1[0, min(r_idx, n_reg - 1)] = 1.0
                for rem in range(h, 0, -1):
                    seqs = seq_cache[rem]
                    n_seq = len(seqs)
                    x_roll = torch.as_tensor(np.repeat(x_cur[None, :], n_seq, axis=0), dtype=torch.float32)
                    p_roll = torch.full((n_seq,), pa_cur, dtype=torch.long)
                    for col in range(rem):
                        act_col = torch.as_tensor(seqs[:, col], dtype=torch.long)
                        x_roll = reloaded_net.forward_step(
                            x_roll, p_roll, act_col, rp_1,
                            planning_union=False, use_theories=use_theories and planner._use_theories, clamp_rollout=True,
                        )
                        p_roll = act_col
                    best_i = int(np.argmin(np.abs(x_roll[:, d_ax].numpy() - goal)))
                    act_chosen = int(seqs[best_i, 0])
                    x_cur = env.transition_noiseless(reg_id, x_cur, pa_cur, act_chosen)
                    pa_cur = act_chosen
                if abs(float(x_cur[d_ax]) - goal) <= tol:
                    successes += 1
        return float(successes) / float(len(tasks))

    plan_sr = _run_suite_a_planning(use_theories=True)
    causal_a: Dict[str, float] = {}
    hooks = planner.make_causal_ablation_hooks()
    hooks["no_plan_use_theories"]()
    causal_a["no_plan_use_theories"] = _run_suite_a_planning(use_theories=False)
    hooks["remove_discovered_theories"]()
    causal_a["remove_discovered_theories"] = _run_suite_a_planning(use_theories=True)
    hooks["shuffle_discovered_theories"]()
    causal_a["shuffle_discovered_theories"] = _run_suite_a_planning(use_theories=True)
    planner.restore_clean_snapshot()

    sep_a = check_falsified_separation(theorist, reloaded_net=reloaded_net)
    return {
        "seed": int(seed),
        "confounded_discrimination_acc": round(conf_acc, 4),
        "law_family_recall": round(law_recall, 4),
        "false_discovery_rate": round(fdr, 4),
        "ood_counterfactual_mse": round(ood_mse, 6),
        "planning_success_rate": round(plan_sr, 4),
        "formal_invariant_proved": bool(inv_proved),
        "formal_structural_soundness": bool(formal_cert["structural_soundness"]),
        "formal_certificate": formal_cert,
        "causal_controls": {k: round(v, 4) for k, v in causal_a.items()},
        "falsification_audit": sep_a,
    }


def compute_suite_b_kstep_rollout_mse(
    seed: int,
    baseline_root: Path,
    planner: CrossRegimeSlotPlannerV4,
) -> Dict[str, float]:
    held_sess = BlindEnvSession(
        int(seed),
        baseline_root,
        schedule=(("old", 4), ("A", 4), ("B", 4), ("C", 4), ("ABC", 4)),
        episode_length=16,
        episode_seed_offset=500000,
    )
    errs: Dict[int, List[float]] = {k: [] for k in range(1, 6)}
    with torch.no_grad():
        for _ in range(held_sess.total_episodes):
            ep = held_sess.collect_episode(None)
            x_seq = np.vstack((ep.x0[None, :6], ep.outcomes))
            pa_arr = np.empty(16, dtype=np.int64)
            pa_arr[0] = -1
            pa_arr[1:] = ep.actions[:-1]
            rp_ep = planner._causal_regime_posterior(x_seq[:-1], ep.actions, pa_arr)
            for t in (0, 5, 10):
                src = int(ep.actions[t - 1]) if t > 0 else -1
                traj = planner.rollout_posterior_trajectory(x_seq[t], ep.actions[t:t + 5], src, rp_ep[t:t + 1])
                for k in range(1, 6):
                    errs[k].append(float(np.mean((traj[k - 1] - x_seq[t + k]) ** 2)))
    return {str(k): round(float(np.mean(errs[k])), 6) for k in range(1, 6)}


def run_single_unit(
    arm: str,
    seed: int,
    baseline_root: Path,
    artifacts_dir: Path,
    v09_ref: WorldModel,
    work_dir: Path,
    completed_units: int,
    total_units: int,
) -> Dict[str, Any]:
    flags = _arm_flags(arm)
    t_seed = perf_counter()
    report_research_progress(
        work_dir,
        stage="suite_a_start",
        arm=arm,
        seed=seed,
        completed_units=completed_units,
        total_units=total_units,
        step=0,
    )

    # --- Suite A-Hard-v3 ---
    env_a = SuiteAHardV3Environment(seed)
    th_a = ColdStartTheoristV4(
        v09_ref.net,
        seed,
        use_counterexample_memory=flags["use_counterexample_memory"],
        dselect_tail_refit=flags["dselect_tail_refit"],
        active_inquiry=flags["active_inquiry"],
        statistical_gating=flags["statistical_gating"],
    )
    for ep_idx in range(env_a.total_episodes):
        x0 = env_a.reset_episode()
        hist = initial(x0.copy())
        acts = np.zeros(env_a.episode_length, dtype=np.int64)
        outs = np.zeros((env_a.episode_length, 6), dtype=np.float32)
        for t in range(env_a.episode_length):
            act = th_a.select_action(hist, ep_idx, t)
            nxt = env_a.step(act)
            acts[t] = act
            outs[t] = nxt
            hist = advance(hist, act, nxt)
        th_a.record_episode(x0, acts, outs)
        if th_a.should_update_online(ep_idx):
            th_a.update_and_discover(finalize=False)
    th_a.update_and_discover(finalize=True)

    # Save Suite A checkpoint FIRST, then reload into fresh isolated ColdStartTheoryNetV4 for ALL evaluations
    ckpt_a_name = f"ckpt_suite_a_seed_{seed}_{arm}.pt"
    ckpt_a_path = artifacts_dir / ckpt_a_name
    fresh_net_a, loaded_a, ckpt_a_ok, _sep_a = save_and_reload_standalone_checkpoint(th_a, ckpt_a_path, v09_ref.net)
    planner_a = CrossRegimeSlotPlannerV4(fresh_net_a, seed)
    formal_cert_a = verify_formal_theories_full_map_v4(fresh_net_a, loaded_a, enabled=flags["statistical_gating"])
    res_a = evaluate_suite_a_hard_v3(seed, env_a, th_a, fresh_net_a, planner_a, formal_cert_a)

    report_research_progress(
        work_dir,
        stage="suite_b_start",
        arm=arm,
        seed=seed,
        completed_units=completed_units,
        total_units=total_units,
        step=1,
        metric_snapshot={
            "suite_a_fdr": res_a["false_discovery_rate"],
            "suite_a_conf_acc": res_a["confounded_discrimination_acc"],
        },
    )

    # --- Suite B BlindEnvSession ---
    sess_b = BlindEnvSession(int(seed), baseline_root, episode_seed_offset=0)
    th_b = ColdStartTheoristV4(
        v09_ref.net,
        seed + 13,
        use_counterexample_memory=flags["use_counterexample_memory"],
        dselect_tail_refit=flags["dselect_tail_refit"],
        active_inquiry=flags["active_inquiry"],
        statistical_gating=flags["statistical_gating"],
    )
    for ep_idx in range(sess_b.total_episodes):
        selector = (
            (lambda h, ei, tt, _th=th_b: _th.select_action(h, ei, tt))
            if flags["active_inquiry"]
            else None
        )
        ep = sess_b.collect_episode(selector)
        th_b.record_episode(ep.x0, ep.actions, ep.outcomes)
        if th_b.should_update_online(ep_idx):
            th_b.update_and_discover(finalize=False)
    th_b.update_and_discover(finalize=True)

    # Save Suite B checkpoint FIRST, then reload into fresh isolated ColdStartTheoryNetV4 for ALL evaluations
    ckpt_name = f"ckpt_seed_{seed}_{arm}.pt"
    ckpt_path = artifacts_dir / ckpt_name
    fresh_net_b, loaded_b, ckpt_b_ok, sep_b = save_and_reload_standalone_checkpoint(th_b, ckpt_path, v09_ref.net)
    planner_b = CrossRegimeSlotPlannerV4(fresh_net_b, seed + 13)

    k_mse = compute_suite_b_kstep_rollout_mse(seed, baseline_root, planner_b)
    hooks = planner_b.make_causal_ablation_hooks() if arm == "c14_edison_refutation_pruning_full" else None
    eval_b = evaluate_blind_learner(
        seed=int(seed),
        baseline_root=baseline_root,
        predict_batch_fn=planner_b.predict_batch,
        rollout_seq_fn=planner_b.rollout_union_planning_seq,
        discovered_specs=loaded_b["discovered_specs"],
        discovered_slots=loaded_b["discovered_slots"],
        gate_events=th_b.gate_events,
        causal_ablation_hooks=hooks,
    )
    planner_b.restore_clean_snapshot()

    ckpt_ok = bool(ckpt_a_ok and ckpt_b_ok)
    perturb_res = run_forward_perturbation_audits(fresh_net_b, seed + 13)
    grad_audit = compute_seed_gradient_audit(th_b.pre_snapshots, fresh_net_b)
    seed_wall_s = round(perf_counter() - t_seed, 3)

    seed_json_name = f"seed_{seed}_{arm}.json"
    seed_json_path = artifacts_dir / seed_json_name
    seed_doc = {
        "seed": int(seed),
        "arm": arm,
        "wall_seconds_total": seed_wall_s,
        "suite_a": res_a,
        "suite_b": eval_b,
        "k_step_rollout_mse": k_mse,
        "checkpoint_only_inference_verified": bool(ckpt_ok),
        "falsification_audit_b": sep_b,
        "perturbations": perturb_res,
        "gradient_ownership_audit": grad_audit,
    }
    seed_json_path.write_text(json.dumps(seed_doc, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    disc = eval_b["discovery"]
    plan = eval_b["planning"]
    ci = eval_b.get("causal_interventions", {})
    m_names = disc.get("matched_names", [])
    a_rec = 1.0 if "A" in m_names else 0.0
    sb_row = {
        "seed": int(seed),
        "wall_seconds_total": seed_wall_s,
        "recall": disc["recall"],
        "A_recall": float(a_rec),
        "precision": disc["precision"],
        "slot_recall": disc["slot_recall"],
        "slot_precision": disc["slot_precision"],
        "non_old_recall": disc["non_old_recall"],
        "false_slot_approval_rate": disc["false_slot_approval_rate"],
        "mean_eval_mse": eval_b["mean_eval_mse"],
        "k_step_rollout_mse": k_mse,
        "eligible_plans": plan["eligible_plans"],
        "eligible_success_rate": plan["eligible_success_rate"],
        "mean_eligible_error": plan["mean_eligible_error"],
        "mean_eligible_oracle_gap": plan["mean_eligible_oracle_gap"],
        "unreachable_false_positives": plan["unreachable_false_positives"],
        "matched_names": m_names,
        "causal_interventions": ci,
        "checkpoint_only_inference_verified": bool(ckpt_ok),
        "falsification_audit_b": sep_b,
        **perturb_res,
    }

    return {
        "suite_a_row": res_a,
        "suite_b_row": sb_row,
        "grad_audit": grad_audit,
        "wall_seconds": seed_wall_s,
        "ckpt_a_name": ckpt_a_name,
        "ckpt_name": ckpt_name,
        "seed_json_name": seed_json_name,
    }


def aggregate_arm_results(
    arm: str,
    unit_results: Sequence[Dict[str, Any]],
    artifacts_dir: Path,
) -> Dict[str, Any]:
    suite_a_rows = [u["suite_a_row"] for u in unit_results]
    suite_b_rows = [u["suite_b_row"] for u in unit_results]
    seed_audits = [u["grad_audit"] for u in unit_results]
    wall_s = round(sum(float(u["wall_seconds"]) for u in unit_results), 3)

    manifest: Dict[str, str] = {}
    raw_artifacts: Dict[str, str] = {}
    for u in unit_results:
        for fname in (u["ckpt_a_name"], u["ckpt_name"], u["seed_json_name"]):
            fp = artifacts_dir / fname
            manifest[fname] = sha256_file(fp)
            raw_artifacts[fname] = str(fp)

    k_agg = {
        str(k): round(float(np.mean([r["k_step_rollout_mse"][str(k)] for r in suite_b_rows])), 6)
        for k in range(1, 6)
    }
    arm_grad_audit = deepcopy(seed_audits[0])
    arm_grad_audit["contract_satisfied"] = bool(all(sa["contract_satisfied"] for sa in seed_audits))
    for mod_name in arm_grad_audit["modules"]:
        arm_grad_audit["modules"][mod_name]["max_abs_delta"] = max(
            sa["modules"][mod_name]["max_abs_delta"] for sa in seed_audits
        )

    fals_a_cnt = sum(int(r["falsification_audit"]["falsified_archived_count"]) for r in suite_a_rows)
    rev_a_cnt = sum(int(r["falsification_audit"]["revisions_count"]) for r in suite_a_rows)
    fals_b_cnt = sum(int(r["falsification_audit_b"]["falsified_archived_count"]) for r in suite_b_rows)
    rev_b_cnt = sum(int(r["falsification_audit_b"]["revisions_count"]) for r in suite_b_rows)
    leak_app_cnt = (
        sum(int(r["falsification_audit"]["falsified_leak_into_approved_count"]) for r in suite_a_rows)
        + sum(int(r["falsification_audit_b"]["falsified_leak_into_approved_count"]) for r in suite_b_rows)
    )
    leak_ckpt_cnt = (
        sum(int(r["falsification_audit"]["falsified_leak_into_checkpoint_count"]) for r in suite_a_rows)
        + sum(int(r["falsification_audit_b"]["falsified_leak_into_checkpoint_count"]) for r in suite_b_rows)
    )
    sep_ok = bool(
        all(r["falsification_audit"]["separation_verified"] for r in suite_a_rows)
        and all(r["falsification_audit_b"]["separation_verified"] for r in suite_b_rows)
    )

    out: Dict[str, Any] = {
        "ablation": arm,
        "seeds": len(unit_results),
        "wall_seconds_total": wall_s,
        "mean_wall_seconds": round(wall_s / max(1, len(unit_results)), 3),
        "suite_a_mean_confounded_discrimination_acc": round(float(np.mean([r["confounded_discrimination_acc"] for r in suite_a_rows])), 4),
        "suite_a_mean_law_family_recall": round(float(np.mean([r["law_family_recall"] for r in suite_a_rows])), 4),
        "suite_a_mean_false_discovery_rate": round(float(np.mean([r["false_discovery_rate"] for r in suite_a_rows])), 4),
        "suite_a_mean_ood_counterfactual_mse": round(float(np.mean([r["ood_counterfactual_mse"] for r in suite_a_rows])), 6),
        "suite_a_mean_planning_success_rate": round(float(np.mean([r["planning_success_rate"] for r in suite_a_rows])), 4),
        "formal_invariant_proof_rate": round(float(np.mean([float(r["formal_invariant_proved"]) for r in suite_a_rows])), 4),
        "formal_structural_soundness_rate": round(float(np.mean([float(r["formal_structural_soundness"]) for r in suite_a_rows])), 4),
        "suite_a_causal_no_plan_planning_success_rate": round(float(np.mean([r["causal_controls"]["no_plan_use_theories"] for r in suite_a_rows])), 4),
        "suite_a_causal_remove_planning_success_rate": round(float(np.mean([r["causal_controls"]["remove_discovered_theories"] for r in suite_a_rows])), 4),
        "suite_a_causal_shuffle_planning_success_rate": round(float(np.mean([r["causal_controls"]["shuffle_discovered_theories"] for r in suite_a_rows])), 4),
        "suite_a_total_falsified_archived": int(fals_a_cnt),
        "suite_a_revisions_count": int(rev_a_cnt),
        "suite_a_per_seed": suite_a_rows,
        "mean_recall": round(float(np.mean([r["recall"] for r in suite_b_rows])), 4),
        "mean_A_recall": round(float(np.mean([r["A_recall"] for r in suite_b_rows])), 4),
        "mean_precision": round(float(np.mean([r["precision"] for r in suite_b_rows])), 4),
        "mean_slot_recall": round(float(np.mean([r["slot_recall"] for r in suite_b_rows])), 4),
        "mean_slot_precision": round(float(np.mean([r["slot_precision"] for r in suite_b_rows])), 4),
        "mean_non_old_recall": round(float(np.mean([r["non_old_recall"] for r in suite_b_rows])), 4),
        "mean_false_slot_approval_rate": round(float(np.mean([r["false_slot_approval_rate"] for r in suite_b_rows])), 4),
        "mean_eval_mse": round(float(np.mean([r["mean_eval_mse"] for r in suite_b_rows])), 6),
        "k_step_rollout_mse": k_agg,
        "mean_eligible_success_rate": round(float(np.mean([r["eligible_success_rate"] for r in suite_b_rows])), 4),
        "mean_eligible_error": round(float(np.mean([r["mean_eligible_error"] for r in suite_b_rows])), 6),
        "mean_eligible_oracle_gap": round(float(np.mean([r["mean_eligible_oracle_gap"] for r in suite_b_rows])), 6),
        "total_unreachable_false_positives": int(sum(r["unreachable_false_positives"] for r in suite_b_rows)),
        "suite_b_total_falsified_archived": int(fals_b_cnt),
        "suite_b_revisions_count": int(rev_b_cnt),
        "falsified_leak_into_approved_count": int(leak_app_cnt),
        "falsified_leak_into_checkpoint_count": int(leak_ckpt_cnt),
        "falsified_memory_separation_verified": sep_ok,
        "suite_b_per_seed": suite_b_rows,
        "checkpoint_only_inference_verified": bool(all(r["checkpoint_only_inference_verified"] for r in suite_b_rows)),
        "forward_usage_perturbation_all_passed": bool(all(r["forward_usage_perturbation_passed"] for r in suite_b_rows)),
        "v09_ref_zero_forward_dependency_passed": bool(all(r["v09_ref_zero_forward_dependency_passed"] for r in suite_b_rows)),
        "gradient_ownership_audit": arm_grad_audit,
        "_manifest": manifest,
        "_raw_artifacts": raw_artifacts,
    }
    if arm == "c14_edison_refutation_pruning_full":
        out["causal_no_plan_eligible_success_rate"] = round(
            float(np.mean([r["causal_interventions"]["no_plan_use_theories"]["eligible_successes"] / max(1, r["causal_interventions"]["no_plan_use_theories"]["eligible_total"]) for r in suite_b_rows])),
            4,
        )
        out["causal_remove_eligible_success_rate"] = round(
            float(np.mean([r["causal_interventions"]["remove_discovered_theories"]["eligible_successes"] / max(1, r["causal_interventions"]["remove_discovered_theories"]["eligible_total"]) for r in suite_b_rows])),
            4,
        )
        out["causal_shuffle_eligible_success_rate"] = round(
            float(np.mean([r["causal_interventions"]["shuffle_discovered_theories"]["eligible_successes"] / max(1, r["causal_interventions"]["shuffle_discovered_theories"]["eligible_total"]) for r in suite_b_rows])),
            4,
        )
        out["causal_no_plan_eligible_error"] = round(
            float(np.mean([r["causal_interventions"]["no_plan_use_theories"].get("mean_eligible_error", 0.0) for r in suite_b_rows])),
            6,
        )
        out["causal_remove_eligible_error"] = round(
            float(np.mean([r["causal_interventions"]["remove_discovered_theories"].get("mean_eligible_error", 0.0) for r in suite_b_rows])),
            6,
        )
        out["causal_shuffle_eligible_error"] = round(
            float(np.mean([r["causal_interventions"]["shuffle_discovered_theories"].get("mean_eligible_error", 0.0) for r in suite_b_rows])),
            6,
        )
    return out


def main() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    input_path = Path(sys.argv[1]).resolve()
    expected_sha = sys.argv[2]
    artifacts_dir = Path(sys.argv[3]).resolve()
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path.cwd()

    raw_bytes = input_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha != expected_sha:
        raise RuntimeError(f"INTEGRITY_FAILURE:input_sha256_mismatch:{actual_sha}!={expected_sha}")
    inp = json.loads(raw_bytes.decode("utf-8-sig"))

    dev_seeds = [int(s) for s in inp["dev_seeds"]]
    excluded_conf = {int(s) for s in inp.get("excluded_confirmation_seeds", [])} | set(FROZEN_V101_CONFIRMATION_SEEDS)
    assert_seeds_disjoint_from_frozen(dev_seeds)
    if set(dev_seeds) & excluded_conf:
        raise RuntimeError("FORBIDDEN_OPERATION:dev_seeds_overlap_excluded_confirmation_seeds")

    baseline_root = Path(inp["baseline_root"]).resolve()
    v09_ref = build_v09_reference_model(baseline_root)

    source_sha = (
        hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        if ("__file__" in globals() and Path(__file__).is_file())
        else "inline"
    )
    store = UnitCheckpointStore(artifacts_dir)
    total_units = len(ARMS) * len(dev_seeds)
    completed_units = 0

    total_t0 = perf_counter()
    ablations: Dict[str, Any] = {}
    checkpoint_manifest: Dict[str, str] = {}
    raw_artifacts: Dict[str, str] = {}

    for arm in ARMS:
        unit_results: List[Dict[str, Any]] = []
        for seed in dev_seeds:
            init_sig = f"c14_seed:{seed}_arm:{arm}"
            cached = store.load_verified_unit(
                arm=arm,
                seed=seed,
                input_sha256=actual_sha,
                source_sha256=source_sha,
                init_signature=init_sig,
            )
            if cached is not None:
                unit_res = cached["result"]
                completed_units += 1
                report_research_progress(
                    work_dir,
                    stage="unit_resumed",
                    arm=arm,
                    seed=seed,
                    completed_units=completed_units,
                    total_units=total_units,
                    step=completed_units,
                    metric_snapshot={"resumed": True},
                )
            else:
                unit_res = run_single_unit(
                    arm=arm,
                    seed=seed,
                    baseline_root=baseline_root,
                    artifacts_dir=artifacts_dir,
                    v09_ref=v09_ref,
                    work_dir=work_dir,
                    completed_units=completed_units,
                    total_units=total_units,
                )
                ckpt_a_p = artifacts_dir / unit_res["ckpt_a_name"]
                ckpt_p = artifacts_dir / unit_res["ckpt_name"]
                seed_p = artifacts_dir / unit_res["seed_json_name"]
                store.save_completed_unit(
                    arm=arm,
                    seed=seed,
                    input_sha256=actual_sha,
                    source_sha256=source_sha,
                    init_signature=init_sig,
                    result=unit_res,
                    artifact_paths=[ckpt_a_p, ckpt_p, seed_p],
                    elapsed_seconds=float(unit_res["wall_seconds"]),
                )
                completed_units += 1
                report_research_progress(
                    work_dir,
                    stage="unit_completed",
                    arm=arm,
                    seed=seed,
                    completed_units=completed_units,
                    total_units=total_units,
                    step=completed_units,
                    metric_snapshot={
                        "suite_a_fdr": unit_res["suite_a_row"]["false_discovery_rate"],
                        "suite_b_recall": unit_res["suite_b_row"]["recall"],
                        "suite_b_fsr": unit_res["suite_b_row"]["false_slot_approval_rate"],
                    },
                )
            unit_results.append(unit_res)

        res = aggregate_arm_results(arm, unit_results, artifacts_dir)
        checkpoint_manifest.update(res.pop("_manifest", {}))
        raw_artifacts.update(res.pop("_raw_artifacts", {}))
        ablations[arm] = res

    wall_total = round(perf_counter() - total_t0, 3)
    prim = ablations["c14_edison_refutation_pruning_full"]
    drefit = ablations["c14_dselect_tail_refit_control"]
    no_ce = ablations["c14_no_counterexample_memory_ablation"]
    pass_arm = ablations["c14_passive_inquiry_control"]
    neg_arm = ablations["all_pairs_ungated_control"]

    active_vs_passive_gain = round(
        prim["suite_a_mean_confounded_discrimination_acc"] - pass_arm["suite_a_mean_confounded_discrimination_acc"],
        4,
    )
    fdr_red_drefit = round(drefit["suite_a_mean_false_discovery_rate"] - prim["suite_a_mean_false_discovery_rate"], 4)
    fsr_red_drefit = round(drefit["mean_false_slot_approval_rate"] - prim["mean_false_slot_approval_rate"], 4)
    fdr_red_no_ce = round(no_ce["suite_a_mean_false_discovery_rate"] - prim["suite_a_mean_false_discovery_rate"], 4)
    fsr_red_no_ce = round(no_ce["mean_false_slot_approval_rate"] - prim["mean_false_slot_approval_rate"], 4)
    disc_gain_no_ce = round(
        prim["suite_a_mean_confounded_discrimination_acc"] - no_ce["suite_a_mean_confounded_discrimination_acc"],
        4,
    )
    v09_all_cold = bool(all(ablations[a]["v09_ref_zero_forward_dependency_passed"] for a in ARMS))
    ckpt_all = bool(all(ablations[a]["checkpoint_only_inference_verified"] for a in ARMS))
    perturb_all = bool(all(ablations[a]["forward_usage_perturbation_all_passed"] for a in ARMS))
    grad_all = bool(all(ablations[a]["gradient_ownership_audit"]["contract_satisfied"] for a in ARMS))
    sep_all = bool(all(ablations[a]["falsified_memory_separation_verified"] for a in ARMS))

    arm_comp: Dict[str, Any] = {}
    for arm_name in ARMS:
        a_doc = ablations[arm_name]
        arm_comp[arm_name] = {
            "wall_seconds_total": a_doc["wall_seconds_total"],
            "mean_recall": a_doc["mean_recall"],
            "mean_A_recall": a_doc["mean_A_recall"],
            "mean_false_slot_approval_rate": a_doc["mean_false_slot_approval_rate"],
            "mean_eval_mse": a_doc["mean_eval_mse"],
            "k_step_rollout_mse": a_doc["k_step_rollout_mse"],
            "mean_eligible_success_rate": a_doc["mean_eligible_success_rate"],
            "mean_eligible_error": a_doc["mean_eligible_error"],
            "suite_a_confounded_acc": a_doc["suite_a_mean_confounded_discrimination_acc"],
            "suite_a_law_family_recall": a_doc["suite_a_mean_law_family_recall"],
            "suite_a_fdr": a_doc["suite_a_mean_false_discovery_rate"],
            "suite_a_planning_success_rate": a_doc["suite_a_mean_planning_success_rate"],
            "formal_invariant_proof_rate": a_doc["formal_invariant_proof_rate"],
            "formal_structural_soundness_rate": a_doc["formal_structural_soundness_rate"],
        }

    metrics: Dict[str, Any] = {
        "ablation": "c14_edison_refutation_pruning_full",
        "seeds": len(dev_seeds),
        "mean_wall_seconds": round(wall_total / max(1, len(dev_seeds)), 3),
        "wall_seconds_total": wall_total,
        "suite_a_mean_confounded_discrimination_acc": prim["suite_a_mean_confounded_discrimination_acc"],
        "mean_confounded_discrimination_acc": prim["suite_a_mean_confounded_discrimination_acc"],
        "active_vs_passive_discrimination_gain": active_vs_passive_gain,
        "suite_a_mean_law_family_recall": prim["suite_a_mean_law_family_recall"],
        "mean_law_family_recall": prim["suite_a_mean_law_family_recall"],
        "suite_a_mean_false_discovery_rate": prim["suite_a_mean_false_discovery_rate"],
        "mean_false_discovery_rate": prim["suite_a_mean_false_discovery_rate"],
        "suite_a_mean_ood_counterfactual_mse": prim["suite_a_mean_ood_counterfactual_mse"],
        "mean_ood_counterfactual_mse": prim["suite_a_mean_ood_counterfactual_mse"],
        "suite_a_mean_planning_success_rate": prim["suite_a_mean_planning_success_rate"],
        "mean_planning_success_rate": prim["suite_a_mean_planning_success_rate"],
        "formal_invariant_proof_rate": prim["formal_invariant_proof_rate"],
        "formal_structural_soundness_rate": prim["formal_structural_soundness_rate"],
        "suite_a_causal_no_plan_planning_success_rate": prim["suite_a_causal_no_plan_planning_success_rate"],
        "suite_a_causal_remove_planning_success_rate": prim["suite_a_causal_remove_planning_success_rate"],
        "suite_a_causal_shuffle_planning_success_rate": prim["suite_a_causal_shuffle_planning_success_rate"],
        "negative_control_suite_a_fdr": neg_arm["suite_a_mean_false_discovery_rate"],
        "negative_control_suite_b_false_slot_approval_rate": neg_arm["mean_false_slot_approval_rate"],
        "dselect_tail_refit_suite_a_fdr": drefit["suite_a_mean_false_discovery_rate"],
        "dselect_tail_refit_suite_b_false_slot_approval_rate": drefit["mean_false_slot_approval_rate"],
        "fdr_reduction_vs_dselect_tail_refit": fdr_red_drefit,
        "fsr_reduction_vs_dselect_tail_refit": fsr_red_drefit,
        "no_counterexample_suite_a_fdr": no_ce["suite_a_mean_false_discovery_rate"],
        "no_counterexample_suite_b_false_slot_approval_rate": no_ce["mean_false_slot_approval_rate"],
        "no_counterexample_suite_a_confounded_acc": no_ce["suite_a_mean_confounded_discrimination_acc"],
        "fdr_reduction_vs_no_ce": fdr_red_no_ce,
        "fsr_reduction_vs_no_ce": fsr_red_no_ce,
        "discrimination_gain_vs_no_ce": disc_gain_no_ce,
        "suite_a_total_falsified_archived": prim["suite_a_total_falsified_archived"],
        "suite_a_revisions_count": prim["suite_a_revisions_count"],
        "suite_b_total_falsified_archived": prim["suite_b_total_falsified_archived"],
        "suite_b_revisions_count": prim["suite_b_revisions_count"],
        "falsified_leak_into_approved_count": prim["falsified_leak_into_approved_count"],
        "falsified_leak_into_checkpoint_count": prim["falsified_leak_into_checkpoint_count"],
        "falsified_memory_separation_all_passed": sep_all,
        "mean_recall": prim["mean_recall"],
        "mean_A_recall": prim["mean_A_recall"],
        "mean_precision": prim["mean_precision"],
        "mean_slot_recall": prim["mean_slot_recall"],
        "mean_slot_precision": prim["mean_slot_precision"],
        "mean_non_old_recall": prim["mean_non_old_recall"],
        "mean_false_slot_approval_rate": prim["mean_false_slot_approval_rate"],
        "mean_eval_mse": prim["mean_eval_mse"],
        "k_step_rollout_mse": prim["k_step_rollout_mse"],
        "mean_eligible_success_rate": prim["mean_eligible_success_rate"],
        "mean_eligible_error": prim["mean_eligible_error"],
        "mean_eligible_oracle_gap": prim["mean_eligible_oracle_gap"],
        "total_unreachable_false_positives": prim["total_unreachable_false_positives"],
        "causal_no_plan_eligible_success_rate": prim["causal_no_plan_eligible_success_rate"],
        "causal_remove_eligible_success_rate": prim["causal_remove_eligible_success_rate"],
        "causal_shuffle_eligible_success_rate": prim["causal_shuffle_eligible_success_rate"],
        "causal_no_plan_eligible_error": prim["causal_no_plan_eligible_error"],
        "causal_remove_eligible_error": prim["causal_remove_eligible_error"],
        "causal_shuffle_eligible_error": prim["causal_shuffle_eligible_error"],
        "v09_ref_zero_forward_dependency_all_cold_start_passed": v09_all_cold,
        "checkpoint_only_inference_verified": ckpt_all,
        "forward_usage_perturbation_all_passed": perturb_all,
        "gradient_ownership_all_arms_satisfied": grad_all,
        "arm_comparison": arm_comp,
        "passive_inquiry_suite_a_confounded_acc": pass_arm["suite_a_mean_confounded_discrimination_acc"],
        "passive_inquiry_mean_recall": pass_arm["mean_recall"],
        "passive_inquiry_mean_eligible_success_rate": pass_arm["mean_eligible_success_rate"],
    }

    empirical_metrics = {
        "suite_a": {
            "mean_confounded_discrimination_acc": prim["suite_a_mean_confounded_discrimination_acc"],
            "active_vs_passive_discrimination_gain": active_vs_passive_gain,
            "mean_law_family_recall": prim["suite_a_mean_law_family_recall"],
            "mean_false_discovery_rate": prim["suite_a_mean_false_discovery_rate"],
            "mean_ood_counterfactual_mse": prim["suite_a_mean_ood_counterfactual_mse"],
            "mean_planning_success_rate": prim["suite_a_mean_planning_success_rate"],
            "causal_controls": {
                "no_plan_use_theories": prim["suite_a_causal_no_plan_planning_success_rate"],
                "remove_discovered_theories": prim["suite_a_causal_remove_planning_success_rate"],
                "shuffle_discovered_theories": prim["suite_a_causal_shuffle_planning_success_rate"],
            },
        },
        "suite_b": {
            "mean_recall": prim["mean_recall"],
            "mean_A_recall": prim["mean_A_recall"],
            "mean_precision": prim["mean_precision"],
            "mean_false_slot_approval_rate": prim["mean_false_slot_approval_rate"],
            "mean_eval_mse": prim["mean_eval_mse"],
            "k_step_rollout_mse": prim["k_step_rollout_mse"],
            "mean_eligible_success_rate": prim["mean_eligible_success_rate"],
            "mean_eligible_error": prim["mean_eligible_error"],
            "causal_controls": {
                "no_plan_use_theories": prim["causal_no_plan_eligible_success_rate"],
                "remove_discovered_theories": prim["causal_remove_eligible_success_rate"],
                "shuffle_discovered_theories": prim["causal_shuffle_eligible_success_rate"],
            },
        },
    }

    formal_certs_per_seed = [
        {
            "seed": r["seed"],
            "formal_invariant_proved": r["formal_invariant_proved"],
            "formal_structural_soundness": r["formal_structural_soundness"],
            "certificate": r["formal_certificate"],
        }
        for r in prim["suite_a_per_seed"]
    ]
    all_res_inf = [
        c["full_map_residual_bound_inf"]
        for r in prim["suite_a_per_seed"]
        for c in r["formal_certificate"]["invariant_certificates"]
    ]
    formal_verification_metrics = {
        "formal_invariant_proof_rate": prim["formal_invariant_proof_rate"],
        "formal_structural_soundness_rate": prim["formal_structural_soundness_rate"],
        "max_full_map_invariant_bound_inf": round(float(max(all_res_inf)) if all_res_inf else 0.0, 10),
        "dag_acyclicity_verified_rate": round(
            float(np.mean([float(r["formal_certificate"]["dag_acyclic_all"]) for r in prim["suite_a_per_seed"]])),
            4,
        ),
        "threshold_continuity_verified_rate": round(
            float(np.mean([float(r["formal_certificate"]["threshold_continuity_all"]) for r in prim["suite_a_per_seed"]])),
            4,
        ),
        "per_seed_certificates": formal_certs_per_seed,
    }

    information_flow_audit = {
        "data": {"clean": True, "details": "ColdStartTheoristV4 consumes strictly blind numeric (x_t, a_t, x_{t+1}) streams from BlindEnvSession and SuiteAHardV3Environment; zero oracle specs, phase boundaries, or world constants enter Core."},
        "prompts": {"clean": True, "details": "No world formulas, phase schedules, decoupling sequences, true axes, or true thresholds appear in any Core prompt or learner context."},
        "teacher_signals": {"clean": True, "details": "external_knowledge_transfer=false; zero external-agent solved theories or teacher labels injected into any Core path."},
        "rewards": {"clean": True, "details": "BalancedCrucialInquiryV4 uses internal balanced-pair (prev_a, a) visitation quota, unfalsified crucial-experiment divergence, and counterexample-uncertainty bonus only; zero oracle reward leakage."},
        "model_initialization": {"clean": True, "details": "All 5 arms initialize ColdStartTheoryNetV4 from cold-start episode-0 state with frozen FixedOrthogonalBasisV2; v09_sparse_backbone_ref verified 0.0 forward dependency by perturbation."},
        "memory": {"clean": True, "details": "Each seed runs independently from episode 0 with empty episodic memory, empty ApprovedTheoryBase, and empty seg_key-consistent FalsifiedCounterexampleMemory; zero cross-seed or cross-cycle checkpoint reuse."},
        "training_loss": {"clean": True, "details": "Pure symbolic closed-form Huber ridge (Chebyshev + blind multi-scale Fourier screening) + episode-clustered Student-t + vectorized B=100 contrastive permutation BH-FDR (q=0.05) + delta_R2>=0.15 + sequential-vs-action floor + D_confirm counterexample invariance pruning (zero D_select tail refit on primary arm)."},
        "evaluation_path": {"clean": True, "details": "Standalone ckpt_seed_*.pt checkpoints are saved first and reloaded into fresh isolated ColdStartTheoryNetV4 instances under torch.no_grad() for evaluate_blind_learner, SuiteA-Hard-v3 OOD/planning, verify_formal_theories_full_map_v4, and post-hoc causal controls."},
    }

    empirical_vs_formal_audit = {
        "verification_domain": "HYBRID",
        "formal_verified_by_axioms": True,
        "empirical_verified_by_independent_observation": True,
        "environment_causal_experiment_performed": True,
        "internal_model_causal_intervention_performed": True,
        "formal_proof_establishes_empirical_law": False,
        "details": "Formal full-map verification composes F_cheb + F_fourier + F_slots via symbolic 70-term polynomial bounds and exact analytical trigonometric |sin|<=1, |cos|<=1 interval bounds over [-1.5, 1.5]^6 with strict u!=v Kahn DAG acyclicity strictly from reloaded checkpoints; empirical evaluation runs held-out SuiteA-Hard-v3 OOD/planning and sealed Suite B BlindEnvSession; BalancedCrucialInquiryV4 intervenes in the environment and causal hooks intervene in the reloaded model.",
    }

    discovery_provenance_audit = {
        "independent_core_discovery_eligible": False,
        "human_specified_prior": "Frozen 70-term Chebyshev basis, generic blind multi-scale Fourier dictionary (m=1..6, zero world frequencies), T0-T4 law templates, blind CUSUM/BIC segmentation, episode-clustered Student-t + vectorized B=100 contrastive permutation BH-FDR (q=0.05) + delta_R2>=0.15, seg_key-consistent FalsifiedCounterexampleMemory pruning rules, BalancedCrucialInquiryV4, CrossRegimeSlotPlannerV4, and full-map symbolic+trigonometric verifier rules.",
        "external_research_agent": "EXTERNAL_RESEARCH_AGENT authored Cycle 14 H-P18-C14-ZERO-ORACLE-REFUTATION-PRUNING-AND-BALANCED-INQUIRY-V2, honest 3-step keyed-lock SuiteA-Hard-v3, 5-arm shared-codebase ablation matrix, gradient ownership contract, and falsifiers prior to blind execution.",
        "protomind_core_generated": "Per-seed runtime-inferred BIC changepoints, adaptive LOPO/LOAO Fourier+Chebyshev base weights, approved T0-T4 slot specs in ApprovedTheoryBase, seg_key-consistent falsified signatures and counterexamples in FalsifiedCounterexampleMemory, regime posteriors, full-map proof certificates, and saved ckpt_seed_*.pt checkpoints generated autonomously from blind streams.",
        "evaluator_only": "BlindEnvSession BlindWorldSpec, suite(seed) tasks, and _SuiteAHardV3WorldConfig hidden configs strictly firewalled inside post-hoc evaluators.",
    }

    output = {
        "input_sha256": actual_sha,
        "metrics": metrics,
        "empirical_metrics": empirical_metrics,
        "formal_verification_metrics": formal_verification_metrics,
        "ablations": ablations,
        "gradient_ownership_audit": prim["gradient_ownership_audit"],
        "information_flow_audit": information_flow_audit,
        "empirical_vs_formal_audit": empirical_vs_formal_audit,
        "discovery_provenance_audit": discovery_provenance_audit,
        "checkpoint_manifest": checkpoint_manifest,
        "raw_artifacts": raw_artifacts,
    }
    print(json.dumps(output, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

CRITICAL: You are NEVER given Executor numerical results. Independently verify invariants (zero oracle leakage, disjoint seeds, gradient_ownership_contract) from raw input JSON and output verdict VERIFIED_RESEARCH, PARTIAL_VERIFIED_BUDGET_EXCEEDED, INCOMPLETE_TIMEOUT, or REJECTED (NEVER emit VERIFIED_RESEARCH if execution exceeded its preregistered budget, was a diagnostic over-budget run, timed out, or only partial arms could be verified).
