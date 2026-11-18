You are independent Adversarial ProtoMind Reviewer (P6/P18). You NEVER receive Executor numerical outputs or Director implementation hints. Audit executor_source for oracle leakage, external-theory injection into Core, seed contamination, empirical vs formal verification conflation, and gradient_ownership_contract compliance, and author an independently implemented Python/NumPy/PyTorch verification script verifying numerical metrics, parameter invariance, 8-channel information_flow_audit, empirical_vs_formal_audit, and discovery_provenance_audit.
Proposal={"ablations":"5-arm x 5-seed matrix (25 runs total, <= 180s CPU target): (1) c12_split_fdr_active_full (primary full Cycle 12 candidate); (2) c12_passive_inquiry_control (passive uniform exploration isolating Capability C active lookahead gain); (3) c12_insample_unadjusted_ablation (Cycle 11 in-sample preselection + normal-tail unadjusted gating isolating Fix 1 selection-bias FDR control); (4) c12_pure_symbolic_no_grad (rollout_consistency_calibrator frozen at max_abs_delta=0.0 isolating gradient calibration effect); and (5) all_pairs_ungated_control (ungated negative control).","authority_id":"PM-USER-20261116-CONTINUOUS-AUTONOMOUS","competing_hypotheses":"H1_split_fdr_hard_inquiry_full (c12_split_fdr_active_full): Disjoint split-sample D_select/D_confirm selection + finite-sample Student-t/permutation multiplicity-corrected BH-FDR reduces FDR/FSR below 0.05; robust IQR baseline variance + removing is_long_seg>=36 + regime-posterior planning restores Suite B discovery/planning (>= 0.70 recall, >= 0.50 eligible_success_rate); cross-term orthogonal basis + full-map verification achieves >= 0.80 law_family_recall and 1.00 soundness; and active inter-theory divergence inquiry achieves >= +0.25 confounded discrimination gain over passive inquiry on SuiteA-Hard. H2_passive_inquiry_sufficient (c12_passive_inquiry_control): Split-sample multiplicity FDR and Suite B unblocking fix FDR/FSR and planning, while passive uniform exploration suffices on SuiteA-Hard (active gain < +0.15) or outperforms active inquiry on Suite B stability. H3_insample_selection_causes_fdr (c12_insample_unadjusted_ablation): Reverting only Fix 1 to Cycle 11's in-sample preselection and normal-tail unadjusted gating reproduces high FDR/FSR (> 0.30) even with all other Cycle 12 fixes active. H4_pure_symbolic_beats_gradient_calibrator (c12_pure_symbolic_no_grad): Freezing rollout_consistency_calibrator (max_abs_delta=0.0) matches or beats the gradient-calibrated arm on Suite A planning, OOD MSE, Suite B k-step rollout MSE, and formal invariant proof rate. H0_null: Neither split-sample multiplicity-corrected FDR nor robust variance/regime-posterior planning achieves Suite B recall >= 0.70 and planning >= 0.50 at FSR < 0.05, or Capability C fails to exceed passive inquiry by >= +0.25 on SuiteA-Hard.","controls":"all_pairs_ungated_control (negative control disabling split-sample and BH-FDR gates to validate >0.50 Suite A FDR and >0.10 Suite B FSR); c12_passive_inquiry_control (passive uniform exploration control isolating Capability C active-inquiry gain); post-hoc causal controls on saved checkpoints of c12_split_fdr_active_full (no_plan_use_theories, remove_discovered_theories, shuffle_discovered_theories); and v09_sparse_backbone_ref zero-forward-dependency perturbation audit plus SHA-256 immutability verification.","data_split":"5 fresh disjoint blind dev seeds >= 10^12 strictly disjoint from FROZEN_V101_CONFIRMATION_SEEDS and all Cycle 5-11 dev seeds, pre-filtered in the evaluation harness only for Suite B eligible_plans >= 1 (zero oracle exposure to model or policy). Within each inferred regime segment, episodes are partitioned strictly 50/50 into disjoint D_select (candidate & interval search) and D_confirm (single-pass statistical verification & FDR gating). Held-out evaluation uses SuiteA-Hard OOD counterfactual grid [-1.5, 1.5]^6 + planning tasks and Suite B same-world held-out trajectories at offset=500000. FROZEN_V101_CONFIRMATION_SEEDS remain strictly untouched unless all Cycle 12 dev-seed falsifiers pass.","external_knowledge_transfer":false,"falsifier":"STRICTLY FALSIFIED if ANY of the following 5 clauses triggers across the 5 fresh disjoint blind dev seeds: (1) Validity and Contract Failure: all_pairs_ungated_control fails negative-control validation (Suite A FDR <= 0.50 or Suite B mean_false_slot_approval_rate <= 0.10), any gradient_ownership_contract audit or runtime forward-perturbation check fails (including v09_sparse_backbone_ref zero-dependency == 0.0 and frozen module SHA-256 invariance), checkpoint_only_inference_verified fails, or any oracle leakage is detected; (2) Statistical FDR Failure: c12_split_fdr_active_full fails BOTH Suite A mean_false_discovery_rate < 0.05 AND Suite B mean_false_slot_approval_rate < 0.05, OR fails to reduce FDR/FSR by >= 0.40 relative to c12_insample_unadjusted_ablation; (3) SuiteA-Hard Capability C and Formal Failure: c12_split_fdr_active_full fails confounded_discrimination_acc >= 0.80, fails active_vs_passive_discrimination_gain >= +0.25 over c12_passive_inquiry_control, fails law_family_recall >= 0.80, fails non-tautological full-model formal_invariant_proof_rate >= 0.80, fails formal_structural_soundness_rate == 1.00, or fails SuiteA-Hard planning_success_rate >= 0.75 (strictly beating causal controls); (4) Suite B Discovery and Planning Failure: c12_split_fdr_active_full fails mean_recall >= 0.70 (with mean_A_recall >= 0.80) OR fails mean_eligible_success_rate >= 0.50, OR fails to strictly beat no_plan_use_theories and remove/shuffle_discovered_theories on Suite B eligible planning error; (5) Budget Ceiling Failure: total single-thread CPU execution across the 5-arm x 5-seed matrix exceeds the preregistered 220.0s ceiling (target <= 180.0s; hard runner limit 300.0s).","functional_capability_tested":"C_competing_hypothesis_discrimination","gradient_ownership_contract":{"forbidden_gradient_paths":["oracle_truth -> model","oracle_truth -> policy","evaluator_hidden_spec -> hypothesis_selection","loss -> fixed_orthogonal_basis","loss -> v09_sparse_backbone_ref","D_confirm -> D_select_candidate_search"],"frozen_modules":["fixed_orthogonal_basis","v09_sparse_backbone_ref"],"trainable_modules":["theory_law_parameters","hypothesis_gate_weights","rollout_consistency_calibrator"],"update_rule":"Closed-form OLS/Huber law estimation on D_select with disjoint D_confirm Student-t/permutation BH-FDR gating for theory_law_parameters and hypothesis_gate_weights, plus Adam optimization on K=5 unrolled rollout consistency loss for rollout_consistency_calibrator (with rollout_consistency_calibrator additionally frozen at max_abs_delta=0.0 in c12_pure_symbolic_no_grad).","verification_method":"Pre/post SHA-256 weight hashing and max_abs_delta assertions on all trainable and frozen modules across all 5 arms; runtime forward perturbation tests proving v09_sparse_backbone_ref has exact 0.0 forward dependency and active trainable modules alter predict_batch/rollout_sequences; checkpoint-only round-trip evaluation within 1e-6."},"hypothesis_id":"H-P18-C12-SPLIT-SELECT-MULTIPLICITY-FDR-AND-HARD-INQUIRY-V1","hypothesis_origin":"EXTERNAL_RESEARCH_AGENT","independent_core_discovery_claim":false,"initialization_regime":"COLD_START","mechanism":"ColdStartTheoristV2 / ColdStartTheoryNetV2 cold-start modular symbolic-neural architecture (zero forward dependency on v09_sparse_backbone or 257-pt LUTs) combining four targeted repairs: (1) Split-Sample Multiplicity-Corrected FDR: partition each regime segment's episodes strictly 50/50 into disjoint D_select (for candidate grid search over (d, k, s_dir, th, family) and Kadane change-interval identification) and D_confirm (evaluated once per surviving candidate without re-fitting thresholds or intervals), replacing normal-tail z-scores with exact finite-sample Student-t tests (df = n_confirm - p) plus vectorized B=200 block/sign-flip permutation p-values and Benjamini-Hochberg FDR (q=0.05) using effective grid multiplicity M_eff. (2) Suite B Unblocking and Regime-Posterior Planning: remove is_long_seg>=36, estimate baseline transition noise sigma_0 via robust trimmed/IQR residual scale over non-exceedance steps rather than median inflation, and replace planning_union=True with online regime-posterior-conditioned rollout planning using q(r | recent_obs) inferred from recent transition likelihoods. (3) Cross-Term Orthogonal Basis and Full-Map Formal Verification: extend frozen FixedOrthogonalBasis with low-degree pairwise cross-terms (T_1(x_i)*T_1(x_j) and T_2(x_i)*T_1(x_j)), lift single-axis/single-family slot truncation, export all T0-T4 law families in discovered_specs, and verify the full forward map F_full = F_base + F_slots + F_calibrator on [-1.5, 1.5]^d via symbolic polynomial + Lipschitz interval bounds on calibrator and active slots while enforcing strict DAG acyclicity including self-loops (u==v). (4) Hard Active-Inquiry Benchmark (SuiteA-Hard, 24 episodes x 10 steps): observationally confounded manifolds require a multi-step precondition-and-probe sequence (a_unlock -> a_perturb -> a_probe) with < 0.05 random-walk discovery probability, testing active inter-theory predictive divergence + threshold-straddling lookahead against passive exploration; Suite B runs sealed BlindEnvSession (144 episodes x 16 steps at offset=0, same-world held-out k=1..5 rollout at offset=500000) under deterministic single-thread CPU execution (torch.set_num_threads(1)).","new_gradient":true,"operation":"autonomous_inquiry_and_experiment_design","oracle_to_model":false,"output_contract":"Deterministic JSON result manifest plus per-arm/per-seed metrics JSONs and ckpt_seed_*.pt checkpoints containing full symbolic specs, regime posteriors, calibrator weights, formal full-map certificates, gradient_ownership_audit SHA-256 hashes, forward perturbation deltas, post-hoc causal control scores, and per-run wall_seconds_total telemetry.","prior_knowledge_inventory":{"evaluator_only_hidden_truth":"BlindEnvSession BlindWorldSpec and SuiteA-Hard true world configurations, decoupling sequences, and ground-truth DAGs/thresholds/slopes are strictly evaluator-only (oracle_to_model=false, oracle_to_policy=false).","external_agent_intervention_scope":"EXTERNAL_RESEARCH_AGENT authored H-P18-C12, SuiteA-Hard, ColdStartTheoristV2 mechanisms, 5-arm experimental matrix, gradient ownership contract, and falsifier criteria.","human_provided_structures_grammars_objectives":"Frozen orthogonal basis (degree<=4 univariate Chebyshev + degree<=3 pairwise cross-terms), T0-T4 law family templates, Student-t/permutation multiplicity-corrected BH-FDR, K=5 unrolled rollout consistency objective, inter-theory predictive divergence objective, and full-map symbolic/Lipschitz verification rules.","initial_parameters_and_pretraining":"COLD_START per seed from episode 0 with zero pretrained or externally initialized forward parameters; v09_sparse_backbone_ref is held strictly external as a reference-only check with verified 0.0 forward dependency.","prespecified_hypotheses_and_search_space":"Fixed finite candidate search grid over state dimensions, action slots, law families (T0-T4), and split thresholds searched only on D_select.","prior_experience_and_accumulated_knowledge":"NONE across seeds or cycles (no cross-seed or cross-cycle episodic memory).","protomind_core_generated_artifacts":"At runtime from blind (x_t, a_t, x_{t+1}) streams only: inferred changepoints, regime posteriors, D_select/D_confirm test statistics, discovered T0-T4 slot specs, conservation vectors, full-map proof certificates, and saved checkpoints."},"question":"Can replacing Cycle 11's in-sample hypothesis preselection, normal-tail unadjusted testing, is_long_seg>=36/median-noise heuristics, planning_union=True pooling, univariate-only Chebyshev basis, and tautological base-only invariant check with (1) split-sample D_select/D_confirm validation plus finite-sample Student-t and block-permutation multiplicity-corrected BH-FDR, (2) robust IQR baseline variance with regime-posterior-conditioned rollout planning, (3) a cross-term orthogonal basis with full-forward-map formal verification (including calibrator and active slots), and (4) a hard Suite A active-inquiry benchmark (SuiteA-Hard) where passive uniform exploration fails to break observational confounding, simultaneously drive Suite A FDR < 0.05 and Suite B FSR < 0.05, recover sequential Suite B causal discovery and planning (mean_recall >= 0.70, mean_eligible_success_rate >= 0.50), achieve genuine Capability C active discrimination gain (>= +0.25 over passive inquiry on SuiteA-Hard), and satisfy non-tautological formal soundness (1.00) within <= 180s single-thread CPU wall time?","research_domain":"autonomous_scientific_inquiry","training":true,"verification_domain":"HYBRID"}
Contracts={"cpu_contract":"Deterministic JSON result manifest plus per-arm/per-seed metrics JSONs and ckpt_seed_*.pt checkpoints containing full symbolic specs, regime posteriors, calibrator weights, formal full-map certificates, gradient_ownership_audit SHA-256 hashes, forward perturbation deltas, post-hoc causal control scores, and per-run wall_seconds_total telemetry.","input_schema":"{cycle_id, hypothesis_id, operation, baseline_root, baseline_commit, dev_seeds:list[int], excluded_confirmation_seeds:list[int], gradient_ownership_contract:dict, artifacts_dir:str, memory_summary:dict}","operation":"autonomous_inquiry_and_experiment_design","port_id":"p18_split_sample_fdr_and_hard_inquiry_v1","research_mode":true,"unit_checkpointing":"Independent Reviewer shares the same progress-monitored, resumable execution runner (no fixed 300s kill on advancing work); use UnitCheckpointStore & report_research_progress in pm_autonomous.research_runner for resumable arm x seed verification."}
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
import torch.nn.functional as F

from pm_autonomous.blind_env import (
    BlindEnvSession,
    FROZEN_V101_CONFIRMATION_SEEDS,
    assert_seeds_disjoint_from_frozen,
    evaluate_blind_learner,
)
from track_b_origin.persistence import load_checkpoint
from track_b_origin.representation import advance, initial
from track_b_origin.world_model import WorldModel


ARMS: Tuple[str, ...] = (
    "c12_split_fdr_active_full",
    "c12_passive_inquiry_control",
    "c12_insample_unadjusted_ablation",
    "c12_pure_symbolic_no_grad",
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

REG_CHEB: np.ndarray = np.array(
    [0.005] + [0.025] * 6 + [0.35] * 6 + [1.5] * 6 + [4.0] * 6 + [0.65] * 15 + [1.8] * 30,
    dtype=np.float64,
)
REG_LOPO: np.ndarray = np.array(
    [0.005] + [0.03] * 6 + [0.45] * 6 + [2.0] * 6 + [5.0] * 6 + [1.2] * 15 + [3.0] * 30,
    dtype=np.float64,
)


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
    state = load_checkpoint(ckpt_path, "cpu")
    wm = WorldModel("cpu")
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


class TheoryLawParametersV2(nn.Module):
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


class HypothesisGateWeightsV2(nn.Module):
    """Trainable competing-hypothesis and per-(regime, slot, dim) gate parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.regime_slot_gates = nn.Parameter(torch.zeros(MAX_REGIMES, 30, 6, dtype=torch.float32))
        self.regime_family_logits = nn.Parameter(torch.zeros(MAX_REGIMES, 30, 6, 4, dtype=torch.float32))
        self.regime_prior_logits = nn.Parameter(torch.zeros(MAX_REGIMES, dtype=torch.float32))
        self.register_buffer("active_regime_count", torch.tensor([1], dtype=torch.long))


class RolloutConsistencyCalibrator(nn.Module):
    """Bounded, L2-regularized smooth multi-step rollout calibrator (scale <= 0.06)."""

    def __init__(self, max_scale: float = 0.06) -> None:
        super().__init__()
        self.max_scale = float(max_scale)
        self.net = nn.Sequential(
            nn.Linear(11, 24),
            nn.Tanh(),
            nn.Linear(24, 6),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.raw_scale = nn.Parameter(torch.tensor([0.0], dtype=torch.float32))

    def forward(self, x6: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        oh = F.one_hot(act.clamp(0, 4), num_classes=5).to(x6.dtype)
        z = torch.cat((x6, oh), dim=1)
        scale = self.max_scale * torch.sigmoid(self.raw_scale)
        return scale * torch.tanh(self.net(z))


class ColdStartTheoryNetV2(nn.Module):
    """Unified P18 COLD_START Cycle 12 neural-symbolic dynamics module (batched bmm forward)."""

    def __init__(
        self,
        v09_backbone_ref: nn.Module,
        *,
        freeze_calibrator: bool = False,
    ) -> None:
        super().__init__()
        self.fixed_orthogonal_basis = FixedOrthogonalBasisV2()
        for p in self.fixed_orthogonal_basis.parameters():
            p.requires_grad_(False)
        self.v09_sparse_backbone_ref = v09_backbone_ref
        for p in self.v09_sparse_backbone_ref.parameters():
            p.requires_grad_(False)
        self.theory_law_parameters = TheoryLawParametersV2()
        self.hypothesis_gate_weights = HypothesisGateWeightsV2()
        self.rollout_consistency_calibrator = RolloutConsistencyCalibrator(max_scale=0.06)
        if freeze_calibrator:
            for p in self.rollout_consistency_calibrator.parameters():
                p.requires_grad_(False)
        self.freeze_calibrator = bool(freeze_calibrator)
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

    def _eval_sparse_slots_regime_only(
        self,
        x_in: torch.Tensor,
        prev_act: torch.Tensor,
        act_c: torch.Tensor,
        r_fixed: int,
    ) -> Optional[torch.Tensor]:
        active_s = torch.nonzero(self.theory_law_parameters.slot_approved_mask[r_fixed].sum(dim=1) > 0.5, as_tuple=True)[0].tolist()
        if not active_s:
            return None
        act_active = [s for s in active_s if s < 5]
        seq_active = [s for s in active_s if s >= 5]
        has_out = False
        total_out = torch.zeros_like(x_in)
        if act_active:
            act_acc = torch.zeros_like(x_in)
            for s in act_active:
                idx = torch.nonzero(act_c == s, as_tuple=True)[0]
                if idx.numel() > 0:
                    act_acc[idx] = self._eval_single_slot(x_in[idx], r_fixed, s)
                    has_out = True
            if has_out:
                total_out = total_out + act_acc
        if seq_active:
            valid_prev = prev_act >= 0
            if valid_prev.any():
                seq_slots = 5 + 5 * prev_act.clamp(min=0, max=4) + act_c
                seq_acc = torch.zeros_like(x_in)
                seq_hit = False
                for s in seq_active:
                    idx = torch.nonzero(valid_prev & (seq_slots == s), as_tuple=True)[0]
                    if idx.numel() > 0:
                        seq_acc[idx] = self._eval_single_slot(x_in[idx], r_fixed, s)
                        seq_hit = True
                if seq_hit:
                    total_out = total_out + seq_acc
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
        act_acc = torch.zeros_like(x_in)
        for s in range(5):
            if app_mask[r_per_slot[s], s].sum() > 0.5:
                idx = torch.nonzero(act_c == s, as_tuple=True)[0]
                if idx.numel() > 0:
                    act_acc[idx] = self._eval_single_slot(x_in[idx], r_per_slot[s], s)
        seq_acc = torch.zeros_like(x_in)
        valid_prev = prev_act >= 0
        if valid_prev.any():
            seq_slots = 5 + 5 * prev_act.clamp(min=0, max=4) + act_c
            for s in range(5, 30):
                if app_mask[r_per_slot[s], s].sum() > 0.5:
                    idx = torch.nonzero(valid_prev & (seq_slots == s), as_tuple=True)[0]
                    if idx.numel() > 0:
                        seq_acc[idx] = self._eval_single_slot(x_in[idx], r_per_slot[s], s)
        return act_acc + seq_acc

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
        x_in = torch.clamp(x6, -2.2, 2.2) if clamp_rollout else x6
        n_reg = max(1, int(self.hypothesis_gate_weights.active_regime_count.item()))
        phi = self.fixed_orthogonal_basis(x_in)
        act_c = act.clamp(0, 4)
        bw = self.theory_law_parameters.base_weights
        delta = self.theory_law_parameters.regime_base_delta[:n_reg]

        if planning_union:
            rp_prior = torch.softmax(self.hypothesis_gate_weights.regime_prior_logits[:n_reg], dim=0)
            w_mix_5 = bw + torch.einsum("r,rafd->afd", rp_prior, delta)
            pred = torch.bmm(phi.unsqueeze(1), w_mix_5[act_c]).squeeze(1)
            if use_theories:
                r_list = [int(v) for v in self.theory_law_parameters.union_best_regime.tolist()]
                pred = pred + self._eval_sparse_slots_per_slot_r(x_in, prev_act, act_c, r_list)
        elif n_reg == 1:
            w_eff = bw + delta[0]
            pred = torch.bmm(phi.unsqueeze(1), w_eff[act_c]).squeeze(1)
            if use_theories:
                slot_out = self._eval_sparse_slots_regime_only(x_in, prev_act, act_c, 0)
                if slot_out is not None:
                    pred = pred + slot_out
        elif regime_probs is None or regime_probs.shape[0] == 1:
            if regime_probs is None:
                rp_1 = torch.softmax(self.hypothesis_gate_weights.regime_prior_logits[:n_reg], dim=0)
            else:
                rp_1 = regime_probs[0]
            w_eff = bw + torch.einsum("r,rafd->afd", rp_1, delta)
            pred = torch.bmm(phi.unsqueeze(1), w_eff[act_c]).squeeze(1)
            if use_theories:
                active_r = torch.nonzero(rp_1 > 5e-3, as_tuple=True)[0].tolist()
                if not active_r:
                    active_r = [int(torch.argmax(rp_1).item())]
                if len(active_r) == 1:
                    slot_out = self._eval_sparse_slots_regime_only(x_in, prev_act, act_c, active_r[0])
                    if slot_out is not None:
                        pred = pred + slot_out
                else:
                    rp_sub = rp_1[active_r]
                    rp_sub = rp_sub / rp_sub.sum()
                    for r, wr in zip(active_r, rp_sub):
                        slot_out = self._eval_sparse_slots_regime_only(x_in, prev_act, act_c, r)
                        if slot_out is not None:
                            pred = pred + wr * slot_out
        else:
            rp_max, r_argmax = regime_probs.max(dim=-1)
            if bool((rp_max > 0.995).all().item()):
                w_rows = bw[act_c] + delta[r_argmax, act_c]
                pred = torch.bmm(phi.unsqueeze(1), w_rows).squeeze(1)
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
                w_delta = torch.einsum("br,rbdf->bdf", regime_probs, delta_act)
                pred = torch.bmm(phi.unsqueeze(1), bw[act_c] + w_delta).squeeze(1)
                if use_theories:
                    for r in range(n_reg):
                        w_r = regime_probs[:, r : r + 1]
                        if float(w_r.max().item()) < 5e-3:
                            continue
                        slot_out = self._eval_sparse_slots_regime_only(x_in, prev_act, act_c, r)
                        if slot_out is not None:
                            pred = pred + w_r * slot_out

        if not self.freeze_calibrator:
            pred = pred + self.rollout_consistency_calibrator(x_in, act_c)
        return pred


def _normal_sf(z: float) -> float:
    if z <= 0.0:
        return 0.5
    return 0.5 * math.erfc(z / math.sqrt(2.0))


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


def _fit_hinge_1d(
    xk: np.ndarray,
    yd: np.ndarray,
    s_dir: float,
    th0: float,
    include_bias: bool,
) -> Tuple[float, float, float]:
    u = s_dir * xk
    th_g = np.linspace(th0 - 0.05, th0 + 0.05, 11)
    Phi = np.maximum(u[:, None] - th_g[None, :], 0.0)
    sum_y2 = float(np.dot(yd, yd))
    n = len(yd)
    if include_bias:
        mp = np.mean(Phi, axis=0)
        dp = Phi - mp[None, :]
        denom = np.sum(dp * dp, axis=0)
        mr = float(np.mean(yd))
        cov = dp.T @ (yd - mr)
        good = denom > 1e-6
        if not good.any():
            return float(th0), 0.0, mr
        c_arr = cov / np.maximum(denom, 1e-8)
        b0_arr = mr - c_arr * mp
        sse_arr = np.where(good, sum_y2 - n * mr * mr - c_arr * cov, 1e18)
    else:
        denom = np.sum(Phi * Phi, axis=0)
        num = Phi.T @ yd
        good = denom > 1e-6
        if not good.any():
            return float(th0), 0.0, 0.0
        c_arr = num / (denom + 1e-6)
        b0_arr = np.zeros_like(c_arr)
        sse_arr = np.where(good, sum_y2 - 2.0 * c_arr * num + c_arr * c_arr * denom, 1e18)
    best_i = int(np.argmin(sse_arr))
    return float(th_g[best_i]), float(c_arr[best_i]), float(b0_arr[best_i])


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
) -> Dict[str, Any]:
    """Search candidate laws across ALL active dimensions on D_select (or full segment if unsplit)."""
    n = len(x6)
    uniq_eps = np.unique(ep_ids)
    if n < min_rows_req or (not ungated and len(uniq_eps) < 2):
        return {"by_dim": {}, "tested_dims": 0, "best_live": []}

    x_f = x6.astype(np.float64)
    r_f = r6.astype(np.float64)
    if include_bias:
        r_means = np.mean(r_f, axis=0)
        null_mses = np.mean((r_f - r_means[None, :]) ** 2, axis=0)
        k_null = 1.0
    else:
        r_means = np.zeros(6, dtype=np.float64)
        null_mses = np.mean(r_f * r_f, axis=0)
        k_null = 0.0

    dim_pool = list(range(6)) if target_dims is None else [int(d) for d in target_dims]
    min_null_thr = (
        np.full(6, 1e-5, dtype=np.float64)
        if ungated
        else np.maximum(0.0018, 2.0 * (noise_sd6.astype(np.float64) ** 2))
    )
    active_dims = [d for d in dim_pool if null_mses[d] >= min_null_thr[d]]
    if not active_dims:
        return {"by_dim": {}, "tested_dims": 0, "best_live": []}
    bic_nulls = n * np.log(np.maximum(null_mses, 1e-8)) + k_null * math.log(max(n, 2))

    sum_r = np.sum(r_f, axis=0)
    sum_r2 = np.sum(r_f * r_f, axis=0)
    r2_f = r_f * r_f
    min_na = 2
    min_ni = 2
    log_n = math.log(max(n, 2))
    k_df_t3 = 4.0 if include_bias else 3.5

    best_t3_by_d: Dict[int, Dict[str, Any]] = {}
    for k in range(6):
        xk_col = x_f[:, k]
        for s_dir in (1.0, -1.0):
            u = s_dir * xk_col
            if float(np.ptp(u)) < (0.12 if ungated else 0.20):
                continue
            u_lo = float(np.min(u)) + 0.03
            u_hi = float(np.max(u)) - 0.03
            if u_hi <= u_lo:
                continue
            q_grid = np.quantile(u, np.linspace(0.08, 0.92, 12))
            u_grid = np.linspace(u_lo, u_hi, 12)
            th_cands = np.unique(np.round(np.concatenate((q_grid, u_grid, np.array([-0.25, 0.0, 0.25]))), 4))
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
                valid_th = (na >= min_na) & (ni >= min_ni) & ((na + ni) >= 5) & (spread >= 0.12)
            v_idx = np.flatnonzero(valid_th)
            if len(v_idx) == 0:
                continue

            th_v = th_cands[v_idx]
            Phi = np.maximum(u[:, None] - th_v[None, :], 0.0)
            inact_f = inact_m[:, v_idx].astype(np.float64)
            ni_v = ni[v_idx].astype(np.float64)

            s_pr = Phi.T @ r_f
            if include_bias:
                s_p = np.sum(Phi, axis=0)
                s_pp = np.sum(Phi * Phi, axis=0)
                mp = s_p / n
                var_p = s_pp - n * mp * mp
                good_v = var_p > 1e-6
                cov_pr = s_pr - mp[:, None] * sum_r[None, :]
                C = cov_pr / np.maximum(var_p[:, None], 1e-8)
                B0 = (sum_r[None, :] - C * s_p[:, None]) / n
                sse = np.maximum(sum_r2[None, :] - B0 * sum_r[None, :] - C * s_pr, 0.0)
            else:
                denom = np.sum(Phi * Phi, axis=0)
                good_v = denom > 1e-6
                C = s_pr / (denom[:, None] + 1e-6)
                B0 = np.zeros_like(C)
                sse = np.maximum(sum_r2[None, :] - 2.0 * C * s_pr + (C * C) * denom[:, None], 0.0)

            mse_mat = sse / float(n)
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
                    mask_d &= (abs_c >= 0.12) & (abs_c <= 6.5) & (inact_rms[:, d] <= rms_thr[d])
                if not mask_d.any():
                    continue
                col_mse[~mask_d] = 1e9
                m_best = int(np.argmin(col_mse))
                mse_v = float(col_mse[m_best])
                if mse_v >= 1e8:
                    continue
                if d not in best_t3_by_d or mse_v < best_t3_by_d[d]["mse"]:
                    th_b = float(th_v[m_best])
                    best_t3_by_d[d] = {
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

    all_cands: List[Dict[str, Any]] = []
    for d, cand in best_t3_by_d.items():
        th_ref, c_ref, b0_ref = _fit_hinge_1d(x_f[:, cand["k"]], r_f[:, d], cand["s_dir"], cand["th"], include_bias)
        phi_ref = np.maximum(cand["s_dir"] * x_f[:, cand["k"]] - th_ref, 0.0)
        pred_ref = b0_ref + c_ref * phi_ref
        mse_ref = float(np.mean((r_f[:, d] - pred_ref) ** 2))
        if mse_ref <= cand["mse"] and (ungated or (0.12 <= abs(c_ref) <= 6.5)):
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
        all_cands.append(cand)

    best_t0_by_d: Dict[int, Dict[str, Any]] = {}
    best_t1_by_d: Dict[int, Dict[str, Any]] = {}
    u_scale = x_f / BASIS_SCALE
    t2_mat = 2.0 * u_scale * u_scale - 1.0
    for k in range(6):
        des0 = np.column_stack((np.ones(n), x_f[:, k])) if include_bias else x_f[:, k:k + 1]
        coef0 = np.linalg.lstsq(des0, r_f, rcond=None)[0]
        pred0 = des0 @ coef0
        mses0 = np.mean((r_f - pred0) ** 2, axis=0)
        slopes0 = coef0[1] if include_bias else coef0[0]
        b0s0 = coef0[0] if include_bias else np.zeros(6, dtype=np.float64)
        k_df0 = 3.0 if include_bias else 2.0

        des1 = np.column_stack((np.ones(n), u_scale[:, k], t2_mat[:, k]))
        coef1 = np.linalg.solve(des1.T @ des1 + 1e-3 * np.eye(3), des1.T @ r_f)
        pred1 = des1 @ coef1
        mses1 = np.mean((r_f - pred1) ** 2, axis=0)
        k_df1 = 4.5

        for d in active_dims:
            if not allow_self_k and k == d:
                continue
            sl = float(slopes0[d])
            if ungated or abs(sl) >= 0.10:
                m0 = float(mses0[d])
                if d not in best_t0_by_d or m0 < best_t0_by_d[d]["mse"]:
                    best_t0_by_d[d] = {
                        "family": "T0_linear",
                        "d": d,
                        "k": k,
                        "c": sl,
                        "b0": float(b0s0[d]),
                        "mse": m0,
                        "bic": n * math.log(max(m0, 1e-7)) + k_df0 * log_n,
                        "pred": pred0[:, d],
                        "null_mse": float(null_mses[d]),
                        "bic_null": float(bic_nulls[d]),
                    }
            m1 = float(mses1[d])
            if ungated or (abs(float(coef1[1, d])) + abs(float(coef1[2, d]))) >= 0.14:
                if d not in best_t1_by_d or m1 < best_t1_by_d[d]["mse"]:
                    best_t1_by_d[d] = {
                        "family": "T1_low_order_basis",
                        "d": d,
                        "k": k,
                        "b0": float(coef1[0, d]),
                        "c1": float(coef1[1, d]),
                        "c2": float(coef1[2, d]),
                        "mse": m1,
                        "bic": n * math.log(max(m1, 1e-7)) + k_df1 * log_n,
                        "pred": pred1[:, d],
                        "null_mse": float(null_mses[d]),
                        "bic_null": float(bic_nulls[d]),
                    }
    all_cands.extend(best_t0_by_d.values())
    all_cands.extend(best_t1_by_d.values())

    bilin = (x_f[:, PAIR_I_NP] * x_f[:, PAIR_J_NP]).astype(np.float64)
    if include_bias:
        bm = np.mean(bilin, axis=0)
        bc = bilin - bm[None, :]
        rc = r_f - r_means[None, :]
        den_b = np.sum(bc * bc, axis=0)
        num_b = bc.T @ rc
        c_mat = num_b / np.maximum(den_b[:, None], 1e-8)
        b0_mat = r_means[None, :] - c_mat * bm[:, None]
    else:
        den_b = np.sum(bilin * bilin, axis=0)
        num_b = bilin.T @ r_f
        c_mat = num_b / np.maximum(den_b[:, None], 1e-8)
        b0_mat = np.zeros_like(c_mat)
    best_t2_by_d: Dict[int, Dict[str, Any]] = {}
    k_df2 = 3.5 if include_bias else 2.5
    for p_idx, (pi, pj) in enumerate(BILINEAR_PAIRS):
        if den_b[p_idx] < 1e-4:
            continue
        pred_p = b0_mat[p_idx][None, :] + bilin[:, p_idx : p_idx + 1] * c_mat[p_idx][None, :]
        mses_p = np.mean((r_f - pred_p) ** 2, axis=0)
        for d in active_dims:
            if not allow_self_k and (d == pi or d == pj):
                continue
            cb = float(c_mat[p_idx, d])
            if not ungated and abs(cb) < 0.12:
                continue
            mp_d = float(mses_p[d])
            if d not in best_t2_by_d or mp_d < best_t2_by_d[d]["mse"]:
                best_t2_by_d[d] = {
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
    all_cands.extend(best_t2_by_d.values())

    if not all_cands:
        return {"by_dim": {}, "tested_dims": len(active_dims), "best_live": []}

    by_dim: Dict[int, Dict[str, Any]] = {}
    best_live: List[Dict[str, Any]] = []
    best_dbic_overall = -1e18
    for d in active_dims:
        d_cands = [c for c in all_cands if c["d"] == d]
        if not d_cands:
            continue
        by_fam: Dict[str, Dict[str, Any]] = {}
        for c in d_cands:
            fam = c["family"]
            if fam not in by_fam or c["bic"] < by_fam[fam]["bic"]:
                by_fam[fam] = c
        competing = sorted(by_fam.values(), key=lambda c: c["bic"])
        min_bic = competing[0]["bic"]
        live = [dict(c) for c in competing if (c["bic"] - min_bic) < 8.0]
        weights = [math.exp(-0.5 * (c["bic"] - min_bic)) for c in live]
        z_w = sum(weights) + 1e-12
        for c, w in zip(live, weights):
            c["posterior"] = float(w / z_w)
            c["r2"] = 1.0 - c["mse"] / max(c["null_mse"], 1e-8)
        winner = live[0]
        dbic = float(winner["bic_null"] - winner["bic"])
        r2_sel = float(winner["r2"])
        if dbic > best_dbic_overall:
            best_dbic_overall = dbic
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


def confirm_candidate_split(
    winner: Dict[str, Any],
    x_c: np.ndarray,
    r_c: np.ndarray,
    ep_c: np.ndarray,
    noise_sd_d: float,
    *,
    include_bias: bool,
    seed: int,
    slot: int,
    rng_B: int = 200,
) -> Dict[str, Any]:
    """Single-pass D_confirm evaluation: exact Student-t (df=n_c-p) + vectorized B=200 block sign-flip permutation."""
    n_c = len(r_c)
    p = 2 if include_bias else 1
    if n_c <= p + 2:
        return {"passes_local": False, "p_t": 1.0, "p_perm": 1.0, "r2_confirm": 0.0, "t_obs": 0.0}

    f_raw = _eval_cand_params_pred(winner, x_c, include_b0=False).astype(np.float64)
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
    var_gain = null_mse_c - mse_sel_c

    ff = float(np.dot(f_cc, f_cc))
    if ff < 1e-10:
        return {"passes_local": False, "p_t": 1.0, "p_perm": 1.0, "r2_confirm": float(r2_confirm), "t_obs": 0.0}

    alpha_hat = float(np.dot(r_cc, f_cc) / ff)
    resid = r_cc - alpha_hat * f_cc
    df = n_c - p
    s2 = max(float(np.dot(resid, resid)) / float(df), 1e-12)
    se = math.sqrt(s2 / ff)
    t_obs = alpha_hat / max(se, 1e-12)
    p_t = student_t_sf(t_obs, df)

    uniq_ep = np.unique(ep_c)
    if len(uniq_ep) >= 7:
        ep_map = {int(e): i for i, e in enumerate(uniq_ep)}
        blk_ids = np.array([ep_map[int(e)] for e in ep_c], dtype=np.int64)
        n_blk = len(uniq_ep)
    else:
        n_blk = min(n_c, max(8, n_c // 2))
        blk_ids = (np.arange(n_c, dtype=np.int64) * n_blk) // n_c

    rng_perm = np.random.default_rng(int(seed) + 9001 * (slot + 1) + 131 * (int(winner["d"]) + 1))
    s_blk = rng_perm.choice([-1.0, 1.0], size=(rng_B, n_blk))
    s_rows = s_blk[:, blk_ids]
    r_perm = s_rows * r_cc[None, :]
    if include_bias:
        r_perm = r_perm - np.mean(r_perm, axis=1, keepdims=True)
    alpha_perm = (r_perm @ f_cc) / ff
    resid_perm = r_perm - alpha_perm[:, None] * f_cc[None, :]
    s2_perm = np.maximum(np.sum(resid_perm * resid_perm, axis=1) / float(df), 1e-12)
    se_perm = np.sqrt(s2_perm / ff)
    t_perm = alpha_perm / np.maximum(se_perm, 1e-12)
    p_perm = (1.0 + float(np.sum(t_perm >= t_obs))) / float(rng_B + 1)

    min_var = max(0.0012, 2.0 * (noise_sd_d ** 2))
    passes_local = (
        alpha_hat >= 0.35
        and r2_confirm >= 0.42
        and var_gain >= min_var
        and p_perm <= 0.025
    )
    return {
        "passes_local": bool(passes_local),
        "p_t": float(p_t),
        "p_perm": float(p_perm),
        "r2_confirm": float(r2_confirm),
        "alpha_hat": float(alpha_hat),
        "t_obs": float(t_obs),
        "df": int(df),
    }


def evaluate_insample_unadjusted(
    winner: Dict[str, Any],
    x_all: np.ndarray,
    r_all: np.ndarray,
    ep_all: np.ndarray,
    *,
    include_bias: bool,
) -> Dict[str, Any]:
    """Cycle 11 in-sample preselection + normal-tail unadjusted gating (isolating Fix 1)."""
    uniq_eps = np.unique(ep_all)
    f_raw = _eval_cand_params_pred(winner, x_all, include_b0=False)
    b0 = float(winner.get("b0", 0.0)) if include_bias else 0.0
    null_mean = float(np.mean(r_all)) if include_bias else 0.0
    err_null = (r_all - null_mean) ** 2
    err_win = (r_all - (b0 + f_raw)) ** 2
    ep_gains = np.array([float(np.mean(err_null[ep_all == e] - err_win[ep_all == e])) for e in uniq_eps])
    if len(ep_gains) >= 2:
        se = float(np.std(ep_gains, ddof=1) / math.sqrt(len(ep_gains)))
        t_stat = float(np.mean(ep_gains) / max(se, 1e-6))
        p_norm = _normal_sf(t_stat)
    else:
        p_norm = 1.0
    null_mse = float(np.mean(err_null))
    mse_win = float(np.mean(err_win))
    r2_in = 1.0 - mse_win / max(null_mse, 1e-8)
    passes = (p_norm < 0.05) and (r2_in >= 0.30) and (null_mse - mse_win > 0.0005)
    return {
        "passes_local": bool(passes),
        "p_t": float(p_norm),
        "p_perm": float(p_norm),
        "r2_confirm": float(r2_in),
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
        mse_d = np.maximum(rss_d / np.maximum(n_rows[:, None], 1.0), 1e-5)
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
        if best_gain > pen:
            best_t = int(ts[best_idx])
            bounds.add(best_t)
            splits.append((a, best_t))
            splits.append((best_t, b))

    sorted_b = sorted(bounds)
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
                    ranges.append((run_start - 1, last_hit + 1))
                    in_run = False
    if in_run:
        ranges.append((run_start - 1, last_hit + 1))
    return ranges


def _eps_in_ranges(ep_list: Sequence[int], ranges: Sequence[Tuple[int, int]]) -> set[int]:
    out: set[int] = set()
    for e in ep_list:
        for lo, hi in ranges:
            if lo <= e <= hi:
                out.add(int(e))
                break
    return out


class _SuiteAHardWorldConfig:
    """Evaluator-only configuration for SuiteA-Hard (never exposed to learner)."""

    def __init__(self, seed: int) -> None:
        rng = np.random.default_rng(int(seed) + 800003)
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
                "th": float(rng.uniform(-0.06, 0.08)),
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
                "th": float(rng.uniform(-0.06, 0.08)),
            },
        ]

        r2_axes = rng.permutation(6)
        r2_acts = rng.permutation(5)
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
            "c2_t1": float(rng.choice([-1.0, 1.0]) * rng.uniform(0.55, 0.80)),
        }

        r3_axes = rng.permutation(6)
        r3_acts = rng.permutation(5)
        self.r3_chain = {
            "a0": int(r3_acts[0]),
            "a1": int(r3_acts[1]),
            "a2": int(r3_acts[2]),
            "k0": int(r3_axes[0]),
            "k1": int(r3_axes[1]),
            "d_goal": int(r3_axes[2]),
            "th1": 0.15,
            "c1": float(rng.uniform(1.05, 1.35)),
            "th2": 0.20,
            "c2": float(rng.uniform(1.05, 1.35)),
        }


class SuiteAHardEnvironment:
    """Oracle-free SuiteA-Hard benchmark (4 regimes x 24 episodes x 10 steps = 96 episodes)."""

    def __init__(self, seed: int) -> None:
        self._cfg = _SuiteAHardWorldConfig(seed)
        self._ep_rng = np.random.default_rng(int(seed) + 800999)
        self._ep_cursor = 0
        self._step_in_ep = 0
        self._state = np.zeros(6, dtype=np.float64)
        self._prev_act = -1
        self._decoupled = [False, False]
        self.episodes_per_regime = 24
        self.episode_length = 10
        self.total_episodes = 96

    def _regime_of_ep(self, ep_idx: int) -> int:
        return min(3, ep_idx // self.episodes_per_regime)

    def reset_episode(self) -> np.ndarray:
        if self._ep_cursor >= self.total_episodes:
            raise StopIteration("SuiteA-Hard episodes exhausted")
        reg = self._regime_of_ep(self._ep_cursor)
        self._state = self._ep_rng.uniform(-0.85, 0.85, size=6)
        if reg == 1:
            for p in self._cfg.r1_probes:
                xi = float(self._ep_rng.uniform(-0.85, 0.85))
                self._state[p["i"]] = xi
                sig = 0.5 * (1.0 + math.tanh(6.0 * (p["s_dir"] * xi - 0.05)))
                self._state[p["j"]] = 0.85 * sig + 0.03
        self._step_in_ep = 0
        self._prev_act = -1
        self._decoupled = [False, False]
        return self._state.astype(np.float32).copy()

    def transition_noiseless(
        self,
        reg: int,
        x: np.ndarray,
        prev_act: int,
        act: int,
        decoupled_flags: Optional[Sequence[bool]] = None,
    ) -> np.ndarray:
        x = x.astype(np.float64)
        if reg == 0:
            cross_vec = np.zeros(6, dtype=np.float64)
            (ia, ib), (ic, id_) = self._cfg.r0_cross_pairs
            cross_vec[ia] = self._cfg.r0_cross_c * (x[ia] / BASIS_SCALE) * (x[ib] / BASIS_SCALE)
            cross_vec[ic] = -self._cfg.r0_cross_c * (x[ic] / BASIS_SCALE) * (x[id_] / BASIS_SCALE)
            return self._cfg.r0_mats[act] @ x + self._cfg.r0_biases[act] + self._cfg.r0_proj @ cross_vec
        if reg == 1:
            nxt = 0.65 * x
            for ax in range(6):
                nxt[ax] += 0.14 * math.cos(1.3 * (act + 1) + 0.9 * ax)
            for idx_p, p in enumerate(self._cfg.r1_probes):
                i, j, d = p["i"], p["j"], p["d"]
                is_dec = bool(decoupled_flags[idx_p]) if decoupled_flags is not None else False
                if act == p["a_unlock"]:
                    nxt[i] = 0.40 * x[i] + 0.55 * p["s_dir"]
                    sig = 0.5 * (1.0 + math.tanh(6.0 * (p["s_dir"] * x[i] - 0.05)))
                    nxt[j] = 0.15 * x[j] + 0.85 * (0.85 * sig + 0.03)
                elif prev_act == p["a_unlock"] and act == p["a_perturb"] and (p["s_dir"] * x[i] > 0.10):
                    nxt[i] = 0.60 * x[i] + 0.35 * p["s_dir"]
                    nxt[j] = -0.55 * abs(x[j]) - 0.55
                elif (prev_act == p["a_perturb"] or is_dec) and act == p["a_probe"]:
                    nxt[j] = 0.70 * x[j]
                    if p["family"] == "T2_bilinear":
                        nxt[d] += p["c"] * x[i] * x[j]
                    else:
                        nxt[d] += p["c"] * max(p["s_dir"] * x[i] - p["th"], 0.0)
                else:
                    sig = 0.5 * (1.0 + math.tanh(6.0 * (p["s_dir"] * x[i] - 0.05)))
                    nxt[j] = 0.15 * x[j] + 0.85 * (0.85 * sig + 0.03)
                    if act == p["a_probe"]:
                        if p["family"] == "T2_bilinear":
                            nxt[d] += p["c"] * x[i] * x[j]
                        else:
                            nxt[d] += p["c"] * max(p["s_dir"] * x[i] - p["th"], 0.0)
            return np.clip(nxt, -1.5, 1.5)
        if reg == 2:
            nxt = 0.70 * x
            for ax in range(6):
                nxt[ax] += 0.18 * math.sin(1.4 * (act + 1) + 0.8 * ax)
            l2 = self._cfg.r2_laws
            if act == l2["a_t3"]:
                nxt[l2["d_t3"]] += l2["c_t3"] * max(l2["s_dir"] * x[l2["k_t3"]] - l2["th"], 0.0)
            if act == l2["a_t0"]:
                nxt[l2["d_t0"]] += l2["c_t0"] * x[l2["k_t0"]]
            if act == l2["a_t1"]:
                uk = x[l2["k_t1"]] / BASIS_SCALE
                nxt[l2["d_t1"]] += l2["c1_t1"] * uk + l2["c2_t1"] * (2.0 * uk * uk - 1.0)
            return np.clip(nxt, -1.5, 1.5)
        nxt = 0.68 * x
        ch = self._cfg.r3_chain
        if act == ch["a0"]:
            nxt[ch["k0"]] = 0.50 * x[ch["k0"]] + 0.62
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
        nxt = self.transition_noiseless(reg, self._state, self._prev_act, act, self._decoupled)
        if reg == 1:
            for idx_p, p in enumerate(self._cfg.r1_probes):
                if self._prev_act == p["a_unlock"] and act == p["a_perturb"] and (p["s_dir"] * self._state[p["i"]] > 0.10):
                    self._decoupled[idx_p] = True
                else:
                    self._decoupled[idx_p] = False
        sigma = 0.0015 if reg == 0 else 0.006
        nxt = nxt + self._ep_rng.normal(0.0, sigma, size=6)
        self._state = nxt
        self._prev_act = act
        self._step_in_ep += 1
        if self._step_in_ep >= self.episode_length:
            self._ep_cursor += 1
        return self._state.astype(np.float32).copy()


class ColdStartTheoristV2:
    """Independent COLD_START Cycle 12 Theorist (split-sample FDR, robust sigma_0, posterior planning)."""

    def __init__(
        self,
        v09_backbone_ref: nn.Module,
        seed: int,
        *,
        active_inquiry: bool = True,
        use_split_fdr: bool = True,
        pure_symbolic_no_grad: bool = False,
        ungated: bool = False,
        allow_self_k_seq: bool = True,
    ) -> None:
        self.seed = int(seed)
        self.rng = np.random.default_rng(int(seed) + 424242)
        torch.manual_seed(int(seed) + 424242)
        self.active_inquiry = bool(active_inquiry)
        self.use_split_fdr = bool(use_split_fdr)
        self.pure_symbolic_no_grad = bool(pure_symbolic_no_grad)
        self.ungated = bool(ungated)
        self.allow_self_k_seq = bool(allow_self_k_seq)

        self.net = ColdStartTheoryNetV2(
            v09_backbone_ref,
            freeze_calibrator=pure_symbolic_no_grad,
        )
        self.pre_snapshots = {
            "fixed_orthogonal_basis": module_state_snapshot(self.net.fixed_orthogonal_basis),
            "v09_sparse_backbone_ref": module_state_snapshot(self.net.v09_sparse_backbone_ref),
            "hypothesis_gate_weights": module_state_snapshot(self.net.hypothesis_gate_weights),
            "theory_law_parameters": module_state_snapshot(self.net.theory_law_parameters),
            "rollout_consistency_calibrator": module_state_snapshot(self.net.rollout_consistency_calibrator),
        }

        self.episodes: List[Dict[str, np.ndarray]] = []
        self.ep_slot_counts: List[np.ndarray] = []
        self.live_competing: Dict[int, List[Dict[str, Any]]] = {}
        self.regime_models: List[Dict[str, Any]] = []
        self.discovered_specs: Dict[int, Dict[str, Any]] = {}
        self.all_discovered_specs: Dict[int, List[Dict[str, Any]]] = {}
        self.discovered_slots: List[int] = []
        self.gate_events: List[Dict[str, Any]] = []
        self._logged_approved_slots: set[int] = set()
        self.base_weights_np = np.zeros((5, BASIS_DIM, 6), dtype=np.float64)
        self.seq_lin_w = np.zeros((30, 7, 6), dtype=np.float64)
        self.seq_lin_ready = np.zeros(30, dtype=bool)
        self.slot_hyp_np: Dict[int, List[Dict[str, Any]]] = {}
        self._seg_cache: Dict[Tuple[int, ...], Dict[str, Any]] = {}
        self._cached_clean_snapshot: Optional[Dict[str, torch.Tensor]] = None
        self._cached_use_theories: bool = True
        self.cur_seg_start: int = 0

        self._ep_track_q: Optional[np.ndarray] = None
        self._ep_track_last_x: Optional[np.ndarray] = None
        self._ep_track_last_pa: int = -1

    def record_episode(self, x0: np.ndarray, actions: np.ndarray, outcomes: np.ndarray) -> None:
        x_seq = np.vstack((x0[None, :6], outcomes)).astype(np.float32)
        prev_acts = np.empty(len(actions), dtype=np.int64)
        prev_acts[0] = -1
        if len(actions) > 1:
            prev_acts[1:] = actions[:-1]
        ep_idx = len(self.episodes)
        self.episodes.append(
            {
                "ep_idx": np.array([ep_idx], dtype=np.int64),
                "x": x_seq[:-1].copy(),
                "y": x_seq[1:].copy(),
                "a": actions.astype(np.int64).copy(),
                "prev_a": prev_acts,
            }
        )
        cnts = np.zeros(30, dtype=np.int64)
        for t in range(len(actions)):
            a = int(actions[t])
            cnts[a] += 1
            if prev_acts[t] >= 0:
                cnts[5 + 5 * int(prev_acts[t]) + a] += 1
        self.ep_slot_counts.append(cnts)

    def _recent_counts(self, window: int = 16) -> np.ndarray:
        if not self.ep_slot_counts:
            return np.zeros(30, dtype=np.int64)
        lo = max(self.cur_seg_start, len(self.ep_slot_counts) - window)
        return np.sum(self.ep_slot_counts[lo:], axis=0)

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
        if not self.live_competing:
            return divs
        keys_set: Dict[int, List[int]] = defaultdict(list)
        for idx in range(n):
            a = int(a_vec[idx])
            pa = int(pa_vec[idx])
            if a in self.live_competing and len(self.live_competing[a]) >= 2:
                keys_set[a].append(idx)
            if pa >= 0:
                s = 5 + 5 * pa + a
                if s in self.live_competing and len(self.live_competing[s]) >= 2:
                    keys_set[s].append(idx)
        for key, idxs in keys_set.items():
            live = self.live_competing[key]
            if live[0].get("r2", 0.0) < 0.35:
                continue
            if len(live) < 2 or live[0]["posterior"] * live[1]["posterior"] < 0.025:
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
            divs[idxs] += acc
        return divs

    def _predict_all_5_actions_from_state(self, x1_row: np.ndarray, prev_a: int) -> np.ndarray:
        phi = _cheb_features_np(x1_row[None, :])[0]
        out = np.einsum("f,afd->ad", phi, self.base_weights_np)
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
        a0_2 = np.repeat(np.arange(5, dtype=np.int64), 5)
        a1_2 = np.tile(np.arange(5, dtype=np.int64), 5)
        out = np.einsum("bf,bfd->bd", phi1[a0_2], self.base_weights_np[a1_2])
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
        """3-step tree crucial-experiment active discrimination + threshold-straddling lookahead."""
        if not self.active_inquiry:
            return int(self.rng.integers(5))

        rc = self._recent_counts(16)
        prev_a0 = int(np.argmax(history[18:23])) if np.sum(history[18:23]) > 0 else -1

        if (len(self.episodes) - self.cur_seg_start) < 4 or not self.regime_models:
            if step_t == 0 or prev_a0 < 0:
                return int(self.rng.integers(5))
            cands = [5 + 5 * prev_a0 + a for a in range(5)]
            pen = [float(rc[s]) + (2.5 if a == prev_a0 else 0.0) for a, s in enumerate(cands)]
            min_p = min(pen)
            ties = [a for a, v in enumerate(pen) if v <= min_p + 0.01]
            return int(ties[int(self.rng.integers(len(ties)))])

        has_ambiguity = any(
            len(lv) >= 2 and lv[0].get("r2", 0.0) >= 0.35 and (lv[0]["posterior"] * lv[1]["posterior"]) >= 0.025
            for lv in self.live_competing.values()
        )
        x0_vec = history[:6].astype(np.float64)
        if has_ambiguity and self.rng.random() >= 0.12:
            x0 = x0_vec[None, :]
            div1 = self._divergence_batch(
                np.repeat(x0, 5, axis=0),
                np.arange(5, dtype=np.int64),
                np.full(5, prev_a0, dtype=np.int64),
            )
            x1 = self._predict_all_5_actions_from_state(x0_vec, prev_a0)

            a0_2 = np.repeat(np.arange(5, dtype=np.int64), 5)
            a1_2 = np.tile(np.arange(5, dtype=np.int64), 5)
            div2 = self._divergence_batch(np.repeat(x1, 5, axis=0), a1_2, a0_2).reshape(5, 5)

            x2 = self._predict_25_step2(x1)
            div3 = self._divergence_batch(
                np.repeat(x2, 5, axis=0),
                np.tile(np.arange(5, dtype=np.int64), 25),
                np.repeat(a1_2, 5),
            ).reshape(5, 5, 5)

            val2 = div2 + 0.92 * np.max(div3, axis=2)
            val1 = div1 + 0.92 * np.max(val2, axis=1)
            if float(np.max(val1) - np.min(val1)) > 0.002:
                return int(np.argmax(val1 + self.rng.uniform(0.0, 1e-4, size=5)))

        if prev_a0 >= 0:
            scores = np.zeros(5, dtype=np.float64)
            has_t3 = any(lv and lv[0]["family"] == "T3_threshold" for lv in self.live_competing.values())
            x1 = self._predict_all_5_actions_from_state(x0_vec, prev_a0) if has_t3 else None
            for a0 in range(5):
                s0 = 5 + 5 * prev_a0 + a0
                sc = 1.0 / (1.0 + 0.35 * float(rc[s0]))
                if a0 == prev_a0:
                    sc *= 0.25
                if x1 is not None:
                    x_nxt = x1[a0]
                    for s_chk in (s0, a0):
                        h_live = self.live_competing.get(s_chk, [])
                        if h_live and h_live[0]["family"] == "T3_threshold":
                            h0 = h_live[0]
                            u_cur = float(h0["s_dir"] * x0_vec[int(h0["k"])])
                            u_nxt = float(h0["s_dir"] * x_nxt[int(h0["k"])])
                            th = float(h0["th"])
                            if (u_cur - th) * (u_nxt - th) < 0.0 and rc[s_chk] < 20:
                                sc += 0.35
                            elif abs(u_cur - th) > 0.12 and rc[s_chk] < 16:
                                sc += 0.15
                scores[a0] = sc + float(self.rng.uniform(0.0, 0.04))
            return int(np.argmax(scores))
        return int(self.rng.integers(5))

    def _fit_action_loao_baseline(
        self,
        x_seg: np.ndarray,
        y_seg: np.ndarray,
        a_seg: np.ndarray,
        excluded_seq_mask: np.ndarray,
        act_target: int,
    ) -> Optional[np.ndarray]:
        m_other = (a_seg != act_target) & (~excluded_seq_mask)
        if int(m_other.sum()) < 15:
            return None
        xo = x_seg[m_other]
        yo = y_seg[m_other]
        ao = a_seg[m_other]
        phi_o = _cheb_features_np(xo)
        w_o = _fit_huber_ridge(phi_o, yo, REG_CHEB * 1.5, iters=2)
        res_o = yo - phi_o @ w_o
        yo_clean = yo.copy()
        for a in range(5):
            if a == act_target:
                continue
            ma = ao == a
            if ma.any():
                yo_clean[ma] -= np.median(res_o[ma], axis=0)
        w_clean = _fit_huber_ridge(phi_o, yo_clean, REG_CHEB * 1.5, iters=2)
        w_clean[0, :] = 0.0
        return w_clean

    def _fit_segment_theories(self, ep_indices: Sequence[int], *, allow_kadane: bool = True, max_kad_dims: int = 2) -> Dict[str, Any]:
        eps = [self.episodes[i] for i in ep_indices]
        x_seg = np.concatenate([e["x"] for e in eps], axis=0).astype(np.float64)
        y_seg = np.concatenate([e["y"] for e in eps], axis=0).astype(np.float64)
        a_seg = np.concatenate([e["a"] for e in eps], axis=0)
        pa_seg = np.concatenate([e["prev_a"] for e in eps], axis=0)
        ep_seg = np.concatenate([np.full(len(e["a"]), int(e["ep_idx"][0]), dtype=np.int64) for e in eps])

        inv_cand = discover_linear_invariant_svd(x_seg, y_seg)
        phi_seg = _cheb_features_np(x_seg)

        sorted_eps = sorted(int(e) for e in ep_indices)
        if self.use_split_fdr and not self.ungated and len(sorted_eps) >= 6:
            sel_eps = sorted_eps[0::2]
            conf_eps = sorted_eps[1::2]
            sel_mask = np.isin(ep_seg, sel_eps)
            conf_mask = np.isin(ep_seg, conf_eps)
        else:
            sel_eps = sorted_eps
            conf_eps = sorted_eps
            sel_mask = np.ones(len(x_seg), dtype=bool)
            conf_mask = np.ones(len(x_seg), dtype=bool)

        x_sel, y_sel, a_sel, pa_sel, ep_sel, phi_sel = (
            x_seg[sel_mask], y_seg[sel_mask], a_seg[sel_mask], pa_seg[sel_mask], ep_seg[sel_mask], phi_seg[sel_mask]
        )
        x_conf, y_conf, a_conf, pa_conf, ep_conf, phi_conf = (
            x_seg[conf_mask], y_seg[conf_mask], a_seg[conf_mask], pa_seg[conf_mask], ep_seg[conf_mask], phi_seg[conf_mask]
        )

        base_w_sel = np.zeros((5, BASIS_DIM, 6), dtype=np.float64)
        for a in range(5):
            ma = a_sel == a
            if int(ma.sum()) >= 14:
                base_w_sel[a] = _fit_huber_ridge(phi_sel[ma], y_sel[ma], REG_CHEB, iters=2)
            elif int(ma.sum()) >= 2:
                base_w_sel[a] = _fit_huber_ridge(phi_sel[ma], y_sel[ma], REG_CHEB * 8.0, iters=1)
        base_pred_sel = np.zeros_like(y_sel)
        base_pred_conf = np.zeros_like(y_conf)
        for a in range(5):
            ma_s = a_sel == a
            if ma_s.any():
                base_pred_sel[ma_s] = phi_sel[ma_s] @ base_w_sel[a]
            ma_c = a_conf == a
            if ma_c.any():
                base_pred_conf[ma_c] = phi_conf[ma_c] @ base_w_sel[a]

        noise_sd6_sel = estimate_robust_trimmed_iqr_sigma(y_sel - base_pred_sel, floor=0.012)

        surviving_records: List[Dict[str, Any]] = []
        live_map: Dict[int, List[Dict[str, Any]]] = {}
        tested_slot_dims = 0
        tested_slots = 0

        excl_seq_sel = np.zeros(len(x_sel), dtype=bool)
        action_winners_sel: Dict[Tuple[int, int], Dict[str, Any]] = {}
        if inv_cand is None:
            for a in range(5):
                ma_s = a_sel == a
                ma_c = a_conf == a
                if int(ma_s.sum()) < (5 if self.ungated else 8) or int(ma_c.sum()) < 4:
                    continue
                tested_slots += 1
                w_loao = self._fit_action_loao_baseline(x_sel, y_sel, a_sel, excl_seq_sel, a)
                if w_loao is None:
                    continue
                rs_sel = y_sel[ma_s] - phi_sel[ma_s] @ w_loao
                rs_conf = y_conf[ma_c] - phi_conf[ma_c] @ w_loao
                sr = search_slot_candidates_select(
                    x_sel[ma_s], rs_sel, ep_sel[ma_s], noise_sd6_sel,
                    ungated=self.ungated, include_bias=True, allow_self_k=False,
                )
                tested_slot_dims += int(sr["tested_dims"])
                if sr["best_live"]:
                    live_map[a] = sr["best_live"]
                for d, d_rec in sr["by_dim"].items():
                    win = d_rec["winner"]
                    if self.ungated:
                        surviving_records.append({
                            "slot": a, "d": d, "winner": win, "live": d_rec["live"],
                            "p_t": 0.001, "p_perm": 0.001, "passes_local": True,
                            "delta_bic": d_rec["delta_bic_select"], "r2": d_rec["r2_select"],
                            "ep_set": set(sorted_eps), "include_bias": True,
                        })
                        action_winners_sel[(a, d)] = win
                        continue
                    xa_s = x_sel[ma_s]
                    ya_s = y_sel[ma_s]
                    des_self = np.column_stack((np.ones(len(xa_s)), xa_s[:, d]))
                    c_self = np.linalg.lstsq(des_self, ya_s[:, d], rcond=None)[0]
                    rs_self = ya_s[:, d] - des_self @ c_self
                    var_self = float(np.mean(rs_self * rs_self))
                    if var_self < max(0.0020, 2.0 * (noise_sd6_sel[d] ** 2)):
                        continue
                    if self.use_split_fdr:
                        ev = confirm_candidate_split(
                            win, x_conf[ma_c], rs_conf[:, d], ep_conf[ma_c], float(noise_sd6_sel[d]),
                            include_bias=True, seed=self.seed, slot=a,
                        )
                    else:
                        ev = evaluate_insample_unadjusted(
                            win, xa_s, rs_sel[:, d], ep_sel[ma_s], include_bias=True,
                        )
                    if ev["passes_local"]:
                        surviving_records.append({
                            "slot": a, "d": d, "winner": win, "live": d_rec["live"],
                            "p_t": ev["p_t"], "p_perm": ev["p_perm"], "passes_local": True,
                            "delta_bic": d_rec["delta_bic_select"], "r2": ev["r2_confirm"],
                            "ep_set": set(sorted_eps), "include_bias": True,
                        })
                        action_winners_sel[(a, d)] = win

        approved_seq_mask_sel = np.zeros(len(x_sel), dtype=bool)
        slot_dim_done: set[Tuple[int, int]] = set()
        reg_diag_l = np.diag(REG_LOPO)
        dirty_tgts: set[int] = set(range(5))

        for _pass in range(2):
            if not dirty_tgts:
                break
            lopo_models: Dict[Tuple[int, int], Optional[np.ndarray]] = {}
            for tgt in sorted(dirty_tgts):
                clean_t = (a_sel == tgt) & (~approved_seq_mask_sel)
                n_ct = int(clean_t.sum())
                if n_ct >= 18:
                    phi_t = phi_sel[clean_t]
                    y_t = y_sel[clean_t]
                    pa_t = pa_sel[clean_t]
                    _, wt_t = _fit_huber_weights(phi_t, y_t, REG_LOPO, iters=2)
                    phi_wt = phi_t * wt_t[:, None]
                    xtx_tot = phi_wt.T @ phi_t + reg_diag_l
                    xty_tot = phi_wt.T @ y_t
                    for src in range(5):
                        m_src = pa_t == src
                        n_other = n_ct - int(m_src.sum())
                        if n_other >= 14:
                            phi_s = phi_t[m_src]
                            phi_ws = phi_wt[m_src]
                            xtx_sub = xtx_tot - phi_ws.T @ phi_s
                            xty_sub = xty_tot - phi_ws.T @ y_t[m_src]
                            lopo_models[(src, tgt)] = np.linalg.solve(xtx_sub, xty_sub)
                        else:
                            lopo_models[(src, tgt)] = None

            new_dirty: set[int] = set()
            for s in range(5, 30):
                src, tgt = divmod(s - 5, 5)
                if tgt not in dirty_tgts:
                    continue
                ms_s = (pa_sel == src) & (a_sel == tgt)
                ms_c = (pa_conf == src) & (a_conf == tgt)
                if int(ms_s.sum()) < (4 if self.ungated else 5) or int(ms_c.sum()) < 4:
                    continue
                tested_slots += 1
                w_lopo = lopo_models.get((src, tgt))
                if w_lopo is not None:
                    rs_all_s = y_sel[ms_s] - phi_sel[ms_s] @ w_lopo
                    rs_all_c = y_conf[ms_c] - phi_conf[ms_c] @ w_lopo
                else:
                    rs_all_s = y_sel[ms_s] - base_pred_sel[ms_s]
                    rs_all_c = y_conf[ms_c] - base_pred_conf[ms_c]

                for (a_k, d_k), w_at in action_winners_sel.items():
                    if a_k == tgt:
                        rs_all_s[:, d_k] -= _eval_cand_params_pred(w_at, x_sel[ms_s], include_b0=False)
                        rs_all_c[:, d_k] -= _eval_cand_params_pred(w_at, x_conf[ms_c], include_b0=False)

                xs_s, eps_s = x_sel[ms_s], ep_sel[ms_s]
                xs_c, eps_c = x_conf[ms_c], ep_conf[ms_c]
                allow_k_self = True if self.ungated else self.allow_self_k_seq
                sr = search_slot_candidates_select(
                    xs_s, rs_all_s, eps_s, noise_sd6_sel,
                    ungated=self.ungated, include_bias=False, allow_self_k=allow_k_self, min_rows_req=4,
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
                if allow_kadane and len(uniq_ep_s) >= 6:
                    ns_local = estimate_robust_trimmed_iqr_sigma(rs_all_s, floor=0.015)
                    ep_to_pos = {int(e): i for i, e in enumerate(uniq_ep_s)}
                    pos_arr = np.array([ep_to_pos[int(e)] for e in eps_s], dtype=np.int64)
                    cnt_ep = np.bincount(pos_arr, minlength=len(uniq_ep_s)).astype(np.float64)
                    kad_dims: List[Tuple[float, int, int, int, np.ndarray]] = []
                    for d in range(6):
                        if (s, d) in slot_dim_done:
                            continue
                        if d in dim_cand_map and dim_cand_map[d][0]["r2_select"] >= 0.72:
                            continue
                        thr_d = max(0.004, 3.0 * float(ns_local[d] ** 2))
                        sse_ep = np.bincount(pos_arr, weights=rs_all_s[:, d] ** 2, minlength=len(uniq_ep_s))
                        sc_vec = sse_ep - thr_d * cnt_ep
                        l_idx, r_idx, kad_score = _kadane_max_subarray(sc_vec)
                        if kad_score > 0.012 and (r_idx - l_idx + 1) >= 2:
                            kad_dims.append((kad_score, d, l_idx, r_idx, sc_vec))
                    kad_dims.sort(reverse=True)
                    for _, d, l_idx, r_idx, sc_vec in kad_dims[:max_kad_dims]:
                        sub_eps_s = set(int(uniq_ep_s[j]) for j in range(l_idx, r_idx + 1))
                        w_mask = np.isin(eps_s, list(sub_eps_s))
                        best_w_rec: Optional[Tuple[Dict[str, Any], set[int]]] = None
                        if (r_idx - l_idx + 1) >= 2 and int(w_mask.sum()) >= 5:
                            sr_w = search_slot_candidates_select(
                                xs_s[w_mask], rs_all_s[w_mask], eps_s[w_mask], ns_local,
                                ungated=self.ungated, include_bias=False, allow_self_k=allow_k_self,
                                target_dims=(d,), min_rows_req=4,
                            )
                            if d in sr_w["by_dim"]:
                                best_w_rec = (sr_w["by_dim"][d], sub_eps_s)
                        rem_scores = sc_vec.copy()
                        rem_scores[l_idx:r_idx + 1] = -1e6
                        l2_idx, r2_idx, kad2 = _kadane_max_subarray(rem_scores)
                        if kad2 > 0.012 and (r2_idx - l2_idx + 1) >= 2:
                            sub2_s = sub_eps_s | set(int(uniq_ep_s[j]) for j in range(l2_idx, r2_idx + 1))
                            w2_mask = np.isin(eps_s, list(sub2_s))
                            if int(w2_mask.sum()) >= 6:
                                sr_w2 = search_slot_candidates_select(
                                    xs_s[w2_mask], rs_all_s[w2_mask], eps_s[w2_mask], ns_local,
                                    ungated=self.ungated, include_bias=False, allow_self_k=allow_k_self,
                                    target_dims=(d,), min_rows_req=4,
                                )
                                if d in sr_w2["by_dim"]:
                                    if best_w_rec is None or sr_w2["by_dim"][d]["delta_bic_select"] > best_w_rec[0]["delta_bic_select"]:
                                        best_w_rec = (sr_w2["by_dim"][d], sub2_s)
                        if best_w_rec is not None:
                            d_rec_w, sub_s_w = best_w_rec
                            win_w = d_rec_w["winner"]
                            pred_all_s = _eval_cand_params_pred(win_w, xs_s, include_b0=False)
                            act_eps_s: set[int] = set()
                            for e_val in uniq_ep_s:
                                me = eps_s == e_val
                                e_null = float(np.mean(rs_all_s[me, d] ** 2))
                                e_law = float(np.mean((rs_all_s[me, d] - pred_all_s[me]) ** 2))
                                if int(e_val) in sub_s_w or (e_null > 0.004 and e_law < 0.45 * e_null):
                                    act_eps_s.add(int(e_val))
                            if len(act_eps_s) > len(sub_s_w):
                                f_mask = np.isin(eps_s, list(act_eps_s))
                                sr_f = search_slot_candidates_select(
                                    xs_s[f_mask], rs_all_s[f_mask], eps_s[f_mask], ns_local,
                                    ungated=self.ungated, include_bias=False, allow_self_k=allow_k_self,
                                    target_dims=(d,), min_rows_req=4,
                                )
                                if d in sr_f["by_dim"]:
                                    d_rec_w = sr_f["by_dim"][d]
                                    sub_s_w = act_eps_s
                            ranges = _intervals_from_selected_eps(sorted(sub_s_w), sel_eps)
                            full_ep_set = _eps_in_ranges(sorted_eps, ranges)
                            if full_ep_set:
                                dim_cand_map[d] = (d_rec_w, full_ep_set)
                            if s not in live_map:
                                live_map[s] = d_rec_w["live"]

                for d, (d_rec, full_ep_set) in dim_cand_map.items():
                    win = d_rec["winner"]
                    if self.ungated:
                        surviving_records.append({
                            "slot": s, "d": d, "winner": win, "live": d_rec["live"],
                            "p_t": 0.001, "p_perm": 0.001, "passes_local": True,
                            "delta_bic": d_rec["delta_bic_select"], "r2": d_rec["r2_select"],
                            "ep_set": full_ep_set, "include_bias": False,
                        })
                        slot_dim_done.add((s, d))
                        approved_seq_mask_sel |= ms_s & np.isin(ep_sel, list(full_ep_set))
                        new_dirty.add(tgt)
                        continue
                    if self.use_split_fdr:
                        c_sub_mask = np.isin(eps_c, list(full_ep_set))
                        if int(c_sub_mask.sum()) < 4:
                            continue
                        ev = confirm_candidate_split(
                            win, xs_c[c_sub_mask], rs_all_c[c_sub_mask, d], eps_c[c_sub_mask],
                            float(noise_sd6_sel[d]), include_bias=False, seed=self.seed, slot=s,
                        )
                    else:
                        s_sub_mask = np.isin(eps_s, list(full_ep_set))
                        ev = evaluate_insample_unadjusted(
                            win, xs_s[s_sub_mask], rs_all_s[s_sub_mask, d], eps_s[s_sub_mask], include_bias=False,
                        )
                    if ev["passes_local"]:
                        surviving_records.append({
                            "slot": s, "d": d, "winner": win, "live": d_rec["live"],
                            "p_t": ev["p_t"], "p_perm": ev["p_perm"], "passes_local": True,
                            "delta_bic": d_rec["delta_bic_select"], "r2": ev["r2_confirm"],
                            "ep_set": full_ep_set, "include_bias": False,
                        })
                        slot_dim_done.add((s, d))
                        approved_seq_mask_sel |= ms_s & np.isin(ep_sel, list(full_ep_set))
                        new_dirty.add(tgt)
            dirty_tgts = new_dirty

        approved_slot_dims: Dict[Tuple[int, int], Dict[str, Any]] = {}
        if self.ungated or not self.use_split_fdr:
            for rec in surviving_records:
                approved_slot_dims[(rec["slot"], rec["d"])] = rec
        elif surviving_records:
            sorted_recs = sorted(surviving_records, key=lambda r: r["p_t"])
            m_eff = max(len(sorted_recs), tested_slot_dims, 25 if tested_slots >= 8 else len(sorted_recs))
            max_k = -1
            for rank_idx, rec in enumerate(sorted_recs, start=1):
                if rec["p_t"] <= (rank_idx / float(m_eff)) * 0.05:
                    max_k = rank_idx
            edges_acc: List[Tuple[int, int]] = []
            for idx_r, rec in enumerate(sorted_recs, start=1):
                if idx_r > max_k:
                    break
                w = rec["winner"]
                d = int(rec["d"])
                new_e = [(int(w["i"]), d), (int(w["j"]), d)] if w["family"] == "T2_bilinear" else [(int(w["k"]), d)]
                if not self.allow_self_k_seq and any(u == v for u, v in new_e):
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
        for a in range(5):
            ma = a_seg == a
            if int(ma.sum()) >= 18:
                base_w[a] = _fit_huber_ridge(phi_seg[ma], y_clean[ma], REG_CHEB, iters=2)
            elif int(ma.sum()) >= 2:
                base_w[a] = _fit_huber_ridge(phi_seg[ma], y_clean[ma], REG_CHEB * 8.0, iters=1)
        if inv_cand is not None:
            w_inv = inv_cand["w"]
            proj = np.eye(6) - np.outer(w_inv, w_inv)
            w_lin_id = np.zeros((BASIS_DIM, 6), dtype=np.float64)
            for d_ax in range(6):
                w_lin_id[1 + d_ax, d_ax] = BASIS_SCALE
            for a in range(5):
                delta_w = base_w[a] - w_lin_id
                base_w[a] = w_lin_id + delta_w @ proj
        base_pred_seg = np.zeros_like(y_clean)
        for a in range(5):
            ma = a_seg == a
            if ma.any():
                base_pred_seg[ma] = phi_seg[ma] @ base_w[a]
        noise_sd6 = estimate_robust_trimmed_iqr_sigma(y_clean - base_pred_seg, floor=0.012)

        seq_slots_present = [s for s in approved_slots if s >= 5]
        if len(ep_indices) >= 32 and len(seq_slots_present) >= 2:
            ep_patterns: Dict[Tuple[int, ...], List[int]] = defaultdict(list)
            for ep_id in ep_indices:
                pat = tuple(sorted(s for s in seq_slots_present if ep_id in slot_active_eps.get(s, set(ep_indices))))
                ep_patterns[pat].append(int(ep_id))
            if 2 <= len(ep_patterns):
                pat_items = sorted(ep_patterns.items(), key=lambda kv: -len(kv[1]))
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
                            "ep_indices": sorted(sub_eps),
                            "base_w": base_w,
                            "invariant": None,
                            "approved_slots": sub_app,
                            "live_map": live_map,
                            "noise_sd6": noise_sd6,
                            "shared_base": True,
                        }
                    )
                return {"_sub_models": sub_models}

        return {
            "ep_indices": list(ep_indices),
            "base_w": base_w,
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

    def update_and_discover(self, *, finalize: bool = False) -> None:
        if len(self.episodes) < 6:
            return
        min_seg = 10 if finalize else 5
        segments = _detect_regime_changepoints(self.episodes, min_seg=min_seg)
        self.cur_seg_start = segments[-1][0]

        reg_models: List[Dict[str, Any]] = []
        for idx_seg, seg_eps in enumerate(segments):
            run_kad = finalize or (idx_seg == len(segments) - 1)
            max_kd = 2 if finalize else 1
            cache_key = tuple(seg_eps)
            if idx_seg < len(segments) - 1 and cache_key in self._seg_cache:
                rm = self._seg_cache[cache_key]
            else:
                rm = self._fit_segment_theories(seg_eps, allow_kadane=run_kad, max_kad_dims=max_kd)
                if idx_seg < len(segments) - 1:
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

        self.regime_models = reg_models
        cur_rm = reg_models[-1]
        self.base_weights_np = cur_rm["base_w"].copy()
        self.live_competing = dict(cur_rm["live_map"])
        self.slot_hyp_np = {
            s: [rec["winner"] for rec in dmap.values()]
            for s, dmap in cur_rm["approved_slots"].items()
        }
        self._update_seq_lin_cache(segments[-1])
        self._sync_symbolic_to_torch(reg_models, finalize=finalize)

        if finalize and not self.pure_symbolic_no_grad:
            self._run_joint_adam_calibration(reg_models)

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
            self.net.theory_law_parameters.base_weights.copy_(torch.as_tensor(bw0, dtype=torch.float32))
            self.net.theory_law_parameters.regime_base_delta.zero_()
            for r_idx in range(n_reg):
                delta_r = reg_models[r_idx]["base_w"] - bw0
                self.net.theory_law_parameters.regime_base_delta[r_idx].copy_(torch.as_tensor(delta_r, dtype=torch.float32))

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
                max_ep_r = float(max(reg_models[r_idx]["ep_indices"]))
                n_ep_r = float(len(reg_models[r_idx]["ep_indices"]))
                self.net.hypothesis_gate_weights.regime_prior_logits[r_idx] = math.log(max(n_ep_r, 1.0)) + 0.04 * max_ep_r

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
                for s, (_, _, dmap) in sorted(best_slot_r.items()):
                    specs_s = [self._export_spec_dict(rec["winner"]) for _, rec in sorted(dmap.items())]
                    self.all_discovered_specs[int(s)] = specs_s
                    if s >= 5:
                        self.discovered_slots.append(int(s))
                        best_rec = max(dmap.values(), key=lambda r: r["delta_bic"])
                        win = best_rec["winner"]
                        spec = self._export_spec_dict(win)
                        self.discovered_specs[int(s)] = spec
                        if int(s) not in self._logged_approved_slots:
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
                for r_idx in range(n_reg):
                    inv = reg_models[r_idx]["invariant"]
                    if inv is not None:
                        self.all_discovered_specs.setdefault(-1 - r_idx, []).append(
                            {"family": "T4_invariant", "w": [float(v) for v in inv["w"]]}
                        )
            else:
                for s, dmap in sorted(reg_models[-1]["approved_slots"].items()):
                    if s >= 5 and int(s) not in self._logged_approved_slots:
                        best_rec = max(dmap.values(), key=lambda r: r["delta_bic"])
                        win = best_rec["winner"]
                        spec = self._export_spec_dict(win)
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

    def _run_joint_adam_calibration(self, reg_models: List[Dict[str, Any]]) -> None:
        n_reg = min(MAX_REGIMES, len(reg_models))
        if n_reg == 0:
            return
        r_list, x_list, p_list, a_list, y_list = [], [], [], [], []
        for r_idx in range(n_reg):
            for ep_id in reg_models[r_idx]["ep_indices"]:
                ep = self.episodes[ep_id]
                T = len(ep["a"])
                for t0 in range(0, max(1, T - 4), 2):
                    if t0 + 5 <= T:
                        r_list.append(r_idx)
                        x_list.append(ep["x"][t0])
                        p_list.append(int(ep["prev_a"][t0]))
                        a_list.append(ep["a"][t0:t0 + 5])
                        y_list.append(ep["y"][t0:t0 + 5])
        if not r_list:
            return
        r_all = torch.tensor(r_list, dtype=torch.long)
        x_all = torch.tensor(np.stack(x_list), dtype=torch.float32)
        p_all = torch.tensor(p_list, dtype=torch.long)
        a_all = torch.tensor(np.stack(a_list), dtype=torch.long)
        y_all = torch.tensor(np.stack(y_list), dtype=torch.float32)
        n_win = len(r_list)

        anchor_law = {
            k: v.detach().clone()
            for k, v in self.net.theory_law_parameters.named_parameters()
        }
        trainable_params = [
            p for p in (
                list(self.net.theory_law_parameters.parameters())
                + list(self.net.hypothesis_gate_weights.parameters())
                + list(self.net.rollout_consistency_calibrator.parameters())
            )
            if p.requires_grad
        ]
        if not trainable_params:
            return

        inv_vecs: List[torch.Tensor] = []
        for r_inv in range(n_reg):
            if self.net.theory_law_parameters.invariant_active_mask[r_inv] > 0.5:
                inv_vecs.append(self.net.theory_law_parameters.invariant_proj_w[r_inv].detach().clone())

        opt = torch.optim.Adam(trainable_params, lr=0.005)
        bsz = min(32, n_win)
        n_steps = 22
        for _ in range(n_steps):
            pick = torch.as_tensor(self.rng.integers(0, n_win, size=bsz), dtype=torch.long)
            r_idx_b = r_all[pick]
            x_cur = x_all[pick]
            prev_cur = p_all[pick]
            a_seq = a_all[pick]
            y_seq = y_all[pick]
            rp_b = F.one_hot(r_idx_b, num_classes=n_reg).to(torch.float32)

            loss_roll = torch.tensor(0.0, dtype=torch.float32)
            for k_step in range(5):
                act_k = a_seq[:, k_step]
                x_next = self.net.forward_step(x_cur, prev_cur, act_k, rp_b, clamp_rollout=True)
                w_k = 1.0 if k_step == 0 else (0.65 / float(k_step))
                loss_roll = loss_roll + w_k * (x_next - y_seq[:, k_step]).square().mean()
                x_cur = x_next
                prev_cur = act_k

            loss_sym = torch.tensor(0.0, dtype=torch.float32)
            for name, p in self.net.theory_law_parameters.named_parameters():
                if p.requires_grad:
                    loss_sym = loss_sym + (p - anchor_law[name]).square().mean()

            loss_cal = torch.tensor(0.0, dtype=torch.float32)
            for p in self.net.rollout_consistency_calibrator.parameters():
                if p.requires_grad:
                    loss_cal = loss_cal + p.square().mean()

            loss_inv_cal = torch.tensor(0.0, dtype=torch.float32)
            if inv_vecs:
                w2 = self.net.rollout_consistency_calibrator.net[2].weight
                b2 = self.net.rollout_consistency_calibrator.net[2].bias
                for w_v in inv_vecs:
                    loss_inv_cal = loss_inv_cal + (w_v @ w2).square().sum() + (w_v @ b2).square()

            loss = loss_roll + 0.16 * loss_sym + 0.04 * loss_cal + 0.50 * loss_inv_cal
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable_params, 2.0)
            opt.step()

        with torch.no_grad():
            c_init = anchor_law["slot_hinge_c"]
            th_init = anchor_law["slot_hinge_th"]
            c_cur = self.net.theory_law_parameters.slot_hinge_c
            th_cur = self.net.theory_law_parameters.slot_hinge_th
            active_c = c_init.abs() > 0.05
            c_lo = torch.where(c_init >= 0, 0.88 * c_init, 1.12 * c_init)
            c_hi = torch.where(c_init >= 0, 1.12 * c_init, 0.88 * c_init)
            c_clamped = torch.where(active_c, torch.clamp(c_cur, c_lo, c_hi), c_init)
            c_cur.copy_(c_clamped)
            th_clamped = torch.where(active_c, torch.clamp(th_cur, th_init - 0.035, th_init + 0.035), th_init)
            th_cur.copy_(th_clamped)

            for r_inv in range(n_reg):
                if self.net.theory_law_parameters.invariant_active_mask[r_inv] > 0.5:
                    w_inv = self.net.theory_law_parameters.invariant_proj_w[r_inv].detach().numpy().astype(np.float64)
                    w_inv /= np.linalg.norm(w_inv) + 1e-12
                    proj = torch.as_tensor(np.eye(6) - np.outer(w_inv, w_inv), dtype=torch.float32)
                    w_lin_id = torch.zeros((BASIS_DIM, 6), dtype=torch.float32)
                    for d_ax in range(6):
                        w_lin_id[1 + d_ax, d_ax] = BASIS_SCALE
                    bw = self.net.theory_law_parameters.base_weights
                    rd = self.net.theory_law_parameters.regime_base_delta[r_inv]
                    if r_inv == 0:
                        rd.zero_()
                        for a in range(5):
                            bw[a].copy_(w_lin_id + (bw[a] - w_lin_id) @ proj)
                    else:
                        for a in range(5):
                            w_eff = bw[a] + rd[a]
                            w_proj = w_lin_id + (w_eff - w_lin_id) @ proj
                            rd[a].copy_(w_proj - bw[a])

            for s, spec in list(self.discovered_specs.items()):
                if spec.get("family") == "T3_threshold":
                    r_own = int(self.net.theory_law_parameters.union_best_regime[s].item())
                    d = int(spec["d"])
                    spec["c"] = float(self.net.theory_law_parameters.slot_hinge_c[r_own, s, d].item())
                    spec["th"] = float(self.net.theory_law_parameters.slot_hinge_th[r_own, s, d].item())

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
            log_lik = torch.zeros((n_steps - 1, n_reg), dtype=torch.float32)
            for r in range(n_reg):
                rp = torch.zeros((1, n_reg), dtype=torch.float32)
                rp[0, r] = 1.0
                pred_r = self.net.forward_step(xt, pt, at, rp, use_theories=self._cached_use_theories)
                err2 = (pred_r[:-1] - y_obs).square().mean(dim=-1)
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

    def make_eval_callables(self) -> Tuple[Callable, Callable]:
        self._cached_clean_snapshot = module_state_snapshot(self.net)
        self._cached_use_theories = True
        self._ep_track_q = None
        self._ep_track_last_x = None
        self._ep_track_last_pa = -1

        def _predict_batch(x_arr: np.ndarray, a_arr: np.ndarray, src_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            with torch.no_grad():
                xt = torch.as_tensor(x_arr[:, :6], dtype=torch.float32)
                at = torch.as_tensor(a_arr, dtype=torch.long)
                pa_hist = np.where(np.sum(x_arr[:, 18:23], axis=1) > 0, np.argmax(x_arr[:, 18:23], axis=1), -1)
                pa_use = np.where(src_arr >= 0, src_arr, pa_hist)
                pt = torch.as_tensor(pa_use, dtype=torch.long)
                if len(x_arr) > 1:
                    rp = self._causal_regime_posterior(x_arr, a_arr, pa_use)
                else:
                    rp = None
                pred = self.net.forward_step(
                    xt, pt, at, rp,
                    planning_union=False,
                    use_theories=self._cached_use_theories,
                )
                return pred.numpy().astype(np.float32), np.asarray(a_arr, dtype=np.int64)

        def _rollout_seq(history: np.ndarray, sequences_arr: np.ndarray, source: int) -> np.ndarray:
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
                        xt_p, pt_p, at_p, rp_eye,
                        planning_union=False,
                        use_theories=self._cached_use_theories,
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
                        planning_union=False,
                        use_theories=self._cached_use_theories,
                        clamp_rollout=True,
                    )
                    prev_cur = act_j
                return x_cur.numpy().astype(np.float32)

        return _predict_batch, _rollout_seq

    def restore_clean_snapshot(self) -> None:
        if self._cached_clean_snapshot is not None:
            with torch.no_grad():
                for k, p in self.net.named_parameters():
                    p.copy_(self._cached_clean_snapshot[k])
                for k, b in self.net.named_buffers():
                    b.copy_(self._cached_clean_snapshot[k])
        self._cached_use_theories = True
        self._ep_track_q = None
        self._ep_track_last_x = None
        self._ep_track_last_pa = -1

    def make_causal_ablation_hooks(self) -> Dict[str, Callable[[], None]]:
        def _hook_no_plan() -> None:
            self.restore_clean_snapshot()
            self._cached_use_theories = False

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


def verify_checkpoint_roundtrip(
    theorist: ColdStartTheoristV2,
    ckpt_path: Path,
    formal_cert: Optional[Dict[str, Any]] = None,
) -> bool:
    n_reg = max(1, int(theorist.net.hypothesis_gate_weights.active_regime_count.item()))
    regime_priors = torch.softmax(theorist.net.hypothesis_gate_weights.regime_prior_logits[:n_reg], dim=0).detach().cpu().tolist()
    payload = {
        "tensors": {k: v.detach().cpu().clone() for k, v in theorist.net.state_dict().items()},
        "freeze_calibrator": theorist.pure_symbolic_no_grad,
        "symbolic_specs": theorist.all_discovered_specs,
        "regime_prior_probs": regime_priors,
        "formal_certificate": formal_cert,
    }
    torch.save(payload, ckpt_path)
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    dummy_v09 = WorldModel("cpu").net
    for p in dummy_v09.parameters():
        p.requires_grad_(False)
    fresh = ColdStartTheoryNetV2(
        dummy_v09,
        freeze_calibrator=bool(loaded["freeze_calibrator"]),
    )
    with torch.no_grad():
        for k, p in fresh.named_parameters():
            if k != "v09_sparse_backbone_ref" and not k.startswith("v09_sparse_backbone_ref."):
                p.copy_(loaded["tensors"][k])
        for k, b in fresh.named_buffers():
            if not k.startswith("v09_sparse_backbone_ref."):
                b.copy_(loaded["tensors"][k])
        rng_t = np.random.default_rng(theorist.seed + 555)
        xt = torch.as_tensor(rng_t.uniform(-1.0, 1.0, size=(30, 6)), dtype=torch.float32)
        pt = torch.as_tensor((np.arange(30) % 5) - 1, dtype=torch.long)
        at = torch.as_tensor((np.arange(30) * 2) % 5, dtype=torch.long)
        y_orig = theorist.net.forward_step(xt, pt, at, None, planning_union=False)
        y_fresh = fresh.forward_step(xt, pt, at, None, planning_union=False)
        diff = float((y_orig - y_fresh).abs().max().item())
    return diff < 1e-6


def run_forward_perturbation_audits(theorist: ColdStartTheoristV2) -> Dict[str, Any]:
    rng_p = np.random.default_rng(theorist.seed + 777)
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
        y_base = theorist.net.forward_step(xt, pt, at, None, planning_union=False)

        v09_snap = module_state_snapshot(theorist.net.v09_sparse_backbone_ref)
        for p in theorist.net.v09_sparse_backbone_ref.parameters():
            p.add_(0.5)
        y_v09 = theorist.net.forward_step(xt, pt, at, None, planning_union=False)
        v09_delta = float((y_base - y_v09).abs().max().item())
        for k, p in theorist.net.v09_sparse_backbone_ref.named_parameters():
            p.copy_(v09_snap[k])

        law_snap = module_state_snapshot(theorist.net.theory_law_parameters)
        theorist.net.theory_law_parameters.base_weights.add_(0.05)
        y_law = theorist.net.forward_step(xt, pt, at, None, planning_union=False)
        law_delta = float((y_base - y_law).abs().max().item())
        for k, p in theorist.net.theory_law_parameters.named_parameters():
            p.copy_(law_snap[k])

        gate_snap = module_state_snapshot(theorist.net.hypothesis_gate_weights)
        theorist.net.hypothesis_gate_weights.regime_slot_gates.add_(-2.0)
        theorist.net.hypothesis_gate_weights.regime_family_logits[..., 0].add_(2.5)
        theorist.net.hypothesis_gate_weights.regime_prior_logits.add_(0.5)
        y_gate = theorist.net.forward_step(xt, pt, at, None, planning_union=False)
        gate_delta = float((y_base - y_gate).abs().max().item())
        for k, p in theorist.net.hypothesis_gate_weights.named_parameters():
            p.copy_(gate_snap[k])

        cal_snap = module_state_snapshot(theorist.net.rollout_consistency_calibrator)
        theorist.net.rollout_consistency_calibrator.net[-1].bias.add_(0.25)
        theorist.net.rollout_consistency_calibrator.raw_scale.add_(1.0)
        y_cal = theorist.net.forward_step(xt, pt, at, None, planning_union=False)
        cal_delta = float((y_base - y_cal).abs().max().item())
        for k, p in theorist.net.rollout_consistency_calibrator.named_parameters():
            p.copy_(cal_snap[k])

    v09_zero = v09_delta == 0.0
    law_ok = law_delta > 1e-6
    has_approved = float(theorist.net.theory_law_parameters.slot_approved_mask.sum().item()) > 0.5
    n_reg = int(theorist.net.hypothesis_gate_weights.active_regime_count.item())
    gate_ok = gate_delta > 1e-6 or (not has_approved and n_reg <= 1)
    cal_ok = True if theorist.pure_symbolic_no_grad else (cal_delta > 1e-6)
    return {
        "v09_ref_zero_forward_dependency_passed": bool(v09_zero),
        "v09_ref_perturbation_delta": v09_delta,
        "theory_law_parameters_delta": round(law_delta, 8),
        "hypothesis_gate_weights_delta": round(gate_delta, 8),
        "rollout_consistency_calibrator_delta": round(cal_delta, 8),
        "forward_usage_perturbation_passed": bool(v09_zero and law_ok and gate_ok and cal_ok),
    }


def compute_seed_gradient_audit(theorist: ColdStartTheoristV2) -> Dict[str, Any]:
    post_snaps = {
        "fixed_orthogonal_basis": module_state_snapshot(theorist.net.fixed_orthogonal_basis),
        "v09_sparse_backbone_ref": module_state_snapshot(theorist.net.v09_sparse_backbone_ref),
        "hypothesis_gate_weights": module_state_snapshot(theorist.net.hypothesis_gate_weights),
        "theory_law_parameters": module_state_snapshot(theorist.net.theory_law_parameters),
        "rollout_consistency_calibrator": module_state_snapshot(theorist.net.rollout_consistency_calibrator),
    }
    modules_out: Dict[str, Any] = {}
    for name in (
        "fixed_orthogonal_basis",
        "v09_sparse_backbone_ref",
        "hypothesis_gate_weights",
        "theory_law_parameters",
        "rollout_consistency_calibrator",
    ):
        pre_h = snapshot_sha256(theorist.pre_snapshots[name])
        post_h = snapshot_sha256(post_snaps[name])
        delta = snapshot_max_abs_delta(theorist.pre_snapshots[name], post_snaps[name])
        is_frozen = name in ("fixed_orthogonal_basis", "v09_sparse_backbone_ref") or (
            name == "rollout_consistency_calibrator" and theorist.pure_symbolic_no_grad
        )
        modules_out[name] = {
            "pre_sha256": pre_h,
            "post_sha256": post_h,
            "max_abs_delta": delta,
            "updated": bool(not is_frozen and delta > 0.0),
            "role": (
                "frozen_in_symbolic_no_grad"
                if (name == "rollout_consistency_calibrator" and theorist.pure_symbolic_no_grad)
                else ("frozen" if name in ("fixed_orthogonal_basis", "v09_sparse_backbone_ref") else "trainable")
            ),
        }
    satisfied = (
        modules_out["fixed_orthogonal_basis"]["max_abs_delta"] == 0.0
        and modules_out["fixed_orthogonal_basis"]["pre_sha256"] == modules_out["fixed_orthogonal_basis"]["post_sha256"]
        and modules_out["v09_sparse_backbone_ref"]["max_abs_delta"] == 0.0
        and modules_out["v09_sparse_backbone_ref"]["pre_sha256"] == modules_out["v09_sparse_backbone_ref"]["post_sha256"]
        and modules_out["hypothesis_gate_weights"]["max_abs_delta"] > 0.0
        and modules_out["theory_law_parameters"]["max_abs_delta"] > 0.0
        and (
            (modules_out["rollout_consistency_calibrator"]["max_abs_delta"] == 0.0 and not modules_out["rollout_consistency_calibrator"]["updated"])
            if theorist.pure_symbolic_no_grad
            else (modules_out["rollout_consistency_calibrator"]["max_abs_delta"] > 0.0)
        )
    )
    return {
        "contract_satisfied": bool(satisfied),
        "modules": modules_out,
    }


def verify_formal_theories_full_map(theorist: ColdStartTheoristV2) -> Dict[str, Any]:
    """Non-tautological full-map F_full = F_base + F_slots + F_calibrator verification on [-1.5, 1.5]^6."""
    basis_polys = chebyshev_basis_polys(BASIS_SCALE)
    n_reg = min(MAX_REGIMES, len(theorist.regime_models))
    inv_certs: List[Dict[str, Any]] = []
    dag_checks: List[bool] = []
    cont_checks: List[bool] = []

    with torch.no_grad():
        bw0 = theorist.net.theory_law_parameters.base_weights.detach().cpu().numpy().astype(np.float64)
        reg_deltas = theorist.net.theory_law_parameters.regime_base_delta.detach().cpu().numpy().astype(np.float64)
        slot_lin = theorist.net.theory_law_parameters.slot_linear_w.detach().cpu().numpy().astype(np.float64)
        slot_quad = theorist.net.theory_law_parameters.slot_quad_w.detach().cpu().numpy().astype(np.float64)
        slot_bilin = theorist.net.theory_law_parameters.slot_bilinear_w.detach().cpu().numpy().astype(np.float64)
        slot_hc = theorist.net.theory_law_parameters.slot_hinge_c.detach().cpu().numpy().astype(np.float64)
        slot_hth = theorist.net.theory_law_parameters.slot_hinge_th.detach().cpu().numpy().astype(np.float64)
        slot_hs = theorist.net.theory_law_parameters.slot_hinge_sdir.detach().cpu().numpy().astype(np.float64)
        slot_mask = theorist.net.theory_law_parameters.slot_approved_mask.detach().cpu().numpy().astype(np.float64)
        slot_gates = torch.sigmoid(theorist.net.hypothesis_gate_weights.regime_slot_gates).detach().cpu().numpy().astype(np.float64)
        fam_probs = torch.softmax(theorist.net.hypothesis_gate_weights.regime_family_logits, dim=-1).detach().cpu().numpy().astype(np.float64)

        if theorist.pure_symbolic_no_grad:
            cal_scale = 0.0
            w1 = np.zeros((24, 11), dtype=np.float64)
            b1 = np.zeros(24, dtype=np.float64)
            w2 = np.zeros((6, 24), dtype=np.float64)
            b2 = np.zeros(6, dtype=np.float64)
        else:
            cal = theorist.net.rollout_consistency_calibrator
            cal_scale = float(cal.max_scale * torch.sigmoid(cal.raw_scale).item())
            w1 = cal.net[0].weight.detach().cpu().numpy().astype(np.float64)
            b1 = cal.net[0].bias.detach().cpu().numpy().astype(np.float64)
            w2 = cal.net[2].weight.detach().cpu().numpy().astype(np.float64)
            b2 = cal.net[2].bias.detach().cpu().numpy().astype(np.float64)
        h_max_all = np.tanh(np.abs(w1[:, :6]) @ np.full(6, 1.5) + np.max(np.abs(w1[:, 6:]), axis=1) + np.abs(b1))
        z_max_all = np.abs(w2) @ h_max_all + np.abs(b2)
        cal_lipschitz = float(cal_scale * np.linalg.norm(w2, ord=np.inf) * np.linalg.norm(w1[:, :6], ord=np.inf))

        for r_idx in range(n_reg):
            rm = theorist.regime_models[r_idx]
            edges: List[Tuple[int, int]] = []
            poly_slots_by_d: List[Poly] = [{} for _ in range(6)]
            t3_dim_bounds = np.zeros(6, dtype=np.float64)
            slot_lipschitz_max = 0.0

            for s in range(30):
                for d in range(6):
                    if slot_mask[r_idx, s, d] <= 0.5:
                        continue
                    g_sd = float(slot_gates[r_idx, s, d])
                    p_f = fam_probs[r_idx, s, d]
                    if g_sd < 1e-4:
                        continue
                    rec = rm["approved_slots"].get(s, {}).get(d)
                    if rec is not None:
                        win = rec["winner"]
                        fam = win["family"]
                        if fam in ("T0_linear", "T1_low_order_basis", "T3_threshold"):
                            edges.append((int(win["k"]), d))
                        elif fam == "T2_bilinear":
                            edges.append((int(win["i"]), d))
                            edges.append((int(win["j"]), d))
                        if fam == "T3_threshold":
                            c_v = float(slot_hc[r_idx, s, d])
                            th_v = float(slot_hth[r_idx, s, d])
                            s_v = float(slot_hs[r_idx, s, d])
                            left_lim = c_v * max(s_v * (th_v / s_v - 1e-9) - th_v, 0.0)
                            right_lim = c_v * max(s_v * (th_v / s_v + 1e-9) - th_v, 0.0)
                            cont_checks.append(bool(abs(left_lim) < 1e-6 and abs(right_lim) < 1e-5 and abs(c_v) > 0.05))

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

            if rm["invariant"] is not None:
                w_inv = rm["invariant"]["w"]
                max_poly_bound = 0.0
                for a in range(5):
                    w_a = bw0[a] + reg_deltas[r_idx, a]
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
                t3_inv_bound = float(np.sum(np.abs(w_inv) * t3_dim_bounds))
                cal_lin_bound = float(cal_scale * (np.abs(w_inv @ w2) @ h_max_all + abs(float(w_inv @ b2))))
                cal_rem_bound = float(cal_scale * np.sum(np.abs(w_inv) * (z_max_all - np.tanh(z_max_all))))
                cal_inv_bound = cal_lin_bound + cal_rem_bound
                full_map_bound = max_poly_bound + t3_inv_bound + cal_inv_bound
                inv_certs.append(
                    {
                        "regime_idx": r_idx,
                        "w": [round(float(x), 6) for x in w_inv],
                        "base_and_poly_slot_bound_inf": round(max_poly_bound, 10),
                        "t3_slot_interval_bound": round(t3_inv_bound, 10),
                        "calibrator_interval_bound": round(cal_inv_bound, 10),
                        "calibrator_lipschitz": round(cal_lipschitz, 8),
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


def evaluate_suite_a_hard(
    seed: int,
    env: SuiteAHardEnvironment,
    theorist: ColdStartTheoristV2,
    formal_cert: Dict[str, Any],
) -> Dict[str, Any]:
    cfg = env._cfg
    r1_regimes = [rm for rm in theorist.regime_models if any(24 <= e < 48 for e in rm["ep_indices"])]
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
    r0_regs = [rm for rm in theorist.regime_models if any(0 <= e < 24 for e in rm["ep_indices"])]
    r0_inv_ok = False
    for rm in r0_regs:
        if rm["invariant"] is not None:
            if abs(float(np.dot(rm["invariant"]["w"], cfg.r0_w))) >= 0.96:
                r0_inv_ok = True
    matched_laws += int(r0_inv_ok) + conf_hits

    r2_regs = [rm for rm in theorist.regime_models if any(48 <= e < 72 for e in rm["ep_indices"])]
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

    r3_regs = [rm for rm in theorist.regime_models if any(72 <= e < 96 for e in rm["ep_indices"])]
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
        in_r1 = bool(eps_set & set(range(24, 48)))
        in_r2 = bool(eps_set & set(range(48, 72)))
        in_r3 = bool(eps_set & set(range(72, 96)))
        for s, dmap in rm["approved_slots"].items():
            for d, rec in dmap.items():
                total_app += 1
                w = rec["winner"]
                valid_s = False
                if in_r1:
                    for p in cfg.r1_probes:
                        if s == p["a_probe"] and w["family"] == p["family"] and d == p["d"]:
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

    rng_ood = np.random.default_rng(int(seed) + 809001)
    ood_sq_errs: List[float] = []
    with torch.no_grad():
        for reg_id in range(4):
            ep_mid = reg_id * 24 + 12
            r_idx = 0
            for idx_rm, rm in enumerate(theorist.regime_models):
                if ep_mid in rm["ep_indices"]:
                    r_idx = idx_rm
                    break
            n_reg = max(1, int(theorist.net.hypothesis_gate_weights.active_regime_count.item()))
            rp = torch.zeros((1, n_reg), dtype=torch.float32)
            rp[0, min(r_idx, n_reg - 1)] = 1.0
            x_ood = rng_ood.uniform(-1.5, 1.5, size=(40, 6)).astype(np.float32)
            a_ood = rng_ood.integers(0, 5, size=40, dtype=np.int64)
            pa_ood = rng_ood.integers(-1, 5, size=40, dtype=np.int64)
            y_true = np.stack(
                [env.transition_noiseless(reg_id, x_ood[i], int(pa_ood[i]), int(a_ood[i])) for i in range(40)]
            )
            y_pred = theorist.net.forward_step(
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
            if 84 in rm["ep_indices"]:
                r3_idx = idx_rm
        r2_idx = 0
        for idx_rm, rm in enumerate(theorist.regime_models):
            if 60 in rm["ep_indices"]:
                r2_idx = idx_rm
        for inst in range(6):
            x_init = np.zeros(6, dtype=np.float64)
            x_init[ch["k0"]] = 0.25 + 0.05 * inst
            h = 3 if inst < 3 else 4
            seq_true = [ch["a0"], ch["a1"], ch["a2"]] if h == 3 else [ch["a0"], ch["a0"], ch["a1"], ch["a2"]]
            x_sim = x_init.copy()
            pa_sim = -1
            for act_s in seq_true:
                x_sim = env.transition_noiseless(3, x_sim, pa_sim, act_s)
                pa_sim = act_s
            tasks.append((3, r3_idx, x_init, h, ch["d_goal"], float(x_sim[ch["d_goal"]]), 0.15))
        for inst in range(2):
            x_init = np.zeros(6, dtype=np.float64)
            x_init[l2["k_t3"]] = l2["s_dir"] * (l2["th"] + 0.55 + 0.1 * inst)
            x_sim = env.transition_noiseless(2, x_init, -1, l2["a_t3"])
            x_sim = env.transition_noiseless(2, x_sim, l2["a_t3"], l2["a_t3"])
            tasks.append((2, r2_idx, x_init, 2, l2["d_t3"], float(x_sim[l2["d_t3"]]), 0.15))

        successes = 0
        n_reg = max(1, int(theorist.net.hypothesis_gate_weights.active_regime_count.item()))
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
                        x_roll = theorist.net.forward_step(
                            x_roll, p_roll, act_col, rp_1,
                            planning_union=False, use_theories=use_theories, clamp_rollout=True,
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
    hooks = theorist.make_causal_ablation_hooks()
    causal_a["no_plan_use_theories"] = _run_suite_a_planning(use_theories=False)
    hooks["remove_discovered_theories"]()
    causal_a["remove_discovered_theories"] = _run_suite_a_planning(use_theories=True)
    hooks["shuffle_discovered_theories"]()
    causal_a["shuffle_discovered_theories"] = _run_suite_a_planning(use_theories=True)
    theorist.restore_clean_snapshot()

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
    }


def compute_suite_b_kstep_rollout_mse(
    seed: int,
    baseline_root: Path,
    rollout_seq_fn: Callable[[np.ndarray, np.ndarray, int], np.ndarray],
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
            h = initial(ep.x0.copy())
            for t in range(16):
                if t in (0, 5, 10) and t + 5 <= 16:
                    src = int(ep.actions[t - 1]) if t > 0 else -1
                    for k in range(1, 6):
                        seq_k = ep.actions[t:t + k][None, :]
                        pred_k = rollout_seq_fn(h, seq_k, src)[0]
                        errs[k].append(float(np.mean((pred_k - x_seq[t + k]) ** 2)))
                h = advance(h, int(ep.actions[t]), ep.outcomes[t])
    return {str(k): round(float(np.mean(errs[k])), 6) for k in range(1, 6)}


def _arm_flags(arm: str) -> Dict[str, bool]:
    return {
        "active_inquiry": arm not in ("c12_passive_inquiry_control",),
        "use_split_fdr": arm not in ("c12_insample_unadjusted_ablation", "all_pairs_ungated_control"),
        "pure_symbolic_no_grad": arm == "c12_pure_symbolic_no_grad",
        "ungated": arm == "all_pairs_ungated_control",
    }


def run_arm(
    arm: str,
    dev_seeds: Sequence[int],
    baseline_root: Path,
    artifacts_dir: Path,
    v09_ref: WorldModel,
) -> Dict[str, Any]:
    flags = _arm_flags(arm)
    suite_a_rows: List[Dict[str, Any]] = []
    suite_b_rows: List[Dict[str, Any]] = []
    manifest: Dict[str, str] = {}
    raw_artifacts: Dict[str, str] = {}
    seed_audits: List[Dict[str, Any]] = []
    t_start = perf_counter()
    suite_a_trigger = {11, 23, 30, 35, 40, 47, 59, 71, 83} if flags["active_inquiry"] else {23, 47, 71}
    suite_b_trigger = {23, 47, 71, 95, 119} if flags["active_inquiry"] else {47, 95}

    for seed in dev_seeds:
        t_seed = perf_counter()
        env_a = SuiteAHardEnvironment(seed)
        th_a = ColdStartTheoristV2(
            v09_ref.net,
            seed,
            active_inquiry=flags["active_inquiry"],
            use_split_fdr=flags["use_split_fdr"],
            pure_symbolic_no_grad=flags["pure_symbolic_no_grad"],
            ungated=flags["ungated"],
            allow_self_k_seq=False,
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
            if ep_idx in suite_a_trigger:
                th_a.update_and_discover(finalize=False)
        th_a.update_and_discover(finalize=True)
        th_a.make_eval_callables()
        formal_cert_a = verify_formal_theories_full_map(th_a)
        res_a = evaluate_suite_a_hard(seed, env_a, th_a, formal_cert_a)
        suite_a_rows.append(res_a)

        sess_b = BlindEnvSession(int(seed), baseline_root, episode_seed_offset=0)
        th_b = ColdStartTheoristV2(
            v09_ref.net,
            seed + 13,
            active_inquiry=flags["active_inquiry"],
            use_split_fdr=flags["use_split_fdr"],
            pure_symbolic_no_grad=flags["pure_symbolic_no_grad"],
            ungated=flags["ungated"],
            allow_self_k_seq=True,
        )
        for ep_idx in range(sess_b.total_episodes):
            selector = (
                (lambda h, ei, tt, _th=th_b: _th.select_action(h, ei, tt))
                if flags["active_inquiry"]
                else None
            )
            ep = sess_b.collect_episode(selector)
            th_b.record_episode(ep.x0, ep.actions, ep.outcomes)
            if ep_idx in suite_b_trigger:
                th_b.update_and_discover(finalize=False)
        th_b.update_and_discover(finalize=True)

        pred_fn, roll_fn = th_b.make_eval_callables()
        k_mse = compute_suite_b_kstep_rollout_mse(seed, baseline_root, roll_fn)
        hooks = th_b.make_causal_ablation_hooks() if arm == "c12_split_fdr_active_full" else None
        eval_b = evaluate_blind_learner(
            seed=int(seed),
            baseline_root=baseline_root,
            predict_batch_fn=pred_fn,
            rollout_seq_fn=roll_fn,
            discovered_specs=th_b.discovered_specs,
            discovered_slots=th_b.discovered_slots,
            gate_events=th_b.gate_events,
            causal_ablation_hooks=hooks,
        )
        th_b.restore_clean_snapshot()

        ckpt_name = f"ckpt_seed_{seed}_{arm}.pt"
        ckpt_path = artifacts_dir / ckpt_name
        ckpt_ok = verify_checkpoint_roundtrip(th_b, ckpt_path, formal_cert=formal_cert_a)
        perturb_res = run_forward_perturbation_audits(th_b)
        grad_audit = compute_seed_gradient_audit(th_b)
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
            "perturbations": perturb_res,
            "gradient_ownership_audit": grad_audit,
        }
        seed_json_path.write_text(json.dumps(seed_doc, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        manifest[ckpt_name] = sha256_file(ckpt_path)
        manifest[seed_json_name] = sha256_file(seed_json_path)
        raw_artifacts[ckpt_name] = str(ckpt_path)
        raw_artifacts[seed_json_name] = str(seed_json_path)

        disc = eval_b["discovery"]
        plan = eval_b["planning"]
        ci = eval_b.get("causal_interventions", {})
        a_rec = disc.get("A_recall")
        if a_rec is None:
            m_names = disc.get("matched_names", [])
            a_matches = [m for m in m_names if str(m).startswith(("A_", "A:", "A/"))]
            if any(str(m).startswith(("B_", "B:", "C_", "C:")) for m in m_names):
                a_rec = float(len(a_matches)) / 2.0
            else:
                a_rec = float(disc["non_old_recall"])
        suite_b_rows.append(
            {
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
                "matched_names": disc["matched_names"],
                "causal_interventions": ci,
                "checkpoint_only_inference_verified": bool(ckpt_ok),
                **perturb_res,
            }
        )
        seed_audits.append(grad_audit)

    wall_s = round(perf_counter() - t_start, 3)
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

    out: Dict[str, Any] = {
        "ablation": arm,
        "seeds": len(dev_seeds),
        "wall_seconds_total": wall_s,
        "mean_wall_seconds": round(wall_s / max(1, len(dev_seeds)), 3),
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
        "suite_b_per_seed": suite_b_rows,
        "checkpoint_only_inference_verified": bool(all(r["checkpoint_only_inference_verified"] for r in suite_b_rows)),
        "forward_usage_perturbation_all_passed": bool(all(r["forward_usage_perturbation_passed"] for r in suite_b_rows)),
        "v09_ref_zero_forward_dependency_passed": bool(all(r["v09_ref_zero_forward_dependency_passed"] for r in suite_b_rows)),
        "gradient_ownership_audit": arm_grad_audit,
        "_manifest": manifest,
        "_raw_artifacts": raw_artifacts,
    }
    if arm == "c12_split_fdr_active_full":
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
    for old_f in list(artifacts_dir.glob("ckpt_seed_*.pt")) + list(artifacts_dir.glob("seed_*.json")):
        old_f.unlink(missing_ok=True)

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

    total_t0 = perf_counter()
    ablations: Dict[str, Any] = {}
    checkpoint_manifest: Dict[str, str] = {}
    raw_artifacts: Dict[str, str] = {}

    for arm in ARMS:
        res = run_arm(arm, dev_seeds, baseline_root, artifacts_dir, v09_ref)
        checkpoint_manifest.update(res.pop("_manifest", {}))
        raw_artifacts.update(res.pop("_raw_artifacts", {}))
        ablations[arm] = res

    wall_total = round(perf_counter() - total_t0, 3)
    prim = ablations["c12_split_fdr_active_full"]
    pass_arm = ablations["c12_passive_inquiry_control"]
    insamp_arm = ablations["c12_insample_unadjusted_ablation"]
    sym_arm = ablations["c12_pure_symbolic_no_grad"]
    neg_arm = ablations["all_pairs_ungated_control"]

    active_vs_passive_gain = round(
        prim["suite_a_mean_confounded_discrimination_acc"] - pass_arm["suite_a_mean_confounded_discrimination_acc"],
        4,
    )
    fdr_red = round(insamp_arm["suite_a_mean_false_discovery_rate"] - prim["suite_a_mean_false_discovery_rate"], 4)
    fsr_red = round(insamp_arm["mean_false_slot_approval_rate"] - prim["mean_false_slot_approval_rate"], 4)
    v09_all_cold = bool(all(ablations[a]["v09_ref_zero_forward_dependency_passed"] for a in ARMS))
    ckpt_all = bool(all(ablations[a]["checkpoint_only_inference_verified"] for a in ARMS))
    perturb_all = bool(all(ablations[a]["forward_usage_perturbation_all_passed"] for a in ARMS))
    grad_all = bool(all(ablations[a]["gradient_ownership_audit"]["contract_satisfied"] for a in ARMS))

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
        "ablation": "c12_split_fdr_active_full",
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
        "insample_ablation_suite_a_fdr": insamp_arm["suite_a_mean_false_discovery_rate"],
        "insample_ablation_suite_b_false_slot_approval_rate": insamp_arm["mean_false_slot_approval_rate"],
        "fdr_reduction_vs_insample_ablation": fdr_red,
        "fsr_reduction_vs_insample_ablation": fsr_red,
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
        "passive_inquiry_mean_recall": pass_arm["mean_recall"],
        "passive_inquiry_mean_eligible_success_rate": pass_arm["mean_eligible_success_rate"],
        "pure_symbolic_no_grad_mean_recall": sym_arm["mean_recall"],
        "pure_symbolic_no_grad_mean_eligible_success_rate": sym_arm["mean_eligible_success_rate"],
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
        "data": {"clean": True, "details": "ColdStartTheoristV2 consumes strictly blind numeric (x_t, a_t, x_{t+1}) streams from BlindEnvSession and SuiteAHardEnvironment; zero oracle specs or regime boundaries enter learner data."},
        "prompts": {"clean": True, "details": "No world formulas, phase schedules, decoupling sequences, true axes, or true thresholds appear in any Core prompt or learner context."},
        "teacher_signals": {"clean": True, "details": "external_knowledge_transfer=false; zero external-agent solved theories or teacher labels injected into any Core path."},
        "rewards": {"clean": True, "details": "Active inquiry uses internal inter-theory predictive divergence and threshold-straddling lookahead only; zero oracle reward or goal leakage."},
        "model_initialization": {"clean": True, "details": "All 5 arms initialize ColdStartTheoryNetV2 from cold-start episode-0 state with frozen FixedOrthogonalBasisV2; v09_sparse_backbone_ref verified 0.0 forward dependency by perturbation."},
        "memory": {"clean": True, "details": "Each seed runs independently from episode 0 with empty episodic memory; zero cross-seed or cross-cycle checkpoint reuse."},
        "training_loss": {"clean": True, "details": "Split-sample D_select/D_confirm OLS/Huber law estimation and Adam on K=5 unrolled rollout consistency + symbolic anchor + calibrator L2 solely on observed blind transitions."},
        "evaluation_path": {"clean": True, "details": "evaluate_blind_learner, SuiteA-Hard OOD/planning eval, verify_formal_theories_full_map, and post-hoc causal controls run strictly under torch.no_grad() after training."},
    }

    empirical_vs_formal_audit = {
        "verification_domain": "HYBRID",
        "formal_verified_by_axioms": True,
        "empirical_verified_by_independent_observation": True,
        "environment_causal_experiment_performed": True,
        "internal_model_causal_intervention_performed": True,
        "formal_proof_establishes_empirical_law": False,
        "details": "Formal full-map verification composes F_base + F_slots + F_calibrator via symbolic 70-term polynomial bounds and exact Lipschitz/tanh interval bounds over [-1.5, 1.5]^6 with strict u!=v DAG acyclicity; empirical evaluation runs held-out SuiteA-Hard OOD/planning and sealed Suite B BlindEnvSession; active 3-step inquiry intervenes in the environment and causal hooks intervene in the model.",
    }

    discovery_provenance_audit = {
        "independent_core_discovery_eligible": False,
        "human_specified_prior": "Frozen 70-term orthogonal basis (deg<=4 Chebyshev + T1*T1, T2*T1 cross-terms), T0-T4 law templates, 50/50 split-sample Student-t + B=200 permutation BH-FDR (q=0.05), robust trimmed/IQR sigma_0, K=5 rollout consistency objective, and full-map symbolic/Lipschitz verifier rules.",
        "external_research_agent": "EXTERNAL_RESEARCH_AGENT authored Cycle 12 H-P18-C12, SuiteA-Hard 3-step confounded benchmark, 5-arm ablation matrix, gradient ownership contract, and falsifiers prior to blind execution.",
        "protomind_core_generated": "Per-seed discovered symbolic T0-T4 law specs, changepoints, regime posteriors, full-map proof certificates, and ckpt_seed_*.pt checkpoints generated autonomously from blind streams without oracle exposure.",
        "evaluator_only": "BlindEnvSession BlindWorldSpec, suite(seed) tasks, and _SuiteAHardWorldConfig hidden configs strictly firewalled inside post-hoc evaluators.",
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
