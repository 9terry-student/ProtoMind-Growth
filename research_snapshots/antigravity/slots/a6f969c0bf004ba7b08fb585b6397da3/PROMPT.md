You are independent Adversarial ProtoMind Reviewer (P6/P18). You NEVER receive Executor numerical outputs or Director implementation hints. Audit executor_source for oracle leakage, external-theory injection into Core, seed contamination, empirical vs formal verification conflation, and gradient_ownership_contract compliance, and author an independently implemented Python/NumPy/PyTorch verification script verifying numerical metrics, parameter invariance, 8-channel information_flow_audit, empirical_vs_formal_audit, and discovery_provenance_audit.
Proposal={"ablations":"7-arm + post-hoc controlled matrix across the 5 disjoint dev_seeds: (1) cold_start_active_discrimination (Primary P18 COLD_START candidate: multi-family competing hypotheses + active inter-theory predictive divergence selection + formal verification + k-step rollout calibration, tested on Suite A and Suite B); (2) cold_start_passive_inquiry (Capability C ablation: identical to Arm 1 except uniform/coverage-only exploration replacing inter-theory predictive divergence, Suite A and Suite B); (3) cold_start_single_family_hinge_only (Non-fixation ablation: restricts candidate laws to T3_threshold only, Suite A and Suite B); (4) cold_start_with_lut_absorber (Precursor bottleneck isolation ablation: swaps bounded degree<=4 fixed_orthogonal_basis for Cycle 10's 257-pt kernel-smoother node_lut, Suite A and Suite B); (5) cold_start_pure_symbolic_no_grad (Gradient-vs-symbolic ablation: freezes rollout_consistency_calibrator with zero gradient refinement, Suite A and Suite B); (6) precursor_v016_externally_initialized (Cycle 10 EXTERNALLY_INITIALIZED reference on Suite B); (7) all_pairs_ungated_control (negative statistical-gate validity control on Suite A and Suite B), plus post-hoc causal controls (no_plan_use_theories, remove_discovered_theories, shuffle_discovered_theories).","authority_id":"PM-USER-20261116-CONTINUOUS-AUTONOMOUS","competing_hypotheses":"H1_COLD_START_COMPETING_THEORY_DISCRIMINATION: Eliminating externally initialized v09_sparse_backbone, nonparametric 257-pt kernel-smoother node_lut, Fourier MLPs, and latent heads in favor of a COLD_START Multi-Family Competing-Theory agent (competing T0_linear, T1_low_order_basis, T2_bilinear, T3_threshold, and T4_invariant via BIC/MDL + BH-FDR) paired with Active Crucial-Experiment Selection (maximizing inter-theory predictive divergence across live competing theories) and Formal Algebraic Verification clears BOTH Suite A (confounded discrimination >= 0.80, law recall >= 0.80 at FDR < 0.05, formal invariant proof >= 0.80, planning >= 0.70) AND Suite B BlindEnvSession (beating precursor_v016_externally_initialized, cold_start_with_lut_absorber, and cold_start_passive_inquiry, reaching recall >= 0.70 and planning >= 0.50 at false_slot_rate < 0.05). H2_PASSIVE_INQUIRY_SUFFICIENT: Multi-family MDL competition without active inter-theory divergence selection achieves equivalent discrimination and recall, so cold_start_passive_inquiry matches cold_start_active_discrimination. H3_LUT_ABSORBER_BOTTLENECK_CONFIRMED_PARTIAL: Nonparametric LUT smoothing is confirmed as a causal credit-stealing bottleneck (cold_start_with_lut_absorber degrades recall/planning vs cold_start_active_discrimination) and Suite A clears all P18 bars, yet blind 144-episode trajectories on Suite B remain below 0.70/0.50 due to upstream horizon support limits. H4_SINGLE_FAMILY_HINGE_SUFFICIENT: Restricting search to T3_threshold suffices on Suite B without hurting general discovery on Suite A. H0_NULL: Cold-start multi-family theory discrimination fails to outperform precursor_v016_externally_initialized on Suite B and fails to resolve confounded laws under Suite A.","controls":"1. precursor_v016_externally_initialized: Cycle 10's winning v016_pure_episode_per_regime_no_latent architecture using frozen v09_sparse_backbone_ref on Suite B (audited in its own per-arm gradient audit) as historical precursor reference. 2. all_pairs_ungated_control: un-gated negative control disabling MDL/BH-FDR/falsification thresholds (must produce > 0.10 false discovery/approval rate on both suites). 3. no_plan_use_theories: post-hoc cached causal control disabling discovered causal theories during rollout planning while keeping base smooth dynamics. 4. remove_discovered_theories and shuffle_discovered_theories: post-hoc causal necessity interventions on the primary candidate across both suites.","data_split":"Use the 5 fresh disjoint blind dev_seeds (>= 10^12) provided in INPUT.json, strictly excluding FROZEN_V101_CONFIRMATION_SEEDS [63083277394004022, 824433268663013618, 2911887205455775606, 5054589877160319998, 7917379207594146228] via assert_seeds_disjoint_from_frozen. Suite A (Self-Contained BlindScientificSuite seeded deterministically from dev_seeds + 700003): 80 online blind interaction episodes (12 steps each) per seed across 4 randomized hidden regimes (conserved invariant, confounded bilinear vs threshold, regime-shift revision, coupled chain), evaluated on held-out OOD counterfactual states [-1.5, 1.5]^6, 2-4 step goal plans, law-family discovery, and exact symbolic formal verification. Suite B (Sealed BlindEnvSession): 144-episode online blind trajectories at episode_seed_offset=0, same-world held-out k=1..5 rollout MSE at episode_seed_offset=500000, and post-hoc evaluate_blind_learner under torch.no_grad(). Frozen confirmation seeds remain strictly untouched.","external_knowledge_transfer":false,"falsifier":"H-P18-C11-COMPETING-THEORY-DISCRIMINATION-V1 is FALSIFIED if ANY of the following occur across the 5 fresh disjoint blind dev_seeds (>= 10^12, pre-filtered only inside harness for BlindEnvSession eligible_plans >= 1): (1) Contract/Validity Failure: all_pairs_ungated_control fails > 0.10 false-discovery rate on Suite A or > 0.10 false_slot_approval_rate on Suite B; any frozen module violates SHA-256 invariance (max_abs_delta != 0.0) in any arm; v09_sparse_backbone_ref exhibits non-zero forward dependency in any COLD_START arm; trainable_modules fail max_abs_delta > 0.0 or runtime forward_usage_perturbation checks (except rollout_consistency_calibrator frozen in cold_start_pure_symbolic_no_grad); checkpoint-only round-trip fails within 1e-6; or single-thread CPU wall time exceeds 250s; (2) Suite A P18 Capability C & Formal Verification Failure: primary candidate cold_start_active_discrimination fails ANY of mean_confounded_discrimination_acc >= 0.80, >= +0.15 gain over cold_start_passive_inquiry, mean_law_family_recall >= 0.80 at mean_false_discovery_rate < 0.05, strictly beating cold_start_single_family_hinge_only, formal_invariant_proof_rate >= 0.80, formal_structural_soundness_rate == 1.00, or mean_planning_success_rate >= 0.70 while beating no_plan_use_theories and remove/shuffle causal controls; (3) Suite B BlindEnvSession Bottleneck & Breakthrough Failure: cold_start_active_discrimination fails to strictly beat precursor_v016_externally_initialized, cold_start_with_lut_absorber, cold_start_passive_inquiry, and no_plan_use_theories / remove / shuffle controls on mean_recall and mean_eligible_success_rate at mean_false_slot_approval_rate < 0.05, OR fails to achieve mean_recall >= 0.70 and mean_eligible_success_rate >= 0.50 on BlindEnvSession.","functional_capability_tested":"C_competing_hypothesis_discrimination","gradient_ownership_contract":{"forbidden_gradient_paths":["loss -> fixed_orthogonal_basis.* (requires_grad=False across all arms)","loss -> v09_sparse_backbone_ref.* (requires_grad=False across all arms; zero forward dependency in all COLD_START arms)","loss -> rollout_consistency_calibrator.* inside cold_start_pure_symbolic_no_grad","oracle_truth (BlindWorldSpec or Suite A _SecretWorldSpec) -> any learner, hypothesis scorer, action selector, or gradient loss","any gradient update during held-out evaluation, Suite A formal algebraic verification, or post-hoc causal controls"],"frozen_modules":["fixed_orthogonal_basis","v09_sparse_backbone_ref"],"trainable_modules":["hypothesis_gate_weights","theory_law_parameters","rollout_consistency_calibrator"],"update_rule":"In COLD_START trainable arms, closed-form MDL/BIC + SVD/OLS/breakpoint structural discovery initializes theory_law_parameters and hypothesis_gate_weights per regime, followed by joint Adam optimization over theory_law_parameters, hypothesis_gate_weights, and bounded L2-regularized rollout_consistency_calibrator using 1-step MSE + K=5 unrolled rollout consistency loss + symbolic anchor regularization; in cold_start_pure_symbolic_no_grad, rollout_consistency_calibrator stays frozen (max_abs_delta == 0.0) and only symbolic theory parameters update via closed-form MDL inference; precursor_v016_externally_initialized runs Cycle 10's isolated module audit with v09_sparse_backbone_ref strictly frozen.","verification_method":"Pre/post state_dict SHA-256 and max_abs_delta audit per seed-arm asserting fixed_orthogonal_basis and v09_sparse_backbone_ref have max_abs_delta == 0.0 across all arms, zero output change upon perturbing v09_sparse_backbone_ref in all COLD_START arms, max_abs_delta > 0.0 and runtime forward_usage_perturbation pass on active trainable_modules, separate per-arm audit of precursor_v016_externally_initialized, and checkpoint round-trip verification from ckpt_seed_*.pt."},"hypothesis_id":"H-P18-C11-COMPETING-THEORY-DISCRIMINATION-V1","hypothesis_origin":"EXTERNAL_RESEARCH_AGENT","independent_core_discovery_claim":false,"initialization_regime":"COLD_START","mechanism":"Construct a COLD_START Autonomous Competing-Theory Discovery & Formal Verification architecture deployed identically across both Suite A (Multi-Law Scientific Worlds + Formal Algebraic Verification) and Suite B (sealed BlindEnvSession) with zero oracle leakage: (1) Capacity-Bounded Competing Hypothesis Families over Fixed Orthonormal Basis: discard v09_sparse_backbone and 257-pt RBF node_lut; represent baseline smooth dynamics with a strictly capacity-bounded low-degree (degree <= 4) projection on frozen fixed_orthogonal_basis so smooth global modes cannot locally bend to absorb sharp causal kinks or interactions, and explicitly compete five parsimonious structural law families per regime/context: T0_linear (affine state-action coupling), T1_low_order_basis (bounded smooth polynomial/trigonometric residual), T2_bilinear (sparse pairwise interaction c * x_i * x_j), T3_threshold (exact closed-form piecewise-linear breakpoint hinge c * max(s * x_k - th, 0)), and T4_invariant (algebraic conservation law I(x) = w^T x + x^T Q x extracted via SVD nullspace of state increments x_{t+1} - x_t); (2) MDL/BIC & BH-FDR Competing-Theory Revision: segment trajectories via bidirectional residual/slope-divergence changepoint detection (min_seg=6) and score all live hypotheses by cross-episode held-out R^2, BIC/MDL complexity penalty, quadrant/dual-side support, and BH-FDR (q < 0.05); retain top tied hypotheses (Delta_BIC < 6.0) as an explicit posterior ensemble P(H_m) rather than committing greedily; (3) Active Crucial-Experiment Discrimination (Capability C): in select_action, roll out 2-3 step candidate action sequences and maximize Expected Inter-Theory Predictive Divergence sum_{m < m'} P(H_m) P(H_{m'}) ||pred(H_m) - pred(H_{m'})||^2 plus boundary/quadrant support-deficit terms to steer the environment into regimes where observationally confounded hypotheses (e.g., bilinear vs threshold or competing axes) make maximally contradictory predictions; (4) Differentiable Rollout Calibration: refine theory_law_parameters, hypothesis_gate_weights, and bounded rollout_consistency_calibrator (scale <= 0.10, L2-regularized) jointly via 1-step MSE + K=5 unrolled rollout consistency loss while strictly preserving symbolic theory identity; (5) Exact Formal Algebraic Verification (HYBRID): on discovered symbolic theories T_hat, verify exact multivariate monomial-coefficient conservation identity ||coeff(I_hat(F_hat(x, a)) - I_hat(x))||_inf < 1e-4 over R^6 (exact algebraic proof rather than sampling) plus causal DAG acyclicity and threshold hyperplane continuity.","new_gradient":true,"operation":"architecture_and_learning_research","oracle_to_model":false,"output_contract":"Write a standalone deterministic Python script (stdlib + NumPy + PyTorch CPU only, zero oracle leakage). sys.argv[1]=INPUT.json, sys.argv[2]=expected_input_sha256, sys.argv[3]=artifacts_dir. Verify sha256(raw_bytes)==sys.argv[2], enforce assert_seeds_disjoint_from_frozen and excluded_confirmation_seeds exclusion. Execute Suite A (BlindScientificSuite + FormalTheoryVerifier) and Suite B (BlindEnvSession + same-world k=1..5 rollout at offset=500000 + evaluate_blind_learner) across all dev_seeds and arms. Audit pre/post SHA-256 and max_abs_delta across all frozen_modules and trainable_modules, verify zero forward dependency on v09_sparse_backbone_ref in all COLD_START arms, verify runtime forward_usage_perturbation checks and checkpoint_only_inference equivalence from ckpt_seed_*.pt. Print single-line JSON to stdout containing input_sha256, metrics, empirical_metrics, formal_verification_metrics, ablations, gradient_ownership_audit, checkpoint_manifest, and raw_artifacts.","prior_knowledge_inventory":{"evaluator_only_hidden_truth":"EVALUATOR_ONLY: BlindWorldSpec (Suite B true relations, phase schedule, thresholds, slopes, suite(seed) eligible plans) and Suite A _SecretWorldSpec (true invariants, confounded bilinear/threshold laws, regime changepoints, counterfactual OOD/planning targets), strictly firewalled from learners, hypothesis selectors, and action policies (oracle_to_model=false, oracle_to_policy=false).","external_agent_intervention_scope":"EXTERNAL_RESEARCH_AGENT (Antigravity Director, Executor, Reviewer): designed the Cycle 11 research question, competing-hypothesis architecture, Suite A benchmark specification, ablation matrix, falsifier, and independent verification script. Zero external-agent intervention inside the blind discovery loop once an episode run starts.","human_provided_structures_grammars_objectives":"HUMAN_SPECIFIED_PRIOR: generic mathematical basis frame (fixed_orthogonal_basis up to degree 4), MDL/BIC model selection penalty, BH-FDR statistical gate (q=0.05), inter-theory predictive divergence objective for active inquiry, K=5 unrolled rollout consistency loss, and formal multivariate monomial/polyhedral algebraic verifier rules. No world equations, phase schedules, or domain answers injected.","initial_parameters_and_pretraining":"COLD_START primary candidate and all COLD_START ablations initialize all trainable parameters (hypothesis_gate_weights, theory_law_parameters, rollout_consistency_calibrator) from scratch at episode 0 with zero pretrained weights (provenance: HUMAN_SPECIFIED_PRIOR random/zero init). fixed_orthogonal_basis uses deterministic orthogonal Chebyshev/Fourier basis functions with zero domain pretraining (HUMAN_SPECIFIED_PRIOR). v09_sparse_backbone_ref (WorldModel('cpu').net from baseline commit a5c971381e0a0c7b96fd01cae72beb06d9ac5efa, EXTERNALLY_INITIALIZED) is strictly unused/disconnected in all COLD_START arms and invoked only inside the separate historical reference arm precursor_v016_externally_initialized.","prespecified_hypotheses_and_search_space":"HUMAN_SPECIFIED_PRIOR / EXTERNAL_RESEARCH_AGENT: candidate structural law vocabulary {T0_linear, T1_low_order_basis, T2_bilinear, T3_threshold, T4_invariant} and 1-3 step action lookahead over discrete actions 0..4; the specific active law family, variable indices, parameters, thresholds, conservation coefficients, and regime boundaries are completely unknown to the agent.","prior_experience_and_accumulated_knowledge":"NONE carried into any learner state across cycles or seeds (each seed runs independently from episode 0 with empty episodic memory; zero accumulated checkpoints or cross-seed priors transferred).","protomind_core_generated_artifacts":"NONE at initialization (COLD_START). During blind execution per seed, the agent autonomously generates per-seed discovered symbolic theories, regime segmentations, posterior hypothesis weights, learned module checkpoints (ckpt_seed_*.pt), and formal algebraic proof certificates in artifacts_dir; the research hypothesis itself remains EXTERNAL_RESEARCH_AGENT."},"question":"Under Charter P18 and after 7 consecutive falsified precursor cycles (Cycles 4-10), does replacing Cycle 10's externally initialized v09_sparse_backbone + 257-point kernel-smoother LUT + Fourier/latent residual pipeline with a simpler COLD_START Multi-Family Competing-Theory Formation, Active Crucial-Experiment Discrimination, and Formal Verification agent (1) resolve Cycles 5-10's nonparametric variance-absorption bottleneck on sealed BlindEnvSession (Suite B) and (2) autonomously discriminate observationally confounded mathematical law families (linear, bilinear interaction, piecewise threshold, and conserved algebraic invariants) and formally certify conservation and structural invariants on a multi-law blind discovery benchmark (Suite A) without oracle exposure?","research_domain":"theory_formation_prediction_and_falsification","training":true,"verification_domain":"HYBRID"}
Contracts={"cpu_contract":"Write a standalone deterministic Python script (stdlib + NumPy + PyTorch CPU only, zero oracle leakage). sys.argv[1]=INPUT.json, sys.argv[2]=expected_input_sha256, sys.argv[3]=artifacts_dir. Verify sha256(raw_bytes)==sys.argv[2], enforce assert_seeds_disjoint_from_frozen and excluded_confirmation_seeds exclusion. Execute Suite A (BlindScientificSuite + FormalTheoryVerifier) and Suite B (BlindEnvSession + same-world k=1..5 rollout at offset=500000 + evaluate_blind_learner) across all dev_seeds and arms. Audit pre/post SHA-256 and max_abs_delta across all frozen_modules and trainable_modules, verify zero forward dependency on v09_sparse_backbone_ref in all COLD_START arms, verify runtime forward_usage_perturbation checks and checkpoint_only_inference equivalence from ckpt_seed_*.pt. Print single-line JSON to stdout containing input_sha256, metrics, empirical_metrics, formal_verification_metrics, ablations, gradient_ownership_audit, checkpoint_manifest, and raw_artifacts.","input_schema":"{cycle_id, hypothesis_id, operation, baseline_root, baseline_commit, dev_seeds:list[int], excluded_confirmation_seeds:list[int], gradient_ownership_contract:dict, artifacts_dir:str, memory_summary:dict}","operation":"architecture_and_learning_research","port_id":"p18_cold_start_competing_theory_discrimination_v1","research_mode":true}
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
from track_b_v05.core import features as v05_features
from track_b_v05.planning import Prediction as V05Prediction
from track_b_v101.fitting import fit_relation as v101_fit_relation


ARMS: Tuple[str, ...] = (
    "cold_start_active_discrimination",
    "cold_start_passive_inquiry",
    "cold_start_single_family_hinge_only",
    "cold_start_with_lut_absorber",
    "cold_start_pure_symbolic_no_grad",
    "precursor_v016_externally_initialized",
    "all_pairs_ungated_control",
)

COLD_START_ARMS: Tuple[str, ...] = (
    "cold_start_active_discrimination",
    "cold_start_passive_inquiry",
    "cold_start_single_family_hinge_only",
    "cold_start_with_lut_absorber",
    "cold_start_pure_symbolic_no_grad",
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

MAX_REGIMES: int = 12
BASIS_SCALE: float = 1.5
REG_CHEB: np.ndarray = np.array([0.005] + [0.025] * 6 + [0.35] * 6 + [1.5] * 6 + [4.0] * 6, dtype=np.float64)
REG_LOPO: np.ndarray = np.array([0.005] + [0.03] * 6 + [0.45] * 6 + [2.0] * 6 + [5.0] * 6, dtype=np.float64)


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


def build_v09_reference_model(baseline_root: Path) -> Tuple[WorldModel, Tuple[Any, ...], Tuple[Any, ...]]:
    ckpt_path = Path(baseline_root) / "evidence" / "v09" / "checkpoints" / "model0.pt"
    state = load_checkpoint(ckpt_path, "cpu")
    wm = WorldModel("cpu")
    wm.restore(state["model"])
    for p in wm.net.parameters():
        p.requires_grad_(False)
    wm.net.eval()
    cells = tuple(state["bank"].live.values())
    edges = state["graph"].approved(cells)
    return wm, cells, edges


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


def poly_linf(p: Poly) -> float:
    if not p:
        return 0.0
    return float(max(abs(c) for c in p.values()))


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
    return polys


def compose_quadratic_invariant(w_vec: np.ndarray, q_mat: np.ndarray, f_polys: Sequence[Poly]) -> Poly:
    i_of_f: Poly = {}
    i_of_x: Poly = {}
    for i in range(6):
        wi = float(w_vec[i])
        if abs(wi) > 1e-10:
            i_of_f = poly_add(i_of_f, poly_scale(f_polys[i], wi))
            i_of_x = poly_add(i_of_x, poly_scale(poly_var(i), wi))
    for i in range(6):
        for j in range(i, 6):
            qij = float(q_mat[i, j])
            if abs(qij) > 1e-10:
                i_of_f = poly_add(i_of_f, poly_scale(poly_mul(f_polys[i], f_polys[j]), qij))
                i_of_x = poly_add(i_of_x, poly_scale(poly_mul(poly_var(i), poly_var(j)), qij))
    return poly_sub(i_of_f, i_of_x)


def is_dag_acyclic(num_nodes: int, edges: Sequence[Tuple[int, int]]) -> bool:
    adj: Dict[int, List[int]] = {i: [] for i in range(num_nodes)}
    indeg = [0] * num_nodes
    seen = set()
    for u, v in edges:
        if u == v:
            continue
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


class FixedOrthogonalBasis(nn.Module):
    """Frozen degree <= 4 orthonormal Chebyshev polynomial basis over R^6."""

    def __init__(self, scale: float = BASIS_SCALE) -> None:
        super().__init__()
        self.register_buffer("scale", torch.tensor([scale], dtype=torch.float32))
        deg_idx = torch.tensor([0] + [1] * 6 + [2] * 6 + [3] * 6 + [4] * 6, dtype=torch.float32)
        self.register_buffer("degree_map", deg_idx)

    def forward(self, x6: torch.Tensor) -> torch.Tensor:
        u = x6 / self.scale
        u2 = u * u
        t0 = torch.ones((x6.shape[0], 1), dtype=x6.dtype, device=x6.device)
        t1 = u
        t2 = 2.0 * u2 - 1.0
        t3 = 4.0 * u2 * u - 3.0 * u
        t4 = 8.0 * u2 * u2 - 8.0 * u2 + 1.0
        return torch.cat((t0, t1, t2, t3, t4), dim=1)


class TheoryLawParameters(nn.Module):
    """Trainable per-regime symbolic law parameters per action and slot."""

    def __init__(self) -> None:
        super().__init__()
        self.base_weights = nn.Parameter(torch.zeros(5, 25, 6, dtype=torch.float32))
        self.regime_base_delta = nn.Parameter(torch.zeros(MAX_REGIMES, 5, 25, 6, dtype=torch.float32))
        self.slot_linear_w = nn.Parameter(torch.zeros(MAX_REGIMES, 30, 7, 6, dtype=torch.float32))
        self.slot_quad_w = nn.Parameter(torch.zeros(MAX_REGIMES, 30, 6, 6, dtype=torch.float32))
        self.slot_bilinear_w = nn.Parameter(torch.zeros(MAX_REGIMES, 30, 15, 6, dtype=torch.float32))
        self.slot_hinge_c = nn.Parameter(torch.zeros(MAX_REGIMES, 30, 6, dtype=torch.float32))
        self.slot_hinge_th = nn.Parameter(torch.zeros(MAX_REGIMES, 30, 6, dtype=torch.float32))
        self.invariant_proj_w = nn.Parameter(torch.zeros(MAX_REGIMES, 6, dtype=torch.float32))
        self.register_buffer("slot_hinge_k", torch.zeros(MAX_REGIMES, 30, 6, dtype=torch.long))
        self.register_buffer("slot_hinge_sdir", torch.ones(MAX_REGIMES, 30, 6, dtype=torch.float32))
        self.register_buffer("slot_approved_mask", torch.zeros(MAX_REGIMES, 30, dtype=torch.float32))
        self.register_buffer("invariant_active_mask", torch.zeros(MAX_REGIMES, dtype=torch.float32))
        self.register_buffer("union_best_regime", torch.zeros(30, dtype=torch.long))


class HypothesisGateWeights(nn.Module):
    """Trainable competing-hypothesis and regime-slot gate parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.regime_slot_gates = nn.Parameter(torch.zeros(MAX_REGIMES, 30, dtype=torch.float32))
        self.regime_family_logits = nn.Parameter(torch.zeros(MAX_REGIMES, 30, 4, dtype=torch.float32))
        self.regime_prior_logits = nn.Parameter(torch.zeros(MAX_REGIMES, dtype=torch.float32))
        self.register_buffer("active_regime_count", torch.tensor([1], dtype=torch.long))


class RolloutConsistencyCalibrator(nn.Module):
    """Bounded, L2-regularized smooth multi-step rollout calibrator (scale <= 0.08)."""

    def __init__(self, max_scale: float = 0.08) -> None:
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


class ColdStartTheoryNet(nn.Module):
    """Unified P18 COLD_START Competing-Theory neural-symbolic dynamics module."""

    def __init__(
        self,
        v09_backbone_ref: nn.Module,
        *,
        use_lut_absorber: bool = False,
        freeze_calibrator: bool = False,
    ) -> None:
        super().__init__()
        self.fixed_orthogonal_basis = FixedOrthogonalBasis()
        for p in self.fixed_orthogonal_basis.parameters():
            p.requires_grad_(False)
        self.v09_sparse_backbone_ref = v09_backbone_ref
        for p in self.v09_sparse_backbone_ref.parameters():
            p.requires_grad_(False)
        self.theory_law_parameters = TheoryLawParameters()
        self.hypothesis_gate_weights = HypothesisGateWeights()
        self.rollout_consistency_calibrator = RolloutConsistencyCalibrator(max_scale=0.08)
        if freeze_calibrator:
            for p in self.rollout_consistency_calibrator.parameters():
                p.requires_grad_(False)
        self.use_lut_absorber = bool(use_lut_absorber)
        self.freeze_calibrator = bool(freeze_calibrator)
        self.register_buffer("lut_grid", torch.zeros(5, 257, 6, dtype=torch.float32))
        self.register_buffer("lut_driver_axes", torch.zeros(6, dtype=torch.long))
        self.register_buffer("lut_enabled", torch.tensor([1 if use_lut_absorber else 0], dtype=torch.long))
        self.register_buffer("pair_i", torch.as_tensor(PAIR_I_NP, dtype=torch.long))
        self.register_buffer("pair_j", torch.as_tensor(PAIR_J_NP, dtype=torch.long))

    def _eval_lut_torch(self, x6: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x6)
        for d in range(6):
            drv = self.lut_driver_axes[d]
            pos = torch.clamp((x6[:, drv] + 2.5) * (256.0 / 5.0), 0.0, 255.999)
            idx = pos.to(torch.long)
            frac = pos - idx.to(x6.dtype)
            v0 = self.lut_grid[act, idx, d]
            v1 = self.lut_grid[act, idx + 1, d]
            out[:, d] = (1.0 - frac) * v0 + frac * v1
        return out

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
        out_t3 = c_val * torch.relu(s_dir * xm[:, k_idx] - th_val)
        fam_stack = torch.stack((out_t0, out_t1, out_t2, out_t3), dim=1)
        g_s = torch.sigmoid(self.hypothesis_gate_weights.regime_slot_gates[r_s, s]) * self.theory_law_parameters.slot_approved_mask[r_s, s]
        f_s = torch.softmax(self.hypothesis_gate_weights.regime_family_logits[r_s, s, :], dim=-1)
        return g_s * (fam_stack * f_s[None, :, None]).sum(dim=1)

    def _apply_sparse_slots(
        self,
        pred: torch.Tensor,
        x_in: torch.Tensor,
        prev_act: torch.Tensor,
        act: torch.Tensor,
        r_per_slot: Sequence[int],
    ) -> torch.Tensor:
        app_list = [self.theory_law_parameters.slot_approved_mask[r_per_slot[s], s].item() > 0.5 for s in range(30)]
        act_active = [s for s in range(5) if app_list[s]]
        if act_active:
            act_c = act.clamp(0, 4)
            for s in act_active:
                m = act_c == s
                if m.any():
                    pred[m] = pred[m] + self._eval_single_slot(x_in[m], r_per_slot[s], s)
        seq_active = [s for s in range(5, 30) if app_list[s]]
        if seq_active:
            valid_prev = prev_act >= 0
            if valid_prev.any():
                seq_slots = 5 + 5 * prev_act.clamp(min=0, max=4) + act.clamp(0, 4)
                for s in seq_active:
                    m = valid_prev & (seq_slots == s)
                    if m.any():
                        pred[m] = pred[m] + self._eval_single_slot(x_in[m], r_per_slot[s], s)
        return pred

    def _forward_single_regime(
        self,
        x_in: torch.Tensor,
        phi: torch.Tensor,
        prev_act: torch.Tensor,
        act: torch.Tensor,
        r_fixed: int,
        use_theories: bool,
    ) -> torch.Tensor:
        bsz = x_in.shape[0]
        if self.lut_enabled.item() == 1:
            base_pred = self._eval_lut_torch(x_in, act)
            bw_5 = self.theory_law_parameters.base_weights
            corr = torch.zeros((bsz, 6), dtype=x_in.dtype, device=x_in.device)
            for a in range(5):
                ma = act == a
                if ma.any():
                    corr[ma] = phi[ma] @ bw_5[a]
            pred = base_pred + 0.25 * corr
        else:
            w_eff = self.theory_law_parameters.base_weights + self.theory_law_parameters.regime_base_delta[r_fixed]
            pred = torch.zeros((bsz, 6), dtype=x_in.dtype, device=x_in.device)
            for a in range(5):
                ma = act == a
                if ma.any():
                    pred[ma] = phi[ma] @ w_eff[a]
        if use_theories:
            pred = self._apply_sparse_slots(pred, x_in, prev_act, act, [r_fixed] * 30)
        return pred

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
        bsz = x_in.shape[0]
        n_reg = max(1, int(self.hypothesis_gate_weights.active_regime_count.item()))
        phi = self.fixed_orthogonal_basis(x_in)

        if planning_union:
            if self.lut_enabled.item() == 1:
                base_pred = self._eval_lut_torch(x_in, act)
                bw_5 = self.theory_law_parameters.base_weights
                corr = torch.zeros((bsz, 6), dtype=x_in.dtype, device=x_in.device)
                for a in range(5):
                    ma = act == a
                    if ma.any():
                        corr[ma] = phi[ma] @ bw_5[a]
                pred = base_pred + 0.25 * corr
            else:
                rp_prior = torch.softmax(self.hypothesis_gate_weights.regime_prior_logits[:n_reg], dim=0)
                w_mix_5 = self.theory_law_parameters.base_weights + torch.einsum(
                    "r,rafd->afd", rp_prior, self.theory_law_parameters.regime_base_delta[:n_reg]
                )
                pred = torch.zeros((bsz, 6), dtype=x_in.dtype, device=x_in.device)
                for a in range(5):
                    ma = act == a
                    if ma.any():
                        pred[ma] = phi[ma] @ w_mix_5[a]
            if use_theories:
                r_list = [int(v) for v in self.theory_law_parameters.union_best_regime.tolist()]
                pred = self._apply_sparse_slots(pred, x_in, prev_act, act, r_list)
        else:
            if regime_probs is None:
                rp_batch = torch.softmax(self.hypothesis_gate_weights.regime_prior_logits[:n_reg], dim=0).unsqueeze(0).expand(bsz, -1)
            else:
                rp_batch = regime_probs
            rp_max, r_argmax = rp_batch.max(dim=-1)
            if n_reg == 1:
                pred = self._forward_single_regime(x_in, phi, prev_act, act, 0, use_theories)
            elif bool((rp_max > 0.995).all().item()):
                pred = torch.zeros((bsz, 6), dtype=x_in.dtype, device=x_in.device)
                for r in range(n_reg):
                    mr = r_argmax == r
                    if mr.any():
                        pred[mr] = self._forward_single_regime(x_in[mr], phi[mr], prev_act[mr], act[mr], r, use_theories)
            else:
                pred = torch.zeros((bsz, 6), dtype=x_in.dtype, device=x_in.device)
                for r in range(n_reg):
                    w_r = rp_batch[:, r : r + 1]
                    if float(w_r.max().item()) < 1e-4:
                        continue
                    pred = pred + w_r * self._forward_single_regime(x_in, phi, prev_act, act, r, use_theories)

        if not self.freeze_calibrator:
            pred = pred + self.rollout_consistency_calibrator(x_in, act)
        return pred


def _normal_sf(z: float) -> float:
    if z <= 0.0:
        return 0.5
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _cheb_features_np(x6: np.ndarray, scale: float = BASIS_SCALE) -> np.ndarray:
    u = x6.astype(np.float64) / scale
    u2 = u * u
    return np.column_stack(
        (
            np.ones(len(x6), dtype=np.float64),
            u,
            2.0 * u2 - 1.0,
            4.0 * u2 * u - 3.0 * u,
            8.0 * u2 * u2 - 8.0 * u2 + 1.0,
        )
    )


def _fit_huber_ridge(X: np.ndarray, Y: np.ndarray, reg_diag: np.ndarray, iters: int = 3) -> np.ndarray:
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


def _fit_huber_weights(X: np.ndarray, Y: np.ndarray, reg_diag: np.ndarray, iters: int = 3) -> Tuple[np.ndarray, np.ndarray]:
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


def _build_257_lut(x6: np.ndarray, act: np.ndarray, y6: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if len(x6) < 16:
        return np.zeros((5, 257, 6), dtype=np.float32), np.zeros(6, dtype=np.int64)
    xc = x6 - np.mean(x6, axis=0, keepdims=True)
    yc = y6 - np.mean(y6, axis=0, keepdims=True)
    nx = np.linalg.norm(xc, axis=0) + 1e-8
    ny = np.linalg.norm(yc, axis=0) + 1e-8
    corr_mat = np.abs(xc.T @ yc) / (nx[:, None] * ny[None, :])
    drv_axes = np.argmax(corr_mat, axis=0).astype(np.int64)
    grid = np.linspace(-2.5, 2.5, 257, dtype=np.float64)[:, None]
    lut = np.zeros((5, 257, 6), dtype=np.float32)
    for a in range(5):
        m = act == a
        if not m.any():
            continue
        xa = x6[m]
        ya = y6[m]
        for d in range(6):
            drv = int(drv_axes[d])
            w = np.exp(-0.5 * ((grid - xa[:, drv][None, :]) / 0.05) ** 2)
            w /= np.sum(w, axis=1, keepdims=True) + 1e-8
            lut[a, :, d] = (w @ ya[:, d]).astype(np.float32)
    return lut, drv_axes


def _eval_257_lut_np(x6: np.ndarray, act: np.ndarray, lut: np.ndarray, drv_axes: np.ndarray) -> np.ndarray:
    out = np.zeros((len(x6), 6), dtype=np.float64)
    for d in range(6):
        drv = int(drv_axes[d])
        pos = np.clip((x6[:, drv] + 2.5) * (256.0 / 5.0), 0.0, 255.999)
        idx = pos.astype(np.int64)
        frac = pos - idx
        out[:, d] = (1.0 - frac) * lut[act, idx, d] + frac * lut[act, idx + 1, d]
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


def _fit_cand_params_train(cand: Dict[str, Any], x_tr: np.ndarray, y_tr: np.ndarray, include_bias: bool) -> Dict[str, Any]:
    fam = cand["family"]
    n = len(x_tr)
    if fam == "T0_linear":
        k = int(cand["k"])
        des = np.column_stack((np.ones(n), x_tr[:, k])) if include_bias else x_tr[:, k:k + 1]
        coef = np.linalg.lstsq(des, y_tr, rcond=None)[0]
        b0 = float(coef[0]) if include_bias else 0.0
        c = float(coef[1] if include_bias else coef[0])
        return {"family": fam, "k": k, "b0": b0, "c": c}
    if fam == "T1_low_order_basis":
        k = int(cand["k"])
        uk = x_tr[:, k] / BASIS_SCALE
        des = np.column_stack((np.ones(n), uk, 2.0 * uk * uk - 1.0))
        coef = np.linalg.solve(des.T @ des + 1e-3 * np.eye(3), des.T @ y_tr)
        return {"family": fam, "k": k, "b0": float(coef[0]), "c1": float(coef[1]), "c2": float(coef[2])}
    if fam == "T2_bilinear":
        pi, pj = int(cand["i"]), int(cand["j"])
        fij = x_tr[:, pi] * x_tr[:, pj]
        des = np.column_stack((np.ones(n), fij)) if include_bias else fij[:, None]
        coef = np.linalg.lstsq(des, y_tr, rcond=None)[0]
        b0 = float(coef[0]) if include_bias else 0.0
        c = float(coef[1] if include_bias else coef[0])
        return {"family": fam, "i": pi, "j": pj, "b0": b0, "c": c}
    k = int(cand["k"])
    s_dir = float(cand["s_dir"])
    th_cands = np.linspace(float(cand["th"]) - 0.14, float(cand["th"]) + 0.14, 15)
    u = s_dir * x_tr[:, k]
    Phi = np.maximum(u[:, None] - th_cands[None, :], 0.0)
    sum_y2 = float(np.dot(y_tr, y_tr))
    if include_bias:
        mp = np.mean(Phi, axis=0)
        dp = Phi - mp[None, :]
        denom = np.sum(dp * dp, axis=0)
        mr = float(np.mean(y_tr))
        cov = dp.T @ (y_tr - mr)
        good = denom > 1e-6
        if not good.any():
            return {"family": fam, "k": k, "s_dir": s_dir, "th": float(cand["th"]), "c": 0.0, "b0": mr}
        c_arr = cov / np.maximum(denom, 1e-8)
        b0_arr = mr - c_arr * mp
        sse_arr = np.where(good, sum_y2 - n * mr * mr - c_arr * cov, 1e18)
    else:
        denom = np.sum(Phi * Phi, axis=0)
        num = Phi.T @ y_tr
        good = denom > 1e-6
        if not good.any():
            return {"family": fam, "k": k, "s_dir": s_dir, "th": float(cand["th"]), "c": 0.0, "b0": 0.0}
        c_arr = num / (denom + 1e-6)
        b0_arr = np.zeros_like(c_arr)
        sse_arr = np.where(good, sum_y2 - 2.0 * c_arr * num + c_arr * c_arr * denom, 1e18)
    idx_b = int(np.argmin(sse_arr))
    return {"family": fam, "k": k, "s_dir": s_dir, "th": float(th_cands[idx_b]), "c": float(c_arr[idx_b]), "b0": float(b0_arr[idx_b])}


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


def _eval_cand_oof(
    cand: Dict[str, Any],
    x6: np.ndarray,
    yd: np.ndarray,
    ep_ids: np.ndarray,
    include_bias: bool,
    ungated: bool,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    n = len(yd)
    if ungated:
        pred = cand["pred"]
        null_arr = np.full(n, float(np.mean(yd)) if include_bias else 0.0, dtype=np.float64)
        return float(cand["mse"]), float(cand["null_mse"]), pred, null_arr
    uniq_eps = np.unique(ep_ids)
    n_ep = len(uniq_eps)
    if n_ep < 3:
        null_arr = np.full(n, float(np.mean(yd)) if include_bias else 0.0, dtype=np.float64)
        return float(cand["null_mse"]), float(cand["null_mse"]), null_arr, null_arr
    n_folds = min(3, n_ep)
    ep_to_fold = {int(e): idx % n_folds for idx, e in enumerate(uniq_eps)}
    fold_arr = np.array([ep_to_fold[int(e)] for e in ep_ids], dtype=np.int64)
    oof_pred = np.zeros(n, dtype=np.float64)
    oof_null = np.zeros(n, dtype=np.float64)
    for f in range(n_folds):
        val_m = fold_arr == f
        tr_m = ~val_m
        oof_null[val_m] = float(np.mean(yd[tr_m])) if include_bias else 0.0
        if int(tr_m.sum()) < 4:
            oof_pred[val_m] = oof_null[val_m]
            continue
        pr = _fit_cand_params_train(cand, x6[tr_m], yd[tr_m], include_bias)
        oof_pred[val_m] = _eval_cand_params_pred(pr, x6[val_m])
    oof_mse = float(np.mean((yd - oof_pred) ** 2))
    null_mse_oof = float(np.mean((yd - oof_null) ** 2))
    return oof_mse, null_mse_oof, oof_pred, oof_null


def compete_residual_hypotheses(
    x6: np.ndarray,
    r6: np.ndarray,
    ep_ids: np.ndarray,
    noise_sd6: np.ndarray,
    *,
    hinge_only: bool = False,
    ungated: bool = False,
    include_bias: bool = False,
    allow_self_k: bool = True,
    target_dims: Optional[Sequence[int]] = None,
    min_rows_req: int = 8,
) -> Dict[str, Any]:
    n = len(x6)
    uniq_eps = np.unique(ep_ids)
    if n < (6 if ungated else min_rows_req) or (not ungated and len(uniq_eps) < 3):
        return {"approved_pre_fdr": False, "candidates": [], "p_value": 1.0, "delta_bic": 0.0}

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
    min_null_thr = np.full(6, 1e-5, dtype=np.float64) if ungated else np.maximum(0.0025, 2.0 * (noise_sd6.astype(np.float64) ** 2))
    active_dims = [d for d in dim_pool if null_mses[d] >= min_null_thr[d]]
    if not active_dims:
        return {"approved_pre_fdr": False, "candidates": [], "p_value": 1.0, "delta_bic": 0.0}
    bic_nulls = n * np.log(np.maximum(null_mses, 1e-8)) + k_null * math.log(max(n, 2))

    sum_r = np.sum(r_f, axis=0)
    sum_r2 = np.sum(r_f * r_f, axis=0)
    r2_f = r_f * r_f
    min_na = 2 if ungated else 3
    min_ni = 2 if ungated else 3
    log_n = math.log(max(n, 2))
    k_df_t3 = 4.0 if include_bias else 3.5

    best_t3_by_d: Dict[int, Dict[str, Any]] = {}
    for k in range(6):
        xk_col = x_f[:, k]
        for s_dir in (1.0, -1.0):
            u = s_dir * xk_col
            if float(np.ptp(u)) < (0.14 if ungated else 0.24):
                continue
            u_lo = float(np.min(u)) + 0.03
            u_hi = float(np.max(u)) - 0.03
            if u_hi <= u_lo:
                continue
            q_grid = np.quantile(u, np.linspace(0.08, 0.92, 19))
            u_grid = np.linspace(u_lo, u_hi, 21)
            th_cands = np.unique(np.round(np.concatenate((q_grid, u_grid, np.array([-0.25, 0.0, 0.25]))), 4))
            th_cands = th_cands[(th_cands >= u_lo - 0.02) & (th_cands <= u_hi + 0.02)]
            if len(th_cands) == 0:
                continue

            act_m = u[:, None] > (th_cands[None, :] + 0.04)
            inact_m = u[:, None] < (th_cands[None, :] - 0.03)
            na = np.sum(act_m, axis=0)
            ni = np.sum(inact_m, axis=0)
            if ungated:
                valid_th = (na >= min_na) & (ni >= min_ni)
            else:
                u_max_act = np.max(np.where(act_m, u[:, None], -1e9), axis=0)
                u_min_act = np.min(np.where(act_m, u[:, None], 1e9), axis=0)
                spread = u_max_act - u_min_act
                valid_th = (na >= min_na) & (ni >= min_ni) & ((na + ni) >= 6) & (spread >= 0.14)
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
            rms_thr = np.maximum(0.065, 2.6 * noise_sd6.astype(np.float64))

            for d in active_dims:
                if not allow_self_k and k == d:
                    continue
                col_mse = mse_mat[:, d].copy()
                mask_d = good_v.copy()
                if not ungated:
                    abs_c = np.abs(C[:, d])
                    mask_d &= (abs_c >= 0.12) & (abs_c <= 6.0) & (inact_rms[:, d] <= rms_thr[d])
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
        if mse_ref <= cand["mse"] and (ungated or (0.12 <= abs(c_ref) <= 6.0)):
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

    if not hinge_only:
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
        return {"approved_pre_fdr": False, "candidates": [], "p_value": 1.0, "delta_bic": 0.0}

    best_cand = max(all_cands, key=lambda c: c["bic_null"] - c["bic"])
    d_best = best_cand["d"]
    yd = r_f[:, d_best]
    d_cands = [c for c in all_cands if c["d"] == d_best]
    by_fam: Dict[str, Dict[str, Any]] = {}
    for c in d_cands:
        fam = c["family"]
        if fam not in by_fam or c["bic"] < by_fam[fam]["bic"]:
            by_fam[fam] = c

    evaluated: List[Dict[str, Any]] = []
    for c in by_fam.values():
        oof_mse, null_mse_oof, oof_pred, oof_null = _eval_cand_oof(c, x_f, yd, ep_ids, include_bias, ungated)
        k_df = 4.5 if c["family"] == "T1_low_order_basis" else (k_df_t3 if c["family"] == "T3_threshold" else 3.0)
        bic_oof = n * math.log(max(oof_mse, 1e-6)) + k_df * log_n
        bic_null_oof = n * math.log(max(null_mse_oof, 1e-6)) + k_null * log_n
        c_copy = dict(c)
        c_copy["oof_mse"] = oof_mse
        c_copy["null_mse_oof"] = null_mse_oof
        c_copy["bic_oof"] = bic_oof
        c_copy["bic_null_oof"] = bic_null_oof
        c_copy["oof_pred"] = oof_pred
        c_copy["oof_null"] = oof_null
        evaluated.append(c_copy)

    competing = sorted(evaluated, key=lambda c: c["bic_oof"])
    min_bic = competing[0]["bic_oof"]
    live = [c for c in competing if (c["bic_oof"] - min_bic) < 8.0]
    weights = [math.exp(-0.5 * (c["bic_oof"] - min_bic)) for c in live]
    z_w = sum(weights) + 1e-12
    for c, w in zip(live, weights):
        c["posterior"] = float(w / z_w)

    winner = competing[0]
    delta_bic = float(winner["bic_null_oof"] - winner["bic_oof"])
    oof_r2 = 1.0 - winner["oof_mse"] / max(winner["null_mse_oof"], 1e-8)

    err_null = (yd - winner["oof_null"]) ** 2
    err_win = (yd - winner["oof_pred"]) ** 2
    ep_gains = np.array([float(np.mean(err_null[ep_ids == e] - err_win[ep_ids == e])) for e in uniq_eps])
    pos_eps = int(np.sum(ep_gains > 0.0))
    if len(ep_gains) >= 2:
        se = float(np.std(ep_gains, ddof=1) / math.sqrt(len(ep_gains)))
        t_stat = float(np.mean(ep_gains) / max(se, 1e-6))
        p_val = _normal_sf(t_stat)
    else:
        p_val = 1.0

    ns_d = float(noise_sd6[d_best])
    req_pos = len(uniq_eps) if len(uniq_eps) <= 5 else (len(uniq_eps) - 1)
    passes_basic = (
        (winner["null_mse"] - winner["mse"] > 0.0004)
        if ungated
        else (
            delta_bic >= 9.0
            and oof_r2 >= 0.60
            and pos_eps >= req_pos
            and len(uniq_eps) >= 3
            and (winner["null_mse_oof"] - winner["oof_mse"]) >= max(0.003, 2.5 * (ns_d ** 2))
        )
    )
    return {
        "approved_pre_fdr": bool(passes_basic),
        "winner": winner,
        "live": live,
        "p_value": float(p_val),
        "delta_bic": delta_bic,
        "r2": float(oof_r2),
        "pos_eps": pos_eps,
        "total_eps": int(len(uniq_eps)),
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

    def _interval_bic(s: int, e: int) -> float:
        n_rows = int(p_cnt[e] - p_cnt[s])
        if n_rows <= 0:
            return 0.0
        xtx = p_xtx[e] - p_xtx[s]
        xty = p_xty[e] - p_xty[s]
        yy = p_yy[e] - p_yy[s]
        a00 = xtx[:, :, 0, 0] + 1e-3
        a01 = xtx[:, :, 0, 1]
        a11 = xtx[:, :, 1, 1] + 1e-3
        det = np.maximum(a00 * a11 - a01 * a01, 1e-9)
        b0 = (a11 * xty[:, :, 0] - a01 * xty[:, :, 1]) / det
        b1 = (-a01 * xty[:, :, 0] + a00 * xty[:, :, 1]) / det
        rss = np.maximum(yy - b0 * xty[:, :, 0] - b1 * xty[:, :, 1], 0.0)
        rss_d = np.sum(rss, axis=0)
        mse_d = np.maximum(rss_d / float(n_rows), 1e-5)
        return float(n_rows) * float(np.sum(np.log(mse_d)))

    splits: List[Tuple[int, int]] = [(0, n_ep)]
    bounds: set[int] = {0, n_ep}
    while splits:
        a, b = splits.pop()
        if b - a < 2 * min_seg:
            continue
        bic_full = _interval_bic(a, b)
        n_rows = int(p_cnt[b] - p_cnt[a])
        pen = 1.5 * 60.0 * math.log(max(n_rows, 2))
        best_gain = -1.0
        best_t = -1
        for t in range(a + min_seg, b - min_seg + 1):
            gain = bic_full - (_interval_bic(a, t) + _interval_bic(t, b))
            if gain > best_gain:
                best_gain = gain
                best_t = t
        if best_t > 0 and best_gain > pen:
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


class _SuiteAWorldConfig:
    """Evaluator-only configuration for Suite A regimes (never exposed to learner)."""

    def __init__(self, seed: int) -> None:
        rng = np.random.default_rng(int(seed) + 700003)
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
        self.r0_mats = []
        self.r0_biases = []
        for _ in range(5):
            m = rng.normal(0.0, 1.0, size=(6, 6))
            m = 0.15 * 0.5 * (m - m.T) - 0.35 * np.eye(6)
            a_mat = np.eye(6) + proj @ m @ proj
            b_vec = proj @ rng.uniform(-0.26, 0.26, size=6)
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
                "a_probe": int(perm_acts[0]),
                "a_flip": int(perm_acts[1]),
                "c": float(rng.choice([-1.0, 1.0]) * rng.uniform(0.90, 1.25)),
                "s_dir": float(rng.choice([-1.0, 1.0])),
                "th": float(rng.uniform(-0.08, 0.10)),
            },
            {
                "family": families_r1[1],
                "i": int(perm_axes[3]),
                "j": int(perm_axes[4]),
                "d": int(perm_axes[5]),
                "a_probe": int(perm_acts[2]),
                "a_flip": int(perm_acts[3]),
                "c": float(rng.choice([-1.0, 1.0]) * rng.uniform(0.90, 1.25)),
                "s_dir": float(rng.choice([-1.0, 1.0])),
                "th": float(rng.uniform(-0.08, 0.10)),
            },
        ]

        r2_axes = rng.permutation(6)
        r2_acts = rng.permutation(5)
        self.r2_laws = {
            "a_t3": int(r2_acts[0]),
            "k_t3": int(r2_axes[0]),
            "d_t3": int(r2_axes[1]),
            "s_dir": float(rng.choice([-1.0, 1.0])),
            "th": float(rng.uniform(-0.22, 0.22)),
            "c_t3": float(rng.choice([-1.0, 1.0]) * rng.uniform(0.9, 1.3)),
            "a_t0": int(r2_acts[1]),
            "k_t0": int(r2_axes[2]),
            "d_t0": int(r2_axes[3]),
            "c_t0": float(rng.choice([-1.0, 1.0]) * rng.uniform(0.70, 1.05)),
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
            "k_aux": int(r3_axes[3]),
            "th1": 0.15,
            "c1": float(rng.uniform(1.05, 1.35)),
            "th2": 0.20,
            "c2": float(rng.uniform(1.05, 1.35)),
        }


class SuiteAEnvironment:
    """Oracle-free blind interaction wrapper for Suite A (exposes ONLY reset_episode and step)."""

    def __init__(self, seed: int) -> None:
        self._cfg = _SuiteAWorldConfig(seed)
        self._ep_rng = np.random.default_rng(int(seed) + 700999)
        self._ep_cursor = 0
        self._step_in_ep = 0
        self._state = np.zeros(6, dtype=np.float64)
        self._prev_act = -1
        self.episode_length = 12
        self.total_episodes = 80

    def _regime_of_ep(self, ep_idx: int) -> int:
        return min(3, ep_idx // 20)

    def reset_episode(self) -> np.ndarray:
        if self._ep_cursor >= self.total_episodes:
            raise StopIteration("Suite A episodes exhausted")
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
        return self._state.astype(np.float32).copy()

    def transition_noiseless(self, reg: int, x: np.ndarray, prev_act: int, act: int) -> np.ndarray:
        x = x.astype(np.float64)
        if reg == 0:
            return self._cfg.r0_mats[act] @ x + self._cfg.r0_biases[act]
        if reg == 1:
            nxt = 0.65 * x
            for ax in range(6):
                nxt[ax] += 0.18 * math.cos(1.3 * (act + 1) + 0.9 * ax)
            for p in self._cfg.r1_probes:
                i, j, d = p["i"], p["j"], p["d"]
                if act == p["a_flip"]:
                    nxt[i] = 0.45 * x[i] + 0.52 * p["s_dir"]
                    nxt[j] = 0.55 * x[j] - 0.55
                else:
                    sig = 0.5 * (1.0 + math.tanh(6.0 * (p["s_dir"] * x[i] - 0.05)))
                    nxt[j] = 0.25 * x[j] + 0.75 * (0.85 * sig + 0.03)
                    if act == p["a_probe"]:
                        if p["family"] == "T2_bilinear":
                            nxt[d] += p["c"] * x[i] * x[j]
                        else:
                            nxt[d] += p["c"] * max(p["s_dir"] * x[i] - p["th"], 0.0)
            return np.clip(nxt, -1.5, 1.5)
        if reg == 2:
            nxt = 0.70 * x
            for ax in range(6):
                nxt[ax] += 0.20 * math.sin(1.4 * (act + 1) + 0.8 * ax)
            l2 = self._cfg.r2_laws
            if act == l2["a_t3"]:
                nxt[l2["d_t3"]] += l2["c_t3"] * max(l2["s_dir"] * x[l2["k_t3"]] - l2["th"], 0.0)
            if act == l2["a_t0"]:
                nxt[l2["d_t0"]] += l2["c_t0"] * x[l2["k_t0"]]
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
        nxt = self.transition_noiseless(reg, self._state, self._prev_act, act)
        sigma = 0.0015 if reg == 0 else 0.007
        nxt = nxt + self._ep_rng.normal(0.0, sigma, size=6)
        self._state = nxt
        self._prev_act = act
        self._step_in_ep += 1
        if self._step_in_ep >= self.episode_length:
            self._ep_cursor += 1
        return self._state.astype(np.float32).copy()


class ColdStartTheorist:
    """Independent COLD_START Competing-Theory Discovery & Active Inquiry Agent."""

    def __init__(
        self,
        v09_backbone_ref: nn.Module,
        seed: int,
        *,
        active_inquiry: bool = True,
        hinge_only: bool = False,
        use_lut_absorber: bool = False,
        pure_symbolic_no_grad: bool = False,
        ungated: bool = False,
    ) -> None:
        self.seed = int(seed)
        self.rng = np.random.default_rng(int(seed) + 424242)
        torch.manual_seed(int(seed) + 424242)
        self.active_inquiry = bool(active_inquiry)
        self.hinge_only = bool(hinge_only)
        self.use_lut_absorber = bool(use_lut_absorber)
        self.pure_symbolic_no_grad = bool(pure_symbolic_no_grad)
        self.ungated = bool(ungated)

        self.net = ColdStartTheoryNet(
            v09_backbone_ref,
            use_lut_absorber=use_lut_absorber,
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
        self.discovered_slots: List[int] = []
        self.gate_events: List[Dict[str, Any]] = []
        self._logged_approved_slots: set[int] = set()
        self.base_weights_np = np.zeros((5, 25, 6), dtype=np.float64)
        self.slot_hyp_np: Dict[int, Dict[str, Any]] = {}
        self._cached_clean_snapshot: Optional[Dict[str, torch.Tensor]] = None
        self._cached_use_theories: bool = True
        self.cur_seg_start: int = 0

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
            if len(live) < 2 or live[0]["posterior"] * live[1]["posterior"] < 0.03:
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

    def select_action(self, history: np.ndarray, ep_idx: int, step_t: int) -> int:
        """3-step tree crucial-experiment active discrimination + coverage balancing."""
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
            len(lv) >= 2 and lv[0].get("r2", 0.0) >= 0.35 and (lv[0]["posterior"] * lv[1]["posterior"]) >= 0.03
            for lv in self.live_competing.values()
        )
        if has_ambiguity and self.rng.random() >= 0.14:
            x0 = history[:6].astype(np.float64)[None, :]
            div1 = self._divergence_batch(
                np.repeat(x0, 5, axis=0),
                np.arange(5, dtype=np.int64),
                np.full(5, prev_a0, dtype=np.int64),
            )
            phi0 = _cheb_features_np(x0)[0]
            x1 = np.empty((5, 6), dtype=np.float64)
            for a0 in range(5):
                p1 = phi0 @ self.base_weights_np[a0]
                h0 = self.slot_hyp_np.get(5 + 5 * prev_a0 + a0) if prev_a0 >= 0 else None
                if h0 is None:
                    h0 = self.slot_hyp_np.get(a0)
                if h0 is not None:
                    p1[int(h0["d"])] += float(self._eval_hyp_delta_np(x0, h0, include_b0=False)[0])
                x1[a0] = np.clip(p1, -1.6, 1.6)

            a0_2 = np.repeat(np.arange(5, dtype=np.int64), 5)
            a1_2 = np.tile(np.arange(5, dtype=np.int64), 5)
            x1_rep = np.repeat(x1, 5, axis=0)
            div2 = self._divergence_batch(x1_rep, a1_2, a0_2).reshape(5, 5)

            phi1 = _cheb_features_np(x1)
            x2 = np.empty((25, 6), dtype=np.float64)
            for a1 in range(5):
                m1 = a1_2 == a1
                p2 = phi1[a0_2[m1]] @ self.base_weights_np[a1]
                if a1 in self.slot_hyp_np:
                    ha = self.slot_hyp_np[a1]
                    p2[:, int(ha["d"])] += self._eval_hyp_delta_np(x1[a0_2[m1]], ha, include_b0=False)
                x2[m1] = np.clip(p2, -1.6, 1.6)

            x2_rep = np.repeat(x2, 5, axis=0)
            pa2_rep = np.repeat(a1_2, 5)
            a2_rep = np.tile(np.arange(5, dtype=np.int64), 25)
            div3 = self._divergence_batch(x2_rep, a2_rep, pa2_rep).reshape(5, 5, 5)

            val2 = div2 + 0.90 * np.max(div3, axis=2)
            val1 = div1 + 0.90 * np.max(val2, axis=1)
            if float(np.max(val1) - np.min(val1)) > 0.004:
                return int(np.argmax(val1 + self.rng.uniform(0.0, 1e-4, size=5)))

        if prev_a0 >= 0:
            scores = np.zeros(5, dtype=np.float64)
            for a0 in range(5):
                s0 = 5 + 5 * prev_a0 + a0
                sc = 1.0 / (1.0 + 0.35 * float(rc[s0]))
                if a0 == prev_a0:
                    sc *= 0.25
                h_live = self.live_competing.get(s0, [])
                if h_live and h_live[0]["family"] == "T3_threshold":
                    h0 = h_live[0]
                    u_val = float(h0["s_dir"] * history[int(h0["k"])])
                    if abs(u_val - float(h0["th"])) > 0.12 and rc[s0] < 18:
                        sc += 0.25
                scores[a0] = sc + float(self.rng.uniform(0.0, 0.05))
            return int(np.argmax(scores))
        return int(self.rng.integers(5))

    def _fit_action_loao_baseline(
        self,
        x_seg: np.ndarray,
        y_seg: np.ndarray,
        a_seg: np.ndarray,
        excluded_seq_mask: np.ndarray,
        act_target: int,
    ) -> np.ndarray:
        m_other = (a_seg != act_target) & (~excluded_seq_mask)
        m_act = a_seg == act_target
        if int(m_other.sum()) < 15:
            return np.zeros((int(m_act.sum()), 6), dtype=np.float64)
        xo = x_seg[m_other]
        yo = y_seg[m_other]
        ao = a_seg[m_other]
        if self.use_lut_absorber:
            m_all = ~excluded_seq_mask
            lut_a, drv_a = _build_257_lut(x_seg[m_all], a_seg[m_all], y_seg[m_all])
            return _eval_257_lut_np(x_seg[m_act], np.full(int(m_act.sum()), act_target, dtype=np.int64), lut_a, drv_a)
        phi_o = _cheb_features_np(xo)
        w_o = _fit_huber_ridge(phi_o, yo, REG_CHEB * 1.5, iters=3)
        res_o = yo - phi_o @ w_o
        yo_clean = yo.copy()
        for a in range(5):
            if a == act_target:
                continue
            ma = ao == a
            if ma.any():
                yo_clean[ma] -= np.median(res_o[ma], axis=0)
        w_clean = _fit_huber_ridge(phi_o, yo_clean, REG_CHEB * 1.5, iters=3)
        w_clean[0, :] = 0.0
        return _cheb_features_np(x_seg[m_act]) @ w_clean

    def _fit_segment_theories(self, ep_indices: Sequence[int], *, allow_kadane: bool = True) -> Dict[str, Any]:
        eps = [self.episodes[i] for i in ep_indices]
        x_seg = np.concatenate([e["x"] for e in eps], axis=0).astype(np.float64)
        y_seg = np.concatenate([e["y"] for e in eps], axis=0).astype(np.float64)
        a_seg = np.concatenate([e["a"] for e in eps], axis=0)
        pa_seg = np.concatenate([e["prev_a"] for e in eps], axis=0)
        ep_seg = np.concatenate([np.full(len(e["a"]), int(e["ep_idx"][0]), dtype=np.int64) for e in eps])

        is_long_seg = len(ep_indices) >= 36
        inv_cand = None if (self.hinge_only or self.use_lut_absorber or is_long_seg) else discover_linear_invariant_svd(x_seg, y_seg)

        phi_seg = _cheb_features_np(x_seg)
        base_w = np.zeros((5, 25, 6), dtype=np.float64)
        if self.use_lut_absorber:
            lut, drv_axes = _build_257_lut(x_seg, a_seg, y_seg)
            base_pred = _eval_257_lut_np(x_seg, a_seg, lut, drv_axes)
            for a in range(5):
                ma = a_seg == a
                if int(ma.sum()) >= 12:
                    base_w[a] = _fit_huber_ridge(phi_seg[ma], y_seg[ma] - base_pred[ma], REG_CHEB * 4.0, iters=2)
        else:
            for a in range(5):
                ma = a_seg == a
                if int(ma.sum()) >= 12:
                    base_w[a] = _fit_huber_ridge(phi_seg[ma], y_seg[ma], REG_CHEB, iters=3)
                elif int(ma.sum()) >= 2:
                    base_w[a] = _fit_huber_ridge(phi_seg[ma], y_seg[ma], REG_CHEB * 8.0, iters=2)
            if inv_cand is not None:
                w_inv = inv_cand["w"]
                proj = np.eye(6) - np.outer(w_inv, w_inv)
                w_lin_id = np.zeros((25, 6), dtype=np.float64)
                for d_ax in range(6):
                    w_lin_id[1 + d_ax, d_ax] = BASIS_SCALE
                for a in range(5):
                    delta_w = base_w[a] - w_lin_id
                    base_w[a] = w_lin_id + delta_w @ proj
            base_pred = np.zeros_like(y_seg)
            for a in range(5):
                ma = a_seg == a
                if ma.any():
                    base_pred[ma] = phi_seg[ma] @ base_w[a]

        raw_res = y_seg - base_pred
        noise_sd6 = np.maximum(np.median(np.abs(raw_res), axis=0) * 1.4826, 0.015)

        slot_candidates: Dict[int, Dict[str, Any]] = {}
        live_map: Dict[int, List[Dict[str, Any]]] = {}
        tested_count = 0

        if not is_long_seg and inv_cand is None:
            excl_seq = np.zeros(len(x_seg), dtype=bool)
            for a in range(5):
                ma = a_seg == a
                if int(ma.sum()) < (6 if self.ungated else 10):
                    continue
                tested_count += 1
                xa = x_seg[ma]
                ya = y_seg[ma]
                epa = ep_seg[ma]
                bp_other = self._fit_action_loao_baseline(x_seg, y_seg, a_seg, excl_seq, a)
                rs_loao = ya - bp_other
                comp = compete_residual_hypotheses(
                    xa, rs_loao, epa, noise_sd6,
                    hinge_only=self.hinge_only, ungated=self.ungated, include_bias=True, allow_self_k=False,
                )
                if comp.get("live"):
                    live_map[a] = comp["live"]
                if comp["approved_pre_fdr"]:
                    win = comp["winner"]
                    d_w = int(win["d"])
                    if self.ungated:
                        slot_candidates[a] = comp
                    else:
                        des_self = np.column_stack((np.ones(len(xa)), xa[:, d_w]))
                        c_self = np.linalg.lstsq(des_self, ya[:, d_w], rcond=None)[0]
                        rs_self = ya[:, d_w] - des_self @ c_self
                        var_self = float(np.mean(rs_self * rs_self))
                        pr_self = _fit_cand_params_train(win, xa, rs_self, True)
                        pred_self = _eval_cand_params_pred(pr_self, xa)
                        var_exp_self = float(np.mean((rs_self - pred_self) ** 2))
                        if var_self >= max(0.0025, 2.0 * (noise_sd6[d_w] ** 2)) and (1.0 - var_exp_self / max(var_self, 1e-8)) >= 0.55:
                            slot_candidates[a] = comp

        approved_seq_mask = np.zeros(len(x_seg), dtype=bool)
        slot_active_eps: Dict[int, set[int]] = {}
        reg_diag_l = np.diag(REG_LOPO)
        dirty_tgts: set[int] = set(range(5))

        for _pass in range(2):
            if not dirty_tgts:
                break
            lopo_models: Dict[Tuple[int, int], Optional[np.ndarray]] = {}
            lut_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
            for tgt in sorted(dirty_tgts):
                clean_t = (a_seg == tgt) & (~approved_seq_mask)
                n_ct = int(clean_t.sum())
                if self.use_lut_absorber:
                    if n_ct >= 12:
                        lut_cache[tgt] = _build_257_lut(x_seg[clean_t], a_seg[clean_t], y_seg[clean_t])
                elif n_ct >= 18:
                    phi_t = phi_seg[clean_t]
                    y_t = y_seg[clean_t]
                    pa_t = pa_seg[clean_t]
                    _, wt_t = _fit_huber_weights(phi_t, y_t, REG_LOPO, iters=3)
                    phi_wt = phi_t * wt_t[:, None]
                    xtx_tot = phi_wt.T @ phi_t + reg_diag_l
                    xty_tot = phi_wt.T @ y_t
                    for src in range(5):
                        m_src = pa_t == src
                        n_other = n_ct - int(m_src.sum())
                        if n_other >= 18:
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
                if tgt not in dirty_tgts or s in slot_candidates:
                    continue
                ms = (pa_seg == src) & (a_seg == tgt)
                n_ms = int(ms.sum())
                if n_ms < (6 if self.ungated else 8):
                    continue
                tested_count += 1
                if self.use_lut_absorber and tgt in lut_cache:
                    lut_s, drv_s = lut_cache[tgt]
                    rs_all = y_seg[ms] - _eval_257_lut_np(x_seg[ms], a_seg[ms], lut_s, drv_s)
                elif lopo_models.get((src, tgt)) is not None:
                    rs_all = y_seg[ms] - phi_seg[ms] @ lopo_models[(src, tgt)]
                else:
                    rs_all = y_seg[ms] - base_pred[ms]

                if tgt in slot_candidates:
                    w_at = slot_candidates[tgt]["winner"]
                    d_at = int(w_at["d"])
                    rs_all[:, d_at] -= _eval_cand_params_pred(w_at, x_seg[ms], include_b0=False)

                xs_s = x_seg[ms]
                eps_s = ep_seg[ms]
                comp = compete_residual_hypotheses(
                    xs_s, rs_all, eps_s, noise_sd6,
                    hinge_only=self.hinge_only, ungated=self.ungated, include_bias=False, allow_self_k=True,
                )
                if comp.get("live") and s not in live_map:
                    live_map[s] = comp["live"]

                best_comp = comp
                best_ep_set: set[int] = set(int(e) for e in np.unique(eps_s))

                if allow_kadane and is_long_seg and (not best_comp["approved_pre_fdr"] or best_comp["r2"] < 0.72):
                    uniq_ep_s = np.unique(eps_s)
                    if len(uniq_ep_s) >= 8:
                        ns_local = np.maximum(np.median(np.abs(rs_all), axis=0) * 1.4826, 0.020)
                        ep_to_pos = {int(e): i for i, e in enumerate(uniq_ep_s)}
                        pos_arr = np.array([ep_to_pos[int(e)] for e in eps_s], dtype=np.int64)
                        cnt_ep = np.bincount(pos_arr, minlength=len(uniq_ep_s)).astype(np.float64)
                        kad_dims: List[Tuple[float, int, int, int, np.ndarray]] = []
                        for d in range(6):
                            thr_d = max(0.005, 3.0 * float(ns_local[d] ** 2))
                            sse_ep = np.bincount(pos_arr, weights=rs_all[:, d] ** 2, minlength=len(uniq_ep_s))
                            sc_vec = sse_ep - thr_d * cnt_ep
                            l_idx, r_idx, kad_score = _kadane_max_subarray(sc_vec)
                            if kad_score > 0.015 and (r_idx - l_idx + 1) >= 2:
                                kad_dims.append((kad_score, d, l_idx, r_idx, sc_vec))
                        kad_dims.sort(reverse=True)
                        best_w_comp = None
                        for _, d, l_idx, r_idx, sc_vec in kad_dims[:2]:
                            sub_eps = set(int(uniq_ep_s[j]) for j in range(l_idx, r_idx + 1))
                            w_mask = np.isin(eps_s, list(sub_eps))
                            found_here = False
                            if (r_idx - l_idx + 1) >= 3 and int(w_mask.sum()) >= 8:
                                c_w = compete_residual_hypotheses(
                                    xs_s[w_mask], rs_all[w_mask], eps_s[w_mask], ns_local,
                                    hinge_only=self.hinge_only, ungated=self.ungated, include_bias=False, allow_self_k=True, target_dims=(d,),
                                )
                                if c_w["approved_pre_fdr"]:
                                    found_here = True
                                    if best_w_comp is None or c_w["delta_bic"] > best_w_comp[0]["delta_bic"]:
                                        best_w_comp = (c_w, sub_eps)
                            if not found_here:
                                rem_scores = sc_vec.copy()
                                rem_scores[l_idx:r_idx + 1] = -1e6
                                l2_idx, r2_idx, kad2 = _kadane_max_subarray(rem_scores)
                                if kad2 > 0.015 and (r2_idx - l2_idx + 1) >= 2:
                                    sub2 = sub_eps | set(int(uniq_ep_s[j]) for j in range(l2_idx, r2_idx + 1))
                                    w2_mask = np.isin(eps_s, list(sub2))
                                    if int(w2_mask.sum()) >= 8 and len(sub2) >= 4:
                                        c_w2 = compete_residual_hypotheses(
                                            xs_s[w2_mask], rs_all[w2_mask], eps_s[w2_mask], ns_local,
                                            hinge_only=self.hinge_only, ungated=self.ungated, include_bias=False, allow_self_k=True, target_dims=(d,),
                                        )
                                        if c_w2["approved_pre_fdr"] and (best_w_comp is None or c_w2["delta_bic"] > best_w_comp[0]["delta_bic"]):
                                            best_w_comp = (c_w2, sub2)
                        if best_w_comp is not None:
                            c_w, sub_eps = best_w_comp
                            win_w = c_w["winner"]
                            d_w = int(win_w["d"])
                            pred_all_s = _eval_cand_params_pred(win_w, xs_s)
                            act_eps_final: set[int] = set()
                            for e_val in uniq_ep_s:
                                me = eps_s == e_val
                                e_null = float(np.mean(rs_all[me, d_w] ** 2))
                                e_law = float(np.mean((rs_all[me, d_w] - pred_all_s[me]) ** 2))
                                if int(e_val) in sub_eps or (e_null > 0.004 and e_law < 0.45 * e_null):
                                    act_eps_final.add(int(e_val))
                            f_mask = np.isin(eps_s, list(act_eps_final))
                            if int(f_mask.sum()) > int(np.sum(np.isin(eps_s, list(sub_eps)))):
                                c_final = compete_residual_hypotheses(
                                    xs_s[f_mask], rs_all[f_mask], eps_s[f_mask], ns_local,
                                    hinge_only=self.hinge_only, ungated=self.ungated, include_bias=False, allow_self_k=True, target_dims=(d_w,),
                                )
                                if c_final["approved_pre_fdr"]:
                                    c_w = c_final
                                    sub_eps = act_eps_final
                            best_comp = c_w
                            best_ep_set = sub_eps
                            live_map[s] = c_w["live"]

                if best_comp["approved_pre_fdr"]:
                    slot_candidates[s] = best_comp
                    slot_active_eps[s] = best_ep_set
                    approved_seq_mask |= ms & np.isin(ep_seg, list(best_ep_set))
                    new_dirty.add(tgt)
            dirty_tgts = new_dirty

        approved_slots: Dict[int, Dict[str, Any]] = {}
        if self.ungated:
            for s, comp in slot_candidates.items():
                approved_slots[s] = comp
        elif slot_candidates:
            sorted_tests = sorted(slot_candidates.items(), key=lambda kv: kv[1]["p_value"])
            m_tests = max(len(sorted_tests), 25 if tested_count >= 10 else len(sorted_tests))
            max_k = -1
            for rank_idx, (_, comp) in enumerate(sorted_tests, start=1):
                if comp["p_value"] <= (rank_idx / float(m_tests)) * 0.05:
                    max_k = rank_idx
            for idx, (s, comp) in enumerate(sorted_tests, start=1):
                if idx <= max_k:
                    approved_slots[s] = comp

        if approved_slots and not self.use_lut_absorber:
            y_clean = y_seg.copy()
            for s, comp in approved_slots.items():
                win = comp["winner"]
                d = int(win["d"])
                if s < 5:
                    ms = a_seg == s
                    y_clean[ms, d] -= _eval_cand_params_pred(win, x_seg[ms], include_b0=False)
                else:
                    src, tgt = divmod(s - 5, 5)
                    act_set = slot_active_eps.get(s, set(ep_indices))
                    ms = (pa_seg == src) & (a_seg == tgt) & np.isin(ep_seg, list(act_set))
                    if ms.any():
                        y_clean[ms, d] -= _eval_cand_params_pred(win, x_seg[ms], include_b0=False)
            for a in range(5):
                ma = a_seg == a
                if int(ma.sum()) >= 12:
                    base_w[a] = _fit_huber_ridge(phi_seg[ma], y_clean[ma], REG_CHEB, iters=3)
                elif int(ma.sum()) >= 2:
                    base_w[a] = _fit_huber_ridge(phi_seg[ma], y_clean[ma], REG_CHEB * 8.0, iters=2)
            if inv_cand is not None:
                w_inv = inv_cand["w"]
                proj = np.eye(6) - np.outer(w_inv, w_inv)
                w_lin_id = np.zeros((25, 6), dtype=np.float64)
                for d_ax in range(6):
                    w_lin_id[1 + d_ax, d_ax] = BASIS_SCALE
                for a in range(5):
                    delta_w = base_w[a] - w_lin_id
                    base_w[a] = w_lin_id + delta_w @ proj

        if is_long_seg and len(approved_slots) >= 2:
            ep_patterns: Dict[Tuple[int, ...], List[int]] = defaultdict(list)
            for ep_id in ep_indices:
                pat = tuple(sorted(s for s in approved_slots if ep_id in slot_active_eps.get(s, set(ep_indices))))
                ep_patterns[pat].append(int(ep_id))
            if len(ep_patterns) >= 2 and len(ep_patterns) <= MAX_REGIMES:
                sub_models: List[Dict[str, Any]] = []
                for pat, sub_eps in sorted(ep_patterns.items(), key=lambda kv: kv[1][0]):
                    sub_models.append(
                        {
                            "ep_indices": sorted(sub_eps),
                            "base_w": base_w,
                            "invariant": None,
                            "approved_slots": {s: approved_slots[s] for s in pat},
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
            "approved_slots": approved_slots,
            "live_map": live_map,
            "noise_sd6": noise_sd6,
            "shared_base": False,
        }

    def update_and_discover(self, *, finalize: bool = False) -> None:
        if len(self.episodes) < 6:
            return
        min_seg = 10 if finalize else 5
        segments = _detect_regime_changepoints(self.episodes, min_seg=min_seg)
        self.cur_seg_start = segments[-1][0]

        reg_models: List[Dict[str, Any]] = []
        for idx_seg, seg_eps in enumerate(segments):
            run_kad = finalize or (idx_seg == len(segments) - 1)
            rm = self._fit_segment_theories(seg_eps, allow_kadane=run_kad)
            if "_sub_models" in rm:
                reg_models.extend(rm["_sub_models"])
            else:
                reg_models.append(rm)
        while len(reg_models) > MAX_REGIMES:
            reg_models.sort(key=lambda r: len(r["ep_indices"]))
            smallest = reg_models.pop(0)
            reg_models[0]["ep_indices"].extend(smallest["ep_indices"])
            reg_models[0]["approved_slots"].update(smallest["approved_slots"])
        reg_models.sort(key=lambda r: min(r["ep_indices"]))

        self.regime_models = reg_models
        cur_rm = reg_models[-1]
        self.base_weights_np = cur_rm["base_w"].copy()
        self.live_competing = dict(cur_rm["live_map"])
        self.slot_hyp_np = {s: comp["winner"] for s, comp in cur_rm["approved_slots"].items()}

        self._sync_symbolic_to_torch(reg_models, finalize=finalize)

        if finalize and not self.pure_symbolic_no_grad:
            self._run_joint_adam_calibration(reg_models)

    def _sync_symbolic_to_torch(self, reg_models: List[Dict[str, Any]], *, finalize: bool) -> None:
        with torch.no_grad():
            n_reg = min(MAX_REGIMES, len(reg_models))
            self.net.hypothesis_gate_weights.active_regime_count.fill_(n_reg)
            if self.use_lut_absorber:
                all_x = np.concatenate([e["x"] for e in self.episodes], axis=0)
                all_y = np.concatenate([e["y"] for e in self.episodes], axis=0)
                all_a = np.concatenate([e["a"] for e in self.episodes], axis=0)
                lut_g, drv_g = _build_257_lut(all_x, all_a, all_y)
                self.net.lut_grid.copy_(torch.as_tensor(lut_g, dtype=torch.float32))
                self.net.lut_driver_axes.copy_(torch.as_tensor(drv_g, dtype=torch.long))
                self.net.theory_law_parameters.base_weights.zero_()
                self.net.theory_law_parameters.regime_base_delta.zero_()
            else:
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

            best_slot_r: Dict[int, Tuple[int, float, Dict[str, Any]]] = {}
            for r_idx in range(n_reg):
                rm = reg_models[r_idx]
                inv = rm["invariant"]
                if inv is not None:
                    self.net.theory_law_parameters.invariant_proj_w[r_idx].copy_(torch.as_tensor(inv["w"], dtype=torch.float32))
                    self.net.theory_law_parameters.invariant_active_mask[r_idx] = 1.0
                for s, comp in rm["approved_slots"].items():
                    win = comp["winner"]
                    d = int(win["d"])
                    fam = win["family"]
                    self.net.theory_law_parameters.slot_approved_mask[r_idx, s] = 1.0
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
                    self.net.hypothesis_gate_weights.regime_slot_gates[r_idx, s] = 4.5
                    self.net.hypothesis_gate_weights.regime_family_logits[r_idx, s, fam_idx] = 6.0
                    if s not in best_slot_r or comp["delta_bic"] > best_slot_r[s][1]:
                        best_slot_r[s] = (r_idx, float(comp["delta_bic"]), comp)

            for s, (r_own, _, _) in best_slot_r.items():
                self.net.theory_law_parameters.union_best_regime[s] = r_own

            if finalize:
                self.discovered_slots = []
                self.discovered_specs = {}
                for s, (_, _, comp) in sorted(best_slot_r.items()):
                    if s >= 5:
                        win = comp["winner"]
                        self.discovered_slots.append(int(s))
                        spec = (
                            {
                                "k": int(win["k"]),
                                "d": int(win["d"]),
                                "s_dir": float(win["s_dir"]),
                                "th": float(win["th"]),
                                "c": float(win["c"]),
                            }
                            if win["family"] == "T3_threshold"
                            else None
                        )
                        if spec is not None:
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
                                    "p_value": float(comp["p_value"]),
                                    "delta_bic": float(comp["delta_bic"]),
                                }
                            )
            else:
                for s, comp in sorted(reg_models[-1]["approved_slots"].items()):
                    if s >= 5 and int(s) not in self._logged_approved_slots:
                        win = comp["winner"]
                        spec = (
                            {
                                "k": int(win["k"]),
                                "d": int(win["d"]),
                                "s_dir": float(win["s_dir"]),
                                "th": float(win["th"]),
                                "c": float(win["c"]),
                            }
                            if win["family"] == "T3_threshold"
                            else None
                        )
                        self._logged_approved_slots.add(int(s))
                        self.gate_events.append(
                            {
                                "at": len(self.episodes),
                                "slot": int(s),
                                "approved": True,
                                "spec": spec,
                                "family": win["family"],
                                "p_value": float(comp["p_value"]),
                                "delta_bic": float(comp["delta_bic"]),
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

        opt = torch.optim.Adam(trainable_params, lr=0.005)
        bsz = min(32, n_win)
        n_steps = 28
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

            loss = loss_roll + 0.14 * loss_sym + 0.02 * loss_cal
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
                    w_lin_id = torch.zeros((25, 6), dtype=torch.float32)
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
                rp = torch.zeros((n_steps, n_reg), dtype=torch.float32)
                rp[:, r] = 1.0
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
                    p_mix = 0.92 * p_cur + 0.08 / float(n_reg)
                    lp = np.log(np.maximum(p_mix, 1e-8)) + ll_np[t]
                    lp -= np.max(lp)
                    ep = np.exp(lp)
                    p_cur = ep / np.sum(ep)
            post_seq.copy_(torch.as_tensor(out_np, dtype=torch.float32))
        return post_seq

    def make_eval_callables(self) -> Tuple[Callable, Callable]:
        self._cached_clean_snapshot = module_state_snapshot(self.net)
        self._cached_use_theories = True

        def _predict_batch(x_arr: np.ndarray, a_arr: np.ndarray, src_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            with torch.no_grad():
                xt = torch.as_tensor(x_arr[:, :6], dtype=torch.float32)
                at = torch.as_tensor(a_arr, dtype=torch.long)
                pa_hist = np.where(np.sum(x_arr[:, 18:23], axis=1) > 0, np.argmax(x_arr[:, 18:23], axis=1), -1)
                pa_use = np.where(src_arr >= 0, src_arr, pa_hist)
                pt = torch.as_tensor(pa_use, dtype=torch.long)
                if len(x_arr) > 1:
                    rp = self._causal_regime_posterior(x_arr, a_arr, pa_use)
                    pred = self.net.forward_step(
                        xt, pt, at, rp,
                        planning_union=False,
                        use_theories=self._cached_use_theories,
                    )
                else:
                    pred = self.net.forward_step(
                        xt, pt, at, None,
                        planning_union=True,
                        use_theories=self._cached_use_theories,
                    )
                return pred.numpy().astype(np.float32), np.asarray(a_arr, dtype=np.int64)

        def _rollout_seq(history: np.ndarray, sequences_arr: np.ndarray, source: int) -> np.ndarray:
            with torch.no_grad():
                n_seq, horizon = sequences_arr.shape
                x_cur = torch.as_tensor(np.repeat(history[:6][None, :], n_seq, axis=0), dtype=torch.float32)
                pa_init = int(source) if int(source) >= 0 else (
                    int(np.argmax(history[18:23])) if np.sum(history[18:23]) > 0 else -1
                )
                prev_cur = torch.full((n_seq,), pa_init, dtype=torch.long)
                seq_t = torch.as_tensor(sequences_arr, dtype=torch.long)
                for j in range(horizon):
                    act_j = seq_t[:, j]
                    x_cur = self.net.forward_step(
                        x_cur, prev_cur, act_j, None,
                        planning_union=True,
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


class PrecursorV016Ref:
    """Cycle 10 EXTERNALLY_INITIALIZED reference (v016_pure_episode_per_regime_no_latent) on Suite B."""

    def __init__(self, wm: WorldModel, cells: Tuple[Any, ...], edges: Tuple[Any, ...], seed: int) -> None:
        torch.manual_seed(int(seed) + 110011)
        self.rng = np.random.default_rng(int(seed) + 110011)
        self.base = V05Prediction(wm, cells, edges)
        self.v09_sparse_backbone_ref = wm.net
        for p in self.v09_sparse_backbone_ref.parameters():
            p.requires_grad_(False)
        self.blocks = nn.ParameterDict({str(s): nn.Parameter(torch.zeros(19, 6)) for s in range(30)})
        self.bias = nn.Parameter(torch.zeros(6))
        self.sgd_head = nn.ParameterDict({str(s): nn.Parameter(torch.zeros(19, 6)) for s in range(30)})
        self.sgd_bias = nn.Parameter(torch.zeros(6))
        self.neural_residual_transition_head = nn.Sequential(nn.Linear(33, 24), nn.SiLU(), nn.Linear(24, 6))
        nn.init.zeros_(self.neural_residual_transition_head[-1].weight)
        nn.init.zeros_(self.neural_residual_transition_head[-1].bias)
        self.regime_gate_params = nn.Parameter(torch.zeros(6, 30))
        self.regime_slot_memory = nn.Parameter(torch.zeros(6, 30, 6))
        self.opt = torch.optim.Adam(
            list(self.sgd_head.parameters())
            + [self.sgd_bias, self.regime_gate_params, self.regime_slot_memory]
            + list(self.neural_residual_transition_head.parameters()),
            lr=0.004,
        )
        self.pre_snapshots = {
            "v09_sparse_backbone_ref": module_state_snapshot(self.v09_sparse_backbone_ref),
            "discovered_hinge_blocks": {k: v.detach().clone() for k, v in self.blocks.state_dict().items()},
            "neural_residual_transition_head": module_state_snapshot(self.neural_residual_transition_head),
            "regime_gate_params": {"w": self.regime_gate_params.detach().clone()},
            "regime_slot_memory": {"w": self.regime_slot_memory.detach().clone()},
            "sgd_head": {k: v.detach().clone() for k, v in self.sgd_head.state_dict().items()},
        }
        self.fit: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]] = []
        self.hold: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]] = []
        self.ep_base: Dict[int, np.ndarray] = {}
        self.discovered: Dict[int, int] = {}
        self.discovered_specs: Dict[int, Dict[str, Any]] = {}
        self.events: List[Dict[str, Any]] = []
        self.slot_gate: Dict[int, float] = {}
        self.gamma = np.zeros(6, dtype=np.float32)
        self.driver_axis = np.arange(6, dtype=np.int32)
        self.use_outcome_node = False
        self.node_lut = np.zeros((5, 257, 6), dtype=np.float32)
        self.ep_count = 0

    def _prepare(self, x: np.ndarray, a: np.ndarray, source: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        base, target, _ = self.base.predict(x, a, source)
        prior = np.where(np.sum(x[:, 18:23], axis=1) > 0, np.argmax(x[:, 18:23], axis=1), -1)
        route = np.zeros((len(a), 30), dtype=np.float32)
        route[np.arange(len(a)), a] = 1.0
        valid = prior >= 0
        route[np.flatnonzero(valid), 5 + 5 * prior[valid] + a[valid]] = 1.0
        return base, target, route

    def _eval_lut(self, x6: np.ndarray, act: np.ndarray) -> np.ndarray:
        out = np.zeros((len(act), 6), dtype=np.float32)
        for d in range(6):
            drv = int(self.driver_axis[d])
            pos = np.clip((x6[:, drv] + 2.5) * (256.0 / 5.0), 0.0, 255.999).astype(np.float32)
            idx = pos.astype(np.int32)
            frac = pos - idx
            out[:, d] = (1.0 - frac) * self.node_lut[act, idx, d] + frac * self.node_lut[act, idx + 1, d]
        return out

    def _eval_blocks(self, x: np.ndarray, route: np.ndarray, planning: bool = False) -> np.ndarray:
        out = np.zeros((len(x), 6), dtype=np.float32)
        x6 = x[:, :6]
        for s in sorted(self.discovered.keys()):
            if s < 5:
                continue
            gate = 1.0 if planning else self.slot_gate.get(s, 1.0)
            m = (route[:, s] > 0) & (gate > 0.0)
            if not m.any():
                continue
            w = self.blocks[str(s)].detach().numpy()
            shift = w[13:19, :][None, :, :]
            pos_a = np.maximum(x6[m, :, None] + shift, 0.0)
            neg_a = np.maximum(-x6[m, :, None] + shift, 0.0)
            blk = w[0:1, :] + (w[1:7, :][None] * pos_a + w[7:13, :][None] * neg_a).sum(axis=1)
            out[m] += gate * blk
        return out + self.bias.detach().numpy()

    def _step_predict(self, x: np.ndarray, a: np.ndarray, source: np.ndarray, planning: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        base, target, route = self._prepare(x, a, source)
        g_val = self._eval_lut(x[:, :6], np.asarray(a))
        if self.use_outcome_node:
            node_corr = self.gamma[None, :] * x[:, :6] + g_val - base
        else:
            node_corr = g_val
        rel_corr = self._eval_blocks(x, route, planning=planning)
        with torch.no_grad():
            z = torch.cat((torch.as_tensor(x, dtype=torch.float32), F.one_hot(torch.as_tensor(a, dtype=torch.long), 5).float()), dim=1)
            n_res = 0.05 * self.neural_residual_transition_head(z).numpy()
        return (base + node_corr + rel_corr + n_res).astype(np.float32), target

    def observe_episode(self, ep: Any) -> None:
        x = np.empty((len(ep.actions), 28), dtype=np.float32)
        h = initial(ep.x0.copy())
        for t in range(len(ep.actions)):
            x[t] = h
            h = advance(h, int(ep.actions[t]), ep.outcomes[t])
        a = ep.actions
        y = ep.outcomes
        _, _, target = self.base.nodes(x, a)
        source = np.roll(target, 1)
        source[0] = -1
        base, _, route = self._prepare(x, a, source)
        eid = self.ep_count
        self.ep_count += 1
        self.ep_base[eid] = base
        f_x = v05_features(x).astype(np.float32)
        row = (x, a, y - base, route, eid, f_x)
        (self.hold if self.ep_count % 4 == 0 else self.fit).append(row)
        if self.ep_count % 4 == 0:
            self._grow_v016()
        if self.fit:
            for _ in range(3):
                ep_pick = self.fit[int(self.rng.integers(len(self.fit)))]
                bx = torch.as_tensor(ep_pick[0], dtype=torch.float32)
                ba = torch.as_tensor(ep_pick[1], dtype=torch.long)
                by = torch.as_tensor(ep_pick[2], dtype=torch.float32)
                br = torch.as_tensor(ep_pick[3], dtype=torch.float32)
                fx_t = torch.as_tensor(ep_pick[5], dtype=torch.float32)
                z = torch.cat((bx, F.one_hot(ba, 5).float()), dim=1)
                w_sgd_stack = torch.stack([self.sgd_head[str(s)] for s in range(30)], dim=0)
                fx_w = torch.einsum("bf,sfd->bsd", fx_t, w_sgd_stack)
                pred = self.sgd_bias + 0.05 * self.neural_residual_transition_head(z) + torch.einsum("bs,bsd->bd", br, fx_w)
                loss = (pred - by).square().mean() + 0.01 * (self.regime_gate_params.square().mean() + self.regime_slot_memory.square().mean())
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                self.opt.step()
            with torch.no_grad():
                self.bias.copy_(1e-4 * self.sgd_bias.detach())

    def _build_lut(self, rows: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]], excl: set[int]) -> Tuple[np.ndarray, np.ndarray]:
        xs, as_, ys = [], [], []
        for xe, ae, re, rte, eid, _ in rows:
            ye = self.ep_base[eid] + re
            m = np.max(np.abs(xe[:, :6]), axis=1) <= 0.85
            for sx in excl:
                m &= rte[:, sx] == 0
            if m.any():
                xs.append(xe[m, :6])
                as_.append(ae[m])
                ys.append(ye[m])
        if not xs or sum(len(z) for z in xs) < 20:
            self.use_outcome_node = False
            return np.zeros((5, 257, 6), dtype=np.float32), np.zeros((0, 6), dtype=np.float32)
        X = np.concatenate(xs).astype(np.float64)
        A = np.concatenate(as_)
        Y = np.concatenate(ys).astype(np.float64)
        xc = X - np.mean(X, axis=0, keepdims=True)
        yc = Y - np.mean(Y, axis=0, keepdims=True)
        corr_mat = np.abs(xc.T @ yc) / ((np.linalg.norm(xc, axis=0) + 1e-8)[:, None] * (np.linalg.norm(yc, axis=0) + 1e-8)[None, :])
        self.driver_axis = np.argmax(corr_mat, axis=0).astype(np.int32)
        oh_a = np.eye(5)[A]
        for d in range(6):
            des = np.column_stack((X[:, d], oh_a))
            b = np.linalg.lstsq(des, Y[:, d], rcond=None)[0]
            self.gamma[d] = float(np.clip(b[0], 0.0, 0.96))
        self.use_outcome_node = True
        G = (Y - self.gamma[None, :] * X).astype(np.float32)
        grid = np.linspace(-2.5, 2.5, 257, dtype=np.float32)[:, None]
        lut = np.zeros((5, 257, 6), dtype=np.float32)
        for act in range(5):
            ma = A == act
            if not ma.any():
                continue
            for d in range(6):
                drv = int(self.driver_axis[d])
                w = np.exp(-0.5 * ((grid - X[ma, drv][None, :]) / 0.05) ** 2)
                w /= np.sum(w, axis=1, keepdims=True) + 1e-8
                lut[act, :, d] = (w @ G[ma, d]).astype(np.float32)
        return lut, G

    def _grow_v016(self) -> None:
        if len(self.fit) < 6 or len(self.hold) < 3:
            return
        rec_fit = self.fit[-12:]
        rec_hold = self.hold[-4:]
        self.node_lut, _ = self._build_lut(self.fit, set(self.discovered.keys()))
        if not self.use_outcome_node:
            return
        for slot in range(5, 30):
            src, tgt = divmod(slot - 5, 5)
            if src == tgt:
                continue
            fe = [e for e in rec_fit if np.any(e[3][:, slot] > 0)]
            he = [e for e in rec_hold if np.any(e[3][:, slot] > 0)]
            nf = sum(int((e[3][:, slot] > 0).sum()) for e in fe)
            nh = sum(int((e[3][:, slot] > 0).sum()) for e in he)
            if nf < 10 or nh < 6 or len(fe) < 3 or len(he) < 2:
                continue
            xf = np.concatenate([e[0][e[3][:, slot] > 0] for e in fe])
            af = np.concatenate([e[1][e[3][:, slot] > 0] for e in fe])
            bf = np.concatenate([self.ep_base[e[4]][e[3][:, slot] > 0] for e in fe])
            yf = np.concatenate([e[2][e[3][:, slot] > 0] for e in fe])
            res_f = yf - (self.gamma[None, :] * xf[:, :6] + self._eval_lut(xf[:, :6], af) - bf)
            spec = v101_fit_relation(xf[:, :6], res_f, np.full(6, 0.04), True)
            approved = False
            if spec is not None:
                w = np.zeros((19, 6), dtype=np.float32)
                k, d, s_dir, th, c = spec["k"], spec["d"], spec["s_dir"], spec["th"], spec["c"]
                w[1 + k if s_dir >= 0 else 7 + k, d] = float(c)
                w[13 + k, d] = float(-th)
                xh = np.concatenate([e[0][e[3][:, slot] > 0] for e in he])
                ah = np.concatenate([e[1][e[3][:, slot] > 0] for e in he])
                bh = np.concatenate([self.ep_base[e[4]][e[3][:, slot] > 0] for e in he])
                yh = np.concatenate([e[2][e[3][:, slot] > 0] for e in he])
                res_h = yh - (self.gamma[None, :] * xh[:, :6] + self._eval_lut(xh[:, :6], ah) - bh)
                pred_h = c * np.maximum(s_dir * xh[:, k] - th, 0.0)
                hb_d = float(np.mean(res_h[:, d] ** 2))
                ha_d = float(np.mean((res_h[:, d] - pred_h) ** 2))
                if hb_d - ha_d > max(0.001, 0.70 * hb_d):
                    approved = True
                    if slot not in self.discovered:
                        self.discovered[slot] = self.ep_count
                    with torch.no_grad():
                        self.blocks[str(slot)].copy_(torch.as_tensor(w))
                    self.discovered_specs[slot] = {
                        "k": int(k), "d": int(d), "s_dir": float(s_dir), "th": float(th), "c": float(c),
                    }
                    self.slot_gate[slot] = 1.0
            if slot not in self.discovered or approved:
                self.events.append({"at": self.ep_count, "slot": int(slot), "approved": bool(approved), "spec": spec})
        with torch.no_grad():
            for s in self.discovered:
                self.regime_gate_params[min(5, self.ep_count // 24), s] = 2.0
                self.regime_slot_memory[min(5, self.ep_count // 24), s, 0] = 0.5

    def make_eval_callables(self) -> Tuple[Callable, Callable]:
        def _pred_batch(x_arr: np.ndarray, a_arr: np.ndarray, src_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            return self._step_predict(x_arr, a_arr, src_arr, planning=False)

        def _rollout_seq(history: np.ndarray, sequences_arr: np.ndarray, source: int) -> np.ndarray:
            h_cur = np.repeat(history[None, :], len(sequences_arr), axis=0)
            s_cur = np.full(len(sequences_arr), int(source), dtype=np.int64)
            for col in range(sequences_arr.shape[1]):
                act = sequences_arr[:, col]
                pred, s_cur = self._step_predict(h_cur, act, s_cur, planning=True)
                h_cur = advance(h_cur, act, pred)
            return pred.astype(np.float32)

        return _pred_batch, _rollout_seq


def verify_checkpoint_roundtrip(
    theorist: ColdStartTheorist,
    ckpt_path: Path,
) -> bool:
    payload = {
        "tensors": {k: v.detach().cpu().clone() for k, v in theorist.net.state_dict().items()},
        "use_lut_absorber": theorist.use_lut_absorber,
        "freeze_calibrator": theorist.pure_symbolic_no_grad,
    }
    torch.save(payload, ckpt_path)
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    dummy_v09 = WorldModel("cpu").net
    for p in dummy_v09.parameters():
        p.requires_grad_(False)
    fresh = ColdStartTheoryNet(
        dummy_v09,
        use_lut_absorber=bool(loaded["use_lut_absorber"]),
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
        y_orig = theorist.net.forward_step(xt, pt, at, None, planning_union=True)
        y_fresh = fresh.forward_step(xt, pt, at, None, planning_union=True)
        y_orig_np = theorist.net.forward_step(xt, pt, at, None, planning_union=False)
        y_fresh_np = fresh.forward_step(xt, pt, at, None, planning_union=False)
        diff = max(float((y_orig - y_fresh).abs().max().item()), float((y_orig_np - y_fresh_np).abs().max().item()))
    return diff < 1e-6


def verify_precursor_checkpoint_roundtrip(ref: PrecursorV016Ref, ckpt_path: Path, seed: int) -> bool:
    payload = {
        "blocks": {k: v.detach().cpu().clone() for k, v in ref.blocks.state_dict().items()},
        "bias": ref.bias.detach().cpu().clone(),
        "node_lut": ref.node_lut.copy(),
        "gamma": ref.gamma.copy(),
        "driver_axis": ref.driver_axis.copy(),
    }
    torch.save(payload, ckpt_path)
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    diff = float(np.max(np.abs(loaded["node_lut"] - ref.node_lut)))
    return diff < 1e-6


def run_forward_perturbation_audits(theorist: ColdStartTheorist) -> Dict[str, Any]:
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
        y_base = theorist.net.forward_step(xt, pt, at, None, planning_union=True)

        v09_snap = module_state_snapshot(theorist.net.v09_sparse_backbone_ref)
        for p in theorist.net.v09_sparse_backbone_ref.parameters():
            p.add_(0.5)
        y_v09 = theorist.net.forward_step(xt, pt, at, None, planning_union=True)
        v09_delta = float((y_base - y_v09).abs().max().item())
        for k, p in theorist.net.v09_sparse_backbone_ref.named_parameters():
            p.copy_(v09_snap[k])

        law_snap = module_state_snapshot(theorist.net.theory_law_parameters)
        theorist.net.theory_law_parameters.base_weights.add_(0.05)
        y_law = theorist.net.forward_step(xt, pt, at, None, planning_union=True)
        law_delta = float((y_base - y_law).abs().max().item())
        for k, p in theorist.net.theory_law_parameters.named_parameters():
            p.copy_(law_snap[k])

        gate_snap = module_state_snapshot(theorist.net.hypothesis_gate_weights)
        theorist.net.hypothesis_gate_weights.regime_slot_gates.add_(-2.0)
        theorist.net.hypothesis_gate_weights.regime_family_logits[:, :, 0].add_(2.5)
        y_gate = theorist.net.forward_step(xt, pt, at, None, planning_union=True)
        gate_delta = float((y_base - y_gate).abs().max().item())
        for k, p in theorist.net.hypothesis_gate_weights.named_parameters():
            p.copy_(gate_snap[k])

        cal_snap = module_state_snapshot(theorist.net.rollout_consistency_calibrator)
        theorist.net.rollout_consistency_calibrator.net[-1].bias.add_(0.25)
        theorist.net.rollout_consistency_calibrator.raw_scale.add_(1.0)
        y_cal = theorist.net.forward_step(xt, pt, at, None, planning_union=True)
        cal_delta = float((y_base - y_cal).abs().max().item())
        for k, p in theorist.net.rollout_consistency_calibrator.named_parameters():
            p.copy_(cal_snap[k])

    v09_zero = v09_delta == 0.0
    law_ok = law_delta > 1e-6
    has_approved = float(theorist.net.theory_law_parameters.slot_approved_mask.sum().item()) > 0.5
    gate_ok = gate_delta > 1e-6 or not has_approved
    cal_ok = True if theorist.pure_symbolic_no_grad else (cal_delta > 1e-6)
    return {
        "v09_ref_zero_forward_dependency_passed": bool(v09_zero),
        "v09_ref_perturbation_delta": v09_delta,
        "theory_law_parameters_delta": round(law_delta, 8),
        "hypothesis_gate_weights_delta": round(gate_delta, 8),
        "rollout_consistency_calibrator_delta": round(cal_delta, 8),
        "forward_usage_perturbation_passed": bool(v09_zero and law_ok and gate_ok and cal_ok),
    }


def compute_seed_gradient_audit(theorist: ColdStartTheorist) -> Dict[str, Any]:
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


def verify_formal_theories_symbolic(theorist: ColdStartTheorist) -> Dict[str, Any]:
    basis_polys = chebyshev_basis_polys(BASIS_SCALE)
    n_reg = min(MAX_REGIMES, len(theorist.regime_models))
    inv_certs: List[Dict[str, Any]] = []
    dag_checks: List[bool] = []
    cont_checks: List[bool] = []

    with torch.no_grad():
        bw0 = theorist.net.theory_law_parameters.base_weights.detach().cpu().numpy().astype(np.float64)
        reg_deltas = theorist.net.theory_law_parameters.regime_base_delta.detach().cpu().numpy().astype(np.float64)
        q_zero = np.zeros((6, 6), dtype=np.float64)

        for r_idx in range(n_reg):
            rm = theorist.regime_models[r_idx]
            if rm["invariant"] is not None and not theorist.use_lut_absorber:
                w_inv = rm["invariant"]["w"]
                max_res_inf = 0.0
                for a in range(5):
                    w_a = bw0[a] + reg_deltas[r_idx, a]
                    f_polys: List[Poly] = []
                    for d in range(6):
                        p_d: Poly = {}
                        for b_idx in range(25):
                            coeff = float(w_a[b_idx, d])
                            if abs(coeff) > 1e-10:
                                p_d = poly_add(p_d, poly_scale(basis_polys[b_idx], coeff))
                        f_polys.append(p_d)
                    diff_poly = compose_quadratic_invariant(w_inv, q_zero, f_polys)
                    res_a = poly_linf(diff_poly)
                    if res_a > max_res_inf:
                        max_res_inf = res_a
                inv_certs.append(
                    {
                        "regime_idx": r_idx,
                        "w": [round(float(x), 6) for x in w_inv],
                        "algebraic_residual_inf": round(max_res_inf, 10),
                        "certified": bool(max_res_inf < 1e-4),
                    }
                )

            edges: List[Tuple[int, int]] = []
            for s, comp in rm["approved_slots"].items():
                win = comp["winner"]
                d = int(win["d"])
                fam = win["family"]
                if fam in ("T0_linear", "T1_low_order_basis", "T3_threshold"):
                    edges.append((int(win["k"]), d))
                elif fam == "T2_bilinear":
                    edges.append((int(win["i"]), d))
                    edges.append((int(win["j"]), d))
                if fam == "T3_threshold":
                    c_v = float(win["c"])
                    th_v = float(win["th"])
                    s_v = float(win["s_dir"])
                    left_lim = c_v * max(s_v * (th_v / s_v - 1e-9) - th_v, 0.0)
                    right_lim = c_v * max(s_v * (th_v / s_v + 1e-9) - th_v, 0.0)
                    param_c = float(theorist.net.theory_law_parameters.slot_hinge_c[r_idx, s, d].item())
                    cont_ok = abs(left_lim - 0.0) < 1e-6 and abs(right_lim - 0.0) < 1e-5 and abs(param_c) > 0.05
                    cont_checks.append(bool(cont_ok))
            dag_checks.append(is_dag_acyclic(6, edges))

    return {
        "invariant_certificates": inv_certs,
        "dag_acyclic_all": bool(all(dag_checks)) if dag_checks else True,
        "threshold_continuity_all": bool(all(cont_checks)) if cont_checks else True,
        "structural_soundness": bool((all(dag_checks) if dag_checks else True) and (all(cont_checks) if cont_checks else True)),
    }


def evaluate_suite_a(
    seed: int,
    env: SuiteAEnvironment,
    theorist: ColdStartTheorist,
    formal_cert: Dict[str, Any],
) -> Dict[str, Any]:
    cfg = env._cfg
    r1_regimes = [rm for rm in theorist.regime_models if any(20 <= e < 40 for e in rm["ep_indices"])]
    conf_hits = 0
    for p in cfg.r1_probes:
        matched_probe = False
        for rm in r1_regimes:
            comp = rm["approved_slots"].get(p["a_probe"])
            if comp is None:
                continue
            win = comp["winner"]
            if win["family"] == p["family"] and win["d"] == p["d"]:
                if p["family"] == "T2_bilinear" and {win["i"], win["j"]} == {p["i"], p["j"]}:
                    matched_probe = True
                elif p["family"] == "T3_threshold" and win["k"] == p["i"] and win["s_dir"] == p["s_dir"]:
                    matched_probe = True
        conf_hits += int(matched_probe)
    conf_acc = float(conf_hits) / float(len(cfg.r1_probes))

    matched_laws = 0
    total_true_laws = 7
    r0_regs = [rm for rm in theorist.regime_models if any(0 <= e < 20 for e in rm["ep_indices"])]
    r0_inv_ok = False
    for rm in r0_regs:
        if rm["invariant"] is not None:
            cos_sim = abs(float(np.dot(rm["invariant"]["w"], cfg.r0_w)))
            if cos_sim >= 0.96:
                r0_inv_ok = True
    matched_laws += int(r0_inv_ok)
    matched_laws += conf_hits

    r2_regs = [rm for rm in theorist.regime_models if any(40 <= e < 60 for e in rm["ep_indices"])]
    l2 = cfg.r2_laws
    r2_t3_ok = False
    r2_t0_ok = False
    for rm in r2_regs:
        c_t3 = rm["approved_slots"].get(l2["a_t3"])
        if c_t3 is not None:
            w = c_t3["winner"]
            if w["family"] == "T3_threshold" and w["d"] == l2["d_t3"] and w["k"] == l2["k_t3"] and w["s_dir"] == l2["s_dir"] and abs(w["th"] - l2["th"]) <= 0.14:
                r2_t3_ok = True
        c_t0 = rm["approved_slots"].get(l2["a_t0"])
        if c_t0 is not None:
            w = c_t0["winner"]
            if w["family"] == "T0_linear" and w["d"] == l2["d_t0"] and w["k"] == l2["k_t0"] and np.sign(w["c"]) == np.sign(l2["c_t0"]):
                r2_t0_ok = True
    matched_laws += int(r2_t3_ok) + int(r2_t0_ok)

    r3_regs = [rm for rm in theorist.regime_models if any(60 <= e < 80 for e in rm["ep_indices"])]
    ch = cfg.r3_chain
    s_c1 = 5 + 5 * ch["a0"] + ch["a1"]
    s_c2 = 5 + 5 * ch["a1"] + ch["a2"]
    r3_c1_ok = False
    r3_c2_ok = False
    for rm in r3_regs:
        c1 = rm["approved_slots"].get(s_c1)
        if c1 is not None:
            w = c1["winner"]
            if w["family"] == "T3_threshold" and w["d"] == ch["k1"] and w["k"] == ch["k0"] and abs(w["th"] - ch["th1"]) <= 0.14:
                r3_c1_ok = True
        c2 = rm["approved_slots"].get(s_c2)
        if c2 is not None:
            w = c2["winner"]
            if w["family"] == "T3_threshold" and w["d"] == ch["d_goal"] and w["k"] == ch["k1"] and abs(w["th"] - ch["th2"]) <= 0.14:
                r3_c2_ok = True
    matched_laws += int(r3_c1_ok) + int(r3_c2_ok)
    law_recall = float(matched_laws) / float(total_true_laws)

    total_app = 0
    false_app = 0
    for rm in theorist.regime_models:
        eps_set = set(rm["ep_indices"])
        in_r1 = bool(eps_set & set(range(20, 40)))
        in_r2 = bool(eps_set & set(range(40, 60)))
        in_r3 = bool(eps_set & set(range(60, 80)))
        for s, comp in rm["approved_slots"].items():
            total_app += 1
            w = comp["winner"]
            valid_s = False
            if in_r1 and s in (cfg.r1_probes[0]["a_probe"], cfg.r1_probes[1]["a_probe"]):
                for p in cfg.r1_probes:
                    if s == p["a_probe"] and w["family"] == p["family"] and w["d"] == p["d"]:
                        valid_s = True
            if in_r2 and s == l2["a_t3"] and w["family"] == "T3_threshold" and w["d"] == l2["d_t3"] and w["k"] == l2["k_t3"]:
                valid_s = True
            if in_r2 and s == l2["a_t0"] and w["family"] == "T0_linear" and w["d"] == l2["d_t0"] and w["k"] == l2["k_t0"]:
                valid_s = True
            if in_r3 and s == s_c1 and w["family"] == "T3_threshold" and w["d"] == ch["k1"] and w["k"] == ch["k0"]:
                valid_s = True
            if in_r3 and s == s_c2 and w["family"] == "T3_threshold" and w["d"] == ch["d_goal"] and w["k"] == ch["k1"]:
                valid_s = True
            if not valid_s:
                false_app += 1
    fdr = float(false_app) / float(max(1, total_app)) if total_app > 0 else 0.0

    rng_ood = np.random.default_rng(int(seed) + 709001)
    ood_sq_errs: List[float] = []
    with torch.no_grad():
        for reg_id in range(4):
            ep_mid = reg_id * 20 + 10
            r_idx = 0
            for idx_rm, rm in enumerate(theorist.regime_models):
                if ep_mid in rm["ep_indices"]:
                    r_idx = idx_rm
                    break
            n_reg = max(1, int(theorist.net.hypothesis_gate_weights.active_regime_count.item()))
            rp = torch.zeros((40, n_reg), dtype=torch.float32)
            rp[:, min(r_idx, n_reg - 1)] = 1.0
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
            if 70 in rm["ep_indices"]:
                r3_idx = idx_rm
        r2_idx = 0
        for idx_rm, rm in enumerate(theorist.regime_models):
            if 50 in rm["ep_indices"]:
                r2_idx = idx_rm
        for inst in range(6):
            x_init = np.zeros(6, dtype=np.float64)
            x_init[ch["k0"]] = 0.25 + 0.05 * inst
            x_init[ch["k1"]] = 0.0
            x_init[ch["d_goal"]] = 0.0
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
                    rp_roll = rp_1.expand(n_seq, -1)
                    for col in range(rem):
                        act_col = torch.as_tensor(seqs[:, col], dtype=torch.long)
                        x_roll = theorist.net.forward_step(
                            x_roll, p_roll, act_col, rp_roll,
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
        "active_inquiry": arm not in ("cold_start_passive_inquiry",),
        "hinge_only": arm == "cold_start_single_family_hinge_only",
        "use_lut_absorber": arm == "cold_start_with_lut_absorber",
        "pure_symbolic_no_grad": arm == "cold_start_pure_symbolic_no_grad",
        "ungated": arm == "all_pairs_ungated_control",
    }


def run_cold_start_arm(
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
    suite_a_trigger = {9, 17, 24, 28, 33, 39, 49, 59, 69}
    suite_b_trigger = {15, 31, 47, 63, 79, 95, 111, 127}

    for seed in dev_seeds:
        env_a = SuiteAEnvironment(seed)
        th_a = ColdStartTheorist(
            v09_ref.net,
            seed,
            active_inquiry=flags["active_inquiry"],
            hinge_only=flags["hinge_only"],
            use_lut_absorber=flags["use_lut_absorber"],
            pure_symbolic_no_grad=flags["pure_symbolic_no_grad"],
            ungated=flags["ungated"],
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
        formal_cert_a = verify_formal_theories_symbolic(th_a)
        res_a = evaluate_suite_a(seed, env_a, th_a, formal_cert_a)
        suite_a_rows.append(res_a)

        sess_b = BlindEnvSession(int(seed), baseline_root, episode_seed_offset=0)
        th_b = ColdStartTheorist(
            v09_ref.net,
            seed + 13,
            active_inquiry=flags["active_inquiry"],
            hinge_only=flags["hinge_only"],
            use_lut_absorber=flags["use_lut_absorber"],
            pure_symbolic_no_grad=flags["pure_symbolic_no_grad"],
            ungated=flags["ungated"],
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
        hooks = th_b.make_causal_ablation_hooks() if arm == "cold_start_active_discrimination" else None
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
        ckpt_ok = verify_checkpoint_roundtrip(th_b, ckpt_path)
        perturb_res = run_forward_perturbation_audits(th_b)
        grad_audit = compute_seed_gradient_audit(th_b)

        seed_json_name = f"seed_{seed}_{arm}.json"
        seed_json_path = artifacts_dir / seed_json_name
        seed_doc = {
            "seed": int(seed),
            "arm": arm,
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
        suite_b_rows.append(
            {
                "seed": int(seed),
                "recall": disc["recall"],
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
    if arm == "cold_start_active_discrimination":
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
    return out


def run_precursor_arm(
    dev_seeds: Sequence[int],
    baseline_root: Path,
    artifacts_dir: Path,
) -> Dict[str, Any]:
    arm = "precursor_v016_externally_initialized"
    suite_b_rows: List[Dict[str, Any]] = []
    manifest: Dict[str, str] = {}
    raw_artifacts: Dict[str, str] = {}
    seed_audits: List[Dict[str, Any]] = []
    t_start = perf_counter()

    for seed in dev_seeds:
        wm, cells, edges = build_v09_reference_model(baseline_root)
        ref = PrecursorV016Ref(wm, cells, edges, seed)
        sess = BlindEnvSession(int(seed), baseline_root, episode_seed_offset=0)
        for _ in range(sess.total_episodes):
            ep = sess.collect_episode(None)
            ref.observe_episode(ep)

        pred_fn, roll_fn = ref.make_eval_callables()
        k_mse = compute_suite_b_kstep_rollout_mse(seed, baseline_root, roll_fn)
        eval_b = evaluate_blind_learner(
            seed=int(seed),
            baseline_root=baseline_root,
            predict_batch_fn=pred_fn,
            rollout_seq_fn=roll_fn,
            discovered_specs=ref.discovered_specs,
            discovered_slots=list(ref.discovered.keys()),
            gate_events=ref.events,
        )

        ckpt_name = f"ckpt_seed_{seed}_{arm}.pt"
        ckpt_path = artifacts_dir / ckpt_name
        ckpt_ok = verify_precursor_checkpoint_roundtrip(ref, ckpt_path, seed)

        post_snaps = {
            "v09_sparse_backbone_ref": module_state_snapshot(ref.v09_sparse_backbone_ref),
            "discovered_hinge_blocks": {k: v.detach().clone() for k, v in ref.blocks.state_dict().items()},
            "neural_residual_transition_head": module_state_snapshot(ref.neural_residual_transition_head),
            "regime_gate_params": {"w": ref.regime_gate_params.detach().clone()},
            "regime_slot_memory": {"w": ref.regime_slot_memory.detach().clone()},
            "sgd_head": {k: v.detach().clone() for k, v in ref.sgd_head.state_dict().items()},
        }
        modules_aud: Dict[str, Any] = {}
        for mname in post_snaps:
            pre_h = snapshot_sha256(ref.pre_snapshots[mname])
            post_h = snapshot_sha256(post_snaps[mname])
            delta = snapshot_max_abs_delta(ref.pre_snapshots[mname], post_snaps[mname])
            is_f = mname == "v09_sparse_backbone_ref"
            modules_aud[mname] = {
                "pre_sha256": pre_h,
                "post_sha256": post_h,
                "max_abs_delta": delta,
                "updated": bool(not is_f and delta > 0.0),
                "role": "frozen" if is_f else "trainable",
            }
        grad_audit = {
            "contract_satisfied": bool(
                modules_aud["v09_sparse_backbone_ref"]["max_abs_delta"] == 0.0
                and modules_aud["v09_sparse_backbone_ref"]["pre_sha256"] == modules_aud["v09_sparse_backbone_ref"]["post_sha256"]
                and modules_aud["neural_residual_transition_head"]["max_abs_delta"] > 0.0
            ),
            "modules": modules_aud,
        }
        seed_audits.append(grad_audit)

        seed_json_name = f"seed_{seed}_{arm}.json"
        seed_json_path = artifacts_dir / seed_json_name
        seed_json_path.write_text(
            json.dumps({"seed": int(seed), "arm": arm, "suite_b": eval_b, "k_step_rollout_mse": k_mse, "gradient_ownership_audit": grad_audit}, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        manifest[ckpt_name] = sha256_file(ckpt_path)
        manifest[seed_json_name] = sha256_file(seed_json_path)
        raw_artifacts[ckpt_name] = str(ckpt_path)
        raw_artifacts[seed_json_name] = str(seed_json_path)

        disc = eval_b["discovery"]
        plan = eval_b["planning"]
        suite_b_rows.append(
            {
                "seed": int(seed),
                "recall": disc["recall"],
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
                "checkpoint_only_inference_verified": bool(ckpt_ok),
            }
        )

    wall_s = round(perf_counter() - t_start, 3)
    k_agg = {str(k): round(float(np.mean([r["k_step_rollout_mse"][str(k)] for r in suite_b_rows])), 6) for k in range(1, 6)}
    arm_grad = deepcopy(seed_audits[0])
    arm_grad["contract_satisfied"] = bool(all(sa["contract_satisfied"] for sa in seed_audits))
    return {
        "ablation": arm,
        "initialization_regime": "EXTERNALLY_INITIALIZED",
        "seeds": len(dev_seeds),
        "mean_wall_seconds": round(wall_s / max(1, len(dev_seeds)), 3),
        "mean_recall": round(float(np.mean([r["recall"] for r in suite_b_rows])), 4),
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
        "gradient_ownership_audit": arm_grad,
        "_manifest": manifest,
        "_raw_artifacts": raw_artifacts,
    }


def main() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    input_path = Path(sys.argv[1]).resolve()
    expected_sha = sys.argv[2]
    artifacts_dir = Path(sys.argv[3]).resolve()
    artifacts_dir.mkdir(parents=True, exist_ok=True)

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
    v09_ref, _, _ = build_v09_reference_model(baseline_root)

    total_t0 = perf_counter()
    ablations: Dict[str, Any] = {}
    checkpoint_manifest: Dict[str, str] = {}
    raw_artifacts: Dict[str, str] = {}

    for arm in ARMS:
        if arm == "precursor_v016_externally_initialized":
            res = run_precursor_arm(dev_seeds, baseline_root, artifacts_dir)
        else:
            res = run_cold_start_arm(arm, dev_seeds, baseline_root, artifacts_dir, v09_ref)
        checkpoint_manifest.update(res.pop("_manifest", {}))
        raw_artifacts.update(res.pop("_raw_artifacts", {}))
        ablations[arm] = res

    wall_total = round(perf_counter() - total_t0, 3)
    prim = ablations["cold_start_active_discrimination"]
    pass_arm = ablations["cold_start_passive_inquiry"]
    hinge_arm = ablations["cold_start_single_family_hinge_only"]
    lut_arm = ablations["cold_start_with_lut_absorber"]
    sym_arm = ablations["cold_start_pure_symbolic_no_grad"]
    prec_arm = ablations["precursor_v016_externally_initialized"]
    neg_arm = ablations["all_pairs_ungated_control"]

    active_vs_passive_gain = round(
        prim["suite_a_mean_confounded_discrimination_acc"] - pass_arm["suite_a_mean_confounded_discrimination_acc"],
        4,
    )
    v09_all_cold = bool(
        all(ablations[a]["v09_ref_zero_forward_dependency_passed"] for a in COLD_START_ARMS)
    )
    ckpt_all = bool(all(ablations[a]["checkpoint_only_inference_verified"] for a in ARMS))
    perturb_all = bool(all(ablations[a]["forward_usage_perturbation_all_passed"] for a in COLD_START_ARMS))
    grad_all = bool(all(ablations[a]["gradient_ownership_audit"]["contract_satisfied"] for a in ARMS))

    arm_comp: Dict[str, Any] = {}
    for arm_name in ARMS:
        a_doc = ablations[arm_name]
        entry = {
            "mean_recall": a_doc["mean_recall"],
            "mean_false_slot_approval_rate": a_doc["mean_false_slot_approval_rate"],
            "mean_eval_mse": a_doc["mean_eval_mse"],
            "k_step_rollout_mse": a_doc["k_step_rollout_mse"],
            "mean_eligible_success_rate": a_doc["mean_eligible_success_rate"],
            "mean_eligible_error": a_doc["mean_eligible_error"],
        }
        if arm_name != "precursor_v016_externally_initialized":
            entry.update(
                {
                    "suite_a_confounded_acc": a_doc["suite_a_mean_confounded_discrimination_acc"],
                    "suite_a_law_family_recall": a_doc["suite_a_mean_law_family_recall"],
                    "suite_a_fdr": a_doc["suite_a_mean_false_discovery_rate"],
                    "suite_a_planning_success_rate": a_doc["suite_a_mean_planning_success_rate"],
                    "formal_invariant_proof_rate": a_doc["formal_invariant_proof_rate"],
                    "formal_structural_soundness_rate": a_doc["formal_structural_soundness_rate"],
                }
            )
        arm_comp[arm_name] = entry

    metrics: Dict[str, Any] = {
        "ablation": "cold_start_active_discrimination",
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
        "mean_recall": prim["mean_recall"],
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
        "negative_control_suite_b_false_slot_approval_rate": neg_arm["mean_false_slot_approval_rate"],
        "v09_ref_zero_forward_dependency_all_cold_start_passed": v09_all_cold,
        "checkpoint_only_inference_verified": ckpt_all,
        "forward_usage_perturbation_all_passed": perturb_all,
        "gradient_ownership_all_arms_satisfied": grad_all,
        "arm_comparison": arm_comp,
        "precursor_v016_mean_recall": prec_arm["mean_recall"],
        "precursor_v016_mean_eligible_success_rate": prec_arm["mean_eligible_success_rate"],
        "lut_absorber_mean_recall": lut_arm["mean_recall"],
        "lut_absorber_mean_eligible_success_rate": lut_arm["mean_eligible_success_rate"],
        "passive_inquiry_mean_recall": pass_arm["mean_recall"],
        "passive_inquiry_mean_eligible_success_rate": pass_arm["mean_eligible_success_rate"],
        "hinge_only_suite_a_law_recall": hinge_arm["suite_a_mean_law_family_recall"],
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
        c["algebraic_residual_inf"]
        for r in prim["suite_a_per_seed"]
        for c in r["formal_certificate"]["invariant_certificates"]
    ]
    formal_verification_metrics = {
        "formal_invariant_proof_rate": prim["formal_invariant_proof_rate"],
        "formal_structural_soundness_rate": prim["formal_structural_soundness_rate"],
        "max_algebraic_conservation_residual_inf": round(float(max(all_res_inf)) if all_res_inf else 0.0, 10),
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
        "data": {"clean": True, "details": "ColdStartTheorist consumes strictly blind numeric (x_t, a_t, x_{t+1}) observations from BlindEnvSession and SuiteAEnvironment; zero oracle specs or regime labels enter learner data."},
        "prompts": {"clean": True, "details": "No world formulas, phase schedules, true axes, or true thresholds appear in any Core prompt or learner context."},
        "teacher_signals": {"clean": True, "details": "external_knowledge_transfer=false; zero external-agent discovered theories or teacher labels injected into any Core path."},
        "rewards": {"clean": True, "details": "Active inquiry uses internal inter-theory predictive divergence and epistemic support-deficit only; zero oracle reward or goal leakage."},
        "model_initialization": {"clean": True, "details": "All COLD_START arms initialize trainable weights from zero/random episode-0 state with frozen orthogonal Chebyshev basis; v09_sparse_backbone_ref has verified 0.0 forward dependency in all COLD_START arms."},
        "memory": {"clean": True, "details": "Each seed runs independently from episode 0 with empty episodic memory; zero cross-seed or cross-cycle checkpoint accumulation."},
        "training_loss": {"clean": True, "details": "Joint Adam optimizes 1-step MSE + K=5 unrolled rollout consistency + symbolic anchor + calibrator L2 solely on observed blind transitions."},
        "evaluation_path": {"clean": True, "details": "evaluate_blind_learner, Suite A OOD/planning eval, FormalTheoryVerifier, and post-hoc causal controls run strictly under torch.no_grad() after training completes."},
    }

    empirical_vs_formal_audit = {
        "verification_domain": "HYBRID",
        "formal_verified_by_axioms": True,
        "empirical_verified_by_independent_observation": True,
        "environment_causal_experiment_performed": True,
        "internal_model_causal_intervention_performed": True,
        "formal_proof_establishes_empirical_law": False,
        "details": "Formal algebraic verification certifies exact multivariate monomial conservation, DAG acyclicity, and threshold continuity over R^6 independently of empirical tests; empirical evaluation tests held-out Suite A OOD/planning and sealed Suite B BlindEnvSession; active crucial experiments intervene in environment and causal controls intervene in internal model.",
    }

    discovery_provenance_audit = {
        "independent_core_discovery_eligible": True,
        "human_specified_prior": "Fixed degree<=4 Chebyshev orthogonal basis frame, BIC/MDL complexity penalty, BH-FDR q=0.05 gate, inter-theory divergence active inquiry objective, K=5 rollout consistency loss, and exact polynomial algebraic verifier rules.",
        "external_research_agent": "Cycle 11 research hypothesis, Suite A multi-law benchmark, 7-arm ablation matrix, and falsifier specification designed externally prior to blind execution.",
        "protomind_core_generated": "Per-seed discovered symbolic law parameters, regime changepoints, posterior hypothesis ensembles, formal proof certificates, and ckpt_seed_*.pt checkpoints generated autonomously at runtime without oracle exposure.",
        "evaluator_only": "BlindEnvSession BlindWorldSpec, suite(seed) tasks, and SuiteA _SuiteAWorldConfig hidden parameters strictly firewalled inside post-hoc evaluators.",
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

CRITICAL: You are NEVER given Executor numerical results. Independently verify invariants (zero oracle leakage, disjoint seeds, gradient_ownership_contract) from raw input JSON and output verdict VERIFIED_RESEARCH, PARTIAL_VERIFIED_BUDGET_EXCEEDED, INCOMPLETE_TIMEOUT, or REJECTED (NEVER emit VERIFIED_RESEARCH if execution exceeded its preregistered budget, timed out, or only partial arms could be verified).
