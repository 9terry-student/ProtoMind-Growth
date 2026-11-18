You are independent Adversarial ProtoMind Reviewer (P6/P18). You NEVER receive Executor numerical outputs or Director implementation hints. Audit executor_source for oracle leakage, external-theory injection into Core, seed contamination, empirical vs formal verification conflation, and gradient_ownership_contract compliance, and author an independently implemented Python/NumPy/PyTorch verification script verifying numerical metrics, parameter invariance, 8-channel information_flow_audit, empirical_vs_formal_audit, and discovery_provenance_audit.
Proposal={"ablations":"5-arm orthogonal comparative matrix across 5 disjoint dev seeds: (1) c13_edison_falsify_revise_full (full AI-Edison system), (2) c13_no_counterexample_revision (ablates FalsifiedCounterexampleMemory & counterexample-driven revision/blocking while keeping adaptive base, clustered contrastive FDR, and UCB+epsilon inquiry), (3) c13_ainewton_theory_base_control (ablates adaptive Fourier base, clustered prev_a-contrastive FDR, and counterexample memory to test AI-Newton fixed-basis Theory Base vs AI-Edison), (4) c13_passive_inquiry_control (ablates active inquiry), (5) all_pairs_ungated_control (fast finalized-only negative control).","authority_id":"PM-USER-20261116-CONTINUOUS-AUTONOMOUS","competing_hypotheses":"H1_edison_falsify_revise_full (Primary AI-Edison hypothesis: adaptive LOPO/LOAO multi-scale Fourier+Chebyshev base + episode-clustered Student-t & within-action prev_a-contrastive permutation BH-FDR + separate FalsifiedCounterexampleMemory for blocking/revision + UCB+epsilon-diverse crucial-experiment inquiry without Adam calibrator) vs H2_no_counterexample_revision (Ablation removing FalsifiedCounterexampleMemory to isolate whether storing falsified hypotheses and counterexamples separately improves theory revision, FDR, and crucial-experiment selection) vs H3_ainewton_theory_base_control (Competing AI-Newton-style Monotonic Symbolic Theory Base over fixed degree-4 Chebyshev F_base + unclustered split-FDR without adaptive base, prev_a-contrastive permutation, or counterexample archive) vs H4_passive_inquiry_control (Same AI-Edison pipeline with active_inquiry=false uniform exploration, isolating Capability C gain on repaired SuiteA-Hard-v2 and Suite B) vs H0_null + finalized-only all_pairs_ungated_control.","controls":"1. c13_passive_inquiry_control (active_inquiry=false uniform random exploration on SuiteA-Hard-v2 and BlindEnvSession, verifying passive benchmark hardness <= 0.55 and quantifying Capability C active gain); 2. c13_ainewton_theory_base_control (AI-Newton-style monotonic fixed degree-4 Chebyshev Theory Base + unclustered split-FDR without adaptive Fourier base, prev_a-permutation, or counterexample memory); 3. Fast finalized-only all_pairs_ungated_control (negative control validating FDR > 0.50 and FSR > 0.10); 4. Post-hoc checkpoint causal controls (no_plan_use_theories, remove_discovered_theories, shuffle_discovered_theories) on c13_edison_falsify_revise_full for both SuiteA-Hard-v2 and Suite B; 5. Frozen SHA-256 & zero-forward-dependency perturbation audits on v09_sparse_backbone_ref and fixed_orthogonal_basis.","data_split":"5 fresh cryptographically random disjoint blind dev_seeds (>= 10^12, pre-filtered only in harness for min_eligible_plans >= 1, strictly disjoint from FROZEN_V101_CONFIRMATION_SEEDS and all Cycle 5-12 dev seeds). Inside each segment (>=6 episodes), episodes are strictly split 50/50 by index parity into D_select (candidate grid search & counterexample-subset discovery) and D_confirm (single-pass clustered Student-t + prev_a-permutation + BH-FDR confirmation). Suite B held-out k=1..5 rollout evaluation uses episode_seed_offset=500000; SuiteA-Hard-v2 OOD counterfactuals evaluate on [-1.5, 1.5]^6.","external_knowledge_transfer":false,"falsifier":"Cycle 13 is strictly FALSIFIED if ANY of the following clauses fail across the 5 fresh disjoint blind dev_seeds (>= 10^12, min_eligible_plans=1): (Clause 1: Contract & Negative Control Validity) all_pairs_ungated_control fails Suite A-v2 FDR > 0.50 or Suite B FSR > 0.10, any frozen SHA-256 or v09 zero-dependency audit fails, any falsified hypothesis leaks into ApprovedTheoryBase/checkpoints, or checkpoint round-trip fails; (Clause 2: Statistical FDR/FSR & Adaptive Base/Contrastive Gain) c13_edison_falsify_revise_full fails Suite A-v2 FDR < 0.05 OR fails Suite B FSR < 0.05, OR fails to reduce FDR/FSR by >= 0.40 relative to c13_ainewton_theory_base_control; (Clause 3: Counterexample Revision & SuiteA-Hard-v2 Capability C + Formal) on repaired SuiteA-Hard-v2, c13_passive_inquiry_control exceeds 0.55 confounded_discrimination_acc (benchmark validity check), OR c13_edison_falsify_revise_full fails confounded_discrimination_acc >= 0.80, active_vs_passive_discrimination_gain >= +0.25, law_family_recall >= 0.80, planning_success_rate >= 0.75 (strictly outperforming no_plan/remove/shuffle controls), OR fails formal_invariant_proof_rate >= 0.80 / formal_structural_soundness_rate == 1.00, OR fails to improve over c13_no_counterexample_revision on theory revision / discrimination / FDR; (Clause 4: Suite B Sequential Discovery & Planning) c13_edison_falsify_revise_full fails BOTH mean_recall >= 0.70 (with mean_A_recall >= 0.80) AND mean_eligible_success_rate >= 0.50, OR fails to outperform no_plan/remove/shuffle controls on Suite B; (Clause 5: Budget Compliance) total 5-arm x 5-seed single-thread CPU wall time exceeds 210.0s preregistered ceiling (target <= 180.0s).","functional_capability_tested":"D_evidence_driven_theory_revision","gradient_ownership_contract":{"forbidden_gradient_paths":["oracle_truth","v09_sparse_backbone_ref","fixed_orthogonal_basis","falsified_hypothesis_archive"],"frozen_modules":["fixed_orthogonal_basis","v09_sparse_backbone_ref"],"trainable_modules":["theory_law_parameters","hypothesis_gate_weights","adaptive_lopo_base_weights"],"update_rule":"pure_symbolic_closed_form_huber_ridge_and_counterexample_guided_statistical_revision_without_adam_rollout_calibrator","verification_method":"Independent Reviewer verifies SHA-256 invariance (max_abs_delta == 0.0) on fixed_orthogonal_basis and v09_sparse_backbone_ref across all 5 arms, runtime forward perturbation delta == 0.0 for v09_sparse_backbone_ref, forward perturbation delta > 0.0 for trainable modules, strict separation between ApprovedTheoryBase and FalsifiedCounterexampleMemory (no falsified hypothesis in forward rollout/checkpoint approved_specs), and checkpoint round-trip inference within 1e-6."},"hypothesis_id":"H-P18-C13-FALSIFICATION-COUNTEREXAMPLE-REVISION-AND-CLUSTERED-CONTRAST-V1","hypothesis_origin":"EXTERNAL_RESEARCH_AGENT","independent_core_discovery_claim":false,"initialization_regime":"COLD_START","mechanism":"(1) Adaptive Blind Base Isolation: augment the degree<=4 Chebyshev base with a generic multi-scale Fourier dictionary (sin(m*pi*x/1.5), cos(m*pi*x/1.5) for m=1..6, strictly blind without hardcoding world frequencies) fitted with ridge regularization strictly inside LOPO (prev_a != src for s >= 5) and action-shared/LOAO base for s < 5 so smooth oscillatory or sigmoidal state-action dynamics do not leak into slot tests, while exact analytical bounds |sin|<=1, |cos|<=1 preserve non-tautological full-map formal verification; (2) Clustered Contrastive Statistical Gate: in D_confirm, compute episode-clustered Student-t (aggregating per-episode score contributions, df = n_ep_c - 1) paired with B=200 within-action prev_a-label permutation for sequential slots (s >= 5) and cross-action residual contrast for s < 5, plus BH-FDR (q=0.05) and Kahn DAG acyclicity; (3) Separate FalsifiedCounterexampleMemory (Capability D): every candidate failing D_confirm, prev_a-permutation, or BH-FDR is archived with its high-residual counterexample transitions (never stored in ApprovedTheoryBase or forward predictions); future discovery cycles exclude falsified exact hypotheses, prioritize counterexample-residual slices for conditional/regime-split revision, and restrict active crucial-experiment divergence to unfalsified competing hypotheses; (4) Diversity-Preserving Crucial-Experiment Inquiry (Capability C): select actions via epsilon=0.25 uniform exploration + 0.75 * (slot-visit UCB bonus + capped crucial divergence over unfalsified candidates + counterexample-uncertainty bonus), eliminating greedy argmax collapse.","new_gradient":false,"operation":"failure_analysis_and_theory_revision","oracle_to_model":false,"output_contract":"","prior_knowledge_inventory":{"evaluator_only_hidden_truth":"BlindEnvSession BlindWorldSpec, suite(seed) planning tasks, and SuiteA-Hard-v2 true world configurations, decoupling action chains, and ground-truth DAGs/thresholds/slopes strictly encapsulated inside post-hoc evaluators.","external_agent_intervention_scope":"EXTERNAL_RESEARCH_AGENT authored H-P18-C13-FALSIFICATION-COUNTEREXAMPLE-REVISION-AND-CLUSTERED-CONTRAST-V1, the repaired SuiteA-Hard-v2 benchmark, the 5-arm AI-Edison vs AI-Newton ablation design, the gradient ownership contract, and the preregistered falsifier thresholds.","human_provided_structures_grammars_objectives":"Frozen degree<=4 Chebyshev+cross-term FixedOrthogonalBasisV2, adaptive blind LOPO/LOAO multi-scale Fourier residual base (with exact analytical trigonometric interval/Lipschitz bounds, zero world-specific frequencies hardcoded), T0-T4 law templates, episode-clustered Student-t and within-action prev_a-contrastive permutation BH-FDR (q=0.05), separate FalsifiedCounterexampleMemory revision rules, UCB+epsilon-diverse active inquiry, and full-map formal verification rules.","initial_parameters_and_pretraining":"COLD_START per seed from episode 0 with zero pretrained or externally initialized forward parameters; v09_sparse_backbone_ref is loaded strictly for frozen zero-forward-dependency audit verification (max_abs_delta=0.0, runtime perturbation delta=0.0).","prespecified_hypotheses_and_search_space":"Finite candidate search grid over state dimensions, action/sequential slots, law families (T0_linear, T1_low_order_basis, T2_bilinear, T3_threshold, T4_invariant), and split thresholds searched solely on D_select (plus counterexample-conditioned subsets during revision).","prior_experience_and_accumulated_knowledge":"NONE across seeds or prior cycles; episodic memory, ApprovedTheoryBase, and FalsifiedCounterexampleMemory start empty at episode 0 for every seed.","protomind_core_generated_artifacts":"Runtime-inferred changepoints, adaptive LOPO base weights, approved T0-T4 slot specs in ApprovedTheoryBase, separately archived falsified hypotheses and high-residual counterexample sets in FalsifiedCounterexampleMemory, regime posteriors, full-map formal proof certificates, and ckpt_seed_*.pt checkpoints generated solely from blind (x_t, a_t, x_{t+1}) streams."},"question":"Can replacing Cycle 12's unclustered step-level Student-t / sign-flip permutation, fixed degree-4 Chebyshev base (which leaks oscillatory and sharp sigmoidal base dynamics), greedy argmax(div) active inquiry, and stateless re-testing with (1) an AI-Edison Falsification-First + Counterexample Revision architecture (separate FalsifiedCounterexampleMemory never promoted to true knowledge, blocking re-proposal of falsified candidates and driving counterexample-residual revision), (2) an adaptive LOPO/LOAO multi-scale Fourier+Chebyshev base with episode-clustered Student-t and within-action prev_a-contrastive permutation BH-FDR, and (3) UCB+epsilon-diverse unfalsified crucial-experiment inquiry without gradient rollout calibration, simultaneously drive Suite A-v2 FDR < 0.05 and Suite B FSR < 0.05, recover Suite B discovery and planning (mean_recall >= 0.70, mean_A_recall >= 0.80, mean_eligible_success_rate >= 0.50), outperform both an AI-Newton fixed-basis Theory Base control and a no-counterexample-memory ablation, and achieve >= +0.25 active discrimination gain over <= 0.55 passive exploration on repaired SuiteA-Hard-v2 with 1.00 full-map formal soundness within <= 180s (210s preregistered ceiling) single-thread CPU?","research_domain":"theory_formation_prediction_and_falsification","training":true,"verification_domain":"HYBRID"}
Contracts={"cpu_contract":"Write a standalone reproducible Python script (NumPy/PyTorch allowed, zero oracle leakage to learner/detector/planner, and zero external-agent theory injection into independent Core discovery). sys.argv[1]=INPUT.json, sys.argv[2]=expected_input_sha256, sys.argv[3]=artifacts_dir. Read raw bytes of sys.argv[1], verify sha256 == sys.argv[2]. Use ONLY dev_seeds from INPUT.json (never frozen confirmation seeds). Save raw per-seed/per-ablation results and model checkpoints inside artifacts_dir. Verify every frozen_modules and trainable_modules entry from proposal['gradient_ownership_contract'] by recording pre_sha256, post_sha256, max_abs_delta, and updated bool. Audit all 8 information-flow channels (data, prompts, teacher_signals, rewards, model_initialization, memory, training_loss, evaluation_path), empirical vs formal separation (empirical_vs_formal_audit), and provenance separation (discovery_provenance_audit). Print final single-line JSON to stdout: {input_sha256:<actual>, metrics:{...}, ablations:{...}, gradient_ownership_audit:{contract_satisfied:bool, modules:{name:{role,pre_sha256,post_sha256,max_abs_delta,updated}}}, information_flow_audit:{data:{clean:bool,details:str}, prompts:..., teacher_signals:..., rewards:..., model_initialization:..., memory:..., training_loss:..., evaluation_path:...}, empirical_vs_formal_audit:{verification_domain:str, formal_verified_by_axioms:bool, empirical_verified_by_independent_observation:bool, environment_causal_experiment_performed:bool, internal_model_causal_intervention_performed:bool}, discovery_provenance_audit:{human_specified_prior:..., external_research_agent:..., protomind_core_generated:..., evaluator_only:..., independent_core_discovery_eligible:bool}, checkpoint_manifest:{name:sha256}, raw_artifacts:{name:path}}.","input_schema":"{cycle_id, hypothesis_id, operation, baseline_root, baseline_commit, dev_seeds:list[int], excluded_confirmation_seeds:list[int], gradient_ownership_contract:dict, artifacts_dir:str, memory_summary:dict}","operation":"failure_analysis_and_theory_revision","port_id":"p18_falsification_counterexample_revision_v1","research_mode":true,"unit_checkpointing":"Independent Reviewer shares the same progress-monitored, resumable execution runner (no fixed 300s kill on advancing work); use UnitCheckpointStore & report_research_progress in pm_autonomous.research_runner for resumable arm x seed verification."}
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
from pm_autonomous.research_runner import (
    UnitCheckpointStore,
    report_research_progress,
)
from track_b_origin.persistence import load_checkpoint
from track_b_origin.representation import advance, initial
from track_b_origin.world_model import WorldModel


ARMS: Tuple[str, ...] = (
    "c13_edison_falsify_revise_full",
    "c13_no_counterexample_revision",
    "c13_ainewton_theory_base_control",
    "c13_passive_inquiry_control",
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
FOURIER_DIM: int = 6 * FOURIER_HARMONICS * 2  # 72 (per axis: m=1..6 sin, cos)

REG_CHEB: np.ndarray = np.array(
    [0.005] + [0.025] * 6 + [0.35] * 6 + [1.5] * 6 + [4.0] * 6 + [0.65] * 15 + [1.8] * 30,
    dtype=np.float64,
)
REG_LOPO: np.ndarray = np.array(
    [0.005] + [0.03] * 6 + [0.45] * 6 + [2.0] * 6 + [5.0] * 6 + [1.2] * 15 + [3.0] * 30,
    dtype=np.float64,
)

# Strictly blind multi-scale harmonic regularization (prefer linear t1 for m=1, fit m=2..6 cleanly)
_REG_FOURIER_ONE_AXIS: np.ndarray = np.array(
    [1.2, 1.2] + [0.35, 0.35] * (FOURIER_HARMONICS - 1),
    dtype=np.float64,
)
REG_FOURIER: np.ndarray = np.tile(_REG_FOURIER_ONE_AXIS, 6)
REG_FOURIER_LOPO: np.ndarray = REG_FOURIER * 1.35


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


class AdaptiveFourierBaseV3(nn.Module):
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


class TheoryLawParametersV3(nn.Module):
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


class ColdStartTheoryNetV3(nn.Module):
    """Unified P18 COLD_START Cycle 13 neural-symbolic dynamics module (no Adam rollout calibrator)."""

    def __init__(self, v09_backbone_ref: nn.Module) -> None:
        super().__init__()
        self.fixed_orthogonal_basis = FixedOrthogonalBasisV2()
        for p in self.fixed_orthogonal_basis.parameters():
            p.requires_grad_(False)
        self.v09_sparse_backbone_ref = v09_backbone_ref
        for p in self.v09_sparse_backbone_ref.parameters():
            p.requires_grad_(False)
        self.adaptive_lopo_base_weights = AdaptiveFourierBaseV3()
        self.theory_law_parameters = TheoryLawParametersV3()
        self.hypothesis_gate_weights = HypothesisGateWeightsV2()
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
                        for r, wr in zip(active_r, rp_sub):
                            slot_out = self._eval_sparse_slots_regime_only(x_in, prev_act, act_c, r)
                            if slot_out is not None:
                                pred = pred + wr * slot_out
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
    sel_cols: List[int] = []
    eye12 = 0.55 * np.eye(12, dtype=np.float64)
    for k in range(6):
        c0 = k * 12
        fk = phi_f[:, c0:c0 + 12]
        w_fk = np.linalg.solve(fk.T @ fk + eye12, fk.T @ res_c)
        res_after = res_c - fk @ w_fk
        mse0 = np.mean(res_c * res_c, axis=0)
        mse1 = np.mean(res_after * res_after, axis=0)
        gain_d = np.where(mse0 > 0.0025, (mse0 - mse1) / np.maximum(mse0, 1e-8), 0.0)
        if float(np.max(gain_d)) < 0.22:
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
    use_fourier: bool,
    iters: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    if not use_fourier or len(y_sub) < 18:
        w_c = _fit_huber_ridge(phi_c, y_sub, reg_cheb, iters=iters)
        return w_c, np.zeros((FOURIER_DIM, 6), dtype=np.float64)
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
    return (fam, d, int(cand["k"]), int(round(float(cand["s_dir"]))), round(float(cand["th"]), 1))


class FalsifiedCounterexampleMemory:
    """Capability D archive: stores falsified hypotheses + high-residual counterexamples strictly outside ApprovedTheoryBase."""

    def __init__(self) -> None:
        self.falsified_sigs: Dict[Tuple[int, int, int], set[Tuple[Any, ...]]] = defaultdict(set)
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
    ) -> None:
        sig = _hypothesis_signature(cand)
        bucket = (int(seg_key), int(slot), int(d))
        self.falsified_sigs[bucket].add(sig)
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
                if len(existing) > 48:
                    existing.sort(key=lambda item: -item["err"])
                    del existing[48:]
        self.records.append({
            "seg_key": int(seg_key),
            "slot": int(slot),
            "d": int(d),
            "signature": [str(x) for x in sig],
            "reason": str(reason),
        })

    def is_falsified(self, seg_key: int, slot: int, cand: Dict[str, Any]) -> bool:
        bucket = (int(seg_key), int(slot), int(cand["d"]))
        return _hypothesis_signature(cand) in self.falsified_sigs.get(bucket, set())

    def slot_uncertainty_bonus(self, seg_key: int, slot: int) -> float:
        bonus = 0.0
        for (sk, s, _d), ce_list in self.counterexamples.items():
            if sk == int(seg_key) and s == int(slot) and ce_list:
                bonus = max(bonus, min(0.30, 0.05 * len(ce_list)))
        return bonus

    def counterexample_eps_for_slot_dim(self, seg_key: int, slot: int, d: int) -> set[int]:
        bucket = (int(seg_key), int(slot), int(d))
        return {int(item["ep"]) for item in self.counterexamples.get(bucket, [])}

    def all_archived_signatures(self) -> set[Tuple[int, int, Tuple[Any, ...]]]:
        out: set[Tuple[int, int, Tuple[Any, ...]]] = set()
        for (_sk, s, _d), sigs in self.falsified_sigs.items():
            for sig in sigs:
                out.add((s, _d, sig))
        return out


def _fit_hinge_1d(
    xk: np.ndarray,
    yd: np.ndarray,
    s_dir: float,
    th0: float,
    include_bias: bool,
    sample_w: Optional[np.ndarray] = None,
) -> Tuple[float, float, float]:
    u = s_dir * xk
    th_g = np.linspace(th0 - 0.05, th0 + 0.05, 11)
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
        else np.maximum(0.0018, 2.0 * (noise_sd6.astype(np.float64) ** 2))
    )
    active_dims = [d for d in dim_pool if null_mses[d] >= min_null_thr[d]]
    if not active_dims:
        return {"by_dim": {}, "tested_dims": 0, "best_live": []}
    bic_nulls = n * np.log(np.maximum(null_mses, 1e-8)) + k_null * math.log(max(n, 2))

    r_w = r_f * wt[:, None]
    sum_r = np.sum(r_w, axis=0)
    sum_r2 = np.sum(wt[:, None] * r_f * r_f, axis=0)
    r2_f = r_f * r_f
    min_na = 2
    min_ni = 2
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
                    mask_d &= (abs_c >= 0.12) & (abs_c <= 6.5) & (inact_rms[:, d] <= rms_thr[d])
                if not mask_d.any():
                    continue
                if falsified_sigs_by_d and d in falsified_sigs_by_d:
                    blk_d = falsified_sigs_by_d[d]
                    for m_i in range(len(th_v)):
                        if mask_d[m_i]:
                            sig_m = ("T3_threshold", d, k, int(round(s_dir)), round(float(th_v[m_i]), 1))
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
        if not _is_blocked(cand):
            all_cands.append(cand)

    best_t0_by_d: Dict[int, Dict[str, Any]] = {}
    best_t1_by_d: Dict[int, Dict[str, Any]] = {}
    u_scale = x_f / BASIS_SCALE
    t2_mat = 2.0 * u_scale * u_scale - 1.0
    sqrt_wt = np.sqrt(wt)
    for k in range(6):
        des0 = np.column_stack((np.ones(n), x_f[:, k])) if include_bias else x_f[:, k:k + 1]
        coef0 = np.linalg.lstsq(des0 * sqrt_wt[:, None], r_f * sqrt_wt[:, None], rcond=None)[0]
        pred0 = des0 @ coef0
        mses0 = np.sum(wt[:, None] * ((r_f - pred0) ** 2), axis=0) / max(w_sum, 1e-8)
        slopes0 = coef0[1] if include_bias else coef0[0]
        b0s0 = coef0[0] if include_bias else np.zeros(6, dtype=np.float64)
        k_df0 = 3.0 if include_bias else 2.0

        des1 = np.column_stack((np.ones(n), u_scale[:, k], t2_mat[:, k]))
        des1_w = des1 * wt[:, None]
        coef1 = np.linalg.solve(des1_w.T @ des1 + 1e-3 * np.eye(3), des1_w.T @ r_f)
        pred1 = des1 @ coef1
        mses1 = np.sum(wt[:, None] * ((r_f - pred1) ** 2), axis=0) / max(w_sum, 1e-8)
        k_df1 = 6.0

        for d in active_dims:
            if not allow_self_k and k == d:
                continue
            sl = float(slopes0[d])
            if ungated or abs(sl) >= 0.10:
                m0 = float(mses0[d])
                cand_t0 = {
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
                if not _is_blocked(cand_t0) and (d not in best_t0_by_d or m0 < best_t0_by_d[d]["mse"]):
                    best_t0_by_d[d] = cand_t0
            m1 = float(mses1[d])
            if ungated or (abs(float(coef1[2, d])) >= 0.18 and (abs(float(coef1[1, d])) + abs(float(coef1[2, d]))) >= 0.25):
                cand_t1 = {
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
    for p_idx, (pi, pj) in enumerate(BILINEAR_PAIRS):
        if den_b[p_idx] < 1e-4:
            continue
        pred_p = b0_mat[p_idx][None, :] + bilin[:, p_idx : p_idx + 1] * c_mat[p_idx][None, :]
        mses_p = np.sum(wt[:, None] * ((r_f - pred_p) ** 2), axis=0) / max(w_sum, 1e-8)
        for d in active_dims:
            if not allow_self_k and (d == pi or d == pj):
                continue
            cb = float(c_mat[p_idx, d])
            if not ungated and abs(cb) < 0.12:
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
    use_clustered_contrastive: bool,
    seed: int,
    slot: int,
    rng_B: int = 200,
    pa_c: Optional[np.ndarray] = None,
    pa_other: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """D_confirm evaluation: episode-clustered Student-t + within-action prev_a / cross-action contrastive permutation."""
    n_c = len(r_c)
    p = 2 if include_bias else 1
    if n_c <= p + 2:
        return {"passes_local": False, "p_t": 1.0, "p_perm": 1.0, "r2_confirm": 0.0, "t_obs": 0.0, "reason": "too_few_rows"}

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
        return {"passes_local": False, "p_t": 1.0, "p_perm": 1.0, "r2_confirm": float(r2_confirm), "t_obs": 0.0, "reason": "zero_signal"}

    alpha_hat = float(np.dot(r_cc, f_cc) / ff)

    if not use_clustered_contrastive:
        # AI-Newton / Cycle 12 unclustered step-level Student-t + block sign-flip permutation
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
        r_perm = s_blk[:, blk_ids] * r_cc[None, :]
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
            "reason": "ok" if passes_local else "failed_d_confirm",
        }

    # Episode-clustered Student-t (df = n_ep_c - 1) using cluster-robust sandwich SE on fitted residuals
    uniq_ep = np.unique(ep_c)
    n_ep_c = len(uniq_ep)
    if n_ep_c < 3:
        return {"passes_local": False, "p_t": 1.0, "p_perm": 1.0, "r2_confirm": float(r2_confirm), "t_obs": 0.0, "reason": "too_few_episodes"}

    resid_fit = r_cc - alpha_hat * f_cc
    ep_scores = np.array([float(np.sum(f_cc[ep_c == e] * resid_fit[ep_c == e])) for e in uniq_ep], dtype=np.float64)
    df_ep = n_ep_c - 1
    var_cluster = (float(n_ep_c) / float(df_ep)) * float(np.sum(ep_scores * ep_scores)) / (ff * ff)
    s2_ols = max(float(np.dot(resid_fit, resid_fit)) / float(max(1, n_c - p)), 1e-12)
    var_ols = s2_ols / ff
    se_ep = math.sqrt(max(var_cluster, var_ols, 1e-16))
    t_obs = alpha_hat / se_ep
    p_t = student_t_sf(t_obs, df_ep)

    # Contrastive permutation: within-action prev_a permutation for s >= 5; cross-action contrast for s < 5
    rng_perm = np.random.default_rng(int(seed) + 9001 * (slot + 1) + 131 * (int(winner["d"]) + 1))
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
        n_other = len(r_oth_cc)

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

        # Reject LOPO/LOAO bleed-through: if any other single group (prev_a for s>=5, action for s<5) has comparable/larger R^2 & |alpha|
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
                        if r2_p >= 0.45 and abs(alpha_p) >= 1.25 * abs(alpha_hat):
                            contrast_ok = False
                            break

        # For action slots (s < 5): reject sequential laws masquerading as action-wide laws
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
        # Fallback episode-block sign-flip if too few other rows exist
        ep_map = {int(e): i for i, e in enumerate(uniq_ep)}
        blk_ids = np.array([ep_map[int(e)] for e in ep_c], dtype=np.int64)
        s_blk = rng_perm.choice([-1.0, 1.0], size=(rng_B, n_ep_c))
        r_perm = s_blk[:, blk_ids] * r_cc[None, :]
        if include_bias:
            r_perm = r_perm - np.mean(r_perm, axis=1, keepdims=True)
        alpha_perm = (r_perm @ f_cc) / ff
        p_perm = (1.0 + float(np.sum(alpha_perm >= alpha_hat))) / float(rng_B + 1)
        contrast_ok = True

    # Guard against isolated severe counterexamples pulling down worst-tail fit
    resid_pred = r_vec - pred_sel
    ce_outliers = float(np.mean(np.abs(resid_pred) > max(0.30, 6.0 * noise_sd_d)))
    ce_fail = (n_c >= 10) and (ce_outliers > 0.20) and (r2_confirm < 0.75)
    min_var = max(0.0012, 2.0 * (noise_sd_d ** 2))
    if slot < 5 and winner["family"] == "T1_low_order_basis":
        c1_m = abs(float(winner.get("c1", 0.0)))
        c2_m = abs(float(winner.get("c2", 0.0)))
        if c2_m < 0.30 or (c1_m + c2_m) < 0.55:
            min_var = max(min_var, 0.080)
    min_r2_req = 0.85 if (slot < 5 and winner["family"] == "T1_low_order_basis") else 0.42
    passes_local = (
        alpha_hat >= 0.35
        and contrast_ok
        and r2_confirm >= min_r2_req
        and var_gain >= min_var
        and p_t <= 0.04
        and p_perm <= 0.03
        and not ce_fail
    )
    reason = "ok"
    if not passes_local:
        if not contrast_ok or p_perm > 0.03:
            reason = "failed_contrastive_perm"
        elif ce_fail:
            reason = "failed_counterexample_consistency"
        else:
            reason = "failed_d_confirm"
    return {
        "passes_local": bool(passes_local),
        "p_t": float(p_t),
        "p_perm": float(p_perm),
        "p_eff": float(max(p_t, p_perm)),
        "r2_confirm": float(r2_confirm),
        "alpha_hat": float(alpha_hat),
        "t_obs": float(t_obs),
        "df": int(df_ep),
        "reason": reason,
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
                    ranges.append((run_start, last_hit + 1))
                    in_run = False
    if in_run:
        ranges.append((run_start, last_hit + 1))
    return ranges


def _eps_in_ranges(ep_list: Sequence[int], ranges: Sequence[Tuple[int, int]]) -> set[int]:
    out: set[int] = set()
    for e in ep_list:
        for lo, hi in ranges:
            if lo <= e <= hi:
                out.add(int(e))
                break
    return out


class _SuiteAHardV2WorldConfig:
    """Evaluator-only configuration for repaired SuiteA-Hard-v2 (never exposed to learner)."""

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
        self.r1_bg_offsets = rng.uniform(-0.22, 0.22, size=(5, 6))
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
                "th": float(rng.uniform(-0.005, 0.005)),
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
                "th": float(rng.uniform(-0.005, 0.005)),
            },
        ]

        r2_axes = rng.permutation(6)
        r2_acts = rng.permutation(5)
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
            "c2_t1": float(rng.choice([-1.0, 1.0]) * rng.uniform(0.55, 0.80)),
            "bg_k1": int(r2_axes[0]),
            "bg_k2": int(r2_axes[2]),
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
            "bg_k": int(r3_axes[3]),
        }


class SuiteAHardV2Environment:
    """Oracle-free repaired SuiteA-Hard-v2 benchmark (4 regimes x 24 episodes x 10 steps = 96 episodes)."""

    def __init__(self, seed: int) -> None:
        self._cfg = _SuiteAHardV2WorldConfig(seed)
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
            raise StopIteration("SuiteA-Hard-v2 episodes exhausted")
        reg = self._regime_of_ep(self._ep_cursor)
        self._state = self._ep_rng.uniform(-0.85, 0.85, size=6)
        if reg == 1:
            for p in self._cfg.r1_probes:
                xi = float(self._ep_rng.uniform(-0.85, 0.85))
                self._state[p["i"]] = xi
                sig = 0.5 * (1.0 + math.tanh(60.0 * (p["s_dir"] * xi - p["th"])))
                self._state[p["j"]] = 0.90 * sig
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
            nxt = 0.62 * x + self._cfg.r1_bg_offsets[act]
            j_set = {p["j"] for p in self._cfg.r1_probes}
            i0 = self._cfg.r1_probes[0]["i"]
            i1 = self._cfg.r1_probes[1]["i"]
            for ax in range(6):
                if ax not in j_set:
                    src_osc = i0 if ax % 2 == 0 else i1
                    nxt[ax] += 0.24 * math.sin(6.5 * x[src_osc]) + 0.14 * math.cos(5.0 * x[i0])
            for idx_p, p in enumerate(self._cfg.r1_probes):
                i, j, d = p["i"], p["j"], p["d"]
                is_dec = bool(decoupled_flags[idx_p]) if decoupled_flags is not None else False
                if act == p["a_unlock"]:
                    nxt[i] = 0.35 * x[i] + 0.60 * p["s_dir"]
                    sig = 0.5 * (1.0 + math.tanh(60.0 * (p["s_dir"] * x[i] - p["th"])))
                    nxt[j] = 0.90 * sig
                elif prev_act == p["a_unlock"] and act == p["a_perturb"] and (p["s_dir"] * x[i] > 0.10):
                    nxt[i] = 0.55 * x[i] + 0.38 * p["s_dir"]
                    nxt[j] = -0.60 * abs(x[j]) - 0.55
                elif is_dec and act == p["a_probe"]:
                    nxt[j] = 0.70 * x[j]
                    if p["family"] == "T2_bilinear":
                        nxt[d] += p["c"] * x[i] * x[j]
                    else:
                        nxt[d] += p["c"] * (0.90 * p["s_dir"]) * max(p["s_dir"] * x[i] - p["th"], 0.0)
                else:
                    sig = 0.5 * (1.0 + math.tanh(60.0 * (p["s_dir"] * x[i] - p["th"])))
                    nxt[j] = 0.90 * sig
                    if act == p["a_probe"]:
                        if p["family"] == "T2_bilinear":
                            nxt[d] += p["c"] * x[i] * x[j]
                        else:
                            nxt[d] += p["c"] * (0.90 * p["s_dir"]) * max(p["s_dir"] * x[i] - p["th"], 0.0)
            return np.clip(nxt, -1.5, 1.5)
        if reg == 2:
            l2 = self._cfg.r2_laws
            nxt = 0.65 * x + self._cfg.r2_bg_offsets[act]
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
                nxt[l2["d_t1"]] += l2["c1_t1"] * uk + l2["c2_t1"] * (2.0 * uk * uk - 1.0)
            return np.clip(nxt, -1.5, 1.5)
        nxt = 0.68 * x
        ch = self._cfg.r3_chain
        nxt[ch["bg_k"]] += 0.22 * math.sin(6.0 * x[ch["k0"]])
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


class ColdStartTheoristV3:
    """Independent COLD_START Cycle 13 AI-Edison Theorist (Adaptive Fourier+Chebyshev, Clustered Contrastive FDR, FalsifiedCounterexampleMemory, UCB+epsilon Inquiry)."""

    def __init__(
        self,
        v09_backbone_ref: nn.Module,
        seed: int,
        *,
        active_inquiry: bool = True,
        use_adaptive_fourier: bool = True,
        use_clustered_contrastive_fdr: bool = True,
        use_counterexample_memory: bool = True,
        ungated: bool = False,
        allow_self_k_seq: bool = False,
    ) -> None:
        self.seed = int(seed)
        self.rng = np.random.default_rng(int(seed) + 424242)
        torch.manual_seed(int(seed) + 424242)
        self.active_inquiry = bool(active_inquiry)
        self.use_adaptive_fourier = bool(use_adaptive_fourier)
        self.use_clustered_contrastive_fdr = bool(use_clustered_contrastive_fdr)
        self.use_counterexample_memory = bool(use_counterexample_memory)
        self.ungated = bool(ungated)
        self.allow_self_k_seq = bool(allow_self_k_seq)

        self.net = ColdStartTheoryNetV3(v09_backbone_ref)
        self.pre_snapshots = {
            "fixed_orthogonal_basis": module_state_snapshot(self.net.fixed_orthogonal_basis),
            "v09_sparse_backbone_ref": module_state_snapshot(self.net.v09_sparse_backbone_ref),
            "hypothesis_gate_weights": module_state_snapshot(self.net.hypothesis_gate_weights),
            "theory_law_parameters": module_state_snapshot(self.net.theory_law_parameters),
            "adaptive_lopo_base_weights": module_state_snapshot(self.net.adaptive_lopo_base_weights),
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
        self.falsified_memory = FalsifiedCounterexampleMemory()

        self.base_weights_np = np.zeros((5, BASIS_DIM, 6), dtype=np.float64)
        self.fourier_weights_np = np.zeros((5, FOURIER_DIM, 6), dtype=np.float64)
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

    def _recent_counts(self, window: int = 24) -> np.ndarray:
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
            if self.use_counterexample_memory:
                live = [h for h in live if not self.falsified_memory.is_falsified(self.cur_seg_start, key, h)]
            if len(live) < 2 or live[0].get("r2", 0.0) < 0.35:
                continue
            if live[0]["posterior"] * live[1]["posterior"] < 0.02:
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
        out = np.zeros(len(a_vec), dtype=np.float64)
        for idx in range(len(a_vec)):
            a = int(a_vec[idx])
            pa = int(pa_vec[idx])
            b = self.falsified_memory.slot_uncertainty_bonus(self.cur_seg_start, a)
            if pa >= 0:
                b += self.falsified_memory.slot_uncertainty_bonus(self.cur_seg_start, 5 + 5 * pa + a)
            out[idx] = min(0.35, b)
        return out

    def _predict_all_5_actions_from_state(self, x1_row: np.ndarray, prev_a: int) -> np.ndarray:
        phi = _cheb_features_np(x1_row[None, :])[0]
        out = np.einsum("f,afd->ad", phi, self.base_weights_np)
        if self.use_adaptive_fourier:
            phi_f = _fourier_features_np(x1_row[None, :])[0]
            out = out + np.einsum("f,afd->ad", phi_f, self.fourier_weights_np)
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
        if self.use_adaptive_fourier:
            phi1_f = _fourier_features_np(x1_mat)
            out = out + np.einsum("bf,bfd->bd", phi1_f[a0_2], self.fourier_weights_np[a1_2])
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
        """Diversity-preserving UCB + epsilon=0.25 crucial-experiment inquiry over unfalsified hypotheses."""
        if not self.active_inquiry:
            return int(self.rng.integers(5))

        rc = self._recent_counts(24)
        prev_a0 = int(np.argmax(history[18:23])) if np.sum(history[18:23]) > 0 else -1

        # Epsilon = 0.25 uniform exploration (eliminates greedy argmax collapse)
        if self.rng.random() < 0.25:
            return int(self.rng.integers(5))

        if (len(self.episodes) - self.cur_seg_start) < 4 or not self.regime_models:
            if step_t == 0 or prev_a0 < 0:
                return int(self.rng.integers(5))
            cands = [5 + 5 * prev_a0 + a for a in range(5)]
            tot_n = max(1.0, float(np.sum(rc[5:])))
            ucb_pen = [
                math.sqrt(math.log(tot_n + 1.0) / (float(rc[s]) + 1.0)) - (0.35 if a == prev_a0 else 0.0)
                for a, s in enumerate(cands)
            ]
            return int(np.argmax(np.array(ucb_pen) + self.rng.uniform(0.0, 0.02, size=5)))

        x0_vec = history[:6].astype(np.float64)
        x0 = x0_vec[None, :]
        div1 = self._divergence_batch(
            np.repeat(x0, 5, axis=0),
            np.arange(5, dtype=np.int64),
            np.full(5, prev_a0, dtype=np.int64),
        ) + self._uncertainty_bonus_batch(np.arange(5, dtype=np.int64), np.full(5, prev_a0, dtype=np.int64))
        x1 = self._predict_all_5_actions_from_state(x0_vec, prev_a0)

        a0_2 = np.repeat(np.arange(5, dtype=np.int64), 5)
        a1_2 = np.tile(np.arange(5, dtype=np.int64), 5)
        div2 = (
            self._divergence_batch(np.repeat(x1, 5, axis=0), a1_2, a0_2)
            + self._uncertainty_bonus_batch(a1_2, a0_2)
        ).reshape(5, 5)

        x2 = self._predict_25_step2(x1)
        a2_3 = np.tile(np.arange(5, dtype=np.int64), 25)
        pa2_3 = np.repeat(a1_2, 5)
        div3 = (
            self._divergence_batch(np.repeat(x2, 5, axis=0), a2_3, pa2_3)
            + self._uncertainty_bonus_batch(a2_3, pa2_3)
        ).reshape(5, 5, 5)

        val2 = div2 + 0.90 * np.max(div3, axis=2)
        crucial_val = div1 + 0.90 * np.max(val2, axis=1)

        # Slot-visit UCB bonus
        tot_n = max(1.0, float(np.sum(rc[5:] if prev_a0 >= 0 else rc[:5])))
        ucb_bonus = np.zeros(5, dtype=np.float64)
        for a0 in range(5):
            s0 = (5 + 5 * prev_a0 + a0) if prev_a0 >= 0 else a0
            cov_boost = 0.65 * max(0.0, 6.0 - float(rc[s0])) / 6.0
            ucb_bonus[a0] = 0.65 * math.sqrt(math.log(tot_n + 2.0) / (float(rc[s0]) + 1.0)) + cov_boost
            if prev_a0 >= 0 and a0 == prev_a0:
                ucb_bonus[a0] *= 0.45

        crucial_capped = 0.85 * np.tanh(crucial_val / 0.55)
        total_score = crucial_capped + ucb_bonus + self.rng.uniform(0.0, 0.015, size=5)
        return int(np.argmax(total_score))

    def _fit_action_loao_baseline(
        self,
        phi_c: np.ndarray,
        phi_f: np.ndarray,
        y_seg: np.ndarray,
        a_seg: np.ndarray,
        excluded_seq_mask: np.ndarray,
        act_target: int,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        m_other = (a_seg != act_target) & (~excluded_seq_mask)
        if int(m_other.sum()) < 15:
            return None
        phi_co = phi_c[m_other]
        phi_fo = phi_f[m_other]
        yo = y_seg[m_other]
        ao = a_seg[m_other]
        w_co, w_fo = _fit_adaptive_cheb_fourier_ridge(
            phi_co, phi_fo, yo, ao, REG_CHEB * 1.5, REG_FOURIER * 1.5,
            use_fourier=self.use_adaptive_fourier, iters=2,
        )
        res_o = yo - (phi_co @ w_co + phi_fo @ w_fo)
        yo_clean = yo.copy()
        for a in range(5):
            if a == act_target:
                continue
            ma = ao == a
            if ma.any():
                yo_clean[ma] -= np.median(res_o[ma], axis=0)
        w_cc, w_fc = _fit_adaptive_cheb_fourier_ridge(
            phi_co, phi_fo, yo_clean, ao, REG_CHEB * 1.5, REG_FOURIER * 1.5,
            use_fourier=self.use_adaptive_fourier, iters=2,
        )
        w_cc[0, :] = 0.0
        return w_cc, w_fc

    def _fit_segment_theories(self, ep_indices: Sequence[int], *, allow_kadane: bool = True, max_kad_dims: int = 2) -> Dict[str, Any]:
        eps = [self.episodes[i] for i in ep_indices]
        seg_key = int(min(ep_indices))
        x_seg = np.concatenate([e["x"] for e in eps], axis=0).astype(np.float64)
        y_seg = np.concatenate([e["y"] for e in eps], axis=0).astype(np.float64)
        a_seg = np.concatenate([e["a"] for e in eps], axis=0)
        pa_seg = np.concatenate([e["prev_a"] for e in eps], axis=0)
        ep_seg = np.concatenate([np.full(len(e["a"]), int(e["ep_idx"][0]), dtype=np.int64) for e in eps])

        inv_cand = discover_linear_invariant_svd(x_seg, y_seg)
        phi_c_seg = _cheb_features_np(x_seg)
        phi_f_seg = _fourier_features_np(x_seg) if self.use_adaptive_fourier else np.zeros((len(x_seg), FOURIER_DIM), dtype=np.float64)

        sorted_eps = sorted(int(e) for e in ep_indices)
        if not self.ungated and len(sorted_eps) >= 6:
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
                    phi_c_sel[ma], phi_f_sel[ma], y_sel[ma], pa_sel[ma],
                    REG_CHEB, REG_FOURIER, use_fourier=self.use_adaptive_fourier, iters=2,
                )
            elif int(ma.sum()) >= 2:
                base_w_sel[a] = _fit_huber_ridge(phi_c_sel[ma], y_sel[ma], REG_CHEB * 8.0, iters=1)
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

        def _blocked_for_slot(slot_id: int) -> Optional[Dict[int, set[Tuple[Any, ...]]]]:
            if not self.use_counterexample_memory:
                return None
            out_b: Dict[int, set[Tuple[Any, ...]]] = {}
            for d_i in range(6):
                sigs = self.falsified_memory.falsified_sigs.get((seg_key, slot_id, d_i))
                if sigs:
                    out_b[d_i] = sigs
            return out_b if out_b else None

        def _ce_weights_for_slot(slot_id: int, x_sub: np.ndarray, ep_sub: np.ndarray, d_map_ce: Optional[Dict[int, set[int]]] = None) -> Optional[np.ndarray]:
            if not self.use_counterexample_memory:
                return None
            ce_eps: set[int] = set()
            for d_i in range(6):
                ce_eps |= self.falsified_memory.counterexample_eps_for_slot_dim(seg_key, slot_id, d_i)
            if not ce_eps:
                return None
            wt_arr = np.ones(len(x_sub), dtype=np.float64)
            is_ce = np.isin(ep_sub, list(ce_eps))
            if is_ce.any():
                wt_arr[is_ce] = 3.5
                return wt_arr
            return None

        surviving_records: List[Dict[str, Any]] = []
        live_map: Dict[int, List[Dict[str, Any]]] = {}
        tested_slot_dims = 0
        tested_slots = 0

        excl_seq_sel = np.zeros(len(x_sel), dtype=bool)
        action_winners_sel: Dict[Tuple[int, int], Dict[str, Any]] = {}
        loao_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        if inv_cand is None:
            for a in range(5):
                ma_s = a_sel == a
                ma_c = a_conf == a
                if int(ma_s.sum()) < (5 if self.ungated else 8) or int(ma_c.sum()) < 4:
                    continue
                tested_slots += 1
                loao_fit = self._fit_action_loao_baseline(phi_c_sel, phi_f_sel, y_sel, a_sel, excl_seq_sel, a)
                if loao_fit is None:
                    continue
                w_loao_c, w_loao_f = loao_fit
                loao_cache[a] = (w_loao_c, w_loao_f)
                rs_sel = y_sel[ma_s] - (phi_c_sel[ma_s] @ w_loao_c + phi_f_sel[ma_s] @ w_loao_f)
                rs_conf = y_conf[ma_c] - (phi_c_conf[ma_c] @ w_loao_c + phi_f_conf[ma_c] @ w_loao_f)
                rs_other_c = y_conf[~ma_c] - (phi_c_conf[~ma_c] @ w_loao_c + phi_f_conf[~ma_c] @ w_loao_f)

                blk_a = _blocked_for_slot(a)
                ce_w_a = _ce_weights_for_slot(a, x_sel[ma_s], ep_sel[ma_s])
                sr = search_slot_candidates_select(
                    x_sel[ma_s], rs_sel, ep_sel[ma_s], noise_sd6_sel,
                    ungated=self.ungated, include_bias=True, allow_self_k=False,
                    falsified_sigs_by_d=blk_a, sample_weights=ce_w_a,
                )
                tested_slot_dims += int(sr["tested_dims"])
                if sr["best_live"]:
                    live_map[a] = sr["best_live"]
                for d, d_rec in sr["by_dim"].items():
                    win = d_rec["winner"]
                    if self.ungated:
                        surviving_records.append({
                            "slot": a, "d": d, "winner": win, "live": d_rec["live"],
                            "p_t": 0.001, "p_perm": 0.001, "p_eff": 0.001, "passes_local": True,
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
                    ev = confirm_candidate_clustered_contrastive(
                        win,
                        x_conf[ma_c],
                        rs_conf[:, d],
                        ep_conf[ma_c],
                        x_conf[~ma_c],
                        rs_other_c[:, d],
                        float(noise_sd6_sel[d]),
                        include_bias=True,
                        use_clustered_contrastive=self.use_clustered_contrastive_fdr,
                        seed=self.seed,
                        slot=a,
                        pa_c=pa_conf[ma_c],
                        pa_other=a_conf[~ma_c],
                    )
                    if ev["passes_local"]:
                        surviving_records.append({
                            "slot": a, "d": d, "winner": win, "live": d_rec["live"],
                            "p_t": ev["p_t"], "p_perm": ev["p_perm"],
                            "p_eff": ev.get("p_eff", max(ev["p_t"], ev["p_perm"])),
                            "passes_local": True,
                            "delta_bic": d_rec["delta_bic_select"], "r2": ev["r2_confirm"],
                            "ep_set": set(sorted_eps), "include_bias": True,
                        })
                        action_winners_sel[(a, d)] = win
                    elif self.use_counterexample_memory and ev["reason"] not in ("too_few_rows", "too_few_episodes", "zero_signal"):
                        self.falsified_memory.archive_falsification(
                            seg_key=seg_key, slot=a, d=d, cand=win, reason=ev["reason"],
                            x_rows=x_conf[ma_c], r_rows=rs_conf[:, d], ep_rows=ep_conf[ma_c],
                            noise_sd_d=float(noise_sd6_sel[d]),
                        )
                        # Counterexample-guided immediate revision: re-search excluding newly falsified hypothesis
                        blk_rev = _blocked_for_slot(a)
                        ce_w_rev = _ce_weights_for_slot(a, x_sel[ma_s], ep_sel[ma_s])
                        sr_rev = search_slot_candidates_select(
                            x_sel[ma_s], rs_sel, ep_sel[ma_s], noise_sd6_sel,
                            ungated=False, include_bias=True, allow_self_k=False,
                            target_dims=(d,), falsified_sigs_by_d=blk_rev, sample_weights=ce_w_rev,
                        )
                        if d in sr_rev["by_dim"]:
                            win_rev = sr_rev["by_dim"][d]["winner"]
                            ev_rev = confirm_candidate_clustered_contrastive(
                                win_rev, x_conf[ma_c], rs_conf[:, d], ep_conf[ma_c],
                                x_conf[~ma_c], rs_other_c[:, d], float(noise_sd6_sel[d]),
                                include_bias=True,
                                use_clustered_contrastive=self.use_clustered_contrastive_fdr,
                                seed=self.seed, slot=a,
                                pa_c=pa_conf[ma_c],
                                pa_other=a_conf[~ma_c],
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
                                live_map[a] = sr_rev["by_dim"][d]["live"]

        approved_seq_mask_sel = np.zeros(len(x_sel), dtype=bool)
        slot_dim_done: set[Tuple[int, int]] = set()
        dirty_tgts: set[int] = set(range(5))

        for _pass in range(2):
            if not dirty_tgts:
                break
            lopo_models: Dict[Tuple[int, int], Optional[Tuple[np.ndarray, np.ndarray]]] = {}
            for tgt in sorted(dirty_tgts):
                clean_t = (a_sel == tgt) & (~approved_seq_mask_sel)
                n_ct = int(clean_t.sum())
                if n_ct >= 18:
                    if n_ct < 65:
                        c_cols = np.arange(13, dtype=np.int64)
                    else:
                        c_cols = np.concatenate((np.arange(13, dtype=np.int64), np.arange(25, 40, dtype=np.int64)))
                    phi_ct = phi_c_sel[clean_t][:, c_cols]
                    phi_ft = phi_f_sel[clean_t]
                    y_t = y_sel[clean_t]
                    pa_t = pa_sel[clean_t]
                    reg_c_sub = REG_LOPO[c_cols]
                    sel_f_cols = (
                        _select_oscillatory_fourier_axes(phi_ct, phi_ft, y_t, pa_t, reg_c_sub)
                        if self.use_adaptive_fourier
                        else np.zeros(0, dtype=np.int64)
                    )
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
                        if n_other >= 14:
                            phi_s = phi_jt[m_src]
                            phi_ws = phi_wt[m_src]
                            xtx_sub = xtx_tot - phi_ws.T @ phi_s
                            xty_sub = xty_tot - phi_ws.T @ y_t[m_src]
                            w_j = np.linalg.solve(xtx_sub, xty_sub)
                            w_c_out = np.zeros((BASIS_DIM, 6), dtype=np.float64)
                            w_c_out[c_cols] = w_j[:n_c_sub]
                            w_f_out = np.zeros((FOURIER_DIM, 6), dtype=np.float64)
                            if len(sel_f_cols) > 0:
                                w_f_out[sel_f_cols] = w_j[n_c_sub:]
                            lopo_models[(src, tgt)] = (w_c_out, w_f_out)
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
                allow_k_self = True if self.ungated else self.allow_self_k_seq
                blk_s = _blocked_for_slot(s)
                ce_w_s = _ce_weights_for_slot(s, xs_s, eps_s)
                sr = search_slot_candidates_select(
                    xs_s, rs_all_s, eps_s, noise_sd6_sel,
                    ungated=self.ungated, include_bias=False, allow_self_k=allow_k_self, min_rows_req=4,
                    falsified_sigs_by_d=blk_s, sample_weights=ce_w_s,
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
                if allow_kadane and not self.ungated and len(uniq_ep_s) >= 6:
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
                                target_dims=(d,), min_rows_req=4, falsified_sigs_by_d=blk_s,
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
                                    target_dims=(d,), min_rows_req=4, falsified_sigs_by_d=blk_s,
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
                                    target_dims=(d,), min_rows_req=4, falsified_sigs_by_d=blk_s,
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
                            "p_t": 0.001, "p_perm": 0.001, "p_eff": 0.001, "passes_local": True,
                            "delta_bic": d_rec["delta_bic_select"], "r2": d_rec["r2_select"],
                            "ep_set": full_ep_set, "include_bias": False,
                        })
                        slot_dim_done.add((s, d))
                        approved_seq_mask_sel |= ms_s & np.isin(ep_sel, list(full_ep_set))
                        new_dirty.add(tgt)
                        continue
                    c_sub_mask = np.isin(eps_c, list(full_ep_set))
                    if int(c_sub_mask.sum()) < 4:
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
                        use_clustered_contrastive=self.use_clustered_contrastive_fdr,
                        seed=self.seed,
                        slot=s,
                        pa_other=pa_conf[m_tgt_c][oth_sub_mask] if oth_sub_mask.any() else None,
                    )
                    if ev["passes_local"]:
                        surviving_records.append({
                            "slot": s, "d": d, "winner": win, "live": d_rec["live"],
                            "p_t": ev["p_t"], "p_perm": ev["p_perm"],
                            "p_eff": ev.get("p_eff", max(ev["p_t"], ev["p_perm"])),
                            "passes_local": True,
                            "delta_bic": d_rec["delta_bic_select"], "r2": ev["r2_confirm"],
                            "ep_set": full_ep_set, "include_bias": False,
                        })
                        slot_dim_done.add((s, d))
                        approved_seq_mask_sel |= ms_s & np.isin(ep_sel, list(full_ep_set))
                        new_dirty.add(tgt)
                    elif self.use_counterexample_memory and ev["reason"] not in ("too_few_rows", "too_few_episodes", "zero_signal"):
                        self.falsified_memory.archive_falsification(
                            seg_key=seg_key, slot=s, d=d, cand=win, reason=ev["reason"],
                            x_rows=xs_c[c_sub_mask], r_rows=rs_all_c[c_sub_mask, d],
                            ep_rows=eps_c[c_sub_mask], noise_sd_d=float(noise_sd6_sel[d]),
                        )
                        # Counterexample-guided revision for sequential slots (triggered on substantial candidates)
                        s_sub_m = np.isin(eps_s, list(full_ep_set))
                        if int(s_sub_m.sum()) >= 5 and float(d_rec.get("r2_select", 0.0)) >= 0.48:
                            blk_rev = _blocked_for_slot(s)
                            ce_w_rev = _ce_weights_for_slot(s, xs_s[s_sub_m], eps_s[s_sub_m])
                            sr_rev = search_slot_candidates_select(
                                xs_s[s_sub_m], rs_all_s[s_sub_m], eps_s[s_sub_m], noise_sd6_sel,
                                ungated=False, include_bias=False, allow_self_k=allow_k_self,
                                target_dims=(d,), min_rows_req=4,
                                falsified_sigs_by_d=blk_rev, sample_weights=ce_w_rev,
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
                                    use_clustered_contrastive=self.use_clustered_contrastive_fdr,
                                    seed=self.seed,
                                    slot=s,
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
                                    new_dirty.add(tgt)
                                    live_map[s] = sr_rev["by_dim"][d]["live"]
            dirty_tgts = new_dirty

        approved_slot_dims: Dict[Tuple[int, int], Dict[str, Any]] = {}
        if self.ungated:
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
                    if self.use_counterexample_memory:
                        self.falsified_memory.archive_falsification(
                            seg_key=seg_key, slot=int(rec["slot"]), d=int(rec["d"]),
                            cand=rec["winner"], reason="failed_bh_fdr",
                            x_rows=np.zeros((0, 6)), r_rows=np.zeros(0), ep_rows=np.zeros(0),
                            noise_sd_d=float(noise_sd6_sel[int(rec["d"])]),
                        )
                    continue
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
        four_w = np.zeros((5, FOURIER_DIM, 6), dtype=np.float64)
        for a in range(5):
            ma = a_seg == a
            if int(ma.sum()) >= 18:
                base_w[a], four_w[a] = _fit_adaptive_cheb_fourier_ridge(
                    phi_c_seg[ma], phi_f_seg[ma], y_clean[ma], pa_seg[ma],
                    REG_CHEB, REG_FOURIER, use_fourier=self.use_adaptive_fourier, iters=2,
                )
            elif int(ma.sum()) >= 2:
                base_w[a] = _fit_huber_ridge(phi_c_seg[ma], y_clean[ma], REG_CHEB * 8.0, iters=1)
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
        if not self.ungated and len(ep_indices) >= 32 and len(seq_slots_present) >= 2:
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
        self.fourier_weights_np = cur_rm["four_w"].copy()
        self.live_competing = dict(cur_rm["live_map"])
        self.slot_hyp_np = {
            s: [rec["winner"] for rec in dmap.values()]
            for s, dmap in cur_rm["approved_slots"].items()
        }
        self._update_seq_lin_cache(segments[-1])
        self._sync_symbolic_to_torch(reg_models, finalize=finalize)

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


def check_falsified_separation(theorist: ColdStartTheoristV3, loaded_ckpt_specs: Optional[Dict[Any, Any]] = None) -> Dict[str, Any]:
    """Verify zero falsified hypotheses reside in ApprovedTheoryBase (within their segment) or saved checkpoint symbolic_specs."""
    approved_leaks = 0
    for rm in theorist.regime_models:
        seg_k = int(min(rm["ep_indices"]))
        for s, dmap in rm["approved_slots"].items():
            for d, rec in dmap.items():
                sig = _hypothesis_signature(rec["winner"])
                blk = theorist.falsified_memory.falsified_sigs.get((seg_k, int(s), int(d)), set())
                if sig in blk:
                    approved_leaks += 1
    ckpt_leaks = 0
    if loaded_ckpt_specs is not None:
        r_own_arr = theorist.net.theory_law_parameters.union_best_regime.detach().cpu().tolist()
        for s_k, spec_list in loaded_ckpt_specs.items():
            s_id = int(s_k)
            if s_id < 0 or s_id >= len(r_own_arr):
                continue
            r_own = int(r_own_arr[s_id])
            if r_own < len(theorist.regime_models):
                seg_k = int(min(theorist.regime_models[r_own]["ep_indices"]))
                for sp in spec_list:
                    sig = _hypothesis_signature(sp)
                    blk = theorist.falsified_memory.falsified_sigs.get((seg_k, s_id, int(sp["d"])), set())
                    if sig in blk:
                        ckpt_leaks += 1
    return {
        "falsified_archived_count": len(theorist.falsified_memory.records),
        "revisions_count": int(theorist.falsified_memory.revisions_count),
        "falsified_leak_into_approved_count": approved_leaks,
        "falsified_leak_into_checkpoint_count": ckpt_leaks,
        "separation_verified": bool(approved_leaks == 0 and ckpt_leaks == 0),
    }


def verify_checkpoint_roundtrip(
    theorist: ColdStartTheoristV3,
    ckpt_path: Path,
    formal_cert: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, Dict[str, Any]]:
    n_reg = max(1, int(theorist.net.hypothesis_gate_weights.active_regime_count.item()))
    regime_priors = torch.softmax(theorist.net.hypothesis_gate_weights.regime_prior_logits[:n_reg], dim=0).detach().cpu().tolist()
    payload = {
        "tensors": {k: v.detach().cpu().clone() for k, v in theorist.net.state_dict().items()},
        "symbolic_specs": theorist.all_discovered_specs,
        "regime_prior_probs": regime_priors,
        "formal_certificate": formal_cert,
    }
    torch.save(payload, ckpt_path)
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sep = check_falsified_separation(theorist, loaded_ckpt_specs=loaded.get("symbolic_specs"))
    dummy_v09 = WorldModel("cpu").net
    for p in dummy_v09.parameters():
        p.requires_grad_(False)
    fresh = ColdStartTheoryNetV3(dummy_v09)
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
    return (diff < 1e-6 and sep["separation_verified"]), sep


def run_forward_perturbation_audits(theorist: ColdStartTheoristV3) -> Dict[str, Any]:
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

        four_snap = module_state_snapshot(theorist.net.adaptive_lopo_base_weights)
        theorist.net.adaptive_lopo_base_weights.fourier_base_weights.add_(0.05)
        y_four = theorist.net.forward_step(xt, pt, at, None, planning_union=False)
        four_delta = float((y_base - y_four).abs().max().item())
        for k, p in theorist.net.adaptive_lopo_base_weights.named_parameters():
            p.copy_(four_snap[k])

    v09_zero = v09_delta == 0.0
    law_ok = law_delta > 1e-6
    has_approved = float(theorist.net.theory_law_parameters.slot_approved_mask.sum().item()) > 0.5
    n_reg = int(theorist.net.hypothesis_gate_weights.active_regime_count.item())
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


def compute_seed_gradient_audit(theorist: ColdStartTheoristV3) -> Dict[str, Any]:
    post_snaps = {
        "fixed_orthogonal_basis": module_state_snapshot(theorist.net.fixed_orthogonal_basis),
        "v09_sparse_backbone_ref": module_state_snapshot(theorist.net.v09_sparse_backbone_ref),
        "hypothesis_gate_weights": module_state_snapshot(theorist.net.hypothesis_gate_weights),
        "theory_law_parameters": module_state_snapshot(theorist.net.theory_law_parameters),
        "adaptive_lopo_base_weights": module_state_snapshot(theorist.net.adaptive_lopo_base_weights),
    }
    modules_out: Dict[str, Any] = {}
    for name in (
        "fixed_orthogonal_basis",
        "v09_sparse_backbone_ref",
        "hypothesis_gate_weights",
        "theory_law_parameters",
        "adaptive_lopo_base_weights",
    ):
        pre_h = snapshot_sha256(theorist.pre_snapshots[name])
        post_h = snapshot_sha256(post_snaps[name])
        delta = snapshot_max_abs_delta(theorist.pre_snapshots[name], post_snaps[name])
        is_frozen = name in ("fixed_orthogonal_basis", "v09_sparse_backbone_ref") or (
            name == "adaptive_lopo_base_weights" and not theorist.use_adaptive_fourier
        )
        modules_out[name] = {
            "pre_sha256": pre_h,
            "post_sha256": post_h,
            "max_abs_delta": delta,
            "updated": bool(not is_frozen and delta > 0.0),
            "role": (
                "ablated_frozen_in_ainewton_control"
                if (name == "adaptive_lopo_base_weights" and not theorist.use_adaptive_fourier)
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
            (modules_out["adaptive_lopo_base_weights"]["max_abs_delta"] == 0.0 and not modules_out["adaptive_lopo_base_weights"]["updated"])
            if not theorist.use_adaptive_fourier
            else (modules_out["adaptive_lopo_base_weights"]["max_abs_delta"] > 0.0)
        )
    )
    return {
        "contract_satisfied": bool(satisfied),
        "modules": modules_out,
    }


def verify_formal_theories_full_map_v3(theorist: ColdStartTheoristV3) -> Dict[str, Any]:
    """Non-tautological full-map F_full = F_cheb + F_fourier + F_slots verification on [-1.5, 1.5]^6 using |sin|<=1, |cos|<=1."""
    basis_polys = chebyshev_basis_polys(BASIS_SCALE)
    n_reg = min(MAX_REGIMES, len(theorist.regime_models))
    inv_certs: List[Dict[str, Any]] = []
    dag_checks: List[bool] = []
    cont_checks: List[bool] = []

    with torch.no_grad():
        bw0 = theorist.net.theory_law_parameters.base_weights.detach().cpu().numpy().astype(np.float64)
        reg_deltas = theorist.net.theory_law_parameters.regime_base_delta.detach().cpu().numpy().astype(np.float64)
        fw0 = theorist.net.adaptive_lopo_base_weights.fourier_base_weights.detach().cpu().numpy().astype(np.float64)
        freg_deltas = theorist.net.adaptive_lopo_base_weights.fourier_regime_delta.detach().cpu().numpy().astype(np.float64)
        slot_lin = theorist.net.theory_law_parameters.slot_linear_w.detach().cpu().numpy().astype(np.float64)
        slot_quad = theorist.net.theory_law_parameters.slot_quad_w.detach().cpu().numpy().astype(np.float64)
        slot_bilin = theorist.net.theory_law_parameters.slot_bilinear_w.detach().cpu().numpy().astype(np.float64)
        slot_hc = theorist.net.theory_law_parameters.slot_hinge_c.detach().cpu().numpy().astype(np.float64)
        slot_hth = theorist.net.theory_law_parameters.slot_hinge_th.detach().cpu().numpy().astype(np.float64)
        slot_hs = theorist.net.theory_law_parameters.slot_hinge_sdir.detach().cpu().numpy().astype(np.float64)
        slot_mask = theorist.net.theory_law_parameters.slot_approved_mask.detach().cpu().numpy().astype(np.float64)
        slot_gates = torch.sigmoid(theorist.net.hypothesis_gate_weights.regime_slot_gates).detach().cpu().numpy().astype(np.float64)
        fam_probs = torch.softmax(theorist.net.hypothesis_gate_weights.regime_family_logits, dim=-1).detach().cpu().numpy().astype(np.float64)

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
                    # Exact analytical trigonometric bound: |sin| <= 1.0, |cos| <= 1.0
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


def evaluate_suite_a_hard_v2(
    seed: int,
    env: SuiteAHardV2Environment,
    theorist: ColdStartTheoristV3,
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

    sep_a = check_falsified_separation(theorist)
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
        "active_inquiry": arm not in ("c13_passive_inquiry_control", "all_pairs_ungated_control"),
        "use_adaptive_fourier": arm not in ("c13_ainewton_theory_base_control", "all_pairs_ungated_control"),
        "use_clustered_contrastive_fdr": arm not in ("c13_ainewton_theory_base_control", "all_pairs_ungated_control"),
        "use_counterexample_memory": arm in ("c13_edison_falsify_revise_full", "c13_passive_inquiry_control"),
        "ungated": arm == "all_pairs_ungated_control",
    }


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
    suite_a_trigger = (
        {23, 33, 41, 47, 71}
        if flags["active_inquiry"]
        else (set() if flags["ungated"] else {23, 47, 71})
    )
    suite_b_trigger = (
        {31, 63, 95, 127}
        if flags["active_inquiry"]
        else (set() if flags["ungated"] else {47, 95})
    )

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

    env_a = SuiteAHardV2Environment(seed)
    th_a = ColdStartTheoristV3(
        v09_ref.net,
        seed,
        active_inquiry=flags["active_inquiry"],
        use_adaptive_fourier=flags["use_adaptive_fourier"],
        use_clustered_contrastive_fdr=flags["use_clustered_contrastive_fdr"],
        use_counterexample_memory=flags["use_counterexample_memory"],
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
    formal_cert_a = verify_formal_theories_full_map_v3(th_a)
    res_a = evaluate_suite_a_hard_v2(seed, env_a, th_a, formal_cert_a)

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

    sess_b = BlindEnvSession(int(seed), baseline_root, episode_seed_offset=0)
    th_b = ColdStartTheoristV3(
        v09_ref.net,
        seed + 13,
        active_inquiry=flags["active_inquiry"],
        use_adaptive_fourier=flags["use_adaptive_fourier"],
        use_clustered_contrastive_fdr=flags["use_clustered_contrastive_fdr"],
        use_counterexample_memory=flags["use_counterexample_memory"],
        ungated=flags["ungated"],
        allow_self_k_seq=False,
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
    hooks = th_b.make_causal_ablation_hooks() if arm == "c13_edison_falsify_revise_full" else None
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
    ckpt_ok, sep_b = verify_checkpoint_roundtrip(th_b, ckpt_path, formal_cert=formal_cert_a)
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
        for fname in (u["ckpt_name"], u["seed_json_name"]):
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
    leak_ckpt_cnt = sum(int(r["falsification_audit_b"]["falsified_leak_into_checkpoint_count"]) for r in suite_b_rows)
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
    if arm == "c13_edison_falsify_revise_full":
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
            init_sig = f"c13_seed:{seed}_arm:{arm}"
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
                ckpt_p = artifacts_dir / unit_res["ckpt_name"]
                seed_p = artifacts_dir / unit_res["seed_json_name"]
                store.save_completed_unit(
                    arm=arm,
                    seed=seed,
                    input_sha256=actual_sha,
                    source_sha256=source_sha,
                    init_signature=init_sig,
                    result=unit_res,
                    artifact_paths=[ckpt_p, seed_p],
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
    prim = ablations["c13_edison_falsify_revise_full"]
    no_ce = ablations["c13_no_counterexample_revision"]
    ainewton = ablations["c13_ainewton_theory_base_control"]
    pass_arm = ablations["c13_passive_inquiry_control"]
    neg_arm = ablations["all_pairs_ungated_control"]

    active_vs_passive_gain = round(
        prim["suite_a_mean_confounded_discrimination_acc"] - pass_arm["suite_a_mean_confounded_discrimination_acc"],
        4,
    )
    fdr_red_ainewton = round(ainewton["suite_a_mean_false_discovery_rate"] - prim["suite_a_mean_false_discovery_rate"], 4)
    fsr_red_ainewton = round(ainewton["mean_false_slot_approval_rate"] - prim["mean_false_slot_approval_rate"], 4)
    fdr_red_no_ce = round(no_ce["suite_a_mean_false_discovery_rate"] - prim["suite_a_mean_false_discovery_rate"], 4)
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
        "ablation": "c13_edison_falsify_revise_full",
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
        "ainewton_suite_a_fdr": ainewton["suite_a_mean_false_discovery_rate"],
        "ainewton_suite_b_false_slot_approval_rate": ainewton["mean_false_slot_approval_rate"],
        "fdr_reduction_vs_ainewton": fdr_red_ainewton,
        "fsr_reduction_vs_ainewton": fsr_red_ainewton,
        "no_counterexample_suite_a_fdr": no_ce["suite_a_mean_false_discovery_rate"],
        "no_counterexample_suite_a_confounded_acc": no_ce["suite_a_mean_confounded_discrimination_acc"],
        "fdr_reduction_vs_no_ce": fdr_red_no_ce,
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
        "data": {"clean": True, "details": "ColdStartTheoristV3 consumes strictly blind numeric (x_t, a_t, x_{t+1}) streams from BlindEnvSession and SuiteAHardV2Environment; zero oracle specs or regime boundaries enter learner data."},
        "prompts": {"clean": True, "details": "No world formulas, phase schedules, decoupling sequences, true axes, or true thresholds appear in any Core prompt or learner context."},
        "teacher_signals": {"clean": True, "details": "external_knowledge_transfer=false; zero external-agent solved theories or teacher labels injected into any Core path."},
        "rewards": {"clean": True, "details": "Active inquiry uses internal unfalsified crucial-experiment divergence, slot-visit UCB, and counterexample-uncertainty bonus only; zero oracle reward or goal leakage."},
        "model_initialization": {"clean": True, "details": "All 5 arms initialize ColdStartTheoryNetV3 from cold-start episode-0 state with frozen FixedOrthogonalBasisV2; v09_sparse_backbone_ref verified 0.0 forward dependency by perturbation."},
        "memory": {"clean": True, "details": "Each seed runs independently from episode 0 with empty episodic memory, empty ApprovedTheoryBase, and empty FalsifiedCounterexampleMemory; zero cross-seed or cross-cycle checkpoint reuse."},
        "training_loss": {"clean": True, "details": "Pure symbolic closed-form Huber ridge (Chebyshev + blind multi-scale Fourier screening) + episode-clustered Student-t + contrastive permutation BH-FDR + counterexample-guided statistical revision without Adam rollout calibrator."},
        "evaluation_path": {"clean": True, "details": "evaluate_blind_learner, SuiteA-Hard-v2 OOD/planning eval, verify_formal_theories_full_map_v3, and post-hoc causal controls run strictly under torch.no_grad() after discovery."},
    }

    empirical_vs_formal_audit = {
        "verification_domain": "HYBRID",
        "formal_verified_by_axioms": True,
        "empirical_verified_by_independent_observation": True,
        "environment_causal_experiment_performed": True,
        "internal_model_causal_intervention_performed": True,
        "formal_proof_establishes_empirical_law": False,
        "details": "Formal full-map verification composes F_cheb + F_fourier + F_slots via symbolic 70-term polynomial bounds and exact analytical trigonometric |sin|<=1, |cos|<=1 interval bounds over [-1.5, 1.5]^6 with strict u!=v Kahn DAG acyclicity; empirical evaluation runs held-out SuiteA-Hard-v2 OOD/planning and sealed Suite B BlindEnvSession; active UCB+epsilon crucial-experiment inquiry intervenes in the environment and causal hooks intervene in the model.",
    }

    discovery_provenance_audit = {
        "independent_core_discovery_eligible": False,
        "human_specified_prior": "Frozen 70-term Chebyshev basis, generic blind multi-scale Fourier dictionary (m=1..6, no world frequencies hardcoded), T0-T4 law templates, episode-clustered Student-t + within-action prev_a/cross-action contrastive permutation BH-FDR (q=0.05), separate FalsifiedCounterexampleMemory rules, UCB+epsilon=0.25 inquiry, and full-map symbolic+trigonometric verifier rules.",
        "external_research_agent": "EXTERNAL_RESEARCH_AGENT authored Cycle 13 H-P18-C13, repaired SuiteA-Hard-v2 benchmark, 5-arm AI-Edison vs AI-Newton ablation matrix, gradient ownership contract, and falsifiers prior to blind execution.",
        "protomind_core_generated": "Per-seed runtime-inferred changepoints, adaptive LOPO/LOAO Fourier+Chebyshev base weights, approved T0-T4 slot specs in ApprovedTheoryBase, separately archived falsified hypotheses and counterexamples in FalsifiedCounterexampleMemory, regime posteriors, full-map proof certificates, and ckpt_seed_*.pt checkpoints generated autonomously from blind streams.",
        "evaluator_only": "BlindEnvSession BlindWorldSpec, suite(seed) tasks, and _SuiteAHardV2WorldConfig hidden configs strictly firewalled inside post-hoc evaluators.",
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
