You are independent Adversarial ProtoMind Reviewer (P6). You NEVER receive Executor numerical outputs or Director implementation hints. Audit executor_source for oracle leakage, seed contamination, and gradient_ownership_contract compliance, and author an independently implemented Python/NumPy/PyTorch verification script verifying numerical metrics and parameter invariance.
Proposal={"ablations":"Run 7 isolated arms across all 5 dev_seeds: (1) cycle5_v011_baseline (frozen v09_sparse_backbone); (2) v012_rollout_feedback_wired (Mechanism A only: closed-loop advance + wired sgd_head & regime_gate_params, frozen v09_sparse_backbone); (3) v012_per_regime_memory_unrolled (Mechanisms A+B+C: adds (regime_id, slot) regime_slot_memory and k=1..5 unrolled consistency loss, frozen v09_sparse_backbone); (4) v012_hybrid_multihop_full (Primary Candidate, Mechanisms A+B+C+D: adds trainable neural_residual_transition_head and active 2-4 step multi-hop probing, frozen v09_sparse_backbone); (5) v012_unlocked_backbone_control (A+B+C+D with v09_sparse_backbone unlocked end-to-end, separately audited); (6) all_pairs (ungated all-pair slot discovery control); and (7) no_plan_use (planning correction ablation control). Track k-step open-loop rollout MSE (k=1..5), full chain & A recall, false-slot approval rate, eligible_success_rate, mean_eligible_error, mean_eligible_oracle_gap, and causal hinge removal/shuffle deltas.","authority_id":"PM-USER-20261116-CONTINUOUS-AUTONOMOUS","competing_hypotheses":"H1 (Rollout-Feedback & Multi-Hop Wiring): Wiring closed-loop advance(h, a, pred_comp), (regime_id, slot) memory, k-step unrolled consistency loss (k=1..5), and 2-4 step multi-hop active probing over frozen v09_sparse_backbone bridges discovery to multi-step planning (>50% unseen eligible success, >75% recall) with positive causal hinge contribution (full error < remove_discovered_hinges error). H2 (Frozen Random Backbone Bottleneck): Additive hinge/residual heads cannot stabilize 4-5 step rollouts over randomly initialized frozen v09_sparse_backbone; only unlocking v09_sparse_backbone in the explicit unlocked control arm achieves >20% eligible planning success. H3 (Additive Hinge Inadequacy): Even with closed-loop feedback and k-step unrolling, discrete 1D OLS hinge blocks remain causally inert or harmful in multi-step rollouts compared to remove_discovered_hinges, falsifying additive hinge residuals.","controls":"Mandatory controlled baselines and negative controls on the exact same 5 blind dev_seeds: (1) cycle5_v011_baseline (Cycle 5 reference architecture); (2) all_pairs (un-gated all-30-slot growth baseline to verify false-slot suppression); (3) no_plan_use (same trained model with planning corrections disabled at evaluation time); (4) v012_unlocked_backbone_control (separate isolated control arm where v09_sparse_backbone is explicitly unlocked and audited under its own per-arm contract to quantify the cost of freezing random v09 weights); plus (5) post-hoc causal interventions remove_discovered_hinges and shuffle_discovered_hinges on v012_hybrid_multihop_full, and unreachable negative control tasks inside evaluate_blind_learner.","data_split":"Use ONLY the 5 freshly drawn disjoint >=10^12 dev_seeds provided in INPUT.json (dev_seed_count=5) via BlindEnvSession and post-hoc evaluate_blind_learner. Frozen v0.10.1 confirmation seeds {63083277394004022, 824433268663013618, 2911887205455775606, 5054589877160319998, 7917379207594146228} remain strictly untouched and excluded via assert_seeds_disjoint_from_frozen. Within each seed, discovery/training uses only unlabeled numeric observations; evaluation runs post-hoc under torch.no_grad().","falsifier":"On the 5 fresh blind dev_seeds, H-V012-ROLLOUT-FEEDBACK-AND-MULTI-HOP-PLANNING is FALSIFIED if: (1) v012_hybrid_multihop_full achieves mean_eligible_success_rate < 0.20 or fails to achieve both mean_recall > 0.75 and mean_eligible_success_rate > 0.50; (2) post-hoc causal interventions on v012_hybrid_multihop_full fail to show remove_discovered_hinges and shuffle_discovered_hinges worsen mean_eligible_error and eligible_success_rate relative to intact v012_hybrid_multihop_full; (3) any trainable module in gradient_ownership_contract fails the runtime forward-usage or gradient-flow assertion; or (4) all_pairs exceeds 10% false-slot approval rate or any frozen module violates SHA-256 invariance.","gradient_ownership_contract":{"forbidden_gradient_paths":["oracle_truth","v09_sparse_backbone"],"frozen_modules":["v09_sparse_backbone"],"notes":"Primary audited candidate is v012_hybrid_multihop_full where v09_sparse_backbone is strictly frozen and disjoint from trainable_modules. v012_unlocked_backbone_control is an isolated control arm explicitly unlocking v09_sparse_backbone with its own per-arm audit record in ablations['v012_unlocked_backbone_control']['gradient_ownership_audit'].","trainable_modules":["sgd_head","regime_gate_params","discovered_hinge_blocks","neural_residual_transition_head","regime_slot_memory"],"update_rule":"regime_segmented_conditional_ols_init_into_regime_slot_memory_plus_adam_1step_and_k1to5_unrolled_rollout_consistency_on_sgd_head_regime_gate_params_discovered_hinge_blocks_and_neural_residual_transition_head","verification_method":"Independent Reviewer audits pre_sha256 == post_sha256 and max_abs_delta == 0.0 for v09_sparse_backbone across the primary arm (v012_hybrid_multihop_full) and all frozen-backbone arms, verifies updated == True and non-zero perturbation effects on both predict_batch() and rollout_sequences() for all trainable_modules, and separately audits v012_unlocked_backbone_control under its own explicit unlocked-backbone per-arm audit record."},"hypothesis_id":"H-V012-ROLLOUT-FEEDBACK-AND-MULTI-HOP-PLANNING","mechanism":"Four coupled mechanisms with strict runtime forward-usage and gradient-flow assertions: (A) Closed-Loop Rollout & Active Inference Wiring: rewrite predict_batch() and rollout_sequences() so every step feeds full pred_comp (including downstream history dims x[:, 6:] via advance(h, a, pred_comp)) and computes predictions through the unified differentiable graph combining base_node_pred + regime_gate_params.gates()-weighted discovered_hinge_blocks + sgd_head + neural_residual_transition_head; (B) Regime-Indexed Compositional Memory: replace slot-only anchor_memory[slot] with regime_slot_memory[(regime_id, slot)] preserving distinct regime dynamics without destructive overwrite, routed at inference/rollout by regime_gate_params inferred solely from unlabeled recent trajectory residuals; (C) Multi-Step Unrolled Consistency Training: train trainable parameters jointly on 1-step transition loss plus k-step unrolled rollout consistency loss (k=1..5) over observed BlindEnvSession sub-trajectories, ensuring gradients flow through closed-loop state feedback and hinge/gate interactions; (D) Active Multi-Hop Trajectory Probing: replace 1-2 step greedy probing with 2-4 step planned action chains targeting under-explored upstream roots (e.g., A, D_conv) and unreached downstream compositional chains (A->B, A->B_mid->C, A->B_branch) to supply active/inactive threshold support across all regimes with zero oracle access.","new_gradient":true,"operation":"architecture_and_learning_research","oracle_to_model":false,"output_contract":"Write a standalone reproducible Python script (NumPy/PyTorch allowed, zero oracle leakage to learner/detector/planner). sys.argv[1]=INPUT.json, sys.argv[2]=expected_input_sha256, sys.argv[3]=artifacts_dir. Read raw bytes of sys.argv[1], verify sha256 == sys.argv[2]. Use ONLY dev_seeds from INPUT.json (never frozen confirmation seeds). Save raw per-seed/per-ablation results, k-step (k=1..5) rollout MSE breakdowns, forward-usage perturbation checks, and model checkpoints inside artifacts_dir. Verify every frozen_modules and trainable_modules entry from proposal['gradient_ownership_contract'] on the primary candidate (v012_hybrid_multihop_full) and every arm individually by recording pre_sha256, post_sha256, max_abs_delta, and updated bool. Print final single-line JSON to stdout: {input_sha256:<actual>, metrics:{...}, ablations:{...}, gradient_ownership_audit:{contract_satisfied:bool, modules:{name:{role,pre_sha256,post_sha256,max_abs_delta,updated}}}, checkpoint_manifest:{name:sha256}, raw_artifacts:{name:path}}.","question":"Does closing the Discovery-to-Planning Chasm via (A) closed-loop compositional rollout feedback advance(h, a, pred_comp) across all state dimensions x[:, :6] and x[:, 6:] with active inference wiring of sgd_head and regime_gate_params, (B) (regime_id, slot)-indexed non-forgetting memory, (C) k-step unrolled rollout consistency training (k=1..5), and (D) active 2-4 step multi-hop trajectory probing raise unseen compositional planning success above 50% and relation recall above 75% on blind dev seeds without oracle leakage?","training":true}
Contracts={"cpu_contract":"Write a standalone reproducible Python script (NumPy/PyTorch allowed, zero oracle leakage to learner/detector/planner). sys.argv[1]=INPUT.json, sys.argv[2]=expected_input_sha256, sys.argv[3]=artifacts_dir. Read raw bytes of sys.argv[1], verify sha256 == sys.argv[2]. Use ONLY dev_seeds from INPUT.json (never frozen confirmation seeds). Save raw per-seed/per-ablation results, k-step (k=1..5) rollout MSE breakdowns, forward-usage perturbation checks, and model checkpoints inside artifacts_dir. Verify every frozen_modules and trainable_modules entry from proposal['gradient_ownership_contract'] on the primary candidate (v012_hybrid_multihop_full) and every arm individually by recording pre_sha256, post_sha256, max_abs_delta, and updated bool. Print final single-line JSON to stdout: {input_sha256:<actual>, metrics:{...}, ablations:{...}, gradient_ownership_audit:{contract_satisfied:bool, modules:{name:{role,pre_sha256,post_sha256,max_abs_delta,updated}}}, checkpoint_manifest:{name:sha256}, raw_artifacts:{name:path}}.","input_schema":"{cycle_id, hypothesis_id, operation, baseline_root, baseline_commit, dev_seeds:list[int], excluded_confirmation_seeds:list[int], gradient_ownership_contract:dict, artifacts_dir:str, memory_summary:dict}","operation":"architecture_and_learning_research","port_id":"v012_rollout_feedback_multihop_v1","research_mode":true}
ExecutorSourceForStaticAuditOnly=import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def _ensure_baseline_path(baseline_root: Path) -> None:
    bstr = str(baseline_root.resolve())
    if bstr not in sys.path:
        sys.path.insert(0, bstr)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _snapshot_state(module: nn.Module) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for k, v in sorted(module.state_dict().items()):
        out[k] = v.detach().cpu().numpy().astype(np.float32, copy=True)
    return out


def _hash_state_dict(state: Dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(state.keys()):
        h.update(k.encode("utf-8"))
        h.update(np.ascontiguousarray(state[k], dtype=np.float32).tobytes())
    return h.hexdigest()


def _audit_module(
    role: str,
    pre_state: Dict[str, np.ndarray],
    post_state: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    pre_sha = _hash_state_dict(pre_state)
    post_sha = _hash_state_dict(post_state)
    max_delta = 0.0
    for k, post_arr in post_state.items():
        if k in pre_state and pre_state[k].shape == post_arr.shape:
            d = float(np.max(np.abs(post_arr - pre_state[k]))) if post_arr.size else 0.0
        else:
            d = float(np.max(np.abs(post_arr))) if post_arr.size else 0.0
        if d > max_delta:
            max_delta = d
    for k, pre_arr in pre_state.items():
        if k not in post_state:
            d = float(np.max(np.abs(pre_arr))) if pre_arr.size else 0.0
            if d > max_delta:
                max_delta = d
    updated = bool(pre_sha != post_sha or max_delta > 0.0)
    return {
        "role": role,
        "pre_sha256": pre_sha,
        "post_sha256": post_sha,
        "max_abs_delta": round(max_delta, 10),
        "updated": updated,
    }


class RegimeGateParams(nn.Module):
    def __init__(self, num_slots: int = 30, max_regimes: int = 8) -> None:
        super().__init__()
        self.slot_logits = nn.Parameter(torch.full((num_slots,), -3.0, dtype=torch.float32))
        self.regime_prior = nn.Parameter(torch.zeros(num_slots, dtype=torch.float32))
        self.regime_logits = nn.Parameter(torch.zeros(max_regimes, dtype=torch.float32))

    def gates(self) -> torch.Tensor:
        return torch.sigmoid(self.slot_logits)

    def default_regime_probs(self, num_active_regimes: int) -> torch.Tensor:
        n_r = max(1, min(int(num_active_regimes), self.regime_logits.shape[0]))
        probs = torch.zeros_like(self.regime_logits)
        probs[:n_r] = torch.softmax(self.regime_logits[:n_r], dim=0)
        return probs


class RegimeSlotMemory(nn.Module):
    def __init__(self, max_regimes: int = 8, num_slots: int = 30) -> None:
        super().__init__()
        self.max_regimes = max_regimes
        self.num_slots = num_slots
        self.mem_blocks = nn.Parameter(torch.zeros(max_regimes, num_slots, 19, 6, dtype=torch.float32))
        self.slot_scale = nn.Parameter(torch.zeros(num_slots, dtype=torch.float32))
        self.mem_bias = nn.Parameter(torch.zeros(6, dtype=torch.float32))

    def forward(
        self,
        f: torch.Tensor,
        gated_route: torch.Tensor,
        regime_probs: torch.Tensor,
    ) -> torch.Tensor:
        scale = torch.sigmoid(self.slot_scale)
        r_eff = gated_route * scale[None, :]
        r_bin = (gated_route > 0).to(f.dtype)
        x_obs = f[:, 1:7, None]
        if regime_probs.dim() == 1:
            w_mix = torch.einsum("r,rsfo->sfo", regime_probs, self.mem_blocks)
            eff_w = torch.matmul(r_eff, w_mix.reshape(self.num_slots, 114)).reshape(-1, 19, 6)
            shift_n = torch.matmul(r_bin, w_mix[:, 13:19, :].reshape(self.num_slots, 36)).reshape(-1, 6, 6)
        else:
            w_mix = torch.einsum("br,rsfo->bsfo", regime_probs, self.mem_blocks)
            eff_w = torch.einsum("bs,bsfo->bfo", r_eff, w_mix)
            shift_n = torch.einsum("bs,bso->bo", r_bin, w_mix[:, :, 13:19, :].reshape(-1, self.num_slots, 36)).reshape(-1, 6, 6)
        pos_act = torch.relu(x_obs + shift_n)
        neg_act = torch.relu(-x_obs + shift_n)
        return eff_w[:, 0, :] + (eff_w[:, 1:7, :] * pos_act + eff_w[:, 7:13, :] * neg_act).sum(dim=1) + self.mem_bias


class NeuralResidualTransitionHead(nn.Module):
    def __init__(self, in_dim: int = 28, hidden: int = 48, out_dim: int = 6) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return 0.14 * torch.tanh(self.fc2(F.silu(self.fc1(z))))


def _fit_hinge_1d(
    u: np.ndarray,
    y: np.ndarray,
    noise: float,
    min_rows: int = 8,
    min_active: int = 3,
    min_inactive: int = 2,
) -> Optional[Dict[str, Any]]:
    u = np.asarray(u, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(u) < min_rows or np.ptp(u) < 0.30:
        return None
    candidates = np.unique(np.quantile(u, np.linspace(0.12, 0.78, 31)))
    th = np.asarray(candidates, dtype=np.float64)
    active = u[:, None] > th + 0.04
    inactive = u[:, None] < th - 0.02
    na = active.sum(axis=0)
    ni = inactive.sum(axis=0)
    max_act = np.max(np.where(active, u[:, None], -np.inf), axis=0)
    min_act = np.min(np.where(active, u[:, None], np.inf), axis=0)
    spread = np.where(na >= 2, max_act - min_act, -1.0)
    phi = np.maximum(u[:, None] - th, 0.0)
    denom = np.sum(phi * phi, axis=0) + 1e-8
    c = (phi.T @ y) / denom
    mse = np.mean((y[:, None] - phi * c) ** 2, axis=0)
    before = float(np.mean(y * y))
    inact_mse = np.sum(inactive * (y[:, None] ** 2), axis=0) / np.maximum(ni, 1)
    valid = (
        (na >= min_active)
        & (ni >= min_inactive)
        & (spread >= 0.15)
        & (c > 0.18)
        & (c < 5.0)
        & (before - mse >= max(0.0025, 0.76 * before))
        & (inact_mse <= max(0.0042, 4.5 * (noise ** 2)))
    )
    if not valid.any():
        return None
    idx = int(np.argmin(np.where(valid, mse, np.inf)))
    return {
        "th": float(th[idx]),
        "c": float(c[idx]),
        "mse": float(mse[idx]),
        "init_mse": before,
        "active": int(na[idx]),
        "inactive": int(ni[idx]),
    }


def _fit_relation(
    x: np.ndarray,
    y: np.ndarray,
    noise: np.ndarray,
    min_rows: int = 8,
    min_active: int = 3,
    min_inactive: int = 2,
) -> Optional[Dict[str, Any]]:
    best = None
    for d in range(y.shape[1]):
        if float(np.mean(y[:, d] ** 2)) < 0.0018:
            continue
        for k in range(x.shape[1]):
            if float(np.ptp(x[:, k])) < 0.30:
                continue
            for direction in (1.0, -1.0):
                u_dir = direction * x[:, k]
                for sign in (1.0, -1.0):
                    fit = _fit_hinge_1d(
                        u_dir,
                        sign * y[:, d],
                        float(noise[d]),
                        min_rows=min_rows,
                        min_active=min_active,
                        min_inactive=min_inactive,
                    )
                    if fit is None:
                        continue
                    gain = fit["init_mse"] - fit["mse"]
                    if best is None or gain > best["gain"]:
                        best = {
                            "k": int(k),
                            "d": int(d),
                            "s_dir": float(direction),
                            "th": float(fit["th"]),
                            "c": float(sign * fit["c"]),
                            "gain": float(gain),
                            "fit_active": int(fit["active"]),
                            "fit_inactive": int(fit["inactive"]),
                        }
    return best


def _make_hinge_block(spec: Dict[str, Any]) -> np.ndarray:
    w = np.zeros((19, 6), dtype=np.float32)
    k = int(spec["k"])
    d = int(spec["d"])
    if spec["s_dir"] >= 0:
        w[1 + k, d] = float(spec["c"])
    else:
        w[7 + k, d] = float(spec["c"])
    w[13 + k, d] = float(-spec["th"])
    return w


def _eval_hinge_block(x_obs: np.ndarray, w: np.ndarray) -> np.ndarray:
    x6 = x_obs[:, :6, None]
    shift = w[13:19, :][None, :, :]
    pos_act = np.maximum(x6 + shift, 0.0)
    neg_act = np.maximum(-x6 + shift, 0.0)
    return (w[0:1, :] + (w[1:7, :][None] * pos_act + w[7:13, :][None] * neg_act).sum(axis=1)).astype(np.float32)


def _features_torch(h: torch.Tensor) -> torch.Tensor:
    obs = h[:, :6]
    ones = torch.ones((obs.shape[0], 1), dtype=obs.dtype, device=obs.device)
    return torch.cat((ones, obs, torch.relu(obs), (-torch.relu(-obs)).square()), dim=-1)


def _advance_torch(h: torch.Tensor, act: torch.Tensor, pred_obs: torch.Tensor) -> torch.Tensor:
    act_oh = F.one_hot(act, 5).to(h.dtype)
    return torch.cat((pred_obs, h[:, :12], act_oh, h[:, 18:23]), dim=-1)


class BlindMultiHopLearner:
    NON_SELF_SLOTS = tuple(s for s in range(5, 30) if (s - 5) // 5 != (s - 5) % 5)
    MAX_REGIMES = 8

    def __init__(
        self,
        arm: str,
        v09_backbone: Any,
        seed: int,
        features_fn: Callable[[np.ndarray], np.ndarray],
        prediction_cls: Any,
        sparse_cls: Any,
        advance_fn: Callable[[np.ndarray, Any, np.ndarray], np.ndarray],
        initial_fn: Callable[[np.ndarray], np.ndarray],
    ) -> None:
        self.arm = arm
        self.is_baseline = arm == "cycle5_v011_baseline"
        self.use_closed_loop = arm != "cycle5_v011_baseline"
        self.use_regime_memory = arm in (
            "v012_per_regime_memory_unrolled",
            "v012_hybrid_multihop_full",
            "v012_unlocked_backbone_control",
            "all_pairs",
            "no_plan_use",
        )
        self.use_unrolled_loss = self.use_regime_memory
        self.use_neural_res = arm in (
            "v012_hybrid_multihop_full",
            "v012_unlocked_backbone_control",
            "all_pairs",
            "no_plan_use",
        )
        self.use_multihop_probe = arm in (
            "v012_hybrid_multihop_full",
            "v012_unlocked_backbone_control",
            "all_pairs",
            "no_plan_use",
        )
        self.unlock_backbone = arm == "v012_unlocked_backbone_control"
        self.use_gate = arm != "all_pairs"
        self.no_plan_use = arm == "no_plan_use"

        self.v09_sparse_backbone = v09_backbone
        self.base = prediction_cls(v09_backbone, (), ())
        self.features_fn = features_fn
        self.advance_fn = advance_fn
        self.initial_fn = initial_fn

        torch.manual_seed(int(seed) + 7)
        self.rng = np.random.default_rng(int(seed) + 13)

        self.sgd_head = sparse_cls(set(range(30)), hinge_mode=False)
        self.discovered_hinge_blocks = sparse_cls(set(range(30)), hinge_mode=True)
        self.regime_gate_params = RegimeGateParams(30, self.MAX_REGIMES)
        self.regime_slot_memory = RegimeSlotMemory(self.MAX_REGIMES, 30)
        self.neural_residual_transition_head = NeuralResidualTransitionHead(28, 48, 6)

        if self.unlock_backbone:
            for p in self.v09_sparse_backbone.net.parameters():
                p.requires_grad_(True)
            self.v09_sparse_backbone.net.train()

        if self.is_baseline:
            self.sgd_optimizer = torch.optim.Adam(self.sgd_head.parameters(), lr=0.006)
            self.gate_optimizer = torch.optim.Adam(self.regime_gate_params.parameters(), lr=0.22)
            self.joint_optimizer = None
        elif arm == "v012_rollout_feedback_wired":
            params = [
                {"params": list(self.sgd_head.parameters()), "lr": 0.005},
                {"params": list(self.regime_gate_params.parameters()), "lr": 0.08},
                {"params": list(self.discovered_hinge_blocks.parameters()), "lr": 0.003},
            ]
            self.joint_optimizer = torch.optim.Adam(params)
        else:
            params = [
                {"params": list(self.sgd_head.parameters()), "lr": 0.004},
                {"params": list(self.regime_gate_params.parameters()), "lr": 0.06},
                {"params": list(self.discovered_hinge_blocks.parameters()), "lr": 0.002},
                {"params": list(self.regime_slot_memory.parameters()), "lr": 0.003},
            ]
            if self.use_neural_res:
                params.append({"params": list(self.neural_residual_transition_head.parameters()), "lr": 0.002})
            if self.unlock_backbone:
                params.append({"params": list(self.v09_sparse_backbone.net.parameters()), "lr": 0.002})
            self.joint_optimizer = torch.optim.Adam(params)

        self.gamma = np.zeros(6, dtype=np.float32)
        self.driver_axis = np.arange(6, dtype=np.int32)
        self.use_outcome_node = False
        self.node_lut = np.zeros((5, 1025, 6), dtype=np.float32)
        self.gamma_t = torch.zeros(6, dtype=torch.float32)
        self.driver_axis_t = torch.arange(6, dtype=torch.long)
        self.node_lut_t = torch.zeros((5, 1025, 6), dtype=torch.float32)

        self.episodes: List[Dict[str, Any]] = []
        self.discovered_specs: Dict[int, Dict[str, Any]] = {}
        self.anchor_memory: Dict[int, Dict[str, Any]] = {}
        self.regime_records: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self.evaluated_segs: set[Tuple[int, int]] = set()
        self.active_slots: set[int] = set()
        self.events: List[Dict[str, Any]] = []
        self.detected_changepoints: List[int] = []
        self.segments: List[Tuple[int, int]] = [(0, 0)]
        self.current_seg_start = 0
        self.current_regime_id = 0
        self.num_regimes = 1
        self.regime_active_slots: Dict[int, set[int]] = {0: set()}
        self.compositional_regime_id = 0

        self.regime_visits: Dict[int, int] = {s: 0 for s in self.NON_SELF_SLOTS}
        self.regime_tail_err: Dict[int, float] = {s: 0.0 for s in self.NON_SELF_SLOTS}
        self.tentative_specs: Dict[int, Dict[str, Any]] = {}
        self.tentative_counts: Dict[int, Tuple[int, int]] = {}
        self._planned_t1_action: Optional[int] = None
        self._action_queue: List[int] = []
        self.updates = 0

    def _prepare(self, x: np.ndarray, a: np.ndarray, source: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.unlock_backbone:
            with torch.no_grad():
                hx, ax = self.v09_sparse_backbone.tensors(x, a)
                base = self.v09_sparse_backbone.net(hx, ax)[0].cpu().numpy()
        else:
            base, _, _ = self.base.predict(x, a, source)
        target_action = np.asarray(a, dtype=np.int64)
        prior = np.where(np.sum(x[:, 18:23], axis=1) > 0, np.argmax(x[:, 18:23], axis=1), -1)
        route = np.zeros((len(target_action), 30), dtype=np.float32)
        route[np.arange(len(target_action)), target_action] = 1.0
        valid = prior >= 0
        if valid.any():
            route[np.flatnonzero(valid), 5 + 5 * prior[valid] + target_action[valid]] = 1.0
        return base, target_action, route

    def _route_torch(self, h: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        batch = h.shape[0]
        route = h.new_zeros((batch, 30))
        idx = torch.arange(batch, device=h.device)
        route[idx, act] = 1.0
        prev_slice = h[:, 18:23]
        has_prev = prev_slice.sum(dim=1) > 0
        if has_prev.any():
            prior = torch.argmax(prev_slice[has_prev], dim=1)
            v_idx = idx[has_prev]
            route[v_idx, 5 + 5 * prior + act[has_prev]] = 1.0
        return route

    def _lut_lookup_np(self, x_obs: np.ndarray, act_arr: np.ndarray, lut: Optional[np.ndarray] = None) -> np.ndarray:
        table = self.node_lut if lut is None else lut
        if np.all(self.driver_axis == self.driver_axis[0]):
            drv = int(self.driver_axis[0])
            pos = np.clip((x_obs[:, drv] + 2.5) * (1024.0 / 5.0), 0.0, 1023.999).astype(np.float32)
            idx = pos.astype(np.int32)
            frac = (pos - idx)[:, None]
            return ((1.0 - frac) * table[act_arr, idx] + frac * table[act_arr, idx + 1]).astype(np.float32)
        out = np.zeros((len(act_arr), 6), dtype=np.float32)
        for d in range(6):
            drv = int(self.driver_axis[d])
            pos = np.clip((x_obs[:, drv] + 2.5) * (1024.0 / 5.0), 0.0, 1023.999).astype(np.float32)
            idx = pos.astype(np.int32)
            frac = pos - idx
            out[:, d] = (1.0 - frac) * table[act_arr, idx, d] + frac * table[act_arr, idx + 1, d]
        return out

    def _lut_lookup_torch(self, x_obs: torch.Tensor, act_t: torch.Tensor) -> torch.Tensor:
        if torch.all(self.driver_axis_t == self.driver_axis_t[0]):
            drv = int(self.driver_axis_t[0].item())
            pos = torch.clamp((x_obs[:, drv] + 2.5) * (1024.0 / 5.0), 0.0, 1023.999)
            idx = pos.long()
            frac = (pos - idx.to(x_obs.dtype))[:, None]
            g_val = (1.0 - frac) * self.node_lut_t[act_t, idx] + frac * self.node_lut_t[act_t, idx + 1]
            return self.gamma_t[None, :] * x_obs + g_val
        cols = []
        for d in range(6):
            drv = int(self.driver_axis_t[d].item())
            pos = torch.clamp((x_obs[:, drv] + 2.5) * (1024.0 / 5.0), 0.0, 1023.999)
            idx = pos.long()
            frac = pos - idx.to(x_obs.dtype)
            g_d = (1.0 - frac) * self.node_lut_t[act_t, idx, d] + frac * self.node_lut_t[act_t, idx + 1, d]
            cols.append(self.gamma_t[d] * x_obs[:, d] + g_d)
        return torch.stack(cols, dim=1)

    def _node_predict_np(self, x_obs: np.ndarray, act_arr: np.ndarray, base_pred: np.ndarray) -> np.ndarray:
        if not self.use_outcome_node:
            return base_pred
        g_val = self._lut_lookup_np(x_obs, act_arr)
        return (self.gamma[None, :] * x_obs[:, :6] + g_val).astype(np.float32)

    def _compile_lut_for_action(self, bank_x: np.ndarray, bank_r: np.ndarray) -> np.ndarray:
        lut = np.zeros((1025, 6), dtype=np.float32)
        if len(bank_x) == 0:
            return lut
        grid = np.linspace(-2.5, 2.5, 1025, dtype=np.float32)[:, None]
        if np.all(self.driver_axis == self.driver_axis[0]):
            drv = int(self.driver_axis[0])
            xr = bank_x[:, drv][None, :]
            w = np.exp(-0.5 * ((grid - xr) / 0.04) ** 2)
            w /= np.sum(w, axis=1, keepdims=True) + 1e-8
            return (w @ bank_r).astype(np.float32)
        for d in range(6):
            drv = int(self.driver_axis[d])
            xr = bank_x[:, drv][None, :]
            w = np.exp(-0.5 * ((grid - xr) / 0.04) ** 2)
            w /= np.sum(w, axis=1, keepdims=True) + 1e-8
            lut[:, d] = (w @ bank_r[:, d]).astype(np.float32)
        return lut

    def _build_node_bank(self, excl_slots: set[int]) -> None:
        if len(self.episodes) < 4:
            self.use_outcome_node = False
            return
        xs, as_, ys = [], [], []
        for bound in (1.25, 2.5):
            xs.clear()
            as_.clear()
            ys.clear()
            for ep in self.episodes:
                rt = ep["route"]
                x_e = ep["x"]
                mask = np.max(np.abs(x_e[:, :6]), axis=1) <= bound
                for s_ex in excl_slots:
                    mask &= rt[:, s_ex] == 0
                if mask.any():
                    xs.append(x_e[mask, :6])
                    as_.append(ep["a"][mask])
                    ys.append(ep["y"][mask])
            if sum(len(arr) for arr in xs) >= 40:
                break
        if not xs or sum(len(arr) for arr in xs) < 24:
            self.use_outcome_node = False
            return
        X_full = np.concatenate(xs).astype(np.float64)
        A_full = np.concatenate(as_)
        Y_full = np.concatenate(ys).astype(np.float64)
        if len(X_full) > 500:
            sub = np.linspace(0, len(X_full) - 1, 500, dtype=np.int64)
            X, A, Y = X_full[sub], A_full[sub], Y_full[sub]
        else:
            X, A, Y = X_full, A_full, Y_full

        centers = np.linspace(-0.85, 0.85, 11)[None, :]
        rbfs = [
            np.hstack([(A == act)[:, None] * np.exp(-0.5 * ((X[:, k : k + 1] - centers) / 0.14) ** 2) for act in range(5)])
            for k in range(6)
        ]
        act_oh = np.eye(5, dtype=np.float64)[A]
        reg_rbf = 1e-2 * np.eye(56)
        reg_rbf[0, 0] = 0.0
        reg_act = 1e-4 * np.eye(6)
        reg_act[0, 0] = 0.0
        loss_dk = np.full((6, 6), np.inf)
        loss_act = np.zeros(6)
        pred_act, pred_dk = {}, {}
        for d in range(6):
            if np.mean((Y[:, d] - X[:, d]) ** 2) < 1e-5:
                loss_act[d] = 0.0
                loss_dk[d, d] = 0.0
                pred_act[d] = X[:, d].copy()
                pred_dk[(d, d)] = X[:, d].copy()
                continue
            des_a = np.column_stack((X[:, d], act_oh))
            ba = np.linalg.solve(des_a.T @ des_a + reg_act, des_a.T @ Y[:, d])
            pa = des_a @ ba
            keep_a = np.abs(Y[:, d] - pa) <= np.percentile(np.abs(Y[:, d] - pa), 80)
            if keep_a.sum() >= 10:
                ba = np.linalg.solve(des_a[keep_a].T @ des_a[keep_a] + reg_act, des_a[keep_a].T @ Y[keep_a, d])
                pa = des_a @ ba
            pred_act[d] = pa
            sq_a = np.sort((Y[:, d] - pa) ** 2)
            loss_act[d] = float(np.mean(sq_a[: max(1, int(0.80 * len(sq_a)))]))
            for k in range(6):
                if k == d:
                    continue
                des = np.column_stack((X[:, d], rbfs[k]))
                b = np.linalg.solve(des.T @ des + reg_rbf, des.T @ Y[:, d])
                p = des @ b
                sq = np.sort((Y[:, d] - p) ** 2)
                loss_dk[d, k] = float(np.mean(sq[: max(1, int(0.80 * len(sq)))]))
                pred_dk[(d, k)] = p
        rel_gains = np.zeros(6)
        for k in range(6):
            for d in range(6):
                if d != k and loss_act[d] > 1e-4:
                    rel_gains[k] += max(0.0, (loss_act[d] - loss_dk[d, k]) / loss_act[d])
        global_drv = int(np.argmax(rel_gains))
        drv_est = np.full(6, global_drv, dtype=np.int32)
        Y_hat1 = np.zeros_like(Y)
        for d in range(6):
            if np.mean((Y[:, d] - X[:, d]) ** 2) < 1e-5:
                drv_est[d] = d
                Y_hat1[:, d] = X[:, d]
            elif loss_act[d] <= 1e-4:
                drv_est[d] = global_drv
                Y_hat1[:, d] = pred_act[d]
            else:
                best_k = int(np.argmin(loss_dk[d]))
                drv_est[d] = best_k if loss_dk[d, best_k] < 0.50 * loss_act[d] else global_drv
                Y_hat1[:, d] = pred_dk[(d, drv_est[d])]
        inlier = np.max(np.abs(Y - Y_hat1), axis=1) < 0.18
        Xc, Ac, Yc = (X[inlier], A[inlier], Y[inlier]) if inlier.sum() >= 16 else (X, A, Y)
        reg_clean = 1e-3 * np.eye(56)
        reg_clean[0, 0] = 0.0
        for d in range(6):
            if np.mean((Yc[:, d] - Xc[:, d]) ** 2) < 1e-5:
                self.gamma[d] = 1.0
                continue
            k = int(drv_est[d])
            rk = np.exp(-0.5 * ((Xc[:, k : k + 1] - centers) / 0.14) ** 2)
            act_rk = np.hstack([(Ac == act)[:, None] * rk for act in range(5)])
            des = np.column_stack((Xc[:, d], act_rk))
            b = np.linalg.solve(des.T @ des + reg_clean, des.T @ Yc[:, d])
            self.gamma[d] = float(np.clip(b[0], 0.0, 0.98))
        self.driver_axis = drv_est
        self.use_outcome_node = True
        X32 = X_full.astype(np.float32)
        Y32 = Y_full.astype(np.float32)
        G_full = (Y32 - self.gamma[None, :] * X32).astype(np.float32)
        for act in range(5):
            ma = A_full == act
            if not ma.any():
                self.node_lut[act] = 0.0
                continue
            xa = X32[ma]
            ga = G_full[ma]
            if len(xa) > 320:
                idx_a = np.linspace(0, len(xa) - 1, 320, dtype=np.int64)
                xa, ga = xa[idx_a], ga[idx_a]
            lut_tmp = self._compile_lut_for_action(xa, ga)
            res_a = np.max(np.abs(ga - self._lut_lookup_np(xa, np.full(len(xa), act, dtype=np.int64), lut=np.repeat(lut_tmp[None], 5, axis=0))), axis=1)
            keep = res_a < 0.16
            if keep.sum() >= 12:
                lut_tmp = self._compile_lut_for_action(xa[keep], ga[keep])
            self.node_lut[act] = lut_tmp
        self.gamma_t = torch.as_tensor(self.gamma, dtype=torch.float32)
        self.driver_axis_t = torch.as_tensor(self.driver_axis, dtype=torch.long)
        self.node_lut_t = torch.as_tensor(self.node_lut, dtype=torch.float32)

    def _candidate_action_lut(self, tgt_a: int, cand_slot: int) -> np.ndarray:
        excl = self.active_slots | {cand_slot}
        xs, ys = [], []
        for ep in self.episodes:
            rt = ep["route"]
            ma = ep["a"] == tgt_a
            if not ma.any():
                continue
            mask = ma & (np.max(np.abs(ep["x"][:, :6]), axis=1) <= 1.25)
            for s_ex in excl:
                mask &= rt[:, s_ex] == 0
            if mask.any():
                xs.append(ep["x"][mask, :6])
                ys.append(ep["y"][mask])
        if not xs:
            return self.node_lut[tgt_a]
        xa = np.concatenate(xs).astype(np.float32)
        ya = np.concatenate(ys).astype(np.float32)
        if len(xa) > 250:
            idx_a = np.linspace(0, len(xa) - 1, 250, dtype=np.int64)
            xa, ya = xa[idx_a], ya[idx_a]
        ga = (ya - self.gamma[None, :] * xa).astype(np.float32)
        lut_tmp = self._compile_lut_for_action(xa, ga)
        res_a = np.max(np.abs(ga - self._lut_lookup_np(xa, np.full(len(xa), tgt_a, dtype=np.int64), lut=np.repeat(lut_tmp[None], 5, axis=0))), axis=1)
        keep = res_a < 0.16
        if keep.sum() >= 12:
            lut_tmp = self._compile_lut_for_action(xa[keep], ga[keep])
        return lut_tmp

    def _ep_node_residual(self, ep: Dict[str, Any], cand_slot: Optional[int] = None, cand_lut: Optional[np.ndarray] = None) -> np.ndarray:
        x6 = ep["x"][:, :6]
        a = ep["a"]
        y = ep["y"]
        if not self.use_outcome_node:
            return ep["y_minus_base"]
        y_node = self.gamma[None, :] * x6 + self._lut_lookup_np(x6, a)
        if cand_slot is not None and cand_lut is not None:
            tgt_a = (cand_slot - 5) % 5
            m_t = a == tgt_a
            if m_t.any():
                g_t = self._lut_lookup_np(x6[m_t], np.zeros(int(m_t.sum()), dtype=np.int64), lut=cand_lut[None])
                y_node[m_t] = (self.gamma[None, :] * x6[m_t] + g_t).astype(np.float32)
        return (y - y_node).astype(np.float32)

    def _segment_episodes(self) -> List[Tuple[int, int]]:
        E = len(self.episodes)
        if E < 16 or not self.use_outcome_node:
            self.segments = [(0, E)]
            return self.segments
        M_visit = np.zeros((E, 20), dtype=np.float64)
        M_spike = np.zeros((E, 20), dtype=np.float64)
        for i, ep in enumerate(self.episodes):
            r_node = self._ep_node_residual(ep)
            rt = ep["route"]
            for j, s in enumerate(self.NON_SELF_SLOTS):
                m = rt[:, s] > 0
                if m.any():
                    M_visit[i, j] = 1.0
                    if float(np.max(np.abs(r_node[m]))) > 0.09:
                        M_spike[i, j] = 1.0

        def _ll(k: np.ndarray, n: np.ndarray) -> np.ndarray:
            p = (k + 0.25) / (n + 0.5)
            return k * np.log(p) + (n - k) * np.log(1.0 - p)

        min_seg = 8
        cps: List[int] = []

        def _recurse(lo: int, hi: int) -> None:
            if hi - lo < 2 * min_seg:
                return
            best_t = -1
            best_score = -1.0
            for t in range(lo + min_seg, hi - min_seg + 1):
                nL = M_visit[lo:t].sum(axis=0)
                kL = M_spike[lo:t].sum(axis=0)
                nR = M_visit[t:hi].sum(axis=0)
                kR = M_spike[t:hi].sum(axis=0)
                valid = (nL >= 3) & (nR >= 3)
                if not valid.any():
                    continue
                glr = np.zeros(20, dtype=np.float64)
                glr[valid] = (
                    _ll(kL[valid], nL[valid])
                    + _ll(kR[valid], nR[valid])
                    - _ll(kL[valid] + kR[valid], nL[valid] + nR[valid])
                )
                score = float(np.sum(np.maximum(0.0, glr - 1.4)) + 0.5 * np.max(glr))
                if score > best_score:
                    best_score = score
                    best_t = t
            if best_score >= 3.4 and best_t > 0:
                cps.append(best_t)
                _recurse(lo, best_t)
                _recurse(best_t, hi)

        _recurse(0, E)
        cps = sorted(set(cps))
        self.detected_changepoints = cps
        bounds = [0] + cps + [E]
        self.segments = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
        return self.segments

    def _update_regime_trackers(self, seg_start: int, reg_idx: int) -> None:
        if seg_start != self.current_seg_start:
            self.current_seg_start = seg_start
            if self.is_baseline:
                with torch.no_grad():
                    self.regime_gate_params.slot_logits[5:].zero_()
        self.current_regime_id = min(reg_idx, self.MAX_REGIMES - 1)
        self.num_regimes = max(self.num_regimes, self.current_regime_id + 1)
        self.regime_active_slots.setdefault(self.current_regime_id, set())
        self.regime_visits = {s: 0 for s in self.NON_SELF_SLOTS}
        self.regime_tail_err = {s: 0.0 for s in self.NON_SELF_SLOTS}
        self.tentative_specs.clear()
        self.tentative_counts.clear()

        seg_eps = self.episodes[seg_start:]
        slot_x: Dict[int, List[np.ndarray]] = {s: [] for s in self.NON_SELF_SLOTS}
        slot_r: Dict[int, List[np.ndarray]] = {s: [] for s in self.NON_SELF_SLOTS}
        for ep in seg_eps:
            r_node = self._ep_node_residual(ep)
            rt = ep["route"]
            for s in self.NON_SELF_SLOTS:
                m = rt[:, s] > 0
                if m.any():
                    self.regime_visits[s] += int(m.sum())
                    slot_x[s].append(ep["x"][m, :6])
                    slot_r[s].append(r_node[m])
        for s in self.NON_SELF_SLOTS:
            if slot_r[s]:
                rr = np.concatenate(slot_r[s], axis=0)
                xx = np.concatenate(slot_x[s], axis=0)
                errs = np.max(np.abs(rr), axis=1)
                self.regime_tail_err[s] = float(np.percentile(errs, 90))
                if s not in self.active_slots and (errs > 0.09).sum() >= 2 and len(xx) >= 4:
                    tspec = _fit_relation(xx, rr, np.full(6, 0.05), min_rows=4, min_active=2, min_inactive=1)
                    if tspec is not None:
                        self.tentative_specs[s] = tspec
                        u = tspec["s_dir"] * xx[:, tspec["k"]]
                        self.tentative_counts[s] = (int((u > tspec["th"] + 0.04).sum()), int((u < tspec["th"] - 0.02).sum()))
            if s in self.discovered_specs and slot_x[s]:
                xx = np.concatenate(slot_x[s], axis=0)
                sp = self.discovered_specs[s]
                u = sp["s_dir"] * xx[:, sp["k"]]
                self.tentative_counts[s] = (int((u > sp["th"] + 0.04).sum()), int((u < sp["th"] - 0.02).sum()))

    def select_action(self, history: np.ndarray, ep_idx: int, t: int) -> int:
        if ep_idx < 6:
            return int(self.rng.integers(5))

        if not self.use_multihop_probe:
            if t == 0:
                self._planned_t1_action = None
                if self.rng.random() < 0.15:
                    return int(self.rng.integers(5))
                best_pair = (int(self.rng.integers(5)), int(self.rng.integers(5)))
                best_score = -1e9
                for a0 in range(5):
                    for a1 in range(5):
                        if a0 == a1:
                            continue
                        s = 5 + 5 * a0 + a1
                        need = 1.0 / (1.0 + 0.15 * self.regime_visits[s])
                        novel = 2.0 * min(self.regime_tail_err[s] / 0.14, 1.5) if s not in self.active_slots else 0.15
                        if self.regime_visits[s] < 10:
                            need += 0.8
                        sc = need + novel + 0.04 * float(self.rng.random())
                        if sc > best_score:
                            best_score = sc
                            best_pair = (a0, a1)
                self._planned_t1_action = best_pair[1]
                return int(best_pair[0])
            if t == 1 and self._planned_t1_action is not None and self.rng.random() > 0.10:
                act = int(self._planned_t1_action)
                self._planned_t1_action = None
                return act
            self._planned_t1_action = None
            if self.rng.random() < 0.15:
                return int(self.rng.integers(5))
            prev_a = int(np.argmax(history[18:23])) if np.sum(history[18:23]) > 0 else -1
            if prev_a < 0:
                return int(self.rng.integers(5))
            best_a = int(self.rng.integers(5))
            best_val = -1e9
            for a in range(5):
                if a == prev_a:
                    continue
                s = 5 + 5 * prev_a + a
                sc = 1.0 / (1.0 + 0.15 * self.regime_visits[s]) + (1.8 * min(self.regime_tail_err[s] / 0.14, 1.5) if s not in self.active_slots else 0.15)
                if sc + 0.04 * float(self.rng.random()) > best_val:
                    best_val = sc
                    best_a = a
            return int(best_a)

        if t == 0:
            self._action_queue = []
        if self._action_queue and self.rng.random() > 0.06:
            return int(self._action_queue.pop(0))
        self._action_queue = []
        if self.rng.random() < 0.12:
            return int(self.rng.integers(5))

        prev_a = int(np.argmax(history[18:23])) if np.sum(history[18:23]) > 0 else -1
        x0 = history[:6].copy()
        drv = int(self.driver_axis[0]) if self.use_outcome_node else 0

        def _slot_value(s: int, obs6: np.ndarray, step_idx: int) -> float:
            vis = self.regime_visits[s]
            need = 1.6 / (1.0 + 0.18 * vis) + (0.9 if vis < 8 else 0.0)
            novel = 2.2 * min(self.regime_tail_err[s] / 0.12, 1.6) if s not in self.active_slots else 0.20
            bnd = 0.0
            spec = self.tentative_specs.get(s) or (self.discovered_specs.get(s) if s not in self.regime_active_slots.get(self.current_regime_id, set()) else None)
            if spec is not None:
                u = float(spec["s_dir"] * obs6[spec["k"]])
                na, ni = self.tentative_counts.get(s, (0, 0))
                if na < 7 and u > spec["th"] + 0.04:
                    bnd += 2.4
                elif ni < 4 and u < spec["th"] - 0.02:
                    bnd += 2.4
                elif abs(u - spec["th"]) < 0.25:
                    bnd += 1.0
            non_drv_mag = float(np.sum(np.abs(obs6)) - abs(obs6[drv]))
            chain_bonus = 0.55 * min(non_drv_mag, 2.5) if step_idx >= 1 else 0.0
            return need + novel + bnd + chain_bonus

        def _step_obs(obs6: np.ndarray, p_a: int, a: int) -> np.ndarray:
            if not self.use_outcome_node:
                return obs6
            nxt = self.gamma * obs6 + self._lut_lookup_np(obs6[None], np.array([a], dtype=np.int64))[0]
            if p_a >= 0 and p_a != a:
                s = 5 + 5 * p_a + a
                if s in self.active_slots:
                    w_s = self.discovered_hinge_blocks.blocks[str(s)].detach().numpy() * 1.65
                    nxt = nxt + _eval_hinge_block(obs6[None], w_s)[0]
                elif s in self.tentative_specs:
                    w_s = _make_hinge_block(self.tentative_specs[s])
                    nxt = nxt + _eval_hinge_block(obs6[None], w_s)[0]
            return np.clip(nxt, -3.5, 3.5).astype(np.float32)

        best_chain: List[int] = [int(self.rng.integers(5)), int(self.rng.integers(5))]
        best_score = -1e9
        rem_steps = 16 - t
        max_len = min(4 if rem_steps >= 4 else rem_steps, 4)
        if max_len <= 1:
            return int(self.rng.integers(5))

        a0_cands = [a for a in range(5) if a != prev_a] if prev_a >= 0 else list(range(5))
        for a0 in a0_cands:
            obs1 = _step_obs(x0, prev_a, a0)
            sc0 = _slot_value(5 + 5 * prev_a + a0, x0, 0) if prev_a >= 0 else 0.25
            for a1 in range(5):
                if a1 == a0:
                    continue
                s1 = 5 + 5 * a0 + a1
                sc1 = sc0 + _slot_value(s1, obs1, 1)
                obs2 = _step_obs(obs1, a0, a1)
                if max_len == 2:
                    tot = sc1 + 0.05 * float(self.rng.random())
                    if tot > best_score:
                        best_score = tot
                        best_chain = [a0, a1]
                    continue
                for a2 in range(5):
                    if a2 == a1:
                        continue
                    s2 = 5 + 5 * a1 + a2
                    sc2 = sc1 + 0.90 * _slot_value(s2, obs2, 2)
                    if max_len >= 4:
                        obs3 = _step_obs(obs2, a1, a2)
                        best_a3 = (a2 + 1) % 5
                        best_sc3 = -1e9
                        for a3 in range(5):
                            if a3 == a2:
                                continue
                            v3 = _slot_value(5 + 5 * a2 + a3, obs3, 3)
                            if v3 > best_sc3:
                                best_sc3 = v3
                                best_a3 = a3
                        tot = sc2 + 0.80 * best_sc3 + 0.05 * float(self.rng.random())
                        if tot > best_score:
                            best_score = tot
                            best_chain = [a0, a1, a2, best_a3]
                    else:
                        tot = sc2 + 0.05 * float(self.rng.random())
                        if tot > best_score:
                            best_score = tot
                            best_chain = [a0, a1, a2]

        self._action_queue = list(best_chain[1:])
        return int(best_chain[0])

    def _grow(self) -> None:
        if len(self.episodes) < 8:
            return
        self._build_node_bank(set(self.active_slots))
        if not self.use_outcome_node:
            return

        segments = self._segment_episodes()
        last_seg = segments[-1]
        self._update_regime_trackers(last_seg[0], len(segments) - 1)

        eval_segments: List[Tuple[int, int, int]] = []
        for r_idx, (a_idx, b_idx) in enumerate(segments):
            if b_idx - a_idx < 8:
                continue
            trim_a = a_idx + 1 if (a_idx > 0 and b_idx - a_idx >= 12) else a_idx
            seg_key = (trim_a, b_idx)
            if b_idx >= len(self.episodes) - 16 or seg_key not in self.evaluated_segs:
                eval_segments.append((r_idx, trim_a, b_idx))
        if not eval_segments and segments:
            a_idx, b_idx = segments[-1]
            if b_idx - a_idx >= 6:
                eval_segments.append((len(segments) - 1, a_idx, b_idx))
        E = len(self.episodes)
        if E >= 16:
            win_lo = max(0, E - 16)
            if all(win_lo != sa for _, sa, sb in eval_segments if sb == E):
                eval_segments.append((min(len(segments) - 1, self.MAX_REGIMES - 1), win_lo, E))

        for reg_idx, seg_a, seg_b in eval_segments:
            reg_id = min(reg_idx, self.MAX_REGIMES - 1)
            seg_eps = self.episodes[seg_a:seg_b]
            fit_eps = [ep for i, ep in enumerate(seg_eps) if i % 3 != 2]
            hold_eps = [ep for i, ep in enumerate(seg_eps) if i % 3 == 2]
            if len(fit_eps) < 3 or len(hold_eps) < 2:
                continue

            for s in self.NON_SELF_SLOTS:
                fe = [ep for ep in fit_eps if np.any(ep["route"][:, s] > 0)]
                he = [ep for ep in hold_eps if np.any(ep["route"][:, s] > 0)]
                nf = sum(int((ep["route"][:, s] > 0).sum()) for ep in fe)
                nh = sum(int((ep["route"][:, s] > 0).sum()) for ep in he)
                if not self.use_gate:
                    if nf >= 2:
                        fx = np.concatenate([ep["x"][ep["route"][:, s] > 0] for ep in fe], axis=0)
                        fy = np.concatenate([self._ep_node_residual(ep)[ep["route"][:, s] > 0] for ep in fe], axis=0)
                        spec = _fit_relation(fx[:, :6], fy, np.full(6, 0.04), min_rows=2, min_active=1, min_inactive=0)
                        w = _make_hinge_block(spec) if spec is not None else np.zeros((19, 6), dtype=np.float32)
                        if spec is None:
                            w[0, :] = np.mean(fy, axis=0)
                        self.events.append({"at": E, "slot": int(s), "seg": [int(seg_a), int(seg_b)], "approved": True, "spec": spec})
                        self.active_slots.add(s)
                        if spec is not None:
                            self.discovered_specs[s] = dict(spec)
                        with torch.no_grad():
                            self.discovered_hinge_blocks.blocks[str(s)].copy_(torch.as_tensor(0.6 * w))
                            self.regime_slot_memory.mem_blocks[reg_id, s].copy_(torch.as_tensor(0.8 * w))
                            self.regime_gate_params.slot_logits[s].fill_(2.5)
                    continue

                if nf < 8 or nh < 4 or len(fe) < 2 or len(he) < 2:
                    continue
                r_pre = np.concatenate([self._ep_node_residual(ep)[ep["route"][:, s] > 0] for ep in fe], axis=0)
                if float(np.max(np.abs(r_pre))) < 0.075:
                    continue

                tgt_a = (s - 5) % 5
                cand_lut = self._candidate_action_lut(tgt_a, s)
                fx = np.concatenate([ep["x"][ep["route"][:, s] > 0] for ep in fe], axis=0)
                fy = np.concatenate([self._ep_node_residual(ep, s, cand_lut)[ep["route"][:, s] > 0] for ep in fe], axis=0)
                spec = _fit_relation(fx[:, :6], fy, np.full(6, 0.04), min_rows=8, min_active=3, min_inactive=2)
                before_f = float(np.mean(fy ** 2))
                event: Dict[str, Any] = {
                    "at": int(E),
                    "slot": int(s),
                    "seg": [int(seg_a), int(seg_b)],
                    "fit_rows": int(nf),
                    "hold_rows": int(nh),
                    "before": before_f,
                    "approved": False,
                    "spec": spec,
                }
                if spec is not None:
                    w = _make_hinge_block(spec)
                    fp = _eval_hinge_block(fx[:, :6], w)
                    after_f = float(np.mean((fy - fp) ** 2))
                    hx = np.concatenate([ep["x"][ep["route"][:, s] > 0] for ep in he], axis=0)
                    hy = np.concatenate([self._ep_node_residual(ep, s, cand_lut)[ep["route"][:, s] > 0] for ep in he], axis=0)
                    hp = _eval_hinge_block(hx[:, :6], w)
                    hb = float(np.mean(hy ** 2))
                    ha = float(np.mean((hy - hp) ** 2))
                    u_h = spec["s_dir"] * hx[:, spec["k"]]
                    act_h = u_h > spec["th"] + 0.04
                    inact_h = u_h < spec["th"] - 0.02
                    ptp_h = float(np.ptp(u_h[act_h])) if act_h.sum() >= 2 else 0.0
                    support = bool(act_h.sum() >= 2 and inact_h.sum() >= 1 and ptp_h >= 0.13)
                    per_ep_gain = []
                    for ep in he:
                        m = ep["route"][:, s] > 0
                        ey = self._ep_node_residual(ep, s, cand_lut)[m]
                        ep_p = _eval_hinge_block(ep["x"][m, :6], w)
                        per_ep_gain.append(float(np.sum(ey ** 2) - np.sum((ey - ep_p) ** 2)))
                    hold_r2 = (hb - ha) / max(hb, 1e-8)
                    approved = bool(
                        support
                        and (hb - ha > max(0.001, 0.68 * hb))
                        and (sum(g > 0.0 for g in per_ep_gain) >= 2)
                        and (min(per_ep_gain) > -0.003)
                    )
                    event.update(after=after_f, hold_before=hb, hold_after=ha, hold_r2=float(hold_r2), hold_support=support, approved=approved)
                    if approved:
                        self.active_slots.add(s)
                        self.regime_active_slots.setdefault(reg_id, set()).add(s)
                        rec = {"w": w.copy(), "spec": dict(spec), "hold_r2": float(hold_r2), "hold_rows": int(nh)}
                        if self.use_regime_memory:
                            prev_r = self.regime_records.get((reg_id, s))
                            if prev_r is None or (rec["hold_r2"], rec["hold_rows"]) > (prev_r["hold_r2"], prev_r["hold_rows"]):
                                self.regime_records[(reg_id, s)] = rec
                            prev_m = self.anchor_memory.get(s)
                            if prev_m is None or (rec["hold_r2"], rec["hold_rows"]) > (prev_m["hold_r2"], prev_m["hold_rows"]):
                                self.anchor_memory[s] = rec
                            chosen = self.anchor_memory[s]
                            self.discovered_specs[s] = dict(chosen["spec"])
                            with torch.no_grad():
                                self.discovered_hinge_blocks.blocks[str(s)].copy_(torch.as_tensor(0.6 * chosen["w"]))
                                self.regime_slot_memory.mem_blocks[reg_id, s].copy_(torch.as_tensor(0.8 * self.regime_records[(reg_id, s)]["w"]))
                                if self.regime_gate_params.slot_logits[s].item() < 1.5:
                                    self.regime_gate_params.slot_logits[s].fill_(2.5)
                            best_reg = max(self.regime_active_slots.keys(), key=lambda r: (len(self.regime_active_slots[r]), r))
                            self.compositional_regime_id = int(best_reg)
                        else:
                            prev_m = self.anchor_memory.get(s)
                            if prev_m is None or (rec["hold_r2"], rec["hold_rows"]) > (prev_m["hold_r2"], prev_m["hold_rows"]):
                                self.anchor_memory[s] = rec
                            chosen = self.anchor_memory[s]
                            self.discovered_specs[s] = dict(chosen["spec"])
                            with torch.no_grad():
                                self.discovered_hinge_blocks.blocks[str(s)].copy_(torch.as_tensor(chosen["w"]))
                                if self.regime_gate_params.slot_logits[s].item() < 1.5:
                                    self.regime_gate_params.slot_logits[s].fill_(2.5)
                self.events.append(event)
            if seg_b < E - 16:
                self.evaluated_segs.add((seg_a, seg_b))

    def _active_mask_torch(self) -> torch.Tensor:
        mask = torch.zeros(30, dtype=torch.float32)
        for s in self.active_slots:
            mask[s] = 1.0
        return mask

    def _forward_step_torch(
        self,
        h_t: torch.Tensor,
        a_t: torch.Tensor,
        route_t: torch.Tensor,
        regime_probs: torch.Tensor,
        active_mask: torch.Tensor,
        apply_corrections: bool = True,
    ) -> torch.Tensor:
        if self.unlock_backbone:
            base_pred, _, _ = self.v09_sparse_backbone.net(h_t, a_t)
        elif self.use_outcome_node:
            base_pred = self._lut_lookup_torch(h_t[:, :6], a_t)
        else:
            with torch.no_grad():
                base_pred, _, _ = self.v09_sparse_backbone.net(h_t, a_t)

        if not apply_corrections:
            return base_pred

        f_t = _features_torch(h_t)
        g = self.regime_gate_params.gates()
        gated_rel_route = route_t * (g * active_mask)[None, :]
        hinge_corr = self.discovered_hinge_blocks(f_t, gated_rel_route)
        sgd_scale = torch.cat((0.5 + 0.5 * g[:5], torch.ones(25, dtype=g.dtype, device=g.device)))
        sgd_corr = self.sgd_head(f_t, route_t * sgd_scale[None, :])
        out = base_pred + hinge_corr + 0.25 * sgd_corr
        if self.use_regime_memory:
            mem_corr = self.regime_slot_memory(f_t, gated_rel_route, regime_probs)
            out = out + mem_corr
        if self.use_neural_res:
            a_oh = F.one_hot(a_t, 5).to(h_t.dtype)
            nn_in = torch.cat((h_t[:, :6], h_t[:, :6] - h_t[:, 6:12], a_oh, h_t[:, 18:23], base_pred), dim=-1)
            out = out + self.neural_residual_transition_head(nn_in)
        return out

    def _regime_probs_for_id(self, reg_id: int) -> torch.Tensor:
        probs = torch.zeros(self.MAX_REGIMES, dtype=torch.float32)
        r = min(max(0, int(reg_id)), self.MAX_REGIMES - 1)
        probs[r] = 1.0
        soft = self.regime_gate_params.default_regime_probs(self.num_regimes)
        return 0.85 * probs + 0.15 * soft

    def _infer_trajectory_regime_probs(self, x: np.ndarray, a: np.ndarray) -> torch.Tensor:
        if (not self.use_regime_memory) or len(x) < 8 or not self.use_outcome_node:
            return self._regime_probs_for_id(self.compositional_regime_id)
        if float(np.max(np.abs(x[1:, 6:12] - x[:-1, :6]))) > 1e-4:
            return self._regime_probs_for_id(self.compositional_regime_id)
        x_obs_prev = x[:-1, :6]
        a_prev = a[:-1]
        y_next = x[1:, :6]
        prior_prev = np.where(np.sum(x[:-1, 18:23], axis=1) > 0, np.argmax(x[:-1, 18:23], axis=1), -1)
        route_prev = np.zeros((len(a_prev), 30), dtype=np.float32)
        valid = prior_prev >= 0
        if valid.any():
            route_prev[np.flatnonzero(valid), 5 + 5 * prior_prev[valid] + a_prev[valid]] = 1.0
        base_np = self._node_predict_np(x_obs_prev, a_prev, x_obs_prev)
        res_np = y_next - base_np
        n_r = max(1, min(self.num_regimes, self.MAX_REGIMES))
        scores = np.zeros(n_r, dtype=np.float32)
        f_np = self.features_fn(x[:-1]).astype(np.float32)
        f_t = torch.as_tensor(f_np, dtype=torch.float32)
        g = self.regime_gate_params.gates().detach()
        active_m = self._active_mask_torch()
        rt_t = torch.as_tensor(route_prev, dtype=torch.float32) * (g * active_m)[None, :]
        for r in range(n_r):
            rp = torch.zeros(self.MAX_REGIMES, dtype=torch.float32)
            rp[r] = 1.0
            pred_r = (self.discovered_hinge_blocks(f_t, rt_t) + self.regime_slot_memory(f_t, rt_t, rp)).detach().numpy()
            mse_r = float(np.mean((res_np - pred_r) ** 2))
            scores[r] = -mse_r / 0.005
        scores = scores - np.max(scores)
        p_np = np.exp(scores)
        p_np = p_np / max(float(np.sum(p_np)), 1e-8)
        out = torch.zeros(self.MAX_REGIMES, dtype=torch.float32)
        out[:n_r] = torch.as_tensor(p_np, dtype=torch.float32)
        soft = self.regime_gate_params.default_regime_probs(self.num_regimes)
        return 0.90 * out + 0.10 * soft

    def _train_joint_step(self, sample_pool: List[Tuple[int, Dict[str, Any]]], n_1step: int, n_unroll: int) -> None:
        if not sample_pool or self.joint_optimizer is None:
            return
        active_mask = self._active_mask_torch()
        for _ in range(n_1step):
            b_h, b_a, b_y, b_r, b_reg = [], [], [], [], []
            for _j in range(24):
                reg_id, ep = sample_pool[int(self.rng.integers(len(sample_pool)))]
                idx = int(self.rng.integers(len(ep["a"])))
                b_h.append(ep["x"][idx])
                b_a.append(ep["a"][idx])
                b_y.append(ep["y"][idx])
                b_r.append(ep["route"][idx])
                b_reg.append(reg_id)
            h_t = torch.as_tensor(np.asarray(b_h), dtype=torch.float32)
            a_t = torch.as_tensor(np.asarray(b_a), dtype=torch.long)
            y_t = torch.as_tensor(np.asarray(b_y), dtype=torch.float32)
            rt_t = torch.as_tensor(np.asarray(b_r), dtype=torch.float32)
            if self.use_regime_memory:
                rp_t = torch.stack([self._regime_probs_for_id(r) for r in b_reg], dim=0)
            else:
                rp_t = self._regime_probs_for_id(0)
            pred = self._forward_step_torch(h_t, a_t, rt_t, rp_t, active_mask)
            loss = (pred - y_t).square().mean()
            if self.use_neural_res:
                loss = loss + 1e-4 * sum(p.square().mean() for p in self.neural_residual_transition_head.parameters())
            self.joint_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.joint_optimizer.step()
            self.updates += 1

        if self.use_unrolled_loss and len(sample_pool) >= 2:
            K = 5
            for _ in range(n_unroll):
                b_h0, b_seqs, b_ys, b_reg = [], [], [], []
                for _j in range(12):
                    reg_id, ep = sample_pool[int(self.rng.integers(len(sample_pool)))]
                    L = len(ep["a"])
                    t0 = int(self.rng.integers(max(1, L - K + 1)))
                    b_h0.append(ep["x"][t0])
                    b_seqs.append(ep["a"][t0 : t0 + K])
                    b_ys.append(ep["y"][t0 : t0 + K])
                    b_reg.append(reg_id)
                h_cur = torch.as_tensor(np.asarray(b_h0), dtype=torch.float32)
                seq_t = torch.as_tensor(np.asarray(b_seqs), dtype=torch.long)
                ys_t = torch.as_tensor(np.asarray(b_ys), dtype=torch.float32)
                rp_t = torch.stack([self._regime_probs_for_id(r) for r in b_reg], dim=0)
                loss = h_cur.new_tensor(0.0)
                for k_idx in range(K):
                    act_k = seq_t[:, k_idx]
                    rt_k = self._route_torch(h_cur, act_k)
                    pred_k = self._forward_step_torch(h_cur, act_k, rt_k, rp_t, active_mask)
                    loss = loss + (pred_k - ys_t[:, k_idx]).square().mean()
                    h_cur = _advance_torch(h_cur, act_k, pred_k)
                loss = loss / float(K)
                self.joint_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.joint_optimizer.step()
                self.updates += 1

    def observe(self, obs_ep: Any) -> None:
        h = self.initial_fn(obs_ep.x0.copy())
        hs = []
        for act, nxt in zip(obs_ep.actions, obs_ep.outcomes):
            hs.append(h)
            h = self.advance_fn(h, int(act), nxt)
        x = np.stack(hs, axis=0).astype(np.float32)
        a = np.asarray(obs_ep.actions, dtype=np.int64)
        y = np.asarray(obs_ep.outcomes, dtype=np.float32)
        source = np.roll(a, 1)
        source[0] = -1
        base, _, route = self._prepare(x, a, source)
        self.episodes.append(
            {
                "id": int(obs_ep.index),
                "x": x,
                "a": a,
                "y": y,
                "y_minus_base": (y - base).astype(np.float32),
                "route": route,
            }
        )

        if len(self.episodes) >= 8 and (len(self.episodes) % 4 == 0 or len(self.episodes) == 144):
            self._grow()

        if self.is_baseline:
            pool = self.episodes[self.current_seg_start :] if len(self.episodes) - self.current_seg_start >= 4 else self.episodes[-8:]
            recent = pool[-6:]
            for _ in range(6):
                rows = []
                for j in range(32):
                    choices = recent if j < 16 else pool
                    ep = choices[int(self.rng.integers(len(choices)))]
                    idx = int(self.rng.integers(len(ep["a"])))
                    rows.append((ep["x"][idx], ep["y_minus_base"][idx], ep["route"][idx]))
                bx, by, br = map(np.asarray, zip(*rows))
                f_t = torch.as_tensor(self.features_fn(bx), dtype=torch.float32)
                br_t = torch.as_tensor(br, dtype=torch.float32)
                by_t = torch.as_tensor(by, dtype=torch.float32)
                loss = (self.sgd_head(f_t, br_t) - by_t).square().mean()
                self.sgd_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.sgd_head.parameters(), 3.0)
                self.sgd_optimizer.step()
                self.updates += 1
            if self.active_slots and self.use_outcome_node:
                gate_eps = self.episodes[max(self.current_seg_start, len(self.episodes) - 8) :]
                if gate_eps:
                    gr_list, g_slot_preds = [], []
                    active_sorted = sorted(self.active_slots)
                    for ep in gate_eps:
                        r_node = self._ep_node_residual(ep)
                        rt = ep["route"]
                        sp_mat = np.zeros((len(r_node), 30, 6), dtype=np.float32)
                        for s in active_sorted:
                            m = rt[:, s] > 0
                            if m.any():
                                w_s = self.discovered_hinge_blocks.blocks[str(s)].detach().numpy()
                                sp_mat[m, s, :] = _eval_hinge_block(ep["x"][m, :6], w_s)
                        gr_list.append(r_node)
                        g_slot_preds.append(sp_mat)
                    res_t = torch.as_tensor(np.concatenate(gr_list, axis=0), dtype=torch.float32)
                    sp_t = torch.as_tensor(np.concatenate(g_slot_preds, axis=0), dtype=torch.float32)
                    for _ in range(6):
                        g = self.regime_gate_params.gates()
                        pred_g = torch.einsum("s,nsd->nd", g, sp_t)
                        g_loss = (pred_g - res_t).square().mean() + 1e-3 * (self.regime_gate_params.regime_prior - g).square().mean()
                        self.gate_optimizer.zero_grad(set_to_none=True)
                        g_loss.backward()
                        self.gate_optimizer.step()
            return

        if len(self.episodes) % 3 == 0 or len(self.episodes) == 144:
            pool_eps = self.episodes[self.current_seg_start :]
            if len(pool_eps) < 4:
                pool_eps = self.episodes[-8:]
            sample_pool = [(self.current_regime_id, ep) for ep in pool_eps]
            self._train_joint_step(sample_pool, n_1step=2, n_unroll=2 if self.use_unrolled_loss else 0)

    def finalize_for_eval(self) -> None:
        if self.is_baseline:
            for s, chosen in self.anchor_memory.items():
                self.active_slots.add(s)
                self.discovered_specs[s] = dict(chosen["spec"])
                with torch.no_grad():
                    self.discovered_hinge_blocks.blocks[str(s)].copy_(torch.as_tensor(chosen["w"]))
            return

        if self.use_regime_memory:
            comp_r = self.compositional_regime_id
            for s, chosen in self.anchor_memory.items():
                self.active_slots.add(s)
                self.discovered_specs[s] = dict(chosen["spec"])
                with torch.no_grad():
                    self.discovered_hinge_blocks.blocks[str(s)].copy_(torch.as_tensor(0.6 * chosen["w"]))
                    if float(self.regime_slot_memory.mem_blocks[comp_r, s].abs().sum()) < 1e-6:
                        self.regime_slot_memory.mem_blocks[comp_r, s].copy_(torch.as_tensor(0.8 * chosen["w"]))
                    if self.regime_gate_params.slot_logits[s].item() < 2.0:
                        self.regime_gate_params.slot_logits[s].fill_(3.0)
            with torch.no_grad():
                self.regime_gate_params.regime_logits.zero_()
                self.regime_gate_params.regime_logits[comp_r] = 4.0
                self.regime_slot_memory.slot_scale.fill_(0.0)
        else:
            for s, chosen in self.anchor_memory.items():
                self.active_slots.add(s)
                self.discovered_specs[s] = dict(chosen["spec"])
                with torch.no_grad():
                    self.discovered_hinge_blocks.blocks[str(s)].copy_(torch.as_tensor(chosen["w"]))
                    if self.regime_gate_params.slot_logits[s].item() < 2.0:
                        self.regime_gate_params.slot_logits[s].fill_(3.0)

        multi_pool: List[Tuple[int, Dict[str, Any]]] = []
        for r_idx, (a_idx, b_idx) in enumerate(self.segments):
            r_id = min(r_idx, self.MAX_REGIMES - 1)
            for ep in self.episodes[a_idx:b_idx]:
                multi_pool.append((r_id, ep))
        if not multi_pool:
            multi_pool = [(0, ep) for ep in self.episodes]
        self._train_joint_step(multi_pool, n_1step=10, n_unroll=18 if self.use_unrolled_loss else 0)

    @torch.no_grad()
    def predict_batch(self, x: np.ndarray, a: np.ndarray, source: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.is_baseline:
            base, target, route = self._prepare(x, a, source)
            n_corr = self._node_predict_np(x[:, :6], np.asarray(a, dtype=np.int64), base)
            rel_route = np.zeros_like(route)
            for s in self.active_slots:
                rel_route[:, s] = route[:, s]
            f_t = torch.as_tensor(self.features_fn(x), dtype=torch.float32)
            rr_t = torch.as_tensor(rel_route, dtype=torch.float32)
            rel_corr = (self.discovered_hinge_blocks(f_t, rr_t) - self.discovered_hinge_blocks.bias).numpy()
            return (n_corr + rel_corr).astype(np.float32), target

        h_t = torch.as_tensor(x, dtype=torch.float32)
        a_t = torch.as_tensor(a, dtype=torch.long)
        rt_t = self._route_torch(h_t, a_t)
        rp_t = self._infer_trajectory_regime_probs(x, np.asarray(a, dtype=np.int64))
        pred = self._forward_step_torch(h_t, a_t, rt_t, rp_t, self._active_mask_torch(), apply_corrections=True)
        return pred.numpy().astype(np.float32), np.asarray(a, dtype=np.int64)

    @torch.no_grad()
    def rollout_batch_histories(self, histories: np.ndarray, seq: np.ndarray, sources: np.ndarray) -> np.ndarray:
        if self.is_baseline:
            h_base = histories.astype(np.float32, copy=True)
            s_cur = np.asarray(sources, dtype=np.int64).copy()
            delta_state = np.zeros((len(seq), 6), dtype=np.float32)
            pred_comp = h_base[:, :6].copy()
            active_list = sorted(self.active_slots)
            for act in seq.T:
                base_pred, s_cur, route_cur = self._prepare(h_base, act, s_cur)
                base_step = self._node_predict_np(h_base[:, :6], act, base_pred)
                x_comp = h_base.copy()
                x_comp[:, :6] += delta_state
                f_comp = torch.as_tensor(self.features_fn(x_comp), dtype=torch.float32)
                rel_route = np.zeros_like(route_cur)
                for s in active_list:
                    rel_route[:, s] = route_cur[:, s]
                rr_t = torch.as_tensor(rel_route, dtype=torch.float32)
                rel_delta = (self.discovered_hinge_blocks(f_comp, rr_t) - self.discovered_hinge_blocks.bias).numpy()
                delta_state = delta_state * self.gamma[None, :] + rel_delta
                pred_comp = (base_step + delta_state).astype(np.float32)
                h_base = self.advance_fn(h_base, act, base_step)
            return pred_comp

        h_cur = torch.as_tensor(histories, dtype=torch.float32)
        seq_t = torch.as_tensor(seq, dtype=torch.long)
        active_mask = self._active_mask_torch()
        rp_t = self._regime_probs_for_id(self.compositional_regime_id)
        pred_comp = h_cur[:, :6]
        apply_corr = not self.no_plan_use
        for k_idx in range(seq_t.shape[1]):
            act_k = seq_t[:, k_idx]
            rt_k = self._route_torch(h_cur, act_k)
            pred_comp = self._forward_step_torch(h_cur, act_k, rt_k, rp_t, active_mask, apply_corrections=apply_corr)
            h_cur = _advance_torch(h_cur, act_k, pred_comp)
        return pred_comp.numpy().astype(np.float32)

    @torch.no_grad()
    def rollout_sequences(self, history: np.ndarray, seq: np.ndarray, source: int = -1) -> np.ndarray:
        histories = np.repeat(history[None], len(seq), axis=0)
        sources = np.full(len(seq), int(source), dtype=np.int64)
        return self.rollout_batch_histories(histories, seq, sources)

    def discovered_slot_list(self) -> List[int]:
        return sorted(
            s
            for s in self.active_slots
            if float(self.discovered_hinge_blocks.blocks[str(s)].detach().norm()) > 1e-6
        )

    def run_perturbation_check(self) -> Dict[str, Any]:
        if self.is_baseline or self.no_plan_use:
            return {"checked": False, "all_passed": True, "modules": {}}
        rng_p = np.random.default_rng(12345)
        x_test = rng_p.uniform(-0.7, 0.7, size=(12, 28)).astype(np.float32)
        x_test[1:, 6:12] = x_test[:-1, :6]
        a_test = np.arange(12, dtype=np.int64) % 5
        for t in range(1, 12):
            x_test[t, 18:23] = 0.0
            x_test[t, 18 + int(a_test[t - 1])] = 1.0
        src_test = np.roll(a_test, 1)
        src_test[0] = -1
        h0 = x_test[0].copy()
        seq_test = np.array([[0, 2, 4], [1, 3, 4], [3, 4, 1], [2, 4, 0]], dtype=np.int64)

        base_pb, _ = self.predict_batch(x_test, a_test, src_test)
        base_ro = self.rollout_sequences(h0, seq_test, -1)

        mod_map: Dict[str, nn.Module] = {
            "sgd_head": self.sgd_head,
            "regime_gate_params": self.regime_gate_params,
            "discovered_hinge_blocks": self.discovered_hinge_blocks,
            "neural_residual_transition_head": self.neural_residual_transition_head,
            "regime_slot_memory": self.regime_slot_memory,
        }
        results: Dict[str, Any] = {}
        all_ok = True
        for m_name, mod in mod_map.items():
            saved = {k: v.detach().clone() for k, v in mod.state_dict().items()}
            with torch.no_grad():
                for p in mod.parameters():
                    p.add_(0.05)
            p_pb, _ = self.predict_batch(x_test, a_test, src_test)
            p_ro = self.rollout_sequences(h0, seq_test, -1)
            pb_diff = float(np.max(np.abs(p_pb - base_pb)))
            ro_diff = float(np.max(np.abs(p_ro - base_ro)))
            with torch.no_grad():
                mod.load_state_dict(saved)
            passed = bool(pb_diff > 1e-6 and ro_diff > 1e-6)
            if not passed:
                all_ok = False
            results[m_name] = {"predict_batch_max_diff": round(pb_diff, 8), "rollout_max_diff": round(ro_diff, 8), "passed": passed}
        return {"checked": True, "all_passed": all_ok, "modules": results}


def _collect_heldout_rollout_episodes(seed: int, baseline_root: Path) -> List[Any]:
    from pm_autonomous.blind_env import BlindEnvSession, assert_seeds_disjoint_from_frozen
    eval_seed = int(seed) + 100003
    assert_seeds_disjoint_from_frozen([eval_seed])
    sess = BlindEnvSession(eval_seed, baseline_root)
    eps = [sess.collect_episode(action_selector=None) for _ in range(sess.total_episodes)]
    return eps[112:128] + eps[-8:]


def _eval_k_step_rollout_mse(learner: BlindMultiHopLearner, heldout_eps: List[Any], initial_fn: Any, advance_fn: Any) -> Dict[str, float]:
    histories_list, sources_list = [], []
    seqs_by_k: Dict[int, List[np.ndarray]] = {k: [] for k in range(1, 6)}
    trues_by_k: Dict[int, List[np.ndarray]] = {k: [] for k in range(1, 6)}
    for ep in heldout_eps:
        h = initial_fn(ep.x0.copy())
        hs = []
        for act, nxt in zip(ep.actions, ep.outcomes):
            hs.append(h)
            h = advance_fn(h, int(act), nxt)
        for t in range(len(ep.actions) - 5):
            histories_list.append(hs[t])
            sources_list.append(int(ep.actions[t - 1]) if t > 0 else -1)
            for k in range(1, 6):
                seqs_by_k[k].append(ep.actions[t : t + k])
                trues_by_k[k].append(ep.outcomes[t + k - 1])
    histories_arr = np.asarray(histories_list, dtype=np.float32)
    sources_arr = np.asarray(sources_list, dtype=np.int64)
    out: Dict[str, float] = {}
    for k in range(1, 6):
        seq_k = np.asarray(seqs_by_k[k], dtype=np.int64)
        true_k = np.asarray(trues_by_k[k], dtype=np.float32)
        pred_k = learner.rollout_batch_histories(histories_arr, seq_k, sources_arr)
        out[str(k)] = round(float(np.mean((pred_k - true_k) ** 2)), 6)
    return out


def _run_arm_seed(
    arm: str,
    seed: int,
    baseline_root: Path,
    frozen_modules: Sequence[str],
    trainable_modules: Sequence[str],
    heldout_eps: List[Any],
    cached_full: Optional[Dict[int, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    from pm_autonomous.blind_env import BlindEnvSession, evaluate_blind_learner
    from track_b_origin.representation import advance, initial
    from track_b_origin.world_model import WorldModel
    from track_b_v05.core import features
    from track_b_v05.planning import Prediction
    from track_b_v101.learner import Sparse

    t0 = time.perf_counter()
    if arm == "no_plan_use" and cached_full is not None and int(seed) in cached_full:
        entry = cached_full[int(seed)]
        learner = entry["learner"]
        mod_audit = copy.deepcopy(entry["mod_audit"])
        contract_ok = bool(entry["contract_ok"])
        pert_check = {"checked": False, "all_passed": True, "modules": {}}
        ckpt_state = copy.deepcopy(entry["ckpt_state"])
        ckpt_state["ablation"] = arm
        k_mse = _eval_k_step_rollout_mse(learner, heldout_eps, initial, advance)
        eval_res = evaluate_blind_learner(
            seed=int(seed),
            baseline_root=baseline_root,
            predict_batch_fn=learner.predict_batch,
            rollout_seq_fn=learner.rollout_sequences,
            discovered_specs=learner.discovered_specs,
            discovered_slots=learner.discovered_slot_list(),
            gate_events=learner.events,
            causal_ablation_hooks=None,
        )
        return {
            "ablation": arm,
            "seed": int(seed),
            "wall_seconds": round(time.perf_counter() - t0, 4),
            "detected_changepoints": list(learner.detected_changepoints),
            "k_step_rollout_mse": k_mse,
            "forward_usage_perturbation": pert_check,
            "eval": eval_res,
            "gradient_ownership_audit": {"contract_satisfied": bool(contract_ok), "modules": mod_audit},
            "checkpoint_state": ckpt_state,
        }

    torch.manual_seed(int(seed))
    v09_backbone = WorldModel("cpu")
    v09_backbone.net.eval()
    for p in v09_backbone.net.parameters():
        p.requires_grad_(False)

    learner = BlindMultiHopLearner(
        arm=arm,
        v09_backbone=v09_backbone,
        seed=int(seed),
        features_fn=features,
        prediction_cls=Prediction,
        sparse_cls=Sparse,
        advance_fn=advance,
        initial_fn=initial,
    )

    mod_objs: Dict[str, nn.Module] = {
        "v09_sparse_backbone": v09_backbone.net,
        "sgd_head": learner.sgd_head,
        "regime_gate_params": learner.regime_gate_params,
        "discovered_hinge_blocks": learner.discovered_hinge_blocks,
        "neural_residual_transition_head": learner.neural_residual_transition_head,
        "regime_slot_memory": learner.regime_slot_memory,
    }
    pre_states = {m: _snapshot_state(mod) for m, mod in mod_objs.items()}

    session = BlindEnvSession(int(seed), baseline_root)
    for _ in range(session.total_episodes):
        obs_ep = session.collect_episode(action_selector=learner.select_action)
        learner.observe(obs_ep)

    learner.finalize_for_eval()
    post_states = {m: _snapshot_state(mod) for m, mod in mod_objs.items()}

    mod_audit = {}
    for m in frozen_modules:
        role = "unlocked_control" if (arm == "v012_unlocked_backbone_control" and m == "v09_sparse_backbone") else "frozen"
        mod_audit[m] = _audit_module(role, pre_states[m], post_states[m])
    for m in trainable_modules:
        mod_audit[m] = _audit_module("trainable", pre_states[m], post_states[m])

    if arm == "v012_unlocked_backbone_control":
        contract_ok = bool(mod_audit["v09_sparse_backbone"]["updated"] and mod_audit["v09_sparse_backbone"]["max_abs_delta"] > 0.0) and all(
            mod_audit[m]["updated"] and mod_audit[m]["max_abs_delta"] > 0.0 for m in trainable_modules
        )
    elif arm in ("v012_hybrid_multihop_full", "all_pairs", "no_plan_use"):
        contract_ok = all((not mod_audit[m]["updated"]) and mod_audit[m]["max_abs_delta"] == 0.0 for m in frozen_modules) and all(
            mod_audit[m]["updated"] and mod_audit[m]["max_abs_delta"] > 0.0 for m in trainable_modules
        )
    else:
        contract_ok = all((not mod_audit[m]["updated"]) and mod_audit[m]["max_abs_delta"] == 0.0 for m in frozen_modules)

    pert_check = learner.run_perturbation_check()
    k_mse = _eval_k_step_rollout_mse(learner, heldout_eps, initial, advance)

    ckpt_state = {
        "ablation": arm,
        "seed": int(seed),
        **{m: copy.deepcopy(mod.state_dict()) for m, mod in mod_objs.items()},
        "gamma": learner.gamma.copy(),
        "driver_axis": learner.driver_axis.copy(),
        "discovered_specs": copy.deepcopy(learner.discovered_specs),
        "detected_changepoints": list(learner.detected_changepoints),
    }

    if arm == "v012_hybrid_multihop_full" and cached_full is not None:
        learner_np = copy.deepcopy(learner)
        learner_np.arm = "no_plan_use"
        learner_np.no_plan_use = True
        cached_full[int(seed)] = {
            "learner": learner_np,
            "mod_audit": copy.deepcopy(mod_audit),
            "contract_ok": bool(contract_ok),
            "ckpt_state": copy.deepcopy(ckpt_state),
        }

    causal_hooks = None
    if arm == "v012_hybrid_multihop_full":
        orig_active = sorted(learner.active_slots)
        orig_blocks = {s: learner.discovered_hinge_blocks.blocks[str(s)].detach().clone() for s in orig_active}
        orig_mem = learner.regime_slot_memory.mem_blocks.detach().clone()

        def _hook_remove() -> None:
            with torch.no_grad():
                for s in orig_active:
                    learner.discovered_hinge_blocks.blocks[str(s)].zero_()
                learner.regime_slot_memory.mem_blocks[:, 5:].zero_()

        def _hook_shuffle() -> None:
            with torch.no_grad():
                for s in range(5, 30):
                    learner.discovered_hinge_blocks.blocks[str(s)].zero_()
                learner.regime_slot_memory.mem_blocks[:, 5:].zero_()
                if orig_active:
                    perm_rng = np.random.default_rng(int(seed) + 391)
                    dests = perm_rng.permutation(list(learner.NON_SELF_SLOTS))[: len(orig_active)]
                    learner.active_slots = set(int(d) for d in dests)
                    for s, d in zip(orig_active, dests):
                        learner.discovered_hinge_blocks.blocks[str(int(d))].copy_(orig_blocks[s])
                        learner.regime_slot_memory.mem_blocks[:, int(d)].copy_(orig_mem[:, s])

        causal_hooks = {"remove_discovered_hinges": _hook_remove, "shuffle_discovered_hinges": _hook_shuffle}

    eval_res = evaluate_blind_learner(
        seed=int(seed),
        baseline_root=baseline_root,
        predict_batch_fn=learner.predict_batch,
        rollout_seq_fn=learner.rollout_sequences,
        discovered_specs=learner.discovered_specs,
        discovered_slots=learner.discovered_slot_list(),
        gate_events=learner.events,
        causal_ablation_hooks=causal_hooks,
    )

    return {
        "ablation": arm,
        "seed": int(seed),
        "wall_seconds": round(time.perf_counter() - t0, 4),
        "detected_changepoints": list(learner.detected_changepoints),
        "k_step_rollout_mse": k_mse,
        "forward_usage_perturbation": pert_check,
        "eval": eval_res,
        "gradient_ownership_audit": {"contract_satisfied": bool(contract_ok), "modules": mod_audit},
        "checkpoint_state": ckpt_state,
    }


def _aggregate_arm(
    arm: str,
    rows: List[Dict[str, Any]],
    frozen_modules: Sequence[str],
    trainable_modules: Sequence[str],
) -> Dict[str, Any]:
    def _mean(vals: List[float]) -> float:
        return round(float(sum(vals) / max(1, len(vals))), 6)

    disc = [r["eval"]["discovery"] for r in rows]
    plan = [r["eval"]["planning"] for r in rows]
    mses = [float(r["eval"]["mean_eval_mse"]) for r in rows]
    k_mse_mean = {str(k): _mean([float(r["k_step_rollout_mse"][str(k)]) for r in rows]) for k in range(1, 6)}

    a_recalls = [1.0 if "A" in d["matched_names"] else 0.0 for d in disc]
    chain_names = {"A", "B", "B_mid", "C", "B_branch", "D_conv"}
    chain_recalls = [len(set(d["matched_names"]) & chain_names) / 6.0 for d in disc]

    arm_contract_satisfied = all(r["gradient_ownership_audit"]["contract_satisfied"] for r in rows)
    arm_modules: Dict[str, Any] = {}
    for mod_name, mod_info in rows[0]["gradient_ownership_audit"]["modules"].items():
        role = mod_info["role"]
        arm_modules[mod_name] = {
            "role": role,
            "pre_sha256": mod_info["pre_sha256"],
            "post_sha256": mod_info["post_sha256"],
            "max_abs_delta": max(float(r["gradient_ownership_audit"]["modules"][mod_name]["max_abs_delta"]) for r in rows),
            "updated": (
                all(r["gradient_ownership_audit"]["modules"][mod_name]["updated"] for r in rows)
                if role in ("trainable", "unlocked_control")
                else any(r["gradient_ownership_audit"]["modules"][mod_name]["updated"] for r in rows)
            ),
        }

    per_seed = []
    for r, ar, cr in zip(rows, a_recalls, chain_recalls):
        d = r["eval"]["discovery"]
        p = r["eval"]["planning"]
        per_seed.append(
            {
                "seed": r["seed"],
                "recall": d["recall"],
                "precision": d["precision"],
                "non_old_recall": d["non_old_recall"],
                "A_recall": ar,
                "chain_recall": round(cr, 4),
                "slot_recall": d["slot_recall"],
                "slot_precision": d["slot_precision"],
                "matched_names": d["matched_names"],
                "false_slot_approvals": d["false_slot_approvals"],
                "false_slot_approval_rate": d["false_slot_approval_rate"],
                "null_candidate_fp_rate": d["null_candidate_fp_rate"],
                "eligible_success_rate": p["eligible_success_rate"],
                "eligible_successes": p["eligible_successes"],
                "eligible_plans": p["eligible_plans"],
                "mean_eligible_error": p["mean_eligible_error"],
                "mean_eligible_oracle_gap": p["mean_eligible_oracle_gap"],
                "unreachable_false_positives": p["unreachable_false_positives"],
                "mean_eval_mse": r["eval"]["mean_eval_mse"],
                "k_step_rollout_mse": r["k_step_rollout_mse"],
                "forward_usage_perturbation_passed": r["forward_usage_perturbation"]["all_passed"],
                "detected_changepoints": r["detected_changepoints"],
                "causal_interventions": r["eval"].get("causal_interventions", {}),
                "wall_seconds": r["wall_seconds"],
                "contract_satisfied": r["gradient_ownership_audit"]["contract_satisfied"],
            }
        )

    out: Dict[str, Any] = {
        "ablation": arm,
        "seeds": len(rows),
        "mean_recall": _mean([float(d["recall"]) for d in disc]),
        "mean_precision": _mean([float(d["precision"]) for d in disc]),
        "mean_non_old_recall": _mean([float(d["non_old_recall"]) for d in disc]),
        "mean_A_recall": _mean(a_recalls),
        "mean_chain_recall": _mean(chain_recalls),
        "mean_slot_recall": _mean([float(d["slot_recall"]) for d in disc]),
        "mean_slot_precision": _mean([float(d["slot_precision"]) for d in disc]),
        "mean_false_slot_approval_rate": _mean([float(d["false_slot_approval_rate"]) for d in disc]),
        "mean_null_candidate_fp_rate": _mean([float(d["null_candidate_fp_rate"]) for d in disc]),
        "total_false_slot_approvals": int(sum(int(d["false_slot_approvals"]) for d in disc)),
        "total_wrong_approvals": int(sum(int(d["wrong_approvals"]) for d in disc)),
        "mean_eligible_success_rate": _mean([float(p["eligible_success_rate"]) for p in plan]),
        "mean_eligible_error": _mean([float(p["mean_eligible_error"]) for p in plan]),
        "mean_eligible_oracle_gap": _mean([float(p["mean_eligible_oracle_gap"]) for p in plan]),
        "total_unreachable_false_positives": int(sum(int(p["unreachable_false_positives"]) for p in plan)),
        "mean_eval_mse": _mean(mses),
        "k_step_rollout_mse": k_mse_mean,
        "forward_usage_perturbation_all_passed": all(r["forward_usage_perturbation"]["all_passed"] for r in rows),
        "mean_changepoints_detected": _mean([float(len(r["detected_changepoints"])) for r in rows]),
        "mean_wall_seconds": _mean([float(r["wall_seconds"]) for r in rows]),
        "gradient_ownership_audit": {"contract_satisfied": bool(arm_contract_satisfied), "modules": arm_modules},
        "per_seed": per_seed,
    }
    if all(r["eval"].get("causal_interventions") for r in rows):
        rem_rates, shuf_rates, rem_errs, shuf_errs = [], [], [], []
        for r in rows:
            ci = r["eval"]["causal_interventions"]
            rem = ci["remove_discovered_hinges"]
            shuf = ci["shuffle_discovered_hinges"]
            rem_rates.append(float(rem["eligible_successes"]) / max(1, int(rem["eligible_total"])))
            shuf_rates.append(float(shuf["eligible_successes"]) / max(1, int(shuf["eligible_total"])))
            rem_errs.append(float(rem["mean_eligible_error"]))
            shuf_errs.append(float(shuf["mean_eligible_error"]))
        out["causal_remove_eligible_success_rate"] = _mean(rem_rates)
        out["causal_remove_mean_eligible_error"] = _mean(rem_errs)
        out["causal_shuffle_eligible_success_rate"] = _mean(shuf_rates)
        out["causal_shuffle_mean_eligible_error"] = _mean(shuf_errs)
    return out


def main() -> None:
    if len(sys.argv) < 4:
        raise RuntimeError("Usage: script.py <INPUT.json> <expected_input_sha256> <artifacts_dir>")
    input_path = Path(sys.argv[1])
    expected_sha256 = sys.argv[2].strip()
    artifacts_dir = Path(sys.argv[3])
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    raw_bytes = input_path.read_bytes()
    actual_sha256 = _sha256_bytes(raw_bytes)
    if actual_sha256 != expected_sha256:
        raise RuntimeError(f"INPUT_SHA256_MISMATCH: expected={expected_sha256} actual={actual_sha256}")

    input_data = json.loads(raw_bytes.decode("utf-8"))
    baseline_root = Path(input_data["baseline_root"])
    _ensure_baseline_path(baseline_root)

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    from pm_autonomous.blind_env import assert_seeds_disjoint_from_frozen

    dev_seeds = [int(s) for s in input_data["dev_seeds"]]
    excluded = {int(s) for s in input_data.get("excluded_confirmation_seeds", [])}
    assert_seeds_disjoint_from_frozen(dev_seeds)
    if any(s in excluded for s in dev_seeds):
        raise RuntimeError("FORBIDDEN_OPERATION:dev_seed_overlaps_excluded_confirmation_seed")

    contract = input_data["gradient_ownership_contract"]
    frozen_modules = list(contract["frozen_modules"])
    trainable_modules = list(contract["trainable_modules"])

    ablations_order = (
        "cycle5_v011_baseline",
        "v012_rollout_feedback_wired",
        "v012_per_regime_memory_unrolled",
        "v012_hybrid_multihop_full",
        "v012_unlocked_backbone_control",
        "all_pairs",
        "no_plan_use",
    )

    heldout_by_seed = {seed: _collect_heldout_rollout_episodes(seed, baseline_root) for seed in dev_seeds}
    cached_full: Dict[int, Dict[str, Any]] = {}
    all_results: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ablations_order}
    checkpoint_manifest: Dict[str, str] = {}
    raw_artifacts: Dict[str, str] = {}

    t_total = time.perf_counter()
    for arm in ablations_order:
        for seed in dev_seeds:
            res = _run_arm_seed(
                arm,
                seed,
                baseline_root,
                frozen_modules,
                trainable_modules,
                heldout_by_seed[seed],
                cached_full=cached_full,
            )

            ckpt_state = res.pop("checkpoint_state")
            ckpt_name = f"ckpt_seed_{seed}_{arm}.pt"
            ckpt_path = artifacts_dir / ckpt_name
            torch.save(ckpt_state, ckpt_path)
            checkpoint_manifest[ckpt_name] = _sha256_file(ckpt_path)
            raw_artifacts[ckpt_name] = str(ckpt_path)

            json_name = f"seed_{seed}_{arm}.json"
            json_path = artifacts_dir / json_name
            json_path.write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")
            checkpoint_manifest[json_name] = _sha256_file(json_path)
            raw_artifacts[json_name] = str(json_path)

            all_results[arm].append(res)

    ablation_summaries = {
        arm: _aggregate_arm(arm, all_results[arm], frozen_modules, trainable_modules)
        for arm in ablations_order
    }

    primary_arm = ablation_summaries["v012_hybrid_multihop_full"]
    primary_metrics = dict(primary_arm)
    primary_metrics.pop("per_seed", None)
    primary_metrics.pop("gradient_ownership_audit", None)
    primary_metrics["wall_seconds_total"] = round(time.perf_counter() - t_total, 4)
    primary_metrics["delta_recall_vs_cycle5"] = round(
        primary_arm["mean_recall"] - ablation_summaries["cycle5_v011_baseline"]["mean_recall"], 6
    )
    primary_metrics["delta_planning_vs_cycle5"] = round(
        primary_arm["mean_eligible_success_rate"] - ablation_summaries["cycle5_v011_baseline"]["mean_eligible_success_rate"], 6
    )

    output = {
        "input_sha256": actual_sha256,
        "metrics": primary_metrics,
        "ablations": ablation_summaries,
        "gradient_ownership_audit": primary_arm["gradient_ownership_audit"],
        "checkpoint_manifest": checkpoint_manifest,
        "raw_artifacts": raw_artifacts,
    }
    print(json.dumps(output, separators=(",", ":")))


if __name__ == "__main__":
    main()

CRITICAL: You are NEVER given Executor numerical results. Independently verify invariants (zero oracle leakage, disjoint seeds, gradient_ownership_contract) from raw input JSON and output verdict VERIFIED_RESEARCH or REJECTED.
