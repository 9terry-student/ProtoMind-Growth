You are independent Adversarial ProtoMind Reviewer (P6). You NEVER receive Executor numerical outputs or Director implementation hints. Audit executor_source for oracle leakage, seed contamination, and gradient_ownership_contract compliance, and author an independently implemented Python/NumPy/PyTorch verification script verifying numerical metrics and parameter invariance.
Proposal={"ablations":"Orthogonal 6-arm CPU experiment across 5 fresh disjoint blind dev seeds (5 trained + 1 post-hoc cached): (1) v016_pure_episode_per_regime_additive_latent (full Cycle 10 pivot with all 4 fixes + additive K=5 distilled latent refinement from LatentSlotTransitionModel at res_scale <= 0.14); (2) v016_pure_episode_per_regime_no_latent (all 4 fixes with latent_slot_transition_model frozen); (3) v016_nonoverlapping_only (Fix 1 only: fresh non-overlapping partition rebuild + episode-level purity filtering + anchor_memory[(r, s)] unlock, keeping Cycle 9 node_lut & global active_slots mask, latent_slot_transition_model frozen); (4) v016_nodebank_isolation_only (Fixes 2+3 only: outlier-masked _build_node_bank + early GLR split sensitivity + full regime_active_slots isolation, keeping Cycle 9 seg_entries, latent_slot_transition_model frozen); (5) all_pairs (un-gated negative control, latent_slot_transition_model frozen); (6) no_plan_use_hinges (post-hoc cached causal control disabling non-old compositional hinges on the winning Cycle 10 pivot, plus remove_discovered_hinges and shuffle_discovered_hinges).","authority_id":"PM-USER-20261116-CONTINUOUS-AUTONOMOUS","competing_hypotheses":"H1_CYCLE10_FULL_ISOLATION_AND_PURE_EPISODE_MEMORY: Combining all four structural fixes—(1) fresh non-overlapping partition rebuild per _grow() + episode-level residual exceedance purity filtering + anchor_memory[(r, s)] unlock/upgrade, (2) outlier-masked/leave-slot-out _build_node_bank excluding tentative high-residual-variance slots + min_seg=6 early-window GLR split sensitivity, (3) full per-regime (regime_id, slot) isolation across discovered_hinge_blocks, discovered_specs, anchor_memory, and _cand_lut_cache via regime_active_slots with reduced brittle schedule priors, and (4) complete checkpoint serialization—over the preserved v09_sparse_backbone (frozen) + _lut_lookup_torch + res_scale=0.14 + _fit_hinge_1d + additive K=5 distilled LatentSlotTransitionModel anchor jointly lifts mean_recall > 0.70, mean_A_recall >= 0.80, mean_chain_recall >= 0.65, and mean_eligible_success_rate >= 0.50 at mean_false_slot_approval_rate < 0.05. H2_CYCLE10_NO_LATENT_SUFFICIENT: Once non-overlapping pure-episode memory, outlier-masked _build_node_bank, early GLR sensitivity, and full per-regime isolation are fixed, symbolic hinge discovery + calibrated LUT + res_scale=0.14 achieves the full preregistered bar with latent_slot_transition_model frozen (no K=5 latent refinement needed). H3_NONOVERLAPPING_MEMORY_ONLY_SUFFICIENT: Fixing append-only overlapping seg_entries, episode purity filtering, and anchor unlocking alone suffices without outlier-masked _build_node_bank, early GLR split sensitivity, or full regime_active_slots isolation. H4_NODEBANK_AND_ISOLATION_ONLY_SUFFICIENT: Fixing _build_node_bank early absorption, early GLR sensitivity, and per-regime isolation alone suffices even with Cycle 9's append-only seg_entries. H0_NULL_INCOMPLETE_DISCOVERY: Even with all four fixes and additive K=5 distilled latent refinement, blind 144-episode trajectories fail to clear mean_recall > 0.70 and mean_eligible_success_rate >= 0.50 without oracle boundaries.","controls":"1. all_pairs: un-gated negative control validating statistical gating (must yield mean_false_slot_approval_rate > 0.10). 2. no_plan_use_hinges: post-hoc cached causal control disabling non-old compositional hinges on the winning Cycle 10 pivot during planning and k-step rollouts while preserving node_lut, sgd_head, neural_residual_transition_head, and old slot. 3. remove_discovered_hinges and shuffle_discovered_hinges causal interventions inside evaluate_blind_learner on the primary pivot.","data_split":"Sample 5 fresh disjoint blind dev seeds (>= 10^12) via pm_autonomous.blind_env.generate_disjoint_dev_seeds strictly excluding FROZEN_V101_CONFIRMATION_SEEDS and all prior Cycle 5/6/7/8/9 dev seeds, enforcing eligible_plans >= 1 via suite(seed) inside the harness seed selector ONLY (zero leakage to learners, detectors, or action selectors). Train/probe online per seed across the 144-episode BlindEnvSession schedule at episode_seed_offset=0. Evaluate held-out same-world k=1..5 rollout MSE on BlindEnvSession(seed, baseline_root, episode_seed_offset=500000) under torch.no_grad(), and run post-hoc evaluate_blind_learner plus checkpoint-only inference verification from ckpt_seed_*.pt. FROZEN_V101_CONFIRMATION_SEEDS remain strictly untouched in this dev cycle.","falsifier":"H-V016 is FALSIFIED if any of the following occur across 5 fresh disjoint blind dev seeds (>= 10^12, each pre-filtered in the harness for eligible_plans >= 1): (1) Negative control all_pairs fails validity (mean_false_slot_approval_rate <= 0.10), or any frozen module violates SHA-256 / max_abs_delta invariance (v09_sparse_backbone max_abs_delta != 0.0 in any arm; latent_slot_transition_model max_abs_delta != 0.0 outside v016_pure_episode_per_regime_additive_latent and its post-hoc cached copy no_plan_use_hinges, or == 0.0 inside v016_pure_episode_per_regime_additive_latent), or runtime forward_usage_perturbation checks fail, or checkpoint-only inference from ckpt_seed_*.pt fails to match replay inference; (2) Neither primary Cycle 10 pivot (v016_pure_episode_per_regime_additive_latent or v016_pure_episode_per_regime_no_latent) achieves ALL of mean_recall > 0.70, mean_A_recall >= 0.80, mean_chain_recall >= 0.65, mean_eligible_success_rate >= 0.50, and mean_false_slot_approval_rate < 0.05; (3) The winning Cycle 10 pivot fails to strictly beat no_plan_use_hinges, remove_discovered_hinges, shuffle_discovered_hinges, v016_nonoverlapping_only, and v016_nodebank_isolation_only on compositional discovery/planning metrics; or (4) Total single-thread CPU execution exceeds 250s (hard timeout falsifier; target < 220s).","gradient_ownership_contract":{"forbidden_gradient_paths":["loss -> v09_sparse_backbone.* (requires_grad=False across all arms)","oracle_truth -> any learner, detector, selector, or gradient loss","latent_slot_transition_model updates outside v016_pure_episode_per_regime_additive_latent (and its cached post-hoc control no_plan_use_hinges)"],"frozen_modules":["v09_sparse_backbone"],"trainable_modules":["sgd_head","regime_gate_params","discovered_hinge_blocks","neural_residual_transition_head","regime_slot_memory","latent_slot_transition_model"],"update_rule":"Adam joint optimization over active trainable modules using 1-step MSE + K=5 unrolled rollout consistency loss + hinge anchor regularization (plus bounded res_scale <= 0.14 additive residual from latent_slot_transition_model regularized by L_distill toward fixed _lut_lookup_torch on BOTH 1-step and K=5 unrolled losses in v016_pure_episode_per_regime_additive_latent only), while CrossRegimeRelationLibrary performs fresh non-overlapping partition rebuilds per _grow(), episode-level residual exceedance purity filtering, anchor_memory[(r, s)] unlock/upgrade on strictly higher hold_r2 and support, and per-regime isolated (regime_id, slot) updates via continuous closed-form _fit_hinge_1d + Huber IRLS and BH-FDR/PIP gating.","verification_method":"Pre/post state_dict SHA-256 and max_abs_delta audit across all 7 module groups per seed-arm asserting v09_sparse_backbone max_abs_delta == 0.0 in every arm, latent_slot_transition_model max_abs_delta == 0.0 outside v016_pure_episode_per_regime_additive_latent (and its cached post-hoc control no_plan_use_hinges) and > 0.0 inside it, active core trainable modules max_abs_delta > 0.0, plus runtime forward_usage_perturbation checks across predict_batch and rollout_sequences and pure checkpoint-only inference verification from ckpt_seed_*.pt."},"hypothesis_id":"H-V016-NONOVERLAPPING-PURE-EPISODE-MEMORY-AND-PER-REGIME-ISOLATION-V1","mechanism":"Preserve Cycle 9's verified core anchor—frozen v09_sparse_backbone (requires_grad=False), calibrated _lut_lookup_torch, NeuralResidualTransitionHead(res_scale=0.14), continuous closed-form piecewise-linear breakpoint solver _fit_hinge_1d + Huber IRLS, and bounded additive LatentSlotTransitionModel (res_scale <= 0.14) regularized by L_distill toward fixed _lut_lookup_torch on BOTH 1-step and K=5 unrolled losses—and introduce four strictly oracle-free structural fixes: (1) Non-Overlapping Pure-Episode CrossRegimeRelationLibrary & Anchor Unlock: replace append-only overlapping seg_entries[(seg_a, seg_b)] with a fresh non-overlapping partition rebuild per _grow() derived solely from current GLR segments; filter episodes inside each segment via episode-level residual exceedance above estimated noise floor so inactive episodes cannot contaminate active slots; and allow anchor_memory[(r, s)] to unlock and upgrade whenever a newly partitioned pure segment achieves strictly higher hold_r2 and valid support; (2) Outlier-Masked _build_node_bank & Early-Window GLR Sensitivity: exclude tentative high-residual-variance slots in addition to approved active_slots when fitting _build_node_bank (leave-slot-out trimmed baseline LUT) so early old in E<=16 is never absorbed into baseline node_lut, paired with min_seg=6 and an oracle-free early-window GLR split check to catch early regime transitions such as ep=16 without hardcoded boundaries; (3) Full Per-Regime (regime_id, slot) Isolation & Reduced Schedule Priors: key discovered_hinge_blocks, discovered_specs, anchor_memory, and _cand_lut_cache exclusion masks by (regime_id, slot) via regime_active_slots (replacing global active_slots masking) while reducing brittle 144-episode schedule priors; and (4) Complete Checkpoint Serialization: serialize node_lut, use_outcome_node, active_slots, early_old_slots, compositional_regime_id, num_regimes, and gate events inside ckpt_seed_*.pt for pure checkpoint-only inference without 144-episode replay.","new_gradient":true,"operation":"architecture_and_learning_research","oracle_to_model":false,"output_contract":"Single raw JSON printed to stdout containing input_sha256, metrics, ablations (all 6 arms: v016_pure_episode_per_regime_additive_latent, v016_pure_episode_per_regime_no_latent, v016_nonoverlapping_only, v016_nodebank_isolation_only, all_pairs, no_plan_use_hinges), gradient_ownership_audit, checkpoint_manifest (verifying serialized node_lut, use_outcome_node, active_slots, early_old_slots, compositional_regime_id, num_regimes, and gate events in ckpt_seed_*.pt plus pure checkpoint-only inference equivalence), and raw_artifacts, reporting per-arm mean_recall, mean_precision, mean_A_recall, mean_chain_recall, mean_non_old_recall, mean_slot_recall, mean_slot_precision, mean_false_slot_approval_rate, mean_null_candidate_fp_rate, mean_eligible_success_rate, mean_eligible_error, mean_eligible_oracle_gap, mean_eval_mse, k_step_rollout_mse, forward_usage_perturbation_all_passed, checkpoint_only_inference_verified, mean_wall_seconds, and gradient_ownership_audit.","question":"Can Cycle 10 resolve Cycle 9's four verified structural failures—(1) append-only overlapping seg_entries[(seg_a, seg_b)] leakage and locked suboptimal anchor_memory[(r, s)] fits in CrossRegimeRelationLibrary, (2) early old absorption in E<=16 by _build_node_bank plus missed ep=16 GLR splits, (3) shared/global interference across discovered_hinge_blocks, discovered_specs, anchor_memory, and _cand_lut_cache exclusion masks plus brittle 144-episode schedule priors, and (4) incomplete checkpoint serialization—while preserving the verified frozen v09_sparse_backbone + calibrated _lut_lookup_torch + NeuralResidualTransitionHead(res_scale=0.14) + closed-form _fit_hinge_1d + Huber IRLS + bounded K=5 distilled LatentSlotTransitionModel anchor, to lift compositional generalization across 5 fresh disjoint blind dev seeds (min_eligible_plans=1) to mean_recall > 0.70, mean_A_recall >= 0.80, mean_chain_recall >= 0.65, and mean_eligible_success_rate >= 0.50 at mean_false_slot_approval_rate < 0.05 without any oracle exposure?","training":true}
Contracts={"cpu_contract":"Single raw JSON printed to stdout containing input_sha256, metrics, ablations (all 6 arms: v016_pure_episode_per_regime_additive_latent, v016_pure_episode_per_regime_no_latent, v016_nonoverlapping_only, v016_nodebank_isolation_only, all_pairs, no_plan_use_hinges), gradient_ownership_audit, checkpoint_manifest (verifying serialized node_lut, use_outcome_node, active_slots, early_old_slots, compositional_regime_id, num_regimes, and gate events in ckpt_seed_*.pt plus pure checkpoint-only inference equivalence), and raw_artifacts, reporting per-arm mean_recall, mean_precision, mean_A_recall, mean_chain_recall, mean_non_old_recall, mean_slot_recall, mean_slot_precision, mean_false_slot_approval_rate, mean_null_candidate_fp_rate, mean_eligible_success_rate, mean_eligible_error, mean_eligible_oracle_gap, mean_eval_mse, k_step_rollout_mse, forward_usage_perturbation_all_passed, checkpoint_only_inference_verified, mean_wall_seconds, and gradient_ownership_audit.","input_schema":"{cycle_id, hypothesis_id, operation, baseline_root, baseline_commit, dev_seeds:list[int], excluded_confirmation_seeds:list[int], gradient_ownership_contract:dict, artifacts_dir:str, memory_summary:dict}","operation":"architecture_and_learning_research","port_id":"v016_nonoverlapping_pure_episode_per_regime_v1","research_mode":true}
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


def _resolve_baseline_root(raw_root: str) -> Path:
    p = Path(raw_root)
    if p.exists():
        return p
    for entry in sys.path:
        if entry:
            ep = Path(entry)
            if (ep / "track_b_v101").is_dir():
                return ep
    cwd = Path.cwd()
    for cand in [cwd] + list(cwd.parents):
        if (cand / "track_b_v101").is_dir():
            return cand
    return p


def _ensure_baseline_path(baseline_root: Path) -> None:
    bstr = str(baseline_root.resolve())
    if bstr not in sys.path:
        sys.path.insert(0, bstr)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _snapshot_state(module: nn.Module) -> Dict[str, np.ndarray]:
    return {
        k: v.detach().cpu().numpy().astype(np.float32, copy=True)
        for k, v in sorted(module.state_dict().items())
    }


def _hash_state_dict(state: Dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(state.keys()):
        h.update(k.encode("utf-8"))
        h.update(np.ascontiguousarray(state[k], dtype=np.float32).tobytes())
    return h.hexdigest()


def _audit_module(role: str, pre_state: Dict[str, np.ndarray], post_state: Dict[str, np.ndarray]) -> Dict[str, Any]:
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
    def __init__(self, num_slots: int = 30, max_regimes: int = 16) -> None:
        super().__init__()
        self.slot_logits = nn.Parameter(torch.full((num_slots,), -3.0, dtype=torch.float32))
        self.regime_prior = nn.Parameter(torch.zeros(num_slots, dtype=torch.float32))
        self.regime_logits = nn.Parameter(torch.zeros(max_regimes, dtype=torch.float32))

    def gates(self) -> torch.Tensor:
        return torch.sigmoid(self.slot_logits + self.regime_prior)

    def default_regime_probs(self, num_active_regimes: int) -> torch.Tensor:
        n_r = max(1, min(int(num_active_regimes), self.regime_logits.shape[0]))
        probs = torch.zeros_like(self.regime_logits)
        probs[:n_r] = torch.softmax(self.regime_logits[:n_r], dim=0)
        return probs


class PerRegimeHingeBlocks(nn.Module):
    """Per-regime isolated hinge blocks keyed by (regime_id, slot) with convex regime-mixture output."""

    def __init__(self, max_regimes: int = 16, num_slots: int = 30) -> None:
        super().__init__()
        self.max_regimes = int(max_regimes)
        self.num_slots = int(num_slots)
        self.blocks = nn.Parameter(torch.zeros(self.max_regimes, self.num_slots, 19, 6, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(6, dtype=torch.float32))

    def forward(
        self,
        f: torch.Tensor,
        route: torch.Tensor,
        gates: torch.Tensor,
        regime_probs: torch.Tensor,
        regime_active_mask: torch.Tensor,
        hinge_slot_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        active_regs = torch.nonzero(regime_active_mask.sum(dim=1) > 0, as_tuple=False).squeeze(-1)
        if active_regs.numel() == 0:
            return self.bias.unsqueeze(0).expand(f.shape[0], -1)
        base_g = gates if hinge_slot_mask is None else (gates * hinge_slot_mask)
        mask_r = regime_active_mask[active_regs] * base_g[None, :]
        blk_r = self.blocks[active_regs]
        r_route = (route[:, None, :] * mask_r[None, :, :]).transpose(0, 1)
        r_bin = (r_route > 0).to(f.dtype)
        R, B, _ = r_route.shape
        eff_w = torch.bmm(r_route, blk_r.reshape(R, self.num_slots, 114)).reshape(R, B, 19, 6).transpose(0, 1)
        shift_n = torch.bmm(r_bin, blk_r[:, :, 13:19, :].reshape(R, self.num_slots, 36)).reshape(R, B, 6, 6).transpose(0, 1)
        x_obs = f[:, None, 1:7, None]
        pos_act = torch.relu(x_obs + shift_n)
        neg_act = torch.relu(-x_obs + shift_n)
        r_out = eff_w[:, :, 0, :] + (eff_w[:, :, 1:7, :] * pos_act + eff_w[:, :, 7:13, :] * neg_act).sum(dim=2)
        rp = regime_probs[active_regs] if regime_probs.dim() == 1 else regime_probs[:, active_regs]
        if rp.dim() == 1:
            return (rp[None, :, None] * r_out).sum(dim=1) + self.bias
        return (rp[:, :, None] * r_out).sum(dim=1) + self.bias


class RegimeSlotMemory(nn.Module):
    def __init__(self, max_regimes: int = 16, num_slots: int = 30) -> None:
        super().__init__()
        self.max_regimes = max_regimes
        self.num_slots = num_slots
        self.mem_blocks = nn.Parameter(torch.zeros(max_regimes, num_slots, 19, 6, dtype=torch.float32))
        self.slot_scale = nn.Parameter(torch.full((num_slots,), 0.25, dtype=torch.float32))
        self.mem_bias = nn.Parameter(torch.zeros(6, dtype=torch.float32))

    def forward(
        self,
        f: torch.Tensor,
        route: torch.Tensor,
        gates: torch.Tensor,
        regime_probs: torch.Tensor,
        regime_active_mask: torch.Tensor,
        hinge_slot_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        active_regs = torch.nonzero(regime_active_mask.sum(dim=1) > 0, as_tuple=False).squeeze(-1)
        if active_regs.numel() == 0:
            return self.mem_bias.unsqueeze(0).expand(f.shape[0], -1)
        scale = torch.sigmoid(self.slot_scale) * gates
        if hinge_slot_mask is not None:
            scale = scale * hinge_slot_mask
        mask_r = regime_active_mask[active_regs] * scale[None, :]
        blk_r = self.mem_blocks[active_regs]
        r_eff = (route[:, None, :] * mask_r[None, :, :]).transpose(0, 1)
        r_bin = (r_eff > 0).to(f.dtype)
        R, B, _ = r_eff.shape
        eff_w = torch.bmm(r_eff, blk_r.reshape(R, self.num_slots, 114)).reshape(R, B, 19, 6).transpose(0, 1)
        shift_n = torch.bmm(r_bin, blk_r[:, :, 13:19, :].reshape(R, self.num_slots, 36)).reshape(R, B, 6, 6).transpose(0, 1)
        x_obs = f[:, None, 1:7, None]
        pos_act = torch.relu(x_obs + shift_n)
        neg_act = torch.relu(-x_obs + shift_n)
        r_out = eff_w[:, :, 0, :] + (eff_w[:, :, 1:7, :] * pos_act + eff_w[:, :, 7:13, :] * neg_act).sum(dim=2)
        rp = regime_probs[active_regs] if regime_probs.dim() == 1 else regime_probs[:, active_regs]
        if rp.dim() == 1:
            return (rp[None, :, None] * r_out).sum(dim=1) + self.mem_bias
        return (rp[:, :, None] * r_out).sum(dim=1) + self.mem_bias


class NeuralResidualTransitionHead(nn.Module):
    def __init__(self, in_dim: int = 28, hidden: int = 80, out_dim: int = 6, res_scale: float = 0.14) -> None:
        super().__init__()
        self.res_scale = float(res_scale)
        self.freq = nn.Linear(6, 24)
        nn.init.normal_(self.freq.weight, mean=0.0, std=3.5)
        nn.init.uniform_(self.freq.bias, -math.pi, math.pi)
        self.fc1 = nn.Linear(in_dim + 48, hidden)
        self.fc2 = nn.Linear(hidden, 64)
        self.fc3 = nn.Linear(64, out_dim)
        nn.init.normal_(self.fc3.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.fc3.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        ang = self.freq(z[:, :6])
        fourier = torch.cat((torch.sin(ang), torch.cos(ang)), dim=-1)
        h = F.silu(self.fc1(torch.cat((z, fourier), dim=-1)))
        h = F.silu(self.fc2(h))
        return self.res_scale * torch.tanh(self.fc3(h))


class LatentSlotTransitionModel(nn.Module):
    def __init__(self, in_dim: int = 28, hidden: int = 48, latent_dim: int = 24, act_dim: int = 5, obs_dim: int = 6, res_scale: float = 0.14) -> None:
        super().__init__()
        self.res_scale = float(res_scale)
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, latent_dim),
            nn.SiLU(),
        )
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim + act_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, obs_dim),
        )
        nn.init.normal_(self.predictor[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.predictor[-1].bias)

    def forward(self, h_t: torch.Tensor, a_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        latent = self.encoder(h_t)
        a_oh = F.one_hot(a_t, 5).to(h_t.dtype)
        delta = self.res_scale * torch.tanh(self.predictor(torch.cat((latent, a_oh), dim=-1)))
        return delta, latent


def _fit_hinge_1d_sorted(
    us: np.ndarray,
    ys: np.ndarray,
    ws: np.ndarray,
    w_tot: float,
    before: float,
    noise: float,
    min_rows: int = 6,
    min_active: int = 3,
    min_inactive: int = 2,
) -> Optional[Dict[str, Any]]:
    n = len(us)
    if n < min_rows or float(us[-1] - us[0]) < 0.22 or before < 1e-5:
        return None
    inact_cap = max(0.0045, 5.0 * (noise ** 2))
    gain_req = max(0.0018, 0.70 * before)

    p_w = np.concatenate(([0.0], np.cumsum(ws)))
    p_wy2 = np.concatenate(([0.0], np.cumsum(ws * ys * ys)))
    p_wu = np.concatenate(([0.0], np.cumsum(ws * us)))
    p_wuu = np.concatenate(([0.0], np.cumsum(ws * us * us)))
    p_wy = np.concatenate(([0.0], np.cumsum(ws * ys)))
    p_wuy = np.concatenate(([0.0], np.cumsum(ws * us * ys)))

    lo_m = min_inactive
    hi_m = n - min_active
    if hi_m < lo_m:
        return None
    ms = np.arange(lo_m, hi_m + 1)
    distinct = us[ms] > us[ms - 1] + 1e-6
    spread = us[-1] - us[ms]
    valid_split = distinct & (spread >= 0.12)
    if not valid_split.any():
        return None
    ms = ms[valid_split]

    Sw_a = p_w[-1] - p_w[ms]
    Su_a = p_wu[-1] - p_wu[ms]
    Suu_a = p_wuu[-1] - p_wuu[ms]
    Sy_a = p_wy[-1] - p_wy[ms]
    Suy_a = p_wuy[-1] - p_wuy[ms]
    Syy_a = p_wy2[-1] - p_wy2[ms]

    Sw_i = p_w[ms]
    Syy_i = p_wy2[ms]
    inact_mse = Syy_i / np.maximum(Sw_i, 1e-8)

    var_u = Suu_a - (Su_a * Su_a) / np.maximum(Sw_a, 1e-8)
    cov_uy = Suy_a - (Su_a * Sy_a) / np.maximum(Sw_a, 1e-8)
    a_slope = np.where(var_u > 1e-8, cov_uy / np.maximum(var_u, 1e-8), 0.0)
    b_int = (Sy_a - a_slope * Su_a) / np.maximum(Sw_a, 1e-8)

    th_raw = np.where(a_slope > 0.18, -b_int / np.maximum(a_slope, 1e-8), 0.5 * (us[ms - 1] + us[ms]))
    th_cand = np.clip(th_raw, us[ms - 1], us[ms])
    s_phi2 = Suu_a - 2.0 * th_cand * Su_a + (th_cand * th_cand) * Sw_a
    s_phiy = Suy_a - th_cand * Sy_a
    c_cand = s_phiy / np.maximum(s_phi2, 1e-8)
    act_ss = Syy_a - 2.0 * c_cand * s_phiy + (c_cand * c_cand) * s_phi2
    mse_cand = (Syy_i + act_ss) / w_tot

    valid = (
        (var_u > 1e-8)
        & (c_cand > 0.18)
        & (c_cand < 5.0)
        & (inact_mse <= inact_cap)
        & (before - mse_cand >= gain_req)
    )
    if not valid.any():
        return None
    best_pos = int(np.argmin(np.where(valid, mse_cand, np.inf)))
    best_th = float(th_cand[best_pos])
    best_c = float(c_cand[best_pos])
    best_mse = float(mse_cand[best_pos])

    delta_h = max(0.055, 1.8 * noise)
    for _ in range(3):
        phi_cur = np.maximum(us - best_th, 0.0)
        res_cur = ys - best_c * phi_cur
        w_h = ws * np.minimum(1.0, delta_h / np.maximum(np.abs(res_cur), 1e-6))
        act_mask = us > best_th - 1e-4
        if act_mask.sum() < min_active or np.ptp(us[act_mask]) < 0.10:
            break
        wa = w_h[act_mask]
        ua = us[act_mask]
        ya = ys[act_mask]
        sw_h = float(np.sum(wa))
        su_h = float(np.sum(wa * ua))
        sy_h = float(np.sum(wa * ya))
        suu_h = float(np.sum(wa * ua * ua))
        suy_h = float(np.sum(wa * ua * ya))
        var_h = suu_h - (su_h * su_h) / max(sw_h, 1e-8)
        if var_h <= 1e-8:
            break
        a_h = (suy_h - (su_h * sy_h) / max(sw_h, 1e-8)) / var_h
        if not (0.18 < a_h < 5.0):
            break
        b_h = (sy_h - a_h * su_h) / max(sw_h, 1e-8)
        th_new = float(np.clip(-b_h / a_h, float(us[0]) + 1e-3, float(us[-1]) - 0.05))
        na_new = int((us > th_new).sum())
        ni_new = int((us <= th_new).sum())
        if na_new < min_active or ni_new < min_inactive or float(us[-1] - np.min(us[us > th_new])) < 0.12:
            break
        phi_new = np.maximum(us - th_new, 0.0)
        c_new = float(np.sum(w_h * phi_new * ys) / max(float(np.sum(w_h * phi_new * phi_new)), 1e-8))
        if not (0.18 < c_new < 5.0):
            break
        inact_new = us <= th_new
        inact_mse_new = float(np.sum(ws[inact_new] * (ys[inact_new] ** 2)) / max(float(np.sum(ws[inact_new])), 1e-8))
        mse_new = float(np.sum(ws * ((ys - c_new * phi_new) ** 2)) / w_tot)
        if inact_mse_new <= inact_cap and mse_new <= best_mse + 1e-5:
            best_th, best_c, best_mse = th_new, c_new, mse_new

    if before - best_mse < gain_req:
        return None
    na_final = int((us > best_th + 0.02).sum())
    ni_final = int((us < best_th - 0.015).sum())
    if na_final < min_active or ni_final < min_inactive:
        return None
    return {
        "th": float(best_th),
        "c": float(best_c),
        "mse": float(best_mse),
        "init_mse": before,
        "active": na_final,
        "inactive": ni_final,
    }


def _fit_relation(
    x: np.ndarray,
    y: np.ndarray,
    noise: np.ndarray,
    min_rows: int = 6,
    min_active: int = 3,
    min_inactive: int = 2,
    weights: Optional[np.ndarray] = None,
) -> Optional[Dict[str, Any]]:
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    n = len(x64)
    if n < min_rows:
        return None
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / max(float(np.mean(w)), 1e-8)
    w_tot = float(np.sum(w))
    y_befores = [float(np.sum(w * (y64[:, d] ** 2)) / w_tot) for d in range(y64.shape[1])]

    active_k = []
    for k in range(x64.shape[1]):
        if float(np.ptp(x64[:, k])) >= 0.22:
            ord_pos = np.argsort(x64[:, k], kind="mergesort")
            ord_neg = ord_pos[::-1]
            active_k.append((k, 1.0, x64[ord_pos, k], ord_pos, w[ord_pos]))
            active_k.append((k, -1.0, -x64[ord_neg, k], ord_neg, w[ord_neg]))
    if not active_k:
        return None

    best = None
    for d in range(y64.shape[1]):
        before_d = y_befores[d]
        if before_d < 0.0010 or float(np.mean(y64[:, d] ** 2)) < 0.0010:
            continue
        yd = y64[:, d]
        nd = float(noise[d])
        for k, direction, us, ord_k, ws_k in active_k:
            ys_pos = yd[ord_k]
            for sign in (1.0, -1.0):
                fit = _fit_hinge_1d_sorted(
                    us,
                    ys_pos if sign > 0 else -ys_pos,
                    ws_k,
                    w_tot,
                    before_d,
                    nd,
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


def _best_active_subinterval(exc_flags: List[int], min_len: int = 4) -> Tuple[int, int]:
    """Find contiguous sub-interval maximizing Bernoulli LLR of exceedance flags (oracle-free)."""
    m = len(exc_flags)
    if m < 2 * min_len:
        return 0, m
    arr = np.asarray(exc_flags, dtype=np.float64)
    tot_k = float(arr.sum())
    if tot_k <= 0 or tot_k >= m:
        return 0, m

    def _ll(k: float, n: float) -> float:
        p = (k + 0.1) / (n + 0.2)
        return k * math.log(p) + (n - k) * math.log(1.0 - p)

    ll_full = _ll(tot_k, float(m))
    best_gain = 0.0
    best_span = (0, m)
    pref = np.concatenate(([0.0], np.cumsum(arr)))
    for i in range(0, m - min_len + 1):
        for j in range(i + min_len, m + 1):
            if i == 0 and j == m:
                continue
            n_in = float(j - i)
            k_in = float(pref[j] - pref[i])
            n_out = float(m) - n_in
            k_out = tot_k - k_in
            if k_in / n_in <= (k_out / max(n_out, 1.0)) + 0.05:
                continue
            gain = (_ll(k_in, n_in) + _ll(k_out, n_out)) - ll_full
            if gain > best_gain + 1e-6:
                best_gain = gain
                best_span = (i, j)
    if best_gain >= 2.0:
        return best_span
    return 0, m


class CrossRegimeRelationLibrary:
    def __init__(
        self,
        slots: Sequence[int],
        nonoverlapping_memory: bool = True,
        per_regime_isolation: bool = True,
    ) -> None:
        self.slots = tuple(int(s) for s in slots)
        self.nonoverlapping_memory = bool(nonoverlapping_memory)
        self.per_regime_isolation = bool(per_regime_isolation)
        self.seg_entries: Dict[int, Dict[Tuple[int, int, int], Dict[str, Any]]] = {s: {} for s in self.slots}
        self.posteriors: Dict[int, Dict[str, Any]] = {}
        self.regime_posteriors: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self.support_counts: Dict[int, Tuple[int, int]] = {s: (0, 0) for s in self.slots}
        self.regime_support_counts: Dict[Tuple[int, int], Tuple[int, int]] = {}

    def reset_segments(self) -> None:
        self.seg_entries = {s: {} for s in self.slots}

    def record_segment(
        self,
        slot: int,
        seg_key: Tuple[int, int],
        reg_id: int,
        ep_ids: List[int],
        ep_res_list: List[np.ndarray],
        ep_x_list: Optional[List[np.ndarray]] = None,
        noise_floor: float = 0.042,
    ) -> None:
        if not ep_ids:
            return
        all_r = np.concatenate(ep_res_list, axis=0)
        before_mse = float(np.mean(all_r ** 2))
        max_abs = float(np.max(np.abs(all_r)))
        amp_thr = max(0.080, 2.25 * noise_floor)
        exc_flags = [1 if float(np.max(np.abs(r))) > amp_thr else 0 for r in ep_res_list]

        if self.nonoverlapping_memory:
            if len(ep_ids) >= 7 and 0 < sum(exc_flags) < len(exc_flags):
                i0, i1 = _best_active_subinterval(exc_flags, min_len=4)
                if (i0, i1) != (0, len(ep_ids)):
                    ep_ids = ep_ids[i0:i1]
                    ep_res_list = ep_res_list[i0:i1]
                    if ep_x_list is not None:
                        ep_x_list = ep_x_list[i0:i1]
                    exc_flags = exc_flags[i0:i1]
                    all_r = np.concatenate(ep_res_list, axis=0)
                    before_mse = float(np.mean(all_r ** 2))
                    max_abs = float(np.max(np.abs(all_r)))
            n_act_ep = int(sum(exc_flags))
            active_ep_frac = n_act_ep / float(len(ep_ids))
            p95 = float(np.percentile(np.max(np.abs(all_r), axis=1), 95))
            ok_act = (n_act_ep >= 2 and active_ep_frac >= 0.25) or (n_act_ep >= 3 and active_ep_frac >= 0.12)
            full_key = (int(reg_id), int(seg_key[0]), int(seg_key[1]))
            if not ok_act or max_abs < amp_thr or p95 < amp_thr or before_mse < 0.0009:
                self.seg_entries[slot].pop(full_key, None)
                return
            purity_w = float(min(1.0, max(0.30, (0.40 + 0.60 * active_ep_frac) * min(1.0, before_mse / 0.0030))))
            self.seg_entries[slot][full_key] = {
                "reg_id": int(reg_id),
                "ep_ids": list(ep_ids),
                "purity_w": purity_w,
                "before_mse": before_mse,
                "n_rows": int(len(all_r)),
            }
        else:
            n_act_ep = int(sum(exc_flags))
            active_ep_frac = n_act_ep / float(len(ep_res_list))
            tail90 = float(np.percentile(np.max(np.abs(all_r), axis=1), 90))
            full_key = (0, int(seg_key[0]), int(seg_key[1]))
            if max_abs < amp_thr or tail90 < amp_thr or before_mse < 0.0012 or n_act_ep < 2 or active_ep_frac < 0.25:
                self.seg_entries[slot].pop(full_key, None)
                return
            purity_w = float(min(1.0, max(0.30, (0.40 + 0.60 * active_ep_frac) * min(1.0, before_mse / 0.0035))))
            self.seg_entries[slot][full_key] = {
                "reg_id": int(reg_id),
                "ep_ids": list(ep_ids),
                "purity_w": purity_w,
                "before_mse": before_mse,
                "n_rows": int(len(all_r)),
            }

    def _evaluate_slot_ep_map(
        self,
        s: int,
        ep_map: Dict[int, Tuple[np.ndarray, np.ndarray, float, int]],
        noise_floor: float,
    ) -> Optional[Dict[str, Any]]:
        amp_thr = max(0.080, 2.25 * noise_floor)
        ep_ids = sorted(ep_map.keys())
        if len(ep_ids) < 4:
            return None

        quiet_eids: List[int] = []
        if self.nonoverlapping_memory:
            act_eids = [e for e in ep_ids if float(np.max(np.abs(ep_map[e][1]))) > amp_thr]
            quiet_eids = [e for e in ep_ids if float(np.max(np.abs(ep_map[e][1]))) <= amp_thr]
            fit_list: List[int] = []
            hold_list: List[int] = []
            for grp in (act_eids, quiet_eids):
                if len(grp) == 2:
                    fit_list.append(grp[0])
                    hold_list.append(grp[1])
                elif len(grp) == 3:
                    fit_list.extend(grp[:2])
                    hold_list.append(grp[2])
                elif len(grp) == 4:
                    fit_list.extend(grp[:2])
                    hold_list.extend(grp[2:])
                else:
                    for i, eid in enumerate(grp):
                        if i % 3 == 2:
                            hold_list.append(eid)
                        else:
                            fit_list.append(eid)
            fit_list.sort()
            hold_list.sort()
        else:
            fit_list = [eid for i, eid in enumerate(ep_ids) if i % 3 != 2]
            hold_list = [eid for i, eid in enumerate(ep_ids) if i % 3 == 2]

        if len(fit_list) < 3 or len(hold_list) < 2:
            return None

        def _concat(eids: List[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            fx_ = np.concatenate([ep_map[e][0] for e in eids], axis=0)
            fy_ = np.concatenate([ep_map[e][1] for e in eids], axis=0)
            fw_ = np.concatenate([np.full(len(ep_map[e][0]), ep_map[e][2], dtype=np.float64) for e in eids], axis=0)
            return fx_, fy_, fw_

        fx, fy, fw = _concat(fit_list)
        hx = np.concatenate([ep_map[e][0] for e in hold_list], axis=0)
        hy = np.concatenate([ep_map[e][1] for e in hold_list], axis=0)
        if len(fx) < 6 or len(hx) < 3:
            return None

        min_inact_fit = 1 if (self.nonoverlapping_memory and len(quiet_eids) >= 2) else 2
        spec = _fit_relation(
            fx[:, :6],
            fy,
            np.full(6, noise_floor),
            min_rows=6,
            min_active=3,
            min_inactive=min_inact_fit,
            weights=fw,
        )
        if spec is None:
            return None

        if self.nonoverlapping_memory and len(fit_list) >= 5:
            w_init = _make_hinge_block(spec)
            clean_fit = []
            dropped = 0
            for eid in fit_list:
                ex, ey, _, _ = ep_map[eid]
                ep_p = _eval_hinge_block(ex[:, :6], w_init)
                pred_max = float(np.max(np.abs(ep_p)))
                ep_gain = float(np.sum(ey ** 2) - np.sum((ey - ep_p) ** 2))
                if pred_max > amp_thr and ep_gain < -0.0025:
                    dropped += 1
                else:
                    clean_fit.append(eid)
            if dropped > 0 and len(clean_fit) >= 3:
                fx2, fy2, fw2 = _concat(clean_fit)
                if len(fx2) >= 6:
                    spec2 = _fit_relation(
                        fx2[:, :6],
                        fy2,
                        np.full(6, noise_floor),
                        min_rows=6,
                        min_active=3,
                        min_inactive=min_inact_fit,
                        weights=fw2,
                    )
                    if spec2 is not None:
                        spec = spec2
                        fx, fy, fw = fx2, fy2, fw2

        all_x = np.concatenate((fx[:, :6], hx[:, :6]), axis=0)
        u_all = spec["s_dir"] * all_x[:, spec["k"]]
        sup_cnt = (
            int((u_all > spec["th"] + 0.03).sum()),
            int((u_all < spec["th"] - 0.02).sum()),
        )
        w = _make_hinge_block(spec)
        hp = _eval_hinge_block(hx[:, :6], w)
        hb = float(np.mean(hy ** 2))
        ha = float(np.mean((hy - hp) ** 2))
        hold_r2 = (hb - ha) / max(hb, 1e-8)
        u_h = spec["s_dir"] * hx[:, spec["k"]]
        act_h = u_h > spec["th"] + 0.03
        inact_h = u_h < spec["th"] - 0.02
        ptp_h = float(np.ptp(u_h[act_h])) if act_h.sum() >= 2 else 0.0
        tot_na, tot_ni = sup_cnt
        support_ok = bool(
            (act_h.sum() >= 2 and inact_h.sum() >= 1 and ptp_h >= 0.10)
            or (act_h.sum() >= 1 and inact_h.sum() >= 1 and tot_na >= 6 and tot_ni >= 3 and len(hold_list) >= 2)
            or (
                self.nonoverlapping_memory
                and act_h.sum() >= 3
                and ptp_h >= 0.15
                and tot_na >= 6
                and tot_ni >= 2
                and hold_r2 >= 0.90
                and len(hold_list) >= 2
            )
        )
        per_ep_gain = []
        for eid in hold_list:
            ex, ey, _, _ = ep_map[eid]
            ep_p = _eval_hinge_block(ex[:, :6], w)
            per_ep_gain.append(float(np.sum(ey ** 2) - np.sum((ey - ep_p) ** 2)))

        d = int(spec["d"])
        phi_h = np.maximum(u_h - spec["th"], 0.0)
        hy_d = hy[:, d]
        ss_phi = float(np.sum(phi_h ** 2))
        nh = len(hx)
        if ss_phi > 1e-6 and nh >= 3:
            c_h = float(np.sum(phi_h * hy_d) / (ss_phi + 1e-8))
            s2_raw = float(np.sum((hy_d - c_h * phi_h) ** 2) / max(1, nh - 1))
            s2 = max(s2_raw, 0.5 * (noise_floor ** 2))
            se = math.sqrt(max(s2, 1e-7) / ss_phi)
            t_stat = abs(c_h) / max(se, 1e-6)
            df = max(1, nh - 1)
            z_eq = t_stat * math.sqrt(df / (df + 2.5))
            p_val = float(min(1.0, max(1e-15, math.erfc(z_eq / math.sqrt(2.0)))))
        else:
            p_val = 1.0

        hb_d = float(np.mean(hy_d ** 2))
        ha_d = max(float(np.mean((hy_d - hp[:, d]) ** 2)), 0.25 * (noise_floor ** 2))
        log_bf = 0.5 * (nh * math.log(max(hb_d, 1e-8) / max(ha_d, 1e-8)) - 2.2 * math.log(max(nh, 2)))
        pip = float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, log_bf)))))
        reg_ids = sorted({ep_map[e][3] for e in ep_ids})
        return {
            "slot": int(s),
            "reg_ids": reg_ids,
            "spec": spec,
            "w": w,
            "sup_cnt": sup_cnt,
            "fit_rows": int(len(fx)),
            "hold_rows": int(nh),
            "before": float(np.mean(fy ** 2)),
            "after": float(np.mean((fy - _eval_hinge_block(fx[:, :6], w)) ** 2)),
            "hold_before": hb,
            "hold_after": ha,
            "hold_r2": float(hold_r2),
            "hold_support": support_ok,
            "per_ep_pos": int(sum(g > 0.0 for g in per_ep_gain)),
            "per_ep_min": float(min(per_ep_gain)),
            "pip": pip,
            "p_val": p_val,
        }

    def evaluate_all_candidates(
        self,
        residual_lookup_fn: Callable[[int, int, int], Tuple[np.ndarray, np.ndarray]],
        noise_floor: float = 0.042,
        fdr_q: float = 0.05,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        candidates: List[Dict[str, Any]] = []
        amp_thr = max(0.080, 2.25 * noise_floor)

        def _build_pure_seg_map(ent: Dict[str, Any], s_cur: int) -> Optional[Tuple[List[Tuple[int, np.ndarray, np.ndarray]], float, int]]:
            reg_id = int(ent["reg_id"])
            seg_pairs = []
            n_act_seg = 0
            seg_sq = []
            for eid in ent["ep_ids"]:
                x_ep, r_ep = residual_lookup_fn(eid, s_cur, reg_id)
                if len(x_ep) > 0:
                    seg_pairs.append((eid, x_ep, r_ep))
                    seg_sq.append(float(np.mean(r_ep ** 2)))
                    if float(np.max(np.abs(r_ep))) > amp_thr:
                        n_act_seg += 1
            if not seg_pairs:
                return None
            if self.nonoverlapping_memory and len(seg_pairs) >= 7 and 0 < n_act_seg < len(seg_pairs):
                exc = [1 if float(np.max(np.abs(rp))) > amp_thr else 0 for _, _, rp in seg_pairs]
                i0, i1 = _best_active_subinterval(exc, min_len=4)
                if (i0, i1) != (0, len(seg_pairs)):
                    seg_pairs = seg_pairs[i0:i1]
                    seg_sq = seg_sq[i0:i1]
                    n_act_seg = sum(exc[i0:i1])
            act_frac_seg = n_act_seg / float(len(seg_pairs))
            seg_mse = float(np.mean(seg_sq))
            ok_act = (n_act_seg >= 2 and act_frac_seg >= 0.25) or (self.nonoverlapping_memory and n_act_seg >= 3 and act_frac_seg >= 0.12)
            if not ok_act or seg_mse < 0.0009:
                return None
            pw = float(min(1.0, max(0.30, (0.40 + 0.60 * act_frac_seg) * min(1.0, seg_mse / 0.0030))))
            return seg_pairs, pw, reg_id

        per_reg_pvals: Dict[int, List[Tuple[int, float]]] = {}
        pooled_pvals: List[Tuple[int, float]] = []

        for s in self.slots:
            entries = list(self.seg_entries[s].values())
            if not entries:
                continue

            pure_segs: List[Tuple[List[Tuple[int, np.ndarray, np.ndarray]], float, int]] = []
            for ent in entries:
                built = _build_pure_seg_map(ent, s)
                if built is not None:
                    pure_segs.append(built)
            if not pure_segs:
                continue

            by_reg: Dict[int, List[Tuple[List[Tuple[int, np.ndarray, np.ndarray]], float, int]]] = {}
            if self.per_regime_isolation:
                for seg_pairs, pw, reg_id in pure_segs:
                    by_reg.setdefault(reg_id, []).append((seg_pairs, pw, reg_id))
                for reg_id, r_segs in sorted(by_reg.items()):
                    r_map: Dict[int, Tuple[np.ndarray, np.ndarray, float, int]] = {}
                    for seg_pairs, pw, _ in r_segs:
                        for eid, x_ep, r_ep in seg_pairs:
                            prev = r_map.get(eid)
                            if prev is None or pw > prev[2]:
                                r_map[eid] = (x_ep, r_ep, pw, reg_id)
                    cand = self._evaluate_slot_ep_map(s, r_map, noise_floor)
                    if cand is not None:
                        cand["target_reg_id"] = int(reg_id)
                        cand["source_mode"] = "per_regime"
                        self.regime_posteriors[(reg_id, s)] = {
                            "pip": cand["pip"],
                            "p_val": cand["p_val"],
                            "spec": cand["spec"],
                            "hold_r2": cand["hold_r2"],
                        }
                        self.regime_support_counts[(reg_id, s)] = cand["sup_cnt"]
                        self.posteriors[s] = self.regime_posteriors[(reg_id, s)]
                        self.support_counts[s] = cand["sup_cnt"]
                        per_reg_pvals.setdefault(reg_id, []).append((len(candidates), cand["p_val"]))
                        candidates.append(cand)

            if not self.per_regime_isolation or len(by_reg) >= 2:
                ep_map: Dict[int, Tuple[np.ndarray, np.ndarray, float, int]] = {}
                for seg_pairs, pw, reg_id in pure_segs:
                    for eid, x_ep, r_ep in seg_pairs:
                        prev = ep_map.get(eid)
                        if prev is None or pw > prev[2]:
                            ep_map[eid] = (x_ep, r_ep, pw, reg_id)
                cand_pool = self._evaluate_slot_ep_map(s, ep_map, noise_floor)
                if cand_pool is not None:
                    cand_pool["target_reg_id"] = -1
                    cand_pool["source_mode"] = "pooled_active"
                    self.posteriors[s] = {
                        "pip": cand_pool["pip"],
                        "p_val": cand_pool["p_val"],
                        "spec": cand_pool["spec"],
                        "hold_r2": cand_pool["hold_r2"],
                    }
                    self.support_counts[s] = cand_pool["sup_cnt"]
                    pooled_pvals.append((len(candidates), cand_pool["p_val"]))
                    candidates.append(cand_pool)

        def _bh_select(pv_list: List[Tuple[int, float]], q_adj: float) -> set[int]:
            if not pv_list:
                return set()
            sorted_p = sorted(pv_list, key=lambda x: x[1])
            m_tot = max(len(self.slots), len(pv_list))
            max_idx = -1
            for rank_idx, (_, pv) in enumerate(sorted_p, start=1):
                if pv <= (rank_idx / float(m_tot)) * q_adj:
                    max_idx = rank_idx - 1
            return {idx for idx, _ in sorted_p[: max_idx + 1]} if max_idx >= 0 else set()

        bh_approved_indices: set[int] = _bh_select(pooled_pvals, fdr_q)
        n_reg_tests = max(1, len(per_reg_pvals))
        for pv_list in per_reg_pvals.values():
            bh_approved_indices |= _bh_select(pv_list, fdr_q / float(n_reg_tests))

        approved_list: List[Dict[str, Any]] = []
        for idx, c in enumerate(candidates):
            ok = bool(
                idx in bh_approved_indices
                and c["pip"] >= 0.85
                and c["hold_support"]
                and c["hold_r2"] >= 0.62
                and (c["hold_before"] - c["hold_after"] > max(0.001, 0.62 * c["hold_before"]))
                and c["per_ep_pos"] >= 2
                and c["per_ep_min"] > -0.004
            )
            c["approved"] = ok
            if ok:
                approved_list.append(c)
        return candidates, approved_list


class BlindUnifiedLearner:
    NON_SELF_SLOTS = tuple(s for s in range(5, 30) if (s - 5) // 5 != (s - 5) % 5)
    MAX_REGIMES = 16
    LUT_POINTS = 257
    LUT_MAX_IDX = 255.999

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
        self.nonoverlapping_memory = arm in (
            "v016_pure_episode_per_regime_additive_latent",
            "v016_pure_episode_per_regime_no_latent",
            "v016_nonoverlapping_only",
        )
        self.nodebank_isolation = arm in (
            "v016_pure_episode_per_regime_additive_latent",
            "v016_pure_episode_per_regime_no_latent",
            "v016_nodebank_isolation_only",
        )
        self.per_regime_isolation = self.nodebank_isolation
        self.use_latent_pivot = arm == "v016_pure_episode_per_regime_additive_latent"
        self.use_gate = arm != "all_pairs"
        self.use_infogain_probe = arm != "all_pairs"
        self.no_plan_use_hinges = False
        self.res_scale = 0.14

        self.v09_sparse_backbone = v09_backbone
        self.base = prediction_cls(v09_backbone, (), ())
        self.features_fn = features_fn
        self.advance_fn = advance_fn
        self.initial_fn = initial_fn

        torch.manual_seed(int(seed) + 7)
        self.rng = np.random.default_rng(int(seed) + 13)

        self.sgd_head = sparse_cls(set(range(30)), hinge_mode=False)
        self.discovered_hinge_blocks = PerRegimeHingeBlocks(self.MAX_REGIMES, 30)
        self.regime_gate_params = RegimeGateParams(30, self.MAX_REGIMES)
        self.regime_slot_memory = RegimeSlotMemory(self.MAX_REGIMES, 30)
        self.neural_residual_transition_head = NeuralResidualTransitionHead(28, 80, 6, res_scale=self.res_scale)
        self.latent_slot_transition_model = LatentSlotTransitionModel(28, 48, 24, 5, 6, res_scale=self.res_scale)
        if not self.use_latent_pivot:
            for p in self.latent_slot_transition_model.parameters():
                p.requires_grad_(False)

        params = [
            {"params": list(self.sgd_head.parameters()), "lr": 0.005},
            {"params": list(self.regime_gate_params.parameters()), "lr": 0.05},
            {"params": list(self.discovered_hinge_blocks.parameters()), "lr": 0.002},
            {"params": list(self.regime_slot_memory.parameters()), "lr": 0.003},
            {"params": list(self.neural_residual_transition_head.parameters()), "lr": 0.004},
        ]
        if self.use_latent_pivot:
            params.append({"params": list(self.latent_slot_transition_model.parameters()), "lr": 0.003})
        self.joint_optimizer = torch.optim.Adam(params)

        self.gamma = np.zeros(6, dtype=np.float32)
        self.driver_axis = np.arange(6, dtype=np.int32)
        self.use_outcome_node = False
        self.node_lut = np.zeros((5, self.LUT_POINTS, 6), dtype=np.float32)
        self.gamma_t = torch.zeros(6, dtype=torch.float32)
        self.driver_axis_t = torch.arange(6, dtype=torch.long)
        self.node_lut_t = torch.zeros((5, self.LUT_POINTS, 6), dtype=torch.float32)
        self._lut_grid = np.linspace(-2.5, 2.5, self.LUT_POINTS, dtype=np.float32)[:, None]
        self._cand_lut_cache: Dict[Tuple[int, Tuple[int, ...]], np.ndarray] = {}
        self.est_noise_floor = 0.042

        self.episodes: List[Dict[str, Any]] = []
        self.library = CrossRegimeRelationLibrary(
            self.NON_SELF_SLOTS,
            nonoverlapping_memory=self.nonoverlapping_memory,
            per_regime_isolation=self.per_regime_isolation,
        )
        self.discovered_specs: Dict[int, Dict[str, Any]] = {}
        self.anchor_memory: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self.regime_discovered_specs: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self.evaluated_segs: set[Tuple[int, int]] = set()
        self.active_slots: set[int] = set()
        self.early_old_slots: set[int] = set()
        self.tentative_high_var_slots: set[int] = set()
        self.events: List[Dict[str, Any]] = []
        self.detected_changepoints: List[int] = []
        self.segments: List[Tuple[int, int]] = [(0, 0)]
        self.ep_regime_map: List[int] = []
        self.current_seg_start = 0
        self.current_regime_id = 0
        self.num_regimes = 1
        self.regime_active_slots: Dict[int, set[int]] = {0: set()}
        self.compositional_regime_id = 0

        self.regime_visits: Dict[int, int] = {s: 0 for s in self.NON_SELF_SLOTS}
        self.total_visits: Dict[int, int] = {s: 0 for s in self.NON_SELF_SLOTS}
        self.recent_visits: Dict[int, float] = {s: 0.0 for s in self.NON_SELF_SLOTS}
        self.episodes_since_visit: Dict[int, int] = {s: 0 for s in self.NON_SELF_SLOTS}
        self.regime_tail_err: Dict[int, float] = {s: 0.0 for s in self.NON_SELF_SLOTS}
        self.tentative_specs: Dict[int, Dict[str, Any]] = {}
        self.tentative_counts: Dict[int, Tuple[int, int]] = {}
        self.fisher_diag: Dict[int, float] = {s: 0.1 for s in self.NON_SELF_SLOTS}
        self._action_queue: List[int] = []
        self.updates = 0
        self.slot_scale_nonzero_after_finalize = False
        self.regime_prior_alters_forward = False

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_state: Dict[str, Any],
        v09_backbone: Any,
        features_fn: Callable[[np.ndarray], np.ndarray],
        prediction_cls: Any,
        sparse_cls: Any,
        advance_fn: Callable[[np.ndarray, Any, np.ndarray], np.ndarray],
        initial_fn: Callable[[np.ndarray], np.ndarray],
    ) -> "BlindUnifiedLearner":
        obj = cls(
            arm=str(ckpt_state["ablation"]),
            v09_backbone=v09_backbone,
            seed=int(ckpt_state["seed"]),
            features_fn=features_fn,
            prediction_cls=prediction_cls,
            sparse_cls=sparse_cls,
            advance_fn=advance_fn,
            initial_fn=initial_fn,
        )
        obj.no_plan_use_hinges = bool(ckpt_state.get("no_plan_use_hinges", False))
        obj.res_scale = float(ckpt_state.get("res_scale", 0.14))
        obj.sgd_head.load_state_dict(ckpt_state["sgd_head"])
        obj.regime_gate_params.load_state_dict(ckpt_state["regime_gate_params"])
        obj.discovered_hinge_blocks.load_state_dict(ckpt_state["discovered_hinge_blocks"])
        obj.neural_residual_transition_head.load_state_dict(ckpt_state["neural_residual_transition_head"])
        obj.regime_slot_memory.load_state_dict(ckpt_state["regime_slot_memory"])
        obj.latent_slot_transition_model.load_state_dict(ckpt_state["latent_slot_transition_model"])

        obj.gamma = np.asarray(ckpt_state["gamma"], dtype=np.float32).copy()
        obj.driver_axis = np.asarray(ckpt_state["driver_axis"], dtype=np.int32).copy()
        obj.node_lut = np.asarray(ckpt_state["node_lut"], dtype=np.float32).copy()
        obj.use_outcome_node = bool(ckpt_state["use_outcome_node"])
        obj.gamma_t = torch.as_tensor(obj.gamma, dtype=torch.float32)
        obj.driver_axis_t = torch.as_tensor(obj.driver_axis, dtype=torch.long)
        obj.node_lut_t = torch.as_tensor(obj.node_lut, dtype=torch.float32)

        obj.active_slots = {int(s) for s in ckpt_state["active_slots"]}
        obj.early_old_slots = {int(s) for s in ckpt_state["early_old_slots"]}
        obj.compositional_regime_id = int(ckpt_state["compositional_regime_id"])
        obj.num_regimes = int(ckpt_state["num_regimes"])
        obj.regime_active_slots = {
            int(r): {int(s) for s in slots}
            for r, slots in ckpt_state["regime_active_slots"].items()
        }
        obj.discovered_specs = {int(s): copy.deepcopy(sp) for s, sp in ckpt_state["discovered_specs"].items()}
        obj.regime_discovered_specs = {}
        for rk, rv in ckpt_state["regime_discovered_specs"].items():
            if isinstance(rk, tuple):
                r_i, s_i = int(rk[0]), int(rk[1])
            else:
                parts = str(rk).split("_", 1)
                r_i, s_i = int(parts[0]), int(parts[1])
            obj.regime_discovered_specs[(r_i, s_i)] = copy.deepcopy(rv)
        obj.events = copy.deepcopy(ckpt_state["gate_events"])
        obj.detected_changepoints = list(ckpt_state.get("detected_changepoints", []))
        obj.segments = [tuple(seg) for seg in ckpt_state.get("segments", [(0, 0)])]
        return obj

    def _prepare(self, x: np.ndarray, a: np.ndarray, source: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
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
        scale = (self.LUT_POINTS - 1.0) / 5.0
        if np.all(self.driver_axis == self.driver_axis[0]):
            drv = int(self.driver_axis[0])
            pos = np.clip((x_obs[:, drv] + 2.5) * scale, 0.0, self.LUT_MAX_IDX).astype(np.float32)
            idx = pos.astype(np.int32)
            frac = (pos - idx)[:, None]
            return ((1.0 - frac) * table[act_arr, idx] + frac * table[act_arr, idx + 1]).astype(np.float32)
        out = np.zeros((len(act_arr), 6), dtype=np.float32)
        for d in range(6):
            drv = int(self.driver_axis[d])
            pos = np.clip((x_obs[:, drv] + 2.5) * scale, 0.0, self.LUT_MAX_IDX).astype(np.float32)
            idx = pos.astype(np.int32)
            frac = pos - idx
            out[:, d] = (1.0 - frac) * table[act_arr, idx, d] + frac * table[act_arr, idx + 1, d]
        return out

    def _lut_lookup_torch(self, x_obs: torch.Tensor, act_t: torch.Tensor) -> torch.Tensor:
        scale = (self.LUT_POINTS - 1.0) / 5.0
        if torch.all(self.driver_axis_t == self.driver_axis_t[0]):
            drv = int(self.driver_axis_t[0].item())
            pos = torch.clamp((x_obs[:, drv] + 2.5) * scale, 0.0, self.LUT_MAX_IDX)
            idx = pos.long()
            frac = (pos - idx.to(x_obs.dtype))[:, None]
            g_val = (1.0 - frac) * self.node_lut_t[act_t, idx] + frac * self.node_lut_t[act_t, idx + 1]
            return self.gamma_t[None, :] * x_obs + g_val
        cols = []
        for d in range(6):
            drv = int(self.driver_axis_t[d].item())
            pos = torch.clamp((x_obs[:, drv] + 2.5) * scale, 0.0, self.LUT_MAX_IDX)
            idx = pos.long()
            frac = pos - idx.to(x_obs.dtype)
            g_d = (1.0 - frac) * self.node_lut_t[act_t, idx, d] + frac * self.node_lut_t[act_t, idx + 1, d]
            cols.append(self.gamma_t[d] * x_obs[:, d] + g_d)
        return torch.stack(cols, dim=1)

    def _compile_lut_for_action(self, bank_x: np.ndarray, bank_r: np.ndarray, bw: float = 0.04) -> np.ndarray:
        if len(bank_x) == 0:
            return np.zeros((self.LUT_POINTS, 6), dtype=np.float32)
        grid = self._lut_grid

        def _ll_smooth(x_1d: np.ndarray, y_mat: np.ndarray) -> np.ndarray:
            dx = x_1d[None, :] - grid
            w = np.exp(-0.5 * (dx / bw) ** 2)
            s0 = np.sum(w, axis=1) + 1e-8
            if not self.nodebank_isolation:
                return ((w / s0[:, None]) @ y_mat).astype(np.float32)
            s1 = np.sum(w * dx, axis=1)
            s2 = np.sum(w * dx * dx, axis=1) + 1e-4 * s0
            det = np.maximum(s0 * s2 - s1 * s1, 1e-8)
            w_ll = w * (s2[:, None] - s1[:, None] * dx) / det[:, None]
            return (w_ll @ y_mat).astype(np.float32)

        if np.all(self.driver_axis == self.driver_axis[0]):
            drv = int(self.driver_axis[0])
            return _ll_smooth(bank_x[:, drv], bank_r)
        lut = np.zeros((self.LUT_POINTS, 6), dtype=np.float32)
        for d in range(6):
            drv = int(self.driver_axis[d])
            lut[:, d] = _ll_smooth(bank_x[:, drv], bank_r[:, d : d + 1])[:, 0]
        return lut

    def _compile_trimmed_lut(self, xa: np.ndarray, ga: np.ndarray) -> np.ndarray:
        bw = 0.055 if len(xa) < 40 else (0.036 if self.nodebank_isolation else 0.04)
        lut_tmp = self._compile_lut_for_action(xa, ga, bw=bw)
        pred_tmp = self._lut_lookup_np(xa, np.zeros(len(xa), dtype=np.int64), lut=lut_tmp[None])
        abs_r = np.abs(ga - pred_tmp)
        row_max = np.max(abs_r, axis=1)
        med_r = float(np.median(row_max))
        thr = min(0.16, max(0.085, 2.8 * med_r))
        keep = row_max < thr
        if keep.sum() >= 12:
            lut_tmp = self._compile_lut_for_action(xa[keep], ga[keep], bw=bw)
        return lut_tmp

    def _episode_excl_mask(self, ep: Dict[str, Any], extra_excl: set[int]) -> np.ndarray:
        rt = ep["route"]
        mask = np.max(np.abs(ep["x"][:, :6]), axis=1) <= 1.45
        if self.per_regime_isolation:
            ep_idx = int(ep["id"])
            ep_reg = self.ep_regime_map[ep_idx] if ep_idx < len(self.ep_regime_map) else self.current_regime_id
            excl = self.regime_active_slots.get(ep_reg, set()) | self.tentative_high_var_slots | extra_excl
        else:
            excl = self.active_slots | extra_excl
        for s_ex in excl:
            mask &= rt[:, s_ex] == 0
        return mask

    def _detect_tentative_high_var_slots(self, base_excl: set[int]) -> set[int]:
        xs, as_, ys, rts = [], [], [], []
        for ep in self.episodes:
            mask = self._episode_excl_mask(ep, base_excl)
            if mask.any():
                xs.append(ep["x"][mask, :6])
                as_.append(ep["a"][mask])
                ys.append(ep["y"][mask])
                rts.append(ep["route"][mask])
        if not xs:
            return set()
        X32 = np.concatenate(xs).astype(np.float32)
        A32 = np.concatenate(as_)
        Y32 = np.concatenate(ys).astype(np.float32)
        RT32 = np.concatenate(rts).astype(np.float32)
        G32 = (Y32 - self.gamma[None, :] * X32).astype(np.float32)
        drv = int(self.driver_axis[0])

        detected: set[int] = set()
        for act in range(5):
            ma = A32 == act
            if int(ma.sum()) < 14:
                continue
            xa = X32[ma]
            ga = G32[ma]
            rta = RT32[ma]
            if len(xa) > 160:
                sub = np.linspace(0, len(xa) - 1, 160, dtype=np.int64)
                xa, ga, rta = xa[sub], ga[sub], rta[sub]
            bw = 0.07 if len(xa) < 45 else 0.045
            xd = xa[:, drv]
            K = np.exp(-0.5 * ((xd[:, None] - xd[None, :]) / bw) ** 2).astype(np.float32)
            cand_slots = [s for s in self.NON_SELF_SLOTS if (s - 5) % 5 == act and s not in base_excl]
            for _it in range(2):
                slot_scores: List[Tuple[int, float, float]] = []
                for s in cand_slots:
                    if s in detected:
                        continue
                    ms = rta[:, s] > 0
                    if int(ms.sum()) < 2:
                        continue
                    keep_other = rta[:, s] == 0
                    for s_det in detected:
                        keep_other &= rta[:, s_det] == 0
                    if int(keep_other.sum()) < 8:
                        continue
                    W = K[ms][:, keep_other]
                    W = W / (np.sum(W, axis=1, keepdims=True) + 1e-8)
                    pred_s = W @ ga[keep_other]
                    res_s = ga[ms] - pred_s
                    p85 = float(np.percentile(np.max(np.abs(res_s), axis=1), 85))
                    mse_s = float(np.mean(res_s ** 2))
                    m_base = keep_other
                    if int(m_base.sum()) >= 8:
                        Kb = K[m_base][:, keep_other].copy()
                        np.fill_diagonal(Kb, 0.0)
                        Wb = Kb / (np.sum(Kb, axis=1, keepdims=True) + 1e-8)
                        rb = ga[m_base] - (Wb @ ga[keep_other])
                        base_p85 = float(np.percentile(np.max(np.abs(rb), axis=1), 85))
                        base_mse = float(np.mean(rb ** 2))
                    else:
                        base_p85, base_mse = 0.04, 0.0008
                    if p85 > max(0.082, 2.0 * base_p85) and mse_s > max(0.0018, 2.2 * base_mse):
                        slot_scores.append((s, p85, mse_s))
                if not slot_scores:
                    break
                slot_scores.sort(key=lambda x: x[2], reverse=True)
                for s, _, _ in slot_scores:
                    test_other = np.ones(len(rta), dtype=bool)
                    for s_det in detected | {s}:
                        test_other &= rta[:, s_det] == 0
                    if int(test_other.sum()) >= max(8, int(0.20 * len(rta))):
                        detected.add(s)
        return detected

    def _fit_node_params(self, excl_slots: set[int], refit_axes: bool = True) -> bool:
        xs, as_, ys = [], [], []
        for bound in (1.45, 2.5):
            xs.clear()
            as_.clear()
            ys.clear()
            for ep in self.episodes:
                rt = ep["route"]
                x_e = ep["x"]
                mask = np.max(np.abs(x_e[:, :6]), axis=1) <= bound
                if self.per_regime_isolation:
                    ep_idx = int(ep["id"])
                    ep_reg = self.ep_regime_map[ep_idx] if ep_idx < len(self.ep_regime_map) else self.current_regime_id
                    ep_excl = self.regime_active_slots.get(ep_reg, set()) | excl_slots
                else:
                    ep_excl = excl_slots
                for s_ex in ep_excl:
                    mask &= rt[:, s_ex] == 0
                if mask.any():
                    xs.append(x_e[mask, :6])
                    as_.append(ep["a"][mask])
                    ys.append(ep["y"][mask])
            if sum(len(arr) for arr in xs) >= 40:
                break
        if not xs or sum(len(arr) for arr in xs) < 24:
            return False

        X_full = np.concatenate(xs).astype(np.float64)
        A_full = np.concatenate(as_)
        Y_full = np.concatenate(ys).astype(np.float64)

        if refit_axes or not self.use_outcome_node:
            if len(X_full) > 240:
                sub = np.linspace(0, len(X_full) - 1, 240, dtype=np.int64)
                X, A, Y = X_full[sub], A_full[sub], Y_full[sub]
            else:
                X, A, Y = X_full, A_full, Y_full

            centers = np.linspace(-0.85, 0.85, 11)[None, :]
            act_oh = np.eye(5, dtype=np.float64)[A]
            rbfs = [
                np.hstack([act_oh[:, act : act + 1] * np.exp(-0.5 * ((X[:, k : k + 1] - centers) / 0.14) ** 2) for act in range(5)])
                for k in range(6)
            ]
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
            inlier = np.max(np.abs(Y - Y_hat1), axis=1) < 0.16
            Xc, Ac, Yc = (X[inlier], A[inlier], Y[inlier]) if inlier.sum() >= 16 else (X, A, Y)
            reg_clean = 1e-3 * np.eye(56)
            reg_clean[0, 0] = 0.0
            act_oh_c = np.eye(5, dtype=np.float64)[Ac]
            for d in range(6):
                if np.mean((Yc[:, d] - Xc[:, d]) ** 2) < 1e-5:
                    self.gamma[d] = 1.0
                    continue
                k = int(drv_est[d])
                rk = np.exp(-0.5 * ((Xc[:, k : k + 1] - centers) / 0.14) ** 2)
                act_rk = np.hstack([act_oh_c[:, act : act + 1] * rk for act in range(5)])
                des = np.column_stack((Xc[:, d], act_rk))
                b = np.linalg.solve(des.T @ des + reg_clean, des.T @ Yc[:, d])
                self.gamma[d] = float(np.clip(b[0], 0.0, 0.98))
            self.driver_axis = drv_est

        self.use_outcome_node = True
        X32 = X_full.astype(np.float32)
        Y32 = Y_full.astype(np.float32)
        G_full = (Y32 - self.gamma[None, :] * X32).astype(np.float32)
        inlier_res = []
        for act in range(5):
            ma = A_full == act
            if not ma.any():
                self.node_lut[act] = 0.0
                continue
            xa = X32[ma]
            ga = G_full[ma]
            if len(xa) > 200:
                idx_a = np.linspace(0, len(xa) - 1, 200, dtype=np.int64)
                xa, ga = xa[idx_a], ga[idx_a]
            lut_tmp = self._compile_trimmed_lut(xa, ga)
            self.node_lut[act] = lut_tmp
            pred_a = self._lut_lookup_np(xa, np.zeros(len(xa), dtype=np.int64), lut=lut_tmp[None])
            inlier_res.append(np.abs(ga - pred_a))
        if inlier_res:
            cat_r = np.concatenate(inlier_res, axis=0)
            mad = float(np.median(cat_r)) * 1.4826
            self.est_noise_floor = float(np.clip(mad, 0.032, 0.060))
        self.gamma_t = torch.as_tensor(self.gamma, dtype=torch.float32)
        self.driver_axis_t = torch.as_tensor(self.driver_axis, dtype=torch.long)
        self.node_lut_t = torch.as_tensor(self.node_lut, dtype=torch.float32)
        self._cand_lut_cache.clear()
        return True

    def _build_node_bank(self, excl_slots: set[int]) -> None:
        if len(self.episodes) < 4:
            self.use_outcome_node = False
            return
        E = len(self.episodes)
        if not self.nodebank_isolation:
            self.tentative_high_var_slots.clear()
            if not self._fit_node_params(excl_slots, refit_axes=True):
                self.use_outcome_node = False
            return
        if E <= 48 or E % 16 == 0 or not self.use_outcome_node:
            self.tentative_high_var_slots.clear()
            if not self._fit_node_params(excl_slots, refit_axes=True):
                self.use_outcome_node = False
                return
            tent = self._detect_tentative_high_var_slots(excl_slots)
            if tent:
                self.tentative_high_var_slots = set(tent)
                if not self._fit_node_params(excl_slots | self.tentative_high_var_slots, refit_axes=True):
                    self.tentative_high_var_slots.clear()
                    self._fit_node_params(excl_slots, refit_axes=True)
        else:
            if not self._fit_node_params(excl_slots | self.tentative_high_var_slots, refit_axes=False):
                self.tentative_high_var_slots.clear()
                if not self._fit_node_params(excl_slots, refit_axes=True):
                    self.use_outcome_node = False

    def _candidate_action_lut(self, reg_id: int, tgt_a: int, cand_slot: int) -> np.ndarray:
        if self.per_regime_isolation:
            excl_for_reg = self.regime_active_slots.get(reg_id, set()) | self.tentative_high_var_slots | {cand_slot}
        else:
            excl_for_reg = self.active_slots | {cand_slot}
        cache_key = (int(tgt_a), tuple(sorted(excl_for_reg)))
        cached = self._cand_lut_cache.get(cache_key)
        if cached is not None:
            return cached
        xs, ys = [], []
        for ep in self.episodes:
            rt = ep["route"]
            ma = ep["a"] == tgt_a
            if not ma.any():
                continue
            mask = ma & (np.max(np.abs(ep["x"][:, :6]), axis=1) <= 1.35)
            if self.per_regime_isolation:
                ep_idx = int(ep["id"])
                ep_reg = self.ep_regime_map[ep_idx] if ep_idx < len(self.ep_regime_map) else self.current_regime_id
                excl = self.regime_active_slots.get(ep_reg, set()) | excl_for_reg
            else:
                excl = excl_for_reg
            for s_ex in excl:
                mask &= rt[:, s_ex] == 0
            if mask.any():
                xs.append(ep["x"][mask, :6])
                ys.append(ep["y"][mask])
        if not xs:
            self._cand_lut_cache[cache_key] = self.node_lut[tgt_a]
            return self.node_lut[tgt_a]
        xa = np.concatenate(xs).astype(np.float32)
        ya = np.concatenate(ys).astype(np.float32)
        if len(xa) > 180:
            idx_a = np.linspace(0, len(xa) - 1, 180, dtype=np.int64)
            xa, ya = xa[idx_a], ya[idx_a]
        ga = (ya - self.gamma[None, :] * xa).astype(np.float32)
        lut_tmp = self._compile_trimmed_lut(xa, ga)
        self._cand_lut_cache[cache_key] = lut_tmp
        return lut_tmp

    def _ep_node_residual(
        self,
        ep: Dict[str, Any],
        cand_slot: Optional[int] = None,
        cand_lut: Optional[np.ndarray] = None,
        base_node_y: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if not self.use_outcome_node:
            return ep["y_minus_base"]
        x6 = ep["x"][:, :6]
        a = ep["a"]
        y = ep["y"]
        y_node = (self.gamma[None, :] * x6 + self._lut_lookup_np(x6, a)) if base_node_y is None else base_node_y.copy()
        if cand_slot is not None and cand_lut is not None:
            tgt_a = (cand_slot - 5) % 5
            m_t = a == tgt_a
            if m_t.any():
                g_t = self._lut_lookup_np(x6[m_t], np.zeros(int(m_t.sum()), dtype=np.int64), lut=cand_lut[None])
                y_node[m_t] = (self.gamma[None, :] * x6[m_t] + g_t).astype(np.float32)
        return (y - y_node).astype(np.float32)

    def _segment_episodes(self, ep_node_res: List[np.ndarray]) -> List[Tuple[int, int]]:
        E = len(self.episodes)
        min_seg = 6
        if E < 2 * min_seg or not self.use_outcome_node:
            self.segments = [(0, E)]
            self.ep_regime_map = [0] * E
            return self.segments

        M_visit = np.zeros((E, 20), dtype=np.float64)
        M_spike = np.zeros((E, 20), dtype=np.float64)
        M_rms = np.zeros((E, 20), dtype=np.float64)
        amp_thr = max(0.082, 2.25 * self.est_noise_floor)
        rms_floor = 1e-3 if self.nodebank_isolation else 1e-4
        for i, (ep, r_node) in enumerate(zip(self.episodes, ep_node_res)):
            rt = ep["route"]
            for j, s in enumerate(self.NON_SELF_SLOTS):
                m = rt[:, s] > 0
                if m.any():
                    M_visit[i, j] = 1.0
                    r_m = r_node[m]
                    if float(np.max(np.abs(r_m))) > amp_thr:
                        M_spike[i, j] = 1.0
                    M_rms[i, j] = math.log(max(float(np.mean(r_m * r_m)), rms_floor))

        def _ll(k: np.ndarray, n: np.ndarray, smooth: float = 0.25) -> np.ndarray:
            p = (k + smooth) / (n + 2.0 * smooth)
            return k * np.log(p) + (n - k) * np.log(1.0 - p)

        cps: List[int] = []
        norm_w = 0.06 if self.nodebank_isolation else 0.12
        norm_pen = 1.0 if self.nodebank_isolation else 0.8
        thresh = 3.35 if self.nodebank_isolation else 2.9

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
                glr[valid] = _ll(kL[valid], nL[valid]) + _ll(kR[valid], nR[valid]) - _ll(kL[valid] + kR[valid], nL[valid] + nR[valid])
                score = float(np.sum(np.maximum(0.0, glr - 1.30)) + 0.5 * np.max(glr))
                mL = (M_visit[lo:t] * M_rms[lo:t]).sum(axis=0) / np.maximum(nL, 1.0)
                mR = (M_visit[t:hi] * M_rms[t:hi]).sum(axis=0) / np.maximum(nR, 1.0)
                denom = np.maximum(nL + nR, 1.0)
                norm_shift = np.where(valid, ((nL * nR) / denom) * ((mL - mR) ** 2) * norm_w, 0.0)
                score += float(np.sum(np.maximum(0.0, norm_shift - norm_pen)))
                if score > best_score:
                    best_score = score
                    best_t = t
            if best_score >= thresh and best_t > 0:
                cps.append(best_t)
                _recurse(lo, best_t)
                _recurse(best_t, hi)

        _recurse(0, E)
        cps = sorted(set(cps))

        if self.nodebank_isolation:
            first_hi = cps[0] if cps else E
            early_cap = min(first_hi, 40)
            if first_hi >= 22 and early_cap >= 2 * min_seg:
                best_early_t = -1
                best_early_score = 0.0
                for t in range(min_seg, early_cap - min_seg + 1):
                    nL = M_visit[0:t].sum(axis=0)
                    kL = M_spike[0:t].sum(axis=0)
                    nR = M_visit[t:early_cap].sum(axis=0)
                    kR = M_spike[t:early_cap].sum(axis=0)
                    onset = (kL == 0) & (kR >= 3)
                    valid = (nL >= 2) & (nR >= 3) & onset
                    if not valid.any():
                        continue
                    glr2 = np.zeros(20, dtype=np.float64)
                    glr2[valid] = 2.0 * (_ll(kL[valid], nL[valid], 0.1) + _ll(kR[valid], nR[valid], 0.1) - _ll(kL[valid] + kR[valid], nL[valid] + nR[valid], 0.1))
                    mL = (M_visit[0:t] * M_rms[0:t]).sum(axis=0) / np.maximum(nL, 1.0)
                    mR = (M_visit[t:early_cap] * M_rms[t:early_cap]).sum(axis=0) / np.maximum(nR, 1.0)
                    rms_jump = np.where(valid, np.maximum(0.0, mR - mL), 0.0)
                    sc_early = glr2 + 0.6 * rms_jump
                    mx = float(np.max(sc_early))
                    if mx >= best_early_score - 1e-6:
                        best_early_score = max(best_early_score, mx)
                        best_early_t = t
                if best_early_score >= 3.2 and best_early_t > 0:
                    cps.append(best_early_t)
                    cps = sorted(set(cps))

        self.detected_changepoints = cps
        bounds = [0] + cps + [E]
        self.segments = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
        self.ep_regime_map = [0] * E
        for r_idx, (a_idx, b_idx) in enumerate(self.segments):
            r_clamped = min(r_idx, self.MAX_REGIMES - 1)
            for ei in range(a_idx, b_idx):
                self.ep_regime_map[ei] = r_clamped
        return self.segments

    def _update_regime_trackers(self, seg_start: int, reg_idx: int, ep_node_res: List[np.ndarray]) -> None:
        if seg_start != self.current_seg_start:
            self.current_seg_start = seg_start
        self.current_regime_id = min(reg_idx, self.MAX_REGIMES - 1)
        self.num_regimes = max(self.num_regimes, min(len(self.segments), self.MAX_REGIMES))
        for r_i in range(self.num_regimes):
            self.regime_active_slots.setdefault(r_i, set())
        self.regime_visits = {s: 0 for s in self.NON_SELF_SLOTS}
        self.regime_tail_err = {s: 0.0 for s in self.NON_SELF_SLOTS}
        self.tentative_specs.clear()
        self.tentative_counts.clear()

        cur_active = self.regime_active_slots.get(self.current_regime_id, set()) if self.per_regime_isolation else self.active_slots
        slot_x: Dict[int, List[np.ndarray]] = {s: [] for s in self.NON_SELF_SLOTS}
        slot_r: Dict[int, List[np.ndarray]] = {s: [] for s in self.NON_SELF_SLOTS}
        for ep, r_node in zip(self.episodes[seg_start:], ep_node_res[seg_start:]):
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
                if s not in cur_active and (errs > 0.08).sum() >= 2 and len(xx) >= 4:
                    tspec = _fit_relation(xx, rr, np.full(6, 0.05), min_rows=4, min_active=2, min_inactive=1)
                    if tspec is not None:
                        self.tentative_specs[s] = tspec
                        u = tspec["s_dir"] * xx[:, tspec["k"]]
                        self.tentative_counts[s] = (int((u > tspec["th"] + 0.035).sum()), int((u < tspec["th"] - 0.02).sum()))
                        phi = np.maximum(u - tspec["th"], 0.0)
                        self.fisher_diag[s] = float(np.sum(phi * phi) + 0.1)
                    elif len(xx) >= 6:
                        best_lin = None
                        for d_ax in range(6):
                            yd = rr[:, d_ax].astype(np.float64)
                            var_y = float(np.var(yd))
                            if var_y < 0.002:
                                continue
                            for k_ax in range(6):
                                xk = xx[:, k_ax].astype(np.float64)
                                var_x = float(np.var(xk))
                                if var_x < 0.005:
                                    continue
                                mx, my = float(np.mean(xk)), float(np.mean(yd))
                                a_lin = float(np.mean((xk - mx) * (yd - my)) / var_x)
                                if not (0.18 < abs(a_lin) < 5.0):
                                    continue
                                b_lin = my - a_lin * mx
                                r2_lin = 1.0 - float(np.mean((yd - (a_lin * xk + b_lin)) ** 2)) / var_y
                                if r2_lin >= 0.65 and (best_lin is None or r2_lin > best_lin[0]):
                                    th_x = float(np.clip(-b_lin / a_lin, -0.75, 0.75))
                                    s_dir = 1.0 if mx >= th_x else -1.0
                                    th_u = th_x if s_dir > 0 else -th_x
                                    best_lin = (r2_lin, k_ax, d_ax, s_dir, th_u, a_lin * s_dir)
                        if best_lin is not None:
                            _, k_ax, d_ax, s_dir, th_u, c_est = best_lin
                            self.tentative_specs[s] = {
                                "k": int(k_ax),
                                "d": int(d_ax),
                                "s_dir": float(s_dir),
                                "th": float(th_u),
                                "c": float(c_est),
                            }
                            self.tentative_counts[s] = (int(len(xx)), 0)
                            self.fisher_diag[s] = float(len(xx) * 0.1 + 0.1)
            sp_cur = self.regime_discovered_specs.get((self.current_regime_id, s)) if self.per_regime_isolation else self.discovered_specs.get(s)
            if sp_cur is not None and slot_x[s]:
                xx = np.concatenate(slot_x[s], axis=0)
                u = sp_cur["s_dir"] * xx[:, sp_cur["k"]]
                self.tentative_counts[s] = (int((u > sp_cur["th"] + 0.035).sum()), int((u < sp_cur["th"] - 0.02).sum()))
            elif s in self.library.posteriors and s not in self.tentative_specs:
                post = self.library.posteriors[s]
                self.tentative_specs[s] = dict(post["spec"])
                self.tentative_counts[s] = self.library.support_counts.get(s, (0, 0))

    def _step_obs_batch(self, obs6: np.ndarray, p_a: np.ndarray, a: np.ndarray) -> np.ndarray:
        if not self.use_outcome_node:
            return obs6
        nxt = self.gamma[None, :] * obs6 + self._lut_lookup_np(obs6, a)
        valid = (p_a >= 0) & (p_a != a)
        cur_active = self.regime_active_slots.get(self.current_regime_id, set()) if self.per_regime_isolation else self.active_slots
        if valid.any():
            slots = 5 + 5 * p_a + a
            for s in np.unique(slots[valid]):
                s_int = int(s)
                m = valid & (slots == s_int)
                if s_int in cur_active:
                    r_blk = self.current_regime_id if self.per_regime_isolation else 0
                    w_s = self.discovered_hinge_blocks.blocks[r_blk, s_int].detach().numpy() * 1.45
                    nxt[m] = nxt[m] + _eval_hinge_block(obs6[m], w_s)
                elif s_int in self.tentative_specs:
                    w_s = _make_hinge_block(self.tentative_specs[s_int])
                    nxt[m] = nxt[m] + _eval_hinge_block(obs6[m], w_s)
        return np.clip(nxt, -3.5, 3.5).astype(np.float32)

    def _info_gain_batch(self, slots: np.ndarray, obs6: np.ndarray, step_idx: int, drv: int) -> np.ndarray:
        n = len(slots)
        scores = np.zeros(n, dtype=np.float64)
        valid = (slots >= 5) & (slots < 30)
        non_drv_mag = np.sum(np.abs(obs6), axis=1) - np.abs(obs6[:, drv])
        max_non_drv = np.max(np.abs(np.delete(obs6, drv, axis=1)), axis=1)
        cur_active = self.regime_active_slots.get(self.current_regime_id, set()) if self.per_regime_isolation else self.active_slots
        for s in np.unique(slots[valid]):
            s_int = int(s)
            m = valid & (slots == s_int)
            vis = self.regime_visits.get(s_int, 0)
            tot_v = self.total_visits.get(s_int, 0)
            rec_v = self.recent_visits.get(s_int, 0.0)
            stale = self.episodes_since_visit.get(s_int, 0)
            need = (
                1.4 / (1.0 + 0.18 * vis)
                + (0.9 if vis < 8 else 0.0)
                + (0.6 if tot_v < 14 else 0.0)
                + 1.1 / (1.0 + 0.45 * rec_v)
                + 0.35 * min(stale, 8)
            )
            post = self.library.regime_posteriors.get((self.current_regime_id, s_int)) if self.per_regime_isolation else self.library.posteriors.get(s_int)
            if post is None:
                post = self.library.posteriors.get(s_int)
            tail_err = self.regime_tail_err.get(s_int, 0.0)
            pip = float(post["pip"]) if post is not None else 0.0
            if s_int in cur_active:
                na, ni = self.library.regime_support_counts.get((self.current_regime_id, s_int), self.library.support_counts.get(s_int, (6, 4)))
                unc = 0.25 if (na >= 6 and ni >= 3) else 1.2
            elif post is not None:
                ent = -(pip * math.log(max(pip, 1e-6)) + (1.0 - pip) * math.log(max(1.0 - pip, 1e-6)))
                unc = 1.5 * ent + 1.8 * min(tail_err / 0.11, 1.5)
            else:
                unc = 2.1 * min(tail_err / 0.11, 1.5)

            sc_m = np.full(int(m.sum()), need + unc, dtype=np.float64)
            spec = self.tentative_specs.get(s_int) or (self.regime_discovered_specs.get((self.current_regime_id, s_int)) if self.per_regime_isolation else self.discovered_specs.get(s_int))
            confident_straddle = (s_int in cur_active) or (tail_err > max(0.082, 2.1 * self.est_noise_floor)) or (pip >= 0.40)
            if spec is not None and confident_straddle:
                u = spec["s_dir"] * obs6[m, spec["k"]]
                phi = np.maximum(u - spec["th"], 0.0)
                dopt = 0.75 * np.log1p((phi * phi) / max(self.fisher_diag.get(s_int, 0.1), 0.1))
                na, ni = self.library.support_counts.get(s_int, self.tentative_counts.get(s_int, (0, 0)))
                straddle_w = 3.2
                if s_int not in cur_active or na < 6 or ni < 3:
                    act_side = u > spec["th"] + 0.035
                    inact_side = u < spec["th"] - 0.02
                    if na < 8:
                        sc_m[act_side] += straddle_w / (1.0 + 0.22 * na)
                    if ni < 5:
                        sc_m[inact_side] += straddle_w / (1.0 + 0.22 * ni)
                    if na < 6:
                        sc_m[act_side] += 0.7 * np.minimum(u[act_side] - spec["th"], 0.6)
                    if ni < 3:
                        sc_m[inact_side] += 0.7 * np.minimum(spec["th"] - u[inact_side], 0.6)
                    near = np.abs(u - spec["th"]) < 0.25
                    sc_m[near] += 0.8
                sc_m += dopt
                if step_idx == 0 and s_int in cur_active:
                    sc_m[u > spec["th"] + 0.05] += 0.65
            else:
                sc_m += 0.35 * np.minimum(max_non_drv[m], 1.5)
            if step_idx >= 1:
                sc_m += 0.55 * np.minimum(non_drv_mag[m], 2.5)
                sc_m += 0.75 * (max_non_drv[m] > 0.35)
            scores[m] = sc_m
        if not valid.all():
            scores[~valid] = 0.25
        return scores

    def select_action(self, history: np.ndarray, ep_idx: int, t: int) -> int:
        if ep_idx < 6:
            return int(self.rng.integers(5))

        if not self.use_infogain_probe:
            if t == 0:
                self._action_queue = []
            if self._action_queue and self.rng.random() > 0.10:
                return int(self._action_queue.pop(0))
            self._action_queue = []
            if self.rng.random() < 0.15:
                return int(self.rng.integers(5))
            prev_a = int(np.argmax(history[18:23])) if np.sum(history[18:23]) > 0 else -1
            if prev_a < 0:
                best_pair = (int(self.rng.integers(5)), int(self.rng.integers(5)))
                best_score = -1e9
                for a0 in range(5):
                    for a1 in range(5):
                        if a0 == a1:
                            continue
                        s = 5 + 5 * a0 + a1
                        need = 1.0 / (1.0 + 0.15 * self.regime_visits[s]) + (0.8 if self.regime_visits[s] < 10 else 0.0)
                        novel = 2.0 * min(self.regime_tail_err[s] / 0.14, 1.5) if s not in self.active_slots else 0.15
                        sc = need + novel + 0.04 * float(self.rng.random())
                        if sc > best_score:
                            best_score = sc
                            best_pair = (a0, a1)
                self._action_queue = [int(best_pair[1])]
                return int(best_pair[0])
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
        if self.rng.random() < 0.08:
            return int(self.rng.integers(5))

        prev_a = int(np.argmax(history[18:23])) if np.sum(history[18:23]) > 0 else -1
        x0 = history[:6].astype(np.float32)
        drv = int(self.driver_axis[0]) if self.use_outcome_node else 0
        rem_steps = 16 - t
        if rem_steps <= 1:
            return int(self.rng.integers(5))
        max_len = min(3, rem_steps)

        a0_cands = [a for a in range(5) if a != prev_a] if prev_a >= 0 else list(range(5))
        chains = []
        for a0 in a0_cands:
            for a1 in range(5):
                if a1 == a0:
                    continue
                if max_len == 2:
                    chains.append([a0, a1])
                else:
                    for a2 in range(5):
                        if a2 != a1:
                            chains.append([a0, a1, a2])
        seq_arr = np.asarray(chains, dtype=np.int64)
        n_seq = len(seq_arr)
        obs_cur = np.repeat(x0[None, :], n_seq, axis=0)
        p_cur = np.full(n_seq, prev_a, dtype=np.int64)
        total_scores = np.zeros(n_seq, dtype=np.float64)
        discounts = (1.0, 1.0, 0.90)
        for k_idx in range(max_len):
            a_k = seq_arr[:, k_idx]
            slots_k = np.where(p_cur >= 0, 5 + 5 * p_cur + a_k, -1)
            total_scores += discounts[k_idx] * self._info_gain_batch(slots_k, obs_cur, k_idx, drv)
            if k_idx + 1 < max_len:
                obs_cur = self._step_obs_batch(obs_cur, p_cur, a_k)
                p_cur = a_k
        total_scores += 0.15 * self.rng.random(n_seq)
        best_chain = seq_arr[int(np.argmax(total_scores))]
        self._action_queue = [int(a) for a in best_chain[1:]]
        return int(best_chain[0])

    def _sync_discovered_views(self) -> None:
        self.active_slots = set()
        self.discovered_specs = {}
        if self.per_regime_isolation:
            best_by_slot: Dict[int, Dict[str, Any]] = {}
            for (_, s), rec in self.anchor_memory.items():
                self.active_slots.add(s)
                prev = best_by_slot.get(s)
                if prev is None or (rec["hold_r2"], rec["hold_rows"]) > (prev["hold_r2"], prev["hold_rows"]):
                    best_by_slot[s] = rec
            for s, rec in best_by_slot.items():
                self.discovered_specs[s] = dict(rec["spec"])
        else:
            for (_, s), rec in self.anchor_memory.items():
                self.active_slots.add(s)
                self.discovered_specs[s] = dict(rec["spec"])

    def _grow(self) -> None:
        if len(self.episodes) < 8:
            return
        self._build_node_bank(set(self.active_slots))
        if not self.use_outcome_node:
            return

        base_node_ys = [
            (self.gamma[None, :] * ep["x"][:, :6] + self._lut_lookup_np(ep["x"][:, :6], ep["a"])).astype(np.float32)
            for ep in self.episodes
        ]
        ep_node_res = [(ep["y"] - bn).astype(np.float32) for ep, bn in zip(self.episodes, base_node_ys)]
        segments = self._segment_episodes(ep_node_res)
        last_seg = segments[-1]
        self._update_regime_trackers(last_seg[0], len(segments) - 1, ep_node_res)

        E = len(self.episodes)
        if self.nonoverlapping_memory:
            self.library.reset_segments()

        eval_segments: List[Tuple[int, int, int]] = []
        for r_idx, (a_idx, b_idx) in enumerate(segments):
            if b_idx - a_idx < 6:
                continue
            trim_a = a_idx + 1 if (a_idx > 0 and b_idx - a_idx >= 12) else a_idx
            seg_key = (trim_a, b_idx)
            if self.nonoverlapping_memory or b_idx >= E - 16 or seg_key not in self.evaluated_segs:
                eval_segments.append((r_idx, trim_a, b_idx))
        if (not self.nonoverlapping_memory) and E >= 16:
            win_lo = max(0, E - 16)
            if all(win_lo != sa for _, sa, sb in eval_segments if sb == E):
                eval_segments.append((min(len(segments) - 1, self.MAX_REGIMES - 1), win_lo, E))

        recomp_cache: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray]] = {}

        def _recomp_lookup(ep_id: int, slot: int, reg_id: int) -> Tuple[np.ndarray, np.ndarray]:
            excl_set = (self.regime_active_slots.get(reg_id, set()) | self.tentative_high_var_slots | {slot}) if self.per_regime_isolation else (self.active_slots | {slot})
            key = (ep_id, slot, tuple(sorted(excl_set)))
            if key in recomp_cache:
                return recomp_cache[key]
            ep = self.episodes[ep_id]
            m = ep["route"][:, slot] > 0
            if not m.any():
                res_pair = (np.zeros((0, 6), dtype=np.float32), np.zeros((0, 6), dtype=np.float32))
            else:
                tgt_a = (slot - 5) % 5
                cand_lut = self._candidate_action_lut(reg_id, tgt_a, slot)
                res_pair = (ep["x"][m, :6], self._ep_node_residual(ep, slot, cand_lut, base_node_ys[ep_id])[m])
            recomp_cache[key] = res_pair
            return res_pair

        for reg_idx, seg_a, seg_b in eval_segments:
            reg_id = min(reg_idx, self.MAX_REGIMES - 1)
            seg_eps = self.episodes[seg_a:seg_b]
            seg_key = (seg_a, seg_b)
            for s in self.NON_SELF_SLOTS:
                vis_eps = [ep for ep in seg_eps if np.any(ep["route"][:, s] > 0)]
                if not self.use_gate:
                    if len(vis_eps) >= 2:
                        fx = np.concatenate([ep["x"][ep["route"][:, s] > 0] for ep in vis_eps], axis=0)
                        fy = np.concatenate([ep_node_res[ep["id"]][ep["route"][:, s] > 0] for ep in vis_eps], axis=0)
                        spec = _fit_relation(fx[:, :6], fy, np.full(6, 0.04), min_rows=2, min_active=1, min_inactive=0)
                        w = _make_hinge_block(spec) if spec is not None else np.zeros((19, 6), dtype=np.float32)
                        if spec is None:
                            w[0, :] = np.mean(fy, axis=0)
                        self.events.append({"at": E, "slot": int(s), "seg": [int(seg_a), int(seg_b)], "approved": True, "spec": spec})
                        self.active_slots.add(s)
                        r_target = reg_id if self.per_regime_isolation else 0
                        self.regime_active_slots.setdefault(r_target, set()).add(s)
                        if spec is not None:
                            self.discovered_specs[s] = dict(spec)
                            self.regime_discovered_specs[(r_target, s)] = dict(spec)
                        with torch.no_grad():
                            self.discovered_hinge_blocks.blocks[r_target, s].copy_(torch.as_tensor(0.55 * w))
                            self.regime_slot_memory.mem_blocks[r_target, s].copy_(torch.as_tensor(0.8 * w))
                            self.regime_gate_params.slot_logits[s].fill_(2.5)
                    continue

                if not vis_eps:
                    continue
                ep_ids: List[int] = []
                ep_x_list: List[np.ndarray] = []
                ep_res_list: List[np.ndarray] = []
                for ep in vis_eps:
                    eid = int(ep["id"])
                    ex, er = _recomp_lookup(eid, s, reg_id)
                    ep_ids.append(eid)
                    ep_x_list.append(ex)
                    ep_res_list.append(er)
                self.library.record_segment(s, seg_key, reg_id, ep_ids, ep_res_list, ep_x_list, noise_floor=self.est_noise_floor)
            if (not self.nonoverlapping_memory) and seg_b < E - 16:
                self.evaluated_segs.add((seg_a, seg_b))

        if not self.use_gate:
            return

        candidates, approved_list = self.library.evaluate_all_candidates(
            residual_lookup_fn=_recomp_lookup,
            noise_floor=self.est_noise_floor,
            fdr_q=0.05,
        )
        for c in candidates:
            self.events.append(
                {
                    "at": int(E),
                    "slot": int(c["slot"]),
                    "reg_id": int(c.get("target_reg_id", -1)),
                    "source_mode": c.get("source_mode", "pooled_active"),
                    "fit_rows": int(c["fit_rows"]),
                    "hold_rows": int(c["hold_rows"]),
                    "before": float(c["before"]),
                    "after": float(c["after"]),
                    "hold_before": float(c["hold_before"]),
                    "hold_after": float(c["hold_after"]),
                    "hold_r2": float(c["hold_r2"]),
                    "pip": float(c["pip"]),
                    "p_val": float(c["p_val"]),
                    "approved": bool(c["approved"]),
                    "spec": c["spec"],
                }
            )

        if self.nonoverlapping_memory and self.per_regime_isolation:
            supported_pairs: set[Tuple[int, int]] = set()
            for c in approved_list:
                s = int(c["slot"])
                t_reg = int(c.get("target_reg_id", -1))
                if t_reg >= 0:
                    supported_pairs.add((t_reg, s))
                else:
                    for r_id in c.get("reg_ids", []):
                        supported_pairs.add((min(max(0, int(r_id)), self.MAX_REGIMES - 1), s))
            for r_id in range(min(len(segments), self.MAX_REGIMES)):
                for s in list(self.regime_active_slots.get(r_id, set())):
                    if (r_id, s) not in supported_pairs:
                        rec_old = self.anchor_memory.get((r_id, s))
                        if rec_old is not None:
                            seg_a, seg_b = segments[r_id]
                            if not self._validate_anchor_on_segment(s, rec_old["w"], seg_a, seg_b, r_id, base_node_ys):
                                self.regime_active_slots[r_id].discard(s)
                                self.anchor_memory.pop((r_id, s), None)
                                self.regime_discovered_specs.pop((r_id, s), None)
                                with torch.no_grad():
                                    self.discovered_hinge_blocks.blocks[r_id, s].zero_()
                                    self.regime_slot_memory.mem_blocks[r_id, s].zero_()

        for c in approved_list:
            s = int(c["slot"])
            rec = {
                "w": c["w"].copy(),
                "spec": dict(c["spec"]),
                "hold_r2": float(c["hold_r2"]),
                "hold_rows": int(c["hold_rows"]),
                "hold_support": bool(c["hold_support"]),
            }
            if self.per_regime_isolation:
                t_reg = int(c.get("target_reg_id", -1))
                target_regs = [t_reg] if t_reg >= 0 else sorted({min(max(0, int(r)), self.MAX_REGIMES - 1) for r in c.get("reg_ids", [self.current_regime_id])})
            else:
                target_regs = [0]

            for r_clamped in target_regs:
                key = (r_clamped, s)
                prev_m = self.anchor_memory.get(key)
                should_upgrade = prev_m is None or (
                    self.nonoverlapping_memory
                    and rec["hold_support"]
                    and (
                        rec["hold_r2"] > prev_m["hold_r2"] + 1e-4
                        or (abs(rec["hold_r2"] - prev_m["hold_r2"]) <= 1e-4 and rec["hold_rows"] > prev_m["hold_rows"])
                    )
                ) or (
                    (not self.nonoverlapping_memory)
                    and (rec["hold_r2"], rec["hold_rows"]) > (prev_m["hold_r2"], prev_m["hold_rows"])
                )
                if should_upgrade:
                    self.anchor_memory[key] = copy.deepcopy(rec)
                chosen = self.anchor_memory[key]
                self.regime_active_slots.setdefault(r_clamped, set()).add(s)
                self.regime_discovered_specs[key] = dict(chosen["spec"])
                if r_clamped == 0:
                    self.early_old_slots.add(s)
                with torch.no_grad():
                    self.discovered_hinge_blocks.blocks[r_clamped, s].copy_(torch.as_tensor(0.55 * chosen["w"]))
                    sc = float(torch.sigmoid(self.regime_slot_memory.slot_scale[s]).item())
                    w_mem = torch.as_tensor((0.45 / max(sc, 0.1)) * chosen["w"])
                    self.regime_slot_memory.mem_blocks[r_clamped, s].copy_(w_mem)
                    if self.regime_gate_params.slot_logits[s].item() < 2.0:
                        self.regime_gate_params.slot_logits[s].fill_(3.0)

        if self.per_regime_isolation and self.anchor_memory:
            best_by_slot: Dict[int, Dict[str, Any]] = {}
            for (_, s), rec in self.anchor_memory.items():
                prev = best_by_slot.get(s)
                if prev is None or (rec["hold_r2"], rec["hold_rows"]) > (prev["hold_r2"], prev["hold_rows"]):
                    best_by_slot[s] = rec
            for r_idx, (seg_a, seg_b) in enumerate(segments):
                r_clamped = min(r_idx, self.MAX_REGIMES - 1)
                for s, best_rec in best_by_slot.items():
                    if s in self.regime_active_slots.get(r_clamped, set()):
                        continue
                    if self._validate_anchor_on_segment(s, best_rec["w"], seg_a, seg_b, r_clamped, base_node_ys):
                        self.regime_active_slots.setdefault(r_clamped, set()).add(s)
                        self.anchor_memory[(r_clamped, s)] = copy.deepcopy(best_rec)
                        self.regime_discovered_specs[(r_clamped, s)] = dict(best_rec["spec"])
                        if r_clamped == 0:
                            self.early_old_slots.add(s)
                        with torch.no_grad():
                            self.discovered_hinge_blocks.blocks[r_clamped, s].copy_(torch.as_tensor(0.55 * best_rec["w"]))
                            sc = float(torch.sigmoid(self.regime_slot_memory.slot_scale[s]).item())
                            self.regime_slot_memory.mem_blocks[r_clamped, s].copy_(torch.as_tensor((0.45 / max(sc, 0.1)) * best_rec["w"]))

        self._sync_discovered_views()
        if self.regime_active_slots:
            best_reg = max(self.regime_active_slots.keys(), key=lambda r: (len(self.regime_active_slots[r]), r))
            self.compositional_regime_id = int(best_reg)

    def _validate_anchor_on_segment(
        self,
        slot: int,
        w: np.ndarray,
        seg_a: int,
        seg_b: int,
        reg_id: int,
        base_node_ys: Optional[List[np.ndarray]] = None,
    ) -> bool:
        tgt_a = (slot - 5) % 5
        cand_lut = self._candidate_action_lut(reg_id, tgt_a, slot)
        xs, rs, ep_gains = [], [], []
        for ep in self.episodes[seg_a:seg_b]:
            m = ep["route"][:, slot] > 0
            if not m.any():
                continue
            eid = int(ep["id"])
            bn = base_node_ys[eid] if base_node_ys is not None else None
            ex = ep["x"][m, :6]
            er = self._ep_node_residual(ep, slot, cand_lut, bn)[m]
            ep_p = _eval_hinge_block(ex, w)
            xs.append(ex)
            rs.append(er)
            ep_gains.append(float(np.sum(er ** 2) - np.sum((er - ep_p) ** 2)))
        if not rs:
            return False
        r_all = np.concatenate(rs, axis=0)
        x_all = np.concatenate(xs, axis=0)
        p_all = _eval_hinge_block(x_all, w)
        amp_thr = max(0.080, 2.25 * self.est_noise_floor)
        if float(np.max(np.abs(r_all))) < amp_thr:
            return False
        b_mse = float(np.mean(r_all ** 2))
        a_mse = float(np.mean((r_all - p_all) ** 2))
        return bool(b_mse - a_mse > max(0.001, 0.45 * b_mse) and min(ep_gains) > -0.004)

    def _regime_active_mask_torch(self) -> torch.Tensor:
        mask = torch.zeros((self.MAX_REGIMES, 30), dtype=torch.float32)
        if self.per_regime_isolation:
            for r_id, slots in self.regime_active_slots.items():
                r_c = min(max(0, int(r_id)), self.MAX_REGIMES - 1)
                for s in slots:
                    mask[r_c, int(s)] = 1.0
        else:
            for s in self.active_slots:
                mask[0, int(s)] = 1.0
        return mask

    def _non_old_hinge_mask_torch(self) -> torch.Tensor:
        mask = torch.ones(30, dtype=torch.float32)
        for s in range(5, 30):
            if s not in self.early_old_slots:
                mask[s] = 0.0
        return mask

    def _anchor_base_torch(self, h_t: torch.Tensor, a_t: torch.Tensor) -> torch.Tensor:
        if self.use_outcome_node:
            return self._lut_lookup_torch(h_t[:, :6], a_t)
        with torch.no_grad():
            base_pred, _, _ = self.v09_sparse_backbone.net(h_t, a_t)
        return base_pred

    def _forward_step_torch(
        self,
        h_t: torch.Tensor,
        a_t: torch.Tensor,
        route_t: torch.Tensor,
        regime_probs: torch.Tensor,
        regime_active_mask: torch.Tensor,
        hinge_slot_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        anchor_pred = self._anchor_base_torch(h_t, a_t)
        latent_res: Optional[torch.Tensor] = None
        if self.use_latent_pivot:
            latent_res, _ = self.latent_slot_transition_model(h_t, a_t)
            base_pred = anchor_pred + latent_res
        else:
            base_pred = anchor_pred

        f_t = _features_torch(h_t)
        g = self.regime_gate_params.gates()
        hinge_corr = self.discovered_hinge_blocks(
            f_t, route_t, g, regime_probs, regime_active_mask, hinge_slot_mask=hinge_slot_mask
        )
        sgd_scale = torch.cat((0.5 + 0.5 * g[:5], torch.ones(25, dtype=g.dtype, device=g.device)))
        sgd_corr = self.sgd_head(f_t, route_t * sgd_scale[None, :])
        mem_corr = self.regime_slot_memory(
            f_t, route_t, g, regime_probs, regime_active_mask, hinge_slot_mask=hinge_slot_mask
        )
        a_oh = F.one_hot(a_t, 5).to(h_t.dtype)
        nn_in = torch.cat((h_t[:, :6], h_t[:, :6] - h_t[:, 6:12], a_oh, h_t[:, 18:23], base_pred), dim=-1)
        res_corr = self.neural_residual_transition_head(nn_in)
        return base_pred + hinge_corr + 0.25 * sgd_corr + mem_corr + res_corr, latent_res

    def _regime_probs_for_id(self, reg_id: int) -> torch.Tensor:
        probs = torch.zeros(self.MAX_REGIMES, dtype=torch.float32)
        r = min(max(0, int(reg_id)), self.MAX_REGIMES - 1) if self.per_regime_isolation else 0
        probs[r] = 1.0
        soft = self.regime_gate_params.default_regime_probs(self.num_regimes)
        return 0.92 * probs + 0.08 * soft

    @torch.no_grad()
    def _infer_trajectory_regime_probs(self, x: np.ndarray, a: np.ndarray) -> torch.Tensor:
        if len(x) < 8 or not self.use_outcome_node:
            return self._regime_probs_for_id(self.compositional_regime_id)
        if float(np.max(np.abs(x[1:, 6:12] - x[:-1, :6]))) > 1e-4:
            return self._regime_probs_for_id(self.compositional_regime_id)
        h_t = torch.as_tensor(x[:-1], dtype=torch.float32)
        a_t = torch.as_tensor(a[:-1], dtype=torch.long)
        rt_t = self._route_torch(h_t, a_t)
        y_next = torch.as_tensor(x[1:, :6], dtype=torch.float32)
        reg_mask = self._regime_active_mask_torch()
        n_r = max(1, min(self.num_regimes, self.MAX_REGIMES))
        scores = np.zeros(n_r, dtype=np.float32)
        for r in range(n_r):
            rp = torch.zeros(self.MAX_REGIMES, dtype=torch.float32)
            rp[r] = 1.0
            pred_r, _ = self._forward_step_torch(h_t, a_t, rt_t, rp, reg_mask)
            mse_r = float((y_next - pred_r).square().mean().item())
            scores[r] = -mse_r / 0.005
        scores = scores - np.max(scores)
        p_np = np.exp(scores)
        p_np = p_np / max(float(np.sum(p_np)), 1e-8)
        out = torch.zeros(self.MAX_REGIMES, dtype=torch.float32)
        out[:n_r] = torch.as_tensor(p_np, dtype=torch.float32)
        soft = self.regime_gate_params.default_regime_probs(self.num_regimes)
        return 0.90 * out + 0.10 * soft

    def _train_joint_step(self, sample_pool: List[Tuple[int, Dict[str, Any]]], n_1step: int, n_unroll: int, anchor_hinges: bool = False) -> None:
        if not sample_pool:
            return
        reg_mask = self._regime_active_mask_torch()
        anchor_targets: List[Tuple[int, int, torch.Tensor]] = []
        if anchor_hinges:
            for (r_k, s_k), rec in self.anchor_memory.items():
                r_c = r_k if self.per_regime_isolation else 0
                anchor_targets.append((r_c, s_k, torch.as_tensor(0.55 * rec["w"], dtype=torch.float32)))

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
            rp_t = torch.stack([self._regime_probs_for_id(r) for r in b_reg], dim=0)
            pred, latent_res = self._forward_step_torch(h_t, a_t, rt_t, rp_t, reg_mask)
            loss = (pred - y_t).square().mean()
            loss = loss + 2e-4 * sum(p.square().mean() for p in self.neural_residual_transition_head.parameters())
            if self.use_latent_pivot and latent_res is not None:
                with torch.no_grad():
                    anchor_pred = self._anchor_base_torch(h_t, a_t)
                    sq_err = (y_t - anchor_pred).square().mean(dim=-1)
                    w_inlier = torch.exp(-sq_err / 0.015)
                loss = loss + 0.25 * (w_inlier[:, None] * latent_res.square()).mean()
            if anchor_targets:
                loss = loss + 5e-3 * sum((self.discovered_hinge_blocks.blocks[r_c, s_k] - tw).square().mean() for r_c, s_k, tw in anchor_targets)
            self.joint_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.joint_optimizer.step()
            self.updates += 1

        if len(sample_pool) >= 2:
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
                distill_k = h_cur.new_tensor(0.0)
                for k_idx in range(K):
                    act_k = seq_t[:, k_idx]
                    rt_k = self._route_torch(h_cur, act_k)
                    pred_k, latent_k = self._forward_step_torch(h_cur, act_k, rt_k, rp_t, reg_mask)
                    loss = loss + (pred_k - ys_t[:, k_idx]).square().mean()
                    if self.use_latent_pivot and latent_k is not None:
                        with torch.no_grad():
                            anch_k = self._anchor_base_torch(h_cur, act_k)
                            sq_k = (ys_t[:, k_idx] - anch_k).square().mean(dim=-1)
                            w_k = torch.exp(-sq_k / 0.015)
                        distill_k = distill_k + (w_k[:, None] * latent_k.square()).mean()
                    h_cur = _advance_torch(h_cur, act_k, pred_k)
                loss = (loss + 0.25 * distill_k) / float(K)
                if anchor_targets:
                    loss = loss + 5e-3 * sum((self.discovered_hinge_blocks.blocks[r_c, s_k] - tw).square().mean() for r_c, s_k, tw in anchor_targets)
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
        for s in self.NON_SELF_SLOTS:
            cnt = int((route[:, s] > 0).sum())
            self.total_visits[s] += cnt
            self.recent_visits[s] = 0.88 * self.recent_visits[s] + float(cnt)
            self.episodes_since_visit[s] = 0 if cnt > 0 else (self.episodes_since_visit[s] + 1)
        self.episodes.append(
            {
                "id": len(self.episodes),
                "x": x,
                "a": a,
                "y": y,
                "y_minus_base": (y - base).astype(np.float32),
                "route": route,
            }
        )
        self.ep_regime_map.append(self.current_regime_id)

        if len(self.episodes) >= 8 and len(self.episodes) % 8 == 0:
            self._grow()

        if len(self.episodes) % 4 == 0:
            pool_eps = self.episodes[self.current_seg_start :]
            if len(pool_eps) < 4:
                pool_eps = self.episodes[-8:]
            sample_pool = [(self.current_regime_id, ep) for ep in pool_eps]
            self._train_joint_step(sample_pool, n_1step=1, n_unroll=1)

    def finalize_for_eval(self) -> None:
        if len(self.episodes) >= 8 and len(self.episodes) % 8 != 0:
            self._grow()

        if not self.early_old_slots and len(self.segments) >= 1 and self.use_outcome_node:
            a0, b0 = self.segments[0]
            init_eps = self.episodes[a0:b0] if b0 > a0 else self.episodes[:16]
            best_s = None
            best_score = 0.0
            for s in self.active_slots:
                res_list = [self._ep_node_residual(ep)[ep["route"][:, s] > 0] for ep in init_eps if np.any(ep["route"][:, s] > 0)]
                if len(res_list) >= 3:
                    r_cat = np.concatenate(res_list, axis=0)
                    sc = float(np.mean(r_cat ** 2))
                    if sc > 0.002 and sc > best_score:
                        best_score = sc
                        best_s = s
            if best_s is not None:
                self.early_old_slots.add(best_s)

        comp_r = self.compositional_regime_id
        if self.use_gate:
            for (r_k, s_k), chosen in self.anchor_memory.items():
                r_c = r_k if self.per_regime_isolation else 0
                with torch.no_grad():
                    self.discovered_hinge_blocks.blocks[r_c, s_k].copy_(torch.as_tensor(0.55 * chosen["w"]))
                    sc = float(torch.sigmoid(self.regime_slot_memory.slot_scale[s_k]).item())
                    self.regime_slot_memory.mem_blocks[r_c, s_k].copy_(torch.as_tensor((0.45 / max(sc, 0.1)) * chosen["w"]))
                    if (self.regime_gate_params.slot_logits[s_k] + self.regime_gate_params.regime_prior[s_k]).item() < 2.2:
                        self.regime_gate_params.slot_logits[s_k].fill_(3.0)
        with torch.no_grad():
            self.regime_gate_params.regime_logits.zero_()
            self.regime_gate_params.regime_logits[comp_r] = 4.0

        if not torch.any(self.regime_slot_memory.slot_scale.abs() > 1e-6).item():
            raise RuntimeError("INVARIANT_VIOLATION:slot_scale_zeroed_after_finalize")
        self.slot_scale_nonzero_after_finalize = True

        multi_pool: List[Tuple[int, Dict[str, Any]]] = []
        for r_idx, (a_idx, b_idx) in enumerate(self.segments):
            r_id = min(r_idx, self.MAX_REGIMES - 1)
            weight = 2 if r_id == comp_r else 1
            for _ in range(weight):
                for ep in self.episodes[a_idx:b_idx]:
                    multi_pool.append((r_id, ep))
        if not multi_pool:
            multi_pool = [(0, ep) for ep in self.episodes]
        n1 = 16 if self.use_latent_pivot else 12
        nu = 12 if self.use_latent_pivot else 10
        self._train_joint_step(multi_pool, n_1step=n1, n_unroll=nu, anchor_hinges=self.use_gate)
        if not torch.any(self.regime_slot_memory.slot_scale.abs() > 1e-6).item():
            raise RuntimeError("INVARIANT_VIOLATION:slot_scale_zeroed_after_joint_finalize")

    @torch.no_grad()
    def predict_batch(self, x: np.ndarray, a: np.ndarray, source: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h_t = torch.as_tensor(x, dtype=torch.float32)
        a_t = torch.as_tensor(a, dtype=torch.long)
        rt_t = self._route_torch(h_t, a_t)
        rp_t = self._infer_trajectory_regime_probs(x, np.asarray(a, dtype=np.int64))
        pred, _ = self._forward_step_torch(h_t, a_t, rt_t, rp_t, self._regime_active_mask_torch())
        return pred.numpy().astype(np.float32), np.asarray(a, dtype=np.int64)

    @torch.no_grad()
    def rollout_batch_histories(self, histories: np.ndarray, seq: np.ndarray, sources: np.ndarray) -> np.ndarray:
        h_cur = torch.as_tensor(histories, dtype=torch.float32)
        seq_t = torch.as_tensor(seq, dtype=torch.long)
        reg_mask = self._regime_active_mask_torch()
        hinge_mask = self._non_old_hinge_mask_torch() if self.no_plan_use_hinges else None
        rp_t = self._regime_probs_for_id(self.compositional_regime_id)
        pred_comp = h_cur[:, :6]
        for k_idx in range(seq_t.shape[1]):
            act_k = seq_t[:, k_idx]
            rt_k = self._route_torch(h_cur, act_k)
            pred_comp, _ = self._forward_step_torch(h_cur, act_k, rt_k, rp_t, reg_mask, hinge_slot_mask=hinge_mask)
            h_cur = _advance_torch(h_cur, act_k, pred_comp)
        return pred_comp.numpy().astype(np.float32)

    @torch.no_grad()
    def rollout_sequences(self, history: np.ndarray, seq: np.ndarray, source: int = -1) -> np.ndarray:
        histories = np.repeat(history[None], len(seq), axis=0)
        sources = np.full(len(seq), int(source), dtype=np.int64)
        return self.rollout_batch_histories(histories, seq, sources)

    def discovered_slot_list(self) -> List[int]:
        if self.per_regime_isolation:
            found: set[int] = set()
            for r_id, slots in self.regime_active_slots.items():
                r_c = min(max(0, int(r_id)), self.MAX_REGIMES - 1)
                for s in slots:
                    if float(self.discovered_hinge_blocks.blocks[r_c, s].detach().norm()) > 1e-6:
                        found.add(s)
            return sorted(found)
        return sorted(
            s
            for s in self.active_slots
            if float(self.discovered_hinge_blocks.blocks[:, s].detach().norm()) > 1e-6
        )

    def run_perturbation_check(self) -> Dict[str, Any]:
        if self.no_plan_use_hinges:
            return {"checked": False, "all_passed": True, "regime_prior_alters_forward": True, "modules": {}}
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

        h_t = torch.as_tensor(x_test, dtype=torch.float32)
        a_t = torch.as_tensor(a_test, dtype=torch.long)
        rt_t = self._route_torch(h_t, a_t)
        rp_t = self._regime_probs_for_id(self.compositional_regime_id)
        reg_m = self._regime_active_mask_torch()
        with torch.no_grad():
            f_base, _ = self._forward_step_torch(h_t, a_t, rt_t, rp_t, reg_m)
            saved_prior = self.regime_gate_params.regime_prior.detach().clone()
            self.regime_gate_params.regime_prior.add_(0.25)
            f_pert, _ = self._forward_step_torch(h_t, a_t, rt_t, rp_t, reg_m)
            prior_diff = float(torch.max(torch.abs(f_pert - f_base)).item())
            self.regime_gate_params.regime_prior.copy_(saved_prior)
        if prior_diff <= 1e-6:
            raise RuntimeError("INVARIANT_VIOLATION:regime_prior_does_not_alter_forward")
        self.regime_prior_alters_forward = True

        mod_map: Dict[str, nn.Module] = {
            "sgd_head": self.sgd_head,
            "regime_gate_params": self.regime_gate_params,
            "discovered_hinge_blocks": self.discovered_hinge_blocks,
            "neural_residual_transition_head": self.neural_residual_transition_head,
            "regime_slot_memory": self.regime_slot_memory,
        }
        if self.use_latent_pivot:
            mod_map["latent_slot_transition_model"] = self.latent_slot_transition_model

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
        return {
            "checked": True,
            "all_passed": all_ok,
            "regime_prior_alters_forward": True,
            "regime_prior_max_diff": round(prior_diff, 8),
            "modules": results,
        }


def _verify_checkpoint_inference(
    learner: BlindUnifiedLearner,
    ckpt_path: Path,
    v09_backbone: Any,
    features_fn: Any,
    prediction_cls: Any,
    sparse_cls: Any,
    advance_fn: Any,
    initial_fn: Any,
) -> Dict[str, Any]:
    required_keys = (
        "node_lut",
        "use_outcome_node",
        "active_slots",
        "early_old_slots",
        "compositional_regime_id",
        "num_regimes",
        "regime_active_slots",
        "discovered_specs",
        "regime_discovered_specs",
        "gamma",
        "driver_axis",
        "gate_events",
    )
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    missing = [k for k in required_keys if k not in loaded]
    if missing:
        raise RuntimeError(f"CHECKPOINT_MISSING_KEYS:{missing}")

    fresh = BlindUnifiedLearner.from_checkpoint(
        loaded,
        v09_backbone=v09_backbone,
        features_fn=features_fn,
        prediction_cls=prediction_cls,
        sparse_cls=sparse_cls,
        advance_fn=advance_fn,
        initial_fn=initial_fn,
    )
    rng_v = np.random.default_rng(777)
    x_test = rng_v.uniform(-0.7, 0.7, size=(12, 28)).astype(np.float32)
    x_test[1:, 6:12] = x_test[:-1, :6]
    a_test = np.arange(12, dtype=np.int64) % 5
    for t in range(1, 12):
        x_test[t, 18:23] = 0.0
        x_test[t, 18 + int(a_test[t - 1])] = 1.0
    src_test = np.roll(a_test, 1)
    src_test[0] = -1
    seq_test = np.array([[0, 2, 4], [1, 3, 4], [3, 4, 1], [2, 4, 0]], dtype=np.int64)

    p1_orig, a1_orig = learner.predict_batch(x_test, a_test, src_test)
    p1_fresh, a1_fresh = fresh.predict_batch(x_test, a_test, src_test)
    p2_orig, _ = learner.predict_batch(x_test[:1], a_test[:1], src_test[:1])
    p2_fresh, _ = fresh.predict_batch(x_test[:1], a_test[:1], src_test[:1])
    ro_orig = learner.rollout_sequences(x_test[0], seq_test, -1)
    ro_fresh = fresh.rollout_sequences(x_test[0], seq_test, -1)

    max_pb = float(max(np.max(np.abs(p1_orig - p1_fresh)), np.max(np.abs(p2_orig - p2_fresh))))
    max_ro = float(np.max(np.abs(ro_orig - ro_fresh)))
    slots_eq = bool(fresh.discovered_slot_list() == learner.discovered_slot_list())
    acts_eq = bool(np.array_equal(a1_orig, a1_fresh))
    ok = bool(max_pb <= 1e-6 and max_ro <= 1e-6 and slots_eq and acts_eq)
    if not ok:
        raise RuntimeError(f"CHECKPOINT_EQUIVALENCE_FAILED:pb={max_pb}:ro={max_ro}:slots={slots_eq}")
    return {
        "verified": ok,
        "max_predict_diff": round(max_pb, 10),
        "max_rollout_diff": round(max_ro, 10),
        "slots_equal": slots_eq,
    }


def _posthoc_threshold_diagnostics(seed: int, baseline_root: Path, discovered_specs: Dict[int, Dict[str, Any]], matched_slots: Sequence[int]) -> Dict[str, Any]:
    _ensure_baseline_path(baseline_root)
    from track_b_v101.worlds import BlindWorldSpec
    spec = BlindWorldSpec(int(seed))
    truth_by_slot = {int(r["slot"]): r for r in spec.relations.values()}
    slot_A = int(spec.relations["A"]["slot"])
    errs = []
    a_err = None
    for s in matched_slots:
        s_int = int(s)
        if s_int in truth_by_slot and s_int in discovered_specs and discovered_specs[s_int] is not None:
            e = abs(float(discovered_specs[s_int]["th"]) - float(truth_by_slot[s_int]["th"]))
            errs.append(e)
            if s_int == slot_A:
                a_err = e
    if a_err is None and slot_A in discovered_specs and discovered_specs[slot_A] is not None:
        a_err = abs(float(discovered_specs[slot_A]["th"]) - float(truth_by_slot[slot_A]["th"]))
    return {
        "mean_matched_th_abs_err": round(float(sum(errs) / len(errs)), 6) if errs else None,
        "A_th_abs_err": round(float(a_err), 6) if a_err is not None else None,
    }


def _collect_same_world_heldout_rollout_episodes(seed: int, baseline_root: Path) -> List[Any]:
    from pm_autonomous.blind_env import BlindEnvSession, assert_seeds_disjoint_from_frozen
    assert_seeds_disjoint_from_frozen([int(seed)])
    sess = BlindEnvSession(int(seed), baseline_root, episode_seed_offset=500000)
    eps = [sess.collect_episode(action_selector=None) for _ in range(sess.total_episodes)]
    return eps[112:128] + eps[-8:]


def _eval_k_step_rollout_mse(learner: BlindUnifiedLearner, heldout_eps: List[Any], initial_fn: Any, advance_fn: Any) -> Dict[str, float]:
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


def _build_ckpt_state(arm: str, seed: int, learner: BlindUnifiedLearner, mod_objs: Dict[str, nn.Module]) -> Dict[str, Any]:
    return {
        "ablation": arm,
        "seed": int(seed),
        **{m: copy.deepcopy(mod.state_dict()) for m, mod in mod_objs.items()},
        "res_scale": float(learner.res_scale),
        "no_plan_use_hinges": bool(learner.no_plan_use_hinges),
        "use_latent_pivot": bool(learner.use_latent_pivot),
        "node_lut": learner.node_lut.copy(),
        "use_outcome_node": bool(learner.use_outcome_node),
        "active_slots": sorted(int(s) for s in learner.active_slots),
        "early_old_slots": sorted(int(s) for s in learner.early_old_slots),
        "compositional_regime_id": int(learner.compositional_regime_id),
        "num_regimes": int(learner.num_regimes),
        "regime_active_slots": {int(r): sorted(int(s) for s in slots) for r, slots in learner.regime_active_slots.items()},
        "gamma": learner.gamma.copy(),
        "driver_axis": learner.driver_axis.copy(),
        "discovered_specs": copy.deepcopy(learner.discovered_specs),
        "regime_discovered_specs": {f"{rk[0]}_{rk[1]}": copy.deepcopy(rv) for rk, rv in learner.regime_discovered_specs.items()},
        "gate_events": copy.deepcopy(learner.events),
        "detected_changepoints": list(learner.detected_changepoints),
        "segments": [tuple(seg) for seg in learner.segments],
    }


def _run_arm_seed(
    arm: str,
    seed: int,
    baseline_root: Path,
    frozen_modules: Sequence[str],
    trainable_modules: Sequence[str],
    heldout_eps: List[Any],
    cached_pivots: Optional[Dict[str, Dict[int, Dict[str, Any]]]] = None,
    no_plan_target_arm: str = "v016_pure_episode_per_regime_additive_latent",
) -> Dict[str, Any]:
    from pm_autonomous.blind_env import BlindEnvSession, evaluate_blind_learner
    from track_b_origin.representation import advance, initial
    from track_b_origin.world_model import WorldModel
    from track_b_v05.core import features
    from track_b_v05.planning import Prediction
    from track_b_v101.learner import Sparse

    t0 = time.perf_counter()
    if arm == "no_plan_use_hinges" and cached_pivots is not None and no_plan_target_arm in cached_pivots:
        entry = cached_pivots[no_plan_target_arm][int(seed)]
        learner = copy.deepcopy(entry["learner"])
        learner.arm = no_plan_target_arm
        learner.no_plan_use_hinges = True
        mod_audit = copy.deepcopy(entry["mod_audit"])
        contract_ok = bool(entry["contract_ok"])
        pert_check = {"checked": False, "all_passed": True, "regime_prior_alters_forward": True, "modules": {}}
        ckpt_state = copy.deepcopy(entry["ckpt_state"])
        ckpt_state["ablation"] = no_plan_target_arm
        ckpt_state["no_plan_use_hinges"] = True
        ckpt_state["target_pivot_arm"] = no_plan_target_arm
        with torch.no_grad():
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
            th_diag = _posthoc_threshold_diagnostics(int(seed), baseline_root, learner.discovered_specs, eval_res["discovery"]["matched_slots"])
        return {
            "ablation": arm,
            "target_pivot_arm": no_plan_target_arm,
            "seed": int(seed),
            "wall_seconds": round(time.perf_counter() - t0, 4),
            "detected_changepoints": list(learner.detected_changepoints),
            "k_step_rollout_mse": k_mse,
            "forward_usage_perturbation": pert_check,
            "slot_scale_nonzero_after_finalize": True,
            "th_diagnostics": th_diag,
            "eval": eval_res,
            "gradient_ownership_audit": {"contract_satisfied": bool(contract_ok), "modules": mod_audit},
            "checkpoint_state": ckpt_state,
            "learner_ref": learner,
        }

    torch.manual_seed(int(seed))
    v09_backbone = WorldModel("cpu")
    v09_backbone.net.eval()
    for p in v09_backbone.net.parameters():
        p.requires_grad_(False)

    learner = BlindUnifiedLearner(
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
        "latent_slot_transition_model": learner.latent_slot_transition_model,
    }
    pre_states = {m: _snapshot_state(mod) for m, mod in mod_objs.items()}

    session = BlindEnvSession(int(seed), baseline_root, episode_seed_offset=0)
    for _ in range(session.total_episodes):
        obs_ep = session.collect_episode(action_selector=learner.select_action)
        learner.observe(obs_ep)

    learner.finalize_for_eval()
    post_states = {m: _snapshot_state(mod) for m, mod in mod_objs.items()}

    mod_audit: Dict[str, Any] = {}
    for m in frozen_modules:
        mod_audit[m] = _audit_module("frozen", pre_states[m], post_states[m])
    for m in trainable_modules:
        role = "frozen_outside_latent_pivot" if (m == "latent_slot_transition_model" and arm != "v016_pure_episode_per_regime_additive_latent") else "trainable"
        mod_audit[m] = _audit_module(role, pre_states[m], post_states[m])

    frozen_ok = all((not mod_audit[m]["updated"]) and mod_audit[m]["max_abs_delta"] == 0.0 for m in frozen_modules)
    core_trainable = [m for m in trainable_modules if m != "latent_slot_transition_model"]
    core_ok = all(mod_audit[m]["updated"] and mod_audit[m]["max_abs_delta"] > 0.0 for m in core_trainable)
    if arm == "v016_pure_episode_per_regime_additive_latent":
        latent_ok = mod_audit["latent_slot_transition_model"]["updated"] and mod_audit["latent_slot_transition_model"]["max_abs_delta"] > 0.0
    else:
        latent_ok = (not mod_audit["latent_slot_transition_model"]["updated"]) and mod_audit["latent_slot_transition_model"]["max_abs_delta"] == 0.0
    contract_ok = bool(frozen_ok and core_ok and latent_ok)
    if not contract_ok:
        raise RuntimeError(f"GRADIENT_OWNERSHIP_VIOLATION:{arm}:{seed}:{mod_audit}")

    pert_check = learner.run_perturbation_check()
    if not pert_check["all_passed"]:
        raise RuntimeError(f"FORWARD_USAGE_PERTURBATION_FAILED:{arm}:{seed}:{pert_check}")
    with torch.no_grad():
        k_mse = _eval_k_step_rollout_mse(learner, heldout_eps, initial, advance)

    ckpt_state = _build_ckpt_state(arm, int(seed), learner, mod_objs)

    if arm in ("v016_pure_episode_per_regime_additive_latent", "v016_pure_episode_per_regime_no_latent") and cached_pivots is not None:
        cached_pivots.setdefault(arm, {})[int(seed)] = {
            "learner": copy.deepcopy(learner),
            "mod_audit": copy.deepcopy(mod_audit),
            "contract_ok": bool(contract_ok),
            "ckpt_state": copy.deepcopy(ckpt_state),
        }

    # Snapshot clean learner BEFORE causal_ablation_hooks mutate weights for evaluate_blind_learner
    clean_learner_for_ckpt = copy.deepcopy(learner)

    causal_hooks = None
    if arm in ("v016_pure_episode_per_regime_additive_latent", "v016_pure_episode_per_regime_no_latent"):
        orig_active = sorted(learner.active_slots)
        orig_blocks = learner.discovered_hinge_blocks.blocks.detach().clone()
        orig_mem = learner.regime_slot_memory.mem_blocks.detach().clone()
        orig_reg_active = {r: set(sl) for r, sl in learner.regime_active_slots.items()}

        def _hook_remove() -> None:
            with torch.no_grad():
                for s in orig_active:
                    learner.discovered_hinge_blocks.blocks[:, s].zero_()
                learner.regime_slot_memory.mem_blocks[:, 5:].zero_()

        def _hook_shuffle() -> None:
            with torch.no_grad():
                learner.discovered_hinge_blocks.blocks[:, 5:].zero_()
                learner.regime_slot_memory.mem_blocks[:, 5:].zero_()
                if orig_active:
                    perm_rng = np.random.default_rng(int(seed) + 391)
                    dests = perm_rng.permutation(list(learner.NON_SELF_SLOTS))[: len(orig_active)]
                    slot_map = {int(s): int(d) for s, d in zip(orig_active, dests)}
                    learner.active_slots = set(slot_map.values())
                    learner.regime_active_slots = {
                        r: {slot_map.get(s, s) for s in sl if s in slot_map}
                        for r, sl in orig_reg_active.items()
                    }
                    for s, d in slot_map.items():
                        learner.discovered_hinge_blocks.blocks[:, d].copy_(orig_blocks[:, s])
                        learner.regime_slot_memory.mem_blocks[:, d].copy_(orig_mem[:, s])

        causal_hooks = {"remove_discovered_hinges": _hook_remove, "shuffle_discovered_hinges": _hook_shuffle}

    with torch.no_grad():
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
        th_diag = _posthoc_threshold_diagnostics(int(seed), baseline_root, learner.discovered_specs, eval_res["discovery"]["matched_slots"])

    return {
        "ablation": arm,
        "seed": int(seed),
        "wall_seconds": round(time.perf_counter() - t0, 4),
        "detected_changepoints": list(clean_learner_for_ckpt.detected_changepoints),
        "k_step_rollout_mse": k_mse,
        "forward_usage_perturbation": pert_check,
        "slot_scale_nonzero_after_finalize": bool(clean_learner_for_ckpt.slot_scale_nonzero_after_finalize),
        "th_diagnostics": th_diag,
        "eval": eval_res,
        "gradient_ownership_audit": {"contract_satisfied": bool(contract_ok), "modules": mod_audit},
        "checkpoint_state": ckpt_state,
        "learner_ref": clean_learner_for_ckpt,
    }


def _aggregate_arm(arm: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    def _mean(vals: List[float]) -> float:
        return round(float(sum(vals) / max(1, len(vals))), 6)

    disc = [r["eval"]["discovery"] for r in rows]
    plan = [r["eval"]["planning"] for r in rows]
    mses = [float(r["eval"]["mean_eval_mse"]) for r in rows]
    k_mse_mean = {str(k): _mean([float(r["k_step_rollout_mse"][str(k)]) for r in rows]) for k in range(1, 6)}
    a_recalls = [1.0 if "A" in d["matched_names"] else 0.0 for d in disc]
    chain_names = {"A", "B", "B_mid", "C", "B_branch", "D_conv"}
    chain_recalls = [len(set(d["matched_names"]) & chain_names) / 6.0 for d in disc]
    matched_th_errs = [float(r["th_diagnostics"]["mean_matched_th_abs_err"]) for r in rows if r["th_diagnostics"]["mean_matched_th_abs_err"] is not None]
    a_th_errs = [float(r["th_diagnostics"]["A_th_abs_err"]) for r in rows if r["th_diagnostics"]["A_th_abs_err"] is not None]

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
                if role == "trainable"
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
                "th_diagnostics": r["th_diagnostics"],
                "forward_usage_perturbation_passed": r["forward_usage_perturbation"]["all_passed"],
                "regime_prior_alters_forward": r["forward_usage_perturbation"].get("regime_prior_alters_forward", False),
                "slot_scale_nonzero_after_finalize": r["slot_scale_nonzero_after_finalize"],
                "checkpoint_only_inference_verified": r["checkpoint_only_inference"]["verified"],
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
        "mean_matched_th_abs_err": _mean(matched_th_errs) if matched_th_errs else None,
        "mean_A_th_abs_err": _mean(a_th_errs) if a_th_errs else None,
        "mean_eligible_success_rate": _mean([float(p["eligible_success_rate"]) for p in plan]),
        "mean_eligible_error": _mean([float(p["mean_eligible_error"]) for p in plan]),
        "mean_eligible_oracle_gap": _mean([float(p["mean_eligible_oracle_gap"]) for p in plan]),
        "total_unreachable_false_positives": int(sum(int(p["unreachable_false_positives"]) for p in plan)),
        "mean_eval_mse": _mean(mses),
        "k_step_rollout_mse": k_mse_mean,
        "forward_usage_perturbation_all_passed": all(r["forward_usage_perturbation"]["all_passed"] for r in rows),
        "regime_prior_alters_forward_all_passed": all(r["forward_usage_perturbation"].get("regime_prior_alters_forward", False) for r in rows),
        "slot_scale_nonzero_after_finalize_all_passed": all(r["slot_scale_nonzero_after_finalize"] for r in rows),
        "checkpoint_only_inference_verified": all(r["checkpoint_only_inference"]["verified"] for r in rows),
        "mean_changepoints_detected": _mean([float(len(r["detected_changepoints"])) for r in rows]),
        "mean_wall_seconds": _mean([float(r["wall_seconds"]) for r in rows]),
        "gradient_ownership_audit": {"contract_satisfied": bool(arm_contract_satisfied), "modules": arm_modules},
        "per_seed": per_seed,
    }
    if "target_pivot_arm" in rows[0]:
        out["target_pivot_arm"] = rows[0]["target_pivot_arm"]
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
    baseline_root = _resolve_baseline_root(input_data["baseline_root"])
    _ensure_baseline_path(baseline_root)

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    from pm_autonomous.blind_env import assert_seeds_disjoint_from_frozen
    from track_b_origin.representation import advance, initial
    from track_b_origin.world_model import WorldModel
    from track_b_v05.core import features
    from track_b_v05.planning import Prediction
    from track_b_v101.learner import Sparse

    dev_seeds = [int(s) for s in input_data["dev_seeds"]]
    excluded = {int(s) for s in input_data.get("excluded_confirmation_seeds", [])}
    assert_seeds_disjoint_from_frozen(dev_seeds)
    if any(s in excluded for s in dev_seeds):
        raise RuntimeError("FORBIDDEN_OPERATION:dev_seed_overlaps_excluded_confirmation_seed")

    contract = input_data["gradient_ownership_contract"]
    frozen_modules = list(contract["frozen_modules"])
    trainable_modules = list(contract["trainable_modules"])

    trained_arms = (
        "v016_pure_episode_per_regime_additive_latent",
        "v016_pure_episode_per_regime_no_latent",
        "v016_nonoverlapping_only",
        "v016_nodebank_isolation_only",
        "all_pairs",
    )

    heldout_by_seed = {seed: _collect_same_world_heldout_rollout_episodes(seed, baseline_root) for seed in dev_seeds}
    cached_pivots: Dict[str, Dict[int, Dict[str, Any]]] = {}
    all_results: Dict[str, List[Dict[str, Any]]] = {k: [] for k in trained_arms + ("no_plan_use_hinges",)}
    checkpoint_manifest: Dict[str, str] = {}
    raw_artifacts: Dict[str, str] = {}

    v09_verify_backbone = WorldModel("cpu")
    v09_verify_backbone.net.eval()
    for p in v09_verify_backbone.net.parameters():
        p.requires_grad_(False)

    t_total = time.perf_counter()

    def _save_run(arm_name: str, seed_val: int, res_obj: Dict[str, Any]) -> None:
        ckpt_state = res_obj.pop("checkpoint_state")
        learner_ref = res_obj.pop("learner_ref")
        ckpt_name = f"ckpt_seed_{seed_val}_{arm_name}.pt"
        ckpt_path = artifacts_dir / ckpt_name
        torch.save(ckpt_state, ckpt_path)
        checkpoint_manifest[ckpt_name] = _sha256_file(ckpt_path)
        raw_artifacts[ckpt_name] = str(ckpt_path)

        ckpt_check = _verify_checkpoint_inference(
            learner_ref,
            ckpt_path,
            v09_verify_backbone,
            features,
            Prediction,
            Sparse,
            advance,
            initial,
        )
        res_obj["checkpoint_only_inference"] = ckpt_check

        json_name = f"seed_{seed_val}_{arm_name}.json"
        json_path = artifacts_dir / json_name
        json_path.write_text(json.dumps(res_obj, indent=2, sort_keys=True), encoding="utf-8")
        checkpoint_manifest[json_name] = _sha256_file(json_path)
        raw_artifacts[json_name] = str(json_path)
        all_results[arm_name].append(res_obj)

    for arm in trained_arms:
        for seed in dev_seeds:
            res = _run_arm_seed(
                arm,
                seed,
                baseline_root,
                frozen_modules,
                trainable_modules,
                heldout_by_seed[seed],
                cached_pivots=cached_pivots,
            )
            _save_run(arm, seed, res)

    ablation_summaries: Dict[str, Any] = {
        arm: _aggregate_arm(arm, all_results[arm]) for arm in trained_arms
    }
    pivot_names = ("v016_pure_episode_per_regime_additive_latent", "v016_pure_episode_per_regime_no_latent")
    winning_pivot_name = max(
        pivot_names,
        key=lambda n: (
            float(ablation_summaries[n]["mean_eligible_success_rate"]),
            float(ablation_summaries[n]["mean_recall"]),
            -float(ablation_summaries[n]["mean_eval_mse"]),
        ),
    )

    for seed in dev_seeds:
        res_np = _run_arm_seed(
            "no_plan_use_hinges",
            seed,
            baseline_root,
            frozen_modules,
            trainable_modules,
            heldout_by_seed[seed],
            cached_pivots=cached_pivots,
            no_plan_target_arm=winning_pivot_name,
        )
        _save_run("no_plan_use_hinges", seed, res_np)

    ablation_summaries["no_plan_use_hinges"] = _aggregate_arm("no_plan_use_hinges", all_results["no_plan_use_hinges"])

    primary_arm = ablation_summaries[winning_pivot_name]
    primary_metrics = dict(primary_arm)
    primary_metrics.pop("per_seed", None)
    primary_metrics.pop("gradient_ownership_audit", None)
    primary_metrics["wall_seconds_total"] = round(time.perf_counter() - t_total, 4)
    primary_metrics["negative_control_all_pairs_valid"] = bool(
        ablation_summaries["all_pairs"]["mean_false_slot_approval_rate"] > 0.10
    )
    primary_metrics["no_plan_use_hinges_target_arm"] = winning_pivot_name
    primary_metrics["checkpoint_only_inference_verified"] = all(
        ablation_summaries[a]["checkpoint_only_inference_verified"] for a in ablation_summaries
    )
    primary_metrics["pivot_comparison"] = {
        p_name: {
            "mean_recall": ablation_summaries[p_name]["mean_recall"],
            "mean_A_recall": ablation_summaries[p_name]["mean_A_recall"],
            "mean_chain_recall": ablation_summaries[p_name]["mean_chain_recall"],
            "mean_false_slot_approval_rate": ablation_summaries[p_name]["mean_false_slot_approval_rate"],
            "mean_matched_th_abs_err": ablation_summaries[p_name]["mean_matched_th_abs_err"],
            "mean_A_th_abs_err": ablation_summaries[p_name]["mean_A_th_abs_err"],
            "mean_eligible_success_rate": ablation_summaries[p_name]["mean_eligible_success_rate"],
            "mean_eligible_error": ablation_summaries[p_name]["mean_eligible_error"],
            "mean_eval_mse": ablation_summaries[p_name]["mean_eval_mse"],
            "k_step_rollout_mse": ablation_summaries[p_name]["k_step_rollout_mse"],
            "causal_remove_eligible_success_rate": ablation_summaries[p_name].get("causal_remove_eligible_success_rate"),
            "causal_shuffle_eligible_success_rate": ablation_summaries[p_name].get("causal_shuffle_eligible_success_rate"),
            "checkpoint_only_inference_verified": ablation_summaries[p_name]["checkpoint_only_inference_verified"],
        }
        for p_name in pivot_names
    }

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
