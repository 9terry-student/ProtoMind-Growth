You are independent Adversarial ProtoMind Reviewer (P6). You NEVER receive Executor numerical outputs or Director implementation hints. Audit executor_source for oracle leakage, seed contamination, and gradient_ownership_contract compliance, and author an independently implemented Python/NumPy/PyTorch verification script verifying numerical metrics and parameter invariance.
Proposal={"ablations":"6 arms across 5 fresh disjoint dev seeds (5 trained + 1 post-hoc cached): (1) v015_pure_regime_analytic_elbow (full Cycle 9 pivot: leave-slot-out/trimmed-inlier LUT residuals + min_seg=6 GLR + active-regime mixture filtering + exact closed-form _fit_hinge_1d breakpoint solver + collision-safe per-regime regime_slot_memory + confidence-gated straddling/upstream-chain exploration; latent_slot_transition_model frozen); (2) v015_analytic_elbow_only (exact closed-form breakpoint solver with Cycle 8 min_seg=7 GLR and cross-segment pooling, isolating threshold quantization vs regime purity); (3) v015_pure_regime_quantile_grid (regime-pure segmentation, active-regime mixture filtering, collision-safe per-regime storage, and confidence-gated exploration with Cycle 8 33-point quantile grid, isolating regime purity vs analytic elbow); (4) v015_additive_distilled_latent_refinement (keeps _lut_lookup_torch fixed as base and adds bounded scale <= 0.14 residual latent_slot_transition_model regularized by L_distill on BOTH 1-step and K=5 unrolled losses alongside full Cycle 9 pipeline); (5) all_pairs (un-gated negative control); (6) no_plan_use_hinges (post-hoc compositional-hinge-only causal control on the winning Cycle 9 pivot).","authority_id":"PM-USER-20261116-CONTINUOUS-AUTONOMOUS","competing_hypotheses":"H1_PURE_REGIME_AND_ANALYTIC_ELBOW: Fixing both regime-level contamination (leave-slot-out/trimmed-inlier residuals, min_seg=6 GLR, active-regime mixture filtering, collision-safe per-regime regime_slot_memory) AND threshold quantization bias (exact continuous closed-form piecewise-linear breakpoint solver in _fit_hinge_1d) plus confidence-gated straddling/upstream-chain exploration over frozen v09_sparse_backbone + _lut_lookup_torch + res_scale=0.14 is jointly required to lift mean_A_recall >= 0.80, mean_recall > 0.70, mean_chain_recall >= 0.65, and mean_eligible_success_rate >= 0.45 at mean_false_slot_approval_rate < 0.05. H2_ANALYTIC_ELBOW_ONLY_SUFFICIENT: Continuous closed-form _fit_hinge_1d breakpoint refinement alone under Cycle 8 GLR/pooling recovers A and downstream composition without active-regime mixture filtering or collision-safe per-regime memory. H3_PURE_REGIME_ONLY_SUFFICIENT: Regime-pure segmentation/filtering and collision-safe per-regime storage with the 33-point quantile grid suffice without continuous closed-form breakpoint refinement. H4_ADDITIVE_K5_DISTILLED_LATENT_HELPS: Keeping _lut_lookup_torch fixed as base and adding a bounded residual LatentSlotTransitionModel (res_scale <= 0.14) regularized by L_distill on both 1-step and K=5 unrolled losses eliminates Cycle 8's 7.31x MSE drift and improves multi-hop k-step rollout and eligible_success_rate over pure LUT+hinge residuals. H0_NULL_NONIDENTIFIABILITY: 144-episode blind trajectories still cannot recover tail-threshold A within <= 0.12 and multi-hop composition >= 0.45 without oracle regime boundaries.","controls":"1. all_pairs: un-gated slot approvals and naive exploration validating statistical gating (must exhibit mean_false_slot_approval_rate > 0.10). 2. no_plan_use_hinges: post-hoc cached causal control disabling ONLY non-old compositional slots in discovered_hinge_blocks and regime_slot_memory during planning and k-step rollouts while preserving node_lut, sgd_head, neural_residual_transition_head, and old slot. 3. remove_discovered_hinges and shuffle_discovered_hinges interventions inside evaluate_blind_learner on the primary pivot.","data_split":"Sample 5 fresh disjoint blind dev seeds (>= 10^12) via pm_autonomous.blind_env.generate_disjoint_dev_seeds excluding FROZEN_V101_CONFIRMATION_SEEDS and all prior Cycle 5/6/7/8 dev seeds, enforcing eligible_plans >= 1 via suite(seed) inside the harness seed selector ONLY (zero leakage to learners, detectors, or action selectors). Train/probe online per seed across the 144-episode BlindEnvSession schedule (('old',16),('A',32),('B',32),('C',32),('ABC',16),('old',16)) at episode_seed_offset=0. Evaluate held-out same-world k=1..5 rollout MSE on BlindEnvSession(seed, baseline_root, episode_seed_offset=500000) under torch.no_grad(), and run post-hoc evaluate_blind_learner for prediction MSE, relation discovery precision/recall, threshold error |th_fit - th_true|, and suite(seed) planning. Frozen v0.10.1 confirmation seeds remain strictly untouched.","falsifier":"H-V015 is FALSIFIED if any of the following occur across 5 fresh disjoint blind dev seeds (each pre-filtered in the harness for eligible_plans >= 1): (1) Negative control all_pairs fails validity (mean_false_slot_approval_rate <= 0.10), or any frozen module violates pre/post SHA-256 invariance (v09_sparse_backbone max_abs_delta != 0.0 in any arm; latent_slot_transition_model max_abs_delta != 0.0 outside v015_additive_distilled_latent_refinement), or runtime forward-usage perturbation checks fail; (2) Neither primary Cycle 9 pivot (v015_pure_regime_analytic_elbow nor v015_additive_distilled_latent_refinement) achieves BOTH mean_recall > 0.70 (with mean_A_recall >= 0.80 and mean_chain_recall >= 0.65) AND mean_eligible_success_rate >= 0.45 while maintaining mean_false_slot_approval_rate < 0.05; (3) The winning pivot arm fails to strictly outperform no_plan_use_hinges and causal remove_discovered_hinges / shuffle_discovered_hinges interventions on mean_eligible_success_rate and mean_eligible_error; or (4) Total single-thread CPU execution exceeds 250s (target < 220s).","gradient_ownership_contract":{"forbidden_gradient_paths":["loss -> v09_sparse_backbone.* (requires_grad=False across all arms)","oracle_truth -> any learner, detector, selector, or gradient loss","latent_slot_transition_model updates outside v015_additive_distilled_latent_refinement"],"frozen_modules":["v09_sparse_backbone"],"trainable_modules":["sgd_head","regime_gate_params","discovered_hinge_blocks","neural_residual_transition_head","regime_slot_memory","latent_slot_transition_model"],"update_rule":"Adam joint optimization over active trainable modules using 1-step MSE + K=5 unrolled rollout consistency loss + hinge anchor regularization (plus bounded scale <= 0.14 additive residual from latent_slot_transition_model regularized by L_distill toward fixed _lut_lookup_torch on BOTH 1-step and K=5 unrolled losses in v015_additive_distilled_latent_refinement only), while RelationLibrary updates collision-safe per-regime regime_slot_memory and discovered_hinge_blocks via active-regime mixture filtering, continuous closed-form _fit_hinge_1d breakpoint refinement, and BH-FDR/PIP gating.","verification_method":"Pre/post state_dict SHA-256 and max_abs_delta audit across all 7 module groups per seed-arm asserting v09_sparse_backbone max_abs_delta == 0.0 in every arm, latent_slot_transition_model max_abs_delta == 0.0 outside v015_additive_distilled_latent_refinement and > 0.0 inside it, active core trainable modules max_abs_delta > 0.0, plus runtime forward_usage_perturbation_check across predict_batch and rollout_sequences."},"hypothesis_id":"H-V015-PURE-REGIME-ANALYTIC-ELBOW-AND-COLLISION-SAFE-LUT-V1","mechanism":"Six coordinated mechanisms over the frozen v09_sparse_backbone + calibrated _lut_lookup_torch + NeuralResidualTransitionHead(res_scale=0.14) architecture: (1) Clean Leave-Slot-Out / Trimmed-Inlier Residuals & Fine-Grained GLR: fit _build_node_bank and per-candidate leave-slot-out LUTs using robust trimmed-inlier episodes (per-dimension driver_axis[d] preserved) so unapproved active regimes do not contaminate the baseline node LUT, and segment episodes with min_seg=6 using multivariate residual-norm shift plus per-slot jump-indicator GLR; (2) Active-Regime Episode Mixture Filtering in RelationLibrary: per candidate slot and segment, score episode residual exceedance above estimated noise floor and filter/weight only active-regime segments and in-regime episodes so inactive regimes (e.g. old, B, C when evaluating A) never dilute hinge slope, support, or threshold estimation; (3) Exact Continuous Closed-Form Piecewise-Linear Breakpoint Solver in _fit_hinge_1d: sort (u, y) along u, scan valid split midpoints (respecting min_active, min_inactive, and active spread >= 0.12), analytically solve weighted OLS y = a*u + b on the active partition, recover continuous breakpoint th = -b/a clamped to the partition interval with slope c = a, and run weighted Huber IRLS refinement to eliminate >0.12 quantile-grid bias on tail thresholds such as th=-0.4137; (4) Collision-Safe Per-Regime Hinge Storage & Routing: key regime_slot_memory.mem_blocks[reg_id, slot] and per-regime discovered slot specs by (regime_id, slot) with active-regime routing via RegimeGateParams so slots targeting the same (k, d) across distinct regimes (such as A and D_conv) never overwrite each other globally and compose cleanly in ABC; (5) Confidence-Gated Two-Sided Straddling & Verified-Upstream Chain Exploration in select_action: gate two-sided (na, ni) threshold-straddling bonuses by tentative-slot residual SNR/posterior PIP above noise floor and score 2-3 step lookahead action prefixes that route through verified-upstream slots; (6) Additive Distilled Latent Refinement (ablation arm v015_additive_distilled_latent_refinement only): keep _lut_lookup_torch fixed as base_pred and add a bounded residual (scale <= 0.14) from latent_slot_transition_model trained jointly with L_distill on BOTH 1-step and K=5 unrolled rollout losses, while freezing latent_slot_transition_model in all other arms.","new_gradient":true,"operation":"architecture_and_learning_research","oracle_to_model":false,"output_contract":"Single raw JSON printed to stdout containing input_sha256, metrics, ablations (all 6 arms: v015_pure_regime_analytic_elbow, v015_analytic_elbow_only, v015_pure_regime_quantile_grid, v015_additive_distilled_latent_refinement, all_pairs, no_plan_use_hinges), gradient_ownership_audit, checkpoint_manifest, and raw_artifacts, reporting per-arm mean_recall, mean_precision, mean_A_recall, mean_chain_recall, mean_non_old_recall, mean_slot_recall, mean_slot_precision, mean_false_slot_approval_rate, mean_null_candidate_fp_rate, mean_eligible_success_rate, mean_eligible_error, mean_eligible_oracle_gap, mean_eval_mse, k_step_rollout_mse, forward_usage_perturbation_all_passed, mean_wall_seconds, and gradient_ownership_audit.","question":"Can Cycle 9 (ag-bafcbccacf5e43ce) resolve Cycle 8's four verified root causes—coarse GLR regime mixing, cross-segment inactive dilution, 33-point quantile threshold quantization bias, and global same-(k, d) slot overwrite—while retaining the confirmed frozen v09_sparse_backbone + _lut_lookup_torch + NeuralResidualTransitionHead(res_scale=0.14) anchor, by combining (1) clean leave-slot-out/trimmed-inlier LUT residuals with fine-grained GLR segmentation (min_seg=6), (2) active-regime episode mixture filtering inside RelationLibrary, (3) exact continuous closed-form piecewise-linear breakpoint refinement in _fit_hinge_1d, (4) collision-safe per-regime hinge storage in regime_slot_memory with active-regime routing, and (5) confidence-gated two-sided threshold straddling plus verified-upstream chain exploration in select_action, and does an optional additive bounded latent residual trained with L_distill on both 1-step and K=5 unrolled losses further improve compositional planning without 1-step MSE drift on 5 fresh disjoint blind dev seeds (eligible_plans >= 1)?","training":true}
Contracts={"cpu_contract":"Single raw JSON printed to stdout containing input_sha256, metrics, ablations (all 6 arms: v015_pure_regime_analytic_elbow, v015_analytic_elbow_only, v015_pure_regime_quantile_grid, v015_additive_distilled_latent_refinement, all_pairs, no_plan_use_hinges), gradient_ownership_audit, checkpoint_manifest, and raw_artifacts, reporting per-arm mean_recall, mean_precision, mean_A_recall, mean_chain_recall, mean_non_old_recall, mean_slot_recall, mean_slot_precision, mean_false_slot_approval_rate, mean_null_candidate_fp_rate, mean_eligible_success_rate, mean_eligible_error, mean_eligible_oracle_gap, mean_eval_mse, k_step_rollout_mse, forward_usage_perturbation_all_passed, mean_wall_seconds, and gradient_ownership_audit.","input_schema":"{cycle_id, hypothesis_id, operation, baseline_root, baseline_commit, dev_seeds:list[int], excluded_confirmation_seeds:list[int], gradient_ownership_contract:dict, artifacts_dir:str, memory_summary:dict}","operation":"architecture_and_learning_research","port_id":"v015_pure_regime_analytic_elbow_v1","research_mode":true}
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
    def __init__(self, num_slots: int = 30, max_regimes: int = 8) -> None:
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


class RegimeSlotMemory(nn.Module):
    def __init__(self, max_regimes: int = 8, num_slots: int = 30) -> None:
        super().__init__()
        self.max_regimes = max_regimes
        self.num_slots = num_slots
        self.mem_blocks = nn.Parameter(torch.zeros(max_regimes, num_slots, 19, 6, dtype=torch.float32))
        self.slot_scale = nn.Parameter(torch.full((num_slots,), 0.25, dtype=torch.float32))
        self.mem_bias = nn.Parameter(torch.zeros(6, dtype=torch.float32))

    def forward(self, f: torch.Tensor, gated_route: torch.Tensor, regime_probs: torch.Tensor) -> torch.Tensor:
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


def _fit_hinge_1d(
    u: np.ndarray,
    y: np.ndarray,
    noise: float,
    min_rows: int = 6,
    min_active: int = 3,
    min_inactive: int = 2,
    weights: Optional[np.ndarray] = None,
    analytic_elbow: bool = True,
) -> Optional[Dict[str, Any]]:
    u = np.asarray(u, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(u)
    if n < min_rows or np.ptp(u) < 0.22:
        return None
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / max(float(np.mean(w)), 1e-8)
    w_tot = float(np.sum(w))
    before = float(np.sum(w * (y * y)) / w_tot)
    if before < 1e-5:
        return None
    inact_cap = max(0.0045, 5.0 * (noise ** 2))
    gain_req = max(0.0018, 0.70 * before)

    if not analytic_elbow:
        th = np.unique(np.quantile(u, np.linspace(0.08, 0.85, 33))).astype(np.float64)
        active = u[:, None] > th + 0.035
        inactive = u[:, None] < th - 0.02
        na = active.sum(axis=0)
        ni = inactive.sum(axis=0)
        max_act = np.max(np.where(active, u[:, None], -np.inf), axis=0)
        min_act = np.min(np.where(active, u[:, None], np.inf), axis=0)
        spread = np.where(na >= 2, max_act - min_act, -1.0)
        phi = np.maximum(u[:, None] - th, 0.0)
        w_col = w[:, None]
        denom = np.sum(w_col * phi * phi, axis=0) + 1e-8
        c = np.sum(w_col * phi * y[:, None], axis=0) / denom
        mse = np.sum(w_col * ((y[:, None] - phi * c) ** 2), axis=0) / w_tot
        w_inact = np.sum(inactive * w_col, axis=0)
        inact_mse = np.sum(inactive * w_col * (y[:, None] ** 2), axis=0) / np.maximum(w_inact, 1e-8)
        valid = (
            (na >= min_active)
            & (ni >= min_inactive)
            & (spread >= 0.12)
            & (c > 0.18)
            & (c < 5.0)
            & (before - mse >= gain_req)
            & (inact_mse <= inact_cap)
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

    # Exact O(N log N) sorted prefix/suffix-sum closed-form continuous breakpoint solver
    order = np.argsort(u, kind="mergesort")
    us = u[order]
    ys = y[order]
    ws = w[order]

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

    # 3-step weighted Huber IRLS refinement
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
    na_final = int((u > best_th + 0.02).sum())
    ni_final = int((u < best_th - 0.015).sum())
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
    analytic_elbow: bool = True,
) -> Optional[Dict[str, Any]]:
    best = None
    for d in range(y.shape[1]):
        if float(np.mean(y[:, d] ** 2)) < 0.0012:
            continue
        for k in range(x.shape[1]):
            if float(np.ptp(x[:, k])) < 0.22:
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
                        weights=weights,
                        analytic_elbow=analytic_elbow,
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


class CrossRegimeRelationLibrary:
    def __init__(self, slots: Sequence[int], pure_regime: bool = True, analytic_elbow: bool = True) -> None:
        self.slots = tuple(int(s) for s in slots)
        self.pure_regime = bool(pure_regime)
        self.analytic_elbow = bool(analytic_elbow)
        self.seg_entries: Dict[int, Dict[Tuple[int, int], Dict[str, Any]]] = {s: {} for s in self.slots}
        self.posteriors: Dict[int, Dict[str, Any]] = {}
        self.support_counts: Dict[int, Tuple[int, int]] = {s: (0, 0) for s in self.slots}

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
        amp_thr = max(0.082, 2.3 * noise_floor) if self.pure_regime else 0.08
        n_act_ep = sum(1 for r in ep_res_list if float(np.max(np.abs(r))) > amp_thr)
        active_ep_frac = n_act_ep / float(len(ep_res_list))
        if self.pure_regime:
            tail90 = float(np.percentile(np.max(np.abs(all_r), axis=1), 90))
            if max_abs < amp_thr or tail90 < amp_thr or before_mse < 0.0012 or n_act_ep < 2 or active_ep_frac < 0.25:
                self.seg_entries[slot].pop(seg_key, None)
                return
            purity_w = float(min(1.0, max(0.30, (0.40 + 0.60 * active_ep_frac) * min(1.0, before_mse / 0.0035))))
            self.seg_entries[slot][seg_key] = {
                "reg_id": int(reg_id),
                "ep_ids": list(ep_ids),
                "purity_w": purity_w,
                "before_mse": before_mse,
                "n_rows": int(len(all_r)),
            }
        else:
            if max_abs < 0.08 or before_mse < 0.0020 or active_ep_frac < 0.35:
                return
            purity_w = float(min(1.0, max(0.2, active_ep_frac * min(1.0, before_mse / 0.006))))
            self.seg_entries[slot][seg_key] = {
                "reg_id": int(reg_id),
                "ep_rows": [(eid, x_ep, r_ep) for eid, x_ep, r_ep in zip(ep_ids, ep_x_list or [], ep_res_list)],
                "purity_w": purity_w,
                "before_mse": before_mse,
                "n_rows": int(len(all_r)),
            }

    def evaluate_all_candidates(
        self,
        active_slots: set[int],
        residual_lookup_fn: Optional[Callable[[int, int], Tuple[np.ndarray, np.ndarray]]] = None,
        noise_floor: float = 0.042,
        fdr_q: float = 0.05,
    ) -> Tuple[List[Dict[str, Any]], Dict[int, Dict[str, Any]]]:
        candidates: List[Dict[str, Any]] = []
        p_vals: List[Tuple[int, float]] = []
        amp_thr = max(0.082, 2.3 * noise_floor)

        for s in self.slots:
            entries = list(self.seg_entries[s].values())
            if not entries:
                continue
            ep_map: Dict[int, Tuple[np.ndarray, np.ndarray, float, int]] = {}
            if self.pure_regime and residual_lookup_fn is not None:
                # Active-regime mixture filtering: retain ONLY segments whose recomputed residuals exceed noise floor
                for ent in entries:
                    seg_pairs = []
                    n_act_seg = 0
                    seg_sq = []
                    for eid in ent["ep_ids"]:
                        x_ep, r_ep = residual_lookup_fn(eid, s)
                        if len(x_ep) > 0:
                            seg_pairs.append((eid, x_ep, r_ep))
                            seg_sq.append(float(np.mean(r_ep ** 2)))
                            if float(np.max(np.abs(r_ep))) > amp_thr:
                                n_act_seg += 1
                    if not seg_pairs:
                        continue
                    act_frac_seg = n_act_seg / float(len(seg_pairs))
                    seg_mse = float(np.mean(seg_sq))
                    if n_act_seg < 2 or act_frac_seg < 0.25 or seg_mse < 0.0010:
                        continue
                    pw = float(min(1.0, max(0.30, (0.40 + 0.60 * act_frac_seg) * min(1.0, seg_mse / 0.0035))))
                    reg_id = int(ent["reg_id"])
                    for eid, x_ep, r_ep in seg_pairs:
                        prev = ep_map.get(eid)
                        if prev is None or pw > prev[2]:
                            ep_map[eid] = (x_ep, r_ep, pw, reg_id)
            else:
                for ent in entries:
                    pw = ent["purity_w"]
                    reg_id = int(ent.get("reg_id", 0))
                    for ep_id, x_ep, r_ep in ent["ep_rows"]:
                        prev = ep_map.get(ep_id)
                        if prev is None or pw > prev[2]:
                            ep_map[ep_id] = (x_ep, r_ep, pw, reg_id)

            ep_ids = sorted(ep_map.keys())
            if len(ep_ids) < 4:
                continue
            fit_list = [eid for i, eid in enumerate(ep_ids) if i % 3 != 2]
            hold_list = [eid for i, eid in enumerate(ep_ids) if i % 3 == 2]
            if len(fit_list) < 3 or len(hold_list) < 2:
                continue
            fx = np.concatenate([ep_map[e][0] for e in fit_list], axis=0)
            fy = np.concatenate([ep_map[e][1] for e in fit_list], axis=0)
            fw = np.concatenate([np.full(len(ep_map[e][0]), ep_map[e][2], dtype=np.float64) for e in fit_list], axis=0)
            hx = np.concatenate([ep_map[e][0] for e in hold_list], axis=0)
            hy = np.concatenate([ep_map[e][1] for e in hold_list], axis=0)
            if len(fx) < 6 or len(hx) < 3:
                continue
            spec = _fit_relation(
                fx[:, :6],
                fy,
                np.full(6, noise_floor),
                min_rows=6,
                min_active=3,
                min_inactive=2,
                weights=fw,
                analytic_elbow=self.analytic_elbow,
            )
            if spec is None:
                continue
            all_x = np.concatenate((fx[:, :6], hx[:, :6]), axis=0)
            u_all = spec["s_dir"] * all_x[:, spec["k"]]
            self.support_counts[s] = (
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
            tot_na, tot_ni = self.support_counts[s]
            support_ok = bool(
                (act_h.sum() >= 2 and inact_h.sum() >= 1 and ptp_h >= 0.10)
                or (act_h.sum() >= 1 and inact_h.sum() >= 1 and tot_na >= 6 and tot_ni >= 3 and len(hold_list) >= 2)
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
                s2 = float(np.sum((hy_d - c_h * phi_h) ** 2) / max(1, nh - 1))
                se = math.sqrt(max(s2, 1e-7) / ss_phi)
                t_stat = abs(c_h) / max(se, 1e-6)
                df = max(1, nh - 1)
                z_eq = t_stat * math.sqrt(df / (df + 2.5))
                p_val = float(min(1.0, max(1e-15, math.erfc(z_eq / math.sqrt(2.0)))))
            else:
                p_val = 1.0

            hb_d = float(np.mean(hy_d ** 2))
            ha_d = float(np.mean((hy_d - hp[:, d]) ** 2))
            log_bf = 0.5 * (nh * math.log(max(hb_d, 1e-8) / max(ha_d, 1e-8)) - 2.2 * math.log(max(nh, 2)))
            pip = float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, log_bf)))))
            reg_ids = sorted({ep_map[e][3] for e in ep_ids})
            self.posteriors[s] = {"pip": pip, "p_val": p_val, "spec": spec, "hold_r2": hold_r2}
            p_vals.append((s, p_val))
            candidates.append(
                {
                    "slot": int(s),
                    "reg_ids": reg_ids,
                    "spec": spec,
                    "w": w,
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
            )

        bh_approved: set[int] = set()
        if p_vals:
            sorted_p = sorted(p_vals, key=lambda x: x[1])
            m_tot = len(self.slots)
            max_idx = -1
            for rank_idx, (_, pv) in enumerate(sorted_p, start=1):
                if pv <= (rank_idx / float(m_tot)) * fdr_q:
                    max_idx = rank_idx - 1
            if max_idx >= 0:
                bh_approved = {s for s, _ in sorted_p[: max_idx + 1]}

        approved_map: Dict[int, Dict[str, Any]] = {}
        for c in candidates:
            s = c["slot"]
            ok = bool(
                s in bh_approved
                and c["pip"] >= 0.85
                and c["hold_support"]
                and c["hold_r2"] >= 0.62
                and (c["hold_before"] - c["hold_after"] > max(0.001, 0.62 * c["hold_before"]))
                and c["per_ep_pos"] >= 2
                and c["per_ep_min"] > -0.004
            )
            c["approved"] = ok
            if ok:
                approved_map[s] = c
        return candidates, approved_map


class BlindUnifiedLearner:
    NON_SELF_SLOTS = tuple(s for s in range(5, 30) if (s - 5) // 5 != (s - 5) % 5)
    MAX_REGIMES = 8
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
        self.pure_regime = arm in (
            "v015_pure_regime_analytic_elbow",
            "v015_pure_regime_quantile_grid",
            "v015_additive_distilled_latent_refinement",
        )
        self.analytic_elbow = arm != "v015_pure_regime_quantile_grid"
        self.use_latent_pivot = arm == "v015_additive_distilled_latent_refinement"
        self.use_gate = arm != "all_pairs"
        self.use_infogain_probe = arm != "all_pairs"
        self.straddle_mode = self.pure_regime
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
        self.discovered_hinge_blocks = sparse_cls(set(range(30)), hinge_mode=True)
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
            pure_regime=self.pure_regime,
            analytic_elbow=self.analytic_elbow,
        )
        self.discovered_specs: Dict[int, Dict[str, Any]] = {}
        self.anchor_memory: Dict[int, Dict[str, Any]] = {}
        self.regime_anchor_memory: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self.regime_discovered_specs: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self.evaluated_segs: set[Tuple[int, int]] = set()
        self.active_slots: set[int] = set()
        self.early_old_slots: set[int] = set()
        self.events: List[Dict[str, Any]] = []
        self.detected_changepoints: List[int] = []
        self.segments: List[Tuple[int, int]] = [(0, 0)]
        self.current_seg_start = 0
        self.current_regime_id = 0
        self.num_regimes = 1
        self.regime_active_slots: Dict[int, set[int]] = {0: set()}
        self.compositional_regime_id = 0

        self.regime_visits: Dict[int, int] = {s: 0 for s in self.NON_SELF_SLOTS}
        self.total_visits: Dict[int, int] = {s: 0 for s in self.NON_SELF_SLOTS}
        self.regime_tail_err: Dict[int, float] = {s: 0.0 for s in self.NON_SELF_SLOTS}
        self.tentative_specs: Dict[int, Dict[str, Any]] = {}
        self.tentative_counts: Dict[int, Tuple[int, int]] = {}
        self.fisher_diag: Dict[int, float] = {s: 0.1 for s in self.NON_SELF_SLOTS}
        self._planned_t1_action: Optional[int] = None
        self._action_queue: List[int] = []
        self.updates = 0
        self.slot_scale_nonzero_after_finalize = False
        self.regime_prior_alters_forward = False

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

    def _compile_lut_for_action(self, bank_x: np.ndarray, bank_r: np.ndarray) -> np.ndarray:
        if len(bank_x) == 0:
            return np.zeros((self.LUT_POINTS, 6), dtype=np.float32)
        grid = self._lut_grid
        if np.all(self.driver_axis == self.driver_axis[0]):
            drv = int(self.driver_axis[0])
            xr = bank_x[:, drv][None, :]
            w = np.exp(-0.5 * ((grid - xr) / 0.04) ** 2)
            w /= np.sum(w, axis=1, keepdims=True) + 1e-8
            return (w @ bank_r).astype(np.float32)
        lut = np.zeros((self.LUT_POINTS, 6), dtype=np.float32)
        for d in range(6):
            drv = int(self.driver_axis[d])
            xr = bank_x[:, drv][None, :]
            w = np.exp(-0.5 * ((grid - xr) / 0.04) ** 2)
            w /= np.sum(w, axis=1, keepdims=True) + 1e-8
            lut[:, d] = (w @ bank_r[:, d]).astype(np.float32)
        return lut

    def _compile_trimmed_lut(self, xa: np.ndarray, ga: np.ndarray) -> np.ndarray:
        lut_tmp = self._compile_lut_for_action(xa, ga)
        pred_tmp = self._lut_lookup_np(xa, np.zeros(len(xa), dtype=np.int64), lut=lut_tmp[None])
        abs_r = np.abs(ga - pred_tmp)
        row_max = np.max(abs_r, axis=1)
        med_r = float(np.median(row_max))
        thr = min(0.16, max(0.085, 2.8 * med_r))
        keep = row_max < thr
        if keep.sum() >= 12:
            lut_tmp = self._compile_lut_for_action(xa[keep], ga[keep])
        return lut_tmp

    def _build_node_bank(self, excl_slots: set[int]) -> None:
        if len(self.episodes) < 4:
            self.use_outcome_node = False
            return
        xs, as_, ys = [], [], []
        for bound in (1.45, 2.5):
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
        if len(X_full) > 260:
            sub = np.linspace(0, len(X_full) - 1, 260, dtype=np.int64)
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

    def _candidate_action_lut(self, tgt_a: int, cand_slot: int) -> np.ndarray:
        excl = self.active_slots | {cand_slot}
        cache_key = (int(tgt_a), tuple(sorted(excl)))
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
        if len(xa) > 160:
            idx_a = np.linspace(0, len(xa) - 1, 160, dtype=np.int64)
            xa, ya = xa[idx_a], ya[idx_a]
        ga = (ya - self.gamma[None, :] * xa).astype(np.float32)
        lut_tmp = self._compile_trimmed_lut(xa, ga)
        self._cand_lut_cache[cache_key] = lut_tmp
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

    def _segment_episodes(self, ep_node_res: List[np.ndarray]) -> List[Tuple[int, int]]:
        E = len(self.episodes)
        min_seg = 6 if self.pure_regime else 7
        if E < 2 * min_seg or not self.use_outcome_node:
            self.segments = [(0, E)]
            return self.segments
        M_visit = np.zeros((E, 20), dtype=np.float64)
        M_spike = np.zeros((E, 20), dtype=np.float64)
        M_rms = np.zeros((E, 20), dtype=np.float64)
        amp_thr = max(0.085, 2.3 * self.est_noise_floor) if self.pure_regime else 0.088
        for i, (ep, r_node) in enumerate(zip(self.episodes, ep_node_res)):
            rt = ep["route"]
            for j, s in enumerate(self.NON_SELF_SLOTS):
                m = rt[:, s] > 0
                if m.any():
                    M_visit[i, j] = 1.0
                    r_m = r_node[m]
                    if float(np.max(np.abs(r_m))) > amp_thr:
                        M_spike[i, j] = 1.0
                    M_rms[i, j] = math.log(max(float(np.mean(r_m * r_m)), 1e-4))

        def _ll(k: np.ndarray, n: np.ndarray) -> np.ndarray:
            p = (k + 0.25) / (n + 0.5)
            return k * np.log(p) + (n - k) * np.log(1.0 - p)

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
                glr[valid] = _ll(kL[valid], nL[valid]) + _ll(kR[valid], nR[valid]) - _ll(kL[valid] + kR[valid], nL[valid] + nR[valid])
                score = float(np.sum(np.maximum(0.0, glr - 1.30)) + 0.5 * np.max(glr))
                if self.pure_regime:
                    mL = (M_visit[lo:t] * M_rms[lo:t]).sum(axis=0) / np.maximum(nL, 1.0)
                    mR = (M_visit[t:hi] * M_rms[t:hi]).sum(axis=0) / np.maximum(nR, 1.0)
                    norm_shift = np.where(valid, ((nL * nR) / (nL + nR)) * ((mL - mR) ** 2) * 0.12, 0.0)
                    score += float(np.sum(np.maximum(0.0, norm_shift - 0.8)))
                if score > best_score:
                    best_score = score
                    best_t = t
            thresh = 2.9 if self.pure_regime else 3.2
            if best_score >= thresh and best_t > 0:
                cps.append(best_t)
                _recurse(lo, best_t)
                _recurse(best_t, hi)

        _recurse(0, E)
        cps = sorted(set(cps))
        self.detected_changepoints = cps
        bounds = [0] + cps + [E]
        self.segments = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
        return self.segments

    def _update_regime_trackers(self, seg_start: int, reg_idx: int, ep_node_res: List[np.ndarray]) -> None:
        if seg_start != self.current_seg_start:
            self.current_seg_start = seg_start
        self.current_regime_id = min(reg_idx, self.MAX_REGIMES - 1)
        self.num_regimes = max(self.num_regimes, self.current_regime_id + 1)
        self.regime_active_slots.setdefault(self.current_regime_id, set())
        self.regime_visits = {s: 0 for s in self.NON_SELF_SLOTS}
        self.regime_tail_err = {s: 0.0 for s in self.NON_SELF_SLOTS}
        self.tentative_specs.clear()
        self.tentative_counts.clear()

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
                if s not in self.active_slots and (errs > 0.08).sum() >= 2 and len(xx) >= 4:
                    tspec = _fit_relation(
                        xx,
                        rr,
                        np.full(6, 0.05),
                        min_rows=4,
                        min_active=2,
                        min_inactive=1,
                        analytic_elbow=self.analytic_elbow,
                    )
                    if tspec is not None:
                        self.tentative_specs[s] = tspec
                        u = tspec["s_dir"] * xx[:, tspec["k"]]
                        self.tentative_counts[s] = (int((u > tspec["th"] + 0.035).sum()), int((u < tspec["th"] - 0.02).sum()))
                        phi = np.maximum(u - tspec["th"], 0.0)
                        self.fisher_diag[s] = float(np.sum(phi * phi) + 0.1)
            if s in self.discovered_specs and slot_x[s]:
                xx = np.concatenate(slot_x[s], axis=0)
                sp = self.discovered_specs[s]
                u = sp["s_dir"] * xx[:, sp["k"]]
                self.tentative_counts[s] = (int((u > sp["th"] + 0.035).sum()), int((u < sp["th"] - 0.02).sum()))
            elif s in self.library.posteriors and s not in self.tentative_specs:
                post = self.library.posteriors[s]
                self.tentative_specs[s] = dict(post["spec"])
                self.tentative_counts[s] = self.library.support_counts.get(s, (0, 0))

    def _step_obs_batch(self, obs6: np.ndarray, p_a: np.ndarray, a: np.ndarray) -> np.ndarray:
        if not self.use_outcome_node:
            return obs6
        nxt = self.gamma[None, :] * obs6 + self._lut_lookup_np(obs6, a)
        valid = (p_a >= 0) & (p_a != a)
        if valid.any():
            slots = 5 + 5 * p_a + a
            for s in np.unique(slots[valid]):
                s_int = int(s)
                m = valid & (slots == s_int)
                if s_int in self.active_slots:
                    w_s = self.discovered_hinge_blocks.blocks[str(s_int)].detach().numpy() * 1.45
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
        for s in np.unique(slots[valid]):
            s_int = int(s)
            m = valid & (slots == s_int)
            vis = self.regime_visits.get(s_int, 0)
            tot_v = self.total_visits.get(s_int, 0)
            need = 1.4 / (1.0 + 0.18 * vis) + (0.9 if vis < 8 else 0.0) + (0.6 if tot_v < 14 else 0.0)
            post = self.library.posteriors.get(s_int)
            tail_err = self.regime_tail_err.get(s_int, 0.0)
            pip = float(post["pip"]) if post is not None else 0.0
            if s_int in self.active_slots:
                na, ni = self.library.support_counts.get(s_int, (6, 4))
                unc = 0.25 if (na >= 6 and ni >= 3) else 1.2
            elif post is not None:
                ent = -(pip * math.log(max(pip, 1e-6)) + (1.0 - pip) * math.log(max(1.0 - pip, 1e-6)))
                unc = 1.5 * ent + 1.8 * min(tail_err / 0.11, 1.5)
            else:
                unc = 2.1 * min(tail_err / 0.11, 1.5)

            sc_m = np.full(int(m.sum()), need + unc, dtype=np.float64)
            spec = self.tentative_specs.get(s_int) or self.discovered_specs.get(s_int)
            confident_straddle = (s_int in self.active_slots) or (tail_err > max(0.082, 2.1 * self.est_noise_floor)) or (pip >= 0.40)
            if spec is not None and (not self.pure_regime or confident_straddle):
                u = spec["s_dir"] * obs6[m, spec["k"]]
                phi = np.maximum(u - spec["th"], 0.0)
                dopt = 0.75 * np.log1p((phi * phi) / max(self.fisher_diag.get(s_int, 0.1), 0.1))
                na, ni = self.library.support_counts.get(s_int, self.tentative_counts.get(s_int, (0, 0)))
                straddle_w = 3.2 if self.straddle_mode else 2.6
                if s_int not in self.active_slots or na < 6 or ni < 3:
                    act_side = u > spec["th"] + 0.035
                    inact_side = u < spec["th"] - 0.02
                    if na < 8:
                        sc_m[act_side] += straddle_w / (1.0 + 0.22 * na)
                    if ni < 5:
                        sc_m[inact_side] += straddle_w / (1.0 + 0.22 * ni)
                    if self.straddle_mode:
                        if na < 6:
                            sc_m[act_side] += 0.7 * np.minimum(u[act_side] - spec["th"], 0.6)
                        if ni < 3:
                            sc_m[inact_side] += 0.7 * np.minimum(spec["th"] - u[inact_side], 0.6)
                    near = np.abs(u - spec["th"]) < 0.25
                    sc_m[near] += 0.8
                sc_m += dopt
                if self.pure_regime and step_idx == 0 and s_int in self.active_slots:
                    sc_m[u > spec["th"] + 0.05] += 0.65
            elif self.straddle_mode:
                sc_m += 0.35 * np.minimum(max_non_drv[m], 1.5)
            if step_idx >= 1:
                sc_m += (0.55 if self.straddle_mode else 0.45) * np.minimum(non_drv_mag[m], 2.5)
                if self.straddle_mode:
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
        total_scores += 0.05 * self.rng.random(n_seq)
        best_chain = seq_arr[int(np.argmax(total_scores))]
        self._action_queue = [int(a) for a in best_chain[1:]]
        return int(best_chain[0])

    def _grow(self) -> None:
        if len(self.episodes) < 8:
            return
        self._build_node_bank(set(self.active_slots))
        if not self.use_outcome_node:
            return

        ep_node_res = [self._ep_node_residual(ep) for ep in self.episodes]
        segments = self._segment_episodes(ep_node_res)
        last_seg = segments[-1]
        self._update_regime_trackers(last_seg[0], len(segments) - 1, ep_node_res)

        E = len(self.episodes)
        eval_segments: List[Tuple[int, int, int]] = []
        for r_idx, (a_idx, b_idx) in enumerate(segments):
            if b_idx - a_idx < 6:
                continue
            trim_a = a_idx + 1 if (a_idx > 0 and b_idx - a_idx >= 12) else a_idx
            seg_key = (trim_a, b_idx)
            if self.pure_regime or b_idx >= E - 16 or seg_key not in self.evaluated_segs:
                eval_segments.append((r_idx, trim_a, b_idx))
        if E >= 16:
            win_lo = max(0, E - 16)
            if all(win_lo != sa for _, sa, sb in eval_segments if sb == E):
                eval_segments.append((min(len(segments) - 1, self.MAX_REGIMES - 1), win_lo, E))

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
                        spec = _fit_relation(fx[:, :6], fy, np.full(6, 0.04), min_rows=2, min_active=1, min_inactive=0, analytic_elbow=False)
                        w = _make_hinge_block(spec) if spec is not None else np.zeros((19, 6), dtype=np.float32)
                        if spec is None:
                            w[0, :] = np.mean(fy, axis=0)
                        self.events.append({"at": E, "slot": int(s), "seg": [int(seg_a), int(seg_b)], "approved": True, "spec": spec})
                        self.active_slots.add(s)
                        if spec is not None:
                            self.discovered_specs[s] = dict(spec)
                            self.regime_discovered_specs[(reg_id, s)] = dict(spec)
                        with torch.no_grad():
                            self.discovered_hinge_blocks.blocks[str(s)].copy_(torch.as_tensor(0.55 * w))
                            self.regime_slot_memory.mem_blocks[reg_id, s].copy_(torch.as_tensor(0.8 * w))
                            self.regime_gate_params.slot_logits[s].fill_(2.5)
                    continue

                if not vis_eps:
                    continue
                tgt_a = (s - 5) % 5
                cand_lut = self._candidate_action_lut(tgt_a, s)
                ep_ids: List[int] = []
                ep_x_list: List[np.ndarray] = []
                ep_res_list: List[np.ndarray] = []
                for ep in vis_eps:
                    m = ep["route"][:, s] > 0
                    ep_ids.append(int(ep["id"]))
                    ep_x_list.append(ep["x"][m, :6])
                    ep_res_list.append(self._ep_node_residual(ep, s, cand_lut)[m])
                self.library.record_segment(s, seg_key, reg_id, ep_ids, ep_res_list, ep_x_list, noise_floor=self.est_noise_floor)
                if len(vis_eps) >= 2:
                    r_all = np.concatenate(ep_res_list, axis=0)
                    if float(np.max(np.abs(r_all))) > max(0.085, 2.3 * self.est_noise_floor):
                        self.regime_active_slots.setdefault(reg_id, set()).add(s)
            if (not self.pure_regime) and seg_b < E - 16:
                self.evaluated_segs.add((seg_a, seg_b))

        if not self.use_gate:
            return

        recomp_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}

        def _recomp_lookup(ep_id: int, slot: int) -> Tuple[np.ndarray, np.ndarray]:
            key = (ep_id, slot)
            if key in recomp_cache:
                return recomp_cache[key]
            ep = self.episodes[ep_id]
            m = ep["route"][:, slot] > 0
            if not m.any():
                res_pair = (np.zeros((0, 6), dtype=np.float32), np.zeros((0, 6), dtype=np.float32))
            else:
                tgt_a = (slot - 5) % 5
                cand_lut = self._candidate_action_lut(tgt_a, slot)
                res_pair = (ep["x"][m, :6], self._ep_node_residual(ep, slot, cand_lut)[m])
            recomp_cache[key] = res_pair
            return res_pair

        candidates, approved_map = self.library.evaluate_all_candidates(
            self.active_slots,
            residual_lookup_fn=_recomp_lookup if self.pure_regime else None,
            noise_floor=self.est_noise_floor,
            fdr_q=0.05,
        )
        for c in candidates:
            self.events.append(
                {
                    "at": int(E),
                    "slot": int(c["slot"]),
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
        for s, c in approved_map.items():
            self.active_slots.add(s)
            if E <= 18:
                self.early_old_slots.add(s)
            rec = {"w": c["w"].copy(), "spec": dict(c["spec"]), "hold_r2": float(c["hold_r2"]), "hold_rows": int(c["hold_rows"])}
            prev_m = self.anchor_memory.get(s)
            if prev_m is None or (rec["hold_r2"], rec["hold_rows"]) > (prev_m["hold_r2"], prev_m["hold_rows"]):
                self.anchor_memory[s] = rec
            chosen = self.anchor_memory[s]
            self.discovered_specs[s] = dict(chosen["spec"])
            target_regs = set(c.get("reg_ids", [self.current_regime_id])) | {self.current_regime_id}
            for r_id in target_regs:
                r_clamped = min(max(0, int(r_id)), self.MAX_REGIMES - 1)
                self.regime_active_slots.setdefault(r_clamped, set()).add(s)
                self.regime_anchor_memory[(r_clamped, s)] = copy.deepcopy(chosen)
                self.regime_discovered_specs[(r_clamped, s)] = dict(chosen["spec"])
            with torch.no_grad():
                self.discovered_hinge_blocks.blocks[str(s)].copy_(torch.as_tensor(0.55 * chosen["w"]))
                sc = float(torch.sigmoid(self.regime_slot_memory.slot_scale[s]).item())
                w_mem = torch.as_tensor((0.45 / max(sc, 0.1)) * chosen["w"])
                for r_id in target_regs:
                    r_clamped = min(max(0, int(r_id)), self.MAX_REGIMES - 1)
                    self.regime_slot_memory.mem_blocks[r_clamped, s].copy_(w_mem)
                if self.regime_gate_params.slot_logits[s].item() < 2.0:
                    self.regime_gate_params.slot_logits[s].fill_(3.0)
        if self.regime_active_slots:
            best_reg = max(self.regime_active_slots.keys(), key=lambda r: (len(self.regime_active_slots[r]), r))
            self.compositional_regime_id = int(best_reg)

    def _active_mask_torch(self) -> torch.Tensor:
        mask = torch.zeros(30, dtype=torch.float32)
        for s in self.active_slots:
            mask[s] = 1.0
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
        active_mask: torch.Tensor,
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
        gated_rel_route = route_t * (g * active_mask)[None, :]
        hinge_route = gated_rel_route if hinge_slot_mask is None else gated_rel_route * hinge_slot_mask[None, :]
        hinge_corr = self.discovered_hinge_blocks(f_t, hinge_route)
        sgd_scale = torch.cat((0.5 + 0.5 * g[:5], torch.ones(25, dtype=g.dtype, device=g.device)))
        sgd_corr = self.sgd_head(f_t, route_t * sgd_scale[None, :])
        mem_corr = self.regime_slot_memory(f_t, hinge_route, regime_probs)
        a_oh = F.one_hot(a_t, 5).to(h_t.dtype)
        nn_in = torch.cat((h_t[:, :6], h_t[:, :6] - h_t[:, 6:12], a_oh, h_t[:, 18:23], base_pred), dim=-1)
        res_corr = self.neural_residual_transition_head(nn_in)
        return base_pred + hinge_corr + 0.25 * sgd_corr + mem_corr + res_corr, latent_res

    def _regime_probs_for_id(self, reg_id: int) -> torch.Tensor:
        probs = torch.zeros(self.MAX_REGIMES, dtype=torch.float32)
        r = min(max(0, int(reg_id)), self.MAX_REGIMES - 1)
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
        active_m = self._active_mask_torch()
        n_r = max(1, min(self.num_regimes, self.MAX_REGIMES))
        scores = np.zeros(n_r, dtype=np.float32)
        for r in range(n_r):
            rp = torch.zeros(self.MAX_REGIMES, dtype=torch.float32)
            rp[r] = 1.0
            pred_r, _ = self._forward_step_torch(h_t, a_t, rt_t, rp, active_m)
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
        active_mask = self._active_mask_torch()
        anchor_targets = {s: torch.as_tensor(0.55 * rec["w"], dtype=torch.float32) for s, rec in self.anchor_memory.items()} if anchor_hinges else {}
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
            pred, latent_res = self._forward_step_torch(h_t, a_t, rt_t, rp_t, active_mask)
            loss = (pred - y_t).square().mean()
            loss = loss + 2e-4 * sum(p.square().mean() for p in self.neural_residual_transition_head.parameters())
            if self.use_latent_pivot and latent_res is not None:
                with torch.no_grad():
                    anchor_pred = self._anchor_base_torch(h_t, a_t)
                    sq_err = (y_t - anchor_pred).square().mean(dim=-1)
                    w_inlier = torch.exp(-sq_err / 0.015)
                loss = loss + 0.25 * (w_inlier[:, None] * latent_res.square()).mean()
            if anchor_targets:
                loss = loss + 5e-3 * sum((self.discovered_hinge_blocks.blocks[str(s)] - tw).square().mean() for s, tw in anchor_targets.items())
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
                    pred_k, latent_k = self._forward_step_torch(h_cur, act_k, rt_k, rp_t, active_mask)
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
                    loss = loss + 5e-3 * sum((self.discovered_hinge_blocks.blocks[str(s)] - tw).square().mean() for s, tw in anchor_targets.items())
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
            self.total_visits[s] += int((route[:, s] > 0).sum())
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

        if len(self.episodes) >= 8 and (len(self.episodes) % 8 == 0 or len(self.episodes) == 144):
            self._grow()

        if len(self.episodes) % 4 == 0 or len(self.episodes) == 144:
            pool_eps = self.episodes[self.current_seg_start :]
            if len(pool_eps) < 4:
                pool_eps = self.episodes[-8:]
            sample_pool = [(self.current_regime_id, ep) for ep in pool_eps]
            self._train_joint_step(sample_pool, n_1step=2, n_unroll=1)

    def finalize_for_eval(self) -> None:
        if not self.early_old_slots and len(self.episodes) >= 16 and self.use_outcome_node:
            init_eps = self.episodes[:16]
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
            for s, chosen in self.anchor_memory.items():
                self.active_slots.add(s)
                self.discovered_specs[s] = dict(chosen["spec"])
                with torch.no_grad():
                    self.discovered_hinge_blocks.blocks[str(s)].copy_(torch.as_tensor(0.55 * chosen["w"]))
                    sc = float(torch.sigmoid(self.regime_slot_memory.slot_scale[s]).item())
                    # Collision-safe per-regime memory population: preserve distinct regime slots and compose on comp_r
                    self.regime_slot_memory.mem_blocks[comp_r, s].copy_(torch.as_tensor((0.45 / max(sc, 0.1)) * chosen["w"]))
                    for (r_k, s_k), rec_k in self.regime_anchor_memory.items():
                        if s_k == s:
                            self.regime_slot_memory.mem_blocks[r_k, s].copy_(torch.as_tensor((0.45 / max(sc, 0.1)) * rec_k["w"]))
                    if (self.regime_gate_params.slot_logits[s] + self.regime_gate_params.regime_prior[s]).item() < 2.2:
                        self.regime_gate_params.slot_logits[s].fill_(3.0)
        with torch.no_grad():
            self.regime_gate_params.regime_logits.zero_()
            self.regime_gate_params.regime_logits[comp_r] = 4.0

        if not torch.any(self.regime_slot_memory.slot_scale.abs() > 1e-6).item():
            raise RuntimeError("INVARIANT_VIOLATION:slot_scale_zeroed_after_finalize")
        self.slot_scale_nonzero_after_finalize = True

        multi_pool: List[Tuple[int, Dict[str, Any]]] = []
        for r_idx, (a_idx, b_idx) in enumerate(self.segments):
            r_id = min(r_idx, self.MAX_REGIMES - 1)
            for ep in self.episodes[a_idx:b_idx]:
                multi_pool.append((r_id, ep))
        if len(self.episodes) >= 128:
            for ep in self.episodes[112:128]:
                multi_pool.append((comp_r, ep))
                multi_pool.append((comp_r, ep))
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
        pred, _ = self._forward_step_torch(h_t, a_t, rt_t, rp_t, self._active_mask_torch())
        return pred.numpy().astype(np.float32), np.asarray(a, dtype=np.int64)

    @torch.no_grad()
    def rollout_batch_histories(self, histories: np.ndarray, seq: np.ndarray, sources: np.ndarray) -> np.ndarray:
        h_cur = torch.as_tensor(histories, dtype=torch.float32)
        seq_t = torch.as_tensor(seq, dtype=torch.long)
        active_mask = self._active_mask_torch()
        hinge_mask = self._non_old_hinge_mask_torch() if self.no_plan_use_hinges else None
        rp_t = self._regime_probs_for_id(self.compositional_regime_id)
        pred_comp = h_cur[:, :6]
        for k_idx in range(seq_t.shape[1]):
            act_k = seq_t[:, k_idx]
            rt_k = self._route_torch(h_cur, act_k)
            pred_comp, _ = self._forward_step_torch(h_cur, act_k, rt_k, rp_t, active_mask, hinge_slot_mask=hinge_mask)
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
        act_m = self._active_mask_torch()
        with torch.no_grad():
            f_base, _ = self._forward_step_torch(h_t, a_t, rt_t, rp_t, act_m)
            saved_prior = self.regime_gate_params.regime_prior.detach().clone()
            self.regime_gate_params.regime_prior.add_(0.25)
            f_pert, _ = self._forward_step_torch(h_t, a_t, rt_t, rp_t, act_m)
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


def _run_arm_seed(
    arm: str,
    seed: int,
    baseline_root: Path,
    frozen_modules: Sequence[str],
    trainable_modules: Sequence[str],
    heldout_eps: List[Any],
    cached_pivots: Optional[Dict[str, Dict[int, Dict[str, Any]]]] = None,
    no_plan_target_arm: str = "v015_pure_regime_analytic_elbow",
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
        learner.arm = arm
        learner.no_plan_use_hinges = True
        mod_audit = copy.deepcopy(entry["mod_audit"])
        contract_ok = bool(entry["contract_ok"])
        pert_check = {"checked": False, "all_passed": True, "regime_prior_alters_forward": True, "modules": {}}
        ckpt_state = copy.deepcopy(entry["ckpt_state"])
        ckpt_state["ablation"] = arm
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
        role = "frozen_outside_latent_pivot" if (m == "latent_slot_transition_model" and arm != "v015_additive_distilled_latent_refinement") else "trainable"
        mod_audit[m] = _audit_module(role, pre_states[m], post_states[m])

    frozen_ok = all((not mod_audit[m]["updated"]) and mod_audit[m]["max_abs_delta"] == 0.0 for m in frozen_modules)
    core_trainable = [m for m in trainable_modules if m != "latent_slot_transition_model"]
    core_ok = all(mod_audit[m]["updated"] and mod_audit[m]["max_abs_delta"] > 0.0 for m in core_trainable)
    if arm == "v015_additive_distilled_latent_refinement":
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

    ckpt_state = {
        "ablation": arm,
        "seed": int(seed),
        **{m: copy.deepcopy(mod.state_dict()) for m, mod in mod_objs.items()},
        "gamma": learner.gamma.copy(),
        "driver_axis": learner.driver_axis.copy(),
        "discovered_specs": copy.deepcopy(learner.discovered_specs),
        "regime_discovered_specs": {f"{rk[0]}_{rk[1]}": copy.deepcopy(rv) for rk, rv in learner.regime_discovered_specs.items()},
        "detected_changepoints": list(learner.detected_changepoints),
    }

    if arm in ("v015_pure_regime_analytic_elbow", "v015_additive_distilled_latent_refinement") and cached_pivots is not None:
        cached_pivots.setdefault(arm, {})[int(seed)] = {
            "learner": copy.deepcopy(learner),
            "mod_audit": copy.deepcopy(mod_audit),
            "contract_ok": bool(contract_ok),
            "ckpt_state": copy.deepcopy(ckpt_state),
        }

    causal_hooks = None
    if arm in ("v015_pure_regime_analytic_elbow", "v015_additive_distilled_latent_refinement"):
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
        "detected_changepoints": list(learner.detected_changepoints),
        "k_step_rollout_mse": k_mse,
        "forward_usage_perturbation": pert_check,
        "slot_scale_nonzero_after_finalize": bool(learner.slot_scale_nonzero_after_finalize),
        "th_diagnostics": th_diag,
        "eval": eval_res,
        "gradient_ownership_audit": {"contract_satisfied": bool(contract_ok), "modules": mod_audit},
        "checkpoint_state": ckpt_state,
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

    trained_arms = (
        "v015_pure_regime_analytic_elbow",
        "v015_analytic_elbow_only",
        "v015_pure_regime_quantile_grid",
        "v015_additive_distilled_latent_refinement",
        "all_pairs",
    )

    heldout_by_seed = {seed: _collect_same_world_heldout_rollout_episodes(seed, baseline_root) for seed in dev_seeds}
    cached_pivots: Dict[str, Dict[int, Dict[str, Any]]] = {}
    all_results: Dict[str, List[Dict[str, Any]]] = {k: [] for k in trained_arms + ("no_plan_use_hinges",)}
    checkpoint_manifest: Dict[str, str] = {}
    raw_artifacts: Dict[str, str] = {}

    t_total = time.perf_counter()

    def _save_run(arm_name: str, seed_val: int, res_obj: Dict[str, Any]) -> None:
        ckpt_state = res_obj.pop("checkpoint_state")
        ckpt_name = f"ckpt_seed_{seed_val}_{arm_name}.pt"
        ckpt_path = artifacts_dir / ckpt_name
        torch.save(ckpt_state, ckpt_path)
        checkpoint_manifest[ckpt_name] = _sha256_file(ckpt_path)
        raw_artifacts[ckpt_name] = str(ckpt_path)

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
    pivot_names = ("v015_pure_regime_analytic_elbow", "v015_additive_distilled_latent_refinement")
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
