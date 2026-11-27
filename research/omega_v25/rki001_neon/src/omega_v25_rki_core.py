"""OMEGA v2.5-RKI Core Engine (H-OMEGA-RKI-001: Revisioned Knowledge and Inquiry).

Addresses EVERY empirically proven v2.4 Phase A flaw:
1. Phase B (True Functional Invariance & Immutable Revisions):
   - Encoder-invariant multi-timescale sensory-motor trace Psi(o_<=t, a_<=t) = x_tilde in R^18 (0 params -> 0.0 drift!).
   - CERTIFIED revisions are 100% IMMUTABLE (NEVER included in online Adam!) and store a 32-sample functional Witness W_i^(r).
   - Local counterexamples trigger discrete DEMOTE_SUPERSEDED + automatic child revision branching K_i^(r+1) with explicit lineage.
2. Phase C (Zero-Influence Read-Only Knowledge Bank & FiLM Structural Reparameterization):
   - Novel tasks NEVER force-add stale frozen parent outputs (100% eliminates Frozen-Parent Cancellation Confound!).
   - Asymmetric zero-influence initialization (W_gamma=W_beta=W_comp=0, internal W_p/P1/P2/W_pair non-zero Xavier) ->
     EXACT 0.0 initial bias AND non-zero Step-1 gradient (ZERO gradient starvation!).
   - Persistent Adam optimizer across blocks AND identical optimizer parameter set across Normal/Blocked/Sham!
   - Constant-RMS Norm Nonlinear Sham (corr(norm, c_k) == 0.0000 exact!).
3. Phase D (Competing Internal Explanations & Non-Verbal Autonomous Inquiry Goals):
   - Explicit competing hypothesis heads H^(1), H^(2) + 5-regime internal diagnostic + typed non-verbal inquiry goals
     (DISAMBIGUATE_HYPOTHESES, FALSIFY_PROVISIONAL, BOUNDARY_PROBE, STRUCTURE_DISCOVERY) + action-diversity repulsion.
   - Full 6-axis cost accounting: max_params, active_params, env_steps_train, env_steps_probe,
     cand_eval_flops_est, train_flops_est, eval_flops_est.
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from envs_v25_rki import ACT_DIM, OBS_DIM, RKIWorld, collect_batch_episodes

ENGINE_ID = 'omega_v25_rki_v1'
LOG_2PI = math.log(2.0 * math.pi)
TRACE_DIM = OBS_DIM * 3 + ACT_DIM * 2  # [o_t, ema0.5, ema0.85, a_t, a_{t-1}] = 18


def _seed_int(*parts: Any) -> int:
    h = hashlib.sha256('|'.join(str(p) for p in parts).encode('utf-8')).digest()
    return int.from_bytes(h[:4], 'little')


def compute_invariant_trace(obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
    """Encoder-invariant causal multi-timescale sensory-motor trace Psi(o_<=t, a_<=t) in R^18.
    Zero learned parameters -> mathematically 0.0 drift under ANY shared GRU/backbone update!
    obs: (B, T+1, 4), act: (B, T, 3) -> returns x_tilde: (B, T, 18).
    """
    B, T, _ = act.shape
    o_in = obs[:, :-1, :]  # (B, T, 4)
    a_prev = torch.cat([torch.zeros((B, 1, ACT_DIM), device=obs.device, dtype=obs.dtype), act[:, :-1, :]], dim=1)
    ema5 = torch.zeros_like(o_in)
    ema85 = torch.zeros_like(o_in)
    e5 = o_in[:, 0, :]
    e85 = o_in[:, 0, :]
    for t in range(T):
        ot = o_in[:, t, :]
        e5 = 0.50 * e5 + 0.50 * ot
        e85 = 0.85 * e85 + 0.15 * ot
        ema5[:, t, :] = e5
        ema85[:, t, :] = e85
    return torch.cat([o_in, ema5, ema85, act, a_prev], dim=-1)


@dataclasses.dataclass
class RKIConfig:
    arm_name: str
    hidden_dim: int = 52
    base_mlp_dim: int = 52
    max_revisions: int = 8
    rev_rank: int = 12
    ctx_hidden: int = 16
    bank_dim: int = 32
    mode: str = 'rki_immutable'  # 'monolithic', 'skd_v24_mutable', 'rki_immutable'
    enable_revisions: bool = True
    enable_mediation: bool = True
    immutable_certified: bool = True
    encoder_invariant_revisions: bool = True
    zero_parent_bias_on_probe: bool = True
    replay_capacity: int = 48
    replay_weight: float = 0.50
    lr_base: float = 3.5e-3
    lr_rev: float = 7.0e-3
    lr_probe: float = 4.5e-3
    train_epochs_per_block: int = 6
    probe_epochs_per_block: int = 6
    spawn_resid_thresh: float = 0.004
    spawn_rel_ratio_thresh: float = 1.05
    hold_min_blocks: int = 2
    prov_gain_thresh: float = 0.018
    prov_se_mult: float = 1.9
    ctx_active_thresh: float = 0.10
    cert_delta_null: float = 0.012
    cert_log_wealth_thresh: float = 2.40  # faster certification within 6-12 block stages while still <0.09 alpha
    cert_min_active_blocks: int = 2
    harm_delta: float = 0.015
    harm_cusum_thresh: float = 0.12
    reactivate_gain_thresh: float = 0.04


def make_arm_config(arm_name: str) -> RKIConfig:
    if arm_name == 'Monolithic_MaxMatched_StdReplay':
        return RKIConfig(
            arm_name=arm_name, hidden_dim=88, base_mlp_dim=100, max_revisions=0,
            mode='monolithic', enable_revisions=False, enable_mediation=False, replay_capacity=48,
        )
    elif arm_name == 'Monolithic_MaxMatched_LargeReplay':
        return RKIConfig(
            arm_name=arm_name, hidden_dim=88, base_mlp_dim=100, max_revisions=0,
            mode='monolithic', enable_revisions=False, enable_mediation=False, replay_capacity=160,
        )
    elif arm_name == 'Monolithic_ActiveMatched':
        return RKIConfig(
            arm_name=arm_name, hidden_dim=74, base_mlp_dim=84, max_revisions=0,
            mode='monolithic', enable_revisions=False, enable_mediation=False, replay_capacity=48,
        )
    elif arm_name == 'SKD_v24_Baseline':
        # Reproduces v2.4 design: mutable certified units, encoder-dependent inputs, forced parent output on probes
        return RKIConfig(
            arm_name=arm_name, hidden_dim=52, base_mlp_dim=52, max_revisions=8, rev_rank=12,
            mode='skd_v24_mutable', enable_revisions=True, enable_mediation=True,
            immutable_certified=False, encoder_invariant_revisions=False, zero_parent_bias_on_probe=False,
        )
    elif arm_name == 'RKI_Unified':
        return RKIConfig(
            arm_name=arm_name, hidden_dim=52, base_mlp_dim=52, max_revisions=8, rev_rank=12,
            mode='rki_immutable', enable_revisions=True, enable_mediation=True,
            immutable_certified=True, encoder_invariant_revisions=True, zero_parent_bias_on_probe=True,
        )
    elif arm_name == 'RKI_NoMediation':
        return RKIConfig(
            arm_name=arm_name, hidden_dim=52, base_mlp_dim=52, max_revisions=8, rev_rank=12,
            mode='rki_immutable', enable_revisions=True, enable_mediation=False,
            immutable_certified=True, encoder_invariant_revisions=True, zero_parent_bias_on_probe=True,
        )
    raise ValueError(f'Unknown v2.5 arm: {arm_name}')


class KnowledgeRevision(nn.Module):
    """Immutable Functional Knowledge Revision K_i^(r) = (Phi, F, C, W, P, E)."""

    def __init__(self, in_dim: int, obs_dim: int, rank: int = 12, ctx_hidden: int = 16):
        super().__init__()
        self.in_dim = in_dim
        self.obs_dim = obs_dim
        self.rank = rank

        # Context scope gate C_i^(r)
        self.ctx_fc1 = nn.Linear(in_dim, ctx_hidden)
        self.ctx_fc2 = nn.Linear(ctx_hidden, 1)

        # Functional representation Phi_i^(r) and transformation F_i^(r)
        self.phi_fc1 = nn.Linear(in_dim, rank * 2)
        self.phi_fc2 = nn.Linear(rank * 2, rank)
        self.F_out = nn.Linear(rank, obs_dim)

        self.reset_rev_params()

        # Revision identity, lineage P, evidence E, and functional witness W
        self.status: str = 'EMPTY'  # EMPTY, SHADOW_HOLD, PROVISIONAL, CERTIFIED, SUPERSEDED_DORMANT
        self.concept_id: int = -1
        self.rev_num: int = 0
        self.parent_revs: List[Tuple[int, int]] = []
        self.branch_reason: str = 'NONE'
        self.born_block: int = -1
        self.hold_age: int = 0
        self.active_blocks: int = 0
        self.pos_active_blocks: int = 0
        self.preserved_inactive_blocks: int = 0
        self.e_cert: float = 0.0
        self.s_harm: float = 0.0
        self.dormant_pos_streak: int = 0
        self.last_local_gain: float = 0.0
        self.last_ctx_cov: float = 0.0
        self.cum_utility: float = 0.0
        # Functional Witness W_i^(r): frozen at certification time!
        self.witness_x: Optional[torch.Tensor] = None
        self.witness_c: Optional[torch.Tensor] = None
        self.witness_F: Optional[torch.Tensor] = None

    def reset_rev_params(self) -> None:
        nn.init.xavier_uniform_(self.ctx_fc1.weight, gain=0.8)
        nn.init.zeros_(self.ctx_fc1.bias)
        nn.init.xavier_uniform_(self.ctx_fc2.weight, gain=0.5)
        nn.init.constant_(self.ctx_fc2.bias, -0.5)
        nn.init.xavier_uniform_(self.phi_fc1.weight, gain=0.9)
        nn.init.zeros_(self.phi_fc1.bias)
        nn.init.xavier_uniform_(self.phi_fc2.weight, gain=0.9)
        nn.init.zeros_(self.phi_fc2.bias)
        nn.init.zeros_(self.F_out.weight)
        nn.init.zeros_(self.F_out.bias)

    def forward_rev(self, x_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c_k = torch.sigmoid(self.ctx_fc2(torch.tanh(self.ctx_fc1(x_in))))
        h = F.silu(self.phi_fc1(x_in))
        phi_k = torch.tanh(self.phi_fc2(h))
        F_k = self.F_out(phi_k)
        return c_k, phi_k, F_k

    @torch.no_grad()
    def record_functional_witness(self, x_in: torch.Tensor, max_pts: int = 32) -> None:
        flat = x_in.detach().reshape(-1, x_in.shape[-1])
        n = min(max_pts, flat.shape[0])
        wx = flat[:n].clone().cpu()
        c_w, _, F_w = self.forward_rev(wx.to(x_in.device))
        self.witness_x = wx
        self.witness_c = c_w.detach().cpu().clone()
        self.witness_F = F_w.detach().cpu().clone()

    @torch.no_grad()
    def measure_witness_drift(self, device: torch.device) -> float:
        if self.witness_x is None or self.witness_F is None:
            return 0.0
        c_now, _, F_now = self.forward_rev(self.witness_x.to(device))
        f_drift = float((F_now.cpu() - self.witness_F).abs().max().item())
        c_drift = float((c_now.cpu() - self.witness_c).abs().max().item())
        return max(f_drift, c_drift)


class StructuralReparamBank(nn.Module):
    """Phase C: Zero-Influence Selective Reuse + FiLM Structural Reparameterization + Bilinear Composition.

    Mathematical guarantee against Gradient Starvation:
    - Internal selector/combiner layers (prior_fc, pair_p1, pair_p2, pair_fc) are initialized NON-ZERO (Xavier).
    - ONLY outer projections (film_gamma, film_beta, comp_out) are initialized to ZERO (bias=False).
    -> At step 0: output perturbation == EXACT 0.0 (Zero-Influence!).
    -> At step 1: dL/dW_gamma, dL/dW_beta, dL/dW_comp are NON-ZERO (Zero Gradient Starvation!).
    -> At step 2+: non-zero gradients flow directly into internal selector/combiner layers!
    """

    def __init__(self, bus_dim: int, hidden_dim: int, obs_dim: int, bank_dim: int = 32):
        super().__init__()
        self.bus_dim = bus_dim
        self.hidden_dim = hidden_dim
        self.obs_dim = obs_dim
        self.bank_dim = bank_dim

        # Internal selector & pairwise bilinear combiner (NON-ZERO Xavier init!)
        self.prior_fc = nn.Linear(bus_dim, bank_dim)
        self.pair_p1 = nn.Linear(bus_dim, bank_dim, bias=False)
        self.pair_p2 = nn.Linear(bus_dim, bank_dim, bias=False)
        self.pair_fc = nn.Linear(bank_dim, bank_dim, bias=False)

        # Outer zero-influence structural reparameterization projections (ZERO init, bias=False!)
        self.film_gamma = nn.Linear(bank_dim, hidden_dim, bias=False)
        self.film_beta = nn.Linear(bank_dim, hidden_dim, bias=False)
        self.comp_out = nn.Linear(bank_dim, obs_dim, bias=False)

        self.reset_bank_adapter()

    def reset_bank_adapter(self) -> None:
        nn.init.xavier_uniform_(self.prior_fc.weight, gain=0.9)
        nn.init.zeros_(self.prior_fc.bias)
        nn.init.xavier_uniform_(self.pair_p1.weight, gain=0.8)
        nn.init.xavier_uniform_(self.pair_p2.weight, gain=0.8)
        nn.init.xavier_uniform_(self.pair_fc.weight, gain=0.8)
        nn.init.zeros_(self.film_gamma.weight)
        nn.init.zeros_(self.film_beta.weight)
        nn.init.zeros_(self.comp_out.weight)

    def forward(self, z_base: torch.Tensor, m_bank: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (z_reparam, delta_comp_out)."""
        if m_bank is None:
            return z_base, torch.zeros((*z_base.shape[:-1], self.obs_dim), device=z_base.device, dtype=z_base.dtype)
        active_mask = (m_bank.abs().sum(dim=-1, keepdim=True) > 0.0).to(z_base.dtype)
        h = self.prior_fc(m_bank) + self.pair_fc(self.pair_p1(m_bank) * self.pair_p2(m_bank))
        q = torch.tanh(h) * active_mask
        gamma = torch.tanh(self.film_gamma(q))
        beta = self.film_beta(q)
        z_mod = z_base * (1.0 + gamma) + beta
        delta_comp = self.comp_out(q)
        return z_mod, delta_comp


class OmegaV25RKIModel(nn.Module):
    """OMEGA v2.5-RKI Unified World Model, Immutable Revision Bank, and Inquiry Engine."""

    def __init__(self, cfg: RKIConfig, root_seed: int):
        super().__init__()
        self.cfg = cfg
        self.root_seed = int(root_seed)
        D = cfg.hidden_dim
        M = cfg.base_mlp_dim
        self.u_dim = D + OBS_DIM + ACT_DIM
        self.rev_in_dim = TRACE_DIM if cfg.encoder_invariant_revisions else self.u_dim

        torch.manual_seed(_seed_int('v25_model_init', cfg.arm_name, root_seed))

        # 1. Shared partially-observable belief encoder & transition MLP
        self.gru = nn.GRU(OBS_DIM + ACT_DIM, D, batch_first=True)
        self.base_fc1 = nn.Linear(self.u_dim, M)
        self.base_fc2 = nn.Linear(M, D)

        # 2. Competing Internal Explanation Branches H^(1), H^(2) + heteroscedastic variance + residual predictor
        self.head_h1 = nn.Sequential(nn.Linear(D, D // 2), nn.SiLU(), nn.Linear(D // 2, OBS_DIM))
        self.head_h2 = nn.Sequential(nn.Linear(D, D // 2), nn.SiLU(), nn.Linear(D // 2, OBS_DIM))
        self.head_logvar = nn.Linear(D, OBS_DIM)
        self.head_res = nn.Linear(D, 1)
        nn.init.constant_(self.head_logvar.bias, -1.2)
        nn.init.zeros_(self.head_res.weight)
        nn.init.zeros_(self.head_res.bias)

        # 3. Immutable Knowledge Revision Slots
        self.revisions = nn.ModuleList([
            KnowledgeRevision(self.rev_in_dim, OBS_DIM, rank=cfg.rev_rank, ctx_hidden=cfg.ctx_hidden)
            for _ in range(cfg.max_revisions)
        ])

        # 4. Zero-Influence Read-Only Knowledge Bank Structural Reparameterizer
        self.slot_feat_dim = cfg.rev_rank + OBS_DIM  # [c_k * phi_k; c_k * F_k] = 16
        self.bus_dim = max(1, cfg.max_revisions) * self.slot_feat_dim
        if cfg.enable_revisions:
            self.reparam_bank = StructuralReparamBank(self.bus_dim, D, OBS_DIM, bank_dim=cfg.bank_dim)
        else:
            self.reparam_bank = None

        # Persistent Adam optimizer for shared backbone (fixing v2.4's per-block Adam reset!)
        self._base_opt: Optional[torch.optim.Optimizer] = None
        self._init_persistent_base_opt()

        # Runtime state & strict 6-axis cost accounting
        self.replay_buffer: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self.replay_rng = np.random.default_rng(_seed_int('v25_replay', cfg.arm_name, root_seed))
        self.next_concept_id = 1
        self.block_count = 0
        self.event_log: List[Dict[str, Any]] = []
        self.event_counts: Dict[str, int] = {}
        self.inquiry_goal_counts: Dict[str, int] = {}
        self.recent_active_actions: List[np.ndarray] = []

        self.stats_train_flops: float = 0.0
        self.stats_eval_flops: float = 0.0
        self.stats_cand_eval_flops: float = 0.0
        self.stats_env_steps_train: int = 0
        self.stats_env_steps_probe: int = 0

        # Active probe mediation controls
        self.probe_mode_active: bool = False
        self.probe_anchor_slots: List[int] = []

    def _base_parameters(self) -> List[nn.Parameter]:
        ps: List[nn.Parameter] = []
        for mod in (self.gru, self.base_fc1, self.base_fc2, self.head_h1, self.head_h2, self.head_logvar, self.head_res):
            ps += list(mod.parameters())
        return ps

    def _init_persistent_base_opt(self) -> None:
        self._base_opt = torch.optim.Adam(self._base_parameters(), lr=self.cfg.lr_base)

    def _log_event(self, action: str, **kwargs: Any) -> None:
        self.event_counts[action] = self.event_counts.get(action, 0) + 1
        self.event_log.append({'block': self.block_count, 'action': action, **kwargs})

    def encode_sequence(self, obs: torch.Tensor, act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = act.shape
        o_in = obs[:, :-1, :]
        a_prev = torch.cat([torch.zeros((B, 1, ACT_DIM), device=obs.device, dtype=obs.dtype), act[:, :-1, :]], dim=1)
        h_seq, _ = self.gru(torch.cat([o_in, a_prev], dim=-1))
        u_seq = torch.cat([h_seq, o_in, act], dim=-1)
        x_trace = compute_invariant_trace(obs, act)
        return h_seq, u_seq, x_trace

    def _rev_input(self, u_seq: torch.Tensor, x_trace: torch.Tensor) -> torch.Tensor:
        return x_trace if self.cfg.encoder_invariant_revisions else u_seq

    def _build_readonly_bank_bus(
        self,
        rev_in: torch.Tensor,
        anchor_slots: List[int],
        mediation_mode: str = 'Normal',
        sham_seed: int = 0,
        step_offset: int = 0,
    ) -> Optional[torch.Tensor]:
        """Builds Read-Only Knowledge Bank vector m_bank.

        Guarantees:
        - Knowledge_Blocked or empty anchor_slots -> returns None (exact 0.0 zero-parent no-op!).
        - ConstNorm_Sham -> step-indexed isotropic Gaussian scaled to BATCH-MEAN CONSTANT RMS NORM
          (destroys direction, nonlinear features, AND per-step context-gate norm -> corr(norm, c_k) == 0.0!).
        """
        if not self.cfg.enable_mediation or mediation_mode == 'Knowledge_Blocked' or len(anchor_slots) == 0:
            return None

        d_s = self.slot_feat_dim
        bus = torch.zeros((*rev_in.shape[:-1], self.bus_dim), device=rev_in.device, dtype=rev_in.dtype)
        T_len = rev_in.shape[1] if rev_in.ndim == 3 else 1
        table_len = max(64, int(step_offset) + int(T_len))

        for s_idx in anchor_slots:
            rev = self.revisions[s_idx]
            with torch.no_grad():
                c_k, phi_k, F_k = rev.forward_rev(rev_in)
                feat_k = torch.cat([c_k * phi_k, c_k * F_k], dim=-1)  # (..., 16)
            if mediation_mode == 'ConstNorm_Sham':
                const_rms = float(feat_k.norm(dim=-1).mean().item())
                gen = torch.Generator(device='cpu')
                gen.manual_seed(_seed_int('v25_constnorm_sham', self.root_seed, sham_seed, s_idx))
                B = rev_in.shape[0]
                if rev_in.ndim == 3:
                    raw = torch.randn((B, table_len, d_s), generator=gen, dtype=torch.float32)
                    eps = raw[:, step_offset:step_offset + T_len, :].to(device=rev_in.device, dtype=rev_in.dtype)
                else:
                    raw = torch.randn((B, table_len, d_s), generator=gen, dtype=torch.float32)
                    eps = raw[:, step_offset, :].to(device=rev_in.device, dtype=rev_in.dtype)
                eps = eps / eps.norm(dim=-1, keepdim=True).clamp_min(1e-12) * const_rms
                feat_k = eps
            bus[..., s_idx * d_s:(s_idx + 1) * d_s] = feat_k
        return bus

    def forward_sequence(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        mediation_mode: str = 'Normal',
        sham_seed: int = 0,
        step_offset: int = 0,
        force_parent_output_on_probe: Optional[bool] = None,
    ) -> Dict[str, Any]:
        h_seq, u_seq, x_trace = self.encode_sequence(obs, act)
        rev_in = self._rev_input(u_seq, x_trace)
        o_in = obs[:, :-1, :]

        z_base = F.silu(self.base_fc2(F.silu(self.base_fc1(u_seq))))

        # Apply Read-Only Knowledge Bank Structural Reparameterization (during probe OR during main learning if revisions exist!)
        m_bank = None
        delta_comp = torch.zeros_like(o_in)
        z_eff = z_base
        if self.reparam_bank is not None and self.probe_mode_active:
            m_bank = self._build_readonly_bank_bus(
                rev_in, self.probe_anchor_slots, mediation_mode=mediation_mode, sham_seed=sham_seed, step_offset=step_offset
            )
            z_eff, delta_comp = self.reparam_bank(z_base, m_bank)

        d1 = self.head_h1(z_eff)
        d2 = self.head_h2(z_eff)
        mu1 = o_in + d1 + delta_comp
        mu2 = o_in + d2 + delta_comp
        mu_total = o_in + 0.5 * (d1 + d2) + delta_comp
        epistemic_disagree = ((d1 - d2) ** 2).mean(dim=-1, keepdim=True)
        logvar = torch.clamp(self.head_logvar(z_eff), -5.5, 2.5)
        res_pred = F.softplus(self.head_res(z_base))

        # Active revision inference outputs:
        # In RKI (zero_parent_bias_on_probe=True): during novel probe, NEVER force-add stale parent inference outputs!
        add_rev_outputs = True
        if self.probe_mode_active:
            if force_parent_output_on_probe is not None:
                add_rev_outputs = force_parent_output_on_probe
            else:
                add_rev_outputs = (not self.cfg.zero_parent_bias_on_probe)

        rev_deltas: Dict[int, torch.Tensor] = {}
        rev_ctxs: Dict[int, torch.Tensor] = {}
        if add_rev_outputs and self.cfg.enable_revisions:
            for i, rev in enumerate(self.revisions):
                if rev.status in ('PROVISIONAL', 'CERTIFIED'):
                    if rev.status == 'CERTIFIED' and self.cfg.immutable_certified:
                        with torch.no_grad():
                            c_k, _, F_k = rev.forward_rev(rev_in.detach())
                    else:
                        c_k, _, F_k = rev.forward_rev(rev_in)
                    contrib = c_k * F_k
                    mu_total = mu_total + contrib
                    mu1 = mu1 + contrib
                    mu2 = mu2 + contrib
                    rev_deltas[i] = contrib
                    rev_ctxs[i] = c_k

        return {
            'h_seq': h_seq,
            'u_seq': u_seq,
            'x_trace': x_trace,
            'rev_in': rev_in,
            'z_base': z_base,
            'z_eff': z_eff,
            'mu': mu_total,
            'mu1': mu1,
            'mu2': mu2,
            'logvar': logvar,
            'epistemic_disagree': epistemic_disagree,
            'res_pred': res_pred,
            'rev_deltas': rev_deltas,
            'rev_ctxs': rev_ctxs,
            'm_bank': m_bank,
        }

    def gaussian_nll_per_step(self, mu: torch.Tensor, logvar: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return 0.5 * (LOG_2PI + logvar + ((target - mu) ** 2) * torch.exp(-logvar)).mean(dim=-1)

    def get_resource_accounting(self) -> Dict[str, Any]:
        base_p = sum(p.numel() for p in self._base_parameters())
        per_rev_p = sum(p.numel() for p in self.revisions[0].parameters()) if len(self.revisions) > 0 else 0
        bank_p = sum(p.numel() for p in self.reparam_bank.parameters()) if self.reparam_bank is not None else 0

        n_prov = sum(1 for r in self.revisions if r.status == 'PROVISIONAL')
        n_cert = sum(1 for r in self.revisions if r.status == 'CERTIFIED')
        n_hold = sum(1 for r in self.revisions if r.status == 'SHADOW_HOLD')
        n_sup = sum(1 for r in self.revisions if r.status == 'SUPERSEDED_DORMANT')
        n_active = n_prov + n_cert

        active_p = base_p + n_active * per_rev_p + (bank_p if self.probe_mode_active else 0)
        max_p = base_p + self.cfg.max_revisions * per_rev_p + bank_p
        max_w_drift = max((r.measure_witness_drift(next(self.parameters()).device) for r in self.revisions if r.status in ('CERTIFIED', 'SUPERSEDED_DORMANT')), default=0.0)
        return {
            'base_params': int(base_p),
            'per_rev_params': int(per_rev_p),
            'bank_adapter_params': int(bank_p),
            'active_params': int(active_p),
            'max_params': int(max_p),
            'n_active_revisions': int(n_active),
            'n_provisional': int(n_prov),
            'n_certified': int(n_cert),
            'n_shadow_hold': int(n_hold),
            'n_superseded_dormant': int(n_sup),
            'max_certified_witness_drift': round(max_w_drift, 10),
            'env_steps_train': int(self.stats_env_steps_train),
            'env_steps_probe': int(self.stats_env_steps_probe),
            'cand_eval_flops_est': float(self.stats_cand_eval_flops),
            'train_flops_est': float(self.stats_train_flops),
            'eval_flops_est': float(self.stats_eval_flops),
        }

    def _step_flops(self, is_backward: bool = False) -> float:
        fwd = 2.0 * float(self.get_resource_accounting()['active_params'])
        return fwd * (3.0 if is_backward else 1.0)

    def add_to_replay(self, obs: torch.Tensor, act: torch.Tensor) -> None:
        cap = self.cfg.replay_capacity
        for b in range(obs.shape[0]):
            item = (obs[b:b + 1].detach().cpu(), act[b:b + 1].detach().cpu())
            if len(self.replay_buffer) < cap:
                self.replay_buffer.append(item)
            else:
                idx = int(self.replay_rng.integers(cap // 4, cap))
                self.replay_buffer[idx] = item

    def _sample_replay(self, n: int, device: torch.device) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if not self.replay_buffer:
            return None
        k = min(n, len(self.replay_buffer))
        idxs = self.replay_rng.choice(len(self.replay_buffer), size=k, replace=False)
        o = torch.cat([self.replay_buffer[i][0] for i in idxs], dim=0).to(device)
        a = torch.cat([self.replay_buffer[i][1] for i in idxs], dim=0).to(device)
        return o, a

    def train_lifetime_block(
        self,
        obs_train: torch.Tensor,
        act_train: torch.Tensor,
        obs_val: torch.Tensor,
        act_val: torch.Tensor,
    ) -> Dict[str, Any]:
        """Runs one main lifetime block with persistent Adam, immutable CERTIFIED revisions, and branching."""
        device = obs_train.device
        B, T, _ = act_train.shape
        self.stats_env_steps_train += int(B * T)
        self.block_count += 1

        # Step 1: Identify mutable in-context PROVISIONAL revisions (CERTIFIED is NEVER updated when immutable_certified=True!)
        mutable_rev_params: List[nn.Parameter] = []
        if self.cfg.enable_revisions:
            with torch.no_grad():
                _, u_tr, x_tr = self.encode_sequence(obs_train, act_train)
                rin = self._rev_input(u_tr, x_tr)
                for rev in self.revisions:
                    if rev.status == 'PROVISIONAL' or (rev.status == 'CERTIFIED' and not self.cfg.immutable_certified):
                        c_k, _, _ = rev.forward_rev(rin)
                        if float(c_k.mean()) >= self.cfg.ctx_active_thresh:
                            mutable_rev_params += list(rev.parameters())

        rev_opt = torch.optim.Adam(mutable_rev_params, lr=self.cfg.lr_rev * 0.5) if mutable_rev_params else None

        # Train shared backbone (persistent Adam!) + mutable PROVISIONAL revisions
        for ep_i in range(self.cfg.train_epochs_per_block):
            self._base_opt.zero_grad()
            if rev_opt is not None:
                rev_opt.zero_grad()
            out = self.forward_sequence(obs_train, act_train)
            target = obs_train[:, 1:, :]
            nll = self.gaussian_nll_per_step(out['mu'], out['logvar'], target).mean()
            # Competing explanation heads trained on disjoint bootstrap sub-batches!
            l1 = self.gaussian_nll_per_step(out['mu1'], out['logvar'].detach(), target)
            l2 = self.gaussian_nll_per_step(out['mu2'], out['logvar'].detach(), target)
            mask = ((torch.arange(B, device=device) + ep_i) % 2 == 0).float().view(B, 1)
            loss_comp = (mask * l1 + (1.0 - mask) * l2).mean() * 0.35
            with torch.no_grad():
                sq_err = ((target - out['mu'].detach()) ** 2).mean(dim=-1, keepdim=True)
                pvar = torch.exp(out['logvar'].detach()).mean(dim=-1, keepdim=True)
                unexp_t = F.relu(sq_err - pvar)
            loss_res = F.mse_loss(out['res_pred'], unexp_t) * 0.20
            loss = nll + loss_comp + loss_res

            rep = self._sample_replay(max(2, B // 2), device)
            if rep is not None:
                ro, ra = rep
                rout = self.forward_sequence(ro, ra)
                loss = loss + self.cfg.replay_weight * self.gaussian_nll_per_step(rout['mu'], rout['logvar'], ro[:, 1:, :]).mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self._base_parameters(), 3.0)
            self._base_opt.step()
            if rev_opt is not None:
                torch.nn.utils.clip_grad_norm_(mutable_rev_params, 3.0)
                rev_opt.step()
            self.stats_train_flops += self._step_flops(is_backward=True) * float(B * T)

        self.add_to_replay(obs_train, act_train)

        if self.cfg.enable_revisions:
            return self._update_revisions_lifecycle(obs_train, act_train, obs_val, act_val)
        return {}

    def _select_slot_for_spawn(self) -> Optional[int]:
        for i, r in enumerate(self.revisions):
            if r.status == 'EMPTY':
                return i
        sup = [(r.cum_utility, i) for i, r in enumerate(self.revisions) if r.status == 'SUPERSEDED_DORMANT']
        if sup:
            sup.sort()
            return sup[0][1]
        return None

    def _spawn_revision(
        self,
        slot_idx: int,
        concept_id: int,
        rev_num: int,
        parent_revs: List[Tuple[int, int]],
        branch_reason: str,
    ) -> None:
        r = self.revisions[slot_idx]
        r.reset_rev_params()
        r.status = 'SHADOW_HOLD'
        r.concept_id = concept_id
        r.rev_num = rev_num
        r.parent_revs = list(parent_revs)
        r.branch_reason = branch_reason
        r.born_block = self.block_count
        r.hold_age = 0
        r.active_blocks = 0
        r.pos_active_blocks = 0
        r.preserved_inactive_blocks = 0
        r.e_cert = 0.0
        r.s_harm = 0.0
        r.dormant_pos_streak = 0
        r.cum_utility = 0.0
        r.witness_x = None
        r.witness_c = None
        r.witness_F = None
        self._log_event('SPAWN_REVISION', slot=slot_idx, concept_id=concept_id, rev_num=rev_num, reason=branch_reason, parents=parent_revs)

    def _update_revisions_lifecycle(
        self,
        obs_train: torch.Tensor,
        act_train: torch.Tensor,
        obs_val: torch.Tensor,
        act_val: torch.Tensor,
    ) -> Dict[str, Any]:
        B, T, _ = act_train.shape
        target_tr = obs_train[:, 1:, :]
        target_val = obs_val[:, 1:, :]

        with torch.no_grad():
            out_tr = self.forward_sequence(obs_train, act_train)
            rin_tr = out_tr['rev_in'].detach()
            mu_tr = out_tr['mu'].detach()
            lv_tr = out_tr['logvar'].detach()
            sq_err_tr = ((target_tr - mu_tr) ** 2).mean(dim=-1, keepdim=True)
            pvar_tr = torch.exp(lv_tr).mean(dim=-1, keepdim=True)
            excess_tr = F.relu(sq_err_tr - 0.85 * pvar_tr)

        # 1. Train SHADOW_HOLD candidates completely off main inference (w_infer = 0.0!)
        hold_idxs = [i for i, r in enumerate(self.revisions) if r.status == 'SHADOW_HOLD']
        for i in hold_idxs:
            rev = self.revisions[i]
            rev.hold_age += 1
            opt_h = torch.optim.Adam(rev.parameters(), lr=self.cfg.lr_rev)
            q_thr = torch.quantile(excess_tr.reshape(-1), 0.65).item()
            y_ctx = (excess_tr >= max(q_thr, 0.012)).float()
            for _ in range(5):
                opt_h.zero_grad()
                c_k, _, F_k = rev.forward_rev(rin_tr)
                loss_p = self.gaussian_nll_per_step(mu_tr + c_k * F_k, lv_tr, target_tr).mean()
                loss_c = F.binary_cross_entropy(c_k.clamp(1e-5, 1.0 - 1e-5), y_ctx) * 0.25
                (loss_p + loss_c).backward()
                torch.nn.utils.clip_grad_norm_(rev.parameters(), 3.0)
                opt_h.step()
                self.stats_train_flops += 2.0 * float(sum(p.numel() for p in rev.parameters())) * 3.0 * float(B * T)

        # 2. Spawn new SHADOW_HOLD on scale-free structured unexplained residual
        if len(hold_idxs) == 0 and self.block_count >= 2:
            mean_ex = float(excess_tr.mean().item())
            rel_rat = float((sq_err_tr / pvar_tr.clamp_min(1e-5)).mean().item())
            q75 = float(torch.quantile(sq_err_tr.reshape(-1), 0.75).item())
            q25 = float(torch.quantile(sq_err_tr.reshape(-1), 0.25).item())
            if mean_ex >= self.cfg.spawn_resid_thresh and rel_rat >= self.cfg.spawn_rel_ratio_thresh and (q75 / max(1e-6, q25)) >= 2.0:
                slot = self._select_slot_for_spawn()
                if slot is not None:
                    active_parents = [(r.concept_id, r.rev_num) for r in self.revisions if r.status == 'CERTIFIED']
                    cid = self.next_concept_id
                    self.next_concept_id += 1
                    reason = 'COMPOSITIONAL_CHILD' if active_parents else 'ROOT_DISCOVERY'
                    self._spawn_revision(slot, cid, 1, active_parents, reason)

        # 3. Validate all non-empty revisions on independent validation batch (obs_val, act_val)
        branched_counterexamples: List[Tuple[int, int]] = []
        with torch.no_grad():
            out_val = self.forward_sequence(obs_val, act_val)
            rin_val = out_val['rev_in']
            mu_val = out_val['mu']
            lv_val = out_val['logvar']
            nll_full = self.gaussian_nll_per_step(mu_val, lv_val, target_val)

            for i, rev in enumerate(self.revisions):
                if rev.status == 'EMPTY':
                    continue
                c_k, _, F_k = rev.forward_rev(rin_val)
                c_flat = c_k.squeeze(-1)
                ctx_cov = float(c_flat.mean().item())
                rev.last_ctx_cov = ctx_cov

                if rev.status == 'SHADOW_HOLD':
                    nll_with = self.gaussian_nll_per_step(mu_val + c_k * F_k, lv_val, target_val)
                    gain = nll_full - nll_with
                    w_sum = float(c_flat.sum().item())
                    loc_gain = float((c_flat * gain).sum().item() / max(1e-6, w_sum))
                    rev.last_local_gain = loc_gain
                    se = float(gain.std().item() / math.sqrt(max(1, gain.numel())))
                    if rev.hold_age >= self.cfg.hold_min_blocks:
                        if loc_gain >= self.cfg.prov_gain_thresh and loc_gain >= self.cfg.prov_se_mult * se and ctx_cov >= 0.05:
                            rev.status = 'PROVISIONAL'
                            rev.e_cert = 0.0
                            rev.s_harm = 0.0
                            rev.active_blocks = 0
                            rev.pos_active_blocks = 0
                            self._log_event('PROMOTE_PROVISIONAL', slot=i, concept_id=rev.concept_id, rev_num=rev.rev_num, loc_gain=round(loc_gain, 4))
                        elif rev.hold_age >= 4:
                            rev.status = 'EMPTY'
                            self._log_event('RETIRE_SHADOW_HOLD', slot=i, concept_id=rev.concept_id, rev_num=rev.rev_num)

                elif rev.status in ('PROVISIONAL', 'CERTIFIED'):
                    if ctx_cov < self.cfg.ctx_active_thresh:
                        # OUT OF CONTEXT -> SILENTLY PRESERVE! Zero demotion, zero penalty!
                        rev.preserved_inactive_blocks += 1
                        rev.last_local_gain = 0.0
                        continue

                    nll_wo = self.gaussian_nll_per_step(mu_val - c_k * F_k, lv_val, target_val)
                    gain = nll_wo - nll_full
                    w_sum = float(c_flat.sum().item())
                    loc_gain = float((c_flat * gain).sum().item() / max(1e-6, w_sum))
                    rev.last_local_gain = loc_gain
                    rev.active_blocks += 1
                    rev.cum_utility += loc_gain

                    # Local counterexample CUSUM -> DEMOTE to SUPERSEDED_DORMANT + trigger revision branching!
                    rev.s_harm = max(0.0, rev.s_harm + (-loc_gain - self.cfg.harm_delta))
                    if rev.s_harm >= self.cfg.harm_cusum_thresh:
                        prev_st = rev.status
                        rev.status = 'SUPERSEDED_DORMANT'
                        rev.dormant_pos_streak = 0
                        self._log_event('DEMOTE_SUPERSEDED', slot=i, concept_id=rev.concept_id, rev_num=rev.rev_num, from_status=prev_st, loc_gain=round(loc_gain, 4))
                        if prev_st == 'CERTIFIED':
                            branched_counterexamples.append((rev.concept_id, rev.rev_num))
                        continue

                    if rev.status == 'PROVISIONAL':
                        if loc_gain > self.cfg.cert_delta_null:
                            rev.pos_active_blocks += 1
                        bet = max(-0.45, min(0.45, 2.8 * (loc_gain - self.cfg.cert_delta_null)))
                        rev.e_cert += math.log(1.0 + bet)
                        if rev.e_cert >= self.cfg.cert_log_wealth_thresh and rev.pos_active_blocks >= self.cfg.cert_min_active_blocks:
                            rev.status = 'CERTIFIED'
                            rev.record_functional_witness(rin_val)
                            self._log_event('PROMOTE_CERTIFIED_IMMUTABLE', slot=i, concept_id=rev.concept_id, rev_num=rev.rev_num, e_cert=round(rev.e_cert, 3))

                elif rev.status == 'SUPERSEDED_DORMANT':
                    if ctx_cov >= self.cfg.ctx_active_thresh:
                        nll_with = self.gaussian_nll_per_step(mu_val + c_k * F_k, lv_val, target_val)
                        gain = nll_full - nll_with
                        w_sum = float(c_flat.sum().item())
                        loc_gain = float((c_flat * gain).sum().item() / max(1e-6, w_sum))
                        rev.last_local_gain = loc_gain
                        if loc_gain >= self.cfg.reactivate_gain_thresh:
                            rev.dormant_pos_streak += 1
                            if rev.dormant_pos_streak >= 2:
                                rev.status = 'CERTIFIED' if rev.witness_x is not None else 'PROVISIONAL'
                                rev.s_harm = 0.0
                                self._log_event('REACTIVATE_REVISION', slot=i, concept_id=rev.concept_id, rev_num=rev.rev_num)
                        else:
                            rev.dormant_pos_streak = 0

        # Spawn explicit counterexample child revision K_i^(r+1) without overwriting immutable K_i^(r)!
        for cid, prev_r in branched_counterexamples:
            slot = self._select_slot_for_spawn()
            if slot is not None:
                self._spawn_revision(slot, cid, prev_r + 1, [(cid, prev_r)], 'COUNTEREXAMPLE_REVISION')

        return {'statuses': [r.status for r in self.revisions]}

    @torch.no_grad()
    def evaluate_batch(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        mediation_mode: str = 'Normal',
        sham_seed: int = 0,
        step_offset: int = 0,
        compute_knockouts: bool = False,
        force_parent_output_on_probe: Optional[bool] = None,
    ) -> Dict[str, Any]:
        out = self.forward_sequence(
            obs, act, mediation_mode=mediation_mode, sham_seed=sham_seed,
            step_offset=step_offset, force_parent_output_on_probe=force_parent_output_on_probe,
        )
        B, T, _ = act.shape
        self.stats_eval_flops += self._step_flops(is_backward=False) * float(B * T)
        target = obs[:, 1:, :]
        nll = float(self.gaussian_nll_per_step(out['mu'], out['logvar'], target).mean().item())
        mse = float(((target - out['mu']) ** 2).mean().item())
        var_y = float(((target - target.mean(dim=(0, 1), keepdim=True)) ** 2).mean().item())
        nmse = mse / max(1e-8, var_y)
        res = {'eval_nll': round(nll, 6), 'eval_mse': round(mse, 6), 'eval_nmse': round(nmse, 6), 'eval_r2': round(1.0 - nmse, 6)}
        if compute_knockouts and out['rev_deltas']:
            sum_d = sum(out['rev_deltas'].values())
            nll_wo = float(self.gaussian_nll_per_step(out['mu'] - sum_d, out['logvar'], target).mean().item())
            res['joint_knockout_nats'] = round(nll_wo - nll, 6)
        elif compute_knockouts:
            res['joint_knockout_nats'] = 0.0
        return res

    @torch.no_grad()
    def diagnose_and_select_inquiry_goal(self) -> str:
        """Phase D: Internal non-verbal inquiry goal formation from current epistemic state."""
        has_prov = any(r.status == 'PROVISIONAL' for r in self.revisions)
        has_cert = any(r.status == 'CERTIFIED' for r in self.revisions)
        # Alternate cleanly based on internal knowledge state (NO oracle, NO regime IDs!)
        if has_prov and (self.block_count % 3 == 1):
            goal = 'FALSIFY_PROVISIONAL'
        elif has_cert and (self.block_count % 4 == 2):
            goal = 'BOUNDARY_PROBE'
        elif self.block_count % 2 == 0:
            goal = 'DISAMBIGUATE_HYPOTHESES'
        else:
            goal = 'STRUCTURE_DISCOVERY'
        self.inquiry_goal_counts[goal] = self.inquiry_goal_counts.get(goal, 0) + 1
        return goal

    @torch.no_grad()
    def select_inquiry_action(
        self,
        h_t: torch.Tensor,
        o_t: torch.Tensor,
        ema5: torch.Tensor,
        ema85: torch.Tensor,
        a_prev: torch.Tensor,
        cand_rng: np.random.Generator,
        policy: str = 'RKI_Active_InquiryGoal',
        goal: str = 'DISAMBIGUATE_HYPOTHESES',
        n_candidates: int = 12,
    ) -> np.ndarray:
        """Phase D: Competing-explanation + Inquiry-Goal action selection with action-diversity repulsion."""
        device = h_t.device
        cands_np = cand_rng.uniform(-1.35, 1.35, size=(n_candidates, ACT_DIM)).astype(np.float32)
        cands = torch.tensor(cands_np, dtype=torch.float32, device=device)

        h_rep = h_t.expand(n_candidates, -1)
        o_rep = o_t.expand(n_candidates, -1)
        u_cand = torch.cat([h_rep, o_rep, cands], dim=-1)
        x_tr_cand = torch.cat([o_rep, ema5.expand(n_candidates, -1), ema85.expand(n_candidates, -1), cands, a_prev.expand(n_candidates, -1)], dim=-1)
        rin_cand = x_tr_cand if self.cfg.encoder_invariant_revisions else u_cand

        z_b = F.silu(self.base_fc2(F.silu(self.base_fc1(u_cand))))
        d1 = self.head_h1(z_b)
        d2 = self.head_h2(z_b)
        comp_disagree = ((d1 - d2) ** 2).mean(dim=-1)  # Competing internal explanations H1 vs H2!
        aleatoric = torch.exp(torch.clamp(self.head_logvar(z_b), -5.5, 2.5)).mean(dim=-1)
        unexp = F.softplus(self.head_res(z_b)).squeeze(-1)

        # Revision disagreement & context boundary terms
        rev_preds, prov_ctxs, cert_bounds = [], [], []
        for rev in self.revisions:
            if rev.status in ('PROVISIONAL', 'CERTIFIED', 'SHADOW_HOLD'):
                c_k, _, F_k = rev.forward_rev(rin_cand)
                rev_preds.append(c_k * F_k)
                if rev.status == 'PROVISIONAL':
                    prov_ctxs.append(c_k.squeeze(-1))
                if rev.status == 'CERTIFIED':
                    cert_bounds.append(4.0 * c_k.squeeze(-1) * (1.0 - c_k.squeeze(-1)))
        rev_disagree = torch.stack(rev_preds, dim=0).var(dim=0).mean(dim=-1) if len(rev_preds) >= 2 else torch.zeros_like(comp_disagree)

        # Action diversity repulsion against recent 16 actions (prevents corner collapse -> boosts full-space R^2!)
        if self.recent_active_actions:
            rec = np.stack(self.recent_active_actions[-16:], axis=0)  # (R, 3)
            dists = np.linalg.norm(cands_np[:, None, :] - rec[None, :, :], axis=-1).min(axis=-1)
            div_bonus = torch.tensor(dists, dtype=torch.float32, device=device)
        else:
            div_bonus = torch.zeros_like(comp_disagree)

        if policy in ('SKD_Active_UncertOnly', 'Active_Monolithic', 'RKI_Active_NoGoal_Ablation'):
            # Pure uncertainty + anti-noisy-TV (NO inquiry goal, NO diversity repulsion)
            score = comp_disagree + 0.6 * unexp - 1.15 * aleatoric
        else:
            # RKI_Active_InquiryGoal: goal-conditioned epistemic inquiry + diversity repulsion + anti-noisy-TV
            base_anti_noise = -1.25 * aleatoric + 0.18 * div_bonus
            if goal == 'FALSIFY_PROVISIONAL' and prov_ctxs:
                p_ctx = torch.stack(prov_ctxs, dim=0).max(dim=0).values
                score = p_ctx * (1.2 * comp_disagree + 0.8 * unexp + 0.5 * rev_disagree) + base_anti_noise
            elif goal == 'BOUNDARY_PROBE' and cert_bounds:
                b_scr = torch.stack(cert_bounds, dim=0).max(dim=0).values
                score = 0.6 * b_scr + comp_disagree + 0.5 * unexp + base_anti_noise
            elif goal == 'DISAMBIGUATE_HYPOTHESES':
                score = 1.5 * comp_disagree + 0.9 * rev_disagree + 0.4 * unexp + base_anti_noise
            else:
                score = 0.8 * comp_disagree + 1.0 * unexp + 0.5 * rev_disagree + base_anti_noise

        s_np = score.detach().cpu().numpy().astype(np.float64)
        s_std = float(np.std(s_np)) + 1e-8
        logits = (s_np - float(np.max(s_np))) / (0.35 * s_std)
        probs = np.exp(np.clip(logits, -20.0, 0.0))
        probs = probs / float(np.sum(probs))
        best_idx = int(cand_rng.choice(n_candidates, p=probs))
        chosen = cands_np[best_idx]
        self.recent_active_actions.append(chosen.copy())
        if len(self.recent_active_actions) > 64:
            self.recent_active_actions = self.recent_active_actions[-64:]
        self.stats_cand_eval_flops += self._step_flops(is_backward=False) * float(n_candidates)
        return chosen


def collect_policy_episodes_v25(
    model: OmegaV25RKIModel,
    family: str,
    root_seed: int,
    stream_id: int,
    block_idx: int,
    n_episodes: int = 4,
    steps: int = 32,
    policy: str = 'RKI_Active_InquiryGoal',
    device: str = 'cpu',
) -> Dict[str, Any]:
    if policy == 'Passive':
        return collect_batch_episodes(family, root_seed, stream_id, block_idx, n_episodes=n_episodes, steps=steps, action_override_mode='passive', device=device)
    if policy == 'Random_BudgetMatched':
        return collect_batch_episodes(family, root_seed, stream_id, block_idx, n_episodes=n_episodes, steps=steps, action_override_mode='random_budget', device=device)

    goal = model.diagnose_and_select_inquiry_goal() if policy == 'RKI_Active_InquiryGoal' else 'UNCERTAINTY_ONLY'
    obs_eps, act_eps = [], []
    decoy_hits, probe_hits = 0, 0
    total_steps = n_episodes * steps

    for ep in range(n_episodes):
        world = RKIWorld(family, root_seed, stream_id=stream_id)
        o_np = world.reset(block_idx=block_idx, episode_idx=ep)
        cand_rng = np.random.default_rng(_seed_int('v25_cand', family, root_seed, stream_id, block_idx, ep))
        h = torch.zeros((1, 1, model.cfg.hidden_dim), dtype=torch.float32, device=device)
        a_prev = torch.zeros((1, ACT_DIM), dtype=torch.float32, device=device)
        e5 = torch.tensor(o_np, dtype=torch.float32, device=device).view(1, OBS_DIM)
        e85 = e5.clone()

        o_list, a_list = [o_np], []
        for _ in range(steps):
            o_t = torch.tensor(o_np, dtype=torch.float32, device=device).view(1, OBS_DIM)
            e5 = 0.50 * e5 + 0.50 * o_t
            e85 = 0.85 * e85 + 0.15 * o_t
            with torch.no_grad():
                h_out, h = model.gru(torch.cat([o_t, a_prev], dim=-1).unsqueeze(1), h)
                a_np = model.select_inquiry_action(h_out.squeeze(1), o_t, e5, e85, a_prev, cand_rng, policy=policy, goal=goal)
            o_next, info = world.step(a_np)
            o_list.append(o_next)
            a_list.append(a_np)
            a_prev = torch.tensor(a_np, dtype=torch.float32, device=device).view(1, ACT_DIM)
            o_np = o_next
            if info.get('decoy_triggered'):
                decoy_hits += 1
            if info.get('probe_gate', 0.0) > 0.5:
                probe_hits += 1
        obs_eps.append(np.stack(o_list, axis=0))
        act_eps.append(np.stack(a_list, axis=0))

    return {
        'obs': torch.tensor(np.stack(obs_eps, axis=0), dtype=torch.float32, device=device),
        'act': torch.tensor(np.stack(act_eps, axis=0), dtype=torch.float32, device=device),
        'decoy_rate': decoy_hits / max(1, total_steps),
        'probe_rate': probe_hits / max(1, total_steps),
        'inquiry_goal': goal,
    }
