"""OMEGA v2.6-KRC Core Engine (H-OMEGA-KRC-001: Knowledge Recursive Composition).

Key scientific innovations over v2.5-RKI:
1. TRUE LIFETIME FUNCTIONAL PARENT-CALLING DAG (Phase B):
   - Every Revision K_j^(r) has bounded DAG depth d_j in {0, 1, 2} and up to MAX_PARENTS=3 immutable parent
     bindings P_j = [(cid, rev_num), ...], evaluated in strict topological depth order (0 -> 1 -> 2).
   - Parents are autonomously selected via empirical residual-aligned Ridge R^2 (ZERO human parent labels!).
   - FunctionalRevision.forward_rev ACTUALLY calls its bound immutable parent revisions from `certified_archive`,
     computes linear + pairwise bilinear parent interaction q_par(p_j), and combines with encoder-invariant x_tilde!
   - Non-Copy Novelty Gate: compositional children MUST achieve non_copy_novelty >= 0.15 beyond any linear
     combination of their parents' outputs before promotion!
   - Immutable archive preserves parent snapshots forever -> modifying/branching a parent NEVER drifts children (0.0!).
2. ANTI-OFFLOADING BACKBONE & COMPETING INTERNALIZATION (Phase A3 & B5):
   - Adds 0.25 * NLL(mu_base, target) auxiliary loss preventing v2.5's Backbone Offloading!
   - Implements competing `KRC_Internalize` arm (distilling certified revisions into shared backbone) alongside
     `KRC_Unified` (explicit functional DAG composition) and 3 Monolithic controls (SameWidth, ActiveMatched, MaxMatched)!
3. FULLY ENDOGENOUS INQUIRY ENGINE (Phase D — ZERO `block_count` schedules!):
   - Computes 4 continuous internal epistemic signals (competing explanation disagreement, provisional falsification,
     certified scope boundary, uncovered structure) weighted by online Empirical Learning Progress (ELP) EMA
     (honestly named `Online Disagreement + ELP Utility`, NOT Bayesian EIG!).
   - Dominant unresolved problem emerges endogenously as non-verbal Inquiry Goal Q_b driving closed-loop action selection!
4. 10-AXIS PARETO RESOURCE ACCOUNTING:
   max_params, active_params, memory_bytes_est, env_steps_train, env_steps_probe,
   train_flops_est, parent_call_flops_est, cand_eval_flops_est, eval_flops_est.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from envs_v26_krc import ACT_DIM, OBS_DIM, KRCWorld, collect_batch_episodes

ENGINE_ID = 'omega_v26_krc_v2'
LOG_2PI = math.log(2.0 * math.pi)
TRACE_DIM = OBS_DIM * 3 + ACT_DIM * 2  # 18
MAX_PARENTS = 3
MAX_DAG_DEPTH = 2


def _seed_int(*parts: Any) -> int:
    h = hashlib.sha256('|'.join(str(p) for p in parts).encode('utf-8')).digest()
    return int.from_bytes(h[:4], 'little')


def compute_invariant_trace(obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
    """Encoder-invariant causal multi-timescale sensory-motor trace Psi(o_<=t, a_<=t) in R^18."""
    B, T, _ = act.shape
    o_in = obs[:, :-1, :]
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
class KRCConfig:
    arm_name: str
    hidden_dim: int = 60
    base_mlp_dim: int = 64
    max_revisions: int = 8
    rev_rank: int = 12
    ctx_hidden: int = 14
    bank_dim: int = 32
    mode: str = 'krc_func_dag'  # 'monolithic', 'rki_v25', 'krc_func_dag', 'krc_internalize'
    enable_revisions: bool = True
    enable_lifetime_composition: bool = True
    enable_mediation: bool = True
    anti_offloading_weight: float = 0.25
    internalize_distill_weight: float = 0.0
    replay_capacity: int = 64
    replay_weight: float = 0.50
    lr_base: float = 3.5e-3
    lr_rev: float = 7.0e-3
    lr_probe: float = 4.5e-3
    train_epochs_per_block: int = 6
    probe_epochs_per_block: int = 6
    spawn_resid_thresh: float = 0.0035
    spawn_rel_ratio_thresh: float = 1.03
    parent_select_r2_thresh: float = 0.025
    non_copy_novelty_thresh: float = 0.15
    hold_min_blocks: int = 2
    prov_gain_thresh: float = 0.016
    prov_se_mult: float = 1.85
    ctx_active_thresh: float = 0.10
    cert_delta_null: float = 0.010
    cert_log_wealth_thresh: float = 2.20
    cert_min_active_blocks: int = 2
    harm_delta: float = 0.015
    harm_cusum_thresh: float = 0.12
    reactivate_gain_thresh: float = 0.04


def make_arm_config(arm_name: str) -> KRCConfig:
    if arm_name == 'Monolithic_SameWidth':
        return KRCConfig(
            arm_name=arm_name, hidden_dim=60, base_mlp_dim=64, max_revisions=0,
            mode='monolithic', enable_revisions=False, enable_lifetime_composition=False, enable_mediation=False,
            anti_offloading_weight=0.0,
        )
    elif arm_name == 'Monolithic_ActiveMatched':
        # Matches KRC_Unified realized active params (~34-39k) & train FLOPs!
        return KRCConfig(
            arm_name=arm_name, hidden_dim=70, base_mlp_dim=78, max_revisions=0,
            mode='monolithic', enable_revisions=False, enable_lifetime_composition=False, enable_mediation=False,
            anti_offloading_weight=0.0,
        )
    elif arm_name == 'Monolithic_MaxMatched':
        # Matches KRC_Unified upper-bound max params (~55-60k)!
        return KRCConfig(
            arm_name=arm_name, hidden_dim=88, base_mlp_dim=104, max_revisions=0,
            mode='monolithic', enable_revisions=False, enable_lifetime_composition=False, enable_mediation=False,
            anti_offloading_weight=0.0,
        )
    elif arm_name == 'RKI_v25_Baseline':
        # v2.5 behavior: no lifetime functional parent calls & no anti-offloading
        return KRCConfig(
            arm_name=arm_name, hidden_dim=60, base_mlp_dim=64, max_revisions=8, rev_rank=12,
            mode='rki_v25', enable_revisions=True, enable_lifetime_composition=False, enable_mediation=True,
            anti_offloading_weight=0.0,
        )
    elif arm_name == 'KRC_Unified':
        return KRCConfig(
            arm_name=arm_name, hidden_dim=60, base_mlp_dim=64, max_revisions=8, rev_rank=12,
            mode='krc_func_dag', enable_revisions=True, enable_lifetime_composition=True, enable_mediation=True,
            anti_offloading_weight=0.25,
        )
    elif arm_name == 'KRC_NoComposition':
        return KRCConfig(
            arm_name=arm_name, hidden_dim=60, base_mlp_dim=64, max_revisions=8, rev_rank=12,
            mode='krc_func_dag', enable_revisions=True, enable_lifetime_composition=False, enable_mediation=True,
            anti_offloading_weight=0.25,
        )
    elif arm_name == 'KRC_Internalize':
        return KRCConfig(
            arm_name=arm_name, hidden_dim=60, base_mlp_dim=64, max_revisions=8, rev_rank=12,
            mode='krc_internalize', enable_revisions=True, enable_lifetime_composition=True, enable_mediation=False,
            anti_offloading_weight=0.25, internalize_distill_weight=0.22,
        )
    raise ValueError(f'Unknown v2.6 arm: {arm_name}')


class FunctionalRevision(nn.Module):
    """Acyclic Functional Parent-Calling Knowledge Revision K_j^(r) = (Phi, F, C, W, P, depth, E)."""

    def __init__(self, trace_dim: int = TRACE_DIM, obs_dim: int = OBS_DIM, rank: int = 12, ctx_hidden: int = 14):
        super().__init__()
        self.trace_dim = trace_dim
        self.obs_dim = obs_dim
        self.rank = rank
        self.parent_feat_dim = rank + obs_dim  # 16 per parent
        self.parent_bus_dim = MAX_PARENTS * self.parent_feat_dim  # 48

        # Context scope gate C_j(x_tilde)
        self.ctx_fc1 = nn.Linear(trace_dim, ctx_hidden)
        self.ctx_fc2 = nn.Linear(ctx_hidden, 1)

        # Raw sensory-motor branch
        self.x_fc1 = nn.Linear(trace_dim, rank * 2)
        self.x_fc2 = nn.Linear(rank * 2, rank)

        # ACTUAL functional parent composition branch (linear + pairwise bilinear over parent outputs!)
        self.par_fc = nn.Linear(self.parent_bus_dim, rank, bias=False)
        self.par_a = nn.Linear(self.parent_bus_dim, rank, bias=False)
        self.par_b = nn.Linear(self.parent_bus_dim, rank, bias=False)
        self.par_pair = nn.Linear(rank, rank, bias=False)

        # Functional output F_j
        self.F_out = nn.Linear(rank, obs_dim)
        self.reset_rev_params()

        # Revision metadata, DAG lineage, novelty score, evidence, and immutable Witness
        self.status: str = 'EMPTY'  # EMPTY, SHADOW_HOLD, PROVISIONAL, CERTIFIED, SUPERSEDED_DORMANT
        self.concept_id: int = -1
        self.rev_num: int = 0
        self.dag_depth: int = 0
        self.parent_revs: List[Tuple[int, int]] = []  # exact immutable parent (concept_id, rev_num) keys!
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
        self.novelty_score: float = 1.0  # 1.0 for depth-0; 1 - R^2_lin(parents -> child) for depth>=1!
        self.cum_utility: float = 0.0

        # Immutable Functional Witness (stores x_tilde AND parent_bus at certification time!)
        self.witness_x: Optional[torch.Tensor] = None
        self.witness_p: Optional[torch.Tensor] = None
        self.witness_c: Optional[torch.Tensor] = None
        self.witness_F: Optional[torch.Tensor] = None

    def reset_rev_params(self) -> None:
        nn.init.xavier_uniform_(self.ctx_fc1.weight, gain=0.8)
        nn.init.zeros_(self.ctx_fc1.bias)
        nn.init.xavier_uniform_(self.ctx_fc2.weight, gain=0.5)
        nn.init.constant_(self.ctx_fc2.bias, -0.5)
        nn.init.xavier_uniform_(self.x_fc1.weight, gain=0.9)
        nn.init.zeros_(self.x_fc1.bias)
        nn.init.xavier_uniform_(self.x_fc2.weight, gain=0.9)
        nn.init.zeros_(self.x_fc2.bias)
        nn.init.xavier_uniform_(self.par_fc.weight, gain=0.85)
        nn.init.xavier_uniform_(self.par_a.weight, gain=0.85)
        nn.init.xavier_uniform_(self.par_b.weight, gain=0.85)
        nn.init.xavier_uniform_(self.par_pair.weight, gain=0.85)
        nn.init.zeros_(self.F_out.weight)
        nn.init.zeros_(self.F_out.bias)

    def forward_rev(self, x_tilde: torch.Tensor, parent_bus: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluates K_j^(r)(x_tilde, p_j) -> (c_j, phi_j, F_j)."""
        c_j = torch.sigmoid(self.ctx_fc2(torch.tanh(self.ctx_fc1(x_tilde))))
        h_x = self.x_fc2(F.silu(self.x_fc1(x_tilde)))
        if parent_bus is not None:
            mask = (parent_bus.abs().sum(dim=-1, keepdim=True) > 0.0).to(x_tilde.dtype)
            q_par = torch.tanh(self.par_fc(parent_bus) + self.par_pair(self.par_a(parent_bus) * self.par_b(parent_bus))) * mask
            phi_j = torch.tanh(h_x + q_par)
        else:
            phi_j = torch.tanh(h_x)
        F_j = self.F_out(phi_j)
        return c_j, phi_j, F_j

    @torch.no_grad()
    def record_witness(self, x_tilde: torch.Tensor, parent_bus: Optional[torch.Tensor], max_pts: int = 32) -> None:
        xf = x_tilde.detach().reshape(-1, x_tilde.shape[-1])
        n = min(max_pts, xf.shape[0])
        wx = xf[:n].clone().cpu()
        wp = parent_bus.detach().reshape(-1, parent_bus.shape[-1])[:n].clone().cpu() if parent_bus is not None else None
        c_w, _, F_w = self.forward_rev(wx.to(x_tilde.device), wp.to(x_tilde.device) if wp is not None else None)
        self.witness_x = wx
        self.witness_p = wp
        self.witness_c = c_w.detach().cpu().clone()
        self.witness_F = F_w.detach().cpu().clone()

    @torch.no_grad()
    def measure_witness_drift(self, device: torch.device, parent_bus_recomputed: Optional[torch.Tensor] = None) -> float:
        if self.witness_x is None or self.witness_F is None:
            return 0.0
        wp = parent_bus_recomputed if parent_bus_recomputed is not None else (self.witness_p.to(device) if self.witness_p is not None else None)
        c_now, _, F_now = self.forward_rev(self.witness_x.to(device), wp)
        return max(float((F_now.cpu() - self.witness_F).abs().max().item()), float((c_now.cpu() - self.witness_c).abs().max().item()))


def compute_non_copy_novelty(parent_outs: List[torch.Tensor], child_out: torch.Tensor) -> float:
    """Computes 1 - R^2_lin(parent_outs -> child_out). Returns 1.0 if no parents.
    Ensures a compositional child creates genuinely NEW nonlinear/relational function beyond linear copy!"""
    if not parent_outs:
        return 1.0
    Y = child_out.detach().cpu().reshape(-1, child_out.shape[-1]).numpy().astype(np.float64)
    X = np.concatenate([p.detach().cpu().reshape(-1, p.shape[-1]).numpy().astype(np.float64) for p in parent_outs], axis=-1)
    yc = Y - Y.mean(axis=0, keepdims=True)
    ss_tot = float((yc ** 2).sum())
    if ss_tot < 1e-10:
        return 0.0
    xc = X - X.mean(axis=0, keepdims=True)
    W = np.linalg.solve(xc.T @ xc + 1e-4 * np.eye(xc.shape[1]), xc.T @ yc)
    ss_res = float(((yc - xc @ W) ** 2).sum())
    r2 = max(0.0, min(1.0, 1.0 - ss_res / ss_tot))
    return float(1.0 - r2)


def compute_ridge_relevance_r2(feat: torch.Tensor, resid: torch.Tensor) -> float:
    """Empirical residual-aligned Ridge R^2 used for autonomous parent selection (zero human labels!)."""
    X = feat.detach().cpu().reshape(-1, feat.shape[-1]).numpy().astype(np.float64)
    Y = resid.detach().cpu().reshape(-1, resid.shape[-1]).numpy().astype(np.float64)
    n = X.shape[0]
    sp = int(0.7 * n)
    if sp < 10 or n - sp < 5:
        return 0.0
    Xtr, Xte, Ytr, Yte = X[:sp], X[sp:], Y[:sp], Y[sp:]
    xm, ym = Xtr.mean(0, keepdims=True), Ytr.mean(0, keepdims=True)
    Xc, Yc = Xtr - xm, Ytr - ym
    ss_tot = float(((Yte - Yte.mean(0, keepdims=True)) ** 2).sum())
    if ss_tot < 1e-10:
        return 0.0
    W = np.linalg.solve(Xc.T @ Xc + 1e-2 * np.eye(Xc.shape[1]), Xc.T @ Yc)
    pred = (Xte - xm) @ W + ym
    ss_res = float(((Yte - pred) ** 2).sum())
    return float(1.0 - ss_res / ss_tot)


class StructuralReparamBank(nn.Module):
    """Zero-Influence FiLM + Bilinear Read-Only Knowledge Bank (exact 0.0 b0 bias, zero gradient starvation)."""

    def __init__(self, bus_dim: int, hidden_dim: int, obs_dim: int, bank_dim: int = 32):
        super().__init__()
        self.bus_dim = bus_dim
        self.obs_dim = obs_dim
        self.prior_fc = nn.Linear(bus_dim, bank_dim)
        self.pair_p1 = nn.Linear(bus_dim, bank_dim, bias=False)
        self.pair_p2 = nn.Linear(bus_dim, bank_dim, bias=False)
        self.pair_fc = nn.Linear(bank_dim, bank_dim, bias=False)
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
        if m_bank is None:
            return z_base, torch.zeros((*z_base.shape[:-1], self.obs_dim), device=z_base.device, dtype=z_base.dtype)
        mask = (m_bank.abs().sum(dim=-1, keepdim=True) > 0.0).to(z_base.dtype)
        q = torch.tanh(self.prior_fc(m_bank) + self.pair_fc(self.pair_p1(m_bank) * self.pair_p2(m_bank))) * mask
        z_mod = z_base * (1.0 + torch.tanh(self.film_gamma(q))) + self.film_beta(q)
        return z_mod, self.comp_out(q)


class OmegaV26KRCModel(nn.Module):
    """OMEGA v2.6-KRC Unified World Model, Acyclic Functional Revision DAG, and Endogenous ELP Inquiry Engine."""

    def __init__(self, cfg: KRCConfig, root_seed: int):
        super().__init__()
        self.cfg = cfg
        self.root_seed = int(root_seed)
        D = cfg.hidden_dim
        M = cfg.base_mlp_dim
        self.u_dim = D + OBS_DIM + ACT_DIM
        torch.manual_seed(_seed_int('v26_init', cfg.arm_name, root_seed))

        # 1. Shared partially-observable belief encoder & base transition
        self.gru = nn.GRU(OBS_DIM + ACT_DIM, D, batch_first=True)
        self.base_fc1 = nn.Linear(self.u_dim, M)
        self.base_fc2 = nn.Linear(M, D)

        # 2. Competing Internal Explanation Branches H^(1), H^(2) + heteroscedastic variance + excess residual head
        self.head_h1 = nn.Sequential(nn.Linear(D, D // 2), nn.SiLU(), nn.Linear(D // 2, OBS_DIM))
        self.head_h2 = nn.Sequential(nn.Linear(D, D // 2), nn.SiLU(), nn.Linear(D // 2, OBS_DIM))
        self.head_logvar = nn.Linear(D, OBS_DIM)
        self.head_res = nn.Linear(D, 1)
        # Dedicated auxiliary base-only predictor for unbiased representation anti-offloading (zero double-counting!)
        self.head_aux_base = nn.Linear(D, OBS_DIM) if cfg.enable_revisions else None
        nn.init.constant_(self.head_logvar.bias, -1.2)
        nn.init.zeros_(self.head_res.weight)
        nn.init.zeros_(self.head_res.bias)

        # 3. Active Functional Revision slots + Immutable Certified Archive (preserves parent semantics forever!)
        self.revisions = nn.ModuleList([
            FunctionalRevision(TRACE_DIM, OBS_DIM, rank=cfg.rev_rank, ctx_hidden=cfg.ctx_hidden)
            for _ in range(cfg.max_revisions)
        ])
        self.certified_archive: Dict[Tuple[int, int], FunctionalRevision] = {}

        # 4. Zero-Influence Read-Only Knowledge Bank Structural Reparameterizer
        self.slot_feat_dim = cfg.rev_rank + OBS_DIM  # 16
        self.bus_dim = max(1, cfg.max_revisions) * self.slot_feat_dim
        self.reparam_bank = StructuralReparamBank(self.bus_dim, D, OBS_DIM, bank_dim=cfg.bank_dim) if cfg.enable_revisions else None

        # Persistent Adam for shared backbone
        self._base_opt = torch.optim.Adam(self._base_parameters(), lr=cfg.lr_base)

        # Replay & provenance state
        self.replay_buffer: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self.replay_rng = np.random.default_rng(_seed_int('v26_replay', cfg.arm_name, root_seed))
        self.next_concept_id = 1
        self.block_count = 0
        self.event_log: List[Dict[str, Any]] = []
        self.event_counts: Dict[str, int] = {}

        # Phase D Endogenous Online ELP Inquiry State (ZERO block_count schedules!)
        self.elp_ema: Dict[str, float] = {'comp': 0.10, 'falsify': 0.10, 'scope': 0.08, 'struct': 0.10}
        self.last_inquiry_signal: str = 'comp'
        self.last_val_nll: Optional[float] = None
        self.inquiry_goal_counts: Dict[str, int] = {}
        self.recent_active_actions: List[np.ndarray] = []

        # 10-axis Pareto Resource Accounting
        self.stats_train_flops: float = 0.0
        self.stats_parent_call_flops: float = 0.0
        self.stats_cand_eval_flops: float = 0.0
        self.stats_eval_flops: float = 0.0
        self.stats_env_steps_train: int = 0
        self.stats_env_steps_probe: int = 0

        self.probe_mode_active: bool = False
        self.probe_anchor_keys: List[Tuple[int, int]] = []

    def _base_parameters(self) -> List[nn.Parameter]:
        ps: List[nn.Parameter] = []
        mods = [self.gru, self.base_fc1, self.base_fc2, self.head_h1, self.head_h2, self.head_logvar, self.head_res]
        if self.head_aux_base is not None:
            mods.append(self.head_aux_base)
        for mod in mods:
            ps += list(mod.parameters())
        return ps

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

    @torch.no_grad()
    def eval_archived_dag(self, x_trace: torch.Tensor) -> Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Evaluates ALL immutable certified revisions in strict topological depth order (0 -> 1 -> 2).
        Guarantees zero cycles, bounded compute, and exact immutable parent semantics!"""
        cache: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        if not self.certified_archive:
            return cache
        by_depth = sorted(self.certified_archive.items(), key=lambda kv: kv[1].dag_depth)
        n_steps = int(x_trace.numel() // x_trace.shape[-1])
        for key, rev in by_depth:
            p_bus = self._assemble_parent_bus(x_trace, rev.parent_revs, cache)
            c_k, phi_k, F_k = rev.forward_rev(x_trace, p_bus)
            cache[key] = (c_k, phi_k, F_k)
            self.stats_parent_call_flops += 2.0 * float(sum(p.numel() for p in rev.parameters())) * float(n_steps)
        return cache

    def _assemble_parent_bus(
        self,
        x_trace: torch.Tensor,
        parent_keys: List[Tuple[int, int]],
        archive_cache: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        override_mode: str = 'Real_Parents',
        sham_seed: int = 0,
        step_offset: int = 0,
    ) -> Optional[torch.Tensor]:
        """Assembles parent feature vector p_j in R^{3*16} from ACTUAL immutable parent evaluations."""
        if not parent_keys or override_mode == 'Parents_Blocked_During_Learning':
            return None
        d_s = self.slot_feat_dim
        bus = torch.zeros((*x_trace.shape[:-1], MAX_PARENTS * d_s), device=x_trace.device, dtype=x_trace.dtype)
        T_len = x_trace.shape[1] if x_trace.ndim == 3 else 1
        table_len = max(64, int(step_offset) + int(T_len))

        for slot_i, pkey in enumerate(parent_keys[:MAX_PARENTS]):
            if pkey not in archive_cache:
                continue
            c_p, phi_p, F_p = archive_cache[pkey]
            feat = torch.cat([c_p * phi_p, c_p * F_p], dim=-1)  # (..., 16)
            if override_mode == 'Corrupted_Parents':
                # Distribution-preserving functional misalignment: preserves exact marginal norm/variance while breaking x_t -> Phi_p(x_t)!
                if feat.ndim >= 3 and feat.shape[-2] > 1:
                    feat = torch.roll(feat, shifts=7, dims=-2)
                    if feat.shape[0] > 1:
                        feat = torch.flip(feat, dims=[0])
                elif feat.shape[0] > 1:
                    feat = torch.roll(feat, shifts=max(1, feat.shape[0] // 3), dims=0)
                else:
                    feat = -feat
            elif override_mode == 'ConstNorm_Sham_Parents':
                const_rms = float(feat.norm(dim=-1).mean().item())
                gen = torch.Generator(device='cpu')
                gen.manual_seed(_seed_int('v26_par_sham', self.root_seed, sham_seed, slot_i, pkey[0], pkey[1]))
                B = x_trace.shape[0]
                raw = torch.randn((B, table_len, d_s), generator=gen, dtype=torch.float32)
                eps = (raw[:, step_offset:step_offset + T_len, :] if x_trace.ndim == 3 else raw[:, step_offset, :]).to(device=x_trace.device, dtype=x_trace.dtype)
                feat = eps / eps.norm(dim=-1, keepdim=True).clamp_min(1e-12) * const_rms
            bus[..., slot_i * d_s:(slot_i + 1) * d_s] = feat
        return bus

    def _build_probe_bank_bus(
        self,
        x_trace: torch.Tensor,
        anchor_keys: List[Tuple[int, int]],
        mediation_mode: str = 'Normal',
        sham_seed: int = 0,
        step_offset: int = 0,
    ) -> Optional[torch.Tensor]:
        if not self.cfg.enable_mediation or mediation_mode == 'Knowledge_Blocked' or len(anchor_keys) == 0:
            return None
        cache = self.eval_archived_dag(x_trace)
        d_s = self.slot_feat_dim
        bus = torch.zeros((*x_trace.shape[:-1], self.bus_dim), device=x_trace.device, dtype=x_trace.dtype)
        T_len = x_trace.shape[1] if x_trace.ndim == 3 else 1
        table_len = max(64, int(step_offset) + int(T_len))

        for slot_idx, key in enumerate(anchor_keys[:self.cfg.max_revisions]):
            if key not in cache:
                continue
            c_k, phi_k, F_k = cache[key]
            feat_k = torch.cat([c_k * phi_k, c_k * F_k], dim=-1)
            if mediation_mode == 'ConstNorm_Sham':
                const_rms = float(feat_k.norm(dim=-1).mean().item())
                gen = torch.Generator(device='cpu')
                gen.manual_seed(_seed_int('v26_bank_sham', self.root_seed, sham_seed, slot_idx))
                B = x_trace.shape[0]
                raw = torch.randn((B, table_len, d_s), generator=gen, dtype=torch.float32)
                eps = (raw[:, step_offset:step_offset + T_len, :] if x_trace.ndim == 3 else raw[:, step_offset, :]).to(device=x_trace.device, dtype=x_trace.dtype)
                feat_k = eps / eps.norm(dim=-1, keepdim=True).clamp_min(1e-12) * const_rms
            bus[..., slot_idx * d_s:(slot_idx + 1) * d_s] = feat_k
        return bus

    def forward_sequence(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        mediation_mode: str = 'Normal',
        sham_seed: int = 0,
        step_offset: int = 0,
    ) -> Dict[str, Any]:
        h_seq, u_seq, x_trace = self.encode_sequence(obs, act)
        o_in = obs[:, :-1, :]
        z_base = F.silu(self.base_fc2(F.silu(self.base_fc1(u_seq))))

        # Base-only prediction (main head + dedicated unbiased auxiliary anti-offloading head!)
        d1_b = self.head_h1(z_base)
        d2_b = self.head_h2(z_base)
        mu_base_only = o_in + 0.5 * (d1_b + d2_b)
        mu_aux_base = (o_in + self.head_aux_base(z_base)) if self.head_aux_base is not None else mu_base_only

        m_bank = None
        delta_comp = torch.zeros_like(o_in)
        z_eff = z_base
        if self.reparam_bank is not None and self.probe_mode_active:
            m_bank = self._build_probe_bank_bus(x_trace, self.probe_anchor_keys, mediation_mode=mediation_mode, sham_seed=sham_seed, step_offset=step_offset)
            z_eff, delta_comp = self.reparam_bank(z_base, m_bank)

        d1 = self.head_h1(z_eff)
        d2 = self.head_h2(z_eff)
        mu1 = o_in + d1 + delta_comp
        mu2 = o_in + d2 + delta_comp
        mu_total = o_in + 0.5 * (d1 + d2) + delta_comp
        logvar = torch.clamp(self.head_logvar(z_eff), -5.5, 2.5)
        res_pred = F.softplus(self.head_res(z_base))

        # Active revision outputs during main lifetime (NEVER force-added on novel probes!)
        rev_deltas: Dict[int, torch.Tensor] = {}
        rev_ctxs: Dict[int, torch.Tensor] = {}
        if (not self.probe_mode_active) and self.cfg.enable_revisions:
            arch_cache = self.eval_archived_dag(x_trace)
            for i, rev in enumerate(self.revisions):
                if rev.status == 'CERTIFIED':
                    key = (rev.concept_id, rev.rev_num)
                    if key in arch_cache:
                        c_k, _, F_k = arch_cache[key]
                    else:
                        with torch.no_grad():
                            p_bus = self._assemble_parent_bus(x_trace, rev.parent_revs, arch_cache)
                            c_k, _, F_k = rev.forward_rev(x_trace, p_bus)
                    contrib = c_k * F_k
                    mu_total = mu_total + contrib
                    mu1 = mu1 + contrib
                    mu2 = mu2 + contrib
                    rev_deltas[i] = contrib
                    rev_ctxs[i] = c_k
                elif rev.status == 'PROVISIONAL':
                    p_bus = self._assemble_parent_bus(x_trace, rev.parent_revs, arch_cache) if self.cfg.enable_lifetime_composition else None
                    c_k, _, F_k = rev.forward_rev(x_trace, p_bus)
                    contrib = c_k * F_k
                    mu_total = mu_total + contrib
                    mu1 = mu1 + contrib
                    mu2 = mu2 + contrib
                    rev_deltas[i] = contrib
                    rev_ctxs[i] = c_k

        return {
            'h_seq': h_seq, 'u_seq': u_seq, 'x_trace': x_trace,
            'mu': mu_total, 'mu_base_only': mu_base_only, 'mu_aux_base': mu_aux_base, 'mu1': mu1, 'mu2': mu2,
            'logvar': logvar, 'res_pred': res_pred, 'rev_deltas': rev_deltas, 'rev_ctxs': rev_ctxs, 'm_bank': m_bank,
        }

    def gaussian_nll_per_step(self, mu: torch.Tensor, logvar: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return 0.5 * (LOG_2PI + logvar + ((target - mu) ** 2) * torch.exp(-logvar)).mean(dim=-1)

    def get_resource_accounting(self) -> Dict[str, Any]:
        base_p = sum(p.numel() for p in self._base_parameters())
        per_rev_p = sum(p.numel() for p in self.revisions[0].parameters()) if len(self.revisions) > 0 else 0
        bank_p = sum(p.numel() for p in self.reparam_bank.parameters()) if self.reparam_bank is not None else 0

        n_prov = sum(1 for r in self.revisions if r.status == 'PROVISIONAL')
        n_cert = sum(1 for r in self.revisions if r.status == 'CERTIFIED')
        n_sup = sum(1 for r in self.revisions if r.status == 'SUPERSEDED_DORMANT')
        n_active = n_prov + n_cert
        active_p = base_p + n_active * per_rev_p + (bank_p if self.probe_mode_active else 0)
        max_p = base_p + self.cfg.max_revisions * per_rev_p + bank_p

        # Memory bytes estimate: active params + archived snapshots + replay tensors (float32 = 4 B)
        arch_params = sum(sum(p.numel() for p in r.parameters()) for r in self.certified_archive.values())
        replay_floats = sum(o.numel() + a.numel() for o, a in self.replay_buffer)
        mem_bytes = 4 * (base_p + max(0, len(self.revisions)) * per_rev_p + bank_p + arch_params + replay_floats)

        # Max witness drift across ALL certified archived revisions (including depth 1 & depth 2 children!)
        dev = next(self.parameters()).device
        max_w_drift = 0.0
        for key, arev in self.certified_archive.items():
            if arev.witness_x is not None:
                p_recomp = None
                if arev.parent_revs:
                    wx_d = arev.witness_x.to(dev)
                    c_tmp = self.eval_archived_dag(wx_d)
                    p_recomp = self._assemble_parent_bus(wx_d, arev.parent_revs, c_tmp)
                max_w_drift = max(max_w_drift, arev.measure_witness_drift(dev, p_recomp))

        n_depth1_plus = sum(1 for r in self.certified_archive.values() if r.dag_depth >= 1)
        n_depth2 = sum(1 for r in self.certified_archive.values() if r.dag_depth >= 2)
        novs = [r.novelty_score for r in self.certified_archive.values() if r.dag_depth >= 1]
        return {
            'base_params': int(base_p),
            'per_rev_params': int(per_rev_p),
            'bank_adapter_params': int(bank_p),
            'active_params': int(active_p),
            'max_params': int(max_p),
            'memory_bytes_est': int(mem_bytes),
            'n_active_revisions': int(n_active),
            'n_provisional': int(n_prov),
            'n_certified_active': int(n_cert),
            'n_certified_archive_total': int(len(self.certified_archive)),
            'n_superseded': int(n_sup),
            'n_func_comp_children_cert': int(n_depth1_plus),
            'n_depth2_recursive_cert': int(n_depth2),
            'mean_child_non_copy_novelty': round(float(np.mean(novs)), 4) if novs else None,
            'max_certified_witness_drift': round(max_w_drift, 10),
            'env_steps_train': int(self.stats_env_steps_train),
            'env_steps_probe': int(self.stats_env_steps_probe),
            'train_flops_est': float(self.stats_train_flops),
            'parent_call_flops_est': float(self.stats_parent_call_flops),
            'cand_eval_flops_est': float(self.stats_cand_eval_flops),
            'eval_flops_est': float(self.stats_eval_flops),
        }

    def _step_flops(self, is_backward: bool = False) -> float:
        base_p = sum(p.numel() for p in self._base_parameters())
        per_rev_p = sum(p.numel() for p in self.revisions[0].parameters()) if len(self.revisions) > 0 else 0
        bank_p = sum(p.numel() for p in self.reparam_bank.parameters()) if (self.reparam_bank is not None and self.probe_mode_active) else 0
        n_act = sum(1 for r in self.revisions if r.status in ('PROVISIONAL', 'CERTIFIED'))
        fwd = 2.0 * float(base_p + n_act * per_rev_p + bank_p)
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
        return torch.cat([self.replay_buffer[i][0] for i in idxs], dim=0).to(device), torch.cat([self.replay_buffer[i][1] for i in idxs], dim=0).to(device)

    def _select_parents_autonomously(self, x_trace: torch.Tensor, resid: torch.Tensor) -> Tuple[List[Tuple[int, int]], int]:
        """Autonomously selects up to MAX_PARENTS strictly acyclic certified parents (depth < MAX_DAG_DEPTH)
        via empirical residual-aligned Ridge R^2 (ZERO human labels!)."""
        if not self.cfg.enable_lifetime_composition or not self.certified_archive:
            return [], 0
        cache = self.eval_archived_dag(x_trace)
        scored: List[Tuple[float, Tuple[int, int], int]] = []
        for key, rev in self.certified_archive.items():
            if rev.dag_depth >= MAX_DAG_DEPTH:
                continue
            c_p, phi_p, F_p = cache[key]
            feat = torch.cat([c_p * phi_p, c_p * F_p], dim=-1)
            r2 = compute_ridge_relevance_r2(feat, resid)
            # Also evaluate localized active-support Ridge R^2 for sparse localized parents (depth-1 children)!
            act_mask = (c_p.squeeze(-1) >= 0.15)
            n_act_pts = int(act_mask.sum().item())
            act_frac = float(n_act_pts) / max(1.0, float(act_mask.numel()))
            if 0.05 <= act_frac < 0.85 and n_act_pts >= 20:
                r2_loc = compute_ridge_relevance_r2(feat[act_mask], resid[act_mask]) * math.sqrt(act_frac)
                r2 = max(r2, r2_loc)
            if r2 >= self.cfg.parent_select_r2_thresh:
                scored.append((r2, key, rev.dag_depth))
        scored.sort(key=lambda x: x[0], reverse=True)
        chosen = scored[:MAX_PARENTS]
        if not chosen:
            return [], 0
        pkeys = [x[1] for x in chosen]
        depth = 1 + max(x[2] for x in chosen)
        return pkeys, depth

    def train_lifetime_block(
        self,
        obs_train: torch.Tensor,
        act_train: torch.Tensor,
        obs_val: torch.Tensor,
        act_val: torch.Tensor,
    ) -> Dict[str, Any]:
        device = obs_train.device
        B, T, _ = act_train.shape
        self.stats_env_steps_train += int(B * T)
        self.block_count += 1

        # Mutable PROVISIONAL revisions in context (CERTIFIED is 100% IMMUTABLE!)
        mutable_rev_params: List[nn.Parameter] = []
        if self.cfg.enable_revisions:
            with torch.no_grad():
                x_tr = compute_invariant_trace(obs_train, act_train)
                for rev in self.revisions:
                    if rev.status == 'PROVISIONAL':
                        c_k = torch.sigmoid(rev.ctx_fc2(torch.tanh(rev.ctx_fc1(x_tr))))
                        if float(c_k.mean()) >= self.cfg.ctx_active_thresh:
                            mutable_rev_params += list(rev.parameters())
        rev_opt = torch.optim.Adam(mutable_rev_params, lr=self.cfg.lr_rev * 0.5) if mutable_rev_params else None

        for ep_i in range(self.cfg.train_epochs_per_block):
            self._base_opt.zero_grad()
            if rev_opt is not None:
                rev_opt.zero_grad()
            out = self.forward_sequence(obs_train, act_train)
            target = obs_train[:, 1:, :]
            nll = self.gaussian_nll_per_step(out['mu'], out['logvar'], target).mean()
            # Unbiased auxiliary-head Anti-Offloading keeps z_base sharp with ZERO additive double-counting bias!
            loss_ao = self.cfg.anti_offloading_weight * self.gaussian_nll_per_step(out['mu_aux_base'], out['logvar'].detach(), target).mean() if self.cfg.anti_offloading_weight > 0 else 0.0
            # Optional Knowledge Internalization distillation (competing B5 arm, unbiased via aux head!)
            loss_int = self.cfg.internalize_distill_weight * F.mse_loss(out['mu_aux_base'], out['mu'].detach()) if self.cfg.internalize_distill_weight > 0 else 0.0

            l1 = self.gaussian_nll_per_step(out['mu1'], out['logvar'].detach(), target)
            l2 = self.gaussian_nll_per_step(out['mu2'], out['logvar'].detach(), target)
            mask = ((torch.arange(B, device=device) + ep_i) % 2 == 0).float().view(B, 1)
            loss_comp = (mask * l1 + (1.0 - mask) * l2).mean() * 0.35

            with torch.no_grad():
                sq_err = ((target - out['mu'].detach()) ** 2).mean(dim=-1, keepdim=True)
                pvar = torch.exp(out['logvar'].detach()).mean(dim=-1, keepdim=True)
                unexp_t = F.relu(sq_err - pvar)
            loss_res = F.mse_loss(out['res_pred'], unexp_t) * 0.20
            loss = nll + loss_ao + loss_int + loss_comp + loss_res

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

        # Update Endogenous Online ELP weight from actual validation NLL reduction!
        cur_val_nll = self.evaluate_batch(obs_val, act_val)['eval_nll']
        if self.last_val_nll is not None:
            delta_lp = max(-0.25, min(0.50, self.last_val_nll - cur_val_nll))
            sig = self.last_inquiry_signal
            self.elp_ema[sig] = 0.70 * self.elp_ema[sig] + 0.30 * delta_lp
        self.last_val_nll = cur_val_nll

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
        self, slot: int, cid: int, rev_num: int, parent_revs: List[Tuple[int, int]], dag_depth: int, reason: str
    ) -> None:
        r = self.revisions[slot]
        r.reset_rev_params()
        r.status = 'SHADOW_HOLD'
        r.concept_id = cid
        r.rev_num = rev_num
        r.parent_revs = list(parent_revs)
        r.dag_depth = dag_depth
        r.branch_reason = reason
        r.born_block = self.block_count
        r.hold_age = 0
        r.active_blocks = 0
        r.pos_active_blocks = 0
        r.preserved_inactive_blocks = 0
        r.e_cert = 0.0
        r.s_harm = 0.0
        r.dormant_pos_streak = 0
        r.novelty_score = 1.0
        r.cum_utility = 0.0
        r.witness_x = None
        self._log_event('SPAWN_REVISION', slot=slot, cid=cid, rev=rev_num, depth=dag_depth, parents=parent_revs, reason=reason)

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
            x_tr = out_tr['x_trace'].detach()
            mu_tr = out_tr['mu'].detach()
            lv_tr = out_tr['logvar'].detach()
            resid_tr = target_tr - mu_tr
            sq_err_tr = (resid_tr ** 2).mean(dim=-1, keepdim=True)
            pvar_tr = torch.exp(lv_tr).mean(dim=-1, keepdim=True)
            excess_tr = F.relu(sq_err_tr - 0.85 * pvar_tr)
            arch_tr = self.eval_archived_dag(x_tr)

        # 1. Train SHADOW_HOLD candidates (calling ACTUAL immutable parents via p_bus!)
        hold_idxs = [i for i, r in enumerate(self.revisions) if r.status == 'SHADOW_HOLD']
        for i in hold_idxs:
            rev = self.revisions[i]
            rev.hold_age += 1
            p_bus_tr = self._assemble_parent_bus(x_tr, rev.parent_revs, arch_tr) if self.cfg.enable_lifetime_composition else None
            opt_h = torch.optim.Adam(rev.parameters(), lr=self.cfg.lr_rev)
            q_thr = torch.quantile(excess_tr.reshape(-1), 0.65).item()
            y_ctx = (excess_tr >= max(q_thr, 0.010)).float()
            for _ in range(5):
                opt_h.zero_grad()
                c_k, _, F_k = rev.forward_rev(x_tr, p_bus_tr)
                loss_p = self.gaussian_nll_per_step(mu_tr + c_k * F_k, lv_tr, target_tr).mean()
                loss_c = F.binary_cross_entropy(c_k.clamp(1e-5, 1.0 - 1e-5), y_ctx) * 0.25
                (loss_p + loss_c).backward()
                torch.nn.utils.clip_grad_norm_(rev.parameters(), 3.0)
                opt_h.step()
                self.stats_train_flops += 2.0 * float(sum(p.numel() for p in rev.parameters())) * 3.0 * float(B * T)

        # 2. Spawn new SHADOW_HOLD with AUTONOMOUS residual-aligned parent selection!
        if len(hold_idxs) == 0 and self.block_count >= 2:
            mean_ex = float(excess_tr.mean().item())
            rel_rat = float((sq_err_tr / pvar_tr.clamp_min(1e-5)).mean().item())
            q75 = float(torch.quantile(sq_err_tr.reshape(-1), 0.75).item())
            q25 = float(torch.quantile(sq_err_tr.reshape(-1), 0.25).item())
            if mean_ex >= self.cfg.spawn_resid_thresh and rel_rat >= self.cfg.spawn_rel_ratio_thresh and (q75 / max(1e-6, q25)) >= 1.9:
                slot = self._select_slot_for_spawn()
                if slot is not None:
                    pkeys, depth = self._select_parents_autonomously(x_tr, resid_tr)
                    cid = self.next_concept_id
                    self.next_concept_id += 1
                    reason = 'FUNC_COMPOSITIONAL_CHILD' if pkeys else 'ROOT_DISCOVERY'
                    self._spawn_revision(slot, cid, 1, pkeys, depth, reason)

        # 3. Validate all non-empty revisions on independent validation batch (obs_val, act_val)
        branched_ce: List[Tuple[int, int, List[Tuple[int, int]], int]] = []
        with torch.no_grad():
            out_val = self.forward_sequence(obs_val, act_val)
            x_val = out_val['x_trace']
            mu_val = out_val['mu']
            lv_val = out_val['logvar']
            nll_full = self.gaussian_nll_per_step(mu_val, lv_val, target_val)
            arch_val = self.eval_archived_dag(x_val)

            for i, rev in enumerate(self.revisions):
                if rev.status == 'EMPTY':
                    continue
                p_bus_v = self._assemble_parent_bus(x_val, rev.parent_revs, arch_val) if self.cfg.enable_lifetime_composition else None
                c_k, _, F_k = rev.forward_rev(x_val, p_bus_v)
                c_flat = c_k.squeeze(-1)
                ctx_cov = float(c_flat.mean().item())
                rev.last_ctx_cov = ctx_cov

                if rev.status == 'SHADOW_HOLD':
                    nll_with = self.gaussian_nll_per_step(mu_val + c_k * F_k, lv_val, target_val)
                    gain = nll_full - nll_with
                    loc_gain = float((c_flat * gain).sum().item() / max(1e-6, float(c_flat.sum().item())))
                    rev.last_local_gain = loc_gain
                    se = float(gain.std().item() / math.sqrt(max(1, gain.numel())))
                    # Non-Copy Novelty Check (Phase B5!)
                    par_outs = [arch_val[pk][0] * arch_val[pk][2] for pk in rev.parent_revs if pk in arch_val]
                    nov = compute_non_copy_novelty(par_outs, c_k * F_k)
                    rev.novelty_score = nov
                    if rev.hold_age >= self.cfg.hold_min_blocks:
                        nov_ok = (len(rev.parent_revs) == 0) or (nov >= self.cfg.non_copy_novelty_thresh)
                        if loc_gain >= self.cfg.prov_gain_thresh and loc_gain >= self.cfg.prov_se_mult * se and ctx_cov >= 0.05 and nov_ok:
                            rev.status = 'PROVISIONAL'
                            rev.e_cert = 0.0
                            rev.s_harm = 0.0
                            rev.active_blocks = 0
                            rev.pos_active_blocks = 0
                            self._log_event('PROMOTE_PROVISIONAL', slot=i, cid=rev.concept_id, rev=rev.rev_num, depth=rev.dag_depth, loc_gain=round(loc_gain, 4), novelty=round(nov, 4))
                        elif rev.hold_age >= 4:
                            rev.status = 'EMPTY'
                            self._log_event('RETIRE_SHADOW_HOLD', slot=i, cid=rev.concept_id, rev=rev.rev_num, novelty=round(nov, 4))

                elif rev.status in ('PROVISIONAL', 'CERTIFIED'):
                    if ctx_cov < self.cfg.ctx_active_thresh:
                        rev.preserved_inactive_blocks += 1
                        rev.last_local_gain = 0.0
                        continue
                    nll_wo = self.gaussian_nll_per_step(mu_val - c_k * F_k, lv_val, target_val)
                    gain = nll_wo - nll_full
                    loc_gain = float((c_flat * gain).sum().item() / max(1e-6, float(c_flat.sum().item())))
                    rev.last_local_gain = loc_gain
                    rev.active_blocks += 1
                    rev.cum_utility += loc_gain

                    rev.s_harm = max(0.0, rev.s_harm + (-loc_gain - self.cfg.harm_delta))
                    if rev.s_harm >= self.cfg.harm_cusum_thresh:
                        prev_st = rev.status
                        rev.status = 'SUPERSEDED_DORMANT'
                        rev.dormant_pos_streak = 0
                        self._log_event('DEMOTE_SUPERSEDED', slot=i, cid=rev.concept_id, rev=rev.rev_num, from_status=prev_st, loc_gain=round(loc_gain, 4))
                        if prev_st == 'CERTIFIED':
                            branched_ce.append((rev.concept_id, rev.rev_num, list(rev.parent_revs), rev.dag_depth))
                        continue

                    if rev.status == 'PROVISIONAL':
                        if loc_gain > self.cfg.cert_delta_null:
                            rev.pos_active_blocks += 1
                        bet = max(-0.45, min(0.45, 2.8 * (loc_gain - self.cfg.cert_delta_null)))
                        rev.e_cert += math.log(1.0 + bet)
                        if rev.e_cert >= self.cfg.cert_log_wealth_thresh and rev.pos_active_blocks >= self.cfg.cert_min_active_blocks:
                            rev.status = 'CERTIFIED'
                            rev.record_witness(x_val, p_bus_v)
                            # Save immutable snapshot copy into certified_archive (forever invariant for children!)
                            snap = copy.deepcopy(rev)
                            for p in snap.parameters():
                                p.requires_grad_(False)
                            self.certified_archive[(rev.concept_id, rev.rev_num)] = snap
                            self._log_event('PROMOTE_CERTIFIED_IMMUTABLE', slot=i, cid=rev.concept_id, rev=rev.rev_num, depth=rev.dag_depth, novelty=round(rev.novelty_score, 4))

                elif rev.status == 'SUPERSEDED_DORMANT':
                    if ctx_cov >= self.cfg.ctx_active_thresh:
                        nll_with = self.gaussian_nll_per_step(mu_val + c_k * F_k, lv_val, target_val)
                        gain = nll_full - nll_with
                        loc_gain = float((c_flat * gain).sum().item() / max(1e-6, float(c_flat.sum().item())))
                        if loc_gain >= self.cfg.reactivate_gain_thresh:
                            rev.dormant_pos_streak += 1
                            if rev.dormant_pos_streak >= 2:
                                rev.status = 'CERTIFIED' if (rev.concept_id, rev.rev_num) in self.certified_archive else 'PROVISIONAL'
                                rev.s_harm = 0.0
                                self._log_event('REACTIVATE_REVISION', slot=i, cid=rev.concept_id, rev=rev.rev_num)
                        else:
                            rev.dormant_pos_streak = 0

        for cid, prev_r, prev_pars, prev_d in branched_ce:
            slot = self._select_slot_for_spawn()
            if slot is not None:
                self._spawn_revision(slot, cid, prev_r + 1, prev_pars, prev_d, 'COUNTEREXAMPLE_REVISION')

        return {'n_certified_archive': len(self.certified_archive)}

    @torch.no_grad()
    def evaluate_batch(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        mediation_mode: str = 'Normal',
        sham_seed: int = 0,
        step_offset: int = 0,
        compute_knockouts: bool = False,
    ) -> Dict[str, Any]:
        out = self.forward_sequence(obs, act, mediation_mode=mediation_mode, sham_seed=sham_seed, step_offset=step_offset)
        B, T, _ = act.shape
        self.stats_eval_flops += self._step_flops(is_backward=False) * float(B * T)
        target = obs[:, 1:, :]
        nll = float(self.gaussian_nll_per_step(out['mu'], out['logvar'], target).mean().item())
        mse = float(((target - out['mu']) ** 2).mean().item())
        var_y = float(((target - target.mean(dim=(0, 1), keepdim=True)) ** 2).mean().item())
        nmse = mse / max(1e-8, var_y)
        res = {'eval_nll': round(nll, 6), 'eval_mse': round(mse, 6), 'eval_nmse': round(nmse, 6), 'eval_r2': round(1.0 - nmse, 6)}
        if compute_knockouts:
            if out['rev_deltas']:
                sum_d = sum(out['rev_deltas'].values())
                nll_wo = float(self.gaussian_nll_per_step(out['mu'] - sum_d, out['logvar'], target).mean().item())
                res['joint_knockout_nats'] = round(nll_wo - nll, 6)
            else:
                res['joint_knockout_nats'] = 0.0
            res['backbone_only_nll'] = round(float(self.gaussian_nll_per_step(out['mu_base_only'], out['logvar'], target).mean().item()), 6)
        return res

    @torch.no_grad()
    def select_endogenous_inquiry_action(
        self,
        h_t: torch.Tensor,
        o_t: torch.Tensor,
        ema5: torch.Tensor,
        ema85: torch.Tensor,
        a_prev: torch.Tensor,
        cand_rng: np.random.Generator,
        policy: str = 'KRC_Endogenous_Inquiry',
        n_candidates: int = 12,
    ) -> Tuple[np.ndarray, str]:
        """Phase D: Fully Endogenous Disagreement + Online ELP Utility Action Selector (ZERO block_count schedules!)."""
        device = h_t.device
        cands_np = cand_rng.uniform(-1.35, 1.35, size=(n_candidates, ACT_DIM)).astype(np.float32)
        cands = torch.tensor(cands_np, dtype=torch.float32, device=device)

        h_rep = h_t.expand(n_candidates, -1)
        o_rep = o_t.expand(n_candidates, -1)
        u_cand = torch.cat([h_rep, o_rep, cands], dim=-1)
        x_cand = torch.cat([o_rep, ema5.expand(n_candidates, -1), ema85.expand(n_candidates, -1), cands, a_prev.expand(n_candidates, -1)], dim=-1)

        z_b = F.silu(self.base_fc2(F.silu(self.base_fc1(u_cand))))
        d1 = self.head_h1(z_b)
        d2 = self.head_h2(z_b)
        s_comp = ((d1 - d2) ** 2).mean(dim=-1)
        aleatoric = torch.exp(torch.clamp(self.head_logvar(z_b), -5.5, 2.5)).mean(dim=-1)
        unexp = F.softplus(self.head_res(z_b)).squeeze(-1)

        # Evaluate revisions on candidate pool
        arch_c = self.eval_archived_dag(x_cand)
        cert_covs, cert_bounds, prov_fals = [], [], []
        for rev in self.revisions:
            if rev.status == 'CERTIFIED' and (rev.concept_id, rev.rev_num) in arch_c:
                c_k, _, F_k = arch_c[(rev.concept_id, rev.rev_num)]
                cf = c_k.squeeze(-1)
                cert_covs.append(cf)
                cert_bounds.append(4.0 * cf * (1.0 - cf) * F_k.norm(dim=-1))
            elif rev.status == 'PROVISIONAL':
                p_b = self._assemble_parent_bus(x_cand, rev.parent_revs, arch_c) if self.cfg.enable_lifetime_composition else None
                c_k, _, _ = rev.forward_rev(x_cand, p_b)
                prov_fals.append(c_k.squeeze(-1) * (unexp + s_comp))

        max_cert_cov = torch.stack(cert_covs, dim=0).max(dim=0).values if cert_covs else torch.zeros_like(s_comp)
        s_falsify = torch.stack(prov_fals, dim=0).max(dim=0).values if prov_fals else torch.zeros_like(s_comp)
        s_scope = torch.stack(cert_bounds, dim=0).max(dim=0).values if cert_bounds else torch.zeros_like(s_comp)
        s_struct = (1.0 - max_cert_cov) * unexp

        # Diversity repulsion against recent 16 actions
        if self.recent_active_actions:
            rec = np.stack(self.recent_active_actions[-16:], axis=0)
            dists = np.linalg.norm(cands_np[:, None, :] - rec[None, :, :], axis=-1).min(axis=-1)
            div_bonus = torch.tensor(dists, dtype=torch.float32, device=device)
        else:
            div_bonus = torch.zeros_like(s_comp)

        chosen_goal = 'NONE'
        if policy in ('SKD_Active_UncertOnly', 'Active_Monolithic', 'KRC_NoGoal_Ablation'):
            score = s_comp + 0.6 * unexp - 1.15 * aleatoric
            chosen_goal = 'UNCERTAINTY_ONLY'
        elif policy == 'KRC_NoCompetingHead_Ablation':
            # Ablates competing explanation disagreement H1 vs H2!
            score = unexp + 0.5 * s_scope - 1.20 * aleatoric + 0.18 * div_bonus
            chosen_goal = 'NO_COMPETING_HEAD'
        elif policy == 'RKI_Schedule_Active':
            # v2.5 fixed block_count schedule baseline for direct comparison!
            if self.block_count % 3 == 1 and prov_fals:
                score = 1.2 * s_falsify - 1.25 * aleatoric + 0.18 * div_bonus
                chosen_goal = 'SCHED_FALSIFY'
            elif self.block_count % 2 == 0:
                score = 1.5 * s_comp + 0.4 * unexp - 1.25 * aleatoric + 0.18 * div_bonus
                chosen_goal = 'SCHED_DISAMBIG'
            else:
                score = 0.8 * s_comp + 1.0 * unexp - 1.25 * aleatoric + 0.18 * div_bonus
                chosen_goal = 'SCHED_STRUCT'
        else:
            # KRC_Endogenous_Inquiry: ZERO block_count schedules!
            # Scale-Invariant Candidate Contrast + Online Empirical Learning Progress (ELP) Utility!
            def _z_cand(v: torch.Tensor) -> Tuple[torch.Tensor, float]:
                std = float(v.std().item())
                if std < 1e-6:
                    return torch.zeros_like(v), 0.0
                mean = float(v.mean().item())
                z = (v - mean) / (std + 1e-8)
                rel_contrast = float((v.max().item() - mean) / (abs(mean) + std + 1e-5))
                return z, max(0.0, rel_contrast)

            sig_tensors = {'comp': s_comp, 'falsify': s_falsify, 'scope': s_scope, 'struct': s_struct}
            z_map: Dict[str, torch.Tensor] = {}
            net_vals: Dict[str, float] = {}
            for k, tens in sig_tensors.items():
                zk, ck = _z_cand(tens)
                z_map[k] = zk
                w_k = max(0.15, min(2.50, 0.55 + 2.5 * self.elp_ema[k]))
                net_vals[k] = w_k * ck
            dom = max(net_vals.items(), key=lambda kv: kv[1])[0]
            chosen_goal = f'ENDO_{dom.upper()}'
            self.last_inquiry_signal = dom
            z_alea, _ = _z_cand(aleatoric)
            z_div, _ = _z_cand(div_bonus)
            score = (
                1.35 * z_map[dom]
                + 0.55 * z_map['comp']
                + 0.25 * z_map['struct']
                - 1.35 * z_alea
                + 0.20 * z_div
            )

        self.inquiry_goal_counts[chosen_goal] = self.inquiry_goal_counts.get(chosen_goal, 0) + 1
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
        return chosen, chosen_goal


def collect_policy_episodes_v26(
    model: OmegaV26KRCModel,
    family: str,
    root_seed: int,
    stream_id: int,
    block_idx: int,
    n_episodes: int = 4,
    steps: int = 32,
    policy: str = 'KRC_Endogenous_Inquiry',
    device: str = 'cpu',
) -> Dict[str, Any]:
    if policy == 'Passive':
        return collect_batch_episodes(family, root_seed, stream_id, block_idx, n_episodes=n_episodes, steps=steps, action_override_mode='passive', device=device)
    if policy == 'Random_BudgetMatched':
        return collect_batch_episodes(family, root_seed, stream_id, block_idx, n_episodes=n_episodes, steps=steps, action_override_mode='random_budget', device=device)

    obs_eps, act_eps = [], []
    decoy_hits, probe_hits = 0, 0
    goal_seen = 'NONE'
    total_steps = n_episodes * steps

    for ep in range(n_episodes):
        world = KRCWorld(family, root_seed, stream_id=stream_id)
        o_np = world.reset(block_idx=block_idx, episode_idx=ep)
        cand_rng = np.random.default_rng(_seed_int('v26_cand', family, root_seed, stream_id, block_idx, ep))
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
                a_np, goal_seen = model.select_endogenous_inquiry_action(h_out.squeeze(1), o_t, e5, e85, a_prev, cand_rng, policy=policy)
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
        'dominant_goal': goal_seen,
    }
