"""OMEGA v2.4-SKD Core Engine (H-OMEGA-SKD-001: Self-organizing Knowledge Differentiation).

Implements:
- Shared partially-observable belief encoder (GRU) + base transition MLP + dual epistemic head
  + heteroscedastic variance head + unexplained-residual predictor + anchor replay.
- Autonomous reversible functional subspace units (EMPTY -> SHADOW_HOLD -> PROVISIONAL <-> CERTIFIED <-> DORMANT)
  with self-learned context scope gates c_k(u_t) (zero regime IDs / zero human concepts).
- Phase A2: Context-localized counterfactual validation, out-of-context silent preservation,
  and localized counterexample CUSUM demotion + reactivation.
- Phase A3: Strictly isolated Prior-to-New-Learning Compositional Mediation Bus (linear + pairwise bilinear)
  with exact zero-parent no-op, exact b0 inference preservation, and step-indexed nonlinear-info-destroyed Sham.
- Phase A4: Purely intrinsic knowledge-driven active inquiry scorer I_SKD(h_t, a) with anti-noisy-TV variance penalty.
- Exact resource accounting: max_params, active_params, cumulative train_flops_est, eval_flops_est, env_steps.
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

from envs_v24_skd import ACT_DIM, OBS_DIM, LatentMechanismWorld, collect_batch_episodes

ENGINE_ID = 'omega_v24_skd_v1'
LOG_2PI = math.log(2.0 * math.pi)


def _seed_int(*parts: Any) -> int:
    h = hashlib.sha256('|'.join(str(p) for p in parts).encode('utf-8')).digest()
    return int.from_bytes(h[:4], 'little')


@dataclasses.dataclass
class SKDConfig:
    arm_name: str
    hidden_dim: int = 52
    base_mlp_dim: int = 52
    max_units: int = 6
    unit_rank: int = 12
    ctx_hidden: int = 16
    adapter_dim: int = 32
    mode: str = 'skd_subspace'  # 'monolithic', 'additive_legacy', 'skd_subspace'
    enable_units: bool = True
    enable_mediation: bool = True
    context_localized_eval: bool = True
    bilinear_composition: bool = True
    replay_capacity: int = 48
    replay_weight: float = 0.50
    lr_base: float = 4.5e-3
    lr_unit: float = 7.0e-3
    lr_adapter: float = 6.5e-3
    train_epochs_per_block: int = 6
    probe_epochs_per_block: int = 6
    spawn_resid_thresh: float = 0.004  # minimum raw excess mse floor
    spawn_rel_ratio_thresh: float = 1.05  # dimensionless sq_err / pred_var trigger (scale-free!)
    hold_min_blocks: int = 2
    prov_gain_thresh: float = 0.020
    prov_se_mult: float = 2.0
    ctx_active_thresh: float = 0.10
    cert_delta_null: float = 0.015
    cert_log_wealth_thresh: float = 2.996  # log(1/0.05)
    cert_min_active_blocks: int = 2
    harm_delta: float = 0.015
    harm_cusum_thresh: float = 0.14
    reactivate_gain_thresh: float = 0.04


def make_arm_config(arm_name: str) -> SKDConfig:
    if arm_name == 'Monolithic_MaxMatched':
        # Matched to SKD_Unified upper-bound max_params (~34k params)
        return SKDConfig(
            arm_name=arm_name, hidden_dim=84, base_mlp_dim=96,
            max_units=0, mode='monolithic', enable_units=False, enable_mediation=False,
        )
    elif arm_name == 'Monolithic_ActiveMatched':
        # Matched to SKD_Unified realized active params (~32-34k params with 2-3 active units + adapter)
        return SKDConfig(
            arm_name=arm_name, hidden_dim=74, base_mlp_dim=84,
            max_units=0, mode='monolithic', enable_units=False, enable_mediation=False,
        )
    elif arm_name == 'Legacy_RPC_Additive':
        return SKDConfig(
            arm_name=arm_name, hidden_dim=52, base_mlp_dim=52,
            max_units=6, unit_rank=12, mode='additive_legacy',
            enable_units=True, enable_mediation=True,
            context_localized_eval=False, bilinear_composition=False,
        )
    elif arm_name == 'SKD_Unified':
        return SKDConfig(
            arm_name=arm_name, hidden_dim=52, base_mlp_dim=52,
            max_units=6, unit_rank=12, mode='skd_subspace',
            enable_units=True, enable_mediation=True,
            context_localized_eval=True, bilinear_composition=True,
        )
    elif arm_name == 'SKD_NoMediation':
        return SKDConfig(
            arm_name=arm_name, hidden_dim=52, base_mlp_dim=52,
            max_units=6, unit_rank=12, mode='skd_subspace',
            enable_units=True, enable_mediation=False,
            context_localized_eval=True, bilinear_composition=True,
        )
    raise ValueError(f'Unknown arm_name: {arm_name}')


class KnowledgeSubspaceUnit(nn.Module):
    """Single reversible functional subspace unit with self-learned context scope gate."""

    def __init__(self, u_dim: int, hidden_dim: int, obs_dim: int, rank: int = 12, ctx_hidden: int = 16, mode: str = 'skd_subspace'):
        super().__init__()
        self.u_dim = u_dim
        self.hidden_dim = hidden_dim
        self.obs_dim = obs_dim
        self.rank = rank
        self.mode = mode

        # Context scope gate c_k(u_t) in (0, 1)
        self.ctx_fc1 = nn.Linear(u_dim, ctx_hidden)
        self.ctx_fc2 = nn.Linear(ctx_hidden, 1)

        # Low-rank functional subspace transform
        self.U = nn.Linear(u_dim, rank)
        self.W_out = nn.Linear(rank, obs_dim)
        # In skd_subspace mode, unit also produces a shared-latent modulation vector Phi_lat in R^D
        if mode == 'skd_subspace':
            self.V_lat = nn.Linear(rank, hidden_dim)
        else:
            self.V_lat = None

        self.reset_unit_params()

        # Lifecycle metadata (non-parameter state)
        self.status: str = 'EMPTY'  # EMPTY, SHADOW_HOLD, PROVISIONAL, CERTIFIED, DORMANT
        self.unit_id: int = -1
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

    def reset_unit_params(self) -> None:
        nn.init.xavier_uniform_(self.ctx_fc1.weight, gain=0.8)
        nn.init.zeros_(self.ctx_fc1.bias)
        nn.init.xavier_uniform_(self.ctx_fc2.weight, gain=0.5)
        nn.init.constant_(self.ctx_fc2.bias, -0.5)
        nn.init.xavier_uniform_(self.U.weight, gain=0.8)
        nn.init.zeros_(self.U.bias)
        nn.init.zeros_(self.W_out.weight)
        nn.init.zeros_(self.W_out.bias)
        if self.V_lat is not None:
            nn.init.xavier_uniform_(self.V_lat.weight, gain=0.4)
            nn.init.zeros_(self.V_lat.bias)

    def forward_unit(self, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Returns (c_k, phi_k, delta_mu_k, phi_lat_k)."""
        c_logit = self.ctx_fc2(torch.tanh(self.ctx_fc1(u)))
        c_k = torch.sigmoid(c_logit)  # (..., 1)
        phi_k = torch.tanh(self.U(u))  # (..., r)
        delta_mu = self.W_out(phi_k)  # (..., obs_dim)
        phi_lat = self.V_lat(phi_k) if self.V_lat is not None else None
        return c_k, phi_k, delta_mu, phi_lat


class CompositionalMediationAdapter(nn.Module):
    """Isolated novel-task adaptation pathway with strict separation of self vs prior knowledge bus.

    Guarantees:
    - Zero initialization of output projections -> exact 0.0 perturbation at b=0!
    - Under Knowledge_Blocked: m_prior=0 and prior-bus params receive 0 gradient.
    - When probe_anchor_ids is empty (0 parents): m_prior==0 -> Normal == Blocked == Sham (0.0 exact!).
    """

    def __init__(self, u_dim: int, bus_dim: int, obs_dim: int, adapter_dim: int = 32, bilinear: bool = True):
        super().__init__()
        self.u_dim = u_dim
        self.bus_dim = bus_dim
        self.obs_dim = obs_dim
        self.adapter_dim = adapter_dim
        self.bilinear = bilinear

        # Self pathway (always available)
        self.self_fc = nn.Linear(u_dim, adapter_dim)
        self.self_out = nn.Linear(adapter_dim, obs_dim)

        # Prior knowledge mediation pathway (linear + optional pairwise bilinear composition)
        self.prior_fc = nn.Linear(bus_dim, adapter_dim)
        if bilinear:
            self.pair_p1 = nn.Linear(bus_dim, adapter_dim, bias=False)
            self.pair_p2 = nn.Linear(bus_dim, adapter_dim, bias=False)
            self.pair_fc = nn.Linear(adapter_dim, adapter_dim, bias=False)
        else:
            self.pair_p1 = None
            self.pair_p2 = None
            self.pair_fc = None
        self.prior_out = nn.Linear(adapter_dim, obs_dim, bias=False)
        self.gamma = nn.Parameter(torch.tensor(0.35))

        self.reset_adapter()

    def reset_adapter(self) -> None:
        nn.init.xavier_uniform_(self.self_fc.weight, gain=0.8)
        nn.init.zeros_(self.self_fc.bias)
        nn.init.zeros_(self.self_out.weight)
        nn.init.zeros_(self.self_out.bias)

        nn.init.xavier_uniform_(self.prior_fc.weight, gain=0.8)
        nn.init.zeros_(self.prior_fc.bias)
        if self.bilinear and self.pair_p1 is not None:
            nn.init.xavier_uniform_(self.pair_p1.weight, gain=0.7)
            nn.init.xavier_uniform_(self.pair_p2.weight, gain=0.7)
            nn.init.xavier_uniform_(self.pair_fc.weight, gain=0.7)
        nn.init.zeros_(self.prior_out.weight)
        with torch.no_grad():
            self.gamma.fill_(0.35)

    def prior_parameters(self) -> List[nn.Parameter]:
        ps = list(self.prior_fc.parameters()) + list(self.prior_out.parameters()) + [self.gamma]
        if self.bilinear and self.pair_p1 is not None:
            ps += list(self.pair_p1.parameters()) + list(self.pair_p2.parameters()) + list(self.pair_fc.parameters())
        return ps

    def self_parameters(self) -> List[nn.Parameter]:
        return list(self.self_fc.parameters()) + list(self.self_out.parameters())

    def forward(self, u: torch.Tensor, m_prior: Optional[torch.Tensor]) -> torch.Tensor:
        q_self = torch.tanh(self.self_fc(u))
        out = self.self_out(q_self)
        if m_prior is not None:
            h_p = self.prior_fc(m_prior)
            if self.bilinear and self.pair_p1 is not None:
                pair_inter = self.pair_p1(m_prior) * self.pair_p2(m_prior)
                h_p = h_p + self.pair_fc(pair_inter)
            q_prior = torch.tanh(h_p)
            # Zero-gate when m_prior is identically zero so zero-parent Normal == Blocked EXACTLY!
            active_mask = (m_prior.abs().sum(dim=-1, keepdim=True) > 0.0).to(u.dtype)
            gated_prior = q_prior * (1.0 + self.gamma * q_self) * active_mask
            out = out + self.prior_out(gated_prior)
        return out


class OmegaV24SKDModel(nn.Module):
    """Unified OMEGA v2.4-SKD World Model & Baselines."""

    def __init__(self, cfg: SKDConfig, root_seed: int):
        super().__init__()
        self.cfg = cfg
        self.root_seed = int(root_seed)
        D = cfg.hidden_dim
        M = cfg.base_mlp_dim
        self.u_dim = D + OBS_DIM + ACT_DIM

        torch.manual_seed(_seed_int('model_init', cfg.arm_name, root_seed))

        # 1. Partially observable belief encoder (GRU over [o_t, a_{t-1}])
        self.gru = nn.GRU(OBS_DIM + ACT_DIM, D, batch_first=True)

        # 2. Shared base latent transition network
        self.base_fc1 = nn.Linear(self.u_dim, M)
        self.base_fc2 = nn.Linear(M, D)

        # Dual epistemic ensemble heads + heteroscedastic logvar + unexplained residual predictor
        self.head_mu1 = nn.Linear(D, OBS_DIM)
        self.head_mu2 = nn.Linear(D, OBS_DIM)
        self.head_logvar = nn.Linear(D, OBS_DIM)
        self.head_res = nn.Linear(D, 1)

        # Shared latent readout for SKD-Subspace units (units modulate shared latent z!)
        if cfg.mode == 'skd_subspace':
            self.lat_readout = nn.Linear(D, OBS_DIM)
            nn.init.xavier_uniform_(self.lat_readout.weight, gain=0.5)
            nn.init.zeros_(self.lat_readout.bias)
        else:
            self.lat_readout = None

        nn.init.constant_(self.head_logvar.bias, -1.2)
        nn.init.zeros_(self.head_res.weight)
        nn.init.zeros_(self.head_res.bias)

        # 3. Knowledge Subspace Units
        self.units = nn.ModuleList([
            KnowledgeSubspaceUnit(
                self.u_dim, D, OBS_DIM, rank=cfg.unit_rank, ctx_hidden=cfg.ctx_hidden, mode=cfg.mode
            )
            for _ in range(cfg.max_units)
        ])

        # 4. Compositional Mediation Adapter (used during novel probe / compositional adaptation)
        self.bus_dim = max(1, cfg.max_units) * cfg.unit_rank
        if cfg.enable_units:
            self.comp_adapter = CompositionalMediationAdapter(
                self.u_dim, self.bus_dim, OBS_DIM, adapter_dim=cfg.adapter_dim, bilinear=cfg.bilinear_composition
            )
        else:
            self.comp_adapter = None

        # Runtime accounting & replay state
        self.replay_buffer: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self.replay_rng = np.random.default_rng(_seed_int('replay', cfg.arm_name, root_seed))
        self.next_unit_id = 1
        self.block_count = 0
        self.event_log: List[Dict[str, Any]] = []
        self.event_counts: Dict[str, int] = {}
        self.stats_train_flops: float = 0.0
        self.stats_eval_flops: float = 0.0
        self.stats_env_steps_train: int = 0
        self.stats_env_steps_probe: int = 0

        # Active probe adapter state
        self.adapter_enabled: bool = False
        self.probe_anchor_slots: List[int] = []

    def _log_event(self, action: str, **kwargs: Any) -> None:
        self.event_counts[action] = self.event_counts.get(action, 0) + 1
        self.event_log.append({'block': self.block_count, 'action': action, **kwargs})

    def encode_sequence(self, obs: torch.Tensor, act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """obs: (B, T+1, 4), act: (B, T, 3) -> returns (h_seq: (B, T, D), u_seq: (B, T, u_dim))."""
        B, T, _ = act.shape
        o_in = obs[:, :-1, :]  # (B, T, 4)
        a_prev = torch.cat([torch.zeros((B, 1, ACT_DIM), device=obs.device, dtype=obs.dtype), act[:, :-1, :]], dim=1)
        gru_in = torch.cat([o_in, a_prev], dim=-1)
        h_seq, _ = self.gru(gru_in)
        u_seq = torch.cat([h_seq, o_in, act], dim=-1)
        return h_seq, u_seq

    def base_forward(self, o_in: torch.Tensor, u: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = F.silu(self.base_fc1(u))
        z = F.silu(self.base_fc2(z))
        d1 = self.head_mu1(z)
        d2 = self.head_mu2(z)
        mu_base = o_in + 0.5 * (d1 + d2)
        epistemic_var = ((d1 - d2) ** 2).mean(dim=-1, keepdim=True)
        logvar = torch.clamp(self.head_logvar(z), -5.5, 2.5)
        res_pred = F.softplus(self.head_res(z))
        return {
            'z_base': z,
            'mu_base': mu_base,
            'mu1': o_in + d1,
            'mu2': o_in + d2,
            'epistemic_var': epistemic_var,
            'logvar': logvar,
            'res_pred': res_pred,
        }

    def unit_contribution(self, unit: KnowledgeSubspaceUnit, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (c_k, phi_k, delta_mu_k_total) for a single unit."""
        c_k, phi_k, delta_out, phi_lat = unit.forward_unit(u)
        if self.cfg.mode == 'skd_subspace' and phi_lat is not None and self.lat_readout is not None:
            # Shared-latent modulation contribution inside latent space
            delta_mu = delta_out + self.lat_readout(torch.tanh(phi_lat))
        else:
            delta_mu = delta_out
        return c_k, phi_k, delta_mu

    def _build_prior_bus(
        self,
        u: torch.Tensor,
        anchor_slots: List[int],
        mediation_mode: str = 'Normal',
        sham_seed: int = 0,
        step_offset: int = 0,
    ) -> Optional[torch.Tensor]:
        """Constructs the strictly isolated prior-to-new-learning mediation bus m_prior.

        Guarantees:
        - If anchor_slots is empty -> returns exact zeros (or None for Blocked), making Normal == Blocked == Sham (0.0).
        - If mediation_mode == 'Knowledge_Blocked' -> returns None.
        - If mediation_mode == 'Nonlinear_Sham' -> per-slot step-indexed isotropic Gaussian vector
          independent of (h_t, o_t, a_t) with EXACT L2 norm match ||m_sham_k||_2 == ||m_real_k||_2!
        """
        if not self.cfg.enable_mediation or mediation_mode == 'Knowledge_Blocked' or len(anchor_slots) == 0:
            return None

        r = self.cfg.unit_rank
        bus = torch.zeros((*u.shape[:-1], self.bus_dim), device=u.device, dtype=u.dtype)
        # Pre-generate fixed-size step-indexed table for Nonlinear_Sham to guarantee exact T=1 vs T=T parity
        T_len = u.shape[1] if u.ndim == 3 else 1
        table_len = max(64, int(step_offset) + int(T_len))

        for slot_idx in anchor_slots:
            unit = self.units[slot_idx]
            with torch.no_grad():
                c_k, phi_k, _ = self.unit_contribution(unit, u)
                m_k = c_k * phi_k  # (..., r), detached from parent weights!
            if mediation_mode == 'Nonlinear_Sham':
                # Generate deterministic isotropic Gaussian independent of u!
                # Shape (B, T, r) or (B, r)
                gen = torch.Generator(device='cpu')
                gen.manual_seed(_seed_int('nonlinear_sham', self.root_seed, sham_seed, slot_idx))
                B = u.shape[0]
                if u.ndim == 3:
                    raw_tbl = torch.randn((B, table_len, r), generator=gen, dtype=torch.float32)
                    eps = raw_tbl[:, step_offset:step_offset + T_len, :].to(device=u.device, dtype=u.dtype)
                else:
                    raw_tbl = torch.randn((B, table_len, r), generator=gen, dtype=torch.float32)
                    eps = raw_tbl[:, step_offset, :].to(device=u.device, dtype=u.dtype)
                real_norm = m_k.norm(dim=-1, keepdim=True)
                eps_norm = eps.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                m_k = eps * (real_norm / eps_norm)
            bus[..., slot_idx * r:(slot_idx + 1) * r] = m_k
        return bus

    def forward_sequence(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        mediation_mode: str = 'Normal',
        sham_seed: int = 0,
        step_offset: int = 0,
        exclude_unit_idx: Optional[int] = None,
        freeze_parents_in_infer: bool = False,
    ) -> Dict[str, Any]:
        h_seq, u_seq = self.encode_sequence(obs, act)
        o_in = obs[:, :-1, :]
        base = self.base_forward(o_in, u_seq)
        mu_total = base['mu_base']

        unit_deltas: Dict[int, torch.Tensor] = {}
        unit_ctxs: Dict[int, torch.Tensor] = {}
        active_indices = [
            i for i, un in enumerate(self.units)
            if un.status in ('PROVISIONAL', 'CERTIFIED') and i != exclude_unit_idx
        ]
        for i in active_indices:
            un = self.units[i]
            if freeze_parents_in_infer:
                with torch.no_grad():
                    c_k, _, d_k = self.unit_contribution(un, u_seq.detach())
            else:
                c_k, _, d_k = self.unit_contribution(un, u_seq)
            contrib = c_k * d_k
            mu_total = mu_total + contrib
            unit_deltas[i] = contrib
            unit_ctxs[i] = c_k

        # Novel-task Compositional Mediation Adapter (if enabled)
        adapter_delta = None
        m_prior = None
        if self.adapter_enabled and self.comp_adapter is not None:
            m_prior = self._build_prior_bus(
                u_seq,
                self.probe_anchor_slots,
                mediation_mode=mediation_mode,
                sham_seed=sham_seed,
                step_offset=step_offset,
            )
            adapter_delta = self.comp_adapter(u_seq, m_prior)
            mu_total = mu_total + adapter_delta

        return {
            'h_seq': h_seq,
            'u_seq': u_seq,
            'mu': mu_total,
            'mu_base': base['mu_base'],
            'mu1': base['mu1'],
            'mu2': base['mu2'],
            'logvar': base['logvar'],
            'epistemic_var': base['epistemic_var'],
            'res_pred': base['res_pred'],
            'unit_deltas': unit_deltas,
            'unit_ctxs': unit_ctxs,
            'adapter_delta': adapter_delta,
            'm_prior': m_prior,
        }

    def gaussian_nll_per_step(self, mu: torch.Tensor, logvar: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Returns mean-over-dims Gaussian NLL per (B, T) step (in nats)."""
        inv_var = torch.exp(-logvar)
        nll = 0.5 * (LOG_2PI + logvar + ((target - mu) ** 2) * inv_var)
        return nll.mean(dim=-1)  # (B, T)

    def _estimate_step_flops(self, is_backward: bool = False) -> float:
        """Analytical FLOPs estimate per single sequence step (1 MAC = 2 FLOPs; backward ~ 2x forward)."""
        # Active forward parameters * 2 FLOPs/param (exact for linear/GRU layers)
        acc = self.get_resource_accounting()
        fwd_flops = 2.0 * float(acc['active_params'])
        return fwd_flops * (3.0 if is_backward else 1.0)

    def get_resource_accounting(self) -> Dict[str, Any]:
        """Distinguishes max_params, realized active_params, train_flops_est, eval_flops_est, env_steps."""
        base_params = (
            sum(p.numel() for p in self.gru.parameters())
            + sum(p.numel() for p in self.base_fc1.parameters())
            + sum(p.numel() for p in self.base_fc2.parameters())
            + sum(p.numel() for p in self.head_mu1.parameters())
            + sum(p.numel() for p in self.head_mu2.parameters())
            + sum(p.numel() for p in self.head_logvar.parameters())
            + sum(p.numel() for p in self.head_res.parameters())
            + (sum(p.numel() for p in self.lat_readout.parameters()) if self.lat_readout is not None else 0)
        )
        per_unit_params = sum(p.numel() for p in self.units[0].parameters()) if len(self.units) > 0 else 0
        adapter_params = sum(p.numel() for p in self.comp_adapter.parameters()) if self.comp_adapter is not None else 0

        n_active = sum(1 for u in self.units if u.status in ('PROVISIONAL', 'CERTIFIED'))
        n_hold = sum(1 for u in self.units if u.status == 'SHADOW_HOLD')
        n_dormant = sum(1 for u in self.units if u.status == 'DORMANT')
        n_cert = sum(1 for u in self.units if u.status == 'CERTIFIED')
        n_prov = sum(1 for u in self.units if u.status == 'PROVISIONAL')

        active_params = base_params + n_active * per_unit_params + (adapter_params if self.adapter_enabled else 0)
        max_params = base_params + self.cfg.max_units * per_unit_params + adapter_params
        return {
            'base_params': int(base_params),
            'per_unit_params': int(per_unit_params),
            'adapter_params': int(adapter_params),
            'active_params': int(active_params),
            'max_params': int(max_params),
            'n_active_units': int(n_active),
            'n_provisional': int(n_prov),
            'n_certified': int(n_cert),
            'n_shadow_hold': int(n_hold),
            'n_dormant': int(n_dormant),
            'train_flops_est': float(self.stats_train_flops),
            'eval_flops_est': float(self.stats_eval_flops),
            'env_steps_train': int(self.stats_env_steps_train),
            'env_steps_probe': int(self.stats_env_steps_probe),
        }

    def add_to_replay(self, obs: torch.Tensor, act: torch.Tensor) -> None:
        """Reservoir-style anchor replay preserving early and recent episodes."""
        B = obs.shape[0]
        cap = self.cfg.replay_capacity
        for b in range(B):
            item = (obs[b:b + 1].detach().cpu(), act[b:b + 1].detach().cpu())
            if len(self.replay_buffer) < cap:
                self.replay_buffer.append(item)
            else:
                # Keep 50% older anchors, replace in second half randomly
                idx = int(self.replay_rng.integers(cap // 4, cap))
                self.replay_buffer[idx] = item

    def _sample_replay(self, n: int, device: torch.device) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if len(self.replay_buffer) == 0:
            return None
        k = min(n, len(self.replay_buffer))
        idxs = self.replay_rng.choice(len(self.replay_buffer), size=k, replace=False)
        o = torch.cat([self.replay_buffer[i][0] for i in idxs], dim=0).to(device)
        a = torch.cat([self.replay_buffer[i][1] for i in idxs], dim=0).to(device)
        return o, a

    def _base_and_active_params(self, freeze_base: bool = False, freeze_units: bool = False) -> List[nn.Parameter]:
        ps: List[nn.Parameter] = []
        if not freeze_base:
            for mod in [self.gru, self.base_fc1, self.base_fc2, self.head_mu1, self.head_mu2, self.head_logvar, self.head_res]:
                ps += list(mod.parameters())
            if self.lat_readout is not None:
                ps += list(self.lat_readout.parameters())
        if not freeze_units:
            for un in self.units:
                if un.status in ('PROVISIONAL', 'CERTIFIED'):
                    ps += list(un.parameters())
        return ps

    def train_on_block(
        self,
        obs_train: torch.Tensor,
        act_train: torch.Tensor,
        obs_val: torch.Tensor,
        act_val: torch.Tensor,
        is_probe: bool = False,
        mediation_mode: str = 'Normal',
        sham_seed: int = 0,
        step_offset: int = 0,
    ) -> Dict[str, Any]:
        """Runs one learning block: train step + shadow hold update + context-localized validation/lifecycle."""
        device = obs_train.device
        B, T, _ = act_train.shape
        if is_probe:
            self.stats_env_steps_probe += int(B * T)
        else:
            self.stats_env_steps_train += int(B * T)

        epochs = self.cfg.probe_epochs_per_block if is_probe else self.cfg.train_epochs_per_block

        if is_probe:
            # PROBE MODE: Freeze parent anchor units completely (preserve existing inference!)
            # Train base + CompositionalMediationAdapter (with exact Blocked/Sham isolation)
            params: List[nn.Parameter] = []
            for mod in [self.gru, self.base_fc1, self.base_fc2, self.head_mu1, self.head_mu2, self.head_logvar, self.head_res]:
                params += list(mod.parameters())
            if self.adapter_enabled and self.comp_adapter is not None:
                params += self.comp_adapter.self_parameters()
                if mediation_mode != 'Knowledge_Blocked' and self.cfg.enable_mediation:
                    params += self.comp_adapter.prior_parameters()
            opt = torch.optim.Adam(params, lr=self.cfg.lr_adapter if self.adapter_enabled else self.cfg.lr_base)

            for ep_i in range(epochs):
                opt.zero_grad()
                out = self.forward_sequence(
                    obs_train, act_train,
                    mediation_mode=mediation_mode,
                    sham_seed=sham_seed,
                    step_offset=step_offset,
                    freeze_parents_in_infer=True,
                )
                target = obs_train[:, 1:, :]
                nll = self.gaussian_nll_per_step(out['mu'], out['logvar'], target).mean()
                # Train dual heads slightly diversely via sub-batch mask for epistemic variance
                m1 = self.gaussian_nll_per_step(out['mu1'], out['logvar'].detach(), target)
                m2 = self.gaussian_nll_per_step(out['mu2'], out['logvar'].detach(), target)
                mask = ((torch.arange(B, device=device) + ep_i) % 2 == 0).float().view(B, 1)
                loss_ens = (mask * m1 + (1.0 - mask) * m2).mean() * 0.25
                loss = nll + loss_ens
                # Anchor replay
                rep = self._sample_replay(max(2, B // 2), device)
                if rep is not None:
                    ro, ra = rep
                    rout = self.forward_sequence(
                        ro, ra, mediation_mode=mediation_mode, sham_seed=sham_seed,
                        step_offset=step_offset, freeze_parents_in_infer=True,
                    )
                    loss = loss + self.cfg.replay_weight * self.gaussian_nll_per_step(rout['mu'], rout['logvar'], ro[:, 1:, :]).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 3.0)
                opt.step()
                self.stats_train_flops += self._estimate_step_flops(is_backward=True) * float(B * T)
            return {'mode': mediation_mode, 'probe_step_trained': True}

        # MAIN LIFETIME BLOCK
        self.block_count += 1
        # Step 1: Decide which active units are IN CONTEXT on this block so out-of-context units stay frozen!
        in_ctx_units: List[int] = []
        if self.cfg.enable_units:
            with torch.no_grad():
                _, u_tr = self.encode_sequence(obs_train, act_train)
                for i, un in enumerate(self.units):
                    if un.status in ('PROVISIONAL', 'CERTIFIED'):
                        c_k, _, _ = self.unit_contribution(un, u_tr)
                        if (not self.cfg.context_localized_eval) or float(c_k.mean()) >= self.cfg.ctx_active_thresh:
                            in_ctx_units.append(i)

        # Optimize base + in-context active units
        opt_params: List[nn.Parameter] = []
        for mod in [self.gru, self.base_fc1, self.base_fc2, self.head_mu1, self.head_mu2, self.head_logvar, self.head_res]:
            opt_params += list(mod.parameters())
        if self.lat_readout is not None:
            opt_params += list(self.lat_readout.parameters())
        for i in in_ctx_units:
            opt_params += list(self.units[i].parameters())

        opt = torch.optim.Adam(opt_params, lr=self.cfg.lr_base)
        for ep_i in range(epochs):
            opt.zero_grad()
            out = self.forward_sequence(obs_train, act_train)
            target = obs_train[:, 1:, :]
            nll = self.gaussian_nll_per_step(out['mu'], out['logvar'], target).mean()
            # Dual epistemic ensemble diversity loss
            m1 = self.gaussian_nll_per_step(out['mu1'], out['logvar'].detach(), target)
            m2 = self.gaussian_nll_per_step(out['mu2'], out['logvar'].detach(), target)
            mask = ((torch.arange(B, device=device) + ep_i) % 2 == 0).float().view(B, 1)
            loss_ens = (mask * m1 + (1.0 - mask) * m2).mean() * 0.25
            # Train unexplained residual predictor: target = relu(sq_err - mean_pred_var)
            with torch.no_grad():
                sq_err = ((target - out['mu'].detach()) ** 2).mean(dim=-1, keepdim=True)
                pred_var = torch.exp(out['logvar'].detach()).mean(dim=-1, keepdim=True)
                unexp_target = F.relu(sq_err - pred_var)
            loss_res = F.mse_loss(out['res_pred'], unexp_target) * 0.20
            loss = nll + loss_ens + loss_res

            # Anchor replay (identical strength across Monolithic, Legacy RPC, and SKD!)
            rep = self._sample_replay(max(2, B // 2), device)
            if rep is not None:
                ro, ra = rep
                rout = self.forward_sequence(ro, ra)
                loss_rep = self.gaussian_nll_per_step(rout['mu'], rout['logvar'], ro[:, 1:, :]).mean()
                loss = loss + self.cfg.replay_weight * loss_rep

            loss.backward()
            torch.nn.utils.clip_grad_norm_(opt_params, 3.0)
            opt.step()
            self.stats_train_flops += self._estimate_step_flops(is_backward=True) * float(B * T)

        # Add current block to replay AFTER training step
        self.add_to_replay(obs_train, act_train)

        # Step 2: Shadow HOLD training + Context-localized validation & lifecycle (only if units enabled)
        lifecycle_info: Dict[str, Any] = {}
        if self.cfg.enable_units:
            lifecycle_info = self._update_units_lifecycle(obs_train, act_train, obs_val, act_val)
        return lifecycle_info

    def _update_units_lifecycle(
        self,
        obs_train: torch.Tensor,
        act_train: torch.Tensor,
        obs_val: torch.Tensor,
        act_val: torch.Tensor,
    ) -> Dict[str, Any]:
        """Shadow HOLD training, spawning on structured residuals, context-localized validation/demotion."""
        B, T, _ = act_train.shape
        target_tr = obs_train[:, 1:, :]
        target_val = obs_val[:, 1:, :]

        # Compute current frozen inference residuals on train & val
        with torch.no_grad():
            out_tr = self.forward_sequence(obs_train, act_train)
            u_tr_det = out_tr['u_seq'].detach()
            mu_tr_det = out_tr['mu'].detach()
            lv_tr_det = out_tr['logvar'].detach()
            sq_err_tr = ((target_tr - mu_tr_det) ** 2).mean(dim=-1, keepdim=True)  # (B, T, 1)
            pred_var_tr = torch.exp(lv_tr_det).mean(dim=-1, keepdim=True)
            excess_tr = F.relu(sq_err_tr - 0.85 * pred_var_tr)

        # 2a. Train existing SHADOW_HOLD units completely off main inference (w_infer = 0.0!)
        hold_indices = [i for i, u in enumerate(self.units) if u.status == 'SHADOW_HOLD']
        for i in hold_indices:
            un = self.units[i]
            un.hold_age += 1
            opt_h = torch.optim.Adam(un.parameters(), lr=self.cfg.lr_unit)
            # Self-learned context target: samples where excess residual is in top 35% of block!
            q_thr = torch.quantile(excess_tr.reshape(-1), 0.65).item()
            y_ctx = (excess_tr >= max(q_thr, 0.015)).float()
            for _ in range(5):
                opt_h.zero_grad()
                c_k, _, d_k = self.unit_contribution(un, u_tr_det)
                mu_shadow = mu_tr_det + c_k * d_k
                loss_pred = self.gaussian_nll_per_step(mu_shadow, lv_tr_det, target_tr).mean()
                loss_ctx = F.binary_cross_entropy(c_k.clamp(1e-5, 1.0 - 1e-5), y_ctx) * 0.25
                (loss_pred + loss_ctx).backward()
                torch.nn.utils.clip_grad_norm_(un.parameters(), 3.0)
                opt_h.step()
                self.stats_train_flops += 2.0 * float(sum(p.numel() for p in un.parameters())) * 3.0 * float(B * T)

        # 2b. Spawn a new SHADOW_HOLD if scale-free structured unexplained residual exists and no HOLD is active
        if len(hold_indices) == 0 and self.block_count >= 2:
            mean_excess = float(excess_tr.mean().item())
            rel_ratio = float((sq_err_tr / pred_var_tr.clamp_min(1e-5)).mean().item())
            # Scale-free trigger: mean squared error exceeds predicted variance (rel_ratio) and non-trivial floor
            # Also requires a residual predictability check (variance across contexts) via top-vs-bottom quartile gap
            q75 = float(torch.quantile(sq_err_tr.reshape(-1), 0.75).item())
            q25 = float(torch.quantile(sq_err_tr.reshape(-1), 0.25).item())
            hetero_ratio = q75 / max(1e-6, q25)
            if mean_excess >= self.cfg.spawn_resid_thresh and rel_ratio >= self.cfg.spawn_rel_ratio_thresh and hetero_ratio >= 2.0:
                slot_idx = self._select_slot_for_spawn()
                if slot_idx is not None:
                    un = self.units[slot_idx]
                    un.reset_unit_params()
                    un.status = 'SHADOW_HOLD'
                    un.unit_id = self.next_unit_id
                    self.next_unit_id += 1
                    un.born_block = self.block_count
                    un.hold_age = 0
                    un.active_blocks = 0
                    un.pos_active_blocks = 0
                    un.preserved_inactive_blocks = 0
                    un.e_cert = 0.0
                    un.s_harm = 0.0
                    un.dormant_pos_streak = 0
                    un.cum_utility = 0.0
                    self._log_event('SPAWN_SHADOW_HOLD', slot=slot_idx, unit_id=un.unit_id, mean_excess=round(mean_excess, 5), rel_ratio=round(rel_ratio, 3))

        # 2c. Evaluate ALL non-empty units on INDEPENDENT validation batch (obs_val, act_val)
        with torch.no_grad():
            out_val = self.forward_sequence(obs_val, act_val)
            u_val = out_val['u_seq']
            mu_val = out_val['mu']
            lv_val = out_val['logvar']
            nll_full = self.gaussian_nll_per_step(mu_val, lv_val, target_val)  # (Bv, Tv)

            for i, un in enumerate(self.units):
                if un.status == 'EMPTY':
                    continue
                c_k, _, d_k = self.unit_contribution(un, u_val)
                c_flat = c_k.squeeze(-1)  # (Bv, Tv)
                ctx_cov = float(c_flat.mean().item())
                un.last_ctx_cov = ctx_cov

                if un.status == 'SHADOW_HOLD':
                    # Counterfactual gain of turning SHADOW_HOLD ON vs current model
                    nll_with = self.gaussian_nll_per_step(mu_val + c_k * d_k, lv_val, target_val)
                    gain_step = nll_full - nll_with  # positive = unit improves prediction!
                    w_sum = float(c_flat.sum().item())
                    if self.cfg.context_localized_eval:
                        loc_gain = float((c_flat * gain_step).sum().item() / max(1e-6, w_sum))
                    else:
                        loc_gain = float(gain_step.mean().item())
                    un.last_local_gain = loc_gain
                    # Compute SE across validation steps
                    se = float(gain_step.std().item() / math.sqrt(max(1, gain_step.numel())))
                    if un.hold_age >= self.cfg.hold_min_blocks:
                        if loc_gain >= self.cfg.prov_gain_thresh and loc_gain >= self.cfg.prov_se_mult * se and ctx_cov >= 0.05:
                            un.status = 'PROVISIONAL'
                            un.e_cert = 0.0  # strict post-provisional sample split!
                            un.s_harm = 0.0
                            un.active_blocks = 0
                            un.pos_active_blocks = 0
                            self._log_event('PROMOTE_PROVISIONAL', slot=i, unit_id=un.unit_id, loc_gain=round(loc_gain, 4), ctx_cov=round(ctx_cov, 4))
                        elif un.hold_age >= 4:
                            un.status = 'EMPTY'
                            self._log_event('RETIRE_SHADOW_HOLD', slot=i, unit_id=un.unit_id, loc_gain=round(loc_gain, 4))

                elif un.status in ('PROVISIONAL', 'CERTIFIED'):
                    # Counterfactual gain of keeping unit ON vs turning unit OFF
                    nll_without = self.gaussian_nll_per_step(mu_val - c_k * d_k, lv_val, target_val)
                    gain_step = nll_without - nll_full  # positive = unit helps!
                    w_sum = float(c_flat.sum().item())

                    # Phase A2: Context-localized preservation vs global misattribution
                    if self.cfg.context_localized_eval and ctx_cov < self.cfg.ctx_active_thresh:
                        # OUT OF CONTEXT -> SILENTLY PRESERVE! Zero demotion, zero e-process penalty!
                        un.preserved_inactive_blocks += 1
                        un.last_local_gain = 0.0
                        continue

                    if self.cfg.context_localized_eval:
                        loc_gain = float((c_flat * gain_step).sum().item() / max(1e-6, w_sum))
                    else:
                        loc_gain = float(gain_step.mean().item())
                    un.last_local_gain = loc_gain
                    un.active_blocks += 1
                    un.cum_utility += loc_gain

                    # Local counterexample CUSUM (only fires IN CONTEXT when unit hurts!)
                    un.s_harm = max(0.0, un.s_harm + (-loc_gain - self.cfg.harm_delta))
                    if un.s_harm >= self.cfg.harm_cusum_thresh:
                        prev_st = un.status
                        un.status = 'DORMANT'
                        un.dormant_pos_streak = 0
                        self._log_event('DEMOTE_DORMANT', slot=i, unit_id=un.unit_id, from_status=prev_st, loc_gain=round(loc_gain, 4), s_harm=round(un.s_harm, 4))
                        continue

                    # Post-provisional sample-split undiscounted predictable linear betting e-process
                    if un.status == 'PROVISIONAL':
                        if loc_gain > self.cfg.cert_delta_null:
                            un.pos_active_blocks += 1
                        bet_arg = max(-0.45, min(0.45, 2.5 * (loc_gain - self.cfg.cert_delta_null)))
                        un.e_cert += math.log(1.0 + bet_arg)
                        if un.e_cert >= self.cfg.cert_log_wealth_thresh and un.pos_active_blocks >= self.cfg.cert_min_active_blocks:
                            un.status = 'CERTIFIED'
                            self._log_event('PROMOTE_CERTIFIED', slot=i, unit_id=un.unit_id, e_cert=round(un.e_cert, 3))

                elif un.status == 'DORMANT':
                    # Passively check if unit's context & validity re-emerged
                    if ctx_cov >= self.cfg.ctx_active_thresh:
                        nll_with = self.gaussian_nll_per_step(mu_val + c_k * d_k, lv_val, target_val)
                        gain_step = nll_full - nll_with
                        w_sum = float(c_flat.sum().item())
                        loc_gain = float((c_flat * gain_step).sum().item() / max(1e-6, w_sum)) if self.cfg.context_localized_eval else float(gain_step.mean().item())
                        un.last_local_gain = loc_gain
                        if loc_gain >= self.cfg.reactivate_gain_thresh:
                            un.dormant_pos_streak += 1
                            if un.dormant_pos_streak >= 2:
                                un.status = 'PROVISIONAL'
                                un.s_harm = 0.0
                                un.e_cert = 0.0
                                self._log_event('REACTIVATE_UNIT', slot=i, unit_id=un.unit_id, loc_gain=round(loc_gain, 4))
                        else:
                            un.dormant_pos_streak = 0

        return {
            'unit_statuses': [u.status for u in self.units],
            'unit_ctx_covs': [round(u.last_ctx_cov, 4) for u in self.units],
            'unit_local_gains': [round(u.last_local_gain, 4) for u in self.units],
        }

    def _select_slot_for_spawn(self) -> Optional[int]:
        for i, u in enumerate(self.units):
            if u.status == 'EMPTY':
                return i
        # If memory budget full, replace lowest-utility DORMANT slot
        dorm = [(u.cum_utility, i) for i, u in enumerate(self.units) if u.status == 'DORMANT']
        if dorm:
            dorm.sort()
            return dorm[0][1]
        return None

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
        out = self.forward_sequence(
            obs, act, mediation_mode=mediation_mode, sham_seed=sham_seed, step_offset=step_offset
        )
        B, T, _ = act.shape
        self.stats_eval_flops += self._estimate_step_flops(is_backward=False) * float(B * T)

        target = obs[:, 1:, :]
        nll = float(self.gaussian_nll_per_step(out['mu'], out['logvar'], target).mean().item())
        mse = float(((target - out['mu']) ** 2).mean().item())
        var_y = float(((target - target.mean(dim=(0, 1), keepdim=True)) ** 2).mean().item())
        nmse = mse / max(1e-8, var_y)
        r2 = 1.0 - nmse

        res: Dict[str, Any] = {
            'eval_nll': round(nll, 6),
            'eval_mse': round(mse, 6),
            'eval_nmse': round(nmse, 6),
            'eval_r2': round(r2, 6),
        }

        if compute_knockouts and self.cfg.enable_units:
            active_idxs = [i for i, u in enumerate(self.units) if u.status in ('PROVISIONAL', 'CERTIFIED')]
            indiv_kos: Dict[int, float] = {}
            local_kos: Dict[int, float] = {}
            nll_full_step = self.gaussian_nll_per_step(out['mu'], out['logvar'], target)
            for i in active_idxs:
                d_i = out['unit_deltas'][i]
                c_i = out['unit_ctxs'][i].squeeze(-1)
                nll_wo = self.gaussian_nll_per_step(out['mu'] - d_i, out['logvar'], target)
                gain = nll_wo - nll_full_step
                indiv_kos[i] = round(float(gain.mean().item()), 6)
                w_sum = float(c_i.sum().item())
                local_kos[i] = round(float((c_i * gain).sum().item() / max(1e-6, w_sum)), 6) if w_sum > 1e-4 else 0.0
            # Joint knockout
            if active_idxs:
                sum_d = sum(out['unit_deltas'][i] for i in active_idxs)
                nll_joint_wo = float(self.gaussian_nll_per_step(out['mu'] - sum_d, out['logvar'], target).mean().item())
                joint_ko = round(nll_joint_wo - nll, 6)
            else:
                joint_ko = 0.0
            res['joint_knockout_nats'] = joint_ko
            res['indiv_knockout_nats'] = indiv_kos
            res['local_knockout_nats'] = local_kos
        return res

    @torch.no_grad()
    def select_active_inquiry_action(
        self,
        h_t: torch.Tensor,
        o_t: torch.Tensor,
        cand_rng: np.random.Generator,
        n_candidates: int = 12,
        eta_res: float = 0.65,
        eta_noise: float = 1.15,
    ) -> np.ndarray:
        """Phase A4: Purely intrinsic knowledge-driven action selection (NO reward, NO oracle!).

        Evaluates M candidate actions using:
        I_SKD(h_t, a) = epistemic_var + competing_unit_disagreement + eta_res * unexp_res - eta_noise * aleatoric_var.
        """
        device = h_t.device
        # Sample candidate actions uniformly in [-1.35, 1.35]^3 (same budget as Random_BudgetMatched!)
        cands_np = cand_rng.uniform(-1.35, 1.35, size=(n_candidates, ACT_DIM)).astype(np.float32)
        cands = torch.tensor(cands_np, dtype=torch.float32, device=device)  # (M, 3)

        h_rep = h_t.expand(n_candidates, -1)  # (M, D)
        o_rep = o_t.expand(n_candidates, -1)  # (M, 4)
        u_cand = torch.cat([h_rep, o_rep, cands], dim=-1)  # (M, u_dim)

        base = self.base_forward(o_rep, u_cand)
        epistemic = base['epistemic_var'].squeeze(-1)  # (M,)
        aleatoric = torch.exp(base['logvar']).mean(dim=-1)  # (M,)
        unexp = base['res_pred'].squeeze(-1)  # (M,)

        # Competing unit disagreement across active & shadow-hold units
        unit_preds = []
        for un in self.units:
            if un.status in ('PROVISIONAL', 'CERTIFIED', 'SHADOW_HOLD'):
                c_k, _, d_k = self.unit_contribution(un, u_cand)
                unit_preds.append(c_k * d_k)
        if len(unit_preds) >= 2:
            stacked = torch.stack(unit_preds, dim=0)  # (K, M, 4)
            unit_disagree = stacked.var(dim=0).mean(dim=-1)  # (M,)
        elif len(unit_preds) == 1:
            unit_disagree = (unit_preds[0] ** 2).mean(dim=-1) * 0.25
        else:
            unit_disagree = torch.zeros_like(epistemic)

        score = epistemic + 0.8 * unit_disagree + eta_res * unexp - eta_noise * aleatoric
        # Seeded Boltzmann softmax sampling over normalized scores prevents greedy corner collapse
        # while maintaining strong anti-noisy-TV rejection!
        s_np = score.detach().cpu().numpy().astype(np.float64)
        s_std = float(np.std(s_np)) + 1e-8
        logits = (s_np - float(np.max(s_np))) / (0.35 * s_std)
        probs = np.exp(np.clip(logits, -20.0, 0.0))
        probs = probs / float(np.sum(probs))
        best_idx = int(cand_rng.choice(n_candidates, p=probs))
        self.stats_eval_flops += self._estimate_step_flops(is_backward=False) * float(n_candidates)
        return cands_np[best_idx]


def collect_active_or_policy_episodes(
    model: OmegaV24SKDModel,
    family: str,
    root_seed: int,
    stream_id: int,
    block_idx: int,
    n_episodes: int = 4,
    steps: int = 32,
    policy: str = 'Active_SKD_Inquiry',
    device: str = 'cpu',
) -> Dict[str, Any]:
    """Collects episodes under Passive_Exogenous, Random_BudgetMatched, or Active_SKD_Inquiry."""
    if policy == 'Passive_Exogenous':
        return collect_batch_episodes(family, root_seed, stream_id, block_idx, n_episodes=n_episodes, steps=steps, action_override_mode='passive', device=device)
    if policy == 'Random_BudgetMatched':
        return collect_batch_episodes(family, root_seed, stream_id, block_idx, n_episodes=n_episodes, steps=steps, action_override_mode='random_budget', device=device)
    if policy != 'Active_SKD_Inquiry':
        raise ValueError(f'Unknown policy: {policy}')

    obs_eps, act_eps = [], []
    decoy_hits = 0
    probe_hits = 0
    total_steps = n_episodes * steps

    for ep in range(n_episodes):
        world = LatentMechanismWorld(family, root_seed, stream_id=stream_id)
        o_np = world.reset(block_idx=block_idx, episode_idx=ep)
        cand_rng = np.random.default_rng(_seed_int('active_cand', family, root_seed, stream_id, block_idx, ep))

        h = torch.zeros((1, 1, model.cfg.hidden_dim), dtype=torch.float32, device=device)
        a_prev = torch.zeros((1, 1, ACT_DIM), dtype=torch.float32, device=device)

        o_list = [o_np]
        a_list = []
        for t in range(steps):
            o_t = torch.tensor(o_np, dtype=torch.float32, device=device).view(1, 1, OBS_DIM)
            with torch.no_grad():
                gru_in = torch.cat([o_t, a_prev], dim=-1)
                h_out, h = model.gru(gru_in, h)
                a_np = model.select_active_inquiry_action(h_out.squeeze(1), o_t.squeeze(1), cand_rng)
            o_next, info = world.step(a_np)
            o_list.append(o_next)
            a_list.append(a_np)
            a_prev = torch.tensor(a_np, dtype=torch.float32, device=device).view(1, 1, ACT_DIM)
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
    }
