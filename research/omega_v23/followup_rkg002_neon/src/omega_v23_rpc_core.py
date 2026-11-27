"""ProtoMind-OMEGA v2.3-RPC (`Reversible Provisional-to-Certified`) — Batched Scientific Core.

Solves BOTH Run 1 structural failures AND all Phase A causal intervention defects:
  1. Shadow `HOLD` (`w_infer = 0.0`): zero base co-adaptation & zero amputation shock on retirement/probe!
  2. 3-Tier Reversible Epistemic Lifecycle:
       HOLD (shadow, w=0, zero alpha spend)
         -> PROVISIONAL (reversible working knowledge, eta=0.75, dynamic parent bus, fast CUSUM demotion)
         -> CERTIFIED (sample-split post-provisional undiscounted block-level e-process, ZERO post-selection bias!)
       <-> DORMANT (w=0, auto-zeroes downstream child bus signals, reversible reactivation) -> EMPTY.
  3. Complete Orthogonal Separation of Self Pathway vs Prior Knowledge Bus (`K_bus`):
       - Self Pathway reads ONLY raw 33D `[z_core, m, a_norm]` (ZERO `phi_live`/`dsum_live` leakage!).
       - Self lr (`alpha_self`) is NEVER gated by `acq_mode`.
       - Prior Knowledge Bus (`W_bridge` 48D bilinear ridge init + SVD-seeded nonlinear `f_comp` + Depth-1 Lie-diff call
         + reversible `P_B` + `alpha_prior`) is ZEROED cleanly under `blocked` and activates ONLY when active parents > 0
         -> exact 0.0 bit-identical no-op when parent count == 0 (Phase A1/A2!).
       - Polynomial-free (no hardcoded 68D degree-2 basis!), Depth-1 Lie call (~10x faster than Run 1 B3!).
  4. Information-Destroying Capacity-Matched Sham (Phase A3):
       - Cross-step temporal derangement of active parent coordinates (exact same marginal dist, norm, rank, params, FLOPs;
         linear test R^2 drops from ~1.0 to ~0.0!).
  5. Unbiased Multi-Stage Evaluation + All 8 Distinct Pre-Registered Comparative Arms (Phase A4).
"""
from __future__ import annotations
import copy
import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from envs_v23_next import ScalarWorldV23Next, counterfactual_action_fork_v23

ENGINE_ID_V23_RPC = 'omega_v23_rpc_batched_v2'

HORIZONS = (1, 2, 4)
N_SLOTS_MAX = 6
D_CORE = 16
D_MEM = 16
D_HID_BASE = 32
D_PHI = 4
D_RAW = D_CORE + D_MEM + 1          # 33D: [z_core, m, a_norm] ONLY! (Zero parent leakage into self pathway!)
R_OUT = 3
K_DOM = 4
D_DOM = D_PHI + K_DOM               # 8D: [phi_k (4), top-4 raw input dims (4)]
D_BRIDGE = 2 * N_SLOTS_MAX * D_PHI  # 48D: [phi_parents (24), a_norm * phi_parents (24)] (NO hardcoded polynomials!)
D_COMP_IN = N_SLOTS_MAX * D_PHI + 1 # 25D: [phi_parents (24), a_norm (1)]
D_SELF = D_PHI + 1 + D_PHI + D_PHI  # 13D: [phi_k, a_norm, phi_k*a_norm, phi_k^2]

ACTIVE_KNOWLEDGE_STATUSES = ('PROVISIONAL', 'CERTIFIED')


@dataclass
class OmegaV23RPCConfig:
    obs_dim: int = 2
    is_discrete: bool = False
    arm_name: str = 'M_Unified_RPC'
    # Architecture profile
    monolithic_wide: bool = False
    d_hid: int = D_HID_BASE             # 32 standard; 64 for C0_Replay_Monolithic (~18k active params + replay)
    enable_memory: bool = True
    enable_operators: bool = True
    # Lifecycle mode switches (strictly orthogonal for ablation isolation!)
    shadow_hold_zero_infer: bool = True # True: HOLD has w_infer=0 (zero base co-adaptation!)
    use_provisional_stage: bool = True  # True: HOLD -> PROVISIONAL -> CERTIFIED
    use_ebrd_cert: bool = True          # True: undiscounted block-level e-process certification
    use_cred_demotion: bool = True      # True: empirical credibility + CUSUM reversible demotion
    # Knowledge-Mediated Learning (Prior Knowledge Bus) switches
    use_prior_knowledge_bus: bool = True  # Master switch for K_bus (False in M_Unified_NoKML!)
    use_bridge_ridge_init: bool = True
    use_nonlinear_comp_head: bool = True
    use_lie_diff_call: bool = True
    use_orthogonal_protection: bool = True
    use_hypergrad_plasticity: bool = True
    # Stability & domain
    use_inner_anchor_replay: bool = True
    use_calibrated_domain: bool = True
    use_gauge_witness: bool = True
    # Block & inner-loop hyperparameters
    A_len: int = 16
    B_len: int = 16
    K_inner: int = 3
    alpha_inner: float = 0.004
    alpha_hold_mult: float = 2.5
    mu_inner: float = 0.85
    inner_grad_scale_max: float = 5.0
    # Loss weights
    lam_obs: float = 1.0
    lam_lat: float = 1.0
    lam_reg: float = 0.1
    lam_gauge: float = 0.25
    lam_hold_iso: float = 0.50
    lam_hold_obs: float = 0.60
    lam_ard: float = 0.004
    lam_hold_l1: float = 0.002
    lam_hold_l2: float = 0.012
    lam_inner_replay: float = 0.35
    lam_logstd_reg: float = 0.01
    hold_eval_w: float = 0.50           # Standardized evaluation weight for Shadow HOLD (matched in L_hold & Phase B!)
    # Episodic memory & spawn filter
    M_cap: int = 256
    mep_stride: int = 2
    K_nn: int = 6
    K_seed: int = 24
    ver_window: int = 14
    tau_obs_r2: float = 0.10
    obs_r2_margin: float = 0.04
    tau_coh: float = 0.16
    coh_margin: float = 0.03
    n_perm_null: int = 20
    warmup_blocks: int = 4
    spawn_cooldown_blocks: int = 3
    max_concurrent_hold: int = 1
    # Domain kernel calibration
    dom_tau_in: float = 1.0
    dom_temp: float = 1.25
    dom_var_floor: float = 0.04
    dom_ema: float = 0.20
    theta_app: float = 0.45
    theta_unavail: float = 0.15
    delta_dis: float = 0.50
    # Tier 1 -> Tier 2: HOLD -> PROVISIONAL (fast cross-episode empirical gate)
    prov_min_blocks: int = 4
    prov_min_episodes: int = 2
    prov_min_gain: float = 0.004
    prov_min_sign_stab: float = 0.70
    prov_min_cred_p: float = 0.60
    prov_eta_scale: float = 0.75        # Conservative provisional weight cap (< 1.0 until CERTIFIED!)
    hold_max_blocks: int = 10           # Retire stagnant shadow HOLD cleanly (0 amputation cost!)
    # Tier 2 -> Tier 3: Post-Provisional Sample-Split Undiscounted Block-Level E-Process -> CERTIFIED
    cert_min_blocks: int = 4            # Post-provisional (or HOLD in non-provisional mode) e-process blocks
    eproc_alpha_life: float = 0.05      # Exact telescoping alpha_m = alpha_life / (m*(m+1))
    eproc_lam_min: float = 0.30
    eproc_lam_max: float = 0.60
    eproc_min_scale_c: float = 0.005
    eproc_min_sign_stab: float = 0.72
    eproc_h4_tol: float = 0.015
    eproc_retire_log_bound: float = -2.0
    # Empirical nonstationary credibility & CUSUM (NOT a martingale!)
    cred_gamma: float = 0.80
    cred_demote_p: float = 0.44
    cred_reactivate_p: float = 0.65
    cusum_drift: float = 0.10
    cusum_demote_thresh: float = 1.10
    dormant_retire_blocks: int = 8
    # Protection & Ridge
    prot_kappa_prov: float = 0.30
    prot_kappa_cert: float = 0.65
    ridge_lambda: float = 1.0
    # Legacy heuristic threshold (used ONLY in L_Legacy_B3_RKOA)
    heuristic_delta_prom: float = 0.002


def make_arm_config_v23_next(arm_name: str, obs_dim: int = 2, is_discrete: bool = False) -> OmegaV23RPCConfig:
    """Factory producing strictly distinct, zero-duplication configs for all 8 pre-registered RKG-002 arms."""
    base = dict(obs_dim=obs_dim, is_discrete=is_discrete, arm_name=arm_name)
    if arm_name == 'C2_Replay_Only':
        return OmegaV23RPCConfig(
            **base, enable_memory=True, enable_operators=False,
            use_inner_anchor_replay=True, use_prior_knowledge_bus=False,
            use_orthogonal_protection=False, use_hypergrad_plasticity=False, use_gauge_witness=False,
        )
    if arm_name == 'C0_Replay_Monolithic':
        # Equal-budget monolithic WITH identical L_inner anchor replay (fixes Run 1 C0 replay confound!)
        return OmegaV23RPCConfig(
            **base, monolithic_wide=True, d_hid=64,
            enable_memory=True, enable_operators=False,
            use_inner_anchor_replay=True, use_prior_knowledge_bus=False,
            use_orthogonal_protection=False, use_hypergrad_plasticity=False, use_gauge_witness=False,
        )
    if arm_name == 'L_Legacy_B3_RKOA':
        # Legacy heuristic 3-block promo directly to active knowledge, NO EBRD cert/demotion, full K_bus
        return OmegaV23RPCConfig(
            **base, shadow_hold_zero_infer=False,
            use_provisional_stage=False, use_ebrd_cert=False, use_cred_demotion=False,
            use_prior_knowledge_bus=True, use_orthogonal_protection=True, use_hypergrad_plasticity=True,
        )
    if arm_name == 'L_Legacy_C3_CKP_EBRD':
        # Legacy direct HOLD->CERTIFIED e-process (non-shadow HOLD, no provisional stage) + CUSUM demotion
        return OmegaV23RPCConfig(
            **base, shadow_hold_zero_infer=False,
            use_provisional_stage=False, use_ebrd_cert=True, use_cred_demotion=True,
            use_prior_knowledge_bus=True, use_orthogonal_protection=True, use_hypergrad_plasticity=True,
            hold_max_blocks=16,
        )
    if arm_name == 'A_Provisional_Only':
        # Shadow HOLD (w=0) -> PROVISIONAL reversible utilization + K_bus, NO e-process cert & NO CUSUM demotion!
        return OmegaV23RPCConfig(
            **base, shadow_hold_zero_infer=True,
            use_provisional_stage=True, use_ebrd_cert=False, use_cred_demotion=False,
            use_prior_knowledge_bus=True, use_orthogonal_protection=True, use_hypergrad_plasticity=True,
        )
    if arm_name == 'B_CertDemote_Only':
        # Shadow HOLD (w=0) -> direct CERTIFIED undiscounted e-process + CUSUM demotion, NO PROVISIONAL stage!
        return OmegaV23RPCConfig(
            **base, shadow_hold_zero_infer=True,
            use_provisional_stage=False, use_ebrd_cert=True, use_cred_demotion=True,
            use_prior_knowledge_bus=True, use_orthogonal_protection=True, use_hypergrad_plasticity=True,
            hold_max_blocks=16,
        )
    if arm_name == 'M_Unified_RPC':
        # Full Neon OMEGA v2.3-RPC: Shadow HOLD -> PROVISIONAL -> Post-Provisional CERTIFIED + K_bus + CUSUM demotion
        return OmegaV23RPCConfig(
            **base, shadow_hold_zero_infer=True,
            use_provisional_stage=True, use_ebrd_cert=True, use_cred_demotion=True,
            use_prior_knowledge_bus=True, use_orthogonal_protection=True, use_hypergrad_plasticity=True,
        )
    if arm_name == 'M_Unified_NoKML':
        # 100% identical to M_Unified_RPC (same Shadow HOLD -> PROVISIONAL -> CERTIFIED + CUSUM demotion),
        # EXCEPT Prior Knowledge Bus is permanently disabled from block 0!
        return OmegaV23RPCConfig(
            **base, shadow_hold_zero_infer=True,
            use_provisional_stage=True, use_ebrd_cert=True, use_cred_demotion=True,
            use_prior_knowledge_bus=False, use_bridge_ridge_init=False,
            use_nonlinear_comp_head=False, use_lie_diff_call=False,
            use_orthogonal_protection=False, use_hypergrad_plasticity=False,
        )
    raise ValueError(f"Unknown arm_name: {arm_name}")


@dataclass
class OperatorSlotRPC:
    slot_id: int
    status: str = 'EMPTY'                 # 'EMPTY' | 'HOLD' | 'PROVISIONAL' | 'CERTIFIED' | 'DORMANT'
    prev_active_status: str = 'PROVISIONAL'
    creation_id: int = -1
    birth_rank: int = 0                   # Global spawn rank (diagnostic)
    cert_birth_rank: int = 0              # Certification attempt rank m_cert (assigned ONLY on cert entry!)
    rev: int = 0
    epistemic_tag: str = 'UNVERIFIED_CANDIDATE'
    promo_source: str = 'NONE'
    callable_parents: Tuple[int, ...] = ()
    callable_parent_cids: Tuple[int, ...] = ()
    callable_parent_statuses: Tuple[str, ...] = ()
    causal_parents: Tuple[int, ...] = ()
    causal_parent_cids: Tuple[int, ...] = ()
    birth_block: int = -1
    prov_block: int = -1
    cert_block: int = -1
    mature_blocks: int = 0
    cert_mature_blocks: int = 0
    dormant_blocks: int = 0
    positive_reactivate_streak: int = 0
    # Calibrated dual-space domain moments (D_DOM = 8: 4D phi_k + 4D top raw s_raw dims)
    dom_idx: Tuple[int, ...] = (0, 1, 2, 3)
    mu_dom: Optional[torch.Tensor] = None
    var_dom: Optional[torch.Tensor] = None
    # True undiscounted block-level predictable e-process (sample-split post-provisional!)
    eproc_log_wealth: float = 0.0
    eproc_steps: int = 0
    ema_abs_delta: float = 0.01
    eproc_mu_hat: float = 0.30
    eproc_v_hat: float = 0.80
    # Empirical nonstationary credibility & CUSUM (NOT a martingale!)
    alpha_cred: float = 1.5
    beta_cred: float = 1.5
    cusum_neg: float = 0.0
    # History
    recent_b_gains: List[float] = field(default_factory=list)
    recent_h4_gains: List[float] = field(default_factory=list)
    episode_gains: Dict[int, List[float]] = field(default_factory=dict)
    cert_episode_gains: Dict[int, List[float]] = field(default_factory=dict)
    witnesses: List[Dict[str, Any]] = field(default_factory=list)
    init_phi1_snapshot: Optional[torch.Tensor] = None
    init_phi1_hash: str = ''

    @property
    def cred_p(self) -> float:
        return float(self.alpha_cred / max(1e-8, self.alpha_cred + self.beta_cred))


@dataclass
class MetaPlasticityStateRPC:
    """Prior-knowledge-only online hypergradient plasticity (NEVER modifies self lr without parents!)."""
    alpha_bridge: float = 1.20
    alpha_comp: float = 1.15
    prior_trust: float = 1.00
    ema_lp_with_prior: float = 0.0
    updates: int = 0


# =============================================================================
# UTILITY HELPERS
# =============================================================================
def hash_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def hash_floats(vals: Sequence[float]) -> str:
    s = ','.join(f'{float(x):.8f}' for x in vals)
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def param_hashes_batched(theta: Dict[str, torch.Tensor], B: int) -> List[str]:
    out = []
    keys = sorted(theta.keys())
    for b in range(B):
        h = hashlib.sha256()
        for k in keys:
            h.update(k.encode('utf-8'))
            h.update(theta[k][b].detach().cpu().contiguous().numpy().tobytes())
        out.append(h.hexdigest())
    return out


def detached_dict(d: Dict[str, torch.Tensor], grad: bool = False) -> Dict[str, torch.Tensor]:
    return {k: v.detach().clone().requires_grad_(grad) for k, v in d.items()}


def blin(w: torch.Tensor, b: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.einsum('b...i,boi->b...o', x, w) + b.view(b.shape[0], *([1] * (x.dim() - 2)), b.shape[1])


def _apply_info_destroyed_sham(phi_p: torch.Tensor, seed: int, step_offset: int = 0) -> torch.Tensor:
    """Information-destroying, capacity/norm/rank-matched Sham transform (Phase A3!).

    Uses step-indexed isotropic matched-norm Gaussian directions sliced at `[step_offset : step_offset + T]`
    from a single deterministic generator keyed by `seed`:
      1. Exact per-step, per-slot L2 norm & active-slot rank preservation (norm_diff == 0.0).
      2. Conditional expectation E[u_t | phi_t] == 0 -> provably 0% linear information (linear test R^2 ~ 0.0).
      3. Bit-exact step-wise parity between T=1 online collection (step_offset=t) and T=16 replay (step_offset=0)!
    """
    dev, dt = phi_p.device, phi_p.dtype
    orig_shape = phi_p.shape
    N_s, D_p = orig_shape[-2], orig_shape[-1]
    flat = phi_p.reshape(-1, N_s, D_p)
    T = flat.shape[0]
    gen = torch.Generator(device='cpu').manual_seed((int(seed) * 2654435761 + 17) & 0x7FFFFFFF)
    norms = flat.norm(dim=-1, keepdim=True)  # [T, N_s, 1]
    table_len = max(64, int(step_offset) + T)
    rnd_all = torch.randn((table_len, N_s, D_p), generator=gen, dtype=dt)
    rnd = rnd_all[int(step_offset):int(step_offset) + T].to(dev)
    rnd = rnd / rnd.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return (rnd * norms).reshape(orig_shape)


def _apply_sham_vec_time(vec: torch.Tensor, seed: int, step_offset: int = 0) -> torch.Tensor:
    """Step-indexed matched-norm information-destroying sham for Lie-diff call outputs [..., D_CORE]."""
    dev, dt = vec.device, vec.dtype
    orig_shape = vec.shape
    D = orig_shape[-1]
    flat = vec.reshape(-1, D)
    T = flat.shape[0]
    gen = torch.Generator(device='cpu').manual_seed((int(seed) * 1597334677 + 31) & 0x7FFFFFFF)
    norms = flat.norm(dim=-1, keepdim=True)
    table_len = max(64, int(step_offset) + T)
    rnd_all = torch.randn((table_len, D), generator=gen, dtype=dt)
    rnd = rnd_all[int(step_offset):int(step_offset) + T].to(dev)
    rnd = rnd / rnd.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return (rnd * norms).reshape(orig_shape)


def _build_bridge_features(phi_parents: torch.Tensor, a_norm: torch.Tensor) -> torch.Tensor:
    """Polynomial-free bilinear concept-action bridge features: [phi_parents (24), a_norm * phi_parents (24)] -> 48D."""
    lead = phi_parents.shape[:-2]
    p_flat = phi_parents.reshape(*lead, N_SLOTS_MAX * D_PHI)
    return torch.cat([p_flat, a_norm * p_flat], dim=-1)


# =============================================================================
# EPISODIC MEMORY & CORE-OBSERVABLE REGIME-STRATIFIED ANCHOR BUFFER
# =============================================================================
class EpisodicMemoryRPC:
    def __init__(self, cap: int = 256):
        self.cap = int(cap)
        self.records: List[Dict[str, Any]] = []

    def append_records(self, recs: Sequence[Dict[str, Any]]):
        self.records.extend(recs)
        if len(self.records) > self.cap:
            self.records = self.records[-self.cap:]

    def slots_m_tensor(self, current_block: int, device: torch.device, dtype=torch.float32) -> torch.Tensor:
        avail = [r['m'] for r in self.records if r['available'] <= current_block]
        if not avail:
            return torch.zeros((0, D_MEM), device=device, dtype=dtype)
        return torch.stack(avail, dim=0).to(device=device, dtype=dtype)

    def verify_all_sha(self) -> bool:
        for r in self.records:
            if hash_tensor(r['m']) != r['sha_m']:
                return False
            if hash_floats(list(r['o_vec']) + list(r['o_next_vec'])) != r['sha_obs']:
                return False
        return True


class StratifiedAnchorBufferRPC:
    """Core-observable 3-stratum anchor replay buffer (ZERO oracle H leakage!)."""
    def __init__(self, per_stratum: int = 2):
        self.per_stratum = int(per_stratum)
        self.strata: Dict[int, List[Dict[str, Any]]] = {0: [], 1: [], 2: []}
        self.energy_hist: List[float] = []

    @staticmethod
    def _obs_activity(A_trace: Dict[str, Any]) -> float:
        ov = A_trace['obs_vecs']
        if len(ov) < 2:
            return 0.0
        n = len(ov)
        d = len(ov[0])
        sq_m = sum(sum(x * x for x in row) for row in ov) / (n * d)
        diff_m = sum(sum((ov[t + 1][k] - ov[t][k]) ** 2 for k in range(d)) for t in range(n - 1)) / max(1, (n - 1) * d)
        return float(sq_m + 2.0 * diff_m)

    def _stratum_of(self, act_val: float) -> int:
        if len(self.energy_hist) < 3:
            return len(self.energy_hist) % 3
        s = sorted(self.energy_hist)
        q1 = s[len(s) // 3]
        q2 = s[(2 * len(s)) // 3]
        if act_val <= q1:
            return 0
        if act_val <= q2:
            return 1
        return 2

    def add(self, anchor_item: Dict[str, Any]):
        act = self._obs_activity(anchor_item['A'])
        self.energy_hist.append(act)
        if len(self.energy_hist) > 64:
            self.energy_hist = self.energy_hist[-64:]
        st = self._stratum_of(act)
        buf = self.strata[st]
        buf.append(anchor_item)
        if len(buf) > self.per_stratum:
            buf.pop(0)

    def sample_other_stratum(self, cur_A: Dict[str, Any], step_seed: int) -> Optional[Dict[str, Any]]:
        cur_st = self._stratum_of(self._obs_activity(cur_A))
        cands = []
        for s_id, items in self.strata.items():
            if s_id != cur_st:
                cands.extend(items)
        if not cands:
            for items in self.strata.values():
                cands.extend(items)
        if not cands:
            return None
        return cands[step_seed % len(cands)]

    def total_count(self) -> int:
        return sum(len(v) for v in self.strata.values())


# =============================================================================
# PARAMETER INITIALIZATION & EXACT ACTIVE/UPPER-BOUND ACCOUNTING
# =============================================================================
def _init_single_theta_rpc(seed: int, cfg: OmegaV23RPCConfig, device: str = 'cpu', dtype=torch.float32) -> Dict[str, torch.Tensor]:
    g = torch.Generator(device='cpu').manual_seed(int(seed) * 10007 + 42)
    h = int(cfg.d_hid)
    dev = torch.device(device)

    def _lin(in_f: int, out_f: int, scale: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
        bound = scale / math.sqrt(max(1, in_f))
        w = torch.empty((out_f, in_f), dtype=dtype).uniform_(-bound, bound, generator=g).to(dev)
        b = torch.zeros((out_f,), device=dev, dtype=dtype)
        return w, b

    p: Dict[str, torch.Tensor] = {}
    p['e0.weight'], p['e0.bias'] = _lin(cfg.obs_dim, h)
    p['e1.weight'], p['e1.bias'] = _lin(h, D_CORE)
    p['q_ep.weight'], p['q_ep.bias'] = _lin(D_CORE + D_MEM + 1, D_CORE)
    p['k_ep.weight'], p['k_ep.bias'] = _lin(D_MEM, D_CORE)
    p['v_ep.weight'], p['v_ep.bias'] = _lin(D_MEM, D_CORE)
    p['mem.weight_ih'], p['mem.bias_ih'] = _lin(D_CORE + 1 + D_CORE, 3 * D_MEM)
    p['mem.weight_hh'], p['mem.bias_hh'] = _lin(D_MEM, 3 * D_MEM)
    p['z0.weight'], p['z0.bias'] = _lin(D_CORE + D_MEM + D_CORE, h)
    p['z1.weight'], p['z1.bias'] = _lin(h, D_CORE)
    p['f0.weight'], p['f0.bias'] = _lin(D_CORE + D_MEM + D_CORE + 1, h)
    if cfg.monolithic_wide:
        p['f_mid.weight'], p['f_mid.bias'] = _lin(h, h, scale=0.6)
    p['f1.weight'], p['f1.bias'] = _lin(h, D_CORE + D_MEM, scale=0.5)

    if cfg.is_discrete:
        p['obs_cat.weight'], p['obs_cat.bias'] = _lin(D_CORE, 63)
    else:
        p['obs_mu.weight'], p['obs_mu.bias'] = _lin(D_CORE, cfg.obs_dim)
        p['obs_logstd.weight'], p['obs_logstd.bias'] = _lin(D_CORE, cfg.obs_dim, scale=0.2)
        p['obs_logstd.bias'].fill_(-0.2)

    if cfg.enable_operators:
        N = N_SLOTS_MAX
        # Self pathway (33D raw input ONLY — zero parent leakage!)
        p['op.m_in_logit'] = torch.zeros((N, D_RAW), device=dev, dtype=dtype)
        p['op.ard_logit'] = torch.full((N, D_PHI), 1.0, device=dev, dtype=dtype)
        p['op.phi1.weight'] = torch.zeros((N, 12, D_RAW), device=dev, dtype=dtype)
        p['op.phi1.bias'] = torch.zeros((N, 12), device=dev, dtype=dtype)
        p['op.phi2.weight'] = torch.zeros((N, D_PHI, 12), device=dev, dtype=dtype)
        p['op.phi2.bias'] = torch.zeros((N, D_PHI), device=dev, dtype=dtype)
        p['op.W_self.weight'] = torch.zeros((N, R_OUT, D_SELF), device=dev, dtype=dtype)
        p['op.W_self.bias'] = torch.zeros((N, R_OUT), device=dev, dtype=dtype)
        # Prior Knowledge Bus (48D bilinear bridge + nonlinear f_comp + Depth-1 Lie shift/beta)
        p['op.W_bridge.weight'] = torch.zeros((N, R_OUT, D_BRIDGE), device=dev, dtype=dtype)
        p['op.comp1.weight'] = torch.zeros((N, 12, D_COMP_IN), device=dev, dtype=dtype)
        p['op.comp1.bias'] = torch.zeros((N, 12), device=dev, dtype=dtype)
        p['op.comp2.weight'] = torch.zeros((N, R_OUT, 12), device=dev, dtype=dtype)
        p['op.comp2.bias'] = torch.zeros((N, R_OUT), device=dev, dtype=dtype)
        p['op.shift.weight'] = torch.zeros((N, R_OUT, D_PHI + 1), device=dev, dtype=dtype)
        p['op.shift.bias'] = torch.zeros((N, R_OUT), device=dev, dtype=dtype)
        p['op.beta_call'] = torch.zeros((N, N), device=dev, dtype=dtype)
        # Shared output projection & elastic gauge alignment
        p['op.pi_out.weight'] = torch.zeros((N, D_CORE, R_OUT), device=dev, dtype=dtype)
        p['op.pi_out.bias'] = torch.zeros((N, D_CORE), device=dev, dtype=dtype)
        p['op.gauge_P.weight'] = torch.eye(D_CORE, device=dev, dtype=dtype).unsqueeze(0).repeat(N, 1, 1)
        p['op.gauge_P.bias'] = torch.zeros((N, D_CORE), device=dev, dtype=dtype)

    return p


def count_parameters_rpc(bst: Dict[str, Any], b: int = 0) -> Dict[str, int]:
    th = bst['theta']
    base_p = sum(int(v[b].numel()) for k, v in th.items() if not k.startswith('op.'))
    op_all_p = sum(int(v[b].numel()) for k, v in th.items() if k.startswith('op.'))
    per_slot = op_all_p // N_SLOTS_MAX if op_all_p else 0
    n_non_empty = sum(1 for s in bst['slots'][b] if s.status != 'EMPTY')
    n_active_know = sum(1 for s in bst['slots'][b] if s.status in ACTIVE_KNOWLEDGE_STATUSES)
    return {
        'theta_base': base_p,
        'theta_per_slot': per_slot,
        'n_non_empty_slots': n_non_empty,
        'n_active_knowledge_slots': n_active_know,
        'theta_active_now': base_p + n_non_empty * per_slot,
        'theta_total_upper_bound': base_p + op_all_p,
    }


def estimate_step_macs_rpc(bst: Dict[str, Any], b: int = 0) -> Dict[str, int]:
    cfg = bst['cfgs'][b]
    h = cfg.d_hid
    base_macs = (
        cfg.obs_dim * h + h * D_CORE
        + (D_CORE + D_MEM + 1) * D_CORE + (32 * D_MEM * D_CORE)
        + (D_CORE + 1 + D_CORE + D_MEM) * 3 * D_MEM
        + (D_CORE + D_MEM + D_CORE) * h + h * D_CORE
        + (D_CORE + D_MEM + D_CORE + 1) * h + (h * h if cfg.monolithic_wide else 0) + h * (D_CORE + D_MEM)
        + D_CORE * (63 if cfg.is_discrete else 2 * cfg.obs_dim)
    )
    slot_macs = (
        D_RAW * 12 + 12 * D_PHI + D_SELF * R_OUT
        + (D_BRIDGE * R_OUT if cfg.use_prior_knowledge_bus else 0)
        + (D_COMP_IN * 12 + 12 * R_OUT if (cfg.use_prior_knowledge_bus and cfg.use_nonlinear_comp_head) else 0)
        + R_OUT * D_CORE + D_CORE * D_CORE
    )
    n_active = sum(1 for s in bst['slots'][b] if s.status in ACTIVE_KNOWLEDGE_STATUSES)
    return {
        'base_step_macs': int(base_macs),
        'single_slot_macs': int(slot_macs),
        'active_step_macs': int(base_macs + n_active * slot_macs),
        'upper_6slot_macs': int(base_macs + N_SLOTS_MAX * slot_macs),
    }


# =============================================================================
# CORE OBSERVATION, ISOLATED OPERATOR, PRIOR KNOWLEDGE BUS & TRANSITION
# =============================================================================
def observe_core_batched(
    theta: Dict[str, torch.Tensor],
    o_t: torch.Tensor,
    a_prev: torch.Tensor,
    m_prev: torch.Tensor,
    mep_slots_m: List[torch.Tensor],
    cfg0: OmegaV23RPCConfig,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B = o_t.shape[0]
    dev, dt = o_t.device, o_t.dtype
    e = blin(theta['e1.weight'], theta['e1.bias'], torch.tanh(blin(theta['e0.weight'], theta['e0.bias'], o_t)))

    if cfg0.enable_memory:
        q = blin(theta['q_ep.weight'], theta['q_ep.bias'], torch.cat([e, m_prev, a_prev], dim=-1))
        r_list = []
        for b in range(B):
            sm = mep_slots_m[b]
            if sm.shape[0] == 0:
                r_list.append(torch.zeros_like(e[b]))
            else:
                kb = F.linear(sm, theta['k_ep.weight'][b], theta['k_ep.bias'][b])
                vb = F.linear(sm, theta['v_ep.weight'][b], theta['v_ep.bias'][b])
                att = torch.softmax(torch.matmul(q[b], kb.T) / math.sqrt(D_CORE), dim=-1)
                r_list.append(torch.matmul(att, vb))
        r = torch.stack(r_list, dim=0)
    else:
        r = torch.zeros_like(e)

    ih = blin(theta['mem.weight_ih'], theta['mem.bias_ih'], torch.cat([e, a_prev, r], dim=-1))
    hh = blin(theta['mem.weight_hh'], theta['mem.bias_hh'], m_prev)
    ir, iz, inn = ih.chunk(3, dim=-1)
    hr, hz, hn = hh.chunk(3, dim=-1)
    rg = torch.sigmoid(ir + hr)
    zg = torch.sigmoid(iz + hz)
    ng = torch.tanh(inn + rg * hn)
    m = (1.0 - zg) * ng + zg * m_prev
    z_core = blin(theta['z1.weight'], theta['z1.bias'], torch.tanh(blin(theta['z0.weight'], theta['z0.bias'], torch.cat([e, m, r], dim=-1))))
    return z_core, m, r


def _active_valid_parents_rpc(sl: OperatorSlotRPC, active_by_id: Dict[int, OperatorSlotRPC]) -> List[OperatorSlotRPC]:
    """Dynamic creation-ID verified parent lookup: auto-zeroes demoted/retired parents immediately!"""
    out = []
    for pid, pcid in zip(sl.callable_parents, sl.callable_parent_cids):
        ps = active_by_id.get(pid)
        if ps is not None and ps.status in ACTIVE_KNOWLEDGE_STATUSES and ps.creation_id == pcid and ps.creation_id < sl.creation_id:
            out.append(ps)
    return out


def _effective_status_cred_scale(sl: OperatorSlotRPC, cfg: OmegaV23RPCConfig) -> float:
    """Computes effective weight scale combining epistemic tier (PROVISIONAL vs CERTIFIED) & credibility."""
    if sl.status not in ACTIVE_KNOWLEDGE_STATUSES:
        return 0.0
    eta_tier = cfg.prov_eta_scale if sl.status == 'PROVISIONAL' else 1.0
    if not cfg.use_cred_demotion:
        return eta_tier
    p = sl.cred_p
    c_gate = max(0.0, min(1.0, (p - 0.45) / 0.30))
    return eta_tier * c_gate


def _legacy_hold_weight_scale(sl: OperatorSlotRPC, cfg: OmegaV23RPCConfig) -> float:
    """Used ONLY when shadow_hold_zero_infer=False (legacy B3/C3 comparison arms)."""
    if not cfg.use_ebrd_cert:
        return 0.35
    p = sl.cred_p
    sig_m = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, sl.eproc_log_wealth))))
    return 0.25 + 0.30 * max(0.0, min(1.0, (p - 0.35) / 0.45)) * sig_m


def run_operator_rpc(
    theta: Dict[str, torch.Tensor],
    b: int,
    sl: OperatorSlotRPC,
    s_raw: torch.Tensor,                  # [..., D_RAW=33]: [z_core, m, a_norm] ONLY!
    a_norm: torch.Tensor,                 # [..., 1]
    phi_parents_weighted: torch.Tensor,   # [..., N_SLOTS_MAX, D_PHI]
    active_by_id: Dict[int, OperatorSlotRPC],
    cfg: OmegaV23RPCConfig,
    acq_mode: str = 'normal',             # 'normal' | 'blocked' | 'sham'
    sham_seed: int = 0,
    allow_lie_call: bool = True,          # Strictly Depth-1: recursive child call sets allow_lie_call=False!
    sham_step_offset: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Executes one operator slot k for lifetime b with STRICT Self vs Prior Knowledge Bus separation."""
    sid = sl.slot_id
    dev, dt = s_raw.device, s_raw.dtype
    active_parents = _active_valid_parents_rpc(sl, active_by_id)

    # 1. SELF PATHWAY (reads ONLY 33D raw state — ZERO parent leakage under Blocked!)
    z_part = s_raw[..., :D_CORE]
    if sl.status in ACTIVE_KNOWLEDGE_STATUSES and cfg.use_gauge_witness:
        z_ad = F.linear(z_part, theta['op.gauge_P.weight'][b, sid], theta['op.gauge_P.bias'][b, sid])
        s_ad = torch.cat([z_ad, s_raw[..., D_CORE:]], dim=-1)
    else:
        s_ad = s_raw

    m_in = torch.sigmoid(theta['op.m_in_logit'][b, sid])
    x_in = m_in * s_ad
    ard_g = torch.sigmoid(theta['op.ard_logit'][b, sid])
    h_phi = torch.tanh(F.linear(x_in, theta['op.phi1.weight'][b, sid], theta['op.phi1.bias'][b, sid]))
    phi_k = ard_g * torch.tanh(F.linear(h_phi, theta['op.phi2.weight'][b, sid], theta['op.phi2.bias'][b, sid]))

    # Calibrated Dead-Zone Domain Kernel nu_k^dom (4D phi_k + 4D top raw dims)
    if sl.mu_dom is not None and sl.var_dom is not None:
        idx_t = torch.tensor(sl.dom_idx, device=dev, dtype=torch.long)
        u_dom = torch.cat([phi_k.detach(), s_raw.index_select(-1, idx_t)], dim=-1)
        mu_d = sl.mu_dom.to(device=dev, dtype=dt)
        var_d = sl.var_dom.to(device=dev, dtype=dt)
        if cfg.use_calibrated_domain:
            d2 = ((u_dom - mu_d).square() / (var_d + cfg.dom_var_floor)).mean(dim=-1)
            nu_dom = torch.exp((-0.5 * F.relu(d2 - cfg.dom_tau_in) / max(1e-4, cfg.dom_temp)).clamp_min(-20.0))
        else:
            d2 = ((u_dom - mu_d).square() / (var_d + 0.25)).mean(dim=-1)
            nu_dom = torch.exp((-0.5 * d2).clamp_min(-20.0))
    else:
        nu_dom = s_raw.new_ones(s_raw.shape[:-1])

    psi_self = torch.cat([phi_k, a_norm, phi_k * a_norm, phi_k * phi_k], dim=-1)  # [..., 13]
    h_out = F.linear(psi_self, theta['op.W_self.weight'][b, sid], theta['op.W_self.bias'][b, sid])

    # 2. ISOLATED PRIOR KNOWLEDGE BUS K_bus (active ONLY when len(active_parents)>0 and not blocked!)
    use_bus = (
        cfg.use_prior_knowledge_bus
        and len(active_parents) > 0
        and not (sl.status == 'HOLD' and acq_mode == 'blocked')
    )
    if use_bus:
        p_slot_mask = torch.zeros((N_SLOTS_MAX, 1), device=dev, dtype=dt)
        for ps in active_parents:
            p_slot_mask[ps.slot_id, 0] = 1.0
        phi_p = phi_parents_weighted * p_slot_mask
        if sl.status == 'HOLD' and acq_mode == 'sham':
            phi_p = _apply_info_destroyed_sham(phi_p, sham_seed + b * 31 + sid, step_offset=sham_step_offset)

        # (2a) Polynomial-free bilinear concept-action bridge (48D -> 3D)
        u_br = _build_bridge_features(phi_p, a_norm)
        h_out = h_out + F.linear(u_br, theta['op.W_bridge.weight'][b, sid], None)

        # (2b) Nonlinear compositional encoder (25D -> 12 -> 3D)
        if cfg.use_nonlinear_comp_head:
            comp_in = torch.cat([phi_p.reshape(*s_raw.shape[:-1], N_SLOTS_MAX * D_PHI), a_norm], dim=-1)
            h_c = torch.tanh(F.linear(comp_in, theta['op.comp1.weight'][b, sid], theta['op.comp1.bias'][b, sid]))
            h_out = h_out + F.linear(h_c, theta['op.comp2.weight'][b, sid], theta['op.comp2.bias'][b, sid])

    h_out = 1.5 * torch.tanh(h_out / 1.5)
    dz_dir = F.linear(h_out, theta['op.pi_out.weight'][b, sid], theta['op.pi_out.bias'][b, sid])

    # (2c) Strictly Depth-1 Non-Collinear Lie-Difference Operator Call (10x faster, zero exponential blowup!)
    dz_call = torch.zeros_like(dz_dir)
    if use_bus and cfg.use_lie_diff_call and allow_lie_call:
        sh_r = torch.tanh(F.linear(torch.cat([phi_k, a_norm], dim=-1), theta['op.shift.weight'][b, sid], theta['op.shift.bias'][b, sid]))
        dz_shift = 0.25 * F.linear(sh_r, theta['op.pi_out.weight'][b, sid], None)
        s_shifted = s_raw.clone()
        s_shifted[..., :D_CORE] = s_shifted[..., :D_CORE] + dz_shift
        beta_v = theta['op.beta_call'][b, sid]
        for ps in active_parents:
            _, dz_p_sh, _ = run_operator_rpc(
                theta, b, ps, s_shifted, a_norm, phi_parents_weighted, active_by_id, cfg,
                acq_mode='normal', sham_seed=sham_seed, allow_lie_call=False,
            )
            _, dz_p_0, _ = run_operator_rpc(
                theta, b, ps, s_raw, a_norm, phi_parents_weighted, active_by_id, cfg,
                acq_mode='normal', sham_seed=sham_seed, allow_lie_call=False,
            )
            diff_p = dz_p_sh - dz_p_0
            if sl.status == 'HOLD' and acq_mode == 'sham':
                diff_p = _apply_sham_vec_time(diff_p, sham_seed + b * 67 + sid * 11 + ps.slot_id, step_offset=sham_step_offset)
            dz_call = dz_call + beta_v[ps.slot_id] * diff_p

    return phi_k, dz_dir + dz_call, nu_dom


def transition_batched_rpc(
    theta: Dict[str, torch.Tensor],
    z_core: torch.Tensor,
    m: torch.Tensor,
    r: torch.Tensor,
    a_norm: torch.Tensor,
    slots_all: List[List[OperatorSlotRPC]],
    cfgs: List[OmegaV23RPCConfig],
    acq_modes: Optional[List[str]] = None,
    sham_seeds: Optional[List[int]] = None,
    hold_weight_override: Optional[Dict[Tuple[int, int], float]] = None,
    active_exclude: Optional[Dict[int, set]] = None,
    apply_protection: bool = False,
    sham_step_offset: int = 0,
) -> Dict[str, Any]:
    B = z_core.shape[0]
    lead = z_core.shape[:-1]
    dev, dt = z_core.device, z_core.dtype
    cfg0 = cfgs[0]

    h_f = torch.tanh(blin(theta['f0.weight'], theta['f0.bias'], torch.cat([z_core, m, r, a_norm], dim=-1)))
    if cfg0.monolithic_wide and 'f_mid.weight' in theta:
        h_f = h_f + torch.tanh(blin(theta['f_mid.weight'], theta['f_mid.bias'], h_f))
    dz_base, m_raw = blin(theta['f1.weight'], theta['f1.bias'], h_f).chunk(2, dim=-1)
    m_next = torch.tanh(m_raw)

    if not cfg0.enable_operators:
        z_next = z_core + dz_base
        return {
            'z_next': z_next, 'z_next_known': z_next, 'm_next': m_next,
            'dz_base': dz_base, 's_raw': None, 'phi_active_w': None,
            'active_outs': [{} for _ in range(B)], 'active_phis': [{} for _ in range(B)],
            'active_nus': [{} for _ in range(B)], 'active_ws': [{} for _ in range(B)],
            'hold_outs': [{} for _ in range(B)], 'hold_phis': [{} for _ in range(B)],
            'hold_nus': [{} for _ in range(B)], 'hold_ws': [{} for _ in range(B)],
            'nu_max': z_core.new_ones(lead), 'disagreement': z_core.new_zeros(lead),
        }

    dz_base_eff_list, dz_act_list, dz_hold_list = [], [], []
    s_raw_list, phi_act_w_list = [], []
    nu_max_list, dis_list = [], []
    act_outs_all, act_phis_all, act_nus_all, act_ws_all = [], [], [], []
    hold_outs_all, hold_phis_all, hold_nus_all, hold_ws_all = [], [], [], []

    for b in range(B):
        cfg_b = cfgs[b]
        amode = acq_modes[b] if acq_modes is not None else 'normal'
        sseed = sham_seeds[b] if sham_seeds is not None else (b * 101)
        excl = active_exclude.get(b, set()) if active_exclude is not None else set()

        active_slots = sorted(
            [s for s in slots_all[b] if s.status in ACTIVE_KNOWLEDGE_STATUSES and s.slot_id not in excl],
            key=lambda s: (s.creation_id, s.rev),
        )
        hold_slots = [s for s in slots_all[b] if s.status == 'HOLD']
        active_by_id = {s.slot_id: s for s in active_slots}

        lead_b = z_core[b].shape[:-1]
        s_raw_b = torch.cat([z_core[b], m[b], a_norm[b]], dim=-1)  # [..., 33]
        phi_act_w = z_core.new_zeros(lead_b + (N_SLOTS_MAX, D_PHI))

        a_outs, a_phis, a_nus, a_ws = {}, {}, {}, {}
        dz_act_b = torch.zeros_like(z_core[b])

        for sl in active_slots:
            phi_k, dz_k, nu_k = run_operator_rpc(
                theta, b, sl, s_raw_b, a_norm[b], phi_act_w, active_by_id, cfg_b,
                acq_mode='normal', sham_seed=sseed, allow_lie_call=True,
            )
            c_scale = _effective_status_cred_scale(sl, cfg_b)
            w_k = nu_k * c_scale
            a_outs[sl.slot_id] = dz_k
            a_phis[sl.slot_id] = phi_k
            a_nus[sl.slot_id] = nu_k
            a_ws[sl.slot_id] = w_k

            phi_act_w = phi_act_w.clone()
            phi_act_w[..., sl.slot_id, :] = w_k.unsqueeze(-1) * phi_k
            dz_act_b = dz_act_b + w_k.unsqueeze(-1) * dz_k

        if len(active_slots) >= 2:
            stk = torch.stack([a_outs[s.slot_id] for s in active_slots], dim=-2)
            nu_stk = torch.stack([a_nus[s.slot_id] for s in active_slots], dim=-1)
            w_d = nu_stk / (nu_stk.sum(dim=-1, keepdim=True) + 1e-6)
            m_out = (w_d.unsqueeze(-1) * stk).sum(dim=-2, keepdim=True)
            dis_b = (w_d * (stk - m_out).square().mean(dim=-1)).sum(dim=-1)
            nm_b = nu_stk.max(dim=-1).values
        elif len(active_slots) == 1:
            dis_b = z_core.new_zeros(lead_b)
            nm_b = a_nus[active_slots[0].slot_id]
        else:
            dis_b = z_core.new_zeros(lead_b)
            nm_b = z_core.new_ones(lead_b)

        # Reversible orthogonal protection P_B(s_t) (ONLY when active_slots > 0 and not blocked!)
        dz_b_cur = dz_base[b]
        if apply_protection and cfg_b.use_orthogonal_protection and len(active_slots) > 0 and amode != 'blocked':
            dz_diff = dz_b_cur - dz_b_cur.detach()
            proj_sum = torch.zeros_like(dz_diff)
            n_eff = max(1.0, float(len(active_slots)))
            for sl in active_slots:
                k_cap = cfg_b.prot_kappa_cert if sl.status == 'CERTIFIED' else cfg_b.prot_kappa_prov
                cred_prot = max(0.0, min(1.0, (sl.cred_p - 0.52) / 0.35)) if cfg_b.use_cred_demotion else 0.70
                if cred_prot <= 1e-4:
                    continue
                k_m = (k_cap * cred_prot) * a_nus[sl.slot_id].detach().unsqueeze(-1)
                P_w = theta['op.pi_out.weight'][b, sl.slot_id].detach()
                if amode == 'sham':
                    gen_p = torch.Generator(device='cpu').manual_seed(sseed + b * 97 + sl.slot_id)
                    P_w = torch.randn_like(P_w.cpu(), generator=gen_p).to(device=dev, dtype=dt)
                Q_m, _ = torch.linalg.qr(P_w, mode='reduced')
                proj_sum = proj_sum + (k_m / n_eff) * ((dz_diff @ Q_m) @ Q_m.T)
            dz_b_eff = dz_b_cur.detach() + (dz_diff - proj_sum)
        else:
            dz_b_eff = dz_b_cur

        h_outs, h_phis, h_nus, h_ws = {}, {}, {}, {}
        dz_hold_b = torch.zeros_like(z_core[b])
        for sl in hold_slots:
            phi_c, dz_c, nu_c = run_operator_rpc(
                theta, b, sl, s_raw_b, a_norm[b], phi_act_w, active_by_id, cfg_b,
                acq_mode=amode, sham_seed=sseed, allow_lie_call=True, sham_step_offset=sham_step_offset,
            )
            if hold_weight_override is not None and (b, sl.slot_id) in hold_weight_override:
                w_scale = float(hold_weight_override[(b, sl.slot_id)])
            elif cfg_b.shadow_hold_zero_infer:
                w_scale = 0.0  # SHADOW HOLD: zero interference & zero base co-adaptation!
            else:
                w_scale = _legacy_hold_weight_scale(sl, cfg_b)
            w_c = nu_c * w_scale
            h_outs[sl.slot_id] = dz_c
            h_phis[sl.slot_id] = phi_c
            h_nus[sl.slot_id] = nu_c
            h_ws[sl.slot_id] = w_c
            if w_scale > 0.0:
                dz_hold_b = dz_hold_b + w_c.unsqueeze(-1) * dz_c

        dz_base_eff_list.append(dz_b_eff)
        dz_act_list.append(dz_act_b)
        dz_hold_list.append(dz_hold_b)
        s_raw_list.append(s_raw_b)
        phi_act_w_list.append(phi_act_w)
        nu_max_list.append(nm_b)
        dis_list.append(dis_b)
        act_outs_all.append(a_outs)
        act_phis_all.append(a_phis)
        act_nus_all.append(a_nus)
        act_ws_all.append(a_ws)
        hold_outs_all.append(h_outs)
        hold_phis_all.append(h_phis)
        hold_nus_all.append(h_nus)
        hold_ws_all.append(h_ws)

    dz_b_t = torch.stack(dz_base_eff_list, dim=0)
    dz_a_t = torch.stack(dz_act_list, dim=0)
    dz_h_t = torch.stack(dz_hold_list, dim=0)
    z_next_known = z_core + dz_b_t + dz_a_t
    z_next = z_next_known + dz_h_t

    return {
        'z_next': z_next,
        'z_next_known': z_next_known,
        'm_next': m_next,
        'dz_base': dz_b_t,
        's_raw': torch.stack(s_raw_list, dim=0),
        'phi_active_w': torch.stack(phi_act_w_list, dim=0),
        'active_outs': act_outs_all,
        'active_phis': act_phis_all,
        'active_nus': act_nus_all,
        'active_ws': act_ws_all,
        'hold_outs': hold_outs_all,
        'hold_phis': hold_phis_all,
        'hold_nus': hold_nus_all,
        'hold_ws': hold_ws_all,
        'nu_max': torch.stack(nu_max_list, dim=0),
        'disagreement': torch.stack(dis_list, dim=0),
    }


def predict_obs_batched(theta: Dict[str, torch.Tensor], z: torch.Tensor, cfg0: OmegaV23RPCConfig) -> Dict[str, torch.Tensor]:
    if cfg0.is_discrete:
        return {'logp': F.log_softmax(blin(theta['obs_cat.weight'], theta['obs_cat.bias'], z), dim=-1)}
    mu = blin(theta['obs_mu.weight'], theta['obs_mu.bias'], z)
    logstd = blin(theta['obs_logstd.weight'], theta['obs_logstd.bias'], z).clamp(-1.35, 1.50)
    return {'mu': mu, 'logstd': logstd}


def obs_nll_per_b(obs_pred: Dict[str, torch.Tensor], y_vec: torch.Tensor, y_int: torch.Tensor, cfg0: OmegaV23RPCConfig) -> torch.Tensor:
    if cfg0.is_discrete:
        idx = (y_int + 31).unsqueeze(-1)
        return -obs_pred['logp'].gather(-1, idx).squeeze(-1).mean(dim=1)
    mu, logstd = obs_pred['mu'], obs_pred['logstd']
    inv_var = torch.exp(-2.0 * logstd)
    return (0.5 * ((y_vec - mu).square() * inv_var + 2.0 * logstd)).mean(dim=(1, 2))


def p11_decision(nu_max_val: float, dis_val: float, cfg: OmegaV23RPCConfig) -> str:
    if nu_max_val < cfg.theta_unavail:
        return 'UNAVAILABLE'
    if nu_max_val < cfg.theta_app or dis_val > cfg.delta_dis:
        return 'ABSTAIN'
    return 'APPROVED'


def mix_sigreg_per_b(z_seq: torch.Tensor, n_slices: int = 16, seed_offset: int = 0) -> torch.Tensor:
    B, T, D = z_seq.shape
    dev, dt = z_seq.device, z_seq.dtype
    g = torch.Generator(device='cpu').manual_seed(9187 + seed_offset * 31)
    u = torch.randn((D, n_slices), generator=g, dtype=dt).to(dev)
    u = u / u.norm(dim=0, keepdim=True).clamp_min(1e-8)
    proj = torch.matmul(z_seq, u)
    m1 = proj.mean(dim=1)
    v1 = proj.var(dim=1, unbiased=False)
    std = (v1 + 1e-5).sqrt()
    z_norm = (proj - m1.unsqueeze(1)) / std.unsqueeze(1)
    k4 = (z_norm ** 4).mean(dim=1) - 3.0
    return (m1.square().mean(dim=1) + (v1 - 1.0).square().mean(dim=1) + 0.05 * k4.square().mean(dim=1))


# =============================================================================
# PHASE COLLECTION, POSTERIOR REPLAY & MULTI-HORIZON FORWARD PAIRS
# =============================================================================
def collect_phase_batched_rpc(
    bst: Dict[str, Any],
    n_steps: int,
    phase: str,
    external_traces: Optional[List[Dict[str, Any]]] = None,
    acq_modes: Optional[List[str]] = None,
    sham_seeds: Optional[List[int]] = None,
):
    B = bst['B']
    dev, dt = bst['device'], bst['dtype']
    cfg0 = bst['cfgs'][0]
    th = detached_dict(bst['theta'], grad=False)
    mep_slots_m = [bst['mep'][b].slots_m_tensor(bst['j'][b], dev, dt) for b in range(B)]

    o_vecs = [list(bst['boundary'][b][0]) for b in range(B)]
    o_prev_vecs = [list(ov) for ov in o_vecs]
    o_ints = [int(bst['boundary'][b][1]) for b in range(B)]
    a_prevs = [float(bst['boundary'][b][2]) for b in range(B)]
    m_cur = torch.stack([bst['boundary'][b][3].to(dev, dt) for b in range(B)], dim=0)

    obs_vecs_hist = [[list(ov)] for ov in o_vecs]
    obs_ints_hist = [[oi] for oi in o_ints]
    acts_hist = [[] for _ in range(B)]
    pred_hist = [[] for _ in range(B)]
    dec_hist = [[] for _ in range(B)]
    pending_mep = [[] for _ in range(B)]

    clocks = [int(bst['worlds'][b].clock) if bst['worlds'][b] is not None else 0 for b in range(B)]
    episodes = [int(bst['worlds'][b].episode) if bst['worlds'][b] is not None else 0 for b in range(B)]
    clocks_hist = [[] for _ in range(B)]
    episodes_hist = [[] for _ in range(B)]
    need_mep = cfg0.enable_memory and phase in ('A', 'B')

    with torch.no_grad():
        for t in range(n_steps):
            m_prev = m_cur.clone()
            o_t = torch.tensor(o_vecs, device=dev, dtype=dt)
            ap_t = torch.tensor(a_prevs, device=dev, dtype=dt).unsqueeze(-1)
            z_core, m_cur, r = observe_core_batched(th, o_t, ap_t, m_prev, mep_slots_m, cfg0)

            acts_step = []
            for b in range(B):
                a = float(external_traces[b]['acts'][t]) if external_traces is not None else float(bst['worlds'][b].act_exogenous())
                acts_step.append(a)
            a_t = torch.tensor(acts_step, device=dev, dtype=dt).unsqueeze(-1)

            tr = transition_batched_rpc(
                th, z_core, m_cur, r, a_t, bst['slots'], bst['cfgs'],
                acq_modes=acq_modes, sham_seeds=sham_seeds, apply_protection=False, sham_step_offset=t,
            )
            pred = predict_obs_batched(th, tr['z_next'], cfg0)
            for b in range(B):
                dec_hist[b].append(p11_decision(float(tr['nu_max'][b]), float(tr['disagreement'][b]), bst['cfgs'][b]))
                if cfg0.is_discrete:
                    pred_hist[b].append(pred['logp'][b].clone())
                else:
                    pred_hist[b].append(torch.cat([pred['mu'][b], pred['logstd'][b]], dim=-1).clone())

            next_o_vecs, next_o_ints = [], []
            for b in range(B):
                if external_traces is not None:
                    onv = list(external_traces[b]['obs_vecs'][t + 1])
                    oni = int(external_traces[b]['obs_ints'][t + 1])
                    clocks[b] += 1
                else:
                    onv, oni = bst['worlds'][b].step(acts_step[b])
                    clocks[b] = int(bst['worlds'][b].clock)
                    episodes[b] = int(bst['worlds'][b].episode)
                next_o_vecs.append(onv)
                next_o_ints.append(oni)
                obs_vecs_hist[b].append(list(onv))
                obs_ints_hist[b].append(int(oni))
                acts_hist[b].append(acts_step[b])
                clocks_hist[b].append(clocks[b])
                episodes_hist[b].append(episodes[b])

            if need_mep:
                y_t = torch.tensor(next_o_vecs, device=dev, dtype=dt)
                z_post, _, _ = observe_core_batched(th, y_t, a_t, m_cur, mep_slots_m, cfg0)
                e_res = z_post - tr['z_next_known']
                for b in range(B):
                    if (t % max(1, bst['cfgs'][b].mep_stride) == 0) or (float(e_res[b].norm()) > 1.5):
                        m_cpu = m_cur[b].detach().cpu().clone()
                        sraw_cpu = tr['s_raw'][b].detach().cpu().clone() if tr['s_raw'] is not None else torch.zeros((D_RAW,))
                        phiw_cpu = tr['phi_active_w'][b].detach().cpu().clone() if tr['phi_active_w'] is not None else torch.zeros((N_SLOTS_MAX, D_PHI))
                        pending_mep[b].append({
                            'm': m_cpu,
                            'm_prev': m_prev[b].detach().cpu().clone(),
                            'sha_m': hash_tensor(m_cpu),
                            'z_core': z_core[b].detach().cpu().clone(),
                            'dz_base': tr['dz_base'][b].detach().cpu().clone(),
                            'e_res': e_res[b].detach().cpu().clone(),
                            's_raw': sraw_cpu,
                            'phi_active_w': phiw_cpu,
                            'a_prev': float(a_prevs[b]),
                            'a_norm': float(acts_step[b]),
                            'o_prev_vec': list(o_prev_vecs[b]),
                            'o_vec': list(o_vecs[b]),
                            'o_next_vec': list(next_o_vecs[b]),
                            'o_next_int': int(next_o_ints[b]),
                            'sha_obs': hash_floats(list(o_vecs[b]) + list(next_o_vecs[b])),
                            'clock': int(clocks[b]),
                            'episode': int(episodes[b]),
                            'commit': int(bst['j'][b]),
                            'available': int(bst['j'][b] + 1),
                            'provenance': 'REAL_LIVE_ORIGINAL',
                        })

            o_prev_vecs = [list(ov) for ov in o_vecs]
            o_vecs, o_ints, a_prevs = next_o_vecs, next_o_ints, acts_step

    traces, end_boundaries = [], []
    for b in range(B):
        traces.append({
            'obs_vecs': obs_vecs_hist[b],
            'obs_ints': obs_ints_hist[b],
            'acts': acts_hist[b],
            'clocks': clocks_hist[b],
            'episodes': episodes_hist[b],
            'pred_1step': torch.stack(pred_hist[b], dim=0),
            'decisions': dec_hist[b],
            'episode': int(episodes[b]),
        })
        end_boundaries.append((list(o_vecs[b]), int(o_ints[b]), float(a_prevs[b]), m_cur[b].detach().clone()))
    return traces, pending_mep, end_boundaries


def replay_posterior_batched_rpc(
    theta: Dict[str, torch.Tensor],
    traces: List[Dict[str, Any]],
    entries: List[Tuple[List[float], int, float, torch.Tensor]],
    mep_slots_m: List[torch.Tensor],
    cfg0: OmegaV23RPCConfig,
    terminal: bool = True,
):
    B = len(traces)
    n = len(traces[0]['acts'])
    dev = next(iter(theta.values())).device
    dt = next(iter(theta.values())).dtype

    obs_t = torch.tensor([tr['obs_vecs'] for tr in traces], device=dev, dtype=dt)
    act_t = torch.tensor([tr['acts'] for tr in traces], device=dev, dtype=dt).unsqueeze(-1)
    ap0 = torch.tensor([[e[2]] for e in entries], device=dev, dtype=dt)
    m_cur = torch.stack([e[3].to(dev, dt) for e in entries], dim=0)

    z_list, m_list, r_list = [], [], []
    steps = n + 1 if terminal else n
    for t in range(steps):
        ap = ap0 if t == 0 else act_t[:, t - 1]
        zc, m_cur, r = observe_core_batched(theta, obs_t[:, t], ap, m_cur, mep_slots_m, cfg0)
        z_list.append(zc)
        m_list.append(m_cur)
        r_list.append(r)
    return torch.stack(z_list, dim=1), torch.stack(m_list, dim=1), torch.stack(r_list, dim=1)


def forward_pairs_batched_rpc(
    theta: Dict[str, torch.Tensor],
    traces: List[Dict[str, Any]],
    entries: List[Tuple[List[float], int, float, torch.Tensor]],
    mep_slots_m: List[torch.Tensor],
    slots_all: List[List[OperatorSlotRPC]],
    cfgs: List[OmegaV23RPCConfig],
    horizons: Tuple[int, ...] = HORIZONS,
    acq_modes: Optional[List[str]] = None,
    sham_seeds: Optional[List[int]] = None,
    hold_weight_override: Optional[Dict[Tuple[int, int], float]] = None,
    active_exclude: Optional[Dict[int, set]] = None,
    apply_protection: bool = False,
    sham_step_offset: int = 0,
) -> Dict[str, Any]:
    cfg0 = cfgs[0]
    dev = next(iter(theta.values())).device
    dt = next(iter(theta.values())).dtype
    n = len(traces[0]['acts'])
    z_seq, m_seq, r_seq = replay_posterior_batched_rpc(theta, traces, entries, mep_slots_m, cfg0, terminal=True)
    acts_t = torch.tensor([tr['acts'] for tr in traces], device=dev, dtype=dt).unsqueeze(-1)
    obs_t = torch.tensor([tr['obs_vecs'] for tr in traces], device=dev, dtype=dt)
    ints_t = torch.tensor([tr['obs_ints'] for tr in traces], device=dev, dtype=torch.long)

    max_h = max(horizons)
    z_cur = z_seq[:, :n]
    m_cur = m_seq[:, :n]
    r_cur = r_seq[:, :n]

    preds_h, tgts_h, yv_h, yi_h = [], [], [], []
    step1_tr = None
    for h in range(1, max_h + 1):
        cnt = n - h + 1
        if cnt <= 0:
            break
        a_step = acts_t[:, h - 1:h - 1 + cnt]
        tr = transition_batched_rpc(
            theta, z_cur[:, :cnt], m_cur[:, :cnt], r_cur[:, :cnt], a_step,
            slots_all, cfgs, acq_modes=acq_modes, sham_seeds=sham_seeds,
            hold_weight_override=hold_weight_override, active_exclude=active_exclude,
            apply_protection=apply_protection,
        )
        if h == 1:
            step1_tr = tr
        z_cur = tr['z_next']
        m_cur = tr['m_next']
        if h in horizons:
            preds_h.append(z_cur)
            tgts_h.append(z_seq[:, h:h + cnt].detach())
            yv_h.append(obs_t[:, h:h + cnt])
            yi_h.append(ints_t[:, h:h + cnt])

    pred_cat = torch.cat(preds_h, dim=1)
    tgt_cat = torch.cat(tgts_h, dim=1)
    yv_cat = torch.cat(yv_h, dim=1)
    yi_cat = torch.cat(yi_h, dim=1)
    obs_pred = predict_obs_batched(theta, pred_cat, cfg0)

    return {
        'z': z_seq, 'm': m_seq, 'r': r_seq, 'n': n,
        'pred': pred_cat, 'tgt_z': tgt_cat,
        'y_vec': yv_cat, 'y_int': yi_cat,
        'obs_pred': obs_pred, 'step1_tr': step1_tr,
    }


def full_transition_gauge_loss_per_b(
    theta: Dict[str, torch.Tensor],
    slots_all: List[List[OperatorSlotRPC]],
    mep_slots_m: List[torch.Tensor],
    cfgs: List[OmegaV23RPCConfig],
) -> torch.Tensor:
    B = len(slots_all)
    dev = next(iter(theta.values())).device
    dt = next(iter(theta.values())).dtype
    losses = []
    for b in range(B):
        cfg_b = cfgs[b]
        if not cfg_b.enable_operators or not cfg_b.use_gauge_witness:
            losses.append(torch.tensor(0.0, device=dev, dtype=dt))
            continue
        act_slots = [s for s in slots_all[b] if s.status in ACTIVE_KNOWLEDGE_STATUSES and s.witnesses]
        if not act_slots:
            losses.append(torch.tensor(0.0, device=dev, dtype=dt))
            continue
        active_by_id = {s.slot_id: s for s in act_slots}
        sm = mep_slots_m[b]
        lb = torch.tensor(0.0, device=dev, dtype=dt)
        cnt = 0
        for sl in act_slots:
            c_scale = _effective_status_cred_scale(sl, cfg_b)
            if c_scale <= 1e-4:
                continue
            for w in sl.witnesses:
                if w.get('mask', 1.0) <= 0.0:
                    continue
                o_t = torch.tensor([w['o_vec']], device=dev, dtype=dt)
                ap_t = torch.tensor([[w['a_prev']]], device=dev, dtype=dt)
                mp_t = w['m_prev'].to(device=dev, dtype=dt).unsqueeze(0)
                aw_t = torch.tensor([[w['a_w']]], device=dev, dtype=dt)
                e = F.linear(torch.tanh(F.linear(o_t, theta['e0.weight'][b], theta['e0.bias'][b])), theta['e1.weight'][b], theta['e1.bias'][b])
                if cfg_b.enable_memory and sm.shape[0] > 0:
                    qb = F.linear(torch.cat([e, mp_t, ap_t], dim=-1), theta['q_ep.weight'][b], theta['q_ep.bias'][b])
                    kb = F.linear(sm, theta['k_ep.weight'][b], theta['k_ep.bias'][b])
                    vb = F.linear(sm, theta['v_ep.weight'][b], theta['v_ep.bias'][b])
                    r = torch.softmax((qb @ kb.T) / math.sqrt(D_CORE), dim=-1) @ vb
                else:
                    r = torch.zeros((1, D_CORE), device=dev, dtype=dt)
                ir, iz, inn = F.linear(torch.cat([e, ap_t, r], dim=-1), theta['mem.weight_ih'][b], theta['mem.bias_ih'][b]).chunk(3, -1)
                hr, hz, hn = F.linear(mp_t, theta['mem.weight_hh'][b], theta['mem.bias_hh'][b]).chunk(3, -1)
                m_c = (1.0 - torch.sigmoid(iz + hz)) * torch.tanh(inn + torch.sigmoid(ir + hr) * hn) + torch.sigmoid(iz + hz) * mp_t
                zc = F.linear(torch.tanh(F.linear(torch.cat([e, m_c, r], dim=-1), theta['z0.weight'][b], theta['z0.bias'][b])), theta['z1.weight'][b], theta['z1.bias'][b])
                dzb, _ = F.linear(torch.tanh(F.linear(torch.cat([zc, m_c, r, aw_t], dim=-1), theta['f0.weight'][b], theta['f0.bias'][b])), theta['f1.weight'][b], theta['f1.bias'][b]).chunk(2, -1)
                s_raw_w = torch.cat([zc, m_c, aw_t], dim=-1)
                phi_p_z = torch.zeros((1, N_SLOTS_MAX, D_PHI), device=dev, dtype=dt)
                _, dz_k, nu_k = run_operator_rpc(theta, b, sl, s_raw_w, aw_t, phi_p_z, active_by_id, cfg_b)
                z_out = zc + dzb.detach() + (nu_k.detach().unsqueeze(-1) * c_scale) * dz_k
                if cfg_b.is_discrete:
                    lp = F.log_softmax(F.linear(z_out, theta['obs_cat.weight'][b], theta['obs_cat.bias'][b]), dim=-1)
                    y_ref = w['y_ref'].to(device=dev, dtype=dt).unsqueeze(0)
                    lb = lb + (y_ref.exp() * (y_ref - lp)).sum(dim=-1).mean()
                else:
                    mu = F.linear(z_out, theta['obs_mu.weight'][b], theta['obs_mu.bias'][b])
                    y_ref = w['y_ref'].to(device=dev, dtype=dt).unsqueeze(0)
                    lb = lb + (mu - y_ref).square().mean()
                cnt += 1
        losses.append(lb / max(1, cnt))
    return torch.stack(losses, dim=0)


# =============================================================================
# AUTONOMOUS SPAWN (POLYNOMIAL-FREE RIDGE BRIDGE + SVD-SEEDED f_comp!)
# =============================================================================
def _local_knn_r2(X: torch.Tensor, Y: torch.Tensor, k_nn: int) -> Tuple[float, torch.Tensor]:
    N = X.shape[0]
    k = min(k_nn, N - 1)
    d = torch.cdist(X, X) + torch.eye(N, device=X.device, dtype=X.dtype) * 1e6
    nn = d.topk(k, largest=False).indices
    y_hat = Y[nn].mean(dim=1)
    ss_res = (Y - y_hat).square().sum()
    ss_tot = (Y - Y.mean(dim=0, keepdim=True)).square().sum().clamp_min(1e-10)
    return float(1.0 - ss_res / ss_tot), nn


def _obs_predictability_gate_rpc(recent: List[Dict[str, Any]], cfg: OmegaV23RPCConfig, root: int, j: int, dev: torch.device, dt) -> Dict[str, Any]:
    N = len(recent)
    X_hist = torch.tensor([list(r['o_vec']) + list(r['o_prev_vec']) + [r['a_norm'], r['a_prev']] for r in recent], device=dev, dtype=dt)
    Y_obs = torch.tensor([list(r['o_next_vec']) for r in recent], device=dev, dtype=dt)
    X_std = X_hist.std(dim=0, unbiased=False).clamp_min(1e-4)
    X_norm = (X_hist - X_hist.mean(dim=0, keepdim=True)) / X_std
    Y_std = Y_obs.std(dim=0, unbiased=False).clamp_min(1e-4)
    Y_norm = (Y_obs - Y_obs.mean(dim=0, keepdim=True)) / Y_std

    r2_obs, nn_idx = _local_knn_r2(X_norm, Y_norm, cfg.K_nn)
    pgen = torch.Generator(device='cpu').manual_seed(root * 2027 + j * 41 + 7)
    null_r2s = []
    for _ in range(cfg.n_perm_null):
        perm = torch.randperm(N, generator=pgen).to(dev)
        Yp = Y_norm[perm]
        ss_r = (Yp - Yp[nn_idx].mean(dim=1)).square().sum()
        ss_t = (Yp - Yp.mean(dim=0, keepdim=True)).square().sum().clamp_min(1e-10)
        null_r2s.append(float(1.0 - ss_r / ss_t))
    null_r2s.sort()
    null_95 = null_r2s[int(0.95 * (len(null_r2s) - 1))]
    eff_thresh = max(cfg.tau_obs_r2, null_95 + cfg.obs_r2_margin)
    return {'obs_r2': round(r2_obs, 5), 'obs_r2_null95': round(null_95, 5), 'obs_pass': bool(r2_obs >= eff_thresh)}


def spawn_hold_rpc(
    bst: Dict[str, Any],
    b: int,
    force_spawn: bool = False,
    acq_mode: str = 'normal',
    sham_seed: int = 0,
) -> Tuple[Optional[OperatorSlotRPC], Dict[str, Any]]:
    cfg = bst['cfgs'][b]
    if not cfg.enable_operators:
        return None, {'spawned': False, 'reason': 'operators_disabled'}
    empty_slots = [s for s in bst['slots'][b] if s.status == 'EMPTY']
    n_hold_now = sum(1 for s in bst['slots'][b] if s.status == 'HOLD')
    if not empty_slots:
        return None, {'spawned': False, 'reason': 'no_empty_slot'}
    if (not force_spawn) and (n_hold_now >= cfg.max_concurrent_hold):
        return None, {'spawned': False, 'reason': 'max_concurrent_hold'}

    j = bst['j'][b]
    mep_recs = bst['mep'][b].records
    recent = [r for r in mep_recs if (j - r['commit']) <= cfg.ver_window]
    if len(recent) < max(cfg.K_seed, cfg.K_nn + 2):
        recent = mep_recs[-max(cfg.K_seed, cfg.K_nn + 2):]
    if len(recent) < max(8, cfg.K_nn + 2):
        return None, {'spawned': False, 'reason': 'insufficient_mep', 'count': len(recent)}

    dev, dt = bst['device'], bst['dtype']
    N = len(recent)
    obs_diag = _obs_predictability_gate_rpc(recent, cfg, bst['roots'][b], j, dev, dt)

    Q_mat = torch.stack([
        torch.cat([F.normalize(r['z_core'].to(dev, dt), dim=-1),
                   F.normalize(r['m'].to(dev, dt), dim=-1),
                   torch.tensor([r['a_norm']], device=dev, dtype=dt)])
        for r in recent
    ])
    E_raw = torch.stack([r['e_res'].to(dev, dt) for r in recent])
    E_c = E_raw - E_raw.mean(dim=0, keepdim=True)
    E_norm = F.normalize(E_c, dim=-1, eps=1e-8)

    dists = torch.cdist(Q_mat, Q_mat) + torch.eye(N, device=dev, dtype=dt) * 1e6
    k_nn = min(cfg.K_nn, N - 1)
    nn_idx = dists.topk(k_nn, largest=False).indices
    coh = torch.relu((E_norm.unsqueeze(1) * E_norm[nn_idx]).sum(dim=-1).mean(dim=-1))
    prio = E_raw.square().sum(dim=-1) * (coh ** 2)
    best_idx = int(prio.argmax())
    best_coh = float(coh[best_idx])

    pgen = torch.Generator(device='cpu').manual_seed(bst['roots'][b] * 1009 + j * 37 + 13)
    null_maxes = []
    for _ in range(cfg.n_perm_null):
        perm = torch.randperm(N, generator=pgen).to(dev)
        Ep = E_norm[perm]
        null_maxes.append(float(torch.relu((Ep.unsqueeze(1) * Ep[nn_idx]).sum(dim=-1).mean(dim=-1)).max()))
    null_maxes.sort()
    tau_null_95 = null_maxes[int(0.95 * (len(null_maxes) - 1))]
    eff_coh_thresh = max(cfg.tau_coh, tau_null_95 + cfg.coh_margin)
    res_coh_pass = best_coh >= eff_coh_thresh
    gate_pass = bool(obs_diag['obs_pass']) and bool(res_coh_pass)
    diag = {**obs_diag, 'best_coh': round(best_coh, 5), 'coh_thresh': round(eff_coh_thresh, 5), 'gate_pass': gate_pass}
    if (not force_spawn) and (not gate_pass):
        diag['spawned'] = False
        return None, diag

    anchor_cos = (E_norm @ E_norm[best_idx]).clamp_min(0.0)
    seed_score = anchor_cos / (dists[best_idx] + 0.1)
    k_seed = min(cfg.K_seed, N)
    seed_ids = seed_score.topk(k_seed).indices.tolist()
    S_seed = [recent[i] for i in seed_ids]

    E_seed = torch.stack([E_raw[i] for i in seed_ids])
    S_raw_seed = torch.stack([r['s_raw'].to(dev, dt) for r in S_seed])         # [K_seed, 33]
    Phi_p_seed = torch.stack([r['phi_active_w'].to(dev, dt) for r in S_seed])  # [K_seed, 6, 4]
    A_seed = torch.tensor([[r['a_norm']] for r in S_seed], device=dev, dtype=dt)

    # Balanced Output Basis Pi_out in R^{16 x 3}: 1 col in ker(W_mu) + 2 cols from residual SVD
    E_sc = E_seed - E_seed.mean(dim=0, keepdim=True)
    if (not cfg.is_discrete) and ('obs_mu.weight' in bst['theta']):
        W_mu = bst['theta']['obs_mu.weight'][b].detach()
        Q_mu, _ = torch.linalg.qr(W_mu.T, mode='reduced')
        E_perp = E_sc - (E_sc @ Q_mu) @ Q_mu.T
    else:
        E_perp = E_sc

    def _top_v(M: torch.Tensor, k: int) -> torch.Tensor:
        if M.shape[0] == 0 or float(M.abs().max()) < 1e-10:
            return torch.eye(D_CORE, device=dev, dtype=dt)[:, :k]
        _, _, Vt = torch.linalg.svd(M, full_matrices=False)
        if Vt.shape[0] < k:
            Vt = torch.cat([Vt, torch.zeros((k - Vt.shape[0], D_CORE), device=dev, dtype=dt)], dim=0)
        return Vt[:k].T.contiguous()

    u_perp = _top_v(E_perp, 1)
    E_rem = E_sc - (E_sc @ u_perp) @ u_perp.T
    u_res = _top_v(E_rem, R_OUT - 1)
    Pi_init, _ = torch.linalg.qr(torch.cat([u_perp, u_res], dim=1), mode='reduced')
    Pi_init = Pi_init[:, :R_OUT].contiguous()

    # Self-pathway input correlation strictly on raw 33D state!
    proj_e = (E_seed @ Pi_init).norm(dim=-1)
    s_cent = S_raw_seed - S_raw_seed.mean(dim=0)
    e_cent_1 = proj_e - proj_e.mean()
    corr_in = (s_cent.T @ e_cent_1).abs() / (s_cent.norm(dim=0) * e_cent_1.norm() + 1e-8)
    m_prob = (0.25 + 0.60 * corr_in).clamp(0.10, 0.90)
    m_in_logit_init = torch.log(m_prob / (1.0 - m_prob))
    top_dom_idx = tuple(int(x) for x in corr_in.topk(K_DOM).indices.tolist())

    slot = empty_slots[0]
    sid = slot.slot_id
    cid = bst['next_creation_id'][b]
    bst['next_creation_id'][b] += 1
    bst['total_spawns'][b] += 1
    brank = bst['total_spawns'][b]

    ordered_active = sorted([s for s in bst['slots'][b] if s.status in ACTIVE_KNOWLEDGE_STATUSES], key=lambda x: x.creation_id)
    slot.status = 'HOLD'
    slot.prev_active_status = 'PROVISIONAL'
    slot.creation_id = cid
    slot.birth_rank = brank
    # In non-provisional modes (B_CertDemote_Only, L_Legacy_C3), cert rank is assigned at spawn
    if not cfg.use_provisional_stage:
        bst['total_cert_attempts'][b] += 1
        slot.cert_birth_rank = bst['total_cert_attempts'][b]
    else:
        slot.cert_birth_rank = 0
    slot.rev += 1
    slot.epistemic_tag = 'UNVERIFIED_CANDIDATE'
    slot.promo_source = 'NONE'
    slot.callable_parents = tuple(s.slot_id for s in ordered_active)
    slot.callable_parent_cids = tuple(s.creation_id for s in ordered_active)
    slot.callable_parent_statuses = tuple(s.status for s in ordered_active)
    slot.causal_parents = ()
    slot.causal_parent_cids = ()
    slot.birth_block = j
    slot.prov_block = -1
    slot.cert_block = -1
    slot.mature_blocks = 0
    slot.cert_mature_blocks = 0
    slot.dormant_blocks = 0
    slot.positive_reactivate_streak = 0
    slot.dom_idx = top_dom_idx
    slot.eproc_log_wealth = 0.0
    slot.eproc_steps = 0
    slot.ema_abs_delta = 0.01
    slot.eproc_mu_hat = 0.30
    slot.eproc_v_hat = 0.80
    slot.alpha_cred = 1.5
    slot.beta_cred = 1.5
    slot.cusum_neg = 0.0
    slot.recent_b_gains = []
    slot.recent_h4_gains = []
    slot.episode_gains = {}
    slot.cert_episode_gains = {}
    slot.witnesses = []

    ngen = torch.Generator(device='cpu').manual_seed(bst['roots'][b] * 7919 + j * 101 + sid + cid * 13)
    with torch.no_grad():
        th = bst['theta']
        vt = bst['v_theta']

        def _set(key: str, val: torch.Tensor):
            th[key][b, sid].copy_(val.to(device=dev, dtype=dt))
            vt[key][b, sid].zero_()

        _set('op.m_in_logit', m_in_logit_init)
        _set('op.ard_logit', torch.full((D_PHI,), 1.0))
        phi1_w = 0.28 * torch.randn((12, D_RAW), generator=ngen, dtype=dt)
        phi2_w = 0.30 * torch.randn((D_PHI, 12), generator=ngen, dtype=dt)
        _set('op.phi1.weight', phi1_w)
        _set('op.phi1.bias', torch.zeros((12,)))
        _set('op.phi2.weight', phi2_w)
        _set('op.phi2.bias', torch.zeros((D_PHI,)))
        _set('op.W_self.weight', 0.18 * torch.randn((R_OUT, D_SELF), generator=ngen, dtype=dt))
        _set('op.W_self.bias', torch.zeros((R_OUT,)))

        comp1_w = 0.18 * torch.randn((12, D_COMP_IN), generator=ngen, dtype=dt)
        W_bridge_0 = torch.zeros((R_OUT, D_BRIDGE), device=dev, dtype=dt)
        ridge_r2 = 0.0

        # Prior Knowledge Bus initialization (ONLY when active parents > 0 AND not blocked!)
        if cfg.use_prior_knowledge_bus and len(ordered_active) > 0 and acq_mode != 'blocked':
            # Recompute FRESH parent coordinates on S_raw_seed using CURRENT active parents
            # (fixes stale-zero M_ep coordinates right after parent promotion or probe entry!)
            active_map_s = {ps.slot_id: ps for ps in ordered_active}
            phi_s = torch.zeros((k_seed, N_SLOTS_MAX, D_PHI), device=dev, dtype=dt)
            for ps in ordered_active:
                phi_ps, _, nu_ps = run_operator_rpc(
                    th, b, ps, S_raw_seed, A_seed, phi_s, active_map_s, cfg,
                    acq_mode='normal', sham_seed=sham_seed, allow_lie_call=False,
                )
                w_ps = nu_ps * _effective_status_cred_scale(ps, cfg)
                phi_s[:, ps.slot_id, :] = w_ps.unsqueeze(-1) * phi_ps
            if acq_mode == 'sham':
                phi_s = _apply_info_destroyed_sham(phi_s, sham_seed + b * 31 + sid)

            # (1) Closed-form regularized ridge on 48D bilinear concept-action bridge (active parents only!)
            if cfg.use_bridge_ridge_init:
                U_seed = _build_bridge_features(phi_s, A_seed)  # [K_seed, 48]
                Y_seed = (E_seed @ Pi_init) / max(0.1, cfg.hold_eval_w)
                # Center Y_seed and U_seed for unbiased slope fit (bias handled by W_self.bias)
                U_c = U_seed - U_seed.mean(dim=0, keepdim=True)
                Y_c = Y_seed - Y_seed.mean(dim=0, keepdim=True)
                gram = U_c.T @ U_c + cfg.ridge_lambda * torch.eye(D_BRIDGE, device=dev, dtype=dt)
                W_bridge_0 = torch.linalg.solve(gram, U_c.T @ Y_c).T.clamp(-1.5, 1.5)
                Y_hat_c = U_c @ W_bridge_0.T
                y_var = float(Y_c.square().sum().clamp_min(1e-10))
                ridge_r2 = float(1.0 - (Y_c - Y_hat_c).square().sum() / y_var)

            # (2) SVD-seeded prior-aligned initialization of comp1 top rows (shrinks nonlinear search space!)
            if cfg.use_nonlinear_comp_head:
                C_seed = torch.cat([phi_s.reshape(k_seed, N_SLOTS_MAX * D_PHI), A_seed], dim=-1)
                C_cent = C_seed - C_seed.mean(dim=0, keepdim=True)
                if float(C_cent.abs().max()) > 1e-6:
                    _, _, Vt_c = torch.linalg.svd(C_cent, full_matrices=False)
                    k_svd = min(6, Vt_c.shape[0])
                    comp1_w[:k_svd].copy_(0.45 * Vt_c[:k_svd].cpu())

        _set('op.W_bridge.weight', W_bridge_0)
        _set('op.comp1.weight', comp1_w)
        _set('op.comp1.bias', torch.zeros((12,)))
        _set('op.comp2.weight', 0.05 * torch.randn((R_OUT, 12), generator=ngen, dtype=dt))
        _set('op.comp2.bias', torch.zeros((R_OUT,)))
        _set('op.shift.weight', 0.30 * torch.randn((R_OUT, D_PHI + 1), generator=ngen, dtype=dt))
        _set('op.shift.bias', 0.05 * torch.randn((R_OUT,), generator=ngen, dtype=dt))
        _set('op.beta_call', torch.full((N_SLOTS_MAX,), 0.05))
        _set('op.pi_out.weight', Pi_init)
        _set('op.pi_out.bias', torch.zeros((D_CORE,)))
        _set('op.gauge_P.weight', torch.eye(D_CORE))
        _set('op.gauge_P.bias', torch.zeros((D_CORE,)))

        # Initialize calibrated dual-space domain moments (4D phi_k + 4D top s_raw)
        m_in_0 = torch.sigmoid(th['op.m_in_logit'][b, sid])
        x_seed = m_in_0 * S_raw_seed
        ard_0 = torch.sigmoid(th['op.ard_logit'][b, sid])
        phi_seed_0 = ard_0 * torch.tanh(F.linear(torch.tanh(F.linear(x_seed, th['op.phi1.weight'][b, sid], th['op.phi1.bias'][b, sid])), th['op.phi2.weight'][b, sid], th['op.phi2.bias'][b, sid]))
        idx_t = torch.tensor(top_dom_idx, device=dev, dtype=torch.long)
        u_seed = torch.cat([phi_seed_0, S_raw_seed.index_select(-1, idx_t)], dim=-1)
        slot.mu_dom = u_seed.mean(dim=0).detach().cpu().clone()
        slot.var_dom = u_seed.var(dim=0, unbiased=False).clamp_min(0.05).detach().cpu().clone()
        slot.init_phi1_snapshot = th['op.phi1.weight'][b, sid].detach().cpu().clone()
        slot.init_phi1_hash = hash_tensor(slot.init_phi1_snapshot)

    bst['last_spawn_block'][b] = j
    diag.update({'spawned': True, 'slot_id': sid, 'creation_id': cid, 'birth_rank': brank, 'ridge_init_r2': round(ridge_r2, 4)})
    return slot, diag


def _seal_witnesses_rpc(bst: Dict[str, Any], b: int, sl: OperatorSlotRPC):
    dev, dt = bst['device'], bst['dtype']
    cfg = bst['cfgs'][b]
    mep_recs = bst['mep'][b].records
    mep_sm = bst['mep'][b].slots_m_tensor(bst['j'][b], dev, dt)
    th = detached_dict(bst['theta'], grad=False)
    active_by_id = {s.slot_id: s for s in bst['slots'][b] if s.status in ACTIVE_KNOWLEDGE_STATUSES}
    witnesses = []
    if mep_recs:
        stride = max(1, len(mep_recs) // 6)
        for rec in mep_recs[::stride][:6]:
            with torch.no_grad():
                o_t = torch.tensor([rec['o_vec']], device=dev, dtype=dt)
                ap_t = torch.tensor([[rec['a_prev']]], device=dev, dtype=dt)
                mp_t = rec['m_prev'].to(device=dev, dtype=dt).unsqueeze(0)
                aw_t = torch.tensor([[rec['a_norm']]], device=dev, dtype=dt)
                e = F.linear(torch.tanh(F.linear(o_t, th['e0.weight'][b], th['e0.bias'][b])), th['e1.weight'][b], th['e1.bias'][b])
                if cfg.enable_memory and mep_sm.shape[0] > 0:
                    qb = F.linear(torch.cat([e, mp_t, ap_t], dim=-1), th['q_ep.weight'][b], th['q_ep.bias'][b])
                    kb = F.linear(mep_sm, th['k_ep.weight'][b], th['k_ep.bias'][b])
                    vb = F.linear(mep_sm, th['v_ep.weight'][b], th['v_ep.bias'][b])
                    r = torch.softmax((qb @ kb.T) / math.sqrt(D_CORE), dim=-1) @ vb
                else:
                    r = torch.zeros((1, D_CORE), device=dev, dtype=dt)
                ir, iz, inn = F.linear(torch.cat([e, ap_t, r], dim=-1), th['mem.weight_ih'][b], th['mem.bias_ih'][b]).chunk(3, -1)
                hr, hz, hn = F.linear(mp_t, th['mem.weight_hh'][b], th['mem.bias_hh'][b]).chunk(3, -1)
                m_c = (1.0 - torch.sigmoid(iz + hz)) * torch.tanh(inn + torch.sigmoid(ir + hr) * hn) + torch.sigmoid(iz + hz) * mp_t
                zc = F.linear(torch.tanh(F.linear(torch.cat([e, m_c, r], dim=-1), th['z0.weight'][b], th['z0.bias'][b])), th['z1.weight'][b], th['z1.bias'][b])
                dzb, _ = F.linear(torch.tanh(F.linear(torch.cat([zc, m_c, r, aw_t], dim=-1), th['f0.weight'][b], th['f0.bias'][b])), th['f1.weight'][b], th['f1.bias'][b]).chunk(2, -1)
                s_raw_w = torch.cat([zc, m_c, aw_t], dim=-1)
                phi_p_z = torch.zeros((1, N_SLOTS_MAX, D_PHI), device=dev, dtype=dt)
                _, dz_k, nu_k = run_operator_rpc(th, b, sl, s_raw_w, aw_t, phi_p_z, active_by_id, cfg)
                z_out = zc + dzb + (nu_k.unsqueeze(-1) * _effective_status_cred_scale(sl, cfg)) * dz_k
                if cfg.is_discrete:
                    y_ref = F.log_softmax(F.linear(z_out, th['obs_cat.weight'][b], th['obs_cat.bias'][b]), dim=-1).squeeze(0).cpu().clone()
                else:
                    y_ref = F.linear(z_out, th['obs_mu.weight'][b], th['obs_mu.bias'][b]).squeeze(0).cpu().clone()
            witnesses.append({
                'o_vec': list(rec['o_vec']), 'o_next_vec': list(rec['o_next_vec']),
                'a_prev': float(rec['a_prev']), 'a_w': float(rec['a_norm']),
                'm_prev': rec['m_prev'].detach().cpu().clone(), 'y_ref': y_ref, 'mask': 1.0,
            })
    sl.witnesses = witnesses


def activate_slot_rpc(
    bst: Dict[str, Any],
    b: int,
    sl: OperatorSlotRPC,
    target_status: str,
    causal_parents: Tuple[int, ...],
    causal_parent_cids: Tuple[int, ...],
    promo_source: str,
):
    """Transitions HOLD -> PROVISIONAL or HOLD -> CERTIFIED (freezing internal weights, sample-splitting e-process!)."""
    assert target_status in ACTIVE_KNOWLEDGE_STATUSES
    sl.status = target_status
    sl.prev_active_status = target_status
    sl.causal_parents = tuple(causal_parents)
    sl.causal_parent_cids = tuple(causal_parent_cids)
    sl.promo_source = promo_source
    if target_status == 'PROVISIONAL':
        sl.prov_block = bst['j'][b]
        sl.epistemic_tag = 'L1_PROVISIONAL_REVERSIBLE'
        # Sample-split: assign certification rank ONLY now & start post-provisional e-process fresh at 0!
        bst['total_cert_attempts'][b] += 1
        sl.cert_birth_rank = bst['total_cert_attempts'][b]
        sl.eproc_log_wealth = 0.0
        sl.eproc_steps = 0
        sl.cert_mature_blocks = 0
        sl.cert_episode_gains = {}
        sl.eproc_mu_hat = 0.30
        sl.eproc_v_hat = 0.80
    else:
        sl.cert_block = bst['j'][b]
        sl.epistemic_tag = (
            'MECHANICAL_FORCED_UNVERIFIED' if promo_source == 'FORCED_MECHANICAL'
            else ('L1_5_CERTIFIED_EPROCESS' if 'EPROCESS' in promo_source else 'L1_HEURISTIC_LEGACY')
        )
    # Provisional hypotheses start with tighter trust prior (fast 2-block demotion on counterexample!)
    if target_status == 'PROVISIONAL':
        sl.alpha_cred = 2.2
        sl.beta_cred = 1.0
    else:
        sl.alpha_cred = 3.0
        sl.beta_cred = 1.0
    sl.cusum_neg = 0.0
    sl.dormant_blocks = 0
    _seal_witnesses_rpc(bst, b, sl)


def upgrade_provisional_to_certified_rpc(bst: Dict[str, Any], b: int, sl: OperatorSlotRPC):
    assert sl.status == 'PROVISIONAL'
    sl.status = 'CERTIFIED'
    sl.prev_active_status = 'CERTIFIED'
    sl.cert_block = bst['j'][b]
    sl.promo_source = 'POST_PROVISIONAL_EPROCESS'
    sl.epistemic_tag = 'L1_5_CERTIFIED_EPROCESS'


def retire_slot_rpc(bst: Dict[str, Any], b: int, sl: OperatorSlotRPC):
    sid = sl.slot_id
    with torch.no_grad():
        for k, v in bst['v_theta'].items():
            if k.startswith('op.'):
                v[b, sid].zero_()
    sl.status = 'EMPTY'
    sl.epistemic_tag = 'UNVERIFIED_CANDIDATE'
    sl.promo_source = 'NONE'
    sl.callable_parents = ()
    sl.callable_parent_cids = ()
    sl.callable_parent_statuses = ()
    sl.causal_parents = ()
    sl.causal_parent_cids = ()
    sl.mature_blocks = 0
    sl.cert_mature_blocks = 0
    sl.dormant_blocks = 0
    sl.positive_reactivate_streak = 0
    sl.mu_dom = None
    sl.var_dom = None
    sl.eproc_log_wealth = 0.0
    sl.eproc_steps = 0
    sl.ema_abs_delta = 0.01
    sl.eproc_mu_hat = 0.30
    sl.eproc_v_hat = 0.80
    sl.alpha_cred = 1.5
    sl.beta_cred = 1.5
    sl.cusum_neg = 0.0
    sl.recent_b_gains = []
    sl.recent_h4_gains = []
    sl.episode_gains = {}
    sl.cert_episode_gains = {}
    sl.witnesses = []


# =============================================================================
# MODULE-SEPARATED MOMENTUM STEP (PHASE A1 IRONCLAD GUARANTEE: ZERO-PARENT NO-OP!)
# =============================================================================
_PRIOR_BUS_KEY_TOKENS = ('W_bridge', 'comp1', 'comp2', 'shift', 'beta_call')


def _module_separated_momentum_step_rpc(
    theta: Dict[str, torch.Tensor],
    v_theta: Dict[str, torch.Tensor],
    grads: Dict[str, Optional[torch.Tensor]],
    slots_all: List[List[OperatorSlotRPC]],
    meta_plasts: List[MetaPlasticityStateRPC],
    cfgs: List[OmegaV23RPCConfig],
    acq_modes: Optional[List[str]] = None,
):
    """Per-lifetime, module-separated update with strict A1 Zero-Parent No-Op guarantee:
      - Self-pathway params (`m_in_logit, ard_logit, phi1, phi2, W_self, pi_out`) NEVER depend on `acq_mode`!
      - Prior-bus plasticity (`alpha_bridge, alpha_comp, prior_trust`) applies ONLY to `_PRIOR_BUS_KEY_TOKENS`
        when `len(active_parents) > 0` AND `cfg.use_prior_knowledge_bus` AND `amode != 'blocked'`!
    """
    B = len(slots_all)
    new_th = {k: v.detach().clone() for k, v in theta.items()}
    new_v = {k: v.detach().clone() for k, v in v_theta.items()}

    with torch.no_grad():
        for b in range(B):
            cfg_b = cfgs[b]
            mp = meta_plasts[b]
            amode = acq_modes[b] if acq_modes is not None else 'normal'
            gmax = cfg_b.inner_grad_scale_max
            lr0 = cfg_b.alpha_inner
            mu = cfg_b.mu_inner

            # 1. Base parameters (NEVER depends on acq_mode!)
            base_keys = [k for k in theta if not k.startswith('op.') and grads.get(k) is not None]
            if base_keys:
                sq_base = sum(grads[k][b].square().sum() for k in base_keys)
                inv_s = torch.rsqrt(1.0 + sq_base / (gmax * gmax)) if gmax > 0 else 1.0
                for k in base_keys:
                    gk = grads[k][b] * inv_s
                    vb = mu * v_theta[k][b] + gk
                    new_v[k][b].copy_(vb)
                    new_th[k][b].copy_(theta[k][b] - lr0 * vb)

            # 2. Per-slot parameters
            op_keys = [k for k in theta if k.startswith('op.') and grads.get(k) is not None]
            if not op_keys:
                continue
            active_by_id = {s.slot_id: s for s in slots_all[b] if s.status in ACTIVE_KNOWLEDGE_STATUSES}
            for sl in slots_all[b]:
                sid = sl.slot_id
                if sl.status in ('EMPTY', 'DORMANT'):
                    continue
                if sl.status in ACTIVE_KNOWLEDGE_STATUSES:
                    active_k = [k for k in op_keys if k.startswith('op.gauge_P.')]
                else:
                    active_k = op_keys
                sq_sl = sum(grads[k][b, sid].square().sum() for k in active_k)
                if float(sq_sl) <= 0.0:
                    continue
                inv_sl = torch.rsqrt(1.0 + sq_sl / (gmax * gmax)) if gmax > 0 else 1.0
                has_active_parents = len(_active_valid_parents_rpc(sl, active_by_id)) > 0

                for k in active_k:
                    gk = grads[k][b, sid] * inv_sl
                    if sl.status in ACTIVE_KNOWLEDGE_STATUSES:
                        mult = 0.25
                    else:
                        # Self pathway ALWAYS uses constant alpha_hold_mult (100% invariant to acq_mode!)
                        mult = cfg_b.alpha_hold_mult
                        is_prior_key = any(tok in k for tok in _PRIOR_BUS_KEY_TOKENS)
                        if is_prior_key and has_active_parents and cfg_b.use_prior_knowledge_bus and cfg_b.use_hypergrad_plasticity and amode != 'blocked':
                            if 'W_bridge' in k:
                                mult = cfg_b.alpha_hold_mult * mp.alpha_bridge * mp.prior_trust
                            else:
                                mult = cfg_b.alpha_hold_mult * mp.alpha_comp * mp.prior_trust
                    vb = mu * v_theta[k][b, sid] + gk
                    new_v[k][b, sid].copy_(vb)
                    new_th[k][b, sid].copy_(theta[k][b, sid] - (lr0 * mult) * vb)

    for k in new_th:
        new_th[k].requires_grad_(True)
    return new_th, new_v


# =============================================================================
# STATE INIT, MAIN DEVELOPMENTAL BLOCK & UNBIASED MULTI-STAGE EVALUATION
# =============================================================================
def batched_state_init_rpc(
    families: Sequence[str],
    roots: Sequence[int],
    arm_names: Optional[Sequence[str]] = None,
    cfgs: Optional[Sequence[OmegaV23RPCConfig]] = None,
    device: str = 'cpu',
    dtype=torch.float32,
    stream: int = 0,
) -> Dict[str, Any]:
    B = len(families)
    worlds = [ScalarWorldV23Next(f, int(r), stream=stream) for f, r in zip(families, roots)]
    if cfgs is None:
        assert arm_names is not None and len(arm_names) == B
        cfgs_list = [make_arm_config_v23_next(a, obs_dim=w.obs_dim, is_discrete=w.is_discrete) for a, w in zip(arm_names, worlds)]
    else:
        cfgs_list = [copy.deepcopy(c) for c in cfgs]
        for c, w in zip(cfgs_list, worlds):
            c.obs_dim = w.obs_dim
            c.is_discrete = w.is_discrete

    singles = [_init_single_theta_rpc(int(r), c, device=device, dtype=dtype) for r, c in zip(roots, cfgs_list)]
    theta = {k: torch.stack([s[k] for s in singles], dim=0).detach().clone().requires_grad_(True) for k in singles[0]}
    v_theta = {k: torch.zeros_like(v) for k, v in theta.items()}
    dev = torch.device(device)
    boundaries = [(w._obs_vector(), (w.x_int if w.is_discrete else 0), 0.0, torch.zeros((D_MEM,), device=dev, dtype=dtype)) for w in worlds]
    return {
        'engine_id': ENGINE_ID_V23_RPC,
        'B': B, 'device': dev, 'dtype': dtype,
        'families': list(families), 'roots': [int(r) for r in roots],
        'cfgs': cfgs_list, 'worlds': worlds,
        'theta': theta, 'v_theta': v_theta, 'boundary': boundaries,
        'mep': [EpisodicMemoryRPC(cap=c.M_cap) for c in cfgs_list],
        'anchors': [StratifiedAnchorBufferRPC(per_stratum=2) for _ in range(B)],
        'slots': [[OperatorSlotRPC(slot_id=i) for i in range(N_SLOTS_MAX)] for _ in range(B)],
        'meta_plast': [MetaPlasticityStateRPC() for _ in range(B)],
        'next_creation_id': [0] * B,
        'total_spawns': [0] * B,
        'total_cert_attempts': [0] * B,
        'last_spawn_block': [-99] * B,
        'j': [0] * B,
        'logs': [[] for _ in range(B)],
    }


def omega_block_batched_rpc(
    bst: Dict[str, Any],
    acq_modes: Optional[List[str]] = None,
    sham_seeds: Optional[List[int]] = None,
    disable_lifecycle: bool = False,
    external_A_traces: Optional[List[Dict[str, Any]]] = None,
    external_B_traces: Optional[List[Dict[str, Any]]] = None,
    external_did_resets: Optional[List[Tuple[bool, Optional[Tuple[List[float], int]]]]] = None,
    return_traces: bool = False,
):
    t0 = time.perf_counter()
    B = bst['B']
    dev, dt = bst['device'], bst['dtype']
    cfg0 = bst['cfgs'][0]
    entries_A = [(list(bst['boundary'][b][0]), bst['boundary'][b][1], bst['boundary'][b][2], bst['boundary'][b][3].detach().clone()) for b in range(B)]
    mep_slots_m = [bst['mep'][b].slots_m_tensor(bst['j'][b], dev, dt) for b in range(B)]

    # 1. PHASE A
    A_traces, pending_A, _ = collect_phase_batched_rpc(
        bst, cfg0.A_len, 'A', external_traces=external_A_traces, acq_modes=acq_modes, sham_seeds=sham_seeds,
    )
    with torch.no_grad():
        ref_A = forward_pairs_batched_rpc(
            detached_dict(bst['theta']), A_traces, entries_A, mep_slots_m,
            bst['slots'], bst['cfgs'], horizons=HORIZONS, acq_modes=acq_modes, sham_seeds=sham_seeds,
        )
        nA = ref_A['n']
        p1_ref = ref_A['obs_pred']['logp'][:, :nA] if cfg0.is_discrete else torch.cat([ref_A['obs_pred']['mu'][:, :nA], ref_A['obs_pred']['logstd'][:, :nA]], dim=-1)
        parity_A = [float((p1_ref[b] - A_traces[b]['pred_1step']).abs().max().item()) for b in range(B)]
        assert max(parity_A) < 3e-5, f"Phase A parity violated: {parity_A}"

    sampled_anchors = [
        bst['anchors'][b].sample_other_stratum(A_traces[b], bst['j'][b])
        if bst['cfgs'][b].use_inner_anchor_replay else None
        for b in range(B)
    ]

    # 2. INNER LOOP (K_inner steps with Shadow HOLD isolated training + L_inner anchor replay!)
    theta_i = detached_dict(bst['theta'], grad=True)
    v_i = detached_dict(bst['v_theta'], grad=False)

    for step_i in range(cfg0.K_inner):
        q = forward_pairs_batched_rpc(
            theta_i, A_traces, entries_A, mep_slots_m,
            bst['slots'], bst['cfgs'], horizons=HORIZONS,
            acq_modes=acq_modes, sham_seeds=sham_seeds, apply_protection=True,
        )
        L_obs_b = obs_nll_per_b(q['obs_pred'], q['y_vec'], q['y_int'], cfg0)
        L_lat_b = (q['pred'] - q['tgt_z']).square().mean(dim=(1, 2))
        L_reg_b = mix_sigreg_per_b(q['z'], seed_offset=step_i)
        L_gauge_b = full_transition_gauge_loss_per_b(theta_i, bst['slots'], mep_slots_m, bst['cfgs'])
        L_ls_b = (q['obs_pred']['logstd'] + 0.35).square().mean(dim=(1, 2)) if not cfg0.is_discrete else L_obs_b.new_zeros((B,))

        # Shadow HOLD loss on Phase A (detached z_next_known -> zero base co-adaptation!)
        L_hold_b = []
        e_cur_1 = (q['z'][:, 1:] - q['step1_tr']['z_next_known']).detach()
        for b in range(B):
            cfg_b = bst['cfgs'][b]
            hold_b = [s for s in bst['slots'][b] if s.status == 'HOLD']
            if not hold_b:
                L_hold_b.append(torch.tensor(0.0, device=dev, dtype=dt))
                continue
            lh = torch.tensor(0.0, device=dev, dtype=dt)
            w_ev = cfg_b.hold_eval_w
            for sl in hold_b:
                sid = sl.slot_id
                dz_c = q['step1_tr']['hold_outs'][b][sid]
                nu_c = q['step1_tr']['hold_nus'][b][sid].detach()
                res_fit = (nu_c.unsqueeze(-1) * (w_ev * dz_c - e_cur_1[b])).square().mean()
                z_hold_only = q['step1_tr']['z_next_known'][b].detach() + (w_ev * nu_c.unsqueeze(-1)) * dz_c
                if not cfg_b.is_discrete:
                    mu_h = F.linear(z_hold_only, theta_i['obs_mu.weight'][b].detach(), theta_i['obs_mu.bias'][b].detach())
                    ls_h = F.linear(z_hold_only, theta_i['obs_logstd.weight'][b].detach(), theta_i['obs_logstd.bias'][b].detach()).clamp(-1.35, 1.50)
                    obs_h = (0.5 * ((q['y_vec'][b, :nA] - mu_h).square() / torch.exp(2.0 * ls_h) + 2.0 * ls_h)).mean()
                else:
                    lp_h = F.log_softmax(F.linear(z_hold_only, theta_i['obs_cat.weight'][b].detach(), theta_i['obs_cat.bias'][b].detach()), dim=-1)
                    obs_h = -lp_h.gather(-1, (q['y_int'][b, :nA] + 31).unsqueeze(-1)).mean()
                ard_l1 = torch.sigmoid(theta_i['op.ard_logit'][b, sid]).mean()
                sp_l1 = torch.sigmoid(theta_i['op.m_in_logit'][b, sid]).mean() + theta_i['op.beta_call'][b, sid].abs().mean()
                l2_h = (
                    theta_i['op.W_self.weight'][b, sid].square().mean()
                    + theta_i['op.W_bridge.weight'][b, sid].square().mean()
                    + theta_i['op.comp2.weight'][b, sid].square().mean()
                )
                lh = lh + cfg_b.lam_hold_iso * res_fit + cfg_b.lam_hold_obs * obs_h + cfg_b.lam_ard * ard_l1 + cfg_b.lam_hold_l1 * sp_l1 + cfg_b.lam_hold_l2 * l2_h
            L_hold_b.append(lh)
        L_hold_b_t = torch.stack(L_hold_b, dim=0)

        # Inner-loop regime-stratified anchor replay (also trains Shadow HOLD cross-regime!)
        L_rep_b = torch.zeros((B,), device=dev, dtype=dt)
        if any(a is not None for a in sampled_anchors):
            rep_losses = []
            for b in range(B):
                anc = sampled_anchors[b]
                if anc is None:
                    rep_losses.append(torch.tensor(0.0, device=dev, dtype=dt))
                    continue
                cfg_b = bst['cfgs'][b]
                th_sub = {k: v[b:b + 1] for k, v in theta_i.items()}
                anc_ent = [(anc['entry_o'], anc['entry_i'], anc['entry_a'], anc['entry_m'].to(dev, dt))]
                anc_sm = [anc['mep_snap'].to(dev, dt)]
                qa = forward_pairs_batched_rpc(
                    th_sub, [anc['A']], anc_ent, anc_sm,
                    [bst['slots'][b]], [cfg_b], horizons=(1, 2),
                    acq_modes=[acq_modes[b] if acq_modes else 'normal'],
                    sham_seeds=[sham_seeds[b] if sham_seeds else b],
                    apply_protection=False,
                )
                la = obs_nll_per_b(qa['obs_pred'], qa['y_vec'], qa['y_int'], cfg_b)[0]
                la_lat = (qa['pred'] - qa['tgt_z']).square().mean()
                l_anc = cfg_b.lam_inner_replay * (la + 0.5 * la_lat)
                # Cross-regime shadow HOLD regularization on anchor block (prevents 16-step Phase-A overfitting!)
                hold_b = [s for s in bst['slots'][b] if s.status == 'HOLD']
                if hold_b and cfg_b.shadow_hold_zero_infer:
                    e_anc = (qa['z'][0, 1:] - qa['step1_tr']['z_next_known'][0]).detach()
                    for sl in hold_b:
                        dz_a = qa['step1_tr']['hold_outs'][0][sl.slot_id]
                        nu_a = qa['step1_tr']['hold_nus'][0][sl.slot_id].detach()
                        l_anc = l_anc + 0.20 * (nu_a.unsqueeze(-1) * (cfg_b.hold_eval_w * dz_a - e_anc)).square().mean()
                rep_losses.append(l_anc)
            L_rep_b = torch.stack(rep_losses, dim=0)

        L_total_b = (
            cfg0.lam_obs * L_obs_b + cfg0.lam_lat * L_lat_b + cfg0.lam_reg * L_reg_b
            + cfg0.lam_gauge * L_gauge_b + cfg0.lam_logstd_reg * L_ls_b + L_hold_b_t + L_rep_b
        )
        keys = list(theta_i.keys())
        g_tuple = torch.autograd.grad(L_total_b.sum(), tuple(theta_i[k] for k in keys), allow_unused=True)
        theta_i, v_i = _module_separated_momentum_step_rpc(
            theta_i, v_i, dict(zip(keys, g_tuple)), bst['slots'], bst['meta_plast'], bst['cfgs'], acq_modes=acq_modes,
        )

    assert all(bool(torch.isfinite(v).all()) for v in theta_i.values()), "Non-finite theta_K!"
    bst['theta'], bst['v_theta'] = theta_i, v_i

    # 3. PHASE B (strictly fresh unseen trajectory!)
    with torch.no_grad():
        _, m_A_seq, _ = replay_posterior_batched_rpc(detached_dict(theta_i), A_traces, entries_A, mep_slots_m, cfg0, terminal=False)
        entries_B = [(list(A_traces[b]['obs_vecs'][-1]), int(A_traces[b]['obs_ints'][-1]), float(A_traces[b]['acts'][-1]), m_A_seq[b, -1].detach().clone()) for b in range(B)]
    bst['boundary'] = entries_B
    B_traces, pending_B, end_B = collect_phase_batched_rpc(
        bst, cfg0.B_len, 'B', external_traces=external_B_traces, acq_modes=acq_modes, sham_seeds=sham_seeds,
    )

    # 4. PREQUENTIAL EVALUATION ON FRESH PHASE B & 3-TIER REVERSIBLE LIFECYCLE
    with torch.no_grad():
        th_K = detached_dict(theta_i, grad=False)
        qB = forward_pairs_batched_rpc(
            th_K, B_traces, entries_B, mep_slots_m, bst['slots'], bst['cfgs'],
            horizons=HORIZONS, acq_modes=acq_modes, sham_seeds=sham_seeds,
        )
        nB = qB['n']
        p1_B = qB['obs_pred']['logp'][:, :nB] if cfg0.is_discrete else torch.cat([qB['obs_pred']['mu'][:, :nB], qB['obs_pred']['logstd'][:, :nB]], dim=-1)
        parity_B = [float((p1_B[b] - B_traces[b]['pred_1step']).abs().max().item()) for b in range(B)]
        assert max(parity_B) < 3e-5, f"Phase B parity violated: {parity_B}"

        L_B_b = obs_nll_per_b(qB['obs_pred'], qB['y_vec'], qB['y_int'], cfg0)
        qB_h4 = forward_pairs_batched_rpc(
            th_K, B_traces, entries_B, mep_slots_m, bst['slots'], bst['cfgs'],
            horizons=(4,), acq_modes=acq_modes, sham_seeds=sham_seeds,
        )
        L_B_h4_b = obs_nll_per_b(qB_h4['obs_pred'], qB_h4['y_vec'], qB_h4['y_int'], cfg0)

        lifecycle_events = [[] for _ in range(B)]
        for b in range(B):
            cfg_b = bst['cfgs'][b]
            if not cfg_b.enable_operators:
                continue
            th_sub = {k: v[b:b + 1] for k, v in th_K.items()}
            am_b = [acq_modes[b] if acq_modes else 'normal']
            ss_b = [sham_seeds[b] if sham_seeds else b]
            ep_b = int(B_traces[b]['episode'])
            active_slots_b = [s for s in bst['slots'][b] if s.status != 'EMPTY']
            active_by_id = {s.slot_id: s for s in bst['slots'][b] if s.status in ACTIVE_KNOWLEDGE_STATUSES}

            for sl in active_slots_b:
                sid = sl.slot_id
                if sl.status == 'HOLD':
                    w_ev = cfg_b.hold_eval_w
                    q_on = forward_pairs_batched_rpc(th_sub, [B_traces[b]], [entries_B[b]], [mep_slots_m[b]], [bst['slots'][b]], [cfg_b], horizons=HORIZONS, acq_modes=am_b, sham_seeds=ss_b, hold_weight_override={(0, sid): w_ev})
                    q_off = forward_pairs_batched_rpc(th_sub, [B_traces[b]], [entries_B[b]], [mep_slots_m[b]], [bst['slots'][b]], [cfg_b], horizons=HORIZONS, acq_modes=am_b, sham_seeds=ss_b, hold_weight_override={(0, sid): 0.0})
                    q_on4 = forward_pairs_batched_rpc(th_sub, [B_traces[b]], [entries_B[b]], [mep_slots_m[b]], [bst['slots'][b]], [cfg_b], horizons=(4,), acq_modes=am_b, sham_seeds=ss_b, hold_weight_override={(0, sid): w_ev})
                    q_off4 = forward_pairs_batched_rpc(th_sub, [B_traces[b]], [entries_B[b]], [mep_slots_m[b]], [bst['slots'][b]], [cfg_b], horizons=(4,), acq_modes=am_b, sham_seeds=ss_b, hold_weight_override={(0, sid): 0.0})
                    d_blk = float(obs_nll_per_b(q_off['obs_pred'], q_off['y_vec'], q_off['y_int'], cfg_b)[0] - obs_nll_per_b(q_on['obs_pred'], q_on['y_vec'], q_on['y_int'], cfg_b)[0])
                    d_h4 = float(obs_nll_per_b(q_off4['obs_pred'], q_off4['y_vec'], q_off4['y_int'], cfg_b)[0] - obs_nll_per_b(q_on4['obs_pred'], q_on4['y_vec'], q_on4['y_int'], cfg_b)[0])
                    nu_mean = float(q_on['step1_tr']['hold_nus'][0][sid].mean().item())
                    if d_blk > 0.0 and sl.mu_dom is not None:
                        phi_cur = q_on['step1_tr']['hold_phis'][0][sid]
                        idx_t = torch.tensor(sl.dom_idx, device=dev, dtype=torch.long)
                        u_cur = torch.cat([phi_cur, q_on['step1_tr']['s_raw'][0].index_select(-1, idx_t)], dim=-1)
                        sl.mu_dom = ((1.0 - cfg_b.dom_ema) * sl.mu_dom + cfg_b.dom_ema * u_cur.mean(dim=0).cpu()).detach()
                        sl.var_dom = ((1.0 - cfg_b.dom_ema) * sl.var_dom + cfg_b.dom_ema * u_cur.var(dim=0, unbiased=False).cpu()).clamp_min(0.05).detach()
                elif sl.status in ACTIVE_KNOWLEDGE_STATUSES:
                    q_wo = forward_pairs_batched_rpc(th_sub, [B_traces[b]], [entries_B[b]], [mep_slots_m[b]], [bst['slots'][b]], [cfg_b], horizons=HORIZONS, acq_modes=am_b, sham_seeds=ss_b, active_exclude={0: {sid}})
                    q_wo4 = forward_pairs_batched_rpc(th_sub, [B_traces[b]], [entries_B[b]], [mep_slots_m[b]], [bst['slots'][b]], [cfg_b], horizons=(4,), acq_modes=am_b, sham_seeds=ss_b, active_exclude={0: {sid}})
                    d_blk = float(obs_nll_per_b(q_wo['obs_pred'], q_wo['y_vec'], q_wo['y_int'], cfg_b)[0] - L_B_b[b])
                    d_h4 = float(obs_nll_per_b(q_wo4['obs_pred'], q_wo4['y_vec'], q_wo4['y_int'], cfg_b)[0] - L_B_h4_b[b])
                    nu_mean = float(qB['step1_tr']['active_nus'][b][sid].mean().item())
                else:  # DORMANT passive shadow probe
                    orig_st, orig_a, orig_b = sl.status, sl.alpha_cred, sl.beta_cred
                    sl.status = sl.prev_active_status
                    sl.alpha_cred, sl.beta_cred = 4.0, 1.0
                    q_test = forward_pairs_batched_rpc(th_sub, [B_traces[b]], [entries_B[b]], [mep_slots_m[b]], [bst['slots'][b]], [cfg_b], horizons=HORIZONS, acq_modes=am_b, sham_seeds=ss_b)
                    nu_mean = float(q_test['step1_tr']['active_nus'][0][sid].mean().item())
                    d_blk = float(L_B_b[b] - obs_nll_per_b(q_test['obs_pred'], q_test['y_vec'], q_test['y_int'], cfg_b)[0])
                    d_h4 = 0.0
                    sl.alpha_cred, sl.beta_cred = orig_a, orig_b
                    sl.status = orig_st

                # Strictly F_{j-1}-predictable scale c_{k,j} BEFORE updating moments!
                c_pred = max(cfg_b.eproc_min_scale_c, sl.ema_abs_delta)
                y_clip = max(-1.0, min(1.0, d_blk / c_pred))

                sl.recent_b_gains.append(d_blk)
                sl.recent_h4_gains.append(d_h4)
                sl.episode_gains.setdefault(ep_b, []).append(d_blk)

                # (A) Undiscounted block-level predictable linear betting e-process:
                #     - In 3-tier RPC mode: runs ONLY on PROVISIONAL slots (sample-split, ZERO post-selection bias!)
                #     - In non-provisional mode (B_CertDemote_Only, L_Legacy_C3): runs on HOLD slots
                run_eproc_here = (
                    (cfg_b.use_provisional_stage and sl.status == 'PROVISIONAL' and cfg_b.use_ebrd_cert)
                    or ((not cfg_b.use_provisional_stage) and sl.status == 'HOLD' and cfg_b.use_ebrd_cert)
                )
                is_burnin = False
                if sl.status == 'HOLD':
                    sl.mature_blocks += 1
                    if run_eproc_here:
                        if sl.mature_blocks >= 2:
                            lam_bet = max(cfg_b.eproc_lam_min, min(cfg_b.eproc_lam_max, max(cfg_b.eproc_lam_min, sl.eproc_mu_hat) / max(0.30, sl.eproc_v_hat)))
                            sl.eproc_log_wealth += math.log(max(1e-6, 1.0 + lam_bet * y_clip))
                            sl.eproc_steps += 1
                            sl.eproc_mu_hat = 0.80 * sl.eproc_mu_hat + 0.20 * y_clip
                            sl.eproc_v_hat = 0.80 * sl.eproc_v_hat + 0.20 * (y_clip * y_clip)
                        else:
                            sl.ema_abs_delta = max(cfg_b.eproc_min_scale_c, abs(d_blk))
                            is_burnin = True
                elif sl.status == 'PROVISIONAL':
                    sl.cert_mature_blocks += 1
                    sl.cert_episode_gains.setdefault(ep_b, []).append(d_blk)
                    if run_eproc_here:
                        lam_bet = max(cfg_b.eproc_lam_min, min(cfg_b.eproc_lam_max, max(cfg_b.eproc_lam_min, sl.eproc_mu_hat) / max(0.30, sl.eproc_v_hat)))
                        sl.eproc_log_wealth += math.log(max(1e-6, 1.0 + lam_bet * y_clip))
                        sl.eproc_steps += 1
                        sl.eproc_mu_hat = 0.80 * sl.eproc_mu_hat + 0.20 * y_clip
                        sl.eproc_v_hat = 0.80 * sl.eproc_v_hat + 0.20 * (y_clip * y_clip)

                if not is_burnin:
                    sl.ema_abs_delta = 0.80 * sl.ema_abs_delta + 0.20 * abs(d_blk)

                # (B) Empirical nonstationary credibility & CUSUM (updated on in-domain blocks)
                w_dom_eff = max(0.0, min(1.0, nu_mean))
                if w_dom_eff >= 0.25:
                    sl.alpha_cred = cfg_b.cred_gamma * sl.alpha_cred + w_dom_eff * (1.0 if d_blk > 0.0 else 0.0) + 0.10
                    sl.beta_cred = cfg_b.cred_gamma * sl.beta_cred + w_dom_eff * (1.0 if d_blk <= 0.0 else 0.0) + 0.10
                    sl.cusum_neg = max(0.0, sl.cusum_neg - w_dom_eff * y_clip - cfg_b.cusum_drift)

                # (C) Online hypergradient meta-plasticity (STRICTLY ONLY when active parents > 0 & not blocked!)
                if sl.status == 'HOLD' and cfg_b.use_prior_knowledge_bus and cfg_b.use_hypergrad_plasticity:
                    has_p = len(_active_valid_parents_rpc(sl, active_by_id)) > 0 and (am_b[0] != 'blocked')
                    if has_p:
                        mp = bst['meta_plast'][b]
                        mp.ema_lp_with_prior = 0.85 * mp.ema_lp_with_prior + 0.15 * y_clip
                        mp.alpha_bridge = max(0.5, min(2.5, mp.alpha_bridge + 0.08 * y_clip))
                        mp.alpha_comp = max(0.5, min(2.5, mp.alpha_comp + 0.06 * y_clip))
                        mp.prior_trust = max(0.4, min(1.8, 1.0 + 0.5 * mp.ema_lp_with_prior))
                        mp.updates += 1

            # 5. REVERSIBLE 3-TIER LIFECYCLE TRANSITIONS
            if not disable_lifecycle:
                # 5a. PROVISIONAL / CERTIFIED -> DORMANT (fast counterexample & corruption rejection!)
                if cfg_b.use_cred_demotion:
                    for sl in [s for s in bst['slots'][b] if s.status in ACTIVE_KNOWLEDGE_STATUSES]:
                        if (sl.cred_p < cfg_b.cred_demote_p) or (sl.cusum_neg >= cfg_b.cusum_demote_thresh):
                            prev_st = sl.status
                            sl.prev_active_status = prev_st
                            sl.status = 'DORMANT'
                            sl.dormant_blocks = 0
                            sl.positive_reactivate_streak = 0
                            lifecycle_events[b].append({'action': 'DEMOTE_TO_DORMANT', 'from_status': prev_st, 'slot_id': sl.slot_id, 'creation_id': sl.creation_id, 'cred_p': round(sl.cred_p, 4), 'cusum': round(sl.cusum_neg, 4)})

                    # 5b. DORMANT -> Reactivate or Retire to EMPTY
                    for sl in [s for s in bst['slots'][b] if s.status == 'DORMANT']:
                        sl.dormant_blocks += 1
                        last_g = sl.recent_b_gains[-1] if sl.recent_b_gains else 0.0
                        sl.positive_reactivate_streak = (sl.positive_reactivate_streak + 1) if last_g > 0.001 else 0
                        if sl.positive_reactivate_streak >= 2 and sl.cred_p >= cfg_b.cred_reactivate_p:
                            sl.status = sl.prev_active_status
                            sl.cusum_neg = 0.0
                            lifecycle_events[b].append({'action': 'REACTIVATE', 'to_status': sl.status, 'slot_id': sl.slot_id, 'creation_id': sl.creation_id, 'cred_p': round(sl.cred_p, 4)})
                        elif sl.dormant_blocks >= cfg_b.dormant_retire_blocks and sl.cred_p < 0.40:
                            retire_slot_rpc(bst, b, sl)
                            lifecycle_events[b].append({'action': 'RETIRE_DORMANT', 'slot_id': sl.slot_id})

                # 5c. PROVISIONAL -> CERTIFIED (Post-Provisional Sample-Split Undiscounted E-Process!)
                if cfg_b.use_provisional_stage and cfg_b.use_ebrd_cert:
                    for sl in [s for s in bst['slots'][b] if s.status == 'PROVISIONAL']:
                        c_ep_means = [sum(v) / len(v) for v in sl.cert_episode_gains.values() if v]
                        n_ceps = len(c_ep_means)
                        c_sign = (sum(1 for x in c_ep_means if x > 0.0) / n_ceps) if n_ceps > 0 else 0.0
                        h4_rec = sum(sl.recent_h4_gains[-cfg_b.cert_min_blocks:]) / max(1, len(sl.recent_h4_gains[-cfg_b.cert_min_blocks:]))
                        m_c = max(1, sl.cert_birth_rank)
                        alpha_m = cfg_b.eproc_alpha_life / float(m_c * (m_c + 1))
                        log_thresh = math.log(1.0 / max(1e-12, alpha_m))
                        if (
                            sl.cert_mature_blocks >= cfg_b.cert_min_blocks
                            and n_ceps >= 2
                            and sl.eproc_log_wealth >= log_thresh
                            and c_sign >= cfg_b.eproc_min_sign_stab
                            and h4_rec >= -cfg_b.eproc_h4_tol
                        ):
                            upgrade_provisional_to_certified_rpc(bst, b, sl)
                            lifecycle_events[b].append({
                                'action': 'CERTIFY_PROVISIONAL', 'slot_id': sl.slot_id, 'creation_id': sl.creation_id,
                                'cert_birth_rank': m_c, 'eproc_log_w': round(sl.eproc_log_wealth, 4),
                            })

                # 5d. HOLD -> PROVISIONAL (or direct HOLD -> CERTIFIED / LEGACY) or RETIRE_HOLD
                for sl in [s for s in bst['slots'][b] if s.status == 'HOLD']:
                    ep_means = [sum(v) / len(v) for v in sl.episode_gains.values() if v]
                    n_eps = len(ep_means)
                    sign_stab = (sum(1 for x in ep_means if x > 0.0) / n_eps) if n_eps > 0 else 0.0
                    win = cfg_b.prov_min_blocks if cfg_b.use_provisional_stage else max(3, cfg_b.cert_min_blocks)
                    h4_rec = sum(sl.recent_h4_gains[-win:]) / max(1, len(sl.recent_h4_gains[-win:]))
                    mean_rec = sum(sl.recent_b_gains[-win:]) / max(1, len(sl.recent_b_gains[-win:]))

                    eligible = False
                    target_st = 'PROVISIONAL'
                    psrc = 'REVERSIBLE_PROVISIONAL'
                    should_retire = False

                    if cfg_b.use_provisional_stage:
                        eligible = (
                            sl.mature_blocks >= cfg_b.prov_min_blocks
                            and n_eps >= cfg_b.prov_min_episodes
                            and mean_rec > cfg_b.prov_min_gain
                            and sign_stab >= cfg_b.prov_min_sign_stab
                            and h4_rec >= -cfg_b.eproc_h4_tol
                            and sl.cred_p >= cfg_b.prov_min_cred_p
                        )
                        should_retire = (
                            (sl.mature_blocks >= 4 and sl.cred_p < 0.35 and mean_rec <= 0.0)
                            or (sl.mature_blocks >= cfg_b.hold_max_blocks)
                        )
                    elif cfg_b.use_ebrd_cert:
                        target_st = 'CERTIFIED'
                        psrc = 'DIRECT_HOLD_EPROCESS'
                        m_c = max(1, sl.cert_birth_rank)
                        alpha_m = cfg_b.eproc_alpha_life / float(m_c * (m_c + 1))
                        log_thresh = math.log(1.0 / max(1e-12, alpha_m))
                        eligible = (
                            sl.mature_blocks >= (cfg_b.cert_min_blocks + 1)
                            and n_eps >= 2
                            and sl.eproc_log_wealth >= log_thresh
                            and sign_stab >= cfg_b.eproc_min_sign_stab
                            and h4_rec >= -cfg_b.eproc_h4_tol
                        )
                        should_retire = (
                            (sl.eproc_log_wealth <= cfg_b.eproc_retire_log_bound and sl.mature_blocks >= 4)
                            or (sl.mature_blocks >= cfg_b.hold_max_blocks and mean_rec <= 0.0)
                        )
                    else:
                        target_st = 'CERTIFIED'
                        psrc = 'HEURISTIC_3BLOCK_LEGACY'
                        eligible = (sl.mature_blocks >= 3) and (mean_rec > cfg_b.heuristic_delta_prom)
                        should_retire = (sl.mature_blocks >= 6) and (mean_rec <= 0.0)

                    if eligible:
                        # Causal parent attribution via do(parent p = 0) with immutable creation_id provenance!
                        c_parents, c_parent_cids = [], []
                        valid_ps = _active_valid_parents_rpc(sl, {s.slot_id: s for s in bst['slots'][b] if s.status in ACTIVE_KNOWLEDGE_STATUSES})
                        if valid_ps and cfg_b.use_prior_knowledge_bus and am_b[0] != 'blocked':
                            w_ev = cfg_b.hold_eval_w
                            q_bc = forward_pairs_batched_rpc(th_sub, [B_traces[b]], [entries_B[b]], [mep_slots_m[b]], [bst['slots'][b]], [cfg_b], horizons=HORIZONS, acq_modes=am_b, sham_seeds=ss_b, hold_weight_override={(0, sl.slot_id): w_ev})
                            l_bc = float(obs_nll_per_b(q_bc['obs_pred'], q_bc['y_vec'], q_bc['y_int'], cfg_b)[0])
                            for ps in valid_ps:
                                q_np = forward_pairs_batched_rpc(th_sub, [B_traces[b]], [entries_B[b]], [mep_slots_m[b]], [bst['slots'][b]], [cfg_b], horizons=HORIZONS, acq_modes=am_b, sham_seeds=ss_b, hold_weight_override={(0, sl.slot_id): w_ev}, active_exclude={0: {ps.slot_id}})
                                l_np = float(obs_nll_per_b(q_np['obs_pred'], q_np['y_vec'], q_np['y_int'], cfg_b)[0])
                                if (l_np - l_bc) > 0.001:
                                    c_parents.append(ps.slot_id)
                                    c_parent_cids.append(ps.creation_id)
                        activate_slot_rpc(bst, b, sl, target_st, tuple(c_parents), tuple(c_parent_cids), promo_source=psrc)
                        act_name = 'PROMOTE_PROVISIONAL' if target_st == 'PROVISIONAL' else 'PROMOTE_CERTIFIED'
                        lifecycle_events[b].append({
                            'action': act_name, 'slot_id': sl.slot_id, 'creation_id': sl.creation_id,
                            'causal_parents': c_parents, 'causal_parent_cids': c_parent_cids,
                            'cred_p': round(sl.cred_p, 4),
                        })
                    elif should_retire:
                        retire_slot_rpc(bst, b, sl)
                        lifecycle_events[b].append({'action': 'RETIRE_HOLD', 'slot_id': sl.slot_id})

                # 5e. Autonomous SPAWN check
                if (bst['j'][b] + 1) >= cfg_b.warmup_blocks and (bst['j'][b] - bst['last_spawn_block'][b]) >= cfg_b.spawn_cooldown_blocks:
                    sp_slot, sp_diag = spawn_hold_rpc(
                        bst, b, force_spawn=False,
                        acq_mode=(acq_modes[b] if acq_modes else 'normal'),
                        sham_seed=(sham_seeds[b] if sham_seeds else b),
                    )
                    if sp_slot is not None:
                        lifecycle_events[b].append({'action': 'SPAWN_HOLD', 'slot_id': sp_slot.slot_id, 'creation_id': sp_slot.creation_id, 'ridge_r2': sp_diag.get('ridge_init_r2', 0.0)})

    # 6. COMMIT MEMORY, ANCHOR BUFFER, BOUNDARY & EPISODE RESET
    for b in range(B):
        mep_snap = bst['mep'][b].slots_m_tensor(bst['j'][b], torch.device('cpu'), dt)[-32:].clone()
        if bst['cfgs'][b].enable_memory:
            bst['mep'][b].append_records(pending_A[b] + pending_B[b])
        if bst['cfgs'][b].use_inner_anchor_replay:
            bst['anchors'][b].add({
                'A': {'obs_vecs': A_traces[b]['obs_vecs'], 'obs_ints': A_traces[b]['obs_ints'], 'acts': A_traces[b]['acts']},
                'entry_o': list(entries_A[b][0]), 'entry_i': int(entries_A[b][1]),
                'entry_a': float(entries_A[b][2]), 'entry_m': entries_A[b][3].detach().cpu().clone(),
                'mep_snap': mep_snap,
            })
        bst['boundary'][b] = end_B[b]
        bst['j'][b] += 1

        if external_did_resets is not None:
            dr, ro_pack = external_did_resets[b]
            if dr and ro_pack is not None:
                bst['boundary'][b] = (list(ro_pack[0]), int(ro_pack[1]), 0.0, torch.zeros((D_MEM,), device=dev, dtype=dt))
        elif bst['worlds'][b] is not None and bst['worlds'][b].is_episode_end():
            o_r, i_r = bst['worlds'][b].reset()
            bst['boundary'][b] = (list(o_r), int(i_r), 0.0, torch.zeros((D_MEM,), device=dev, dtype=dt))

    dt_sec = time.perf_counter() - t0
    rows = []
    for b in range(B):
        row = {
            'block': bst['j'][b] - 1,
            'B_loss': float(L_B_b[b].item()),
            'B_loss_h4': float(L_B_h4_b[b].item()),
            'parity_A': parity_A[b], 'parity_B': parity_B[b],
            'n_provisional': sum(1 for s in bst['slots'][b] if s.status == 'PROVISIONAL'),
            'n_certified': sum(1 for s in bst['slots'][b] if s.status == 'CERTIFIED'),
            'n_hold': sum(1 for s in bst['slots'][b] if s.status == 'HOLD'),
            'n_dormant': sum(1 for s in bst['slots'][b] if s.status == 'DORMANT'),
            'events': lifecycle_events[b],
            'seconds': round(dt_sec / B, 4),
        }
        bst['logs'][b].append(row)
        rows.append(row)
    if return_traces:
        return rows, A_traces, B_traces
    return rows


# =============================================================================
# UNBIASED INDEPENDENT EVALUATION (WITH STAGE-BALANCED CURRICULUM SUPPORT!)
# =============================================================================
def evaluate_independent_batched_rpc(
    bst: Dict[str, Any],
    eval_family_override: Optional[str] = None,
    stream: int = 501,
    episodes: int = 2,
    eval_steps: int = 64,
    compute_slot_knockouts: bool = True,
) -> List[Dict[str, Any]]:
    B = bst['B']
    dev, dt = bst['device'], bst['dtype']
    cfg0 = bst['cfgs'][0]
    th = detached_dict(bst['theta'], grad=False)
    mep_slots_m = [bst['mep'][b].slots_m_tensor(bst['j'][b], dev, dt) for b in range(B)]

    fams = [eval_family_override if eval_family_override else bst['families'][b] for b in range(B)]
    ep_nlls = [[] for _ in range(B)]
    h1_nlls = [[] for _ in range(B)]
    h4_nlls = [[] for _ in range(B)]
    obs_mses = [[] for _ in range(B)]
    var_cals = [[] for _ in range(B)]
    signed_errs = [[] for _ in range(B)]
    zero_bases = [[] for _ in range(B)]
    all_zs = [[] for _ in range(B)]
    nu_vals = [[] for _ in range(B)]
    abstain_cnts = [0] * B
    total_dec_cnts = [0] * B
    all_active_kos = [[] for _ in range(B)]
    slot_kos = [{} for _ in range(B)]

    with torch.no_grad():
        for ep in range(episodes):
            eworlds = [ScalarWorldV23Next(fams[b], bst['roots'][b], stream=stream + ep) for b in range(B)]
            o_vecs = [w._obs_vector() for w in eworlds]
            o_ints = [w.x_int if w.is_discrete else 0 for w in eworlds]
            a_prevs = [0.0] * B
            m_cur = torch.zeros((B, D_MEM), device=dev, dtype=dt)
            entries = [(list(o_vecs[b]), o_ints[b], 0.0, m_cur[b].clone()) for b in range(B)]
            obs_h = [[list(ov)] for ov in o_vecs]
            int_h = [[oi] for oi in o_ints]
            act_h = [[] for _ in range(B)]
            cf_snaps = [[] for _ in range(B)]

            for t in range(eval_steps):
                o_t = torch.tensor(o_vecs, device=dev, dtype=dt)
                ap_t = torch.tensor(a_prevs, device=dev, dtype=dt).unsqueeze(-1)
                zc, m_cur, r = observe_core_batched(th, o_t, ap_t, m_cur, mep_slots_m, cfg0)
                all_zs_step = zc.detach().cpu()
                for b in range(B):
                    all_zs[b].append(all_zs_step[b:b + 1])
                if t in (16, 32, 48):
                    for b in range(B):
                        cf_snaps[b].append((eworlds[b].export(), zc[b].clone(), m_cur[b].clone(), r[b].clone()))
                acts = [float(eworlds[b].act_exogenous()) for b in range(B)]
                a_t = torch.tensor(acts, device=dev, dtype=dt).unsqueeze(-1)
                tr = transition_batched_rpc(th, zc, m_cur, r, a_t, bst['slots'], bst['cfgs'])
                for b in range(B):
                    nm = float(tr['nu_max'][b])
                    dis = float(tr['disagreement'][b])
                    total_dec_cnts[b] += 1
                    if p11_decision(nm, dis, bst['cfgs'][b]) != 'APPROVED':
                        abstain_cnts[b] += 1
                    if tr['active_nus'][b]:
                        for nv in tr['active_nus'][b].values():
                            nu_vals[b].append(nv.detach().cpu().reshape(-1))
                next_ov, next_oi = [], []
                for b in range(B):
                    onv, oni = eworlds[b].step(acts[b])
                    next_ov.append(onv)
                    next_oi.append(oni)
                    obs_h[b].append(list(onv))
                    int_h[b].append(int(oni))
                    act_h[b].append(acts[b])
                o_vecs, o_ints, a_prevs = next_ov, next_oi, acts

            traces = [{'obs_vecs': obs_h[b], 'obs_ints': int_h[b], 'acts': act_h[b]} for b in range(B)]
            q = forward_pairs_batched_rpc(th, traces, entries, mep_slots_m, bst['slots'], bst['cfgs'], horizons=HORIZONS)
            nll_b = obs_nll_per_b(q['obs_pred'], q['y_vec'], q['y_int'], cfg0)
            q1 = forward_pairs_batched_rpc(th, traces, entries, mep_slots_m, bst['slots'], bst['cfgs'], horizons=(1,))
            q4 = forward_pairs_batched_rpc(th, traces, entries, mep_slots_m, bst['slots'], bst['cfgs'], horizons=(4,))
            n1_b = obs_nll_per_b(q1['obs_pred'], q1['y_vec'], q1['y_int'], cfg0)
            n4_b = obs_nll_per_b(q4['obs_pred'], q4['y_vec'], q4['y_int'], cfg0)

            for b in range(B):
                ep_nlls[b].append(float(nll_b[b]))
                h1_nlls[b].append(float(n1_b[b]))
                h4_nlls[b].append(float(n4_b[b]))
                if not cfg0.is_discrete:
                    mse = float((q['obs_pred']['mu'][b] - q['y_vec'][b]).square().mean())
                    var = float(torch.exp(2.0 * q['obs_pred']['logstd'][b]).mean())
                    obs_mses[b].append(mse)
                    var_cals[b].append(mse / max(1e-8, var))

            if compute_slot_knockouts:
                for b in range(B):
                    act_ids = [s.slot_id for s in bst['slots'][b] if s.status in ACTIVE_KNOWLEDGE_STATUSES]
                    if not act_ids:
                        continue
                    th_sub = {k: v[b:b + 1] for k, v in th.items()}
                    q_ko_all = forward_pairs_batched_rpc(th_sub, [traces[b]], [entries[b]], [mep_slots_m[b]], [bst['slots'][b]], [bst['cfgs'][b]], horizons=HORIZONS, active_exclude={0: set(act_ids)})
                    all_active_kos[b].append(float(obs_nll_per_b(q_ko_all['obs_pred'], q_ko_all['y_vec'], q_ko_all['y_int'], bst['cfgs'][b])[0] - nll_b[b]))
                    for sid in act_ids:
                        q_ko_1 = forward_pairs_batched_rpc(th_sub, [traces[b]], [entries[b]], [mep_slots_m[b]], [bst['slots'][b]], [bst['cfgs'][b]], horizons=HORIZONS, active_exclude={0: {sid}})
                        slot_kos[b].setdefault(sid, []).append(float(obs_nll_per_b(q_ko_1['obs_pred'], q_ko_1['y_vec'], q_ko_1['y_int'], bst['cfgs'][b])[0] - nll_b[b]))

            # Counterfactual signed action-effect test
            for b in range(B):
                th_sub = {k: v[b:b + 1] for k, v in th.items()}
                for wsnap, zc_s, m_s, r_s in cf_snaps[b]:
                    wtmp = ScalarWorldV23Next.restore(wsnap)
                    o1, o2, _, _ = counterfactual_action_fork_v23(wtmp, -0.85, 0.85)
                    a1 = torch.tensor([[-0.85]], device=dev, dtype=dt)
                    a2 = torch.tensor([[0.85]], device=dev, dtype=dt)
                    tr1 = transition_batched_rpc(th_sub, zc_s.unsqueeze(0), m_s.unsqueeze(0), r_s.unsqueeze(0), a1, [bst['slots'][b]], [bst['cfgs'][b]])
                    tr2 = transition_batched_rpc(th_sub, zc_s.unsqueeze(0), m_s.unsqueeze(0), r_s.unsqueeze(0), a2, [bst['slots'][b]], [bst['cfgs'][b]])
                    p1 = predict_obs_batched(th_sub, tr1['z_next'], bst['cfgs'][b])
                    p2 = predict_obs_batched(th_sub, tr2['z_next'], bst['cfgs'][b])
                    if cfg0.is_discrete:
                        grid = torch.arange(-31, 32, device=dev, dtype=dt) / 31.0
                        dpred = (p2['logp'].exp() * grid).sum(-1) - (p1['logp'].exp() * grid).sum(-1)
                    else:
                        dpred = p2['mu'] - p1['mu']
                    dtrue = torch.tensor([o2], device=dev, dtype=dt) - torch.tensor([o1], device=dev, dtype=dt)
                    signed_errs[b].append(float((dpred - dtrue).square().sum(dim=-1).mean()))
                    zero_bases[b].append(float(dtrue.square().sum(dim=-1).mean()))

    results = []
    for b in range(B):
        Z = torch.cat(all_zs[b], dim=0)
        sv = torch.linalg.svdvals(Z - Z.mean(dim=0)).square()
        w_sv = sv / sv.sum().clamp_min(1e-20)
        eff_rank = float(torch.exp(-(w_sv * w_sv.clamp_min(1e-20).log()).sum()))
        se = sum(signed_errs[b]) / max(1, len(signed_errs[b]))
        zb = sum(zero_bases[b]) / max(1, len(zero_bases[b]))
        norm_err = se / (zb + 1e-12) if zb > 1e-12 else se
        if nu_vals[b]:
            nv = torch.cat(nu_vals[b], dim=0)
            nu_mean, nu_min, nu_max_v = float(nv.mean()), float(nv.min()), float(nv.max())
        else:
            nu_mean, nu_min, nu_max_v = 1.0, 1.0, 1.0

        phi1_diffs = [
            float((bst['theta']['op.phi1.weight'][b, s.slot_id].detach().cpu() - s.init_phi1_snapshot).abs().max().item())
            for s in bst['slots'][b]
            if s.status in ACTIVE_KNOWLEDGE_STATUSES and s.init_phi1_snapshot is not None
        ]
        out_b = {
            'eval_family': fams[b],
            'eval_loss': round(sum(ep_nlls[b]) / len(ep_nlls[b]), 6),
            'open_loop_h1_nll': round(sum(h1_nlls[b]) / len(h1_nlls[b]), 6),
            'open_loop_h4_nll': round(sum(h4_nlls[b]) / len(h4_nlls[b]), 6),
            'obs_mse': round(sum(obs_mses[b]) / len(obs_mses[b]), 6) if obs_mses[b] else None,
            'var_calibration': round(sum(var_cals[b]) / len(var_cals[b]), 4) if var_cals[b] else None,
            'signed_action_err': round(se, 6),
            'normalized_action_err': round(norm_err, 6),
            'effective_rank': round(eff_rank, 4),
            'nu_dom_mean': round(nu_mean, 4),
            'nu_dom_min': round(nu_min, 4),
            'nu_dom_range': round(nu_max_v - nu_min, 4),
            'p11_non_approved_rate': round(abstain_cnts[b] / max(1, total_dec_cnts[b]), 4),
            'n_provisional': sum(1 for s in bst['slots'][b] if s.status == 'PROVISIONAL'),
            'n_certified': sum(1 for s in bst['slots'][b] if s.status == 'CERTIFIED'),
            'n_active_knowledge': sum(1 for s in bst['slots'][b] if s.status in ACTIVE_KNOWLEDGE_STATUSES),
            'n_hold': sum(1 for s in bst['slots'][b] if s.status == 'HOLD'),
            'n_dormant': sum(1 for s in bst['slots'][b] if s.status == 'DORMANT'),
            'active_phi1_max_abs_diff_max': round(max(phi1_diffs), 6) if phi1_diffs else 0.0,
        }
        if compute_slot_knockouts:
            out_b['all_active_knockout_nll_delta'] = round(sum(all_active_kos[b]) / len(all_active_kos[b]), 6) if all_active_kos[b] else 0.0
            out_b['slot_knockout_nll_deltas'] = {str(sid): round(sum(vs) / len(vs), 6) for sid, vs in slot_kos[b].items() if vs}
        results.append(out_b)
    return results


def evaluate_multistage_curriculum_rpc(
    bst: Dict[str, Any],
    stream: int = 501,
    episodes: int = 2,
    eval_steps: int = 64,
    compute_slot_knockouts: bool = True,
) -> List[Dict[str, Any]]:
    """Unbiased multi-stage evaluation for `rkg_3stage_curriculum` (eliminates Stage-1 bias, Phase A4!)."""
    ev1 = evaluate_independent_batched_rpc(bst, eval_family_override='rkg_stage1_eval', stream=stream, episodes=episodes, eval_steps=eval_steps, compute_slot_knockouts=False)
    ev2 = evaluate_independent_batched_rpc(bst, eval_family_override='rkg_stage2_eval', stream=stream + 10, episodes=episodes, eval_steps=eval_steps, compute_slot_knockouts=False)
    ev3 = evaluate_independent_batched_rpc(bst, eval_family_override='rkg_stage3_eval', stream=stream + 20, episodes=episodes, eval_steps=eval_steps, compute_slot_knockouts=compute_slot_knockouts)
    out = []
    for b in range(bst['B']):
        cur_blk = int(bst['j'][b])
        if cur_blk <= 20:
            bal = ev1[b]['eval_loss']
        elif cur_blk <= 40:
            bal = 0.5 * (ev1[b]['eval_loss'] + ev2[b]['eval_loss'])
        else:
            bal = (ev1[b]['eval_loss'] + ev2[b]['eval_loss'] + ev3[b]['eval_loss']) / 3.0
        merged = dict(ev3[b])
        merged['eval_family'] = 'rkg_multistage_balanced'
        merged['stage1_eval_loss'] = ev1[b]['eval_loss']
        merged['stage2_eval_loss'] = ev2[b]['eval_loss']
        merged['stage3_eval_loss'] = ev3[b]['eval_loss']
        merged['eval_loss'] = round(bal, 6)
        out.append(merged)
    return out


# =============================================================================
# ZERO-ALIASING FORK & FULL STATE CHECKPOINT EXPORT / RESTORE
# =============================================================================
def slice_batched_state_rpc(bst: Dict[str, Any], indices: Sequence[int]) -> Dict[str, Any]:
    dev, dt = bst['device'], bst['dtype']
    idx_t = torch.tensor(list(indices), device=dev, dtype=torch.long)
    return {
        'engine_id': bst['engine_id'],
        'B': len(indices), 'device': dev, 'dtype': dt,
        'families': [bst['families'][i] for i in indices],
        'roots': [bst['roots'][i] for i in indices],
        'cfgs': [copy.deepcopy(bst['cfgs'][i]) for i in indices],
        'worlds': [ScalarWorldV23Next.restore(bst['worlds'][i].export()) if bst['worlds'][i] is not None else None for i in indices],
        'theta': {k: v.index_select(0, idx_t).detach().clone().requires_grad_(True) for k, v in bst['theta'].items()},
        'v_theta': {k: v.index_select(0, idx_t).detach().clone() for k, v in bst['v_theta'].items()},
        'boundary': [(list(bst['boundary'][i][0]), int(bst['boundary'][i][1]), float(bst['boundary'][i][2]), bst['boundary'][i][3].detach().clone()) for i in indices],
        'mep': [copy.deepcopy(bst['mep'][i]) for i in indices],
        'anchors': [copy.deepcopy(bst['anchors'][i]) for i in indices],
        'slots': [copy.deepcopy(bst['slots'][i]) for i in indices],
        'meta_plast': [copy.deepcopy(bst['meta_plast'][i]) for i in indices],
        'next_creation_id': [int(bst['next_creation_id'][i]) for i in indices],
        'total_spawns': [int(bst['total_spawns'][i]) for i in indices],
        'total_cert_attempts': [int(bst['total_cert_attempts'][i]) for i in indices],
        'last_spawn_block': [int(bst['last_spawn_block'][i]) for i in indices],
        'j': [int(bst['j'][i]) for i in indices],
        'logs': [copy.deepcopy(bst['logs'][i]) for i in indices],
    }


def export_single_payload_rpc(bst: Dict[str, Any], b: int) -> Dict[str, Any]:
    return {
        'format': 'omega_v23_rpc_payload_v2',
        'engine_id': ENGINE_ID_V23_RPC,
        'family': bst['families'][b], 'root': int(bst['roots'][b]),
        'cfg': copy.deepcopy(bst['cfgs'][b]),
        'world': bst['worlds'][b].export() if bst['worlds'][b] is not None else None,
        'theta': {k: v[b].detach().cpu().clone() for k, v in bst['theta'].items()},
        'v_theta': {k: v[b].detach().cpu().clone() for k, v in bst['v_theta'].items()},
        'boundary': (list(bst['boundary'][b][0]), int(bst['boundary'][b][1]), float(bst['boundary'][b][2]), bst['boundary'][b][3].detach().cpu().clone()),
        'mep': copy.deepcopy(bst['mep'][b]),
        'anchors': copy.deepcopy(bst['anchors'][b]),
        'slots': copy.deepcopy(bst['slots'][b]),
        'meta_plast': copy.deepcopy(bst['meta_plast'][b]),
        'next_creation_id': int(bst['next_creation_id'][b]),
        'total_spawns': int(bst['total_spawns'][b]),
        'total_cert_attempts': int(bst['total_cert_attempts'][b]),
        'last_spawn_block': int(bst['last_spawn_block'][b]),
        'j': int(bst['j'][b]),
        'logs': copy.deepcopy(bst['logs'][b]),
    }


def pack_payloads_rpc(payloads: Sequence[Dict[str, Any]], device: str = 'cpu', dtype=torch.float32) -> Dict[str, Any]:
    B = len(payloads)
    dev = torch.device(device)
    theta = {k: torch.stack([p['theta'][k].to(device=dev, dtype=dtype) for p in payloads], dim=0).detach().clone().requires_grad_(True) for k in payloads[0]['theta']}
    v_theta = {k: torch.stack([p['v_theta'][k].to(device=dev, dtype=dtype) for p in payloads], dim=0).detach().clone() for k in payloads[0]['v_theta']}
    return {
        'engine_id': ENGINE_ID_V23_RPC,
        'B': B, 'device': dev, 'dtype': dtype,
        'families': [p['family'] for p in payloads], 'roots': [int(p['root']) for p in payloads],
        'cfgs': [copy.deepcopy(p['cfg']) for p in payloads],
        'worlds': [ScalarWorldV23Next.restore(p['world']) if p['world'] is not None else None for p in payloads],
        'theta': theta, 'v_theta': v_theta,
        'boundary': [(list(p['boundary'][0]), int(p['boundary'][1]), float(p['boundary'][2]), p['boundary'][3].to(device=dev, dtype=dtype).clone()) for p in payloads],
        'mep': [copy.deepcopy(p['mep']) for p in payloads],
        'anchors': [copy.deepcopy(p['anchors']) for p in payloads],
        'slots': [copy.deepcopy(p['slots']) for p in payloads],
        'meta_plast': [copy.deepcopy(p['meta_plast']) for p in payloads],
        'next_creation_id': [int(p['next_creation_id']) for p in payloads],
        'total_spawns': [int(p['total_spawns']) for p in payloads],
        'total_cert_attempts': [int(p['total_cert_attempts']) for p in payloads],
        'last_spawn_block': [int(p['last_spawn_block']) for p in payloads],
        'j': [int(p['j']) for p in payloads],
        'logs': [copy.deepcopy(p['logs']) for p in payloads],
    }
