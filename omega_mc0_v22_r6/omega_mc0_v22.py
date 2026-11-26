"""ProtoMind-OMEGA v2.2 (OMEGA-MC-0) Core Architecture Implementation.

Builds cleanly on frozen v2.1 (omega_mc0/ preserved untouched) and resolves ALL
independent audit issues (Priority 0), integrates testable JARIC / filter / basis /
meta-capacity mechanisms (Priority 1), and provides cleanly isolated, mathematically
verified Priority 2 options (Explicit-Update GCMP, Bounded-Betting AVPE, optional DFEV).

Priority 0 Audit Fixes:
1. Unified omega_block() engine shared by BOTH Live and Shadow Keep (via external_stream
   injection + disable_struct_policy=True) -> exact Keep-vs-Keep identity, own M_ep/c/anchors/
   C2 replay/gate_l1/witnesses/Hold-maturity, plus REAL active-param, FLOPs-proxy, and
   WitnessDrop structural costs in R_struct.
2. Rich M_ep records capturing (o_prev_vec, o_vec, o_next_vec, o_next_int, a_prev, a_norm,
   m_prev, m, z_core, s_aug, e_res, g_down, tau_transport, amp_ratio, cum_disp) with strict
   provenance tags (REAL_LIVE_ORIGINAL vs REAL_OBS_TRANSITION) and SHA integrity hashes.
3. Strict separation of lifecycle status (HOLD / LIVE) vs epistemic grade
   (MECHANICAL_FORCED_UNVERIFIED / L1_EMPIRICAL_PREDICTIVE / L1_5_PROSPECTIVE_AVPE /
   L2_EMPIRICAL_CAUSAL).
4. Fixed Gauge Witness sealing using TRUE (m_prev, a_prev) distinct from action a_w.
5. Explicit structural action table (KEEP, SPAWN, PROMOTE, REVISE, RETIRE_HOLD implemented;
   MERGE explicitly marked unimplemented & masked) with safe Hold failure retirement & slot
   recycling governed by globally monotonic creation_id.
6. Explicit scratchpad operator-order swap (O_b o O_a vs O_a o O_b) hook, cross-version
   coordinate drift guard, and detailed pre/post gradient-normalization plasticity logging.

Priority 1 Mechanisms (Configurable for CPU head-to-head comparison):
- Spawn filters: 'v21_residual' | 'obs_coherence' | 'argon_deflation' | 'obs_plus_deflation' | 'jaric_multistep'
- Basis init:    'residual_svd' | 'grad_weighted_svd' | 'direct_grad_basis' | 'hybrid_grad_res_basis'
- Meta profiles: 'full_42k' (32/32/32 preserved) | 'compact_14k' (16/16/24)
- Expanded evaluator: NLL, MSE, variance calibration, signed action error, improvement vs zero-
  contrast baseline, normalized error, Action-Jacobian, action-blocked/shuffled interventions,
  and per-horizon (h=1, 2, 4) open-loop NLL.

Priority 2 Verifiable Options (Cleanly Isolated):
- Explicit-Update GCMP ('hard_sg' | 'full_bp' | 'fixed_gcmp' | 'learned_gcmp') preserving
  exact FP64 meta-gradient (< 1e-8 directional FD!).
- Bounded-Betting AVPE ('heuristic_3block' | 'bounded_avpe') with clipped bounded gains
  Y_t in [-1, 1], valid supermartingale E_t = prod(1 + eta_bet * Y_s), cross-episode SignStab,
  and multi-step rollout non-inferiority.
- Optional DFEV contextual validity factor p_ctx (nu_total = nu_domain * p_ctx).
"""
from __future__ import annotations
import copy
import hashlib
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from envs_omega_v22 import ScalarWorld, counterfactual_action_fork

HORIZONS = (1, 2, 4)
N_SLOTS_MAX = 6
D_CORE = 16
D_MEM = 16
D_HID = 32
D_PHI = 1
D_SUM = 1
D_AUG = D_CORE + D_MEM + 1 + N_SLOTS_MAX * (D_PHI + D_SUM)  # 45
R_OUT = 4
R_BILIN = 4
R_SHIFT = 8
D_OP_TOK = 16
D_SUMMARY = D_CORE + D_MEM + 6  # 38

STRUCT_ACTION_NAMES = ('KEEP', 'SPAWN', 'PROMOTE', 'REVISE', 'RETIRE_HOLD', 'MERGE')
IMPLEMENTED_STRUCT_ACTIONS = ('KEEP', 'SPAWN', 'PROMOTE', 'REVISE', 'RETIRE_HOLD')
UNIMPLEMENTED_STRUCT_ACTIONS = ('MERGE',)


@dataclass
class OmegaConfig:
    obs_dim: int = 1
    is_discrete: bool = False
    use_multiscale_input: bool = False
    n_fourier: int = 3
    A_len: int = 16
    B_len: int = 16
    K_inner: int = 3
    alpha_inner: float = 0.003
    mu_inner: float = 0.9
    inner_grad_scale_max: float = 5.0
    lr_eta: float = 0.001
    lr_zeta: float = 0.002
    lam_obs: float = 1.0
    lam_lat: float = 1.0                # 0.0 -> NLL-only baseline
    lam_reg: float = 0.1
    lam_gauge: float = 0.5
    lam_gauge_jac: float = 0.1
    lam_hold_iso: float = 0.5
    lam_hold_l1: float = 0.005
    lam_ctvr: float = 0.05
    lam_anchor_rep: float = 0.25
    lam_gate_l1: float = 0.005
    use_ctvr: bool = False
    use_bwd: bool = True
    use_C2_replay: bool = True
    use_meta_basis: bool = True
    use_subroutine_call: bool = True
    use_step2_scratchpad: bool = True
    use_elastic_gauge: bool = True
    meta_init_mode: str = 'micro'       # 'micro' | 'zero' | 'unanchored'
    meta_profile: str = 'full_42k'      # 'full_42k' (32/32/32 -> 42,275) | 'compact_21k' (16/16/24 -> 21,507)
    beta_anc_init: float = 3.0
    gate_bias_init: float = -3.0
    M_cap: int = 256
    mep_stride: int = 2                 # finer stride (2) for better obs-history & transport coverage
    K_nn: int = 6
    K_seed: int = 16
    ver_window: int = 12
    max_coord_drift: float = 3.0        # cumulative theta displacement guard for coordinate compatibility
    tau_coh: float = 0.18
    coh_margin: float = 0.03
    tau_obs_r2: float = 0.12            # minimum real obs-transition local R^2 above permutation null
    obs_r2_margin: float = 0.05
    n_perm_null: int = 20
    # Priority 1 switches
    spawn_filter_mode: str = 'obs_plus_deflation'
    #   'v21_residual' | 'obs_coherence' | 'argon_deflation' | 'obs_plus_deflation' | 'jaric_multistep'
    init_basis_mode: str = 'hybrid_grad_res_basis'
    #   'residual_svd' | 'grad_weighted_svd' | 'direct_grad_basis' | 'hybrid_grad_res_basis'
    deflation_ridge: float = 0.1
    jaric_amp_cap: float = 1.25         # rejects unstable recurrent amplification ||tau||/||e|| > cap
    jaric_interf_weight: float = 0.5
    # Hold maturity & promotion
    N_mature: int = 3
    hold_max_fail_blocks: int = 6       # auto-eligible for RETIRE_HOLD if stalled/harmful
    delta_prom: float = 0.002
    promo_rule: str = 'heuristic_3block'  # 'heuristic_3block' | 'bounded_avpe'
    avpe_clip_c: float = 0.10           # bounded gain clipping scale c for Y_t = clip(d_t/c, -1, 1)
    avpe_eta_bet: float = 0.5           # betting fraction in (0, 1)
    avpe_alpha: float = 0.05            # base significance level (multiplicity-adjusted by candidate count)
    avpe_min_sign_stab: float = 0.70    # cross-episode positive sign consistency
    avpe_h4_tol: float = 0.005          # multi-step rollout non-inferiority tolerance
    # Priority 2 switches (cleanly isolated)
    gcmp_mode: str = 'hard_sg'          # 'hard_sg' | 'full_bp' | 'fixed_gcmp' | 'learned_gcmp'
    gcmp_fixed_lam: float = 0.5
    use_dfev_context: bool = False      # optional nu_total = nu_domain * p_ctx
    dfev_lr: float = 0.35
    # Structural policy & Shadow Keep
    H_struct: int = 4
    warmup_blocks: int = 2
    enable_shadow_policy: bool = True
    lam_param_cost: float = 0.005
    lam_flops_cost: float = 0.002
    lam_ret_cost: float = 1.0
    theta_app: float = 0.45
    theta_unavail: float = 0.15
    delta_dis: float = 0.5
    ce_err_thresh: float = 1.2
    ce_min_hits: int = 2
    update_eta: bool = True
    fixed_target_only: bool = False
    enable_memory: bool = True

    @property
    def d_traj(self) -> int:
        return 16 if self.meta_profile == 'compact_21k' else 32

    @property
    def d_life(self) -> int:
        return 16 if self.meta_profile == 'compact_21k' else 32

    @property
    def d_hid_meta(self) -> int:
        return 24 if self.meta_profile == 'compact_21k' else 32


@dataclass
class OperatorSlot:
    slot_id: int
    status: str = 'EMPTY'               # 'EMPTY' | 'HOLD' | 'LIVE' | 'SNAPSHOT'
    creation_id: int = -1               # globally monotonic creation order (defines acyclic DAG even on slot reuse!)
    rev: int = 0
    epistemic_tag: str = 'UNVERIFIED_CANDIDATE'
    #   'UNVERIFIED_CANDIDATE' | 'MECHANICAL_FORCED_UNVERIFIED' | 'L1_EMPIRICAL_PREDICTIVE'
    #   | 'L1_5_PROSPECTIVE_AVPE' | 'L2_EMPIRICAL_CAUSAL'
    promo_source: str = 'NONE'
    role_tag: str = 'COVARIANT_OP'
    callable_parents: Tuple[int, ...] = ()
    callable_parent_cids: Tuple[int, ...] = ()  # exact creation_ids of parents (guards against recycled slot_ids!)
    birth_block: int = -1
    mature_blocks: int = 0
    live_scale: float = 0.0
    mu: Optional[torch.Tensor] = None
    inv_var: Optional[torch.Tensor] = None
    precision: float = 1.0
    p_ctx: float = 1.0                  # optional DFEV contextual validity scalar in [0.05, 1.0]
    witnesses: List[Dict[str, Any]] = field(default_factory=list)
    recent_b_gains: List[float] = field(default_factory=list)
    recent_h4_gains: List[float] = field(default_factory=list)
    episode_gains: Dict[int, List[float]] = field(default_factory=dict)
    avpe_wealth: float = 1.0            # bounded-betting e-process wealth E_t
    avpe_steps: int = 0
    birth_spec: Optional[Dict[str, Any]] = None


# =============================================================================
# UTILITY & FUNCTIONAL PRIMITIVES
# =============================================================================
def detached_dict(p: Dict[str, torch.Tensor], grad: bool = False) -> Dict[str, torch.Tensor]:
    return {k: v.detach().clone().requires_grad_(grad) for k, v in p.items()}


def hash_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def hash_floats(vals: List[float]) -> str:
    return hashlib.sha256(','.join(f'{float(x):.9g}' for x in vals).encode()).hexdigest()


def _host_scalars(xs):
    """One device-to-host transfer per homogeneous scalar group, same values/order."""
    if not xs: return []
    if xs[0].device.type == 'cpu': return [float(x) for x in xs]
    return torch.stack([x.detach().reshape(()) for x in xs]).cpu().tolist()


def param_hash(p: Dict[str, torch.Tensor]) -> str:
    ordered = sorted(p.items())
    if not ordered or ordered[0][1].device.type == 'cpu':
        return hashlib.sha256(''.join(k + hash_tensor(v) for k, v in ordered).encode()).hexdigest()
    groups = {}
    for k, v in ordered:
        groups.setdefault((v.device, v.dtype), []).append((k, v.detach().reshape(-1)))
    hashes = {}
    for vals in groups.values():
        packed = torch.cat([v for _, v in vals]).cpu().contiguous().numpy()
        pos = 0
        for k, v in vals:
            n = v.numel(); hashes[k] = hashlib.sha256(packed[pos:pos+n].tobytes()).hexdigest(); pos += n
    return hashlib.sha256(''.join(k + hashes[k] for k, _ in ordered).encode()).hexdigest()


def lin(p: Dict[str, torch.Tensor], n: str, x: torch.Tensor) -> torch.Tensor:
    return F.linear(x, p[n + '.weight'], p[n + '.bias'])


def gru_cell(p: Dict[str, torch.Tensor], n: str, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    ir, iz, inn = F.linear(x, p[n + '.weight_ih'], p[n + '.bias_ih']).chunk(3, -1)
    hr, hz, hn = F.linear(h, p[n + '.weight_hh'], p[n + '.bias_hh']).chunk(3, -1)
    r = torch.sigmoid(ir + hr)
    z = torch.sigmoid(iz + hz)
    v = torch.tanh(inn + r * hn)
    return (1.0 - z) * v + z * h


def grads_dict(loss: torch.Tensor, p: Dict[str, torch.Tensor],
               create: bool = False, retain: Optional[bool] = None) -> Dict[str, Optional[torch.Tensor]]:
    keys = list(p.keys())
    vals = tuple(p[k] for k in keys)
    gs = torch.autograd.grad(loss, vals, allow_unused=True, create_graph=create, retain_graph=retain)
    return dict(zip(keys, gs))


def functional_momentum(p: Dict[str, torch.Tensor], v: Dict[str, torch.Tensor],
                        g: Dict[str, Optional[torch.Tensor]], lr: float = 0.003, mu: float = 0.9,
                        grad_scale_max: float = 5.0):
    """Exact None-vs-Explicit-Zero rule with C-infinity smooth global grad norm scaling.
    Returns (pn, vn, stats_dict) logging raw vs normalized gradient norms, step norm, and momentum norm."""
    non_none = [val for val in g.values() if val is not None]
    if non_none:
        sq_sum = sum(val.square().sum() for val in non_none)
        raw_norm = torch.sqrt(sq_sum.detach().clamp_min(0.0))
        if grad_scale_max > 0:
            inv_scale = torch.rsqrt(1.0 + sq_sum / (grad_scale_max * grad_scale_max))
        else:
            inv_scale = None
    else:
        raw_norm = torch.tensor(0.0)
        inv_scale = None

    vn, pn = {}, {}
    eff_terms, mom_terms, step_terms = [], [], []
    for k in p:
        if g[k] is None:
            vn[k] = v[k]
            pn[k] = p[k]
        else:
            gk = g[k] * inv_scale if inv_scale is not None else g[k]
            vn[k] = mu * v[k] + gk
            pn[k] = p[k] - lr * vn[k]
            eff_terms.append(gk.detach().square().sum())
            mom_terms.append(vn[k].detach().square().sum())
            step_terms.append((lr * vn[k].detach()).square().sum())

    if eff_terms:
        packed = _host_scalars([raw_norm] + eff_terms + mom_terms + step_terms)
        n = len(eff_terms)
        raw_f = packed[0]
        eff_sq, mom_sq, step_sq = sum(packed[1:1+n]), sum(packed[1+n:1+2*n]), sum(packed[1+2*n:])
    else:
        raw_f = float(raw_norm); eff_sq = mom_sq = step_sq = 0.0
    eff_f = math.sqrt(max(0.0, eff_sq))
    stats = {
        'raw_grad_norm': raw_f,
        'eff_grad_norm': eff_f,
        'scale_factor': (eff_f / raw_f) if raw_f > 1e-12 else 1.0,
        'momentum_norm': math.sqrt(max(0.0, mom_sq)),
        'step_norm': math.sqrt(max(0.0, step_sq)),
    }
    return pn, vn, stats


def adam_none_freeze(p: Dict[str, torch.Tensor], state: Dict[str, Tuple[int, torch.Tensor, torch.Tensor]],
                     g: Dict[str, Optional[torch.Tensor]], lr: float = 0.001):
    out, new = {}, {}
    step_terms = []
    with torch.no_grad():
        for k, val in p.items():
            n, m, s = state[k]
            if g[k] is not None:
                n += 1
                m = 0.9 * m + 0.1 * g[k]
                s = 0.999 * s + 0.001 * g[k].square()
                upd = lr * (m / (1.0 - 0.9 ** n)) / (torch.sqrt(s / (1.0 - 0.999 ** n)) + 1e-8)
                val = val - upd
                step_terms.append(upd.square().sum())
            out[k] = val.detach().clone().requires_grad_(True)
            new[k] = (n, m.detach().clone(), s.detach().clone())
    return out, new, math.sqrt(max(0.0, sum(_host_scalars(step_terms))))


def grad_norm(gs: Dict[str, Optional[torch.Tensor]]) -> torch.Tensor:
    non_none = [v for v in gs.values() if v is not None]
    if not non_none:
        return torch.tensor(0.0)
    return torch.sqrt(sum(v.detach().square().sum() for v in non_none))


def grad_cosine(a: Dict[str, Optional[torch.Tensor]], b: Dict[str, Optional[torch.Tensor]]) -> Optional[float]:
    terms = [(va.detach() * b[k].detach()).sum() for k, va in a.items() if va is not None and b.get(k) is not None]
    dot = sum(_host_scalars(terms))
    den = float(grad_norm(a)) * float(grad_norm(b))
    return dot / den if den > 1e-18 else None


# =============================================================================
# PARAMETER INITIALIZATION, EXACT ACCOUNTING & ANALYTIC FLOPS PROXY
# =============================================================================
def _init_spec(spec: List[Tuple], device, dtype) -> Dict[str, torch.Tensor]:
    p: Dict[str, torch.Tensor] = {}
    for item in spec:
        name, kind = item[0], item[1]
        if kind == 'linear':
            ins, outs = item[2], item[3]
            scale = item[4] if len(item) > 4 else 1.0
            mod = nn.Linear(ins, outs)
            nn.init.xavier_uniform_(mod.weight, gain=scale)
            nn.init.zeros_(mod.bias)
            for k, v in mod.named_parameters():
                p[name + '.' + k] = v.detach().to(device=device, dtype=dtype).requires_grad_(True)
        elif kind == 'linear_zero':
            ins, outs = item[2], item[3]
            p[name + '.weight'] = torch.zeros((outs, ins), device=device, dtype=dtype, requires_grad=True)
            p[name + '.bias'] = torch.zeros((outs,), device=device, dtype=dtype, requires_grad=True)
        elif kind == 'linear_eye':
            dim = item[2]
            p[name + '.weight'] = torch.eye(dim, device=device, dtype=dtype, requires_grad=True)
            p[name + '.bias'] = torch.zeros((dim,), device=device, dtype=dtype, requires_grad=True)
        elif kind == 'gru':
            ins, outs = item[2], item[3]
            mod = nn.GRUCell(ins, outs)
            for k, v in mod.named_parameters():
                p[name + '.' + k] = v.detach().to(device=device, dtype=dtype).requires_grad_(True)
        elif kind == 'vec':
            shape, val = item[2], item[3]
            p[name] = torch.full(shape, float(val), device=device, dtype=dtype, requires_grad=True)
        else:
            raise ValueError(kind)
    return p


def init_all_params(seed: int, cfg: OmegaConfig, device='cpu', dtype=torch.float32):
    torch.manual_seed(seed)
    in_dim = cfg.obs_dim * (1 + 2 * cfg.n_fourier) if cfg.use_multiscale_input else cfg.obs_dim

    # 1. Base Core parameters
    base_spec = [
        ('e0', 'linear', in_dim, D_HID),
        ('e1', 'linear', D_HID, D_CORE),
        ('q_ep', 'linear', D_CORE + D_MEM + 1, D_CORE),
        ('k_ep', 'linear', D_CORE, D_CORE),
        ('v_ep', 'linear', D_CORE, D_CORE),
        ('mem', 'gru', D_CORE + 1 + D_CORE, D_MEM),
        ('z0', 'linear', D_CORE + D_MEM + D_CORE, D_HID),
        ('z1', 'linear', D_HID, D_CORE),
        ('f0', 'linear', D_CORE + D_MEM + D_CORE + 1, D_HID),
        ('f1', 'linear', D_HID, D_CORE + D_MEM),
    ]
    if cfg.is_discrete:
        base_spec.append(('obs_cat', 'linear', D_CORE, 63))
    else:
        base_spec.append(('obs_mu', 'linear', D_CORE, cfg.obs_dim))
        base_spec.append(('obs_logstd', 'linear', D_CORE, cfg.obs_dim, 0.1))
    theta = _init_spec(base_spec, device, dtype)

    # 2. 6 Operator Slots inside theta
    for s in range(N_SLOTS_MAX):
        pfx = f'op_{s}.'
        slot_spec = [
            (pfx + 'm_in_logit', 'vec', (D_AUG,), 0.0),
            (pfx + 'phi1', 'linear', D_AUG, 12),
            (pfx + 'phi2', 'linear', 12, D_PHI),
            (pfx + 'A', 'linear', D_AUG, R_OUT),
            (pfx + 'B', 'linear', 1, R_OUT),
            (pfx + 'V', 'linear', D_AUG + 1, R_BILIN),
            (pfx + 'W', 'linear', D_AUG + 1, R_BILIN),
            (pfx + 'U', 'linear', R_BILIN, R_OUT),
            (pfx + 'gamma', 'vec', (1,), 0.1),
            (pfx + 'mlp1', 'linear', D_AUG + 1, 12),
            (pfx + 'mlp2', 'linear', 12, R_OUT),
            (pfx + 'pi_out', 'linear', R_OUT, D_CORE),
            (pfx + 'shift1', 'linear', D_AUG + 1, R_SHIFT),
            (pfx + 'shift2', 'linear_zero', R_SHIFT, D_AUG),
            (pfx + 'beta_call', 'vec', (N_SLOTS_MAX,), 0.0),
            (pfx + 'gauge_P', 'linear_eye', D_CORE),
        ]
        theta.update(_init_spec(slot_spec, device, dtype))

    # 3. Meta-Network eta (profile-configurable: full_42k vs compact_14k)
    d_traj = cfg.d_traj
    d_life = cfg.d_life
    d_hid_m = cfg.d_hid_meta
    d_hyp = 16 if cfg.meta_profile == 'compact_21k' else 24

    x_traj_dim = D_CORE + D_MEM + D_CORE + cfg.obs_dim + 1 + 1
    h_ctx_dim = d_traj * (2 if cfg.use_bwd else 1)
    op_raw_dim = D_CORE + D_CORE + D_CORE + 1 + 1
    g_in_dim = h_ctx_dim + d_life + D_CORE + D_CORE + D_MEM + D_CORE + (2 * D_OP_TOK) + D_CORE + len(HORIZONS)

    if cfg.meta_init_mode == 'zero':
        w_free_spec = ('W_free', 'linear_zero', d_hid_m, D_CORE)
        beta_anc_val = cfg.beta_anc_init
    elif cfg.meta_init_mode == 'micro':
        w_free_spec = ('W_free', 'linear', d_hid_m, D_CORE, 0.01)
        beta_anc_val = cfg.beta_anc_init
    elif cfg.meta_init_mode == 'unanchored':
        w_free_spec = ('W_free', 'linear', d_hid_m, D_CORE, 1.0)
        beta_anc_val = -20.0
    else:
        raise ValueError(cfg.meta_init_mode)

    eta_spec = [
        ('traj_fwd', 'gru', x_traj_dim, d_traj),
        ('life', 'gru', D_SUMMARY + 1, d_life),
        ('q_ep', 'linear', h_ctx_dim + d_life + D_CORE + D_MEM + len(HORIZONS), D_CORE),
        ('k_ep', 'linear', D_CORE, D_CORE),
        ('v_ep', 'linear', D_CORE, D_CORE),
        ('op_proj', 'linear', op_raw_dim, D_OP_TOK),
        ('op_q1_h1', 'linear', h_ctx_dim, D_OP_TOK),
        ('op_q1_h2', 'linear', h_ctx_dim, D_OP_TOK),
        ('op_k', 'linear', D_OP_TOK, D_OP_TOK),
        ('op_v', 'linear', D_OP_TOK, D_OP_TOK),
        ('op_mid', 'linear', 2 * D_OP_TOK, D_CORE),
        ('op_q2', 'linear', h_ctx_dim + 2 * D_OP_TOK, D_OP_TOK),
        ('g_meta', 'linear', g_in_dim, d_hid_m),
        w_free_spec,
        ('beta_anc', 'vec', (1,), beta_anc_val),
        ('gate_head', 'linear', d_hid_m + 6, 1),
        ('gate_bias_0', 'vec', (1,), cfg.gate_bias_init),
        # Meta-Hypernetwork H_eta
        ('seed_enc', 'linear', D_CORE + D_MEM + 1 + D_CORE, d_hyp),
        ('hyper_h', 'linear', d_hyp + d_life, d_hyp),
        ('hyper_U', 'linear', d_hyp, R_OUT * R_BILIN, 0.1),
        ('hyper_B', 'linear', d_hyp, R_OUT, 0.1),
        ('hyper_beta', 'linear', d_hyp, N_SLOTS_MAX, 0.1),
        ('hyper_A_scale', 'linear', d_hyp, R_OUT, 0.1),
        ('hyper_V_scale', 'linear', d_hyp, R_BILIN, 0.1),
    ]
    if cfg.use_bwd:
        eta_spec.append(('traj_bwd', 'gru', x_traj_dim, d_traj))
    if cfg.gcmp_mode == 'learned_gcmp':
        # Explicit-Update GCMP permeability head: (u_i, c_prev, entry_grad_cos, step_frac) -> logit
        eta_spec.append(('gcmp_fc1', 'linear', d_life + D_SUMMARY + 2, 16))
        eta_spec.append(('gcmp_fc2', 'linear', 16, 1, 0.1))
    eta = _init_spec(eta_spec, device, dtype)

    # 4. Meso Structural Policy zeta (6 discrete slots, unimplemented MERGE masked in _valid_struct_mask)
    zeta_spec = [
        ('z_fc1', 'linear', 12, 20),
        ('z_fc2', 'linear', 20, len(STRUCT_ACTION_NAMES)),
    ]
    zeta = _init_spec(zeta_spec, device, dtype)
    return theta, eta, zeta


def count_parameters_breakdown(state: Dict[str, Any]) -> Dict[str, int]:
    th = state['theta']
    et = state['eta']
    ze = state['zeta']
    theta_base = sum(v.numel() for k, v in th.items() if not k.startswith('op_'))
    theta_slot0 = sum(v.numel() for k, v in th.items() if k.startswith('op_0.'))
    theta_slots_total = sum(v.numel() for k, v in th.items() if k.startswith('op_'))
    active_ids = {s.slot_id for s in state['slots'] if s.status in ('LIVE', 'HOLD')}
    theta_slots_active = sum(
        v.numel() for k, v in th.items()
        if k.startswith('op_') and int(k.split('.')[0].split('_')[1]) in active_ids
    )
    eta_hyper = sum(v.numel() for k, v in et.items() if k.startswith(('seed_enc', 'hyper_')))
    eta_scratchpad = sum(v.numel() for k, v in et.items() if k.startswith('op_'))
    eta_gcmp = sum(v.numel() for k, v in et.items() if k.startswith('gcmp_'))
    eta_total = sum(v.numel() for v in et.values())
    zeta_total = sum(v.numel() for v in ze.values())
    return {
        'meta_profile': state['cfg'].meta_profile,
        'theta_base': theta_base,
        'theta_single_slot': theta_slot0,
        'theta_slots_all_6': theta_slots_total,
        'theta_active_now': theta_base + theta_slots_active,
        'eta_total': eta_total,
        'eta_hyper_H': eta_hyper,
        'eta_scratchpad': eta_scratchpad,
        'eta_gcmp': eta_gcmp,
        'zeta_total': zeta_total,
        'grand_total_upper_bound': theta_base + theta_slots_total + eta_total + zeta_total,
    }


def estimate_step_flops_proxy(state: Dict[str, Any]) -> Dict[str, int]:
    """Analytic 1-step forward MACs proxy for base core + active Live/Hold slots & recursive calls.
    Used for real structural FLOPs cost accounting in R_struct (Section 3.3 & 12)."""
    th = state['theta']
    base_macs = sum(v.numel() for k, v in th.items() if not k.startswith('op_') and k.endswith(('.weight', '.weight_ih', '.weight_hh')))
    slot_macs = sum(v.numel() for k, v in th.items() if k.startswith('op_0.') and k.endswith('.weight'))
    live = [s for s in state['slots'] if s.status == 'LIVE']
    hold = [s for s in state['slots'] if s.status == 'HOLD']
    live_by_id = {s.slot_id: s for s in live}

    def _rec_calls(sl: OperatorSlot, depth: int = 0) -> int:
        if depth >= 4:
            return 1
        cnt = 1
        if state['cfg'].use_subroutine_call:
            for pid, pcid in zip(sl.callable_parents, sl.callable_parent_cids):
                ps = live_by_id.get(pid)
                if ps is not None and ps.creation_id == pcid:
                    cnt += _rec_calls(ps, depth + 1)
        return cnt

    total_op_invocations = sum(_rec_calls(s) for s in live) + sum(_rec_calls(s) for s in hold)
    return {
        'base_step_macs': int(base_macs),
        'single_op_macs': int(slot_macs),
        'total_op_invocations_per_step': int(total_op_invocations),
        'total_step_macs': int(base_macs + total_op_invocations * slot_macs),
    }


# =============================================================================
# SENSORY ENCODING, EPISODIC READ & RECURSIVE OPERATOR EXECUTION
# =============================================================================
def encode_sensory(o_vec: torch.Tensor, cfg: OmegaConfig) -> torch.Tensor:
    if not cfg.use_multiscale_input:
        return o_vec
    parts = [o_vec]
    for m in range(cfg.n_fourier):
        freq = (2.0 ** m) * math.pi
        parts.append(torch.sin(freq * o_vec))
        parts.append(torch.cos(freq * o_vec))
    return torch.cat(parts, dim=-1)


def episodic_read(p: Dict[str, torch.Tensor], q: torch.Tensor, slots_m: torch.Tensor,
                  enabled: bool = True, prefix: str = '') -> Tuple[torch.Tensor, torch.Tensor]:
    if (not enabled) or slots_m.shape[0] == 0:
        return q.new_zeros(q.shape[:-1] + (D_CORE,)), q.new_zeros(q.shape[:-1] + (slots_m.shape[0],))
    scores = (q @ lin(p, prefix + 'k_ep', slots_m).T) / math.sqrt(D_CORE)
    w = torch.softmax(scores, dim=-1)
    return w @ lin(p, prefix + 'v_ep', slots_m), w


def observe_core(theta: Dict[str, torch.Tensor], o_vec: torch.Tensor, a_prev: torch.Tensor,
                 m_prev: torch.Tensor, slots_m: torch.Tensor, cfg: OmegaConfig):
    o_feat = encode_sensory(o_vec, cfg)
    e = lin(theta, 'e1', torch.tanh(lin(theta, 'e0', o_feat)))
    q = lin(theta, 'q_ep', torch.cat([e, m_prev, a_prev], dim=-1))
    r, w = episodic_read(theta, q, slots_m, enabled=cfg.enable_memory)
    m = gru_cell(theta, 'mem', torch.cat([e, a_prev, r], dim=-1), m_prev)
    z_core = lin(theta, 'z1', torch.tanh(lin(theta, 'z0', torch.cat([e, m, r], dim=-1))))
    return z_core, m, r, w


def _active_valid_parents(sl: OperatorSlot, live_by_id: Dict[int, OperatorSlot]) -> List[OperatorSlot]:
    """Returns active Live parents matching BOTH slot_id AND exact birth creation_id.
    Prevents recycled slot_ids from ever creating false parent links or cycles (Section 10)!"""
    out = []
    pcids = sl.callable_parent_cids if len(sl.callable_parent_cids) == len(sl.callable_parents) else (None,) * len(sl.callable_parents)
    for pid, expected_cid in zip(sl.callable_parents, pcids):
        p_slot = live_by_id.get(pid)
        if p_slot is None:
            continue
        if expected_cid is not None and p_slot.creation_id != expected_cid:
            continue
        if p_slot.creation_id < sl.creation_id:
            out.append(p_slot)
    return out


def _build_parent_mask(active_parents: List[OperatorSlot], device, dtype) -> torch.Tensor:
    mask = torch.zeros(D_AUG, device=device, dtype=dtype)
    mask[:D_CORE + D_MEM + 1] = 1.0
    base_phi = D_CORE + D_MEM + 1
    base_sum = base_phi + N_SLOTS_MAX * D_PHI
    for ps in active_parents:
        mask[base_phi + ps.slot_id] = 1.0
        mask[base_sum + ps.slot_id] = 1.0
    return mask


def run_operator_recursive(theta: Dict[str, torch.Tensor], sl: OperatorSlot,
                           s_aug_full: torch.Tensor, a_norm: torch.Tensor,
                           live_by_id: Dict[int, OperatorSlot], cfg: OmegaConfig,
                           depth: int = 0, max_depth: int = 4) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """True recursive multi-generation operator execution with recycled-slot creation_id guard."""
    pfx = f'op_{sl.slot_id}.'
    active_parents = _active_valid_parents(sl, live_by_id)
    parent_mask = _build_parent_mask(active_parents, s_aug_full.device, s_aug_full.dtype)

    z_part = s_aug_full[..., :D_CORE]
    if sl.status == 'LIVE' and cfg.use_elastic_gauge:
        z_part = lin(theta, pfx + 'gauge_P', z_part)
        s_aug_adapted = torch.cat([z_part, s_aug_full[..., D_CORE:]], dim=-1)
    else:
        s_aug_adapted = s_aug_full

    m_in = torch.sigmoid(theta[pfx + 'm_in_logit']) * parent_mask
    x_in = m_in * s_aug_adapted

    phi_k = lin(theta, pfx + 'phi2', torch.tanh(lin(theta, pfx + 'phi1', x_in)))

    ones = torch.ones_like(a_norm[..., :1])
    x_ext = torch.cat([x_in, ones], dim=-1)
    bilin = lin(theta, pfx + 'U', lin(theta, pfx + 'V', x_ext) * lin(theta, pfx + 'W', x_ext))
    lin_part = lin(theta, pfx + 'A', x_in) + lin(theta, pfx + 'B', a_norm)
    mlp_res = torch.relu(theta[pfx + 'gamma']) * lin(
        theta, pfx + 'mlp2', torch.tanh(lin(theta, pfx + 'mlp1', torch.cat([x_in, a_norm], dim=-1)))
    )
    dz_direct = lin(theta, pfx + 'pi_out', lin_part + bilin + mlp_res)

    dz_call = torch.zeros_like(dz_direct)
    if cfg.use_subroutine_call and len(active_parents) > 0 and depth < max_depth:
        shift = lin(theta, pfx + 'shift2', torch.tanh(lin(theta, pfx + 'shift1', torch.cat([x_in, a_norm], dim=-1))))
        s_shifted = s_aug_full + shift
        beta_vec = theta[pfx + 'beta_call']
        for p_slot in active_parents:
            assert p_slot.creation_id < sl.creation_id, "DAG invariant violated!"
            _, dz_sub, _ = run_operator_recursive(
                theta, p_slot, s_shifted, a_norm, live_by_id, cfg, depth=depth + 1, max_depth=max_depth
            )
            dz_call = dz_call + beta_vec[p_slot.slot_id] * dz_sub

    if sl.mu is not None and sl.inv_var is not None:
        mu = sl.mu.to(device=s_aug_full.device, dtype=s_aug_full.dtype)
        inv_var = sl.inv_var.to(device=s_aug_full.device, dtype=s_aug_full.dtype)
        diff = (s_aug_full - mu) * parent_mask
        mahal = (diff.square() * inv_var).sum(dim=-1) / max(1.0, D_CORE + D_MEM + 1 + 2 * len({ps.slot_id for ps in active_parents}))
        nu_domain = torch.exp(-0.5 * mahal.clamp_max(20.0))
    else:
        nu_domain = s_aug_full.new_ones(s_aug_full.shape[:-1])

    # Optional Priority 2 DFEV contextual validity factor: nu_total = nu_domain * p_ctx
    nu_k = nu_domain * float(sl.p_ctx) if cfg.use_dfev_context else nu_domain
    return phi_k, dz_direct + dz_call, nu_k


def transition_unified(theta: Dict[str, torch.Tensor], z_core: torch.Tensor, m: torch.Tensor,
                       r: torch.Tensor, a_norm: torch.Tensor,
                       live_slots: List[OperatorSlot], hold_slots: List[OperatorSlot],
                       g_hold: torch.Tensor, cfg: OmegaConfig) -> Dict[str, Any]:
    """Unified Gated-Residual Additive Transition (Exact Hold->Live Continuity)."""
    lead = z_core.shape[:-1]
    dz_base, m_raw = lin(theta, 'f1', torch.tanh(lin(theta, 'f0', torch.cat([z_core, m, r, a_norm], dim=-1)))).chunk(2, -1)
    m_next = torch.tanh(m_raw)

    ordered_live = sorted(live_slots, key=lambda s: (s.creation_id, s.rev))
    live_by_id = {s.slot_id: s for s in ordered_live}

    phi_live = z_core.new_zeros(lead + (N_SLOTS_MAX,))
    delta_sum_live = z_core.new_zeros(lead + (N_SLOTS_MAX,))
    live_outs, live_phis, live_nus = {}, {}, {}

    dz_live_total = torch.zeros_like(z_core)
    for sl in ordered_live:
        s_aug = torch.cat([z_core, m, a_norm, phi_live, delta_sum_live], dim=-1)
        phi_k, dz_k, nu_k = run_operator_recursive(theta, sl, s_aug, a_norm, live_by_id, cfg)
        live_outs[sl.slot_id] = dz_k
        live_phis[sl.slot_id] = phi_k
        live_nus[sl.slot_id] = nu_k
        phi_live = phi_live.clone()
        delta_sum_live = delta_sum_live.clone()
        phi_live[..., sl.slot_id] = phi_k.squeeze(-1)
        delta_sum_live[..., sl.slot_id] = dz_k.mean(dim=-1)
        dz_live_total = dz_live_total + (sl.live_scale * nu_k.unsqueeze(-1)) * dz_k

    if len(ordered_live) >= 2:
        stacked = torch.stack([live_outs[s.slot_id] for s in ordered_live], dim=-2)
        nu_stack = torch.stack([live_nus[s.slot_id] for s in ordered_live], dim=-1)
        w_dis = nu_stack / (nu_stack.sum(dim=-1, keepdim=True) + 1e-6)
        mean_out = (w_dis.unsqueeze(-1) * stacked).sum(dim=-2, keepdim=True)
        disagreement = (w_dis * (stacked - mean_out).square().mean(dim=-1)).sum(dim=-1)
        nu_max = nu_stack.max(dim=-1).values
    elif len(ordered_live) == 1:
        disagreement = z_core.new_zeros(lead)
        nu_max = live_nus[ordered_live[0].slot_id]
    else:
        disagreement = z_core.new_zeros(lead)
        nu_max = z_core.new_ones(lead)

    z_next_known = z_core + dz_base + dz_live_total

    s_aug_full = torch.cat([z_core, m, a_norm, phi_live, delta_sum_live], dim=-1)
    dz_hold_total = torch.zeros_like(z_core)
    hold_outs, hold_phis, hold_nus = {}, {}, {}
    for idx, sl in enumerate(hold_slots):
        phi_c, dz_c, nu_c = run_operator_recursive(theta, sl, s_aug_full, a_norm, live_by_id, cfg)
        hold_outs[sl.slot_id] = dz_c
        hold_phis[sl.slot_id] = phi_c
        hold_nus[sl.slot_id] = nu_c
        dz_hold_total = dz_hold_total + (g_hold[idx] * nu_c.unsqueeze(-1)) * dz_c

    z_next = z_next_known + dz_hold_total
    return {
        'z_next': z_next,
        'm_next': m_next,
        'dz_base': dz_base,
        'z_next_known': z_next_known,
        's_aug': s_aug_full,
        'live_outs': live_outs,
        'live_phis': live_phis,
        'live_nus': live_nus,
        'hold_outs': hold_outs,
        'hold_phis': hold_phis,
        'hold_nus': hold_nus,
        'disagreement': disagreement,
        'nu_max': nu_max,
    }


def predict_obs(theta: Dict[str, torch.Tensor], z: torch.Tensor, cfg: OmegaConfig) -> Dict[str, torch.Tensor]:
    if cfg.is_discrete:
        return {'logp': F.log_softmax(lin(theta, 'obs_cat', z), dim=-1)}
    mu = lin(theta, 'obs_mu', z)
    logstd = lin(theta, 'obs_logstd', z).clamp(-1.5, 1.5)
    return {'mu': mu, 'logstd': logstd}


def obs_nll(pred: Dict[str, torch.Tensor], y_vec: torch.Tensor, y_int: torch.Tensor, cfg: OmegaConfig) -> torch.Tensor:
    if cfg.is_discrete:
        return -pred['logp'].gather(-1, (y_int + 31).unsqueeze(-1)).mean()
    mu, logstd = pred['mu'], pred['logstd']
    var = torch.exp(2.0 * logstd)
    return (0.5 * ((y_vec - mu).square() / var + 2.0 * logstd + math.log(2.0 * math.pi))).mean()


def p11_decision(nu_max: float, disagreement: float, cfg: OmegaConfig) -> str:
    if nu_max < cfg.theta_unavail:
        return 'UNAVAILABLE'
    if nu_max >= cfg.theta_app and disagreement <= cfg.delta_dis:
        return 'APPROVED'
    return 'ABSTAIN'


def mix_sigreg_loss(z: torch.Tensor, n_proj: int = 16, seed_offset: int = 0) -> torch.Tensor:
    N, D = z.shape
    if N < 4:
        return z.new_tensor(0.0)
    gen = torch.Generator(device='cpu').manual_seed(7777 + seed_offset)
    dirs = F.normalize(torch.randn((D, n_proj), generator=gen, dtype=z.dtype).to(z.device), dim=0)
    target_scale = torch.cat([z.new_ones(D // 2), z.new_full((D - D // 2,), 0.5)])
    proj = (z / target_scale.unsqueeze(0)) @ dirs
    t_grid = torch.linspace(-3.0, 3.0, 17, device=z.device, dtype=z.dtype)
    tp = proj.unsqueeze(-1) * t_grid
    ecf_cos = torch.cos(tp).mean(dim=0)
    ecf_sin = torch.sin(tp).mean(dim=0)
    target = torch.exp(-0.5 * t_grid.square()).unsqueeze(0)
    return (target * ((ecf_cos - target).square() + ecf_sin.square())).mean()


# =============================================================================
# DCI-v2.1 & CTVR-v2.1 (Optional Lens — Preserved Intact)
# =============================================================================
def compute_ctvr_v2_1(
    h_fn: Callable[[torch.Tensor], torch.Tensor],
    encode_step_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    obs_seq: torch.Tensor,
    m_seq: torch.Tensor,
    existing_invariants: Optional[List[Callable[[torch.Tensor], torch.Tensor]]] = None,
    step_lambda: float = 0.5,
    tau_var: float = 1e-4,
    tau_flux: float = 0.05,
    eps: float = 1e-8,
) -> Dict[str, torch.Tensor]:
    B, T, d_x = obs_seq.shape
    z_seq = encode_step_fn(obs_seq, m_seq)
    h_raw = h_fn(z_seq)
    h_bar = h_raw.mean()
    V_within = h_raw.var(dim=1, unbiased=False).mean()
    V_between = h_raw.mean(dim=1).var(dim=0, unbiased=False)
    V_total = V_within + V_between
    G_var = V_total / (V_total + tau_var)
    rho_inv = G_var * (V_between / (V_total + eps))

    std_tot = torch.sqrt(V_total + eps)
    h_norm = (h_raw - h_bar) / std_tot
    E_full = (h_norm[:, 1:] - h_norm[:, :-1]).abs().mean()

    o_t, o_tp1 = obs_seq[:, :-1], obs_seq[:, 1:]
    m_t, m_tp1 = m_seq[:, :-1], m_seq[:, 1:]
    o_lam = o_t + step_lambda * (o_tp1 - o_t)
    m_lam = m_t + step_lambda * (m_tp1 - m_t)
    h_base = (h_fn(encode_step_fn(o_t, m_t)) - h_bar) / std_tot
    h_both = (h_fn(encode_step_fn(o_lam, m_lam)) - h_bar) / std_tot
    E_chord = (h_both - h_base).abs().mean()

    flux_sum = torch.zeros_like(E_chord)
    for ch in range(d_x):
        o_sw = o_t.clone()
        o_sw[..., ch] = o_lam[..., ch]
        h_sw = (h_fn(encode_step_fn(o_sw, m_t)) - h_bar) / std_tot
        flux_sum = flux_sum + (h_sw - h_base).abs().mean()
    h_msw = (h_fn(encode_step_fn(o_t, m_lam)) - h_bar) / std_tot
    flux_sum = flux_sum + (h_msw - h_base).abs().mean()

    E_eff = step_lambda * E_full
    G_flux = (flux_sum ** 2) / (flux_sum ** 2 + (step_lambda * tau_flux) ** 2)
    dci = G_var * G_flux * torch.relu(flux_sum - E_eff) / (flux_sum + eps)

    R_jac = z_seq.new_tensor(0.0)
    if existing_invariants:
        z_flat = z_seq.reshape(-1, z_seq.shape[-1]).detach().requires_grad_(True)
        g_new = torch.autograd.grad(h_fn(z_flat).sum(), z_flat, create_graph=True)[0]
        j_cols = [torch.autograd.grad(inv_fn(z_flat).sum(), z_flat, create_graph=False)[0].detach()
                  for inv_fn in existing_invariants]
        J_mat = torch.stack(j_cols, dim=-1)
        U, S, _ = torch.linalg.svd(J_mat, full_matrices=False)
        Q = U * (S > 1e-3 * S[:, :1].clamp_min(1e-8)).unsqueeze(1)
        proj = torch.einsum('ndm,nd->nm', Q, g_new)
        R_jac = proj.square().sum() / (g_new.square().sum() + eps)

    return {'rho_inv': rho_inv, 'dci': dci, 'R_jac': R_jac, 'F_exact': flux_sum,
            'E_full': E_full, 'E_chord': E_chord, 'V_total': V_total}


# =============================================================================
# PRIORITY 1: JARIC FILTERS, DEFLATION, MULTISTEP TRANSPORT & BASIS FORMATION
# =============================================================================
def _local_knn_r2(X: torch.Tensor, Y: torch.Tensor, k_nn: int) -> Tuple[float, torch.Tensor]:
    """Local k-NN conditional variance reduction R^2 of Y given X (works for obs_dim >= 1!)."""
    N = X.shape[0]
    k = min(k_nn, N - 1)
    # Standardize features X so channels have balanced scale
    X_std = (X - X.mean(dim=0, keepdim=True)) / (X.std(dim=0, unbiased=False, keepdim=True) + 1e-6)
    dists = torch.cdist(X_std, X_std) + torch.eye(N, device=X.device, dtype=X.dtype) * 1e6
    nn_idx = dists.topk(k, largest=False).indices  # [N, k]
    Y_hat = Y[nn_idx].mean(dim=1)
    var_tot = (Y - Y.mean(dim=0, keepdim=True)).square().sum()
    if float(var_tot) < 1e-12:
        return 0.0, nn_idx
    mse_loc = (Y - Y_hat).square().sum()
    r2 = float(1.0 - mse_loc / var_tot)
    return r2, nn_idx


def _compute_obs_predictability_gate(recent: List[Dict[str, Any]], cfg: OmegaConfig,
                                     root: int, block_j: int, dev, dt) -> Dict[str, Any]:
    """Real observation-transition conditional predictability test:
    Measures whether real o_{t+1} DIRECTLY (NOT o_{t+1} - o_t, which spuriously correlates
    with -o_t inside X_hist yielding R^2=0.5 on i.i.d. white noise!) is predictable from
    real history (o_t, o_{t-1}, a_t, a_{t-1}) significantly above a permutation null.
    Zero dependence on base predictor z_next_known!"""
    N = len(recent)
    X_hist = torch.stack([
        torch.tensor(r['o_vec'] + r['o_prev_vec'] + [float(r['a_norm'].item()), float(r['a_prev'])], device=dev, dtype=dt)
        for r in recent
    ])
    Y_obs = torch.stack([
        torch.tensor(r['o_next_vec'], device=dev, dtype=dt)
        for r in recent
    ])
    r2_obs, nn_idx = _local_knn_r2(X_hist, Y_obs, cfg.K_nn)
    var_tot = (Y_obs - Y_obs.mean(dim=0, keepdim=True)).square().sum().clamp_min(1e-12)

    pgen = torch.Generator(device='cpu').manual_seed(root * 1301 + block_j * 53 + 7)
    null_r2s = []
    for _ in range(cfg.n_perm_null):
        perm = torch.randperm(N, generator=pgen).to(dev)
        Yp = Y_obs[perm]
        mse_p = (Yp - Yp[nn_idx].mean(dim=1)).square().sum()
        null_r2s.append(float(1.0 - mse_p / var_tot))
    null_r2s.sort()
    null_95 = null_r2s[int(0.95 * (len(null_r2s) - 1))]
    eff_r2_thresh = max(cfg.tau_obs_r2, null_95 + cfg.obs_r2_margin)

    # Cross-episode predictability check when >= 2 distinct episodes exist in recent window
    ep_ids = [r['episode'] for r in recent]
    distinct_eps = sorted(set(ep_ids))
    cross_ep_r2 = None
    if len(distinct_eps) >= 2:
        X_std = (X_hist - X_hist.mean(dim=0, keepdim=True)) / (X_hist.std(dim=0, unbiased=False, keepdim=True) + 1e-6)
        dists = torch.cdist(X_std, X_std)
        ep_t = torch.tensor(ep_ids, device=dev)
        same_ep = ep_t.unsqueeze(1) == ep_t.unsqueeze(0)
        dists = dists.masked_fill(same_ep, 1e6)
        k_ce = min(cfg.K_nn, min(sum(1 for e in ep_ids if e != ep) for ep in distinct_eps))
        if k_ce >= 1:
            nn_ce = dists.topk(k_ce, largest=False).indices
            mse_ce = (Y_obs - Y_obs[nn_ce].mean(dim=1)).square().sum()
            cross_ep_r2 = float(1.0 - mse_ce / var_tot)

    return {
        'obs_r2': r2_obs,
        'obs_r2_null95': null_95,
        'obs_r2_thresh': eff_r2_thresh,
        'obs_pass': r2_obs >= eff_r2_thresh,
        'cross_ep_r2': cross_ep_r2,
        'n_episodes': len(distinct_eps),
    }


def _deflate_residuals(E_raw: torch.Tensor, S_reg: torch.Tensor, ridge: float) -> Tuple[torch.Tensor, float]:
    """Ridge regression deflation: removes linear projection of E_raw onto S_reg."""
    N, D_s = S_reg.shape
    S_aug = torch.cat([S_reg, torch.ones((N, 1), device=S_reg.device, dtype=S_reg.dtype)], dim=-1)
    gram = S_aug.T @ S_aug + ridge * torch.eye(D_s + 1, device=S_reg.device, dtype=S_reg.dtype)
    rhs = S_aug.T @ E_raw
    Gamma = torch.linalg.solve(gram, rhs)  # [D_s+1, D_CORE]
    E_def = E_raw - S_aug @ Gamma
    removed_frac = float(1.0 - E_def.square().sum() / E_raw.square().sum().clamp_min(1e-12))
    return E_def, removed_frac


def _deflate_residuals_diagonal(E_raw: torch.Tensor, B_reg: torch.Tensor, ridge: float) -> Tuple[torch.Tensor, float]:
    """Per-coordinate diagonal base-output deflation: removes only direct scalar leakage
    along each coordinate of dz_base without overfitting a 16x16 matrix on small N."""
    Ec = E_raw - E_raw.mean(dim=0, keepdim=True)
    Bc = B_reg - B_reg.mean(dim=0, keepdim=True)
    num = (Ec * Bc).sum(dim=0)
    den = Bc.square().sum(dim=0) + ridge
    beta = (num / den).unsqueeze(0)  # [1, D_CORE]
    E_def = Ec - beta * Bc
    removed_frac = float(1.0 - E_def.square().sum() / Ec.square().sum().clamp_min(1e-12))
    return E_def, removed_frac


def _build_operator_output_basis(E_seed: torch.Tensor, G_seed: torch.Tensor,
                                 T_seed: Optional[torch.Tensor], mode: str) -> torch.Tensor:
    """Computes [D_CORE, R_OUT] orthonormal output subspace U_e under 4 testable modes (Section 6.2)."""
    dev, dt = E_seed.device, E_seed.dtype

    def _svd_top(M: torch.Tensor, k: int) -> torch.Tensor:
        if M.shape[0] == 0 or float(M.abs().max()) < 1e-12:
            return torch.eye(D_CORE, device=dev, dtype=dt)[:, :k]
        _, _, Vt = torch.linalg.svd(M, full_matrices=False)
        if Vt.shape[0] < k:
            pad = torch.zeros((k - Vt.shape[0], D_CORE), device=dev, dtype=dt)
            Vt = torch.cat([Vt, pad], dim=0)
        return Vt[:k].T.contiguous()

    if mode == 'residual_svd':
        E_c = E_seed - E_seed.mean(dim=0, keepdim=True)
        return _svd_top(E_c, R_OUT)

    if mode == 'grad_weighted_svd':
        # Argon Eq. (5.3): w_t = sqrt(max(<e_t, -g_t>, eps))
        align = (E_seed * (-G_seed)).sum(dim=-1).clamp_min(1e-4).sqrt().unsqueeze(-1)
        E_w = align * (E_seed - E_seed.mean(dim=0, keepdim=True))
        return _svd_top(E_w, R_OUT)

    if mode == 'direct_grad_basis':
        # Direct negative downstream task gradient subspace (-G_seed)
        return _svd_top(-G_seed, R_OUT)

    if mode == 'hybrid_grad_res_basis':
        # Top R_OUT//2 from direct -G_seed (nuisance-immune task descent),
        # remaining R_OUT - R_OUT//2 from Gram-Schmidt orthogonal complement of residual (+ transport)!
        k_g = R_OUT // 2
        k_r = R_OUT - k_g
        U_g = _svd_top(-G_seed, k_g)  # [D_CORE, k_g]
        E_src = E_seed - E_seed.mean(dim=0, keepdim=True)
        if T_seed is not None and float(T_seed.abs().max()) > 1e-12:
            E_src = E_src + 0.5 * T_seed
        # Project residual orthogonal to U_g so columns remain strictly orthonormal
        E_orth = E_src - (E_src @ U_g) @ U_g.T
        U_r = _svd_top(E_orth, k_r)
        # Re-orthonormalize via QR for numerical exactness
        Q, _ = torch.linalg.qr(torch.cat([U_g, U_r], dim=1), mode='reduced')
        return Q[:, :R_OUT].contiguous()

    raise ValueError(f"Unknown init_basis_mode: {mode}")


def materialize_hyper_slot_params(eta: Dict[str, torch.Tensor], birth_spec: Dict[str, Any],
                                  pfx: str) -> Dict[str, torch.Tensor]:
    dev = eta['hyper_U.weight'].device
    dt = eta['hyper_U.weight'].dtype
    seed_feats = birth_spec['seed_feats'].to(device=dev, dtype=dt)
    u_birth = birth_spec['u_birth'].to(device=dev, dtype=dt)
    U_e = birth_spec['U_e'].to(device=dev, dtype=dt)
    m_in_logit = birth_spec['m_in_logit_init'].to(device=dev, dtype=dt)
    noise = {k: v.to(device=dev, dtype=dt) for k, v in birth_spec['noise'].items()}

    h_seed = torch.tanh(lin(eta, 'seed_enc', seed_feats)).mean(dim=0)
    h_hyp = torch.tanh(lin(eta, 'hyper_h', torch.cat([h_seed, u_birth], dim=-1)))

    U_w = lin(eta, 'hyper_U', h_hyp).view(R_OUT, R_BILIN) + 0.02 * noise['U']
    B_w = lin(eta, 'hyper_B', h_hyp).view(R_OUT, 1) + 0.02 * noise['B']
    beta_c = 0.25 * torch.tanh(lin(eta, 'hyper_beta', h_hyp))
    A_scale = 0.1 + 0.1 * torch.tanh(lin(eta, 'hyper_A_scale', h_hyp)).unsqueeze(-1)
    V_scale = 0.1 + 0.1 * torch.tanh(lin(eta, 'hyper_V_scale', h_hyp)).unsqueeze(-1)

    return {
        pfx + 'm_in_logit': m_in_logit.clone(),
        pfx + 'U.weight': U_w,
        pfx + 'U.bias': torch.zeros(R_OUT, device=dev, dtype=dt),
        pfx + 'B.weight': B_w,
        pfx + 'B.bias': torch.zeros(R_OUT, device=dev, dtype=dt),
        pfx + 'beta_call': beta_c,
        pfx + 'A.weight': A_scale * noise['A'],
        pfx + 'A.bias': torch.zeros(R_OUT, device=dev, dtype=dt),
        pfx + 'V.weight': V_scale * noise['V'],
        pfx + 'V.bias': torch.zeros(R_BILIN, device=dev, dtype=dt),
        pfx + 'W.weight': 0.1 * noise['W'],
        pfx + 'W.bias': torch.zeros(R_BILIN, device=dev, dtype=dt),
        pfx + 'pi_out.weight': U_e.clone(),
        pfx + 'pi_out.bias': torch.zeros(D_CORE, device=dev, dtype=dt),
        pfx + 'phi1.weight': 0.15 * noise['phi1'],
        pfx + 'phi1.bias': torch.zeros(12, device=dev, dtype=dt),
        pfx + 'phi2.weight': 0.15 * noise['phi2'],
        pfx + 'phi2.bias': torch.zeros(D_PHI, device=dev, dtype=dt),
        pfx + 'gamma': torch.full((1,), 0.1, device=dev, dtype=dt),
        pfx + 'mlp1.weight': 0.1 * noise['mlp1'],
        pfx + 'mlp1.bias': torch.zeros(12, device=dev, dtype=dt),
        pfx + 'mlp2.weight': 0.05 * noise['mlp2'],
        pfx + 'mlp2.bias': torch.zeros(R_OUT, device=dev, dtype=dt),
        pfx + 'shift1.weight': 0.1 * noise['shift1'],
        pfx + 'shift1.bias': torch.zeros(R_SHIFT, device=dev, dtype=dt),
        pfx + 'shift2.weight': torch.zeros((D_AUG, R_SHIFT), device=dev, dtype=dt),
        pfx + 'shift2.bias': torch.zeros(D_AUG, device=dev, dtype=dt),
        pfx + 'gauge_P.weight': torch.eye(D_CORE, device=dev, dtype=dt),
        pfx + 'gauge_P.bias': torch.zeros(D_CORE, device=dev, dtype=dt),
    }


def spawn_hold_from_mep(state: Dict[str, Any], cfg: OmegaConfig,
                        force_spawn: bool = False) -> Tuple[Optional[OperatorSlot], Dict[str, Any]]:
    """Autonomous Hold operator formation with selectable Priority 1 filters & basis modes."""
    empty_slots = [s for s in state['slots'] if s.status == 'EMPTY']
    if not empty_slots:
        return None, {'reason': 'no_empty_slot', 'spawned': False}

    # Version-window + coordinate-drift compatibility filter (Section 10)
    cur_disp = float(state.get('cum_theta_disp', 0.0))
    recent = [
        r for r in state['M_ep']
        if (state['j'] - r['commit']) <= cfg.ver_window
        and (cur_disp - float(r.get('cum_disp', 0.0))) <= cfg.max_coord_drift
    ]
    if len(recent) < max(cfg.K_seed, cfg.K_nn + 2):
        # Fallback to time-window only if coordinate drift filter emptied buffer during fast warmup
        recent = [r for r in state['M_ep'] if (state['j'] - r['commit']) <= cfg.ver_window]
    if len(recent) < max(cfg.K_seed, cfg.K_nn + 2):
        return None, {'reason': 'insufficient_recent_mep', 'count': len(recent), 'spawned': False}

    dev = next(iter(state['theta'].values())).device
    dt = next(iter(state['theta'].values())).dtype
    N = len(recent)

    Q_mat = torch.stack([
        torch.cat([F.normalize(r['z_core'].to(dev, dt), dim=-1),
                   F.normalize(r['m'].to(dev, dt), dim=-1),
                   r['a_norm'].to(dev, dt)])
        for r in recent
    ])
    E_raw = torch.stack([r['e_res'].to(dev, dt) for r in recent])
    G_mat = torch.stack([r['g_down'].to(dev, dt) for r in recent])
    T_mat = torch.stack([r['tau_transport'].to(dev, dt) for r in recent])
    amp_ratios = torch.tensor([float(r.get('amp_ratio', 0.0)) for r in recent], device=dev, dtype=dt)
    dz_base_mat = torch.stack([r['dz_base'].to(dev, dt) for r in recent])

    # 1. Real Observation-Transition Predictability Gate (always computed for diagnostic visibility!)
    obs_diag = _compute_obs_predictability_gate(recent, cfg, state['root'], state['j'], dev, dt)

    # 2. Residual Preparation according to spawn_filter_mode
    deflate_removed_frac = 0.0
    if cfg.spawn_filter_mode == 'argon_deflation':
        # Argon's full s_ref linear deflation: E_def = E_raw - Gamma @ [z, m, a, 1]
        S_ref = torch.stack([
            torch.cat([r['z_core'].to(dev, dt), r['m'].to(dev, dt), r['a_norm'].to(dev, dt)])
            for r in recent
        ])
        E_work, deflate_removed_frac = _deflate_residuals(E_raw, S_ref, cfg.deflation_ridge)
    elif cfg.spawn_filter_mode in ('obs_plus_deflation', 'jaric_multistep'):
        # Targeted per-coordinate diagonal base-output deflation (no 16x16 overfitting on small N!)
        E_work, deflate_removed_frac = _deflate_residuals_diagonal(E_raw, dz_base_mat, max(cfg.deflation_ridge, 0.5))
    else:
        E_work = E_raw

    # Optional JARIC multi-step transport constructive interference blending (with amplification guard!)
    interf_scores = torch.zeros(N, device=dev, dtype=dt)
    mean_amp = float(amp_ratios.mean())
    stable_mask = (amp_ratios <= cfg.jaric_amp_cap).to(dtype=dt)
    interf_raw = 2.0 * (E_work * T_mat).sum(dim=-1) * stable_mask
    interf_pos = torch.relu(interf_raw)
    if cfg.spawn_filter_mode == 'jaric_multistep':
        # Combine instantaneous deflated residual with stable transported residual
        E_eff = E_work + cfg.jaric_interf_weight * (T_mat * stable_mask.unsqueeze(-1))
        interf_scores = interf_pos
    else:
        E_eff = E_work

    E_centered = E_eff - E_eff.mean(dim=0, keepdim=True)
    E_norm = F.normalize(E_centered, dim=-1, eps=1e-8)

    dists = torch.cdist(Q_mat, Q_mat) + torch.eye(N, device=dev, dtype=dt) * 1e6
    k_nn = min(cfg.K_nn, N - 1)
    nn_idx = dists.topk(k_nn, largest=False).indices
    coh = torch.relu((E_norm.unsqueeze(1) * E_norm[nn_idx]).sum(dim=-1).mean(dim=-1))
    prio = (E_eff.square().sum(dim=-1) + cfg.jaric_interf_weight * interf_scores) * (coh ** 2)
    best_idx = int(prio.argmax())
    best_coh = float(coh[best_idx])

    # Permutation-Null Threshold on residual coherence
    pgen = torch.Generator(device='cpu').manual_seed(state['root'] * 1009 + state['j'] * 37 + 13)
    null_maxes = []
    for _ in range(cfg.n_perm_null):
        perm = torch.randperm(N, generator=pgen).to(dev)
        Ep = E_norm[perm]
        coh_p = torch.relu((Ep.unsqueeze(1) * Ep[nn_idx]).sum(dim=-1).mean(dim=-1))
        null_maxes.append(float(coh_p.max()))
    null_maxes.sort()
    tau_null_95 = null_maxes[int(0.95 * (len(null_maxes) - 1))]
    eff_thresh = max(cfg.tau_coh, tau_null_95 + cfg.coh_margin)
    res_coh_pass = best_coh >= eff_thresh

    # Mode-specific gate decision
    if cfg.spawn_filter_mode == 'v21_residual':
        gate_pass = res_coh_pass
    elif cfg.spawn_filter_mode == 'obs_coherence':
        gate_pass = bool(obs_diag['obs_pass'])
    elif cfg.spawn_filter_mode == 'argon_deflation':
        gate_pass = res_coh_pass
    elif cfg.spawn_filter_mode in ('obs_plus_deflation', 'jaric_multistep'):
        gate_pass = bool(obs_diag['obs_pass']) and res_coh_pass
    else:
        raise ValueError(f"Unknown spawn_filter_mode: {cfg.spawn_filter_mode}")

    diag = {
        'filter_mode': cfg.spawn_filter_mode,
        'basis_mode': cfg.init_basis_mode,
        'best_coh': round(best_coh, 5),
        'tau_null_95': round(tau_null_95, 5),
        'eff_thresh': round(eff_thresh, 5),
        'res_coh_pass': res_coh_pass,
        'obs_r2': round(float(obs_diag['obs_r2']), 5),
        'obs_r2_null95': round(float(obs_diag['obs_r2_null95']), 5),
        'obs_r2_thresh': round(float(obs_diag['obs_r2_thresh']), 5),
        'obs_pass': bool(obs_diag['obs_pass']),
        'cross_ep_r2': None if obs_diag['cross_ep_r2'] is None else round(float(obs_diag['cross_ep_r2']), 5),
        'deflate_removed_frac': round(deflate_removed_frac, 5),
        'mean_transport_amp': round(mean_amp, 5),
        'mean_pos_interference': round(float(interf_pos.mean()), 5),
        'version_span': int(max(r['commit'] for r in recent) - min(r['commit'] for r in recent)),
        'max_coord_drift_in_win': round(max(cur_disp - float(r.get('cum_disp', 0.0)) for r in recent), 5),
    }

    if (not force_spawn) and (not gate_pass):
        diag['spawned'] = False
        return None, diag

    # Select coherent seed cluster around anchor
    anchor_cos = (E_norm @ E_norm[best_idx]).clamp_min(0.0)
    seed_score = anchor_cos / (dists[best_idx] + 0.1)
    k_seed = min(cfg.K_seed, N)
    seed_ids = seed_score.topk(k_seed).indices.tolist()
    S_seed = [recent[i] for i in seed_ids]

    E_seed = torch.stack([E_eff[i] for i in seed_ids])
    G_seed = torch.stack([G_mat[i] for i in seed_ids])
    T_seed = torch.stack([T_mat[i] for i in seed_ids])
    S_aug_seed = torch.stack([r['s_aug'].to(dev, dt) for r in S_seed])

    U_e = _build_operator_output_basis(E_seed, G_seed, T_seed if cfg.spawn_filter_mode == 'jaric_multistep' else None, cfg.init_basis_mode)

    proj_e = (E_seed @ U_e).norm(dim=-1)
    s_cent = S_aug_seed - S_aug_seed.mean(dim=0)
    e_cent_1 = proj_e - proj_e.mean()
    corr_in = (s_cent.T @ e_cent_1).abs() / (s_cent.norm(dim=0) * e_cent_1.norm() + 1e-8)
    m_prob = (0.2 + 0.6 * corr_in).clamp(0.1, 0.9)
    m_in_logit_init = torch.log(m_prob / (1.0 - m_prob))

    seed_feats = torch.stack([
        torch.cat([r['z_core'].to(dev, dt), r['m'].to(dev, dt), r['a_norm'].to(dev, dt), r['e_res'].to(dev, dt)])
        for r in S_seed
    ])

    slot = empty_slots[0]
    cid = state['next_creation_id']
    state['next_creation_id'] += 1
    state['total_spawns'] = state.get('total_spawns', 0) + 1

    ngen = torch.Generator(device='cpu').manual_seed(state['root'] * 7919 + state['j'] * 101 + slot.slot_id + cid * 13)
    noise = {
        'U': torch.randn((R_OUT, R_BILIN), generator=ngen, dtype=dt),
        'B': torch.randn((R_OUT, 1), generator=ngen, dtype=dt),
        'A': torch.randn((R_OUT, D_AUG), generator=ngen, dtype=dt),
        'V': torch.randn((R_BILIN, D_AUG + 1), generator=ngen, dtype=dt),
        'W': torch.randn((R_BILIN, D_AUG + 1), generator=ngen, dtype=dt),
        'phi1': torch.randn((12, D_AUG), generator=ngen, dtype=dt),
        'phi2': torch.randn((D_PHI, 12), generator=ngen, dtype=dt),
        'mlp1': torch.randn((12, D_AUG + 1), generator=ngen, dtype=dt),
        'mlp2': torch.randn((R_OUT, 12), generator=ngen, dtype=dt),
        'shift1': torch.randn((R_SHIFT, D_AUG + 1), generator=ngen, dtype=dt),
    }

    ordered_live = sorted([s for s in state['slots'] if s.status == 'LIVE'], key=lambda x: x.creation_id)
    slot.status = 'HOLD'
    slot.creation_id = cid
    slot.rev += 1
    slot.epistemic_tag = 'UNVERIFIED_CANDIDATE'
    slot.promo_source = 'NONE'
    slot.callable_parents = tuple(s.slot_id for s in ordered_live)
    slot.callable_parent_cids = tuple(s.creation_id for s in ordered_live)
    slot.birth_block = state['j']
    slot.mature_blocks = 0
    slot.live_scale = 0.0
    slot.p_ctx = 1.0
    slot.mu = S_aug_seed.mean(dim=0).detach().cpu()
    slot.inv_var = (1.0 / (S_aug_seed.var(dim=0, unbiased=False) + 0.25)).detach().cpu()
    slot.recent_b_gains = []
    slot.recent_h4_gains = []
    slot.episode_gains = {}
    slot.avpe_wealth = 1.0
    slot.avpe_steps = 0
    slot.witnesses = []
    slot.birth_spec = {
        'pending_meta_credit': True,
        'seed_feats': seed_feats.detach().cpu().clone(),
        'u_birth': state['u'].detach().cpu().clone(),
        'U_e': U_e.detach().cpu().clone(),
        'm_in_logit_init': m_in_logit_init.detach().cpu().clone(),
        'noise': noise,
        'birth_block': state['j'],
        'birth_eta_hash': param_hash(state['eta']),
        'init_basis_mode': cfg.init_basis_mode,
        'spawn_filter_mode': cfg.spawn_filter_mode,
    }

    pfx = f'op_{slot.slot_id}.'
    with torch.no_grad():
        init_p = materialize_hyper_slot_params(state['eta'], slot.birth_spec, pfx)
        for k, val in init_p.items():
            state['theta'][k] = val.detach().clone().requires_grad_(True)
            state['v_theta'][k] = torch.zeros_like(val)

    g_init = float(torch.sigmoid(state['eta']['gate_bias_0'].detach()).item())
    state['last_g_hold_map'][slot.slot_id] = g_init
    diag['spawned'] = True
    diag['slot_id'] = slot.slot_id
    diag['creation_id'] = slot.creation_id
    return slot, diag


def retire_hold_slot(state: Dict[str, Any], sl: OperatorSlot):
    """Safely retires a failed/stagnant Hold slot and resets its slot buffers for future reuse.
    Because creation_id is globally monotonic and parents verify creation_id, slot reuse cannot cycle."""
    assert sl.status == 'HOLD'
    pfx = f'op_{sl.slot_id}.'
    with torch.no_grad():
        for k in list(state['v_theta'].keys()):
            if k.startswith(pfx):
                state['v_theta'][k] = torch.zeros_like(state['theta'][k])
    sl.status = 'EMPTY'
    sl.epistemic_tag = 'UNVERIFIED_CANDIDATE'
    sl.promo_source = 'NONE'
    sl.callable_parents = ()
    sl.callable_parent_cids = ()
    sl.mature_blocks = 0
    sl.live_scale = 0.0
    sl.p_ctx = 1.0
    sl.mu = None
    sl.inv_var = None
    sl.recent_b_gains = []
    sl.recent_h4_gains = []
    sl.episode_gains = {}
    sl.avpe_wealth = 1.0
    sl.avpe_steps = 0
    sl.witnesses = []
    sl.birth_spec = None
    state['last_g_hold_map'].pop(sl.slot_id, None)


# =============================================================================
# PRIORITY 2: BOUNDED-BETTING AVPE ELIGIBILITY CHECK
# =============================================================================
def evaluate_hold_promotion_eligibility(sl: OperatorSlot, state: Dict[str, Any], cfg: OmegaConfig) -> Dict[str, Any]:
    """Evaluates whether a Hold slot meets promotion eligibility under either
    'heuristic_3block' or mathematically valid 'bounded_avpe'."""
    matured = sl.mature_blocks >= cfg.N_mature
    mean_recent = (sum(sl.recent_b_gains[-cfg.N_mature:]) / cfg.N_mature) if len(sl.recent_b_gains) >= cfg.N_mature else 0.0
    h4_recent = (sum(sl.recent_h4_gains[-cfg.N_mature:]) / len(sl.recent_h4_gains[-cfg.N_mature:])) if sl.recent_h4_gains else 0.0

    # Cross-episode positive sign stability
    ep_means = [sum(v) / len(v) for v in sl.episode_gains.values() if v]
    sign_stab = (sum(1 for x in ep_means if x > 0.0) / len(ep_means)) if ep_means else 0.0
    n_eps = len(ep_means)

    if cfg.promo_rule == 'heuristic_3block':
        eligible = matured and (mean_recent > cfg.delta_prom)
        return {
            'rule': 'heuristic_3block',
            'matured': matured,
            'mean_recent_gain': mean_recent,
            'h4_recent_gain': h4_recent,
            'sign_stab': sign_stab,
            'n_episodes': n_eps,
            'avpe_wealth': sl.avpe_wealth,
            'eligible': eligible,
        }

    if cfg.promo_rule == 'bounded_avpe':
        # Multiplicity-adjusted anytime-valid threshold: E_t >= M_cand / alpha
        # Under bounded null E[Y_t | F_{t-1}] <= 0 with Y_t = clip(d_t / c, -1, 1),
        # Ville's inequality guarantees P(exists t: E_t >= M_cand / alpha) <= alpha / M_cand!
        m_cand = max(1, int(state.get('total_spawns', 1)))
        thresh = m_cand / max(1e-6, cfg.avpe_alpha)
        wealth_ok = sl.avpe_wealth >= thresh
        # Require cross-episode sign stability when >= 2 episodes have been observed
        sign_ok = (sign_stab >= cfg.avpe_min_sign_stab) if n_eps >= 2 else (mean_recent > cfg.delta_prom)
        h4_ok = h4_recent >= -cfg.avpe_h4_tol
        eligible = matured and wealth_ok and sign_ok and h4_ok
        return {
            'rule': 'bounded_avpe',
            'matured': matured,
            'mean_recent_gain': mean_recent,
            'h4_recent_gain': h4_recent,
            'sign_stab': sign_stab,
            'n_episodes': n_eps,
            'avpe_wealth': sl.avpe_wealth,
            'avpe_threshold': thresh,
            'wealth_ok': wealth_ok,
            'sign_ok': sign_ok,
            'h4_ok': h4_ok,
            'eligible': eligible,
        }

    raise ValueError(f"Unknown promo_rule: {cfg.promo_rule}")


# =============================================================================
# 2-STEP ITERATIVE META-SCRATCHPAD, TARGETS, HOLD GATES & EXPLICIT ORDER SWAP
# =============================================================================
def trajectory_context(eta: Dict[str, torch.Tensor], x_A: torch.Tensor, cfg: OmegaConfig) -> torch.Tensor:
    d_traj = cfg.d_traj
    h_f = x_A.new_zeros(d_traj)
    fwd = []
    for t in range(x_A.shape[0]):
        h_f = gru_cell(eta, 'traj_fwd', x_A[t], h_f)
        fwd.append(h_f)
    H_f = torch.stack(fwd)
    if not cfg.use_bwd:
        return H_f
    h_b = x_A.new_zeros(d_traj)
    bwd = [None] * x_A.shape[0]
    for t in range(x_A.shape[0] - 1, -1, -1):
        h_b = gru_cell(eta, 'traj_bwd', x_A[t], h_b)
        bwd[t] = h_b
    return torch.cat([H_f, torch.stack(bwd)], dim=-1)


def meta_scratchpad_targets_and_gates(
    eta: Dict[str, torch.Tensor],
    ref: Dict[str, Any],
    h_A: torch.Tensor,
    u_i: torch.Tensor,
    c_prev: torch.Tensor,
    slots_m: torch.Tensor,
    theta_ref_det: Dict[str, torch.Tensor],
    live_slots: List[OperatorSlot],
    hold_slots: List[OperatorSlot],
    step_i: int,
    cfg: OmegaConfig,
    override_meta_slots: Optional[torch.Tensor] = None,
    override_basis_mode: str = 'normal',
    #   'normal' | 'blocked' | 'sham' | 'force_order_ab' | 'force_order_ba'
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """2-Step Sequential Operator-Calling Meta-Scratchpad + Anchored Free Target + Hold Gates.
    Supports explicit O_b o O_a ('force_order_ab') vs O_a o O_b ('force_order_ba') swap for M7b!"""
    u_next = gru_cell(eta, 'life', torch.cat([c_prev, c_prev.new_tensor([step_i / max(cfg.K_inner - 1, 1)])]), u_i)

    N_pairs = len(ref['t'])
    hs = h_A[ref['s']]
    us = u_next.expand(N_pairs, -1)
    z_pred = ref['pred']
    z_end = ref['z'][ref['s']]
    m_start = ref['m'][ref['t']]
    k_oh = ref['k_oh']

    mem_src = slots_m if override_meta_slots is None else override_meta_slots
    q_ep = lin(eta, 'q_ep', torch.cat([hs, us, z_pred, m_start, k_oh], dim=-1))
    r_ep, _ = episodic_read(eta, q_ep, mem_src, enabled=(cfg.enable_memory and mem_src.shape[0] > 0))

    ordered_live = sorted(live_slots, key=lambda s: (s.creation_id, s.rev))
    live_by_id = {s.slot_id: s for s in ordered_live}

    use_basis_now = cfg.use_meta_basis and (len(ordered_live) > 0) and (override_basis_mode != 'blocked')
    if use_basis_now:
        tok_list = []
        for sl in ordered_live:
            op_out = ref['live_outs'][sl.slot_id][ref['t']]
            op_res = ref['z'][ref['s']] - (ref['z'][ref['t']] + op_out)
            lie_proj = op_out * (ref['z'][ref['s']] - z_pred)
            nu_v = ref['live_nus'][sl.slot_id][ref['t']].unsqueeze(-1)
            phi_v = ref['live_phis'][sl.slot_id][ref['t']]
            raw_tok = torch.cat([op_out, op_res, lie_proj, nu_v, phi_v], dim=-1)
            if override_basis_mode == 'sham':
                raw_tok = raw_tok.clone()
                raw_tok[..., ::2] = -raw_tok[..., ::2]
            tok_list.append(torch.tanh(lin(eta, 'op_proj', raw_tok)))
        op_tokens = torch.stack(tok_list, dim=1)
        K_op = lin(eta, 'op_k', op_tokens)
        V_op = lin(eta, 'op_v', op_tokens)

        if override_basis_mode in ('force_order_ab', 'force_order_ba') and len(ordered_live) >= 2:
            # Explicit deterministic sequential operator composition test:
            # force_order_ab: Step1 selects Op0 -> z_mid -> Step2 applies Op1  (O_1 o O_0)
            # force_order_ba: Step1 selects Op1 -> z_mid -> Step2 applies Op0  (O_0 o O_1)
            first_idx = 0 if override_basis_mode == 'force_order_ab' else 1
            second_idx = 1 if override_basis_mode == 'force_order_ab' else 0
            a1 = hs.new_zeros((N_pairs, len(ordered_live)))
            a1[:, first_idx] = 1.0
            xi_1 = torch.cat([torch.einsum('nk,nkd->nd', a1, V_op),
                              torch.einsum('nk,nkd->nd', a1, V_op)], dim=-1)
            z_mid = z_pred + lin(eta, 'op_mid', xi_1)
            s_aug_mid = torch.cat([z_mid, ref['s_aug'][ref['t']][:, D_CORE:]], dim=-1)
            a_pair = ref['a_first'][ref['t']]
            _, dz2, _ = run_operator_recursive(theta_ref_det, ordered_live[second_idx], s_aug_mid, a_pair, live_by_id, cfg)
            xi_2 = dz2
        else:
            q1_h1 = lin(eta, 'op_q1_h1', hs)
            q1_h2 = lin(eta, 'op_q1_h2', hs)
            a1_h1 = torch.softmax(torch.einsum('nd,nkd->nk', q1_h1, K_op) / (math.sqrt(D_OP_TOK) * 0.5), dim=-1)
            a1_h2 = torch.softmax(torch.einsum('nd,nkd->nk', q1_h2, K_op) / (math.sqrt(D_OP_TOK) * 0.5), dim=-1)
            xi_1 = torch.cat([torch.einsum('nk,nkd->nd', a1_h1, V_op),
                              torch.einsum('nk,nkd->nd', a1_h2, V_op)], dim=-1)

            if cfg.use_step2_scratchpad:
                z_mid = z_pred + lin(eta, 'op_mid', xi_1)
                s_aug_mid = torch.cat([z_mid, ref['s_aug'][ref['t']][:, D_CORE:]], dim=-1)
                a_pair = ref['a_first'][ref['t']]
                step2_list = []
                for sl in ordered_live:
                    _, dz2, _ = run_operator_recursive(theta_ref_det, sl, s_aug_mid, a_pair, live_by_id, cfg)
                    if override_basis_mode == 'sham':
                        dz2 = dz2.clone()
                        dz2[..., ::2] = -dz2[..., ::2]
                    step2_list.append(dz2)
                step2_stack = torch.stack(step2_list, dim=1)
                q2 = lin(eta, 'op_q2', torch.cat([hs, xi_1], dim=-1))
                a2 = torch.softmax(torch.einsum('nd,nkd->nk', q2, K_op) / math.sqrt(D_OP_TOK), dim=-1)
                xi_2 = torch.einsum('nk,nkd->nd', a2, step2_stack)
            else:
                xi_2 = hs.new_zeros((N_pairs, D_CORE))
    else:
        xi_1 = hs.new_zeros((N_pairs, 2 * D_OP_TOK))
        xi_2 = hs.new_zeros((N_pairs, D_CORE))

    u_tilde = torch.tanh(lin(eta, 'g_meta', torch.cat([
        hs, us, z_pred, z_end, m_start, r_ep, xi_1, xi_2, k_oh
    ], dim=-1)))
    alpha_anc = torch.sigmoid(eta['beta_anc'])
    delta_free = lin(eta, 'W_free', u_tilde)
    z_tilde = alpha_anc * z_end.detach() + delta_free + xi_2

    if len(hold_slots) > 0:
        u_pool = u_tilde.mean(dim=0)
        g_list = []
        for sl in hold_slots:
            h_stat = ref['hold_stats'][sl.slot_id]
            logit_c = lin(eta, 'gate_head', torch.cat([u_pool, h_stat], dim=-1)) + eta['gate_bias_0']
            g_list.append(torch.sigmoid(logit_c).squeeze(-1))
        g_hold = torch.stack(g_list)
    else:
        g_hold = hs.new_zeros((0,))

    return z_tilde, g_hold, u_next


# =============================================================================
# ANTI-BYPASS EVIDENCE-ONLY GAUGE TRANSPORT & WITNESSES (Fixed a_prev vs a_w!)
# =============================================================================
def apply_real_counterexamples_to_witnesses(state: Dict[str, Any], ce_events: List[Dict[str, Any]], cfg: OmegaConfig):
    if not ce_events:
        return
    live_slots = [s for s in state['slots'] if s.status == 'LIVE']
    for sl in live_slots:
        for ev in ce_events:
            if ev.get('slot_id') != sl.slot_id:
                continue
            ev_o = ev['o_vec']
            for w in sl.witnesses:
                dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(ev_o, w['o_vec'])))
                if dist < 0.35:
                    w['ce_hits'] = w.get('ce_hits', 0) + 1
                    if w['ce_hits'] >= cfg.ce_min_hits:
                        w['mask'] = max(0.0, w['mask'] * 0.25)


def valid_domain_masked_gauge_loss(theta: Dict[str, torch.Tensor], live_slots: List[OperatorSlot],
                                   slots_m: torch.Tensor, cfg: OmegaConfig) -> torch.Tensor:
    dev = next(iter(theta.values())).device
    dt = next(iter(theta.values())).dtype
    if not cfg.use_elastic_gauge:
        return torch.tensor(0.0, device=dev, dtype=dt)

    ordered_live = sorted(live_slots, key=lambda s: (s.creation_id, s.rev))
    live_by_id = {s.slot_id: s for s in ordered_live}
    total = torch.tensor(0.0, device=dev, dtype=dt)
    count = 0

    for sl in ordered_live:
        if not sl.witnesses:
            continue
        for w in sl.witnesses:
            mask_val = float(w['mask'])
            if mask_val <= 1e-6:
                continue
            o_t = torch.tensor(w['o_vec'], device=dev, dtype=dt)
            a_prev = torch.tensor([w['a_prev']], device=dev, dtype=dt)
            m_prev = w['m_prev'].to(device=dev, dtype=dt)
            a_w = torch.tensor([w['a_w']], device=dev, dtype=dt, requires_grad=True)
            z_core, m_cur, _, _ = observe_core(theta, o_t, a_prev, m_prev, slots_m, cfg)
            s_aug = w['s_aug_ref'].to(device=dev, dtype=dt).clone()
            s_aug = torch.cat([z_core, m_cur, a_w, s_aug[D_CORE + D_MEM + 1:]], dim=-1)
            _, dz_k, _ = run_operator_recursive(theta, sl, s_aug, a_w, live_by_id, cfg)
            z_out = z_core + sl.live_scale * dz_k
            pred = predict_obs(theta, z_out, cfg)
            val_loss = ((pred['logp'] if cfg.is_discrete else pred['mu']) - w['y_ref'].to(dev, dt)).square().mean()
            jac_loss = torch.tensor(0.0, device=dev, dtype=dt)
            if cfg.lam_gauge_jac > 0 and 'J_a_ref' in w:
                target_out = pred['logp'].sum() if cfg.is_discrete else pred['mu'].sum()
                j_a = torch.autograd.grad(target_out, a_w, create_graph=True, retain_graph=True)[0]
                jac_loss = (j_a - w['J_a_ref'].to(dev, dt)).square().mean()
            total = total + mask_val * (val_loss + cfg.lam_gauge_jac * jac_loss)
            count += 1
    return total / max(1, count)


def measure_witness_retention_loss(state: Dict[str, Any]) -> float:
    """Computes current detached gauge witness error across all Live slots for real WitnessDrop cost."""
    live_slots = [s for s in state['slots'] if s.status == 'LIVE' and s.witnesses]
    if not live_slots:
        return 0.0
    slots_m = slots_m_from_mep(state['M_ep'], next(iter(state['theta'].values())), state['j'])
    with torch.enable_grad():
        val = valid_domain_masked_gauge_loss(detached_dict(state['theta'], grad=False), live_slots, slots_m, state['cfg'])
    return float(val.detach().item())


# =============================================================================
# COLLECTION (LIVE OR EXTERNAL STREAM), M_EP WITH NEXT-OBS & TRANSPORT, REPLAY
# =============================================================================
def slots_m_from_mep(M_ep: List[Dict[str, Any]], like: torch.Tensor, block_j: int) -> torch.Tensor:
    if not M_ep:
        return like.new_zeros((0, D_MEM))
    assert all(r['available'] <= block_j and hash_tensor(r['m']) == r['sha_m'] for r in M_ep)
    return torch.stack([r['m'] for r in M_ep]).to(device=like.device, dtype=like.dtype)


def make_mep_record(
    m: torch.Tensor, m_prev: torch.Tensor, z_core: torch.Tensor,
    a_prev: float, a_norm: float,
    e_res: torch.Tensor, dz_base: torch.Tensor, g_down: torch.Tensor,
    tau_transport: torch.Tensor, amp_ratio: float,
    s_aug: torch.Tensor,
    o_prev_vec: List[float], o_vec: List[float], o_next_vec: List[float], o_next_int: int,
    clock: int, episode: int, local: int, phase: str, ver: str, block_j: int,
    view_ids: Tuple[str, ...], cum_disp: float,
) -> Dict[str, Any]:
    m_cpu = m.detach().clone().cpu()
    mp_cpu = m_prev.detach().clone().cpu()
    z_cpu = z_core.detach().clone().cpu()
    e_cpu = e_res.detach().clone().cpu()
    dzb_cpu = dz_base.detach().clone().cpu()
    gd_cpu = g_down.detach().clone().cpu()
    tau_cpu = tau_transport.detach().clone().cpu()
    s_cpu = s_aug.detach().clone().cpu()
    return {
        'id': f'{block_j}:{phase}:{clock}',
        'm': m_cpu,
        'm_prev': mp_cpu,
        'sha_m': hash_tensor(m_cpu),
        'z_core': z_cpu,
        'a_prev': float(a_prev),
        'a_norm': torch.tensor([float(a_norm)], dtype=m_cpu.dtype),
        'e_res': e_cpu,
        'dz_base': dzb_cpu,
        'g_down': gd_cpu,
        'tau_transport': tau_cpu,
        'amp_ratio': float(amp_ratio),
        's_aug': s_cpu,
        # Real observation transition payload (Section 6.1)
        'o_prev_vec': list(o_prev_vec),
        'o_vec': list(o_vec),
        'o_next_vec': list(o_next_vec),
        'o_next_int': int(o_next_int),
        'sha_obs': hash_floats(list(o_vec) + list(o_next_vec)),
        'version': ver,
        'cum_disp': float(cum_disp),
        'clock': int(clock),
        'episode': int(episode),
        'local': int(local),
        'phase': phase,
        'commit': int(block_j),
        'available': int(block_j + 1),
        'view_ids': view_ids,
        'provenance': 'REAL_LIVE_ORIGINAL',
        'obs_provenance': 'REAL_OBS_TRANSITION',
    }


def collect_phase(
    theta: Dict[str, torch.Tensor], live_slots: List[OperatorSlot],
    hold_slots: List[OperatorSlot], g_hold: torch.Tensor,
    slots_m: torch.Tensor, view_ids: Tuple[str, ...],
    world: Optional[ScalarWorld], entry: Tuple[List[float], int, float, torch.Tensor],
    n_steps: int, phase: str, block_j: int, ver: str, cfg: OmegaConfig,
    cum_disp: float = 0.0,
    forced_actions: Optional[List[float]] = None,
    external_trace: Optional[Dict[str, Any]] = None,
    external_meta: Optional[Dict[str, int]] = None,
):
    """Real environment collection OR exact external-stream replay (for unified Shadow Keep!).

    Computes real downstream gradient g_down = d L_obs(o_{t+1}) / d z_next_known (strictly
    from real observed o_{t+1}, zero oracle leakage!) and directional multi-step recurrent
    transport tau_t = J_{t, t-1} e_{t-1} + J_{t, t-1} tau_{t-1} within episode boundaries.
    """
    dev = next(iter(theta.values())).device
    dt = next(iter(theta.values())).dtype
    o_vec, o_int, a_prev, m = entry
    o_prev_vec = list(o_vec)
    obs_vecs = [list(o_vec)]
    obs_ints = [int(o_int)]
    acts: List[float] = []
    pred_records: List[torch.Tensor] = []
    ms, zs, pending, ce_events = [], [], [], []
    decisions: List[str] = []

    archive_pending = []
    need_records = cfg.enable_memory and phase in ('A', 'B')
    e_prev_step: Optional[torch.Tensor] = None
    tau_prev_step: Optional[torch.Tensor] = None
    clock_cur = int(external_meta['clock_start']) if external_meta is not None else int(world.clock)
    ep_cur = int(external_meta['episode']) if external_meta is not None else int(world.episode)
    local_cur = int(external_meta['local_start']) if external_meta is not None else int(world.local)

    with torch.no_grad():
        for t in range(n_steps):
            m_prev = m.clone()
            o_t = torch.tensor(o_vec, device=dev, dtype=dt)
            a_p_t = torch.tensor([a_prev], device=dev, dtype=dt)
            z_core, m, r, _ = observe_core(theta, o_t, a_p_t, m_prev, slots_m, cfg)
            ms.append(m.clone())
            zs.append(z_core.clone())

            if external_trace is not None:
                a = float(external_trace['acts'][t])
            elif forced_actions is not None:
                a = float(forced_actions[t])
            else:
                a = float(world.act_exogenous())
            a_t = torch.tensor([a], device=dev, dtype=dt)
            tr = transition_unified(theta, z_core, m, r, a_t, live_slots, hold_slots, g_hold, cfg)
            pred = predict_obs(theta, tr['z_next'], cfg)
            nu_f, dis_f = _host_scalars([tr['nu_max'], tr['disagreement']])
            decisions.append(p11_decision(nu_f, dis_f, cfg))

            if cfg.is_discrete:
                pred_records.append(pred['logp'].clone())
            else:
                pred_records.append(torch.cat([pred['mu'], pred['logstd']], dim=-1).clone())

            # Directional multi-step recurrent Jacobian transport of previous residuals within same episode!
            tau_t = torch.zeros_like(z_core)
            amp_ratio = 0.0
            if need_records and e_prev_step is not None:
                carry = e_prev_step + (0.5 * tau_prev_step if tau_prev_step is not None else 0.0)
                c_norm = float(carry.norm())
                if c_norm > 1e-8:
                    eps_fd = 1e-3
                    tr_p = transition_unified(
                        theta, z_core + (eps_fd / c_norm) * carry, m, r, a_t,
                        live_slots, hold_slots, g_hold, cfg
                    )
                    tau_t = ((tr_p['z_next_known'] - tr['z_next_known']) / eps_fd) * c_norm
                    amp_ratio = float(tau_t.norm()) / c_norm

            # Real environment transition (or exact paired external observation stream for Shadow)
            if external_trace is not None:
                o_next_vec = list(external_trace['obs_vecs'][t + 1])
                o_next_int = int(external_trace['obs_ints'][t + 1])
                clock_cur += 1
                local_cur += 1
            else:
                o_next_vec, o_next_int = world.step(a)
                clock_cur = int(world.clock)
                ep_cur = int(world.episode)
                local_cur = int(world.local)

            obs_vecs.append(list(o_next_vec))
            obs_ints.append(int(o_next_int))
            acts.append(float(a))

            # Posterior & residual AFTER observing o_{t+1}
            y_v = torch.tensor(o_next_vec, device=dev, dtype=dt)
            y_i = torch.tensor(o_next_int, device=dev, dtype=torch.long)
            if need_records:
                z_next_post, _, _, _ = observe_core(theta, y_v, a_t, m, slots_m, cfg)
                e_res = z_next_post - tr['z_next_known']
            step_err = float(obs_nll(pred, y_v, y_i, cfg)) if live_slots else 0.0

            # Optional DFEV contextual belief update (Priority 2, only when enabled)
            if cfg.use_dfev_context and len(live_slots) > 0:
                base_pred = predict_obs(theta, z_core + tr['dz_base'], cfg)
                base_err = float(obs_nll(base_pred, y_v, y_i, cfg))
                for sl in live_slots:
                    if float(tr['live_nus'][sl.slot_id]) >= 0.25:
                        delta_ctx = base_err - step_err  # positive if Live ensemble helped
                        logit = math.log(max(sl.p_ctx, 1e-4) / max(1.0 - sl.p_ctx + 1e-4, 1e-4))
                        logit = max(-3.0, min(3.0, logit + cfg.dfev_lr * max(-2.0, min(2.0, delta_ctx))))
                        sl.p_ctx = max(0.05, min(1.0, 1.0 / (1.0 + math.exp(-logit))))

            if step_err > cfg.ce_err_thresh and len(live_slots) > 0:
                for sl in live_slots:
                    if float(tr['live_nus'][sl.slot_id]) >= cfg.theta_app:
                        ce_events.append({'slot_id': sl.slot_id, 'o_vec': list(o_vec), 'err': step_err})

            if need_records and (t % max(1, cfg.mep_stride) == 0 or float(e_res.norm()) > 1.5):
                # g_down is only consumed by the archived record. Defer its independent computation.
                archive_pending.append(dict(
                    m=m, m_prev=m_prev, z_core=z_core,
                    a_prev=a_prev, a_norm=a,
                    e_res=e_res, dz_base=tr['dz_base'], g_down=None,
                    tau_transport=tau_t, amp_ratio=amp_ratio,
                    s_aug=tr['s_aug'],
                    o_prev_vec=o_prev_vec, o_vec=o_vec, o_next_vec=o_next_vec, o_next_int=o_next_int,
                    clock=clock_cur, episode=ep_cur, local=local_cur,
                    phase=phase, ver=ver, block_j=block_j, view_ids=view_ids, cum_disp=cum_disp,
                    _z_known=tr['z_next_known'].detach(), _y_v=y_v, _y_i=y_i,
                ))

            if need_records:
                e_prev_step = e_res.detach()
                tau_prev_step = tau_t.detach() if amp_ratio <= cfg.jaric_amp_cap else torch.zeros_like(tau_t)
            o_prev_vec = list(o_vec)
            o_vec, o_int, a_prev = o_next_vec, o_next_int, a

    if archive_pending:
        # Exact per-record gradients: sum independent per-record NLLs, never average over records.
        # No meta-gradient crosses archival storage in the frozen contract.
        with torch.enable_grad():
            zz = torch.stack([rec.pop('_z_known') for rec in archive_pending]).detach().requires_grad_(True)
            yy = torch.stack([rec.pop('_y_v') for rec in archive_pending])
            yi = torch.stack([rec.pop('_y_i') for rec in archive_pending])
            pp = predict_obs(theta, zz, cfg)
            if cfg.is_discrete:
                loss = -pp['logp'].gather(-1, (yi+31).unsqueeze(-1)).sum()
            else:
                mu, ls = pp['mu'], pp['logstd']
                loss = (0.5*((yy-mu).square()/torch.exp(2.0*ls)+2.0*ls+math.log(2.0*math.pi))).mean(dim=-1).sum()
            gd = torch.autograd.grad(loss, zz)[0].detach()
        keys = ('m','m_prev','z_core','e_res','dz_base','g_down','tau_transport','s_aug')
        for rec, g in zip(archive_pending, gd): rec['g_down'] = g
        sizes = [archive_pending[0][k].numel() for k in keys]
        # All archive fields are same dtype, fixed size, detached and preserve original bytes.
        pack = torch.stack([torch.cat([rec[k].detach().reshape(-1) for k in keys]) for rec in archive_pending]).cpu()
        for rec, row in zip(archive_pending, pack):
            for k, v in zip(keys, row.split(sizes)): rec[k] = v.reshape(rec[k].shape)
            pending.append(make_mep_record(**rec))

    trace = {
        'obs_vecs': obs_vecs,
        'obs_ints': obs_ints,
        'acts': acts,
        'pred_1step': torch.stack(pred_records),
        'm': torch.stack(ms),
        'z': torch.stack(zs),
        'decisions': decisions,
        'clock_start': int(external_meta['clock_start']) if external_meta is not None else int(world.clock - n_steps),
        'episode': ep_cur,
        'local_start': int(external_meta['local_start']) if external_meta is not None else int(world.local - n_steps),
    }
    return trace, pending, (o_vec, o_int, a_prev, m.detach().clone()), ce_events


def replay_posterior(theta: Dict[str, torch.Tensor], trace: Dict[str, Any],
                     entry: Tuple[List[float], int, float, torch.Tensor],
                     slots_m: torch.Tensor, cfg: OmegaConfig, terminal: bool = True):
    dev = next(iter(theta.values())).device
    dt = next(iter(theta.values())).dtype
    _, _, a_prev, m = entry
    n = len(trace['acts'])
    zs, ms, rs = [], [], []
    # Pre-stage exogenous trace in two transfers instead of 2 per recurrent step.
    n_replay = n + int(terminal)
    obs = torch.tensor(trace['obs_vecs'][:n_replay], device=dev, dtype=dt)
    prev = torch.tensor([a_prev] + list(trace['acts'][:n_replay-1]), device=dev, dtype=dt).unsqueeze(-1)
    # Shared differentiable K/V projection across the same immutable memory view.
    use_mem = cfg.enable_memory and slots_m.shape[0] > 0
    if use_mem:
        keys = lin(theta, 'k_ep', slots_m).T
        vals = lin(theta, 'v_ep', slots_m)
    for t in range(n_replay):
        a_t = prev[t]
        e = lin(theta, 'e1', torch.tanh(lin(theta, 'e0', encode_sensory(obs[t], cfg))))
        q = lin(theta, 'q_ep', torch.cat([e, m, a_t], dim=-1))
        r = torch.softmax((q @ keys) / math.sqrt(D_CORE), dim=-1) @ vals if use_mem else q.new_zeros(q.shape[:-1] + (D_CORE,))
        m = gru_cell(theta, 'mem', torch.cat([e, a_t, r], dim=-1), m)
        z_c = lin(theta, 'z1', torch.tanh(lin(theta, 'z0', torch.cat([e, m, r], dim=-1))))
        zs.append(z_c); ms.append(m); rs.append(r)
    return torch.stack(zs), torch.stack(ms), torch.stack(rs)


def forward_pairs(theta: Dict[str, torch.Tensor], trace: Dict[str, Any],
                  entry: Tuple[List[float], int, float, torch.Tensor],
                  slots_m: torch.Tensor, live_slots: List[OperatorSlot],
                  hold_slots: List[OperatorSlot], g_hold: torch.Tensor,
                  cfg: OmegaConfig, horizons: Tuple[int, ...] = HORIZONS) -> Dict[str, Any]:
    z, m, r = replay_posterior(theta, trace, entry, slots_m, cfg, terminal=True)
    dev, dt = z.device, z.dtype
    n = len(trace['acts'])
    zz, mm, rr = z[:-1], m[:-1], r[:-1]
    acts_t = torch.tensor(trace['acts'], device=dev, dtype=dt).unsqueeze(-1)

    preds_z, knowns_z, idx_t, idx_s, idx_k = [], [], [], [], []
    y_vecs, y_ints = [], []
    step1_tr = None

    for k in range(1, max(horizons) + 1):
        N = n - k + 1
        if N <= 0:
            break
        tr = transition_unified(
            theta, zz[:N], mm[:N], rr[:N], acts_t[k - 1:k - 1 + N],
            live_slots, hold_slots, g_hold, cfg
        )
        if k == 1:
            step1_tr = tr
        zz, mm = tr['z_next'], tr['m_next']
        if k in horizons:
            preds_z.append(zz)
            knowns_z.append(tr['z_next_known'])
            idx_t.extend(range(N))
            idx_s.extend(range(k, k + N))
            idx_k.extend([horizons.index(k)] * N)
            y_vecs.extend(trace['obs_vecs'][k:k + N])
            y_ints.extend(trace['obs_ints'][k:k + N])

    zp = torch.cat(preds_z, dim=0)
    zk = torch.cat(knowns_z, dim=0)
    pred_obs = predict_obs(theta, zp, cfg)
    ti = torch.tensor(idx_t, device=dev, dtype=torch.long)
    si = torch.tensor(idx_s, device=dev, dtype=torch.long)
    ki = torch.tensor(idx_k, device=dev, dtype=torch.long)
    yv = torch.tensor(y_vecs, device=dev, dtype=dt)
    yi = torch.tensor(y_ints, device=dev, dtype=torch.long)

    return {
        'z': z, 'm': m, 'r': r, 'n': n,
        'pred': zp, 'known': zk, 'obs_pred': pred_obs,
        'y_vec': yv, 'y_int': yi,
        't': ti, 's': si, 'k': ki,
        'k_oh': F.one_hot(ki, len(horizons)).to(dtype=dt),
        'a_first': acts_t,
        's_aug': step1_tr['s_aug'],
        'live_outs': step1_tr['live_outs'],
        'live_phis': step1_tr['live_phis'],
        'live_nus': step1_tr['live_nus'],
        'hold_outs': step1_tr['hold_outs'],
        'hold_phis': step1_tr['hold_phis'],
        'hold_nus': step1_tr['hold_nus'],
        'z_next_known_1': step1_tr['z_next_known'],
    }


def build_reference_A(theta_ref: Dict[str, torch.Tensor], trace_A: Dict[str, Any],
                      entry: Tuple[List[float], int, float, torch.Tensor],
                      slots_m: torch.Tensor, live_slots: List[OperatorSlot],
                      hold_slots: List[OperatorSlot], g_entry: torch.Tensor,
                      cfg: OmegaConfig) -> Dict[str, Any]:
    with torch.no_grad():
        f = forward_pairs(theta_ref, trace_A, entry, slots_m, live_slots, hold_slots, g_entry, cfg)
        n = f['n']
        z = f['z']
        dev, dt = z.device, z.dtype
        pr1 = torch.cat([z.new_zeros((1, D_CORE)), f['pred'][:n]], dim=0)
        obs_t = torch.tensor(trace_A['obs_vecs'], device=dev, dtype=dt)
        act_t = torch.tensor([entry[2]] + trace_A['acts'], device=dev, dtype=dt).unsqueeze(-1)
        val_t = torch.tensor([0.0] + [1.0] * n, device=dev, dtype=dt).unsqueeze(-1)
        f['x_A'] = torch.cat([z, f['m'], pr1, obs_t, act_t, val_t], dim=-1)

        e_known = z[1:] - f['z_next_known_1']
        hold_stats = {}
        for sl in hold_slots:
            h_out = f['hold_outs'][sl.slot_id]
            h_nu = f['hold_nus'][sl.slot_id]
            cos_align = F.cosine_similarity(h_out, e_known, dim=-1).mean()
            err_before = e_known.square().mean()
            err_after = (e_known - h_nu.unsqueeze(-1) * h_out).square().mean()
            hold_stats[sl.slot_id] = torch.stack([
                err_before, err_after, err_before - err_after,
                cos_align, h_nu.mean(), torch.tensor(min(sl.mature_blocks / 5.0, 1.0), device=dev, dtype=dt)
            ]).detach()
        f['hold_stats'] = hold_stats

        if cfg.is_discrete:
            f['pred_1step'] = f['obs_pred']['logp'][:n]
        else:
            f['pred_1step'] = torch.cat([f['obs_pred']['mu'][:n], f['obs_pred']['logstd'][:n]], dim=-1)
        return f


def refresh_A_boundary(theta: Dict[str, torch.Tensor], trace_A: Dict[str, Any],
                       entry: Tuple[List[float], int, float, torch.Tensor],
                       slots_m: torch.Tensor, cfg: OmegaConfig) -> Tuple[List[float], int, float, torch.Tensor]:
    _, m_seq, _ = replay_posterior(theta, trace_A, entry, slots_m, cfg, terminal=False)
    return (list(trace_A['obs_vecs'][-1]), int(trace_A['obs_ints'][-1]), float(trace_A['acts'][-1]), m_seq[-1])


def score_B_multi_horizon(theta_K: Dict[str, torch.Tensor], trace_A: Dict[str, Any], trace_B: Dict[str, Any],
                          entry: Tuple[List[float], int, float, torch.Tensor],
                          slots_m: torch.Tensor, live_slots: List[OperatorSlot],
                          hold_slots: List[OperatorSlot], g_B: torch.Tensor,
                          cfg: OmegaConfig, horizons: Tuple[int, ...] = HORIZONS) -> Tuple[torch.Tensor, torch.Tensor]:
    B_entry = refresh_A_boundary(theta_K, trace_A, entry, slots_m, cfg)
    qB = forward_pairs(theta_K, trace_B, B_entry, slots_m, live_slots, hold_slots, g_B, cfg, horizons=horizons)
    loss_B = obs_nll(qB['obs_pred'], qB['y_vec'], qB['y_int'], cfg)
    nB = qB['n']
    if cfg.is_discrete:
        p1 = qB['obs_pred']['logp'][:nB]
    else:
        p1 = torch.cat([qB['obs_pred']['mu'][:nB], qB['obs_pred']['logstd'][:nB]], dim=-1)
    return loss_B, p1


# =============================================================================
# HOLD PROMOTION (SEPARATED EPISTEMIC GRADE + FIXED WITNESS a_prev / m_prev!)
# =============================================================================
def promote_hold_to_live(state: Dict[str, Any], sl: OperatorSlot, g_final: float,
                         recent_traces: List[Dict[str, Any]], cfg: OmegaConfig,
                         promo_source: str = 'POLICY_HEURISTIC',
                         verified_causal: bool = False):
    """Promotes HOLD -> LIVE with exact functional continuity (live_scale = g_final),
    HONEST epistemic grading (never auto-labeling forced/heuristic promos as L2_EMPIRICAL_CAUSAL!),
    and FIXED witness sealing using true (m_prev, a_prev) distinct from a_w."""
    assert sl.status == 'HOLD'
    dev = next(iter(state['theta'].values())).device
    dt = next(iter(state['theta'].values())).dtype
    slots_m = slots_m_from_mep(state['M_ep'], next(iter(state['theta'].values())), state['j'])

    sl.status = 'LIVE'
    sl.live_scale = float(g_final)
    sl.promo_source = promo_source
    if promo_source == 'FORCED_MECHANICAL':
        sl.epistemic_tag = 'MECHANICAL_FORCED_UNVERIFIED'
    elif verified_causal:
        sl.epistemic_tag = 'L2_EMPIRICAL_CAUSAL'
    elif promo_source == 'BOUNDED_AVPE':
        sl.epistemic_tag = 'L1_5_PROSPECTIVE_AVPE'
    else:
        sl.epistemic_tag = 'L1_EMPIRICAL_PREDICTIVE'

    if sl.birth_spec is not None:
        sl.birth_spec['pending_meta_credit'] = False
    state['last_g_hold_map'].pop(sl.slot_id, None)

    new_live = [s for s in state['slots'] if s.status == 'LIVE']
    live_by_id = {s.slot_id: s for s in new_live}
    witnesses = []
    if state['M_ep']:
        stride = max(1, len(state['M_ep']) // 8)
        candidates = state['M_ep'][::stride][:8]
        for rec in candidates:
            with torch.enable_grad():
                o_t = torch.tensor(rec['o_vec'], device=dev, dtype=dt)
                a_prev_val = float(rec.get('a_prev', 0.0))
                a_prev_t = torch.tensor([a_prev_val], device=dev, dtype=dt)
                m_prev = rec.get('m_prev', rec['m']).to(device=dev, dtype=dt)
                a_w = rec['a_norm'].to(device=dev, dtype=dt).clone().detach().requires_grad_(True)
                z_core, m_cur, _, _ = observe_core(state['theta'], o_t, a_prev_t, m_prev, slots_m, cfg)
                s_aug = rec['s_aug'].to(device=dev, dtype=dt).clone()
                s_aug = torch.cat([z_core, m_cur, a_w, s_aug[D_CORE + D_MEM + 1:]], dim=-1)
                _, dz_k, _ = run_operator_recursive(state['theta'], sl, s_aug, a_w, live_by_id, cfg)
                z_out = z_core + sl.live_scale * dz_k
                pred = predict_obs(state['theta'], z_out, cfg)
                y_ref = (pred['logp'] if cfg.is_discrete else pred['mu']).detach().cpu().clone()
                target_sum = pred['logp'].sum() if cfg.is_discrete else pred['mu'].sum()
                J_a_ref = torch.autograd.grad(target_sum, a_w, retain_graph=False)[0].detach().cpu().clone()
            witnesses.append({
                'o_vec': list(rec['o_vec']),
                'o_next_vec': list(rec.get('o_next_vec', rec['o_vec'])),
                'a_prev': a_prev_val,
                'a_w': float(rec['a_norm'].item()),
                'm_prev': m_prev.detach().cpu().clone(),
                's_aug_ref': rec['s_aug'].detach().cpu().clone(),
                'y_ref': y_ref,
                'J_a_ref': J_a_ref,
                'sha': hash_tensor(y_ref),
                'mask': 1.0,
                'ce_hits': 0,
            })
    sl.witnesses = witnesses


def state_init(family: str, root: int, cfg: Optional[OmegaConfig] = None,
               device='cpu', dtype=torch.float32, stream: int = 0) -> Dict[str, Any]:
    world = ScalarWorld(family, root, stream=stream)
    if cfg is None:
        cfg = OmegaConfig(obs_dim=world.obs_dim, is_discrete=world.is_discrete)
    else:
        cfg = copy.deepcopy(cfg)
        cfg.obs_dim = world.obs_dim
        cfg.is_discrete = world.is_discrete

    theta, eta, zeta = init_all_params(root, cfg, device=device, dtype=dtype)
    sample_t = next(iter(theta.values()))
    o_vec, o_int = world._obs_vector(), (world.x_int if world.is_discrete else 0)

    return {
        'root': root,
        'family': family,
        'cfg': cfg,
        'theta': theta,
        'eta': eta,
        'zeta': zeta,
        'v_theta': {k: torch.zeros_like(v) for k, v in theta.items()},
        'adam_eta': {k: (0, torch.zeros_like(v), torch.zeros_like(v)) for k, v in eta.items()},
        'adam_zeta': {k: (0, torch.zeros_like(v), torch.zeros_like(v)) for k, v in zeta.items()},
        'u': sample_t.new_zeros(cfg.d_life),
        'c': sample_t.new_zeros(D_SUMMARY),
        'boundary': (o_vec, o_int, 0.0, sample_t.new_zeros(D_MEM)),
        'M_ep': [],
        'own_anchors': [],
        'slots': [OperatorSlot(slot_id=i) for i in range(N_SLOTS_MAX)],
        'next_creation_id': 0,
        'total_spawns': 0,
        'cum_theta_disp': 0.0,
        'last_g_hold_map': {},
        'shadow': None,
        'shadow_remaining': 0,
        'shadow_action_meta': None,
        'shadow_live_losses': [],
        'shadow_keep_losses': [],
        'zeta_baseline': 0.0,
        'j': 0,
        'outer_count': 0,
        'world': world,
        'logs': [],
    }


def _reattach_pending_hyper_birth(theta_i: Dict[str, torch.Tensor], eta: Dict[str, torch.Tensor],
                                  hold_slots: List[OperatorSlot]) -> List[int]:
    reattached = []
    for sl in hold_slots:
        if sl.birth_spec is not None and sl.birth_spec.get('pending_meta_credit', False):
            pfx = f'op_{sl.slot_id}.'
            hyp_p = materialize_hyper_slot_params(eta, sl.birth_spec, pfx)
            for k, val in hyp_p.items():
                if val.requires_grad:
                    theta_i[k] = val
            reattached.append(sl.slot_id)
    return reattached


# Upstream encoder/memory keys modulated by Explicit-Update GCMP (Section 7)
_UPSTREAM_ENC_PREFIXES = ('e0.', 'e1.', 'q_ep.', 'k_ep.', 'v_ep.', 'mem.', 'z0.', 'z1.')


def _is_upstream_enc_key(k: str) -> bool:
    return k.startswith(_UPSTREAM_ENC_PREFIXES)


def inner_unroll(
    theta_base: Dict[str, torch.Tensor],
    v_init: Dict[str, torch.Tensor],
    eta: Dict[str, torch.Tensor],
    u_init: torch.Tensor,
    c_prev: torch.Tensor,
    trace_A: Dict[str, Any],
    entry: Tuple[List[float], int, float, torch.Tensor],
    slots_m: torch.Tensor,
    live_slots: List[OperatorSlot],
    hold_slots: List[OperatorSlot],
    ref: Dict[str, Any],
    cfg: OmegaConfig,
    create_graph: bool = True,
    override_meta_slots: Optional[torch.Tensor] = None,
    override_basis_mode: str = 'normal',
    diagnostics: bool = True,
):
    """Exact K-step differentiable inner unroll supporting Priority 2 Explicit-Update GCMP."""
    theta_ref_det = detached_dict(theta_base, grad=False)
    theta_i = dict(theta_base)
    reattached_ids = _reattach_pending_hyper_birth(theta_i, eta, hold_slots)
    v_i = dict(v_init)
    u_i = u_init

    h_A = trajectory_context(eta, ref['x_A'], cfg) if (not cfg.fixed_target_only and cfg.lam_lat > 0) else None
    sample_t = next(iter(theta_base.values()))
    g_hold_last = sample_t.new_zeros((len(hold_slots),))
    rows = []

    # For learned_gcmp: compute block-entry (eta-independent!) cosine feature once so 3-step FD is 100% exact!
    entry_cos_feat = sample_t.new_tensor(0.0)
    if cfg.gcmp_mode == 'learned_gcmp':
        with torch.enable_grad():
            th_tmp = detached_dict(theta_base, grad=True)
            q0 = forward_pairs(th_tmp, trace_A, entry, slots_m, live_slots, hold_slots, g_hold_last.detach(), cfg)
            lo0 = obs_nll(q0['obs_pred'], q0['y_vec'], q0['y_int'], cfg)
            ll0 = (q0['pred'] - ref['z'][ref['s']].detach()).square().mean()
            go0 = grads_dict(lo0, th_tmp, retain=True)
            gl0 = grads_dict(ll0, th_tmp, retain=False)
            c0 = grad_cosine(go0, gl0)
            entry_cos_feat = sample_t.new_tensor(0.0 if c0 is None else float(c0))

    for step_i in range(cfg.K_inner):
        if cfg.fixed_target_only or cfg.lam_lat == 0.0:
            z_tilde = ref['z'][ref['s']].detach()
            g_hold_i = g_hold_last
        else:
            z_tilde, g_hold_i, u_i = meta_scratchpad_targets_and_gates(
                eta, ref, h_A, u_i, c_prev, slots_m, theta_ref_det,
                live_slots, hold_slots, step_i, cfg,
                override_meta_slots=override_meta_slots,
                override_basis_mode=override_basis_mode,
            )

        q = forward_pairs(theta_i, trace_A, entry, slots_m, live_slots, hold_slots, g_hold_i, cfg)
        if cfg.gcmp_mode == 'full_bp' and not cfg.fixed_target_only:
            # Allow full gradient through z_end target anchor when explicitly testing full_bp
            z_tgt = z_tilde + torch.sigmoid(eta['beta_anc']) * (q['z'][q['s']] - ref['z'][ref['s']].detach())
        else:
            z_tgt = z_tilde

        L_lat = (q['pred'] - z_tgt).square().mean()
        L_obs = obs_nll(q['obs_pred'], q['y_vec'], q['y_int'], cfg)
        L_reg = mix_sigreg_loss(q['z'], seed_offset=step_i)
        L_gauge = valid_domain_masked_gauge_loss(theta_i, live_slots, slots_m, cfg)

        L_hold_iso = z_tilde.new_tensor(0.0)
        if len(hold_slots) > 0:
            e_ref_known = (ref['z'][1:] - ref['z_next_known_1']).detach()
            for sl in hold_slots:
                pfx = f'op_{sl.slot_id}.'
                dz_c = q['hold_outs'][sl.slot_id]
                nu_ref = ref['hold_nus'][sl.slot_id].detach()
                res_fit = (nu_ref.unsqueeze(-1) * (dz_c - e_ref_known)).square().mean()
                l1_sp = (torch.sigmoid(theta_i[pfx + 'm_in_logit']).mean()
                         + torch.relu(theta_i[pfx + 'gamma']).mean()
                         + theta_i[pfx + 'beta_call'].abs().mean())
                L_hold_iso = L_hold_iso + res_fit + cfg.lam_hold_l1 * l1_sp

        use_cg = create_graph and (not cfg.fixed_target_only) and (cfg.lam_lat > 0 or cfg.gcmp_mode == 'learned_gcmp')
        gcmp_lam_val = 1.0

        if cfg.gcmp_mode in ('fixed_gcmp', 'learned_gcmp') and cfg.lam_lat > 0:
            # EXPLICIT Inner Update Rule (Section 7):
            # Computes g_dir = grad(L_direct) and g_lat = grad(lam_lat * L_lat) separately,
            # and combines them explicitly: g_enc = g_dir + lam_gcmp * g_lat (100% exact FP64 FD!).
            L_direct = (cfg.lam_obs * L_obs + cfg.lam_reg * L_reg
                        + cfg.lam_gauge * L_gauge + cfg.lam_hold_iso * L_hold_iso)
            g_dir = grads_dict(L_direct, theta_i, create=use_cg, retain=True)
            g_lat_d = grads_dict(cfg.lam_lat * L_lat, theta_i, create=use_cg, retain=use_cg)
            if cfg.gcmp_mode == 'fixed_gcmp':
                lam_t = sample_t.new_tensor(float(cfg.gcmp_fixed_lam))
            else:
                step_f = sample_t.new_tensor(step_i / max(cfg.K_inner - 1, 1))
                g_in = torch.cat([u_i, c_prev, entry_cos_feat.unsqueeze(0), step_f.unsqueeze(0)], dim=-1)
                lam_t = torch.sigmoid(lin(eta, 'gcmp_fc2', torch.tanh(lin(eta, 'gcmp_fc1', g_in)))).squeeze(-1)
            gcmp_lam_val = float(lam_t.detach().item())
            g_th: Dict[str, Optional[torch.Tensor]] = {}
            for k in theta_i:
                gd_k, gl_k = g_dir[k], g_lat_d[k]
                if gd_k is None and gl_k is None:
                    g_th[k] = None
                elif gl_k is None:
                    g_th[k] = gd_k
                elif gd_k is None:
                    g_th[k] = (lam_t * gl_k) if _is_upstream_enc_key(k) else gl_k
                else:
                    g_th[k] = (gd_k + lam_t * gl_k) if _is_upstream_enc_key(k) else (gd_k + gl_k)
        else:
            L_inner = (cfg.lam_lat * L_lat + cfg.lam_obs * L_obs + cfg.lam_reg * L_reg
                       + cfg.lam_gauge * L_gauge + cfg.lam_hold_iso * L_hold_iso)
            g_th = grads_dict(L_inner, theta_i, create=use_cg, retain=use_cg)

        theta_i, v_i, mom_stats = functional_momentum(
            theta_i, v_i, g_th, lr=cfg.alpha_inner, mu=cfg.mu_inner,
            grad_scale_max=cfg.inner_grad_scale_max
        )
        if not use_cg:
            theta_i = detached_dict(theta_i, grad=True)
            v_i = detached_dict(v_i, grad=False)

        op_grad_norm = float(grad_norm({k: v for k, v in g_th.items() if k.startswith('op_')}))
        row = {
            'obs': float(L_obs.detach()),
            'lat': float(L_lat.detach()),
            'reg': float(L_reg.detach()),
            'gauge': float(L_gauge.detach()),
            'hold_iso': float(L_hold_iso.detach()),
            'target_norm': float(z_tilde.detach().norm(dim=-1).mean()),
            'target_delta_norm': float((z_tilde.detach() - ref['z'][ref['s']]).norm(dim=-1).mean()),
            'pert_ratio': float((z_tilde.detach() - ref['z'][ref['s']]).norm(dim=-1).mean()
                                / (ref['z'][ref['s']].norm(dim=-1).mean() + 1e-8)),
            'raw_grad_norm': mom_stats['raw_grad_norm'],
            'eff_grad_norm': mom_stats['eff_grad_norm'],
            'grad_scale_factor': mom_stats['scale_factor'],
            'momentum_norm': mom_stats['momentum_norm'],
            'theta_step_norm': mom_stats['step_norm'],
            'op_grad_norm': op_grad_norm,
            'gcmp_lam': gcmp_lam_val,
        }
        if diagnostics:
            # Extra diagnostics on detached copy / existing graph
            with torch.no_grad():
                residual = ref['z'][ref['s']] - ref['pred']
                Rmat = residual.new_zeros((ref['n'], D_CORE, len(HORIZONS)))
                Rmat[ref['t'], :, ref['k']] = residual
                U, S, _ = torch.linalg.svd(Rmat, full_matrices=False)
                U = U * (S > 1e-6).unsqueeze(-2)
                diff = z_tilde.detach() - ref['pred']
                V = U[ref['t']]
                orth = diff - (V @ (V.transpose(-2, -1) @ diff.unsqueeze(-1))).squeeze(-1)
                row['outside_span'] = float(orth.norm(dim=-1).mean())
                row['alpha_anc'] = float(torch.sigmoid(eta['beta_anc'].detach()).item())

        g_hold_last = g_hold_i
        rows.append(row)

    return theta_i, v_i, u_i, g_hold_last, rows, reattached_ids


# =============================================================================
# STRUCTURAL POLICY, SHADOW KEEP CLONE & UNIFIED OMEGA_BLOCK ENGINE (Section 3.3!)
# =============================================================================
def _epistemic_summary_vec(state: Dict[str, Any], last_B_loss: float) -> torch.Tensor:
    dev = next(iter(state['zeta'].values())).device
    dt = next(iter(state['zeta'].values())).dtype
    n_live = sum(1 for s in state['slots'] if s.status == 'LIVE')
    n_hold = sum(1 for s in state['slots'] if s.status == 'HOLD')
    max_mature = max((s.mature_blocks for s in state['slots'] if s.status == 'HOLD'), default=0)
    max_b_gain = max((sum(s.recent_b_gains[-3:]) / max(1, len(s.recent_b_gains[-3:]))
                      for s in state['slots'] if s.status == 'HOLD'), default=0.0)
    g_mean = sum(state['last_g_hold_map'].values()) / max(1, len(state['last_g_hold_map']))
    return torch.tensor([
        math.log1p(max(0.0, last_B_loss)),
        n_live / N_SLOTS_MAX,
        n_hold / N_SLOTS_MAX,
        len(state['M_ep']) / max(1, state['cfg'].M_cap),
        min(max_mature / 5.0, 1.0),
        max(-1.0, min(1.0, max_b_gain * 5.0)),
        g_mean,
        min(state['j'] / 50.0, 1.0),
        float(state['c'][-4].item()),
        float(state['c'][-3].item()),
        float(state['c'][-2].item()),
        float(state['c'][-1].item()),
    ], device=dev, dtype=dt)


def _valid_struct_mask(state: Dict[str, Any], cfg: OmegaConfig) -> Tuple[torch.Tensor, List[OperatorSlot], List[OperatorSlot]]:
    """Actions: 0=KEEP, 1=SPAWN, 2=PROMOTE, 3=REVISE, 4=RETIRE_HOLD, 5=MERGE(unimplemented->False)."""
    mask = torch.zeros(len(STRUCT_ACTION_NAMES), dtype=torch.bool)
    mask[0] = True
    if any(s.status == 'EMPTY' for s in state['slots']) and len(state['M_ep']) >= cfg.K_seed:
        mask[1] = True

    promotable = []
    retirable = []
    for s in state['slots']:
        if s.status == 'HOLD':
            elig = evaluate_hold_promotion_eligibility(s, state, cfg)
            if elig['eligible']:
                promotable.append(s)
            elif s.mature_blocks >= cfg.hold_max_fail_blocks and elig['mean_recent_gain'] <= 0.0:
                retirable.append(s)
    if promotable:
        mask[2] = True

    live_slots = [s for s in state['slots'] if s.status == 'LIVE']
    if len(live_slots) >= 1 and any(any(w['mask'] < 0.5 for w in s.witnesses) for s in live_slots):
        mask[3] = True
    if retirable:
        mask[4] = True
    # Action 5 (MERGE) explicitly left False (unimplemented in v2.2!)
    mask[5] = False
    return mask, promotable, retirable


def _clone_for_shadow(state: Dict[str, Any]) -> Dict[str, Any]:
    """Exact full-state clone for unified Shadow Keep (includes own_anchors, cum_theta_disp, etc.!)."""
    return {
        'root': state['root'],
        'family': state['family'],
        'cfg': copy.deepcopy(state['cfg']),
        'theta': detached_dict(state['theta'], grad=True),
        'eta': detached_dict(state['eta'], grad=True),
        'zeta': detached_dict(state['zeta'], grad=True),
        'v_theta': detached_dict(state['v_theta'], grad=False),
        'adam_eta': {k: (n, m.detach().clone(), s.detach().clone()) for k, (n, m, s) in state['adam_eta'].items()},
        'adam_zeta': {k: (n, m.detach().clone(), s.detach().clone()) for k, (n, m, s) in state['adam_zeta'].items()},
        'u': state['u'].detach().clone(),
        'c': state['c'].detach().clone(),
        'boundary': (list(state['boundary'][0]), state['boundary'][1], state['boundary'][2], state['boundary'][3].detach().clone()),
        'M_ep': copy.deepcopy(state['M_ep']),
        'own_anchors': copy.deepcopy(state['own_anchors']),
        'slots': copy.deepcopy(state['slots']),
        'next_creation_id': state['next_creation_id'],
        'total_spawns': state.get('total_spawns', 0),
        'cum_theta_disp': float(state.get('cum_theta_disp', 0.0)),
        'last_g_hold_map': dict(state['last_g_hold_map']),
        'shadow': None,
        'shadow_remaining': 0,
        'shadow_action_meta': None,
        'shadow_live_losses': [],
        'shadow_keep_losses': [],
        'zeta_baseline': float(state['zeta_baseline']),
        'j': state['j'],
        'outer_count': state['outer_count'],
        'world': None,
        'logs': [],
    }


def omega_block(
    state: Dict[str, Any],
    diagnostics: bool = True,
    override_meta_slots: Optional[torch.Tensor] = None,
    override_basis_mode: str = 'normal',
    forced_struct_action: Optional[str] = None,
    external_stream: Optional[Dict[str, Any]] = None,
    disable_struct_policy: bool = False,
) -> Dict[str, Any]:
    """Unified atomic developmental block engine used identically by BOTH Live AND Shadow Keep!

    When external_stream is provided (Shadow Keep mode), the block replays the exact external
    (A, B) observations/actions while independently forming its OWN M_ep, c, own_anchors,
    C2 replay loss, gate_l1 loss, counterexample witnesses, and Hold maturity/gains!
    """
    t0 = time.perf_counter()
    cfg: OmegaConfig = state['cfg']
    j = state['j']
    w: Optional[ScalarWorld] = state['world']
    dev = next(iter(state['theta'].values())).device
    dt = next(iter(state['theta'].values())).dtype

    live_slots = [s for s in state['slots'] if s.status == 'LIVE']
    hold_slots = [s for s in state['slots'] if s.status == 'HOLD']
    entry = (list(state['boundary'][0]), state['boundary'][1], state['boundary'][2], state['boundary'][3].detach().clone())
    slots_m = slots_m_from_mep(state['M_ep'], next(iter(state['theta'].values())), j)
    view_ids = tuple(r['id'] for r in state['M_ep'])
    g_entry = torch.tensor([state['last_g_hold_map'].get(s.slot_id, 0.05) for s in hold_slots], device=dev, dtype=dt)

    # 1. PHASE A real collection (or exact external stream replay for Shadow Keep)
    p_ver = param_hash(state['theta'])
    ext_A = None if external_stream is None else external_stream['A']
    ext_A_meta = None if external_stream is None else external_stream['A_meta']
    A_trace, pending_A, _, ce_A = collect_phase(
        state['theta'], live_slots, hold_slots, g_entry, slots_m, view_ids,
        w, entry, cfg.A_len, 'A', j, p_ver, cfg,
        cum_disp=float(state.get('cum_theta_disp', 0.0)),
        external_trace=ext_A, external_meta=ext_A_meta,
    )
    ref = build_reference_A(detached_dict(state['theta']), A_trace, entry, slots_m, live_slots, hold_slots, g_entry, cfg)
    parity_A = float((ref['pred_1step'] - A_trace['pred_1step']).abs().max().item())
    assert parity_A < 3e-5, f"Phase A parity violated: {parity_A}"

    # 2. INNER LOOP (K exact functional steps; reattaches H_eta for freshly spawned slots!)
    do_meta_grad = cfg.update_eta and (not cfg.fixed_target_only) and (cfg.lam_lat > 0 or cfg.gcmp_mode == 'learned_gcmp')
    theta_K, v_K, u_K, g_B, inner_rows, reattached = inner_unroll(
        state['theta'], state['v_theta'], state['eta'], state['u'], state['c'],
        A_trace, entry, slots_m, live_slots, hold_slots, ref, cfg,
        create_graph=do_meta_grad,
        override_meta_slots=override_meta_slots,
        override_basis_mode=override_basis_mode,
        diagnostics=diagnostics,
    )
    assert bool(torch.stack([torch.isfinite(vv).all() for vv in theta_K.values()]).all()), "Non-finite theta_K!"
    theta_K_det = detached_dict(theta_K, grad=False)
    g_B_det = g_B.detach().clone()

    # 3. PHASE B real collection (or exact external stream replay for Shadow Keep)
    with torch.no_grad():
        B_entry = refresh_A_boundary(theta_K_det, A_trace, entry, slots_m, cfg)
    ext_B = None if external_stream is None else external_stream['B']
    ext_B_meta = None if external_stream is None else external_stream['B_meta']
    B_trace, pending_B, end_B, ce_B = collect_phase(
        theta_K_det, live_slots, hold_slots, g_B_det, slots_m, view_ids,
        w, B_entry, cfg.B_len, 'B', j, param_hash(theta_K_det), cfg,
        cum_disp=float(state.get('cum_theta_disp', 0.0)),
        external_trace=ext_B, external_meta=ext_B_meta,
    )

    # 4. DIFFERENTIABLE B REPLAY & EXACT OUTER META-UPDATE (IDENTICAL FOR LIVE AND SHADOW!)
    L_B_fresh, p1_B = score_B_multi_horizon(
        theta_K, A_trace, B_trace, entry, slots_m, live_slots, hold_slots, g_B, cfg
    )
    parity_B = float((p1_B.detach() - B_trace['pred_1step']).abs().max().item())
    assert parity_B < 3e-5, f"Phase B parity violated: {parity_B}"

    # Track per-Hold-slot independent B gain (multi-horizon + h=4 rollout + bounded-betting AVPE wealth!)
    with torch.no_grad():
        ep_b = int(B_trace['episode'])
        if len(hold_slots) > 0:
            L_B_h4, _ = score_B_multi_horizon(
                theta_K_det, A_trace, B_trace, entry, slots_m, live_slots, hold_slots, g_B_det, cfg, horizons=(4,)
            )
        for idx, sl in enumerate(hold_slots):
            g_zero = g_B_det.clone()
            g_zero[idx] = 0.0
            L_no_c, _ = score_B_multi_horizon(
                theta_K_det, A_trace, B_trace, entry, slots_m, live_slots, hold_slots, g_zero, cfg
            )
            L_no_c_h4, _ = score_B_multi_horizon(
                theta_K_det, A_trace, B_trace, entry, slots_m, live_slots, hold_slots, g_zero, cfg, horizons=(4,)
            )
            d_t = float(L_no_c - L_B_fresh.detach())
            d_h4 = float(L_no_c_h4 - L_B_h4)
            sl.recent_b_gains.append(d_t)
            sl.recent_h4_gains.append(d_h4)
            sl.episode_gains.setdefault(ep_b, []).append(d_t)
            # Update mathematically valid bounded-betting e-process wealth E_t
            y_clip = max(-1.0, min(1.0, d_t / max(1e-6, cfg.avpe_clip_c)))
            sl.avpe_wealth = min(1e9, sl.avpe_wealth * (1.0 + cfg.avpe_eta_bet * y_clip))
            sl.avpe_steps += 1
            sl.mature_blocks += 1

    L_B_anchor = L_B_fresh.new_tensor(0.0)
    if cfg.use_C2_replay and len(state['own_anchors']) > 0:
        anc = state['own_anchors'][-1]
        anc_slots_m = slots_m_from_mep(anc['M_ep_snap'], next(iter(theta_K.values())), j)
        anc_entry = (anc['entry_o'], anc['entry_i'], anc['entry_a'], anc['entry_m'].to(dev, dt))
        L_B_anchor, _ = score_B_multi_horizon(
            theta_K, anc['A'], anc['B'], anc_entry, anc_slots_m, live_slots, hold_slots, g_B, cfg
        )

    L_outer = L_B_fresh + cfg.lam_anchor_rep * L_B_anchor + (cfg.lam_gate_l1 * g_B.mean() if len(g_B) > 0 else 0.0)

    mg_norm = 0.0
    mg_hyper_norm = 0.0
    mg_gcmp_norm = 0.0
    eta_step_norm = 0.0
    if do_meta_grad:
        mg = grads_dict(L_outer, state['eta'])
        assert bool(torch.stack([torch.isfinite(vv).all() for vv in mg.values() if vv is not None]).all()), "Non-finite meta grad!"
        mg_norm = float(grad_norm(mg))
        mg_hyper_norm = float(grad_norm({k: v for k, v in mg.items() if k.startswith(('seed_enc', 'hyper_'))}))
        mg_gcmp_norm = float(grad_norm({k: v for k, v in mg.items() if k.startswith('gcmp_')}))
        state['eta'], state['adam_eta'], eta_step_norm = adam_none_freeze(state['eta'], state['adam_eta'], mg, lr=cfg.lr_eta)
        state['outer_count'] += 1

    # 5. COMMIT PARAMETERS, SUMMARY, OWN M_EP, OWN ANCHORS & REAL COUNTEREXAMPLES
    with torch.no_grad():
        post_A = forward_pairs(theta_K_det, A_trace, entry, slots_m, live_slots, hold_slots, g_B_det, cfg)
        A_pre = obs_nll(ref['obs_pred'], ref['y_vec'], ref['y_int'], cfg)
        A_post = obs_nll(post_A['obs_pred'], post_A['y_vec'], post_A['y_int'], cfg)
        th_disp = float(grad_norm({k: theta_K_det[k] - state['theta'][k] for k in state['theta']}))
        base_disp = float(grad_norm({k: theta_K_det[k] - state['theta'][k] for k in state['theta'] if not k.startswith('op_')}))
        state['cum_theta_disp'] = float(state.get('cum_theta_disp', 0.0)) + base_disp
        state['c'] = torch.cat([
            ref['z'].mean(dim=0), ref['m'].mean(dim=0),
            torch.log1p(torch.stack([
                A_pre.clamp_min(0), A_post.clamp_min(0), L_B_fresh.detach().clamp_min(0),
                torch.tensor(th_disp, device=dev, dtype=dt),
                torch.tensor(float(len(live_slots)), device=dev, dtype=dt),
                torch.tensor(float(len(hold_slots)), device=dev, dtype=dt),
            ]))
        ]).detach()

    for idx, sl in enumerate(hold_slots):
        if sl.birth_spec is not None:
            sl.birth_spec['pending_meta_credit'] = False
        state['last_g_hold_map'][sl.slot_id] = float(g_B_det[idx].item())

    apply_real_counterexamples_to_witnesses(state, ce_A + ce_B, cfg)

    mep_before_commit = copy.deepcopy(state['M_ep'][-32:])
    if cfg.enable_memory:
        state['M_ep'] = (state['M_ep'] + pending_A + pending_B)[-cfg.M_cap:]
    state['own_anchors'] = (state['own_anchors'] + [{
        'A': A_trace, 'B': B_trace,
        'entry_o': entry[0], 'entry_i': entry[1], 'entry_a': entry[2], 'entry_m': entry[3].detach().cpu(),
        'M_ep_snap': mep_before_commit,
    }])[-2:]

    state['theta'] = detached_dict(theta_K, grad=True)
    state['v_theta'] = detached_dict(v_K, grad=False)
    state['u'] = u_K.detach().clone()
    state['boundary'] = end_B
    state['j'] += 1

    did_reset = False
    reset_obs = None
    if external_stream is not None:
        did_reset = bool(external_stream.get('did_reset', False))
        if did_reset:
            ro, ri = external_stream['reset_obs']
            state['boundary'] = (list(ro), int(ri), 0.0, end_B[3].new_zeros(D_MEM))
    elif w.is_episode_end():
        o_r, i_r = w.reset()
        reset_obs = (list(o_r), int(i_r))
        state['boundary'] = (o_r, i_r, 0.0, end_B[3].new_zeros(D_MEM))
        did_reset = True

    # 6. UNIFIED SHADOW KEEP STEP & EXACT REAL-COST REINFORCE (Section 3.3!)
    zeta_grad_norm = 0.0
    shadow_reward_info = None
    if (not disable_struct_policy) and state['shadow'] is not None:
        stream_pack = {
            'A': {'obs_vecs': A_trace['obs_vecs'], 'obs_ints': A_trace['obs_ints'], 'acts': A_trace['acts']},
            'B': {'obs_vecs': B_trace['obs_vecs'], 'obs_ints': B_trace['obs_ints'], 'acts': B_trace['acts']},
            'A_meta': {'clock_start': A_trace['clock_start'], 'episode': A_trace['episode'], 'local_start': A_trace['local_start']},
            'B_meta': {'clock_start': B_trace['clock_start'], 'episode': B_trace['episode'], 'local_start': B_trace['local_start']},
            'did_reset': did_reset,
            'reset_obs': reset_obs,
        }
        sh_row = omega_block(
            state['shadow'], diagnostics=False,
            external_stream=stream_pack, disable_struct_policy=True,
        )
        state['shadow_live_losses'].append(float(L_B_fresh.detach().item()))
        state['shadow_keep_losses'].append(float(sh_row['B_loss']))
        state['shadow_remaining'] -= 1
        if state['shadow_remaining'] == 0:
            mean_gain = (sum(state['shadow_keep_losses']) - sum(state['shadow_live_losses'])) / len(state['shadow_live_losses'])
            # REAL measured resource & retention costs (replaces hardcoded dp_ratio!)
            p_live = count_parameters_breakdown(state)
            p_sh = count_parameters_breakdown(state['shadow'])
            dp_ratio = (p_live['theta_active_now'] - p_sh['theta_active_now']) / max(1.0, float(p_live['theta_base']))
            f_live = estimate_step_flops_proxy(state)
            f_sh = estimate_step_flops_proxy(state['shadow'])
            df_ratio = (f_live['total_step_macs'] - f_sh['total_step_macs']) / max(1.0, float(f_live['base_step_macs']))
            w_live = measure_witness_retention_loss(state)
            w_sh = measure_witness_retention_loss(state['shadow'])
            witness_drop = max(0.0, w_live - w_sh)

            R_struct = (mean_gain
                        - cfg.lam_param_cost * dp_ratio
                        - cfg.lam_flops_cost * df_ratio
                        - cfg.lam_ret_cost * witness_drop)
            adv = R_struct - state['zeta_baseline']
            state['zeta_baseline'] = 0.9 * state['zeta_baseline'] + 0.1 * R_struct

            s_vec = state['shadow_action_meta']['summary'].to(dev, dt)
            a_idx = state['shadow_action_meta']['action_idx']
            a_mask = state['shadow_action_meta']['mask'].to(dev)
            logits = lin(state['zeta'], 'z_fc2', torch.tanh(lin(state['zeta'], 'z_fc1', s_vec))).masked_fill(~a_mask, -1e9)
            logp_d = F.log_softmax(logits, dim=-1)[a_idx]
            gz = grads_dict(-adv * logp_d, state['zeta'])
            zeta_grad_norm = float(grad_norm(gz))
            state['zeta'], state['adam_zeta'], _ = adam_none_freeze(state['zeta'], state['adam_zeta'], gz, lr=cfg.lr_zeta)
            shadow_reward_info = {
                'action': state['shadow_action_meta']['action_name'],
                'mean_gain': round(mean_gain, 6),
                'delta_param_ratio': round(dp_ratio, 6),
                'delta_flops_ratio': round(df_ratio, 6),
                'witness_drop': round(witness_drop, 6),
                'R_struct': round(R_struct, 6),
            }
            state['shadow'] = None

    # 7. MESO STRUCTURAL LIFECYCLE ACTION (Only when Shadow cooldown == 0 & policy enabled)
    struct_event: Dict[str, Any] = {'action': 'COOLDOWN' if state['shadow'] is not None else 'KEEP'}
    promo_eval_info: List[Dict[str, Any]] = []

    if (not disable_struct_policy) and state['shadow'] is None and cfg.enable_shadow_policy and ((j + 1) >= cfg.warmup_blocks or forced_struct_action is not None):
        s_vec = _epistemic_summary_vec(state, float(L_B_fresh.detach().item()))
        a_mask, promotable, retirable = _valid_struct_mask(state, cfg)
        for s_h in state['slots']:
            if s_h.status == 'HOLD':
                promo_eval_info.append({'slot_id': s_h.slot_id, **evaluate_hold_promotion_eligibility(s_h, state, cfg)})

        logits = lin(state['zeta'], 'z_fc2', torch.tanh(lin(state['zeta'], 'z_fc1', s_vec))).masked_fill(~a_mask.to(dev), -1e9)
        probs = torch.softmax(logits.detach(), dim=-1)
        if forced_struct_action is not None:
            a_idx = STRUCT_ACTION_NAMES.index(forced_struct_action)
        else:
            pgen = torch.Generator(device='cpu').manual_seed(state['root'] * 313 + j * 17 + 5)
            a_idx = int(torch.multinomial(probs.cpu(), 1, generator=pgen).item())
        action_name = STRUCT_ACTION_NAMES[a_idx]
        struct_event = {'action': action_name, 'promo_evals': promo_eval_info}

        if action_name != 'KEEP':
            pre_clone = _clone_for_shadow(state)
            executed = False
            if action_name == 'SPAWN':
                sp_slot, sp_diag = spawn_hold_from_mep(state, cfg, force_spawn=(forced_struct_action == 'SPAWN'))
                struct_event['diag'] = sp_diag
                executed = sp_slot is not None
            elif action_name == 'PROMOTE':
                cands = [s for s in state['slots'] if s.status == 'HOLD'] if forced_struct_action == 'PROMOTE' else promotable
                if cands:
                    best_sl = max(cands, key=lambda s: sum(s.recent_b_gains[-cfg.N_mature:]) / max(1, len(s.recent_b_gains[-cfg.N_mature:])))
                    g_fin = state['last_g_hold_map'].get(best_sl.slot_id, 0.1)
                    psrc = ('FORCED_MECHANICAL' if forced_struct_action == 'PROMOTE'
                            else ('BOUNDED_AVPE' if cfg.promo_rule == 'bounded_avpe' else 'POLICY_HEURISTIC'))
                    promote_hold_to_live(state, best_sl, g_fin, [A_trace, B_trace], cfg, promo_source=psrc)
                    struct_event['promoted_slot'] = best_sl.slot_id
                    struct_event['epistemic_tag'] = best_sl.epistemic_tag
                    executed = True
            elif action_name == 'REVISE':
                rev_cands = [s for s in state['slots'] if s.status == 'LIVE' and any(w['mask'] < 0.5 for w in s.witnesses)]
                if rev_cands:
                    sp_slot, sp_diag = spawn_hold_from_mep(state, cfg, force_spawn=True)
                    struct_event['revise_spawn'] = sp_diag
                    executed = sp_slot is not None
            elif action_name == 'RETIRE_HOLD':
                r_cands = [s for s in state['slots'] if s.status == 'HOLD'] if forced_struct_action == 'RETIRE_HOLD' else retirable
                if r_cands:
                    worst = min(r_cands, key=lambda s: sum(s.recent_b_gains[-cfg.N_mature:]) / max(1, len(s.recent_b_gains[-cfg.N_mature:])))
                    struct_event['retired_slot'] = worst.slot_id
                    struct_event['retired_creation_id'] = worst.creation_id
                    retire_hold_slot(state, worst)
                    executed = True

            struct_event['executed'] = executed
            if executed and forced_struct_action is None:
                state['shadow'] = pre_clone
                state['shadow_remaining'] = cfg.H_struct
                state['shadow_live_losses'] = []
                state['shadow_keep_losses'] = []
                state['shadow_action_meta'] = {
                    'summary': s_vec.detach().cpu(),
                    'action_idx': a_idx,
                    'action_name': action_name,
                    'mask': a_mask.cpu(),
                }

    row = {
        'block': j,
        'A_pre': float(A_pre),
        'A_post': float(A_post),
        'B_loss': float(L_B_fresh.detach()),
        'parity_A': parity_A,
        'parity_B': parity_B,
        'theta_disp': th_disp,
        'cum_theta_disp': float(state['cum_theta_disp']),
        'meta_grad_norm': mg_norm,
        'meta_step_norm': eta_step_norm,
        'meta_hyper_grad_norm': mg_hyper_norm,
        'meta_gcmp_grad_norm': mg_gcmp_norm,
        'zeta_grad_norm': zeta_grad_norm,
        'shadow_reward': shadow_reward_info,
        'reattached_birth_slots': reattached,
        'n_live': sum(1 for s in state['slots'] if s.status == 'LIVE'),
        'n_hold': sum(1 for s in state['slots'] if s.status == 'HOLD'),
        'n_mep': len(state['M_ep']),
        'struct_event': struct_event,
        'reset': did_reset,
        'inner': inner_rows,
        'seconds': time.perf_counter() - t0,
    }
    state['logs'].append(row)
    return row


# =============================================================================
# ATOMIC CHECKPOINT SAVE & RESTORE
# =============================================================================
def save_checkpoint(state: Dict[str, Any], path: Path | str):
    data = {k: v for k, v in state.items() if k != 'world'}
    data['world'] = None if state['world'] is None else state['world'].export()
    data['torch_rng'] = torch.get_rng_state()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    torch.save(data, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: Path | str, device='cpu') -> Dict[str, Any]:
    d = torch.load(path, map_location=device, weights_only=False)
    d['world'] = None if d['world'] is None else ScalarWorld.restore(d['world'])
    torch.set_rng_state(d.pop('torch_rng').cpu())
    d['theta'] = detached_dict(d['theta'], grad=True)
    d['eta'] = detached_dict(d['eta'], grad=True)
    d['zeta'] = detached_dict(d['zeta'], grad=True)
    if d['shadow'] is not None:
        d['shadow']['theta'] = detached_dict(d['shadow']['theta'], grad=True)
        d['shadow']['eta'] = detached_dict(d['shadow']['eta'], grad=True)
        d['shadow']['zeta'] = detached_dict(d['shadow']['zeta'], grad=True)
    return d


# =============================================================================
# EXPANDED INDEPENDENT EVALUATION SUITE (Section 4.1 — Strictly Read-Only!)
# =============================================================================
@torch.no_grad()
def evaluate_independent(state: Dict[str, Any], stream: int = 501, episodes: int = 2,
                         eval_steps: int = 64, compute_slot_knockouts: bool = False) -> Dict[str, Any]:
    """Read-only independent D_eval audit covering ALL Section 4.1 metrics:
    - Multi-horizon NLL & per-horizon open-loop NLL (h=1, 2, 4)
    - 1-step obs MSE & Gaussian variance calibration ratio ((y-mu)^2 / var)
    - Signed action-effect error, zero-contrast baseline, improvement ratio, normalized error
    - Action-Jacobian norm (overall + per Live slot)
    - Action-blocked (a=0) and action-shuffled NLL interventions
    - Effective latent rank & max latent variance
    - Optional individual & joint Live-slot knockout deltas (P17 intervention audit)
    """
    cfg: OmegaConfig = state['cfg']
    th = detached_dict(state['theta'], grad=False)
    dev = next(iter(th.values())).device
    dt = next(iter(th.values())).dtype
    live_slots = [s for s in state['slots'] if s.status == 'LIVE']
    hold_slots = [s for s in state['slots'] if s.status == 'HOLD']
    g_hold = torch.tensor([state['last_g_hold_map'].get(s.slot_id, 0.05) for s in hold_slots], device=dev, dtype=dt)
    slots_m = slots_m_from_mep(state['M_ep'], next(iter(th.values())), state['j'])

    ep_losses, h1_losses, h2_losses, h4_losses = [], [], [], []
    obs_mses, var_cals = [], []
    act_blk_losses, act_shuf_losses = [], []
    sens_list, signed_err_list, zero_base_list = [], [], []
    jac_norms: List[float] = []
    slot_jac_norms: Dict[int, List[float]] = {s.slot_id: [] for s in live_slots}
    slot_ko_deltas: Dict[int, List[float]] = {s.slot_id: [] for s in live_slots}
    all_live_ko_deltas: List[float] = []
    all_z = []

    for ep in range(episodes):
        w = ScalarWorld(state['family'], state['root'], stream=stream + ep)
        o_v, o_i = w._obs_vector(), (w.x_int if w.is_discrete else 0)
        entry = (o_v, o_i, 0.0, torch.zeros(D_MEM, device=dev, dtype=dt))
        tr, _, _, _ = collect_phase(th, live_slots, hold_slots, g_hold, slots_m, (), w, entry, eval_steps, 'D', state['j'], 'eval', cfg)
        q = forward_pairs(th, tr, entry, slots_m, live_slots, hold_slots, g_hold, cfg, horizons=HORIZONS)
        all_z.append(q['z'])
        ep_nll = float(obs_nll(q['obs_pred'], q['y_vec'], q['y_int'], cfg))
        ep_losses.append(ep_nll)

        # Per-horizon open-loop NLL + 1-step MSE & variance calibration
        for h_val, bucket in ((1, h1_losses), (2, h2_losses), (4, h4_losses)):
            qh = forward_pairs(th, tr, entry, slots_m, live_slots, hold_slots, g_hold, cfg, horizons=(h_val,))
            bucket.append(float(obs_nll(qh['obs_pred'], qh['y_vec'], qh['y_int'], cfg)))
            if h_val == 1 and not cfg.is_discrete:
                mu1, ls1 = qh['obs_pred']['mu'], qh['obs_pred']['logstd']
                sq_err = (qh['y_vec'] - mu1).square()
                obs_mses.append(float(sq_err.mean()))
                var_cals.append(float((sq_err / torch.exp(2.0 * ls1)).mean()))

        # Action-blocked (do(a=0)) and Action-shuffled interventions
        tr_blk = dict(tr, acts=[0.0] * len(tr['acts']))
        q_blk = forward_pairs(th, tr_blk, entry, slots_m, live_slots, hold_slots, g_hold, cfg, horizons=HORIZONS)
        act_blk_losses.append(float(obs_nll(q_blk['obs_pred'], q_blk['y_vec'], q_blk['y_int'], cfg)))

        shuf_acts = list(reversed(tr['acts']))
        tr_shuf = dict(tr, acts=shuf_acts)
        q_shuf = forward_pairs(th, tr_shuf, entry, slots_m, live_slots, hold_slots, g_hold, cfg, horizons=HORIZONS)
        act_shuf_losses.append(float(obs_nll(q_shuf['obs_pred'], q_shuf['y_vec'], q_shuf['y_int'], cfg)))

        # Optional Live-slot individual & joint knockout deltas
        if compute_slot_knockouts and live_slots:
            q_none = forward_pairs(th, tr, entry, slots_m, [], hold_slots, g_hold, cfg, horizons=HORIZONS)
            all_live_ko_deltas.append(float(obs_nll(q_none['obs_pred'], q_none['y_vec'], q_none['y_int'], cfg)) - ep_nll)
            for sl in live_slots:
                rem = [x for x in live_slots if x.slot_id != sl.slot_id]
                q_rem = forward_pairs(th, tr, entry, slots_m, rem, hold_slots, g_hold, cfg, horizons=HORIZONS)
                slot_ko_deltas[sl.slot_id].append(float(obs_nll(q_rem['obs_pred'], q_rem['y_vec'], q_rem['y_int'], cfg)) - ep_nll)

        # Signed counterfactual action-effect audit + Action-Jacobian norm
        w_cf = ScalarWorld(state['family'], state['root'], stream=stream + ep)
        live_by_id = {s.slot_id: s for s in live_slots}
        # Tensor batch of independent counterfactual actions and Jacobian probes.
        ids, a1s, a2s, ys1, ys2 = [], [], [], [], []
        for t, a1 in enumerate(tr['acts']):
            if t % 4 == 0:
                a2 = -a1 if abs(a1) > 0.1 else 0.7
                o1, o2, i1, i2 = counterfactual_action_fork(w_cf, a1, a2)
                ids.append(t); a1s.append(a1); a2s.append(a2)
                ys1.append(i1 if cfg.is_discrete else o1)
                ys2.append(i2 if cfg.is_discrete else o2)
            w_cf.step(a1)
        if ids:
            zt, mt, rt = q['z'][ids], q['m'][ids], q['r'][ids]
            at = torch.tensor(a1s, device=dev, dtype=dt).unsqueeze(-1)
            bt = torch.tensor(a2s, device=dev, dtype=dt).unsqueeze(-1)
            tr1 = transition_unified(th, zt, mt, rt, at, live_slots, hold_slots, g_hold, cfg)
            tr2 = transition_unified(th, zt, mt, rt, bt, live_slots, hold_slots, g_hold, cfg)
            p1, p2 = predict_obs(th, tr1['z_next'], cfg), predict_obs(th, tr2['z_next'], cfg)
            with torch.enable_grad():
                ar = at.detach().requires_grad_(True)
                tj = transition_unified(th, zt.detach(), mt.detach(), rt.detach(), ar, live_slots, hold_slots, g_hold.detach(), cfg)
                pj = predict_obs(th, tj['z_next'], cfg)
                jv = torch.autograd.grad(pj['logp'].sum() if cfg.is_discrete else pj['mu'].sum(), ar)[0]
                jac_norms.extend(jv.abs().mean(dim=-1).detach().cpu().tolist())
                for sl in live_slots:
                    ar = at.detach().requires_grad_(True)
                    aug = torch.cat([zt.detach(), mt.detach(), ar, tr1['s_aug'][..., D_CORE+D_MEM+1:].detach()], dim=-1)
                    _, dz, _ = run_operator_recursive(th, sl, aug, ar, live_by_id, cfg)
                    js = torch.autograd.grad((sl.live_scale*dz).square().sum(dim=-1).sqrt().clamp_min(1e-8).sum(), ar)[0]
                    slot_jac_norms[sl.slot_id].extend(js.abs().mean(dim=-1).detach().cpu().tolist())
            if cfg.is_discrete:
                dp = p1['logp'].exp()-p2['logp'].exp()
                ia = torch.tensor(ys1, device=dev, dtype=torch.long)+31
                ib = torch.tensor(ys2, device=dev, dtype=torch.long)+31
                dtrue = (F.one_hot(ia, 63)-F.one_hot(ib, 63)).to(dt)
            else:
                dp = p1['mu']-p2['mu']
                dtrue = torch.tensor([[a-b for a,b in zip(u,v)] for u,v in zip(ys1,ys2)], device=dev, dtype=dt)
            if w_cf.family == 'null': dtrue = torch.zeros_like(dp)
            vals = torch.stack([dp.square().sum(dim=-1), (dp-dtrue).square().sum(dim=-1), dtrue.square().sum(dim=-1)]).detach().cpu().tolist()
            sens_list.extend(vals[0]); signed_err_list.extend(vals[1]); zero_base_list.extend(vals[2])

    Z = torch.cat(all_z, dim=0)
    sv = torch.linalg.svdvals(Z - Z.mean(dim=0)).square()
    w_sv = sv / sv.sum().clamp_min(1e-20)
    eff_rank = float(torch.exp(-(w_sv * w_sv.clamp_min(1e-20).log()).sum()))
    max_var = float(Z.var(dim=0, unbiased=False).max())

    signed_err = sum(signed_err_list) / max(1, len(signed_err_list))
    zero_base = sum(zero_base_list) / max(1, len(zero_base_list))
    improv_ratio = (zero_base - signed_err) / (zero_base + 1e-12) if zero_base > 1e-12 else 0.0
    norm_err = signed_err / (zero_base + 1e-12) if zero_base > 1e-12 else signed_err
    mean_eval = sum(ep_losses) / len(ep_losses)

    out = {
        'eval_loss': mean_eval,
        'open_loop_h1_nll': sum(h1_losses) / len(h1_losses),
        'open_loop_h2_nll': sum(h2_losses) / len(h2_losses),
        'open_loop_h4_nll': sum(h4_losses) / len(h4_losses),
        'obs_mse': (sum(obs_mses) / len(obs_mses)) if obs_mses else None,
        'var_calibration_ratio': (sum(var_cals) / len(var_cals)) if var_cals else None,
        'action_sensitivity': sum(sens_list) / max(1, len(sens_list)),
        'signed_action_err': signed_err,
        'zero_contrast_baseline': zero_base,
        'improvement_vs_zero_baseline': improv_ratio,
        'normalized_action_err': norm_err,
        'action_jacobian_norm': sum(jac_norms) / max(1, len(jac_norms)),
        'action_blocked_nll': sum(act_blk_losses) / len(act_blk_losses),
        'action_blocked_delta': (sum(act_blk_losses) / len(act_blk_losses)) - mean_eval,
        'action_shuffled_nll': sum(act_shuf_losses) / len(act_shuf_losses),
        'action_shuffled_delta': (sum(act_shuf_losses) / len(act_shuf_losses)) - mean_eval,
        'effective_rank': eff_rank,
        'max_latent_var': max_var,
        'slot_action_jacobian_norms': {str(k): (sum(v) / len(v)) for k, v in slot_jac_norms.items() if v},
    }
    if compute_slot_knockouts:
        out['all_live_knockout_nll_delta'] = (sum(all_live_ko_deltas) / len(all_live_ko_deltas)) if all_live_ko_deltas else 0.0
        out['slot_knockout_nll_deltas'] = {str(k): (sum(v) / len(v)) for k, v in slot_ko_deltas.items() if v}
    return out
