"""ProtoMind-OMEGA v2.2 R6 — High-Throughput Optimized Batched Lifetime Engine.

Preserves 100% of OMEGA v2.2 scientific invariants & exact higher-order meta-gradient
mathematics while eliminating R5's remaining compute, memory, synchronization, shadow,
witness, and evaluation bottlenecks:

  1. O(1) GPU Ring Buffer BatchedMepBuffer with vectorized scatter appends (zero FIFO clones).
  2. Cached BatchedSlotMeta (dirty-flag invalidated only on structural changes) &
     Cached GPU Witness Pack with shared K/V episodic memory projection reuse.
  3. Fused 5-in-1 operator input GEMM (phi1/V/W/A/mlp1) inside run_operator_recursive_batched
     & trimmed k>1 / tau_t transition paths (eliminates unused autograd nodes & clones).
  4. Hoisted q_ep & mem.weight_ih recurrent projections in replay_posterior_batched &
     fused 2*B bidirectional trajectory_context_batched.
  5. Algebraic momentum norms, active-key autograd dispatch, zero-copy detached_dict_b(grad=False),
     and scalar-broadcast Adam bias correction.
  6. Persistent Compact GPU-Resident Shadow Pool (zero per-block concat/slice during cooldown).
  7. Per-element basis_mode & meta_mem_blocked intervention masks enabling unified Batched P17.
  8. Batched multi-condition D_eval (normal/action-blocked/action-shuffled in 3*B) & batched SVD.
  9. Strict Device Placement Contract fixing CPU/CUDA mixed-device checkpoint restore bugs.
"""
from __future__ import annotations
import copy
import dataclasses
import hashlib
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

from envs_omega_v22 import ScalarWorld, counterfactual_action_fork
from omega_mc0_v22 import (
    D_AUG, D_CORE, D_HID, D_MEM, D_OP_TOK, D_PHI, D_SUM, D_SUMMARY,
    HORIZONS, IMPLEMENTED_STRUCT_ACTIONS, N_SLOTS_MAX, R_BILIN, R_OUT, R_SHIFT,
    STRUCT_ACTION_NAMES, UNIMPLEMENTED_STRUCT_ACTIONS,
    OmegaConfig, OperatorSlot,
    _build_operator_output_basis, _deflate_residuals, _deflate_residuals_diagonal,
    _is_upstream_enc_key, _valid_struct_mask,
    apply_real_counterexamples_to_witnesses,
    count_parameters_breakdown, estimate_step_flops_proxy,
    evaluate_hold_promotion_eligibility,
    hash_floats, hash_tensor, init_all_params,
    p11_decision, param_hash,
)

ENGINE_ID = 'omega_v22_r6_optimized_batched_engine'

OP_PARAM_SUFFIXES: Tuple[str, ...] = (
    'm_in_logit',
    'phi1.weight', 'phi1.bias',
    'phi2.weight', 'phi2.bias',
    'A.weight', 'A.bias',
    'B.weight', 'B.bias',
    'V.weight', 'V.bias',
    'W.weight', 'W.bias',
    'U.weight', 'U.bias',
    'gamma',
    'mlp1.weight', 'mlp1.bias',
    'mlp2.weight', 'mlp2.bias',
    'pi_out.weight', 'pi_out.bias',
    'shift1.weight', 'shift1.bias',
    'shift2.weight', 'shift2.bias',
    'beta_call',
    'gauge_P.weight', 'gauge_P.bias',
)

OP_BANK_PREFIX = 'op_bank.'
STATUS_EMPTY = 0
STATUS_HOLD = 1
STATUS_LIVE = 2

_SIGREG_CACHE: Dict[Tuple, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_sigreg_buffers(device: torch.device, dtype: torch.dtype, D: int, n_proj: int, seed_offset: int):
    key = (str(device), str(dtype), D, n_proj, seed_offset)
    val = _SIGREG_CACHE.get(key)
    if val is None:
        gen = torch.Generator(device='cpu').manual_seed(7777 + seed_offset)
        dirs = F.normalize(torch.randn((D, n_proj), generator=gen, dtype=dtype).to(device), dim=0)
        target_scale = torch.cat([
            torch.ones(D // 2, device=device, dtype=dtype),
            torch.full((D - D // 2,), 0.5, device=device, dtype=dtype),
        ])
        t_grid = torch.linspace(-3.0, 3.0, 17, device=device, dtype=dtype)
        target = torch.exp(-0.5 * t_grid.square()).unsqueeze(0)
        val = (dirs, target_scale, t_grid, target)
        _SIGREG_CACHE[key] = val
    return val


# =============================================================================
# STRICT DEVICE PLACEMENT CONTRACT (FIXES CANARY CPU/CUDA MIXED-DEVICE BUG)
# =============================================================================
def _tree_to_cpu_clone(obj: Any) -> Any:
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _tree_to_cpu_clone(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_tree_to_cpu_clone(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_tree_to_cpu_clone(v) for v in obj)
    return copy.deepcopy(obj)


def _route_single_state_devices(d: Dict[str, Any], device: Union[str, torch.device]) -> Dict[str, Any]:
    """Enforces the canonical single-state device contract:
      - Active compute tensors (theta, eta, zeta, v_theta, adam_eta, adam_zeta, u, c, boundary[3]) -> `device`
      - Archive & metadata tensors (M_ep, own_anchors, slots.mu/inv_var/witnesses/birth_spec,
        shadow_action_meta) -> STRICTLY 'cpu'.
    Eliminates mixed cpu/cuda errors after checkpoint reload."""
    dev = torch.device(device)
    sample_th = next(iter(d['theta'].values()))
    dt = sample_th.dtype

    d['theta'] = {k: v.detach().to(device=dev, dtype=dt).clone().requires_grad_(True) for k, v in d['theta'].items()}
    d['eta'] = {k: v.detach().to(device=dev, dtype=dt).clone().requires_grad_(True) for k, v in d['eta'].items()}
    d['zeta'] = {k: v.detach().to(device=dev, dtype=dt).clone().requires_grad_(True) for k, v in d['zeta'].items()}
    d['v_theta'] = {k: v.detach().to(device=dev, dtype=dt).clone() for k, v in d['v_theta'].items()}
    d['adam_eta'] = {
        k: (int(v[0]), v[1].detach().to(device=dev, dtype=dt).clone(), v[2].detach().to(device=dev, dtype=dt).clone())
        for k, v in d['adam_eta'].items()
    }
    d['adam_zeta'] = {
        k: (int(v[0]), v[1].detach().to(device=dev, dtype=dt).clone(), v[2].detach().to(device=dev, dtype=dt).clone())
        for k, v in d['adam_zeta'].items()
    }
    d['u'] = d['u'].detach().to(device=dev, dtype=dt).clone()
    d['c'] = d['c'].detach().to(device=dev, dtype=dt).clone()
    bo, bi, ba, bm = d['boundary']
    d['boundary'] = (list(bo), int(bi), float(ba), bm.detach().to(device=dev, dtype=dt).clone())

    # Archive / metadata MUST stay strictly on CPU to match collect_phase appends
    if 'M_ep' in d and d['M_ep']:
        d['M_ep'] = [_tree_to_cpu_clone(rec) for rec in d['M_ep']]
    if 'own_anchors' in d and d['own_anchors']:
        d['own_anchors'] = [_tree_to_cpu_clone(anc) for anc in d['own_anchors']]
    if 'slots' in d:
        for sl in d['slots']:
            if sl.mu is not None:
                sl.mu = sl.mu.detach().cpu().clone()
            if sl.inv_var is not None:
                sl.inv_var = sl.inv_var.detach().cpu().clone()
            if sl.witnesses:
                sl.witnesses = [_tree_to_cpu_clone(w) for w in sl.witnesses]
            if sl.birth_spec is not None:
                sl.birth_spec = _tree_to_cpu_clone(sl.birth_spec)
    if d.get('shadow_action_meta') is not None:
        d['shadow_action_meta'] = _tree_to_cpu_clone(d['shadow_action_meta'])
    if d.get('shadow') is not None:
        d['shadow'] = _route_single_state_devices(d['shadow'], dev)
    return d


def load_single_checkpoint_safe(path: Union[Path, str], device: Union[str, torch.device] = 'cpu') -> Dict[str, Any]:
    """Safe single-lifetime checkpoint loader (compatible with R2/R4/R5 checkpoints).
    Always loads to CPU first and enforces the canonical Device Placement Contract."""
    d = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(d.get('world'), dict):
        d['world'] = ScalarWorld.restore(d['world'])
    if 'torch_rng' in d:
        torch.set_rng_state(d.pop('torch_rng').cpu())
    cuda_rng = d.pop('cuda_rng', None)
    dev = torch.device(device)
    if dev.type == 'cuda' and cuda_rng is not None:
        torch.cuda.set_rng_state_all([x.cpu() for x in cuda_rng])
    return _route_single_state_devices(d, dev)


def verify_single_state_device_contract(state: Dict[str, Any], expected_device: Union[str, torch.device]) -> None:
    """Asserts every active tensor is on expected_device and every archive tensor is on cpu."""
    exp = torch.device(expected_device)
    for k in ('theta', 'eta', 'zeta', 'v_theta'):
        for pk, pv in state[k].items():
            if pv.device != exp:
                raise AssertionError(f"Active tensor {k}[{pk}] on {pv.device}, expected {exp}")
    for k in ('adam_eta', 'adam_zeta'):
        for pk, (_, m, s) in state[k].items():
            if m.device != exp or s.device != exp:
                raise AssertionError(f"Optimizer {k}[{pk}] on {m.device}/{s.device}, expected {exp}")
    for k in ('u', 'c'):
        if state[k].device != exp:
            raise AssertionError(f"Recurrent {k} on {state[k].device}, expected {exp}")
    if state['boundary'][3].device != exp:
        raise AssertionError(f"boundary_m on {state['boundary'][3].device}, expected {exp}")
    for idx, rec in enumerate(state.get('M_ep', [])):
        for rk, rv in rec.items():
            if torch.is_tensor(rv) and rv.device.type != 'cpu':
                raise AssertionError(f"M_ep[{idx}][{rk}] on {rv.device}, expected cpu")
    for sl in state.get('slots', []):
        if sl.mu is not None and sl.mu.device.type != 'cpu':
            raise AssertionError(f"slot {sl.slot_id}.mu on {sl.mu.device}, expected cpu")
        for wi, w in enumerate(sl.witnesses):
            for wk, wv in w.items():
                if torch.is_tensor(wv) and wv.device.type != 'cpu':
                    raise AssertionError(f"slot {sl.slot_id}.witness[{wi}][{wk}] on {wv.device}, expected cpu")
    if state.get('shadow') is not None:
        verify_single_state_device_contract(state['shadow'], exp)


# =============================================================================
# BATCHED FUNCTIONAL PRIMITIVES (ZERO-COPY DETACH, ALGEBRAIC NORMS, ACTIVE AUTOGRAD)
# =============================================================================
def detached_dict_b(p: Dict[str, torch.Tensor], grad: bool = False) -> Dict[str, torch.Tensor]:
    if not grad:
        return {k: v.detach() for k, v in p.items()}
    return {k: v.detach().clone().requires_grad_(True) for k, v in p.items()}


def blin_raw(x: torch.Tensor, W: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if x.ndim == 2:
        return torch.bmm(x.unsqueeze(1), W.transpose(1, 2)).squeeze(1) + b
    if x.ndim == 3:
        return torch.bmm(x, W.transpose(1, 2)) + b.unsqueeze(1)
    B = x.shape[0]
    lead = x.shape[1:-1]
    x2 = x.reshape(B, -1, x.shape[-1])
    y2 = torch.bmm(x2, W.transpose(1, 2)) + b.unsqueeze(1)
    return y2.reshape((B,) + lead + (W.shape[1],))


def blin(p: Dict[str, torch.Tensor], name: str, x: torch.Tensor) -> torch.Tensor:
    return blin_raw(x, p[name + '.weight'], p[name + '.bias'])


def bgru_cell(p: Dict[str, torch.Tensor], name: str, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    ih = blin_raw(x, p[name + '.weight_ih'], p[name + '.bias_ih'])
    hh = blin_raw(h, p[name + '.weight_hh'], p[name + '.bias_hh'])
    ir, iz, inn = ih.chunk(3, -1)
    hr, hz, hn = hh.chunk(3, -1)
    r = torch.sigmoid(ir + hr)
    z = torch.sigmoid(iz + hz)
    v = torch.tanh(inn + r * hn)
    return (1.0 - z) * v + z * h


def bgru_step_pre_ih(W_hh_T: torch.Tensor, b_hh: torch.Tensor, ih_t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    hh = torch.bmm(h.unsqueeze(1), W_hh_T).squeeze(1) + b_hh
    ir, iz, inn = ih_t.chunk(3, -1)
    hr, hz, hn = hh.chunk(3, -1)
    r = torch.sigmoid(ir + hr)
    z = torch.sigmoid(iz + hz)
    v = torch.tanh(inn + r * hn)
    return (1.0 - z) * v + z * h


def grads_dict_b(
    loss_vec: torch.Tensor,
    p: Dict[str, torch.Tensor],
    create: bool = False,
    retain: Optional[bool] = None,
    active_keys: Optional[Sequence[str]] = None,
) -> Dict[str, Optional[torch.Tensor]]:
    """Block-diagonal independent per-lifetime gradients via sum(loss_vec).
    Optionally restricts autograd inputs to `active_keys` (returning None for provably unused keys)."""
    if active_keys is None:
        keys = list(p.keys())
        vals = tuple(p[k] for k in keys)
        gs = torch.autograd.grad(loss_vec.sum(), vals, allow_unused=True, create_graph=create, retain_graph=retain)
        return dict(zip(keys, gs))
    keys = list(active_keys)
    vals = tuple(p[k] for k in keys)
    gs = torch.autograd.grad(loss_vec.sum(), vals, allow_unused=True, create_graph=create, retain_graph=retain)
    out: Dict[str, Optional[torch.Tensor]] = {k: None for k in p}
    for k, g in zip(keys, gs):
        out[k] = g
    return out


def _broadcast_mask(mask: torch.Tensor, ndim: int) -> torch.Tensor:
    if mask.ndim == ndim:
        return mask
    return mask.reshape(mask.shape + (1,) * (ndim - mask.ndim))


def batched_grad_norm(
    gs: Dict[str, Optional[torch.Tensor]],
    B: int,
    device,
    dtype,
    active_masks: Optional[Dict[str, torch.Tensor]] = None,
) -> torch.Tensor:
    sq = torch.zeros(B, device=device, dtype=dtype)
    float_cache: Dict[int, torch.Tensor] = {}
    for k, v in gs.items():
        if v is None:
            continue
        t = v.detach()
        if active_masks is not None and k in active_masks:
            m = active_masks[k]
            mid = id(m)
            mf = float_cache.get(mid)
            if mf is None:
                mf = m.to(dtype=dtype)
                float_cache[mid] = mf
            t = t * _broadcast_mask(mf, t.ndim)
        sq = sq + t.square().sum(dim=tuple(range(1, t.ndim)))
    return torch.sqrt(sq.clamp_min(0.0))


def batched_functional_momentum(
    p: Dict[str, torch.Tensor],
    v: Dict[str, torch.Tensor],
    g: Dict[str, Optional[torch.Tensor]],
    B: int,
    active_masks: Optional[Dict[str, torch.Tensor]] = None,
    lr: float = 0.003,
    mu: float = 0.9,
    grad_scale_max: float = 5.0,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Exact per-lifetime None-vs-Explicit-Zero momentum with algebraic norm identities.
    Eliminates zeros_like allocations and 2 redundant per-key norm loops (eff_norm = raw_norm * inv_scale,
    step_norm = lr * mom_norm)."""
    sample = next(iter(p.values()))
    dev, dt = sample.device, sample.dtype
    sq_terms = []
    masked_g: Dict[str, Optional[torch.Tensor]] = {}
    float_masks: Dict[int, torch.Tensor] = {}

    for k in p:
        gk = g[k]
        if gk is None:
            masked_g[k] = None
            continue
        if active_masks is not None and k in active_masks:
            m = active_masks[k]
            mid = id(m)
            mf = float_masks.get(mid)
            if mf is None:
                mf = m.to(dtype=dt)
                float_masks[mid] = mf
            gk_m = gk * _broadcast_mask(mf, gk.ndim)
        else:
            gk_m = gk
        masked_g[k] = gk_m
        sq_terms.append(gk_m.square().sum(dim=tuple(range(1, gk_m.ndim))))

    if sq_terms:
        sq_sum = torch.stack(sq_terms, dim=0).sum(dim=0)
        raw_norm = torch.sqrt(sq_sum.detach().clamp_min(0.0))
        if grad_scale_max > 0:
            inv_scale = torch.rsqrt(1.0 + sq_sum / (grad_scale_max * grad_scale_max))
            eff_norm = raw_norm * inv_scale.detach()
        else:
            inv_scale = None
            eff_norm = raw_norm
    else:
        raw_norm = torch.zeros(B, device=dev, dtype=dt)
        inv_scale = None
        eff_norm = raw_norm

    vn, pn = {}, {}
    mom_sq = torch.zeros(B, device=dev, dtype=dt)

    for k in p:
        gk_m = masked_g[k]
        if gk_m is None:
            vn[k] = v[k]
            pn[k] = p[k]
            continue
        if inv_scale is not None:
            sc = inv_scale.reshape((B,) + (1,) * (gk_m.ndim - 1))
            gk_eff = gk_m * sc
        else:
            gk_eff = gk_m

        if active_masks is not None and k in active_masks:
            m = active_masks[k]
            mb = _broadcast_mask(m, p[k].ndim)
            vn_k = torch.where(mb, mu * v[k] + gk_eff, v[k])
            pn_k = torch.where(mb, p[k] - lr * vn_k, p[k])
            with torch.no_grad():
                mf = float_masks[id(m)]
                v_det = vn_k.detach() * _broadcast_mask(mf, vn_k.ndim)
                mom_sq = mom_sq + v_det.square().sum(dim=tuple(range(1, vn_k.ndim)))
        else:
            vn_k = mu * v[k] + gk_eff
            pn_k = p[k] - lr * vn_k
            with torch.no_grad():
                mom_sq = mom_sq + vn_k.detach().square().sum(dim=tuple(range(1, vn_k.ndim)))
        vn[k] = vn_k
        pn[k] = pn_k

    mom_norm = torch.sqrt(mom_sq.clamp_min(0.0))
    step_norm = lr * mom_norm
    scale_factor = torch.where(raw_norm > 1e-12, eff_norm / raw_norm.clamp_min(1e-12), torch.ones_like(raw_norm))
    stats = {
        'raw_grad_norm': raw_norm,
        'eff_grad_norm': eff_norm,
        'scale_factor': scale_factor,
        'momentum_norm': mom_norm,
        'step_norm': step_norm,
    }
    return pn, vn, stats


def batched_adam_none_freeze(
    p: Dict[str, torch.Tensor],
    state: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    g: Dict[str, Optional[torch.Tensor]],
    B: int,
    active_masks: Optional[Dict[str, torch.Tensor]] = None,
    lr: float = 0.001,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]], torch.Tensor]:
    """Per-lifetime Adam preserving exact None-freeze semantics with scalar bias-correction & minimal cloning."""
    sample = next(iter(p.values()))
    dev, dt = sample.device, sample.dtype
    out, new = {}, {}
    step_sq = torch.zeros(B, device=dev, dtype=dt)
    with torch.no_grad():
        for k, val in p.items():
            n, m, s = state[k]
            gk = g[k]
            if gk is None:
                out[k] = val.detach().clone().requires_grad_(True)
                new[k] = (n, m, s)
                continue
            act = active_masks[k] if (active_masks is not None and k in active_masks) else None
            if act is None:
                n_new = n + 1
                nf = n_new.to(dtype=dt)
                bc1 = (1.0 - 0.9 ** nf).reshape((B,) + (1,) * (val.ndim - 1))
                bc2 = (1.0 - 0.999 ** nf).reshape((B,) + (1,) * (val.ndim - 1))
                m_new = 0.9 * m + 0.1 * gk
                s_new = 0.999 * s + 0.001 * gk.square()
                upd = lr * (m_new / bc1) / (torch.sqrt(s_new / bc2) + 1e-8)
                val_new = val - upd
                step_sq = step_sq + upd.square().sum(dim=tuple(range(1, upd.ndim)))
                out[k] = val_new.requires_grad_(True)
                new[k] = (n_new, m_new, s_new)
            else:
                n_new = torch.where(act, n + 1, n)
                nf = n_new.clamp_min(1).to(dtype=dt)
                bc1 = (1.0 - 0.9 ** nf).reshape((B,) + (1,) * (val.ndim - 1))
                bc2 = (1.0 - 0.999 ** nf).reshape((B,) + (1,) * (val.ndim - 1))
                m_cand = 0.9 * m + 0.1 * gk
                s_cand = 0.999 * s + 0.001 * gk.square()
                upd = lr * (m_cand / bc1) / (torch.sqrt(s_cand / bc2) + 1e-8)
                act_b = _broadcast_mask(act, val.ndim)
                val_new = torch.where(act_b, val - upd, val)
                m_new = torch.where(act_b, m_cand, m)
                s_new = torch.where(act_b, s_cand, s)
                upd_m = upd * act.to(dtype=dt).reshape((B,) + (1,) * (upd.ndim - 1))
                step_sq = step_sq + upd_m.square().sum(dim=tuple(range(1, upd.ndim)))
                out[k] = val_new.requires_grad_(True)
                new[k] = (n_new, m_new, s_new)
    return out, new, torch.sqrt(step_sq.clamp_min(0.0))


# =============================================================================
# PARAMETER PACKING / UNPACKING (STACKED OP BANK <-> SINGLE-LIFETIME DICTS)
# =============================================================================
def pack_theta_list(thetas: Sequence[Dict[str, torch.Tensor]], device, dtype) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    base_keys = [k for k in thetas[0].keys() if not k.startswith('op_')]
    for k in base_keys:
        out[k] = torch.stack([th[k].detach().to(device=device, dtype=dtype) for th in thetas], dim=0).requires_grad_(True)
    for suf in OP_PARAM_SUFFIXES:
        per_b = [
            torch.stack([th[f'op_{s}.{suf}'].detach().to(device=device, dtype=dtype) for s in range(N_SLOTS_MAX)], dim=0)
            for th in thetas
        ]
        out[OP_BANK_PREFIX + suf] = torch.stack(per_b, dim=0).requires_grad_(True)
    return out


def pack_vtheta_list(vthetas: Sequence[Dict[str, torch.Tensor]], device, dtype) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    base_keys = [k for k in vthetas[0].keys() if not k.startswith('op_')]
    for k in base_keys:
        out[k] = torch.stack([vt[k].detach().to(device=device, dtype=dtype) for vt in vthetas], dim=0)
    for suf in OP_PARAM_SUFFIXES:
        per_b = [
            torch.stack([vt[f'op_{s}.{suf}'].detach().to(device=device, dtype=dtype) for s in range(N_SLOTS_MAX)], dim=0)
            for vt in vthetas
        ]
        out[OP_BANK_PREFIX + suf] = torch.stack(per_b, dim=0)
    return out


def unpack_theta_single(theta_b: Dict[str, torch.Tensor], b: int, grad: bool = True) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k, v in theta_b.items():
        if k.startswith(OP_BANK_PREFIX):
            suf = k[len(OP_BANK_PREFIX):]
            for s in range(N_SLOTS_MAX):
                out[f'op_{s}.{suf}'] = v[b, s].detach().clone().requires_grad_(grad)
        else:
            out[k] = v[b].detach().clone().requires_grad_(grad)
    return out


def pack_simple_dict_list(dicts: Sequence[Dict[str, torch.Tensor]], device, dtype, grad: bool = True) -> Dict[str, torch.Tensor]:
    out = {}
    for k in dicts[0].keys():
        out[k] = torch.stack([d[k].detach().to(device=device, dtype=dtype) for d in dicts], dim=0).requires_grad_(grad)
    return out


def unpack_simple_dict_single(d_b: Dict[str, torch.Tensor], b: int, grad: bool = True) -> Dict[str, torch.Tensor]:
    return {k: v[b].detach().clone().requires_grad_(grad) for k, v in d_b.items()}


def pack_adam_list(adams: Sequence[Dict[str, Tuple[int, torch.Tensor, torch.Tensor]]], device, dtype):
    out = {}
    for k in adams[0].keys():
        ns = torch.tensor([int(a[k][0]) for a in adams], device=device, dtype=torch.long)
        ms = torch.stack([a[k][1].detach().to(device=device, dtype=dtype) for a in adams], dim=0)
        ss = torch.stack([a[k][2].detach().to(device=device, dtype=dtype) for a in adams], dim=0)
        out[k] = (ns, ms, ss)
    return out


def unpack_adam_single(adam_b: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]], b: int):
    return {k: (int(v[0][b].item()), v[1][b].detach().clone(), v[2][b].detach().clone()) for k, v in adam_b.items()}


def batched_param_hashes(p: Dict[str, torch.Tensor], B: int, is_theta: bool = False) -> List[str]:
    cpu_p = {k: v.detach().cpu().contiguous() for k, v in p.items()}
    if is_theta:
        hashes = []
        for b in range(B):
            single = {}
            for k, v in cpu_p.items():
                if k.startswith(OP_BANK_PREFIX):
                    suf = k[len(OP_BANK_PREFIX):]
                    for s in range(N_SLOTS_MAX):
                        single[f'op_{s}.{suf}'] = v[b, s]
                else:
                    single[k] = v[b]
            hashes.append(param_hash(single))
        return hashes
    hashes = []
    ordered_keys = sorted(cpu_p.keys())
    for b in range(B):
        parts = []
        for k in ordered_keys:
            arr = cpu_p[k][b].contiguous().numpy()
            parts.append(k + hashlib.sha256(arr.tobytes()).hexdigest())
        hashes.append(hashlib.sha256(''.join(parts).encode()).hexdigest())
    return hashes


# =============================================================================
# O(1) GPU-RESIDENT RING BUFFER EPISODIC MEMORY (ZERO FIFO SHIFT/CLONE!)
# =============================================================================
class RingBatchedMepBuffer:
    """True O(1) ring buffer storing exact immutable Fast Memory snapshots on GPU.
    Eliminates R5's O(B * M_cap * 21) FIFO shift+clone storm on every phase once M_ep saturates."""

    TENSOR_FIELDS: Tuple[str, ...] = (
        'm', 'm_prev', 'z_core', 'a_prev', 'a_norm', 'e_res', 'dz_base',
        'g_down', 'tau_transport', 'amp_ratio', 's_aug',
        'o_prev_vec', 'o_vec', 'o_next_vec', 'o_next_int',
        'commit', 'available', 'episode', 'clock', 'local', 'cum_disp',
    )

    def __init__(self, B: int, M_cap: int, obs_dim: int, device, dtype):
        self.B = int(B)
        self.M_cap = int(M_cap)
        self.obs_dim = int(obs_dim)
        self.device = torch.device(device)
        self.dtype = dtype

        self.lengths = torch.zeros(B, device=device, dtype=torch.long)
        self.lengths_cpu: List[int] = [0] * B
        self.head_cpu: List[int] = [0] * B  # physical ring index of oldest valid record
        self._arange_cap = torch.arange(M_cap, device=device, dtype=torch.long)

        self.m = torch.zeros((B, M_cap, D_MEM), device=device, dtype=dtype)
        self.m_prev = torch.zeros((B, M_cap, D_MEM), device=device, dtype=dtype)
        self.z_core = torch.zeros((B, M_cap, D_CORE), device=device, dtype=dtype)
        self.a_prev = torch.zeros((B, M_cap), device=device, dtype=dtype)
        self.a_norm = torch.zeros((B, M_cap, 1), device=device, dtype=dtype)
        self.e_res = torch.zeros((B, M_cap, D_CORE), device=device, dtype=dtype)
        self.dz_base = torch.zeros((B, M_cap, D_CORE), device=device, dtype=dtype)
        self.g_down = torch.zeros((B, M_cap, D_CORE), device=device, dtype=dtype)
        self.tau_transport = torch.zeros((B, M_cap, D_CORE), device=device, dtype=dtype)
        self.amp_ratio = torch.zeros((B, M_cap), device=device, dtype=dtype)
        self.s_aug = torch.zeros((B, M_cap, D_AUG), device=device, dtype=dtype)
        self.o_prev_vec = torch.zeros((B, M_cap, obs_dim), device=device, dtype=dtype)
        self.o_vec = torch.zeros((B, M_cap, obs_dim), device=device, dtype=dtype)
        self.o_next_vec = torch.zeros((B, M_cap, obs_dim), device=device, dtype=dtype)
        self.o_next_int = torch.zeros((B, M_cap), device=device, dtype=torch.long)
        self.commit = torch.zeros((B, M_cap), device=device, dtype=torch.long)
        self.available = torch.zeros((B, M_cap), device=device, dtype=torch.long)
        self.episode = torch.zeros((B, M_cap), device=device, dtype=torch.long)
        self.clock = torch.zeros((B, M_cap), device=device, dtype=torch.long)
        self.local = torch.zeros((B, M_cap), device=device, dtype=torch.long)
        self.cum_disp = torch.zeros((B, M_cap), device=device, dtype=dtype)
        # Lightweight Python metadata in chronological order (size <= M_cap)
        self.phases: List[List[str]] = [[] for _ in range(B)]
        self.vers: List[List[str]] = [[] for _ in range(B)]
        self.view_ids: List[List[Tuple[str, ...]]] = [[] for _ in range(B)]

    def _tensor_fields(self) -> Tuple[str, ...]:
        return self.TENSOR_FIELDS

    def chronological_phys_indices(self, b: int) -> torch.Tensor:
        """Returns 1D tensor of length L giving physical ring indices in exact chronological FIFO order."""
        L = self.lengths_cpu[b]
        if L == 0:
            return torch.empty(0, device=self.device, dtype=torch.long)
        h = self.head_cpu[b]
        if h == 0:
            return self._arange_cap[:L]
        return (self._arange_cap[:L] + h) % self.M_cap

    def get_slots_m_view(self, j_list: List[int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-copy GPU view of available memory keys/values.
        When not wrapped (head==0), slots 0..L-1 are valid; when wrapped (L==M_cap), all 0..M_cap-1
        are valid and `available[b, phys]` matches `m[b, phys]` directly."""
        max_len = max(self.lengths_cpu) if self.B > 0 else 0
        if max_len == 0:
            return (
                self.m.new_zeros((self.B, 0, D_MEM)),
                torch.zeros((self.B, 0), device=self.device, dtype=torch.bool),
                torch.zeros(self.B, device=self.device, dtype=torch.bool),
            )
        slots_m = self.m[:, :max_len, :]
        idx = self._arange_cap[:max_len].unsqueeze(0)
        j_t = torch.tensor(j_list, device=self.device, dtype=torch.long).unsqueeze(1)
        mask = (idx < self.lengths.unsqueeze(1)) & (self.available[:, :max_len] <= j_t)
        has_mem = mask.any(dim=1)
        return slots_m, mask, has_mem

    def snapshot_last_k_m(self, k: int = 32) -> Tuple[torch.Tensor, torch.Tensor]:
        """Vectorized GPU snapshot of each lifetime's last <=k `m` vectors in exact chronological order."""
        max_len = min(k, max(self.lengths_cpu)) if self.B > 0 else 0
        if max_len == 0:
            return (
                self.m.new_zeros((self.B, 0, D_MEM)),
                torch.zeros((self.B, 0), device=self.device, dtype=torch.bool),
            )
        # Compute gather indices [B, max_len] in one vectorized op!
        takes = [min(k, L) for L in self.lengths_cpu]
        starts = [(self.head_cpu[b] + self.lengths_cpu[b] - takes[b]) % self.M_cap if takes[b] > 0 else 0 for b in range(self.B)]
        starts_t = torch.tensor(starts, device=self.device, dtype=torch.long).unsqueeze(1)
        takes_t = torch.tensor(takes, device=self.device, dtype=torch.long).unsqueeze(1)
        offs = self._arange_cap[:max_len].unsqueeze(0)
        phys = (starts_t + offs) % self.M_cap  # [B, max_len]
        out_mask = offs < takes_t
        b_idx = torch.arange(self.B, device=self.device, dtype=torch.long).unsqueeze(1).expand(-1, max_len)
        out_m = self.m[b_idx, phys] * out_mask.unsqueeze(-1).to(dtype=self.dtype)
        return out_m, out_mask

    def append_records_batched(self, pending: Dict[str, Any]):
        """O(1) vectorized ring-buffer scatter append across ALL B lifetimes in ONE op per field!"""
        if not pending or pending['count_total'] == 0:
            return
        dst_b: List[int] = []
        dst_pos: List[int] = []
        src_idx: List[int] = []
        M_cap = self.M_cap

        for b in range(self.B):
            idxs = pending['per_b_indices'][b]
            k = len(idxs)
            if k == 0:
                continue
            cur = self.lengths_cpu[b]
            head = self.head_cpu[b]
            if k >= M_cap:
                keep_idxs = idxs[k - M_cap:]
                for pos_i, si in enumerate(keep_idxs):
                    dst_b.append(b)
                    dst_pos.append(pos_i)
                    src_idx.append(si)
                self.head_cpu[b] = 0
                self.lengths_cpu[b] = M_cap
            else:
                write_start = (head + cur) % M_cap
                for off_i, si in enumerate(idxs):
                    dst_b.append(b)
                    dst_pos.append((write_start + off_i) % M_cap)
                    src_idx.append(si)
                new_tot = cur + k
                if new_tot <= M_cap:
                    self.lengths_cpu[b] = new_tot
                else:
                    drop = new_tot - M_cap
                    self.head_cpu[b] = (head + drop) % M_cap
                    self.lengths_cpu[b] = M_cap
            self.phases[b] = (self.phases[b] + [pending['phase']] * k)[-M_cap:]
            self.vers[b] = (self.vers[b] + [pending['vers'][b]] * k)[-M_cap:]
            self.view_ids[b] = (self.view_ids[b] + [pending['view_ids'][b]] * k)[-M_cap:]

        if not dst_b:
            return
        db_t = torch.tensor(dst_b, device=self.device, dtype=torch.long)
        dp_t = torch.tensor(dst_pos, device=self.device, dtype=torch.long)
        si_t = torch.tensor(src_idx, device=self.device, dtype=torch.long)
        for f in self.TENSOR_FIELDS:
            getattr(self, f)[db_t, dp_t] = pending[f][si_t]
        self.lengths.copy_(torch.tensor(self.lengths_cpu, device=self.device, dtype=torch.long))

    def clone_subset(self, indices: Sequence[int]) -> 'RingBatchedMepBuffer':
        idx_list = list(indices)
        idx_t = torch.tensor(idx_list, device=self.device, dtype=torch.long)
        sub = RingBatchedMepBuffer(len(idx_list), self.M_cap, self.obs_dim, self.device, self.dtype)
        sub.lengths.copy_(self.lengths[idx_t])
        sub.lengths_cpu = [self.lengths_cpu[i] for i in idx_list]
        sub.head_cpu = [self.head_cpu[i] for i in idx_list]
        any_wrapped = any(sub.head_cpu[i] != 0 for i in range(sub.B))
        copy_len = self.M_cap if any_wrapped else (max(sub.lengths_cpu) if sub.B > 0 else 0)
        if copy_len > 0:
            for f in self.TENSOR_FIELDS:
                getattr(sub, f)[:, :copy_len].copy_(getattr(self, f)[idx_t, :copy_len])
        sub.phases = [list(self.phases[i]) for i in idx_list]
        sub.vers = [list(self.vers[i]) for i in idx_list]
        sub.view_ids = [list(self.view_ids[i]) for i in idx_list]
        return sub

    def copy_from_single_lists(self, mep_lists: Sequence[List[Dict[str, Any]]]):
        for b, recs in enumerate(mep_lists):
            recs = recs[-self.M_cap:]
            L = len(recs)
            self.lengths[b] = L
            self.lengths_cpu[b] = L
            self.head_cpu[b] = 0
            if L == 0:
                continue
            self.m[b, :L] = torch.stack([r['m'].to(self.device, self.dtype) for r in recs])
            self.m_prev[b, :L] = torch.stack([r.get('m_prev', r['m']).to(self.device, self.dtype) for r in recs])
            self.z_core[b, :L] = torch.stack([r['z_core'].to(self.device, self.dtype) for r in recs])
            self.a_prev[b, :L] = torch.tensor([float(r.get('a_prev', 0.0)) for r in recs], device=self.device, dtype=self.dtype)
            self.a_norm[b, :L] = torch.stack([r['a_norm'].to(self.device, self.dtype) for r in recs])
            self.e_res[b, :L] = torch.stack([r['e_res'].to(self.device, self.dtype) for r in recs])
            self.dz_base[b, :L] = torch.stack([r['dz_base'].to(self.device, self.dtype) for r in recs])
            self.g_down[b, :L] = torch.stack([r['g_down'].to(self.device, self.dtype) for r in recs])
            self.tau_transport[b, :L] = torch.stack([r['tau_transport'].to(self.device, self.dtype) for r in recs])
            self.amp_ratio[b, :L] = torch.tensor([float(r.get('amp_ratio', 0.0)) for r in recs], device=self.device, dtype=self.dtype)
            self.s_aug[b, :L] = torch.stack([r['s_aug'].to(self.device, self.dtype) for r in recs])
            self.o_prev_vec[b, :L] = torch.tensor([list(r['o_prev_vec']) for r in recs], device=self.device, dtype=self.dtype)
            self.o_vec[b, :L] = torch.tensor([list(r['o_vec']) for r in recs], device=self.device, dtype=self.dtype)
            self.o_next_vec[b, :L] = torch.tensor([list(r['o_next_vec']) for r in recs], device=self.device, dtype=self.dtype)
            self.o_next_int[b, :L] = torch.tensor([int(r['o_next_int']) for r in recs], device=self.device, dtype=torch.long)
            self.commit[b, :L] = torch.tensor([int(r['commit']) for r in recs], device=self.device, dtype=torch.long)
            self.available[b, :L] = torch.tensor([int(r['available']) for r in recs], device=self.device, dtype=torch.long)
            self.episode[b, :L] = torch.tensor([int(r['episode']) for r in recs], device=self.device, dtype=torch.long)
            self.clock[b, :L] = torch.tensor([int(r['clock']) for r in recs], device=self.device, dtype=torch.long)
            self.local[b, :L] = torch.tensor([int(r['local']) for r in recs], device=self.device, dtype=torch.long)
            self.cum_disp[b, :L] = torch.tensor([float(r.get('cum_disp', 0.0)) for r in recs], device=self.device, dtype=self.dtype)
            self.phases[b] = [str(r.get('phase', 'A')) for r in recs]
            self.vers[b] = [str(r.get('version', '')) for r in recs]
            self.view_ids[b] = [tuple(r.get('view_ids', ())) for r in recs]

    def export_compact_single(self, b: int) -> Dict[str, Any]:
        """Fast tensor-native single-lifetime M_ep snapshot (in exact chronological order, ~10x faster than 256 dicts)."""
        L = self.lengths_cpu[b]
        d: Dict[str, Any] = {
            'M_cap': self.M_cap, 'obs_dim': self.obs_dim, 'length': L,
            'phases': list(self.phases[b]), 'vers': list(self.vers[b]), 'view_ids': list(self.view_ids[b]),
        }
        if L > 0:
            phys = self.chronological_phys_indices(b)
            for f in self.TENSOR_FIELDS:
                d[f] = getattr(self, f)[b, phys].detach().cpu().clone()
        return d

    def load_compact_single(self, b: int, d: Dict[str, Any]):
        """Loads a compact single-lifetime M_ep snapshot into slot b (head=0, chronological)."""
        L = int(d['length'])
        self.lengths[b] = L
        self.lengths_cpu[b] = L
        self.head_cpu[b] = 0
        if L > 0:
            for f in self.TENSOR_FIELDS:
                tgt = getattr(self, f)
                tgt[b, :L] = d[f].to(device=self.device, dtype=tgt.dtype)
        self.phases[b] = list(d['phases'])
        self.vers[b] = list(d['vers'])
        self.view_ids[b] = list(d['view_ids'])

    def export_single_list(self, b: int) -> List[Dict[str, Any]]:
        """Exports exact single-lifetime M_ep archive in chronological order with SHA-256 provenance tags."""
        L = self.lengths_cpu[b]
        if L == 0:
            return []
        phys = self.chronological_phys_indices(b)
        m_c = self.m[b, phys].detach().cpu()
        mp_c = self.m_prev[b, phys].detach().cpu()
        z_c = self.z_core[b, phys].detach().cpu()
        ap_c = self.a_prev[b, phys].detach().cpu().tolist()
        an_c = self.a_norm[b, phys].detach().cpu()
        e_c = self.e_res[b, phys].detach().cpu()
        dzb_c = self.dz_base[b, phys].detach().cpu()
        gd_c = self.g_down[b, phys].detach().cpu()
        tau_c = self.tau_transport[b, phys].detach().cpu()
        amp_c = self.amp_ratio[b, phys].detach().cpu().tolist()
        s_c = self.s_aug[b, phys].detach().cpu()
        opv_c = self.o_prev_vec[b, phys].detach().cpu().tolist()
        ov_c = self.o_vec[b, phys].detach().cpu().tolist()
        onv_c = self.o_next_vec[b, phys].detach().cpu().tolist()
        oni_c = self.o_next_int[b, phys].detach().cpu().tolist()
        com_c = self.commit[b, phys].detach().cpu().tolist()
        avl_c = self.available[b, phys].detach().cpu().tolist()
        ep_c = self.episode[b, phys].detach().cpu().tolist()
        clk_c = self.clock[b, phys].detach().cpu().tolist()
        loc_c = self.local[b, phys].detach().cpu().tolist()
        cd_c = self.cum_disp[b, phys].detach().cpu().tolist()

        out = []
        for i in range(L):
            ph = self.phases[b][i] if i < len(self.phases[b]) else 'A'
            ver = self.vers[b][i] if i < len(self.vers[b]) else ''
            vid = self.view_ids[b][i] if i < len(self.view_ids[b]) else ()
            mi = m_c[i].clone()
            out.append({
                'id': f'{com_c[i]}:{ph}:{clk_c[i]}',
                'm': mi,
                'm_prev': mp_c[i].clone(),
                'sha_m': hash_tensor(mi),
                'z_core': z_c[i].clone(),
                'a_prev': float(ap_c[i]),
                'a_norm': an_c[i].clone(),
                'e_res': e_c[i].clone(),
                'dz_base': dzb_c[i].clone(),
                'g_down': gd_c[i].clone(),
                'tau_transport': tau_c[i].clone(),
                'amp_ratio': float(amp_c[i]),
                's_aug': s_c[i].clone(),
                'o_prev_vec': list(opv_c[i]),
                'o_vec': list(ov_c[i]),
                'o_next_vec': list(onv_c[i]),
                'o_next_int': int(oni_c[i]),
                'sha_obs': hash_floats(list(ov_c[i]) + list(onv_c[i])),
                'version': ver,
                'cum_disp': float(cd_c[i]),
                'clock': int(clk_c[i]),
                'episode': int(ep_c[i]),
                'local': int(loc_c[i]),
                'phase': ph,
                'commit': int(com_c[i]),
                'available': int(avl_c[i]),
                'view_ids': vid,
                'provenance': 'REAL_LIVE_ORIGINAL',
                'obs_provenance': 'REAL_OBS_TRANSITION',
            })
        return out

    def state_dict(self) -> Dict[str, Any]:
        """Saves in normalized chronological order (head=0) for lossless R5/R6 interoperability."""
        max_len = max(self.lengths_cpu) if self.B > 0 else 0
        d: Dict[str, Any] = {
            'B': self.B, 'M_cap': self.M_cap, 'obs_dim': self.obs_dim,
            'lengths': self.lengths.detach().cpu().clone(),
            'max_len': max_len,
            'phases': [list(x) for x in self.phases],
            'vers': [list(x) for x in self.vers],
            'view_ids': [list(x) for x in self.view_ids],
        }
        any_wrapped = any(h != 0 for h in self.head_cpu)
        for f in self.TENSOR_FIELDS:
            src = getattr(self, f)
            if not any_wrapped or max_len == 0:
                d[f] = src[:, :max_len].detach().cpu().clone()
            else:
                out_t = torch.zeros((self.B, max_len) + src.shape[2:], dtype=src.dtype)
                for b in range(self.B):
                    L = self.lengths_cpu[b]
                    if L > 0:
                        phys = self.chronological_phys_indices(b)
                        out_t[b, :L] = src[b, phys].detach().cpu()
                d[f] = out_t
        return d

    @classmethod
    def from_state_dict(cls, d: Dict[str, Any], device, dtype) -> 'RingBatchedMepBuffer':
        buf = cls(d['B'], d['M_cap'], d['obs_dim'], device=device, dtype=dtype)
        buf.lengths.copy_(d['lengths'].to(device=device, dtype=torch.long))
        buf.lengths_cpu = [int(x) for x in d['lengths'].tolist()]
        buf.head_cpu = [0] * buf.B
        max_len = int(d['max_len'])
        if max_len > 0:
            for f in cls.TENSOR_FIELDS:
                t = d[f]
                target = getattr(buf, f)
                target[:, :max_len] = t.to(device=device, dtype=target.dtype)
        buf.phases = [list(x) for x in d['phases']]
        buf.vers = [list(x) for x in d['vers']]
        buf.view_ids = [list(x) for x in d['view_ids']]
        return buf


BatchedMepBuffer = RingBatchedMepBuffer


# =============================================================================
# CACHED BATCHED SLOT METADATA & WITNESS PACK + FUSED OPERATOR EXECUTION
# =============================================================================
@dataclass
class BatchedSlotMeta:
    B: int
    status: torch.Tensor
    creation_id: torch.Tensor
    is_live: torch.Tensor
    is_hold: torch.Tensor
    is_active: torch.Tensor
    live_scale: torch.Tensor
    p_ctx: torch.Tensor
    mu: torch.Tensor
    inv_var: torch.Tensor
    has_domain: torch.Tensor
    parent_adj: torch.Tensor
    parent_mask: torch.Tensor
    parent_mask_denom: torch.Tensor
    live_order: List[List[int]]
    hold_order: List[List[int]]
    any_live: bool
    any_hold: bool
    has_any_parent: bool
    has_any_domain: bool
    max_n_live: int
    max_n_hold: int
    live_rank_b: List[torch.Tensor]
    live_rank_s: List[torch.Tensor]
    hold_flat_b: torch.Tensor
    hold_flat_s: torch.Tensor
    live_flat_b: torch.Tensor
    live_flat_s: torch.Tensor
    live_flat_rank: torch.Tensor
    # Cached CPU copies & fast-path uniform-slot / flat-index / zero-sync DAG edge caches
    hold_flat_b_cpu: List[int]
    hold_flat_s_cpu: List[int]
    live_flat_b_cpu: List[int]
    live_flat_s_cpu: List[int]
    live_rank_b_cpu: List[List[int]]
    live_rank_s_cpu: List[List[int]]
    live_rank_flat: List[torch.Tensor]
    live_rank_uniform_slot: List[Optional[int]]
    hold_flat_idx: torch.Tensor
    hold_uniform_slot: Optional[int]
    live_flat_idx: torch.Tensor
    parent_adj_cpu: List[List[List[int]]]  # [b][s] -> list of valid parent slot_ids
    _edge_cache: Dict[Any, Any]


def _check_uniform_slot(bs: List[int], ss: List[int], B: int) -> Optional[int]:
    if len(bs) == B and B > 0 and bs == list(range(B)):
        s0 = ss[0]
        if all(s == s0 for s in ss):
            return s0
    return None


def build_slot_meta(slots_list: List[List[OperatorSlot]], device, dtype) -> BatchedSlotMeta:
    B = len(slots_list)
    status = torch.zeros((B, N_SLOTS_MAX), device=device, dtype=torch.long)
    creation_id = torch.full((B, N_SLOTS_MAX), -1, device=device, dtype=torch.long)
    live_scale = torch.zeros((B, N_SLOTS_MAX), device=device, dtype=dtype)
    p_ctx = torch.ones((B, N_SLOTS_MAX), device=device, dtype=dtype)
    mu = torch.zeros((B, N_SLOTS_MAX, D_AUG), device=device, dtype=dtype)
    inv_var = torch.ones((B, N_SLOTS_MAX, D_AUG), device=device, dtype=dtype)
    has_domain = torch.zeros((B, N_SLOTS_MAX), device=device, dtype=torch.bool)
    parent_adj = torch.zeros((B, N_SLOTS_MAX, N_SLOTS_MAX), device=device, dtype=torch.bool)
    parent_adj_cpu: List[List[List[int]]] = [[[] for _ in range(N_SLOTS_MAX)] for _ in range(B)]
    parent_mask = torch.zeros((B, N_SLOTS_MAX, D_AUG), device=device, dtype=dtype)
    parent_mask[:, :, :D_CORE + D_MEM + 1] = 1.0
    parent_mask_denom = torch.full((B, N_SLOTS_MAX), float(D_CORE + D_MEM + 1), device=device, dtype=dtype)

    base_phi = D_CORE + D_MEM + 1
    base_sum = base_phi + N_SLOTS_MAX * D_PHI

    live_order: List[List[int]] = []
    hold_order: List[List[int]] = []
    has_any_parent = False
    has_any_domain = False

    for b, sls in enumerate(slots_list):
        live_b = sorted([s for s in sls if s.status == 'LIVE'], key=lambda x: (x.creation_id, x.rev))
        hold_b = [s for s in sls if s.status == 'HOLD']
        live_by_id = {s.slot_id: s for s in live_b}
        live_order.append([s.slot_id for s in live_b])
        hold_order.append([s.slot_id for s in hold_b])

        for sl in sls:
            sid = sl.slot_id
            if sl.status == 'LIVE':
                status[b, sid] = STATUS_LIVE
            elif sl.status == 'HOLD':
                status[b, sid] = STATUS_HOLD
            else:
                continue
            creation_id[b, sid] = int(sl.creation_id)
            live_scale[b, sid] = float(sl.live_scale)
            p_ctx[b, sid] = float(sl.p_ctx)
            if sl.mu is not None and sl.inv_var is not None:
                mu[b, sid] = sl.mu.to(device=device, dtype=dtype)
                inv_var[b, sid] = sl.inv_var.to(device=device, dtype=dtype)
                has_domain[b, sid] = True
                has_any_domain = True

            pcids = sl.callable_parent_cids if len(sl.callable_parent_cids) == len(sl.callable_parents) else (None,) * len(sl.callable_parents)
            valid_pids = set()
            for pid, exp_cid in zip(sl.callable_parents, pcids):
                ps = live_by_id.get(pid)
                if ps is None:
                    continue
                if exp_cid is not None and ps.creation_id != exp_cid:
                    continue
                if ps.creation_id < sl.creation_id:
                    parent_adj[b, sid, pid] = True
                    parent_mask[b, sid, base_phi + pid] = 1.0
                    parent_mask[b, sid, base_sum + pid] = 1.0
                    valid_pids.add(pid)
                    has_any_parent = True
            parent_adj_cpu[b][sid] = sorted(valid_pids)
            parent_mask_denom[b, sid] = float(max(1.0, D_CORE + D_MEM + 1 + 2 * len(valid_pids)))

    is_live = status == STATUS_LIVE
    is_hold = status == STATUS_HOLD
    is_active = is_live | is_hold
    max_n_live = max((len(x) for x in live_order), default=0)
    max_n_hold = max((len(x) for x in hold_order), default=0)

    live_rank_b, live_rank_s = [], []
    live_rank_b_cpu, live_rank_s_cpu = [], []
    live_rank_flat, live_rank_uniform_slot = [], []
    for r in range(max_n_live):
        bs, ss = [], []
        for b in range(B):
            if r < len(live_order[b]):
                bs.append(b)
                ss.append(live_order[b][r])
        live_rank_b.append(torch.tensor(bs, device=device, dtype=torch.long))
        live_rank_s.append(torch.tensor(ss, device=device, dtype=torch.long))
        live_rank_b_cpu.append(bs)
        live_rank_s_cpu.append(ss)
        live_rank_flat.append(torch.tensor([b * N_SLOTS_MAX + s for b, s in zip(bs, ss)], device=device, dtype=torch.long))
        live_rank_uniform_slot.append(_check_uniform_slot(bs, ss, B))

    hb, hs = [], []
    for b in range(B):
        for s in hold_order[b]:
            hb.append(b)
            hs.append(s)
    hold_flat_b = torch.tensor(hb, device=device, dtype=torch.long)
    hold_flat_s = torch.tensor(hs, device=device, dtype=torch.long)
    hold_flat_idx = torch.tensor([b * N_SLOTS_MAX + s for b, s in zip(hb, hs)], device=device, dtype=torch.long)
    hold_uniform_slot = _check_uniform_slot(hb, hs, B)

    lb, ls, lrk = [], [], []
    for b in range(B):
        for rk, s in enumerate(live_order[b]):
            lb.append(b)
            ls.append(s)
            lrk.append(rk)
    live_flat_b = torch.tensor(lb, device=device, dtype=torch.long)
    live_flat_s = torch.tensor(ls, device=device, dtype=torch.long)
    live_flat_rank = torch.tensor(lrk, device=device, dtype=torch.long)
    live_flat_idx = torch.tensor([b * N_SLOTS_MAX + s for b, s in zip(lb, ls)], device=device, dtype=torch.long)

    return BatchedSlotMeta(
        B=B, status=status, creation_id=creation_id,
        is_live=is_live, is_hold=is_hold, is_active=is_active,
        live_scale=live_scale, p_ctx=p_ctx,
        mu=mu, inv_var=inv_var, has_domain=has_domain,
        parent_adj=parent_adj, parent_mask=parent_mask, parent_mask_denom=parent_mask_denom,
        live_order=live_order, hold_order=hold_order,
        any_live=(max_n_live > 0), any_hold=(max_n_hold > 0),
        has_any_parent=has_any_parent, has_any_domain=has_any_domain,
        max_n_live=max_n_live, max_n_hold=max_n_hold,
        live_rank_b=live_rank_b, live_rank_s=live_rank_s,
        hold_flat_b=hold_flat_b, hold_flat_s=hold_flat_s,
        live_flat_b=live_flat_b, live_flat_s=live_flat_s, live_flat_rank=live_flat_rank,
        hold_flat_b_cpu=hb, hold_flat_s_cpu=hs,
        live_flat_b_cpu=lb, live_flat_s_cpu=ls,
        live_rank_b_cpu=live_rank_b_cpu, live_rank_s_cpu=live_rank_s_cpu,
        live_rank_flat=live_rank_flat, live_rank_uniform_slot=live_rank_uniform_slot,
        hold_flat_idx=hold_flat_idx, hold_uniform_slot=hold_uniform_slot,
        live_flat_idx=live_flat_idx,
        parent_adj_cpu=parent_adj_cpu,
        _edge_cache={},
    )


def invalidate_struct_caches(state: Dict[str, Any], witness_changed: bool = True):
    state['_slot_meta_dirty'] = True
    state['_slot_meta'] = None
    if witness_changed:
        state['_witness_dirty'] = True
        state['_witness_pack'] = None


def get_cached_slot_meta(state: Dict[str, Any]) -> BatchedSlotMeta:
    if state.get('_slot_meta_dirty', True) or state.get('_slot_meta') is None:
        state['_slot_meta'] = build_slot_meta(state['slots'], state['device'], state['dtype'])
        state['_slot_meta_dirty'] = False
    return state['_slot_meta']


def build_witness_pack(
    slots_list: List[List[OperatorSlot]],
    meta: BatchedSlotMeta,
    cfg: OmegaConfig,
    dev: torch.device,
    dt: torch.dtype,
) -> Optional[Dict[str, Any]]:
    """Packs ALL active LIVE witnesses onto GPU ONCE (reused across all inner steps & blocks
    until PROMOTE or counterexample masking updates witnesses!)."""
    if (not cfg.use_elastic_gauge) or (not meta.any_live):
        return None
    B = meta.B
    wb, ws, o_list, ap_list, mp_list, aw_list, saug_tail_list, yref_list, jref_list, mask_list = (
        [], [], [], [], [], [], [], [], [], []
    )
    has_jac = False
    for b in range(B):
        for sid in meta.live_order[b]:
            sl = slots_list[b][sid]
            for w in sl.witnesses:
                mv = float(w['mask'])
                if mv <= 1e-6:
                    continue
                wb.append(b)
                ws.append(sid)
                o_list.append(w['o_vec'])
                ap_list.append([float(w['a_prev'])])
                mp_list.append(w['m_prev'])
                aw_list.append([float(w['a_w'])])
                saug_tail_list.append(w['s_aug_ref'][D_CORE + D_MEM + 1:])
                yref_list.append(w['y_ref'])
                if cfg.lam_gauge_jac > 0 and 'J_a_ref' in w:
                    jref_list.append(w['J_a_ref'])
                    has_jac = True
                else:
                    jref_list.append(None)
                mask_list.append(mv)
    if not wb:
        return None

    M = len(wb)
    wb_t = torch.tensor(wb, device=dev, dtype=torch.long)
    ws_t = torch.tensor(ws, device=dev, dtype=torch.long)
    o_t = torch.tensor(o_list, device=dev, dtype=dt)
    o_feat = encode_sensory_b(o_t, cfg)
    ap_t = torch.tensor(ap_list, device=dev, dtype=dt)
    mp_t = torch.stack([x.to(dev, dt) for x in mp_list], dim=0)
    aw_base = torch.tensor(aw_list, device=dev, dtype=dt)
    tail_t = torch.stack([x.to(dev, dt) for x in saug_tail_list], dim=0)
    yref_t = torch.stack([x.to(dev, dt) for x in yref_list], dim=0)
    mask_t = torch.tensor(mask_list, device=dev, dtype=dt)
    counts = torch.zeros(B, device=dev, dtype=dt).index_add(0, wb_t, torch.ones(M, device=dev, dtype=dt)).clamp_min(1.0)
    has_j_mask = torch.tensor([jr is not None for jr in jref_list], device=dev, dtype=torch.bool) if has_jac else None
    jref_t = (
        torch.stack([(jr.to(dev, dt) if jr is not None else torch.zeros(1, device=dev, dtype=dt)) for jr in jref_list], dim=0)
        if has_jac else None
    )
    return {
        'M': M, 'wb_t': wb_t, 'ws_t': ws_t,
        'wflat_t': wb_t * N_SLOTS_MAX + ws_t,
        'wb_cpu': wb, 'ws_cpu': ws,
        'o_feat': o_feat, 'ap_t': ap_t,
        'mp_t': mp_t, 'aw_base': aw_base, 'tail_t': tail_t, 'yref_t': yref_t,
        'mask_t': mask_t, 'counts': counts, 'has_jac': has_jac,
        'has_j_mask': has_j_mask, 'jref_t': jref_t,
    }


def get_cached_witness_pack(state: Dict[str, Any], meta: BatchedSlotMeta) -> Optional[Dict[str, Any]]:
    if state.get('_witness_dirty', True):
        state['_witness_pack'] = build_witness_pack(state['slots'], meta, state['cfg0'], state['device'], state['dtype'])
        state['_witness_dirty'] = False
    return state['_witness_pack']


def build_op_cache(theta: Dict[str, torch.Tensor], meta: BatchedSlotMeta, cfg: OmegaConfig) -> Optional[Dict[str, torch.Tensor]]:
    """Pre-fuses & pre-transposes operator bank weights ONCE per theta version (fully differentiable!).
    Eliminates ~20,000 redundant 2D aten::index + transpose + cat calls per block!"""
    if (not meta.any_live) and (not meta.any_hold):
        return None
    W_phi1 = theta[OP_BANK_PREFIX + 'phi1.weight']
    b_phi1 = theta[OP_BANK_PREFIX + 'phi1.bias']
    W_V = theta[OP_BANK_PREFIX + 'V.weight']
    b_V = theta[OP_BANK_PREFIX + 'V.bias']
    W_W = theta[OP_BANK_PREFIX + 'W.weight']
    b_W = theta[OP_BANK_PREFIX + 'W.bias']
    W_A = theta[OP_BANK_PREFIX + 'A.weight']
    b_A = theta[OP_BANK_PREFIX + 'A.bias']
    W_B = theta[OP_BANK_PREFIX + 'B.weight']
    b_B = theta[OP_BANK_PREFIX + 'B.bias']
    W_m1 = theta[OP_BANK_PREFIX + 'mlp1.weight']
    b_m1 = theta[OP_BANK_PREFIX + 'mlp1.bias']

    W_fused_T = torch.cat([
        W_phi1, W_V[..., :D_AUG], W_W[..., :D_AUG], W_A, W_m1[..., :D_AUG],
    ], dim=-2).transpose(-1, -2)  # [B, 6, D_AUG, 46]
    b_fused = torch.cat([
        b_phi1, W_V[..., D_AUG] + b_V, W_W[..., D_AUG] + b_W, b_A + b_B, b_m1,
    ], dim=-1)  # [B, 6, 46]

    cache: Dict[str, torch.Tensor] = {
        'W_fused_T': W_fused_T,
        'b_fused': b_fused,
        'W_B_T': W_B.transpose(-1, -2),
        'W_m1_a': W_m1[..., D_AUG].unsqueeze(-2),
        'phi2_W_T': theta[OP_BANK_PREFIX + 'phi2.weight'].transpose(-1, -2),
        'phi2_b': theta[OP_BANK_PREFIX + 'phi2.bias'],
        'U_W_T': theta[OP_BANK_PREFIX + 'U.weight'].transpose(-1, -2),
        'U_b': theta[OP_BANK_PREFIX + 'U.bias'],
        'mlp2_W_T': theta[OP_BANK_PREFIX + 'mlp2.weight'].transpose(-1, -2),
        'mlp2_b': theta[OP_BANK_PREFIX + 'mlp2.bias'],
        'pi_out_W_T': theta[OP_BANK_PREFIX + 'pi_out.weight'].transpose(-1, -2),
        'pi_out_b': theta[OP_BANK_PREFIX + 'pi_out.bias'],
        'm_in': torch.sigmoid(theta[OP_BANK_PREFIX + 'm_in_logit']) * meta.parent_mask,
        'gamma': torch.relu(theta[OP_BANK_PREFIX + 'gamma']),
    }
    if cfg.use_elastic_gauge and meta.any_live:
        cache['gauge_P_W_T'] = theta[OP_BANK_PREFIX + 'gauge_P.weight'].transpose(-1, -2)
        cache['gauge_P_b'] = theta[OP_BANK_PREFIX + 'gauge_P.bias']
    if cfg.use_subroutine_call and meta.has_any_parent:
        cache['shift1_W_T'] = theta[OP_BANK_PREFIX + 'shift1.weight'].transpose(-1, -2)
        cache['shift1_b'] = theta[OP_BANK_PREFIX + 'shift1.bias']
        cache['shift2_W_T'] = theta[OP_BANK_PREFIX + 'shift2.weight'].transpose(-1, -2)
        cache['shift2_b'] = theta[OP_BANK_PREFIX + 'shift2.bias']
        cache['beta_call'] = theta[OP_BANK_PREFIX + 'beta_call']
    return cache


def _sel_op_tensor(t_b6: torch.Tensor, flat_idx: torch.Tensor, uniform_slot: Optional[int]) -> torch.Tensor:
    if uniform_slot is not None:
        return t_b6[:, uniform_slot]  # ZERO-COPY strided view!
    return t_b6.flatten(0, 1).index_select(0, flat_idx)


def _get_cached_dag_edges(
    meta: BatchedSlotMeta,
    call_b_cpu: Sequence[int],
    call_s_cpu: Sequence[int],
    device: torch.device,
):
    key = (tuple(call_b_cpu), tuple(call_s_cpu))
    cached = meta._edge_cache.get(key)
    if cached is not None:
        return cached
    em_list, ep_list, eb_list, es_caller_list = [], [], [], []
    adj_cpu = meta.parent_adj_cpu
    for m_i, (bi, si) in enumerate(zip(call_b_cpu, call_s_cpu)):
        for pid in adj_cpu[bi][si]:
            em_list.append(m_i)
            ep_list.append(pid)
            eb_list.append(bi)
            es_caller_list.append(si)
    if not em_list:
        val = None
    else:
        em_t = torch.tensor(em_list, device=device, dtype=torch.long)
        ep_t = torch.tensor(ep_list, device=device, dtype=torch.long)
        eb_t = torch.tensor(eb_list, device=device, dtype=torch.long)
        eflat_t = torch.tensor([b * N_SLOTS_MAX + p for b, p in zip(eb_list, ep_list)], device=device, dtype=torch.long)
        ebeta_flat_t = torch.tensor([b * (N_SLOTS_MAX * N_SLOTS_MAX) + s * N_SLOTS_MAX + p for b, s, p in zip(eb_list, es_caller_list, ep_list)], device=device, dtype=torch.long)
        e_unif = _check_uniform_slot(eb_list, ep_list, meta.B)
        val = (em_t, ep_t, eb_t, eb_list, ep_list, eflat_t, ebeta_flat_t, e_unif)
    meta._edge_cache[key] = val
    return val


def run_operator_recursive_batched(
    theta: Dict[str, torch.Tensor],
    meta: BatchedSlotMeta,
    call_b: torch.Tensor,
    call_s: torch.Tensor,
    s_aug_in: torch.Tensor,
    a_norm_in: torch.Tensor,
    cfg: OmegaConfig,
    depth: int = 0,
    max_depth: int = 4,
    op_cache: Optional[Dict[str, torch.Tensor]] = None,
    flat_idx: Optional[torch.Tensor] = None,
    uniform_slot: Optional[int] = None,
    call_b_cpu: Optional[Sequence[int]] = None,
    call_s_cpu: Optional[Sequence[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched recursive operator execution with:
    - Pre-fused & pre-transposed op_cache (1x per theta version!)
    - Zero-copy uniform-slot view (`[:, s]`) or fast 1D `index_select` (zero 2D aten::index!)
    - Cached zero-sync static DAG edges (zero `.nonzero()` CUDA syncs!)."""
    squeeze_t = (s_aug_in.ndim == 2)
    if squeeze_t:
        s_aug_in = s_aug_in.unsqueeze(1)
        a_norm_in = a_norm_in.unsqueeze(1)
    M, T, _ = s_aug_in.shape

    if op_cache is None:
        op_cache = build_op_cache(theta, meta, cfg)
    if flat_idx is None and uniform_slot is None:
        flat_idx = call_b * N_SLOTS_MAX + call_s

    def _sel(t_b6: torch.Tensor) -> torch.Tensor:
        return _sel_op_tensor(t_b6, flat_idx, uniform_slot)

    def _op_lin_c(name: str, x: torch.Tensor) -> torch.Tensor:
        W_T = _sel(op_cache[name + '_W_T'])
        b = _sel(op_cache[name + '_b'])
        return torch.bmm(x, W_T) + b.unsqueeze(1)

    if cfg.use_elastic_gauge and meta.any_live:
        use_gauge = _sel(meta.is_live)
        z_part = s_aug_in[..., :D_CORE]
        z_g = _op_lin_c('gauge_P', z_part)
        z_part = torch.where(use_gauge.reshape(M, 1, 1), z_g, z_part)
        s_aug_adapted = torch.cat([z_part, s_aug_in[..., D_CORE:]], dim=-1)
    else:
        s_aug_adapted = s_aug_in

    m_in = _sel(op_cache['m_in']).unsqueeze(1)
    x_in = m_in * s_aug_adapted

    y_fused = torch.bmm(x_in, _sel(op_cache['W_fused_T'])) + _sel(op_cache['b_fused']).unsqueeze(1)
    phi1_out, v_out, w_out, a_pre, m1_pre = y_fused.split((12, R_BILIN, R_BILIN, R_OUT, 12), dim=-1)

    phi_k = _op_lin_c('phi2', torch.tanh(phi1_out))
    bilin = _op_lin_c('U', v_out * w_out)
    lin_part = a_pre + a_norm_in * _sel(op_cache['W_B_T'])
    gamma = _sel(op_cache['gamma']).unsqueeze(1)
    mlp_res = gamma * _op_lin_c('mlp2', torch.tanh(m1_pre + a_norm_in * _sel(op_cache['W_m1_a'])))
    dz_direct = _op_lin_c('pi_out', lin_part + bilin + mlp_res)

    dz_tot = dz_direct
    if cfg.use_subroutine_call and meta.has_any_parent and depth < max_depth:
        if call_b_cpu is not None and call_s_cpu is not None:
            edges = _get_cached_dag_edges(meta, call_b_cpu, call_s_cpu, s_aug_in.device)
            if edges is not None:
                edge_m, edge_p, edge_b, eb_cpu, ep_cpu, eflat, ebeta_flat, e_unif = edges
                xa = torch.cat([x_in, a_norm_in], dim=-1)
                shift = _op_lin_c('shift2', torch.tanh(_op_lin_c('shift1', xa)))
                s_shifted = s_aug_in + shift
                s_sub_in = s_shifted if (e_unif is not None and edge_m.shape[0] == M and uniform_slot is not None) else s_shifted.index_select(0, edge_m)
                a_sub_in = a_norm_in if (e_unif is not None and edge_m.shape[0] == M and uniform_slot is not None) else a_norm_in.index_select(0, edge_m)
                _, dz_sub, _ = run_operator_recursive_batched(
                    theta, meta, edge_b, edge_p,
                    s_sub_in, a_sub_in, cfg,
                    depth=depth + 1, max_depth=max_depth,
                    op_cache=op_cache, flat_idx=eflat, uniform_slot=e_unif,
                    call_b_cpu=eb_cpu, call_s_cpu=ep_cpu,
                )
                beta = op_cache['beta_call'].reshape(-1).index_select(0, ebeta_flat)
                dz_tot = dz_direct.index_add(0, edge_m, beta.reshape(-1, 1, 1) * dz_sub)
        else:
            adj = _sel(meta.parent_adj)
            edge_m, edge_p = adj.nonzero(as_tuple=True)
            if edge_m.numel() > 0:
                xa = torch.cat([x_in, a_norm_in], dim=-1)
                shift = _op_lin_c('shift2', torch.tanh(_op_lin_c('shift1', xa)))
                s_shifted = s_aug_in + shift
                eb = call_b.index_select(0, edge_m)
                _, dz_sub, _ = run_operator_recursive_batched(
                    theta, meta, eb, edge_p,
                    s_shifted.index_select(0, edge_m), a_norm_in.index_select(0, edge_m),
                    cfg, depth=depth + 1, max_depth=max_depth, op_cache=op_cache,
                )
                beta = op_cache['beta_call'][eb, call_s.index_select(0, edge_m), edge_p]
                dz_tot = dz_direct.index_add(0, edge_m, beta.reshape(-1, 1, 1) * dz_sub)

    if meta.has_any_domain:
        has_dom = _sel(meta.has_domain)
        pmask = _sel(meta.parent_mask).unsqueeze(1)
        mu_sel = _sel(meta.mu).unsqueeze(1)
        inv_sel = _sel(meta.inv_var).unsqueeze(1)
        denom = _sel(meta.parent_mask_denom).unsqueeze(1)
        diff = (s_aug_in - mu_sel) * pmask
        mahal = (diff.square() * inv_sel).sum(dim=-1) / denom
        nu_dom = torch.where(has_dom.unsqueeze(1), torch.exp(-0.5 * mahal.clamp_max(20.0)), s_aug_in.new_ones((M, T)))
    else:
        nu_dom = s_aug_in.new_ones((M, T))

    nu_k = (nu_dom * _sel(meta.p_ctx).unsqueeze(1)) if cfg.use_dfev_context else nu_dom
    if squeeze_t:
        return phi_k.squeeze(1), dz_tot.squeeze(1), nu_k.squeeze(1)
    return phi_k, dz_tot, nu_k


# =============================================================================
# SENSORY, EPISODIC READ, HOISTED REPLAY POSTERIOR, TRIMMED TRANSITION & LOSS
# =============================================================================
def encode_sensory_b(o_vec: torch.Tensor, cfg: OmegaConfig) -> torch.Tensor:
    if not cfg.use_multiscale_input:
        return o_vec
    parts = [o_vec]
    for m in range(cfg.n_fourier):
        freq = (2.0 ** m) * math.pi
        parts.append(torch.sin(freq * o_vec))
        parts.append(torch.cos(freq * o_vec))
    return torch.cat(parts, dim=-1)


def episodic_read_batched(
    p: Dict[str, torch.Tensor],
    q: torch.Tensor,
    slots_m: torch.Tensor,
    slots_mask: torch.Tensor,
    has_mem: torch.Tensor,
    mem_enabled_b: torch.Tensor,
    prefix: str = '',
    pre_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    squeeze_n = (q.ndim == 2)
    if squeeze_n:
        q = q.unsqueeze(1)
    B, N, _ = q.shape
    M_max = slots_m.shape[1]
    eff_has = has_mem & mem_enabled_b
    if M_max == 0 or (not bool(eff_has.any())):
        r = q.new_zeros((B, N, D_CORE))
        w = q.new_zeros((B, N, M_max))
        return (r.squeeze(1), w.squeeze(1)) if squeeze_n else (r, w)

    if pre_kv is not None:
        K_T, V = pre_kv
    else:
        K_T = blin(p, prefix + 'k_ep', slots_m).transpose(1, 2)
        V = blin(p, prefix + 'v_ep', slots_m)

    scores = torch.bmm(q, K_T) * (1.0 / math.sqrt(D_CORE))
    safe_mask = slots_mask.clone()
    safe_mask[~eff_has, 0] = True
    scores_masked = scores.masked_fill(~safe_mask.unsqueeze(1), -1e9)
    w = torch.softmax(scores_masked, dim=-1) * eff_has.to(dtype=q.dtype).reshape(B, 1, 1)
    r = torch.bmm(w, V)
    return (r.squeeze(1), w.squeeze(1)) if squeeze_n else (r, w)


def replay_posterior_batched(
    theta: Dict[str, torch.Tensor],
    obs_t: torch.Tensor,
    acts_t: torch.Tensor,
    a_prev0: torch.Tensor,
    m0: torch.Tensor,
    slots_m: torch.Tensor,
    slots_mask: torch.Tensor,
    has_mem: torch.Tensor,
    mem_enabled_b: torch.Tensor,
    cfg: OmegaConfig,
    terminal: bool = True,
    return_kv: bool = False,
):
    """Hoisted batched posterior replay:
    Hoists e0/e1, q_ep(e,a)+b, mem.ih(e,a)+b, K/V projections, and z0/z1 ALL outside the T-step loop!
    Optionally returns (K_T, V) for zero-cost reuse in valid_domain_masked_gauge_loss_batched."""
    B = obs_t.shape[0]
    n = acts_t.shape[1]
    n_replay = n + int(terminal)

    o_seq = obs_t[:, :n_replay, :]
    a_seq = torch.cat([a_prev0.unsqueeze(1), acts_t[:, :n_replay - 1, :]], dim=1)

    e_all = blin(theta, 'e1', torch.tanh(blin(theta, 'e0', encode_sensory_b(o_seq, cfg))))  # [B, T, D_CORE]
    ea_all = torch.cat([e_all, a_seq], dim=-1)  # [B, T, D_CORE + 1]

    # Hoist mem.weight_ih on [e, a] + bias_ih OUTSIDE the T-step loop!
    W_ih = theta['mem.weight_ih']  # [B, 3*D_MEM, D_CORE + 1 + D_CORE]
    ih_ea_all = torch.bmm(ea_all, W_ih[:, :, :D_CORE + 1].transpose(1, 2)) + theta['mem.bias_ih'].unsqueeze(1)
    mem_W_hh_T = theta['mem.weight_hh'].transpose(1, 2)
    mem_b_hh = theta['mem.bias_hh']

    eff_has = has_mem & mem_enabled_b
    use_mem = (slots_m.shape[1] > 0) and bool(eff_has.any())
    kv_out = None

    if use_mem:
        K_T = blin(theta, 'k_ep', slots_m).transpose(1, 2)  # [B, D_CORE, M_max]
        V = blin(theta, 'v_ep', slots_m)                    # [B, M_max, D_CORE]
        kv_out = (K_T, V)
        safe_mask = slots_mask.clone()
        safe_mask[~eff_has, 0] = True
        safe_mask_unsq = ~safe_mask
        eff_f = eff_has.to(dtype=e_all.dtype).unsqueeze(-1)
        inv_sqrt_d = 1.0 / math.sqrt(D_CORE)

        # Hoist q_ep on [e, a] + bias_q OUTSIDE the T-step loop!
        W_q = theta['q_ep.weight']  # [B, D_CORE, D_CORE + D_MEM + 1]
        W_q_ea = torch.cat([W_q[:, :, :D_CORE], W_q[:, :, D_CORE + D_MEM:]], dim=-1)
        q_ea_all = torch.bmm(ea_all, W_q_ea.transpose(1, 2)) + theta['q_ep.bias'].unsqueeze(1)
        W_q_m_T = W_q[:, :, D_CORE:D_CORE + D_MEM].transpose(1, 2)
        W_ih_r_T = W_ih[:, :, D_CORE + 1:].transpose(1, 2)

        m = m0
        ms, rs = [], []
        for t in range(n_replay):
            q_t = q_ea_all[:, t, :] + torch.bmm(m.unsqueeze(1), W_q_m_T).squeeze(1)
            scores = torch.bmm(q_t.unsqueeze(1), K_T).squeeze(1) * inv_sqrt_d
            w_t = torch.softmax(scores.masked_fill(safe_mask_unsq, -1e9), dim=-1) * eff_f
            r_t = torch.bmm(w_t.unsqueeze(1), V).squeeze(1)
            ih_t = ih_ea_all[:, t, :] + torch.bmm(r_t.unsqueeze(1), W_ih_r_T).squeeze(1)
            m = bgru_step_pre_ih(mem_W_hh_T, mem_b_hh, ih_t, m)
            ms.append(m)
            rs.append(r_t)
        m_all = torch.stack(ms, dim=1)
        r_all = torch.stack(rs, dim=1)
    else:
        m = m0
        ms = []
        for t in range(n_replay):
            m = bgru_step_pre_ih(mem_W_hh_T, mem_b_hh, ih_ea_all[:, t, :], m)
            ms.append(m)
        m_all = torch.stack(ms, dim=1)
        r_all = e_all.new_zeros((B, n_replay, D_CORE))

    z_all = blin(theta, 'z1', torch.tanh(blin(theta, 'z0', torch.cat([e_all, m_all, r_all], dim=-1))))
    if return_kv:
        return z_all, m_all, r_all, kv_out
    return z_all, m_all, r_all


def transition_unified_batched(
    theta: Dict[str, torch.Tensor],
    z_core: torch.Tensor,
    m: torch.Tensor,
    r: torch.Tensor,
    a_norm: torch.Tensor,
    meta: BatchedSlotMeta,
    g_hold: torch.Tensor,
    cfg: OmegaConfig,
    compute_hold: bool = True,
    compute_disagreement: bool = False,
    return_slot_outputs: bool = True,
    return_s_aug: bool = True,
    op_cache: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Batched Gated-Residual Additive Transition with trimmed unused outputs & zero-copy uniform-slot fast path."""
    squeeze_t = (z_core.ndim == 2)
    if squeeze_t:
        z_core = z_core.unsqueeze(1)
        m = m.unsqueeze(1)
        r = r.unsqueeze(1)
        a_norm = a_norm.unsqueeze(1)
    B, T, _ = z_core.shape

    dz_base, m_raw = blin(theta, 'f1', torch.tanh(blin(theta, 'f0', torch.cat([z_core, m, r, a_norm], dim=-1)))).chunk(2, -1)
    m_next = torch.tanh(m_raw)

    do_hold = compute_hold and meta.any_hold
    if (not meta.any_live) and (not do_hold):
        z_next = z_core + dz_base
        s_aug_full = (
            torch.cat([z_core, m, a_norm, z_core.new_zeros((B, T, N_SLOTS_MAX * 2))], dim=-1)
            if return_s_aug else None
        )
        out: Dict[str, Any] = {
            'z_next': z_next, 'm_next': m_next, 'dz_base': dz_base,
            'z_next_known': z_next, 's_aug': s_aug_full,
            'live_outs': None, 'live_phis': None, 'live_nus': None,
            'hold_outs': None, 'hold_phis': None, 'hold_nus': None,
            'disagreement': z_core.new_zeros((B, T)) if compute_disagreement else None,
            'nu_max': z_core.new_ones((B, T)) if compute_disagreement else None,
        }
        if squeeze_t:
            for k in ('z_next', 'm_next', 'dz_base', 'z_next_known', 's_aug', 'disagreement', 'nu_max'):
                if out[k] is not None:
                    out[k] = out[k].squeeze(1)
        return out

    if op_cache is None:
        op_cache = build_op_cache(theta, meta, cfg)

    phi_live = z_core.new_zeros((B, T, N_SLOTS_MAX))
    delta_sum_live = z_core.new_zeros((B, T, N_SLOTS_MAX))
    dz_live_total = torch.zeros_like(z_core)

    need_live_bank = return_slot_outputs or compute_disagreement
    live_collected = [] if need_live_bank else None

    for rk in range(meta.max_n_live):
        cb = meta.live_rank_b[rk]
        cs = meta.live_rank_s[rk]
        unif_s = meta.live_rank_uniform_slot[rk]
        if unif_s is not None:
            s_aug_rk = torch.cat([z_core, m, a_norm, phi_live, delta_sum_live], dim=-1)
            a_rk = a_norm
        else:
            s_aug_rk = torch.cat([z_core.index_select(0, cb), m.index_select(0, cb), a_norm.index_select(0, cb), phi_live.index_select(0, cb), delta_sum_live.index_select(0, cb)], dim=-1)
            a_rk = a_norm.index_select(0, cb)

        phi_k, dz_k, nu_k = run_operator_recursive_batched(
            theta, meta, cb, cs, s_aug_rk, a_rk, cfg,
            op_cache=op_cache, flat_idx=meta.live_rank_flat[rk], uniform_slot=unif_s,
            call_b_cpu=meta.live_rank_b_cpu[rk], call_s_cpu=meta.live_rank_s_cpu[rk],
        )

        if need_live_bank:
            live_collected.append((cb, cs, unif_s, dz_k, phi_k, nu_k))

        if (rk + 1 < meta.max_n_live) or do_hold or return_s_aug:
            phi_live_n = phi_live.clone()
            dsum_n = delta_sum_live.clone()
            if unif_s is not None:
                phi_live_n[:, :, unif_s] = phi_k.squeeze(-1)
                dsum_n[:, :, unif_s] = dz_k.mean(dim=-1)
            else:
                phi_live_n[cb, :, cs] = phi_k.squeeze(-1)
                dsum_n[cb, :, cs] = dz_k.mean(dim=-1)
            phi_live = phi_live_n
            delta_sum_live = dsum_n

        if unif_s is not None:
            ls_sel = meta.live_scale[:, unif_s].reshape(B, 1, 1)
            dz_live_total = dz_live_total + (ls_sel * nu_k.unsqueeze(-1)) * dz_k
        else:
            ls_sel = meta.live_scale[cb, cs].reshape(-1, 1, 1)
            dz_live_total = dz_live_total.index_add(0, cb, (ls_sel * nu_k.unsqueeze(-1)) * dz_k)

    live_outs = live_phis = live_nus = None
    if need_live_bank and meta.any_live:
        live_outs = z_core.new_zeros((B, N_SLOTS_MAX, T, D_CORE))
        live_phis = z_core.new_zeros((B, N_SLOTS_MAX, T, D_PHI))
        live_nus = z_core.new_zeros((B, N_SLOTS_MAX, T))
        for cb, cs, unif_s, dz_k, phi_k, nu_k in live_collected:
            if unif_s is not None:
                live_outs[:, unif_s] = dz_k
                live_phis[:, unif_s] = phi_k
                live_nus[:, unif_s] = nu_k
            else:
                live_outs[cb, cs] = dz_k
                live_phis[cb, cs] = phi_k
                live_nus[cb, cs] = nu_k

    disagreement = nu_max = None
    if compute_disagreement:
        if meta.any_live:
            n_live_b = meta.is_live.sum(dim=1)
            live_m = meta.is_live.unsqueeze(-1).to(dtype=z_core.dtype)
            nu_masked = live_nus * live_m
            w_dis = nu_masked / (nu_masked.sum(dim=1, keepdim=True) + 1e-6)
            mean_out = (w_dis.unsqueeze(-1) * live_outs).sum(dim=1, keepdim=True)
            dis_raw = (w_dis * (live_outs - mean_out).square().mean(dim=-1)).sum(dim=1)
            disagreement = torch.where((n_live_b >= 2).unsqueeze(-1), dis_raw, z_core.new_zeros((B, T)))
            nu_for_max = live_nus.masked_fill(~meta.is_live.unsqueeze(-1), -1e9)
            nu_max = torch.where((n_live_b >= 1).unsqueeze(-1), nu_for_max.max(dim=1).values, z_core.new_ones((B, T)))
        else:
            disagreement = z_core.new_zeros((B, T))
            nu_max = z_core.new_ones((B, T))

    z_next_known = z_core + dz_base + dz_live_total
    s_aug_full = torch.cat([z_core, m, a_norm, phi_live, delta_sum_live], dim=-1) if (do_hold or return_s_aug) else None

    hold_outs = hold_phis = hold_nus = None
    z_next = z_next_known
    if do_hold:
        hb = meta.hold_flat_b
        hs = meta.hold_flat_s
        h_unif = meta.hold_uniform_slot
        if h_unif is not None:
            phi_c, dz_c, nu_c = run_operator_recursive_batched(
                theta, meta, hb, hs, s_aug_full, a_norm, cfg,
                op_cache=op_cache, flat_idx=meta.hold_flat_idx, uniform_slot=h_unif,
                call_b_cpu=meta.hold_flat_b_cpu, call_s_cpu=meta.hold_flat_s_cpu,
            )
            if return_slot_outputs:
                hold_outs = z_core.new_zeros((B, N_SLOTS_MAX, T, D_CORE))
                hold_outs[:, h_unif] = dz_c
                hold_phis = z_core.new_zeros((B, N_SLOTS_MAX, T, D_PHI))
                hold_phis[:, h_unif] = phi_c
                hold_nus = z_core.new_zeros((B, N_SLOTS_MAX, T))
                hold_nus[:, h_unif] = nu_c
            g_sel = g_hold[:, h_unif].reshape(B, 1, 1)
            z_next = z_next_known + (g_sel * nu_c.unsqueeze(-1)) * dz_c
        else:
            phi_c, dz_c, nu_c = run_operator_recursive_batched(
                theta, meta, hb, hs, s_aug_full.index_select(0, hb), a_norm.index_select(0, hb), cfg,
                op_cache=op_cache, flat_idx=meta.hold_flat_idx, uniform_slot=None,
                call_b_cpu=meta.hold_flat_b_cpu, call_s_cpu=meta.hold_flat_s_cpu,
            )
            if return_slot_outputs:
                hold_outs = z_core.new_zeros((B, N_SLOTS_MAX, T, D_CORE))
                hold_outs[hb, hs] = dz_c
                hold_phis = z_core.new_zeros((B, N_SLOTS_MAX, T, D_PHI))
                hold_phis[hb, hs] = phi_c
                hold_nus = z_core.new_zeros((B, N_SLOTS_MAX, T))
                hold_nus[hb, hs] = nu_c
            g_sel = g_hold[hb, hs].reshape(-1, 1, 1)
            z_next = z_next_known.index_add(0, hb, (g_sel * nu_c.unsqueeze(-1)) * dz_c)

    out = {
        'z_next': z_next, 'm_next': m_next, 'dz_base': dz_base,
        'z_next_known': z_next_known, 's_aug': s_aug_full,
        'live_outs': live_outs, 'live_phis': live_phis, 'live_nus': live_nus,
        'hold_outs': hold_outs, 'hold_phis': hold_phis, 'hold_nus': hold_nus,
        'disagreement': disagreement, 'nu_max': nu_max,
    }
    if squeeze_t:
        for k in ('z_next', 'm_next', 'dz_base', 'z_next_known', 's_aug', 'disagreement', 'nu_max'):
            if out[k] is not None:
                out[k] = out[k].squeeze(1)
        for k in ('live_outs', 'live_phis', 'live_nus', 'hold_outs', 'hold_phis', 'hold_nus'):
            if out[k] is not None:
                out[k] = out[k].squeeze(2)
    return out


def predict_obs_batched(theta: Dict[str, torch.Tensor], z: torch.Tensor, cfg: OmegaConfig) -> Dict[str, torch.Tensor]:
    if cfg.is_discrete:
        return {'logp': F.log_softmax(blin(theta, 'obs_cat', z), dim=-1)}
    mu = blin(theta, 'obs_mu', z)
    logstd = blin(theta, 'obs_logstd', z).clamp(-1.5, 1.5)
    return {'mu': mu, 'logstd': logstd}


def obs_nll_per_elem_batched(pred: Dict[str, torch.Tensor], y_vec: torch.Tensor, y_int: torch.Tensor, cfg: OmegaConfig) -> torch.Tensor:
    if cfg.is_discrete:
        return -pred['logp'].gather(-1, (y_int + 31).unsqueeze(-1)).squeeze(-1)
    mu, logstd = pred['mu'], pred['logstd']
    var = torch.exp(2.0 * logstd)
    return (0.5 * ((y_vec - mu).square() / var + 2.0 * logstd + math.log(2.0 * math.pi))).mean(dim=-1)


def obs_nll_batched(pred: Dict[str, torch.Tensor], y_vec: torch.Tensor, y_int: torch.Tensor, cfg: OmegaConfig) -> torch.Tensor:
    return obs_nll_per_elem_batched(pred, y_vec, y_int, cfg).mean(dim=-1)


def mix_sigreg_loss_batched(z: torch.Tensor, n_proj: int = 16, seed_offset: int = 0) -> torch.Tensor:
    B, N, D = z.shape
    if N < 4:
        return z.new_zeros(B)
    dirs, target_scale, t_grid, target = _get_sigreg_buffers(z.device, z.dtype, D, n_proj, seed_offset)
    proj = (z / target_scale) @ dirs
    tp = proj.unsqueeze(-1) * t_grid
    ecf_cos = torch.cos(tp).mean(dim=1)
    ecf_sin = torch.sin(tp).mean(dim=1)
    return (target * ((ecf_cos - target).square() + ecf_sin.square())).mean(dim=(1, 2))


# =============================================================================
# FUSED BIDIRECTIONAL TRAJECTORY CONTEXT, PER-ELEMENT P17 META-SCRATCHPAD & CACHED GAUGE WITNESS
# =============================================================================
def trajectory_context_batched(eta: Dict[str, torch.Tensor], x_A: torch.Tensor, cfg: OmegaConfig) -> torch.Tensor:
    """Fused 2*B bidirectional GRU loop (cuts loop steps & kernel launches in HALF!)."""
    B, T, _ = x_A.shape
    d_traj = cfg.d_traj
    ih_f = blin_raw(x_A, eta['traj_fwd.weight_ih'], eta['traj_fwd.bias_ih'])
    if not cfg.use_bwd:
        W_hh_f_T = eta['traj_fwd.weight_hh'].transpose(1, 2)
        b_hh_f = eta['traj_fwd.bias_hh']
        h_f = x_A.new_zeros((B, d_traj))
        fwd = []
        for t in range(T):
            h_f = bgru_step_pre_ih(W_hh_f_T, b_hh_f, ih_f[:, t, :], h_f)
            fwd.append(h_f)
        return torch.stack(fwd, dim=1)

    ih_b_rev = blin_raw(x_A, eta['traj_bwd.weight_ih'], eta['traj_bwd.bias_ih']).flip(1)
    ih_both = torch.cat([ih_f, ih_b_rev], dim=0)  # [2B, T, 3*d_traj]
    W_hh_both_T = torch.cat([eta['traj_fwd.weight_hh'], eta['traj_bwd.weight_hh']], dim=0).transpose(1, 2)
    b_hh_both = torch.cat([eta['traj_fwd.bias_hh'], eta['traj_bwd.bias_hh']], dim=0)
    h_both = x_A.new_zeros((2 * B, d_traj))
    hs = []
    for t in range(T):
        h_both = bgru_step_pre_ih(W_hh_both_T, b_hh_both, ih_both[:, t, :], h_both)
        hs.append(h_both)
    H_both = torch.stack(hs, dim=1)  # [2B, T, d_traj]
    return torch.cat([H_both[:B], H_both[B:].flip(1)], dim=-1)


def _resolve_basis_modes(override_basis_mode: Union[str, Sequence[str]], B: int) -> List[str]:
    if isinstance(override_basis_mode, str):
        return [override_basis_mode] * B
    modes = list(override_basis_mode)
    assert len(modes) == B
    return modes


def meta_scratchpad_targets_and_gates_batched(
    eta: Dict[str, torch.Tensor],
    ref: Dict[str, Any],
    h_A: torch.Tensor,
    u_i: torch.Tensor,
    c_prev: torch.Tensor,
    slots_m: torch.Tensor,
    slots_mask: torch.Tensor,
    has_mem: torch.Tensor,
    mem_enabled_b: torch.Tensor,
    theta_ref_det: Dict[str, torch.Tensor],
    meta: BatchedSlotMeta,
    step_i: int,
    cfg: OmegaConfig,
    override_meta_slots: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    override_basis_mode: Union[str, Sequence[str]] = 'normal',
    meta_mem_blocked_b: Optional[torch.Tensor] = None,
    op_cache_ref: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B = u_i.shape[0]
    dev, dt = u_i.device, u_i.dtype
    step_frac = c_prev.new_full((B, 1), step_i / max(cfg.K_inner - 1, 1))
    u_next = bgru_cell(eta, 'life', torch.cat([c_prev, step_frac], dim=-1), u_i)

    ti = ref['t']
    si = ref['s']
    N_pairs = int(ti.numel())
    hs = h_A[:, si, :]
    us = u_next.unsqueeze(1).expand(B, N_pairs, -1)
    z_pred = ref['pred']
    z_end = ref['z'][:, si, :]
    m_start = ref['m'][:, ti, :]
    k_oh = ref['k_oh'].unsqueeze(0).expand(B, -1, -1)

    if override_meta_slots is not None:
        m_src, m_msk, m_has = override_meta_slots
    else:
        m_src, m_msk, m_has = slots_m, slots_mask, has_mem
    eff_mem_en = mem_enabled_b & (~meta_mem_blocked_b) if meta_mem_blocked_b is not None else mem_enabled_b

    q_ep = blin(eta, 'q_ep', torch.cat([hs, us, z_pred, m_start, k_oh], dim=-1))
    r_ep, _ = episodic_read_batched(eta, q_ep, m_src, m_msk, m_has, eff_mem_en)

    modes_b = _resolve_basis_modes(override_basis_mode, B)
    all_blocked = all(m == 'blocked' for m in modes_b)
    use_basis_any = cfg.use_meta_basis and meta.any_live and (not all_blocked)

    if use_basis_any:
        L_max = meta.max_n_live
        op_raw = hs.new_zeros((B, L_max, N_pairs, D_CORE * 3 + 1 + D_PHI))
        live_valid = torch.zeros((B, L_max), device=dev, dtype=torch.bool)
        z_t_p = ref['z'][:, ti, :]
        z_diff_pred = z_end - z_pred

        lb = meta.live_flat_b
        ls = meta.live_flat_s
        lrk = meta.live_flat_rank
        op_out = ref['live_outs'][lb, ls][:, ti, :]
        op_res = z_end[lb] - (z_t_p[lb] + op_out)
        lie_proj = op_out * z_diff_pred[lb]
        nu_v = ref['live_nus'][lb, ls][:, ti].unsqueeze(-1)
        phi_v = ref['live_phis'][lb, ls][:, ti, :]
        raw_tok = torch.cat([op_out, op_res, lie_proj, nu_v, phi_v], dim=-1)

        any_sham = any(m == 'sham' for m in modes_b)
        if any_sham:
            sham_b = torch.tensor([m == 'sham' for m in modes_b], device=dev, dtype=torch.bool)
            sham_rows = sham_b[lb]
            if bool(sham_rows.any()):
                sign_vec = torch.ones(raw_tok.shape[-1], device=dev, dtype=dt)
                sign_vec[::2] = -1.0
                row_sign = torch.where(sham_rows.unsqueeze(-1), sign_vec.unsqueeze(0), torch.ones_like(sign_vec).unsqueeze(0))
                raw_tok = raw_tok * row_sign.unsqueeze(1)

        op_raw[lb, lrk] = raw_tok
        live_valid[lb, lrk] = True

        not_blocked_b = torch.tensor([m != 'blocked' for m in modes_b], device=dev, dtype=torch.bool)
        has_live_b = live_valid.any(dim=1) & not_blocked_b

        op_tokens = torch.tanh(blin(eta, 'op_proj', op_raw))
        K_op = blin(eta, 'op_k', op_tokens).transpose(1, 2)  # [B, N_pairs, L_max, D_OP_TOK]
        V_op = blin(eta, 'op_v', op_tokens).transpose(1, 2)

        safe_lv = live_valid.clone()
        safe_lv[~has_live_b, 0] = True
        inv_lv = ~safe_lv.unsqueeze(1)
        hl_f = has_live_b.to(dtype=dt).reshape(B, 1, 1)

        if isinstance(override_basis_mode, str) and override_basis_mode in ('force_order_ab', 'force_order_ba') and L_max >= 2:
            first_idx = 0 if override_basis_mode == 'force_order_ab' else 1
            second_idx = 1 if override_basis_mode == 'force_order_ab' else 0
            a1 = hs.new_zeros((B, N_pairs, L_max))
            a1[:, :, first_idx] = 1.0
            v1 = torch.einsum('bnk,bnkd->bnd', a1, V_op) * hl_f
            xi_1 = torch.cat([v1, v1], dim=-1)
            z_mid = z_pred + blin(eta, 'op_mid', xi_1)
            s_aug_mid = torch.cat([z_mid, ref['s_aug'][:, ti, D_CORE:]], dim=-1)
            a_pair = ref['a_first'][:, ti, :]
            b2 = [b for b in range(B) if len(meta.live_order[b]) >= 2]
            xi_2 = hs.new_zeros((B, N_pairs, D_CORE))
            if b2:
                b2_t = torch.tensor(b2, device=dev, dtype=torch.long)
                s2_t = torch.tensor([meta.live_order[b][second_idx] for b in b2], device=dev, dtype=torch.long)
                _, dz2, _ = run_operator_recursive_batched(theta_ref_det, meta, b2_t, s2_t, s_aug_mid[b2_t], a_pair[b2_t], cfg)
                xi_2 = xi_2.index_add(0, b2_t, dz2)
        else:
            q1_h1 = blin(eta, 'op_q1_h1', hs)
            q1_h2 = blin(eta, 'op_q1_h2', hs)
            inv_s1 = 1.0 / (math.sqrt(D_OP_TOK) * 0.5)
            sc1 = (torch.einsum('bnd,bnkd->bnk', q1_h1, K_op) * inv_s1).masked_fill(inv_lv, -1e9)
            sc2 = (torch.einsum('bnd,bnkd->bnk', q1_h2, K_op) * inv_s1).masked_fill(inv_lv, -1e9)
            a1_h1 = torch.softmax(sc1, dim=-1) * hl_f
            a1_h2 = torch.softmax(sc2, dim=-1) * hl_f
            xi_1 = torch.cat([
                torch.einsum('bnk,bnkd->bnd', a1_h1, V_op),
                torch.einsum('bnk,bnkd->bnd', a1_h2, V_op),
            ], dim=-1)

            if cfg.use_step2_scratchpad:
                z_mid = z_pred + blin(eta, 'op_mid', xi_1)
                s_aug_mid = torch.cat([z_mid, ref['s_aug'][:, ti, D_CORE:]], dim=-1)
                a_pair = ref['a_first'][:, ti, :]
                _, dz2_flat, _ = run_operator_recursive_batched(
                    theta_ref_det, meta, lb, ls, s_aug_mid.index_select(0, lb), a_pair.index_select(0, lb), cfg,
                    op_cache=op_cache_ref, flat_idx=meta.live_flat_idx, uniform_slot=None,
                    call_b_cpu=meta.live_flat_b_cpu, call_s_cpu=meta.live_flat_s_cpu,
                )
                if any_sham and bool(sham_rows.any()):
                    sign_d = torch.ones(dz2_flat.shape[-1], device=dev, dtype=dt)
                    sign_d[::2] = -1.0
                    rs2 = torch.where(sham_rows.unsqueeze(-1), sign_d.unsqueeze(0), torch.ones_like(sign_d).unsqueeze(0))
                    dz2_flat = dz2_flat * rs2.unsqueeze(1)
                step2_stack = hs.new_zeros((B, L_max, N_pairs, D_CORE))
                step2_stack[lb, lrk] = dz2_flat
                step2_stack = step2_stack.transpose(1, 2)
                q2 = blin(eta, 'op_q2', torch.cat([hs, xi_1], dim=-1))
                sc_q2 = (torch.einsum('bnd,bnkd->bnk', q2, K_op) * (1.0 / math.sqrt(D_OP_TOK))).masked_fill(inv_lv, -1e9)
                a2 = torch.softmax(sc_q2, dim=-1) * hl_f
                xi_2 = torch.einsum('bnk,bnkd->bnd', a2, step2_stack)
            else:
                xi_2 = hs.new_zeros((B, N_pairs, D_CORE))
    else:
        xi_1 = hs.new_zeros((B, N_pairs, 2 * D_OP_TOK))
        xi_2 = hs.new_zeros((B, N_pairs, D_CORE))

    u_tilde = torch.tanh(blin(eta, 'g_meta', torch.cat([
        hs, us, z_pred, z_end, m_start, r_ep, xi_1, xi_2, k_oh,
    ], dim=-1)))
    alpha_anc = torch.sigmoid(eta['beta_anc']).unsqueeze(1)
    delta_free = blin(eta, 'W_free', u_tilde)
    z_tilde = alpha_anc * z_end.detach() + delta_free + xi_2

    g_hold = hs.new_zeros((B, N_SLOTS_MAX))
    if meta.any_hold:
        u_pool = u_tilde.mean(dim=1)
        hb = meta.hold_flat_b
        hs_s = meta.hold_flat_s
        h_stat = ref['hold_stats'][hb, hs_s]
        g_in = torch.cat([u_pool[hb], h_stat], dim=-1)
        W_gh = eta['gate_head.weight'][hb]
        b_gh = eta['gate_head.bias'][hb]
        logit_c = torch.bmm(g_in.unsqueeze(1), W_gh.transpose(1, 2)).squeeze(1) + b_gh + eta['gate_bias_0'][hb]
        g_vals = torch.sigmoid(logit_c).squeeze(-1)
        g_hold = g_hold.clone()
        g_hold[hb, hs_s] = g_vals

    return z_tilde, g_hold, u_next


def valid_domain_masked_gauge_loss_batched(
    theta: Dict[str, torch.Tensor],
    slots_list: List[List[OperatorSlot]],
    meta: BatchedSlotMeta,
    slots_m: torch.Tensor,
    slots_mask: torch.Tensor,
    has_mem: torch.Tensor,
    mem_enabled_b: torch.Tensor,
    cfg: OmegaConfig,
    witness_pack: Optional[Dict[str, Any]] = None,
    pre_kv_all: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    op_cache: Optional[Dict[str, torch.Tensor]] = None,
) -> torch.Tensor:
    """Zero-H2D cached witness gauge loss reusing K/V memory projections from forward_pairs_batched!"""
    sample = next(iter(theta.values()))
    dev, dt = sample.device, sample.dtype
    B = meta.B
    if (not cfg.use_elastic_gauge) or (not meta.any_live):
        return torch.zeros(B, device=dev, dtype=dt)

    wp = witness_pack if witness_pack is not None else build_witness_pack(slots_list, meta, cfg, dev, dt)
    if wp is None:
        return torch.zeros(B, device=dev, dtype=dt)

    M = wp['M']
    wb_t = wp['wb_t']
    ws_t = wp['ws_t']
    o_feat = wp['o_feat']
    ap_t = wp['ap_t']
    mp_t = wp['mp_t']
    aw_t = wp['aw_base'].detach().clone().requires_grad_(True)
    tail_t = wp['tail_t']
    yref_t = wp['yref_t']
    mask_t = wp['mask_t']

    def _idx_lin(name: str, x: torch.Tensor) -> torch.Tensor:
        W = theta[name + '.weight'][wb_t]
        b = theta[name + '.bias'][wb_t]
        return torch.bmm(x.unsqueeze(1), W.transpose(1, 2)).squeeze(1) + b

    e = _idx_lin('e1', torch.tanh(_idx_lin('e0', o_feat)))
    q = _idx_lin('q_ep', torch.cat([e, mp_t, ap_t], dim=-1))
    eff_has_all = has_mem & mem_enabled_b
    eff_has = eff_has_all[wb_t]
    if slots_m.shape[1] > 0 and bool(eff_has.any()):
        # Reuse K_T [B, D, M_max] and V [B, M_max, D] computed ONCE for B instead of M times!
        if pre_kv_all is not None:
            K_T_all, V_all = pre_kv_all
        else:
            K_T_all = blin(theta, 'k_ep', slots_m).transpose(1, 2)
            V_all = blin(theta, 'v_ep', slots_m)
        K_T_w = K_T_all[wb_t]
        V_w = V_all[wb_t]
        mk_w = slots_mask[wb_t].clone()
        mk_w[~eff_has, 0] = True
        sc = (torch.bmm(q.unsqueeze(1), K_T_w).squeeze(1) * (1.0 / math.sqrt(D_CORE))).masked_fill(~mk_w, -1e9)
        wt = torch.softmax(sc, dim=-1) * eff_has.to(dtype=dt).unsqueeze(-1)
        r_w = torch.bmm(wt.unsqueeze(1), V_w).squeeze(1)
    else:
        r_w = e.new_zeros((M, D_CORE))

    ih = torch.bmm(torch.cat([e, ap_t, r_w], dim=-1).unsqueeze(1), theta['mem.weight_ih'][wb_t].transpose(1, 2)).squeeze(1) + theta['mem.bias_ih'][wb_t]
    hh = torch.bmm(mp_t.unsqueeze(1), theta['mem.weight_hh'][wb_t].transpose(1, 2)).squeeze(1) + theta['mem.bias_hh'][wb_t]
    ir, iz, inn = ih.chunk(3, -1)
    hr, hz, hn = hh.chunk(3, -1)
    rg, zg = torch.sigmoid(ir + hr), torch.sigmoid(iz + hz)
    m_cur = (1.0 - zg) * torch.tanh(inn + rg * hn) + zg * mp_t
    z_core = _idx_lin('z1', torch.tanh(_idx_lin('z0', torch.cat([e, m_cur, r_w], dim=-1))))

    s_aug = torch.cat([z_core, m_cur, aw_t, tail_t], dim=-1)
    _, dz_k, _ = run_operator_recursive_batched(
        theta, meta, wb_t, ws_t, s_aug, aw_t, cfg,
        op_cache=op_cache, flat_idx=wp['wflat_t'], uniform_slot=None,
        call_b_cpu=wp['wb_cpu'], call_s_cpu=wp['ws_cpu'],
    )
    z_out = z_core + meta.live_scale[wb_t, ws_t].unsqueeze(-1) * dz_k

    pred_out = F.log_softmax(_idx_lin('obs_cat', z_out), dim=-1) if cfg.is_discrete else _idx_lin('obs_mu', z_out)
    val_loss = (pred_out - yref_t).square().mean(dim=-1)

    if wp['has_jac']:
        j_a = torch.autograd.grad(pred_out.sum(), aw_t, create_graph=True, retain_graph=True)[0]
        jac_loss = torch.where(wp['has_j_mask'], (j_a - wp['jref_t']).square().mean(dim=-1), torch.zeros(M, device=dev, dtype=dt))
        per_w = mask_t * (val_loss + cfg.lam_gauge_jac * jac_loss)
    else:
        per_w = mask_t * val_loss

    totals = torch.zeros(B, device=dev, dtype=dt).index_add(0, wb_t, per_w)
    return totals / wp['counts']


# =============================================================================
# BATCHED PHASE COLLECTION, FORWARD PAIRS, REFERENCE A & SCORE B
# =============================================================================
def _roll_worlds_cpu(
    worlds: Optional[List[ScalarWorld]],
    boundary_o: List[List[float]],
    boundary_i: List[int],
    n_steps: int,
    external_trace: Optional[Dict[str, Any]] = None,
    external_meta: Optional[Dict[str, Any]] = None,
    forced_actions: Optional[List[List[float]]] = None,
):
    B = len(boundary_o)
    obs_vecs = [[list(boundary_o[b])] for b in range(B)]
    obs_ints = [[int(boundary_i[b])] for b in range(B)]
    acts = [[] for _ in range(B)]
    clocks = [[] for _ in range(B)]
    episodes = [[] for _ in range(B)]
    locals_ = [[] for _ in range(B)]

    if external_trace is not None:
        clock_starts = list(external_meta['clock_starts'])
        ep_list = list(external_meta['episodes'])
        local_starts = list(external_meta['local_starts'])
        for b in range(B):
            obs_vecs[b] = [list(x) for x in external_trace['obs_vecs'][b]]
            obs_ints[b] = [int(x) for x in external_trace['obs_ints'][b]]
            acts[b] = [float(x) for x in external_trace['acts'][b]]
            for t in range(n_steps):
                clocks[b].append(clock_starts[b] + t + 1)
                episodes[b].append(ep_list[b])
                locals_[b].append(local_starts[b] + t + 1)
        return obs_vecs, obs_ints, acts, clocks, episodes, locals_, clock_starts, ep_list, local_starts

    clock_starts = [int(worlds[b].clock) for b in range(B)]
    ep_list = [int(worlds[b].episode) for b in range(B)]
    local_starts = [int(worlds[b].local) for b in range(B)]
    for b in range(B):
        w = worlds[b]
        for t in range(n_steps):
            a = float(forced_actions[b][t]) if forced_actions is not None else float(w.act_exogenous())
            o_next, i_next = w.step(a)
            acts[b].append(a)
            obs_vecs[b].append(list(o_next))
            obs_ints[b].append(int(i_next))
            clocks[b].append(int(w.clock))
            episodes[b].append(int(w.episode))
            locals_[b].append(int(w.local))
    return obs_vecs, obs_ints, acts, clocks, episodes, locals_, clock_starts, ep_list, local_starts


def collect_phase_batched(
    theta: Dict[str, torch.Tensor],
    slots_list: List[List[OperatorSlot]],
    meta: BatchedSlotMeta,
    g_hold: torch.Tensor,
    slots_m: torch.Tensor,
    slots_mask: torch.Tensor,
    has_mem: torch.Tensor,
    mem_enabled_b: torch.Tensor,
    view_ids_list: List[Tuple[str, ...]],
    worlds: Optional[List[ScalarWorld]],
    entry_o: List[List[float]],
    entry_i: List[int],
    entry_a: torch.Tensor,
    entry_m: torch.Tensor,
    n_steps: int,
    phase: str,
    j_list: List[int],
    vers: List[str],
    cfg: OmegaConfig,
    cum_disp_list: List[float],
    forced_actions: Optional[List[List[float]]] = None,
    external_trace: Optional[Dict[str, Any]] = None,
    external_meta: Optional[Dict[str, Any]] = None,
):
    """Optimized GPU-native phase collection:
    - Reuses z_all/m_all/r_all downstream in build_reference_A_batched (eliminates duplicate replay!).
    - Skips HOLD operators & unused disagreement/s_aug inside the 15-step directional FD tau_t loop!"""
    B = meta.B
    dev = entry_m.device
    dt = entry_m.dtype

    obs_vecs, obs_ints, acts, clocks, episodes, locals_, clock_starts, ep_list, local_starts = _roll_worlds_cpu(
        worlds, entry_o, entry_i, n_steps,
        external_trace=external_trace, external_meta=external_meta, forced_actions=forced_actions,
    )

    obs_t = torch.tensor(obs_vecs, device=dev, dtype=dt)
    ints_t = torch.tensor(obs_ints, device=dev, dtype=torch.long)
    acts_t = torch.tensor(acts, device=dev, dtype=dt).unsqueeze(-1)

    need_records_b = mem_enabled_b if phase in ('A', 'B') else torch.zeros(B, device=dev, dtype=torch.bool)
    need_records_any = bool(need_records_b.any())

    with torch.no_grad():
        op_cache = build_op_cache(theta, meta, cfg)
        z_all, m_all, r_all = replay_posterior_batched(
            theta, obs_t, acts_t, entry_a, entry_m,
            slots_m, slots_mask, has_mem, mem_enabled_b, cfg, terminal=True,
        )
        z_steps = z_all[:, :n_steps, :]
        m_steps = m_all[:, :n_steps, :]
        r_steps = r_all[:, :n_steps, :]
        m_prev_steps = torch.cat([entry_m.unsqueeze(1), m_steps[:, :-1, :]], dim=1)
        a_prev_steps = torch.cat([entry_a.unsqueeze(1), acts_t[:, :-1, :]], dim=1).squeeze(-1)

        if not cfg.use_dfev_context or (not meta.any_live):
            tr = transition_unified_batched(
                theta, z_steps, m_steps, r_steps, acts_t, meta, g_hold, cfg,
                compute_hold=True, compute_disagreement=False,
                return_slot_outputs=meta.any_live, return_s_aug=need_records_any,
                op_cache=op_cache,
            )
            pred = predict_obs_batched(theta, tr['z_next'], cfg)
        else:
            tr_lists = {k: [] for k in ('z_next', 'm_next', 'dz_base', 'z_next_known', 's_aug')}
            live_nus_steps = []
            for t in range(n_steps):
                tr_t = transition_unified_batched(
                    theta, z_steps[:, t], m_steps[:, t], r_steps[:, t], acts_t[:, t], meta, g_hold, cfg,
                    compute_hold=True, compute_disagreement=False,
                    return_slot_outputs=True, return_s_aug=need_records_any,
                    op_cache=op_cache,
                )
                pred_t = predict_obs_batched(theta, tr_t['z_next'], cfg)
                base_pred_t = predict_obs_batched(theta, z_steps[:, t] + tr_t['dz_base'], cfg)
                s_err = obs_nll_per_elem_batched(pred_t, obs_t[:, t + 1], ints_t[:, t + 1], cfg)
                b_err = obs_nll_per_elem_batched(base_pred_t, obs_t[:, t + 1], ints_t[:, t + 1], cfg)
                delta_ctx = (b_err - s_err).clamp(-2.0, 2.0)
                nu_t = tr_t['live_nus']
                upd_mask = meta.is_live & (nu_t >= 0.25)
                if bool(upd_mask.any()):
                    p_old = meta.p_ctx.clamp(1e-4, 1.0 - 1e-4)
                    logit = torch.log(p_old / (1.0 - p_old + 1e-4))
                    logit = (logit + cfg.dfev_lr * delta_ctx.unsqueeze(-1)).clamp(-3.0, 3.0)
                    p_new = torch.sigmoid(logit).clamp(0.05, 1.0)
                    meta.p_ctx = torch.where(upd_mask, p_new, meta.p_ctx)
                    for b in range(B):
                        for sid in meta.live_order[b]:
                            slots_list[b][sid].p_ctx = float(meta.p_ctx[b, sid].item())
                for k in tr_lists:
                    if tr_t[k] is not None:
                        tr_lists[k].append(tr_t[k])
                live_nus_steps.append(nu_t)
            tr = {k: (torch.stack(v, dim=1) if v else None) for k, v in tr_lists.items()}
            tr['live_nus'] = torch.stack(live_nus_steps, dim=2)
            pred = predict_obs_batched(theta, tr['z_next'], cfg)

        if cfg.is_discrete:
            pred_records = pred['logp'].clone()
        else:
            pred_records = torch.cat([pred['mu'], pred['logstd']], dim=-1).clone()

        e_res_all = z_all[:, 1:, :] - tr['z_next_known']

        # Directional multi-step recurrent Jacobian transport tau_t:
        # ONLY depends on z_next_known -> skips ALL HOLD operators & unused slot outputs!
        tau_all = torch.zeros_like(z_steps)
        amp_all = torch.zeros((B, n_steps), device=dev, dtype=dt)
        if need_records_any and n_steps > 1:
            eps_fd = 1e-3
            tau_prev = torch.zeros((B, D_CORE), device=dev, dtype=dt)
            for t in range(1, n_steps):
                carry = e_res_all[:, t - 1, :] + 0.5 * tau_prev
                c_norm = carry.norm(dim=-1, keepdim=True)
                valid_c = c_norm.squeeze(-1) > 1e-8
                safe_norm = c_norm.clamp_min(1e-8)
                z_pert = z_steps[:, t, :] + (eps_fd / safe_norm) * carry
                tr_p = transition_unified_batched(
                    theta, z_pert, m_steps[:, t, :], r_steps[:, t, :], acts_t[:, t, :], meta, g_hold, cfg,
                    compute_hold=False, compute_disagreement=False,
                    return_slot_outputs=False, return_s_aug=False,
                    op_cache=op_cache,
                )
                tau_cand = ((tr_p['z_next_known'] - tr['z_next_known'][:, t, :]) / eps_fd) * safe_norm
                tau_t = torch.where(valid_c.unsqueeze(-1), tau_cand, torch.zeros_like(tau_cand))
                amp_t = torch.where(valid_c, tau_t.norm(dim=-1) / safe_norm.squeeze(-1), torch.zeros(B, device=dev, dtype=dt))
                tau_all[:, t, :] = tau_t
                amp_all[:, t] = amp_t
                tau_prev = torch.where((amp_t <= cfg.jaric_amp_cap).unsqueeze(-1), tau_t, torch.zeros_like(tau_t))

        ce_events: List[List[Dict[str, Any]]] = [[] for _ in range(B)]
        if meta.any_live:
            step_errs = obs_nll_per_elem_batched(pred, obs_t[:, 1:, :], ints_t[:, 1:, ], cfg)
            ce_hits = (step_errs.unsqueeze(1) > cfg.ce_err_thresh) & meta.is_live.unsqueeze(-1) & (tr['live_nus'] >= cfg.theta_app)
            if bool(ce_hits.any()):
                hb_i, hs_i, ht_i = ce_hits.nonzero(as_tuple=True)
                errs_cpu = step_errs[hb_i, ht_i].cpu().tolist()
                for bi, si, ti, errv in zip(hb_i.cpu().tolist(), hs_i.cpu().tolist(), ht_i.cpu().tolist(), errs_cpu):
                    ce_events[bi].append({'slot_id': si, 'o_vec': list(obs_vecs[bi][ti]), 'err': float(errv)})

        pending_pack: Dict[str, Any] = {'count_total': 0}
        if need_records_any:
            stride = max(1, cfg.mep_stride)
            t_idx = torch.arange(n_steps, device=dev)
            stride_mask = (t_idx % stride) == 0
            keep_mask = need_records_b.unsqueeze(1) & (stride_mask.unsqueeze(0) | (e_res_all.norm(dim=-1) > 1.5))
            kb, kt = keep_mask.nonzero(as_tuple=True)
            n_keep = int(kb.numel())
            if n_keep > 0:
                with torch.enable_grad():
                    zz = tr['z_next_known'][kb, kt].detach().clone().requires_grad_(True)
                    yy = obs_t[kb, kt + 1]
                    yi = ints_t[kb, kt + 1]
                    if cfg.is_discrete:
                        W_c = theta['obs_cat.weight'][kb]
                        b_c = theta['obs_cat.bias'][kb]
                        logp = F.log_softmax(torch.bmm(zz.unsqueeze(1), W_c.transpose(1, 2)).squeeze(1) + b_c, dim=-1)
                        loss_g = -logp.gather(-1, (yi + 31).unsqueeze(-1)).sum()
                    else:
                        W_m = theta['obs_mu.weight'][kb]
                        b_m = theta['obs_mu.bias'][kb]
                        W_s = theta['obs_logstd.weight'][kb]
                        b_s = theta['obs_logstd.bias'][kb]
                        mu_g = torch.bmm(zz.unsqueeze(1), W_m.transpose(1, 2)).squeeze(1) + b_m
                        ls_g = (torch.bmm(zz.unsqueeze(1), W_s.transpose(1, 2)).squeeze(1) + b_s).clamp(-1.5, 1.5)
                        loss_g = (0.5 * ((yy - mu_g).square() / torch.exp(2.0 * ls_g) + 2.0 * ls_g + math.log(2.0 * math.pi))).mean(dim=-1).sum()
                    g_down_flat = torch.autograd.grad(loss_g, zz, retain_graph=False)[0].detach()

                o_prev_all = torch.cat([obs_t[:, :1, :], obs_t[:, :-2, :]], dim=1)
                clocks_t = torch.tensor(clocks, device=dev, dtype=torch.long)
                eps_t = torch.tensor(episodes, device=dev, dtype=torch.long)
                locs_t = torch.tensor(locals_, device=dev, dtype=torch.long)
                j_t = torch.tensor(j_list, device=dev, dtype=torch.long)
                cd_t = torch.tensor(cum_disp_list, device=dev, dtype=dt)

                kb_cpu = kb.cpu().tolist()
                per_b_indices: List[List[int]] = [[] for _ in range(B)]
                for flat_i, bi in enumerate(kb_cpu):
                    per_b_indices[bi].append(flat_i)

                pending_pack = {
                    'count_total': n_keep,
                    'per_b_indices': per_b_indices,
                    'phase': phase,
                    'vers': vers,
                    'view_ids': view_ids_list,
                    'm': m_steps[kb, kt].detach(),
                    'm_prev': m_prev_steps[kb, kt].detach(),
                    'z_core': z_steps[kb, kt].detach(),
                    'a_prev': a_prev_steps[kb, kt].detach(),
                    'a_norm': acts_t[kb, kt].detach(),
                    'e_res': e_res_all[kb, kt].detach(),
                    'dz_base': tr['dz_base'][kb, kt].detach(),
                    'g_down': g_down_flat,
                    'tau_transport': tau_all[kb, kt].detach(),
                    'amp_ratio': amp_all[kb, kt].detach(),
                    's_aug': tr['s_aug'][kb, kt].detach(),
                    'o_prev_vec': o_prev_all[kb, kt],
                    'o_vec': obs_t[kb, kt],
                    'o_next_vec': obs_t[kb, kt + 1],
                    'o_next_int': ints_t[kb, kt + 1],
                    'commit': j_t[kb],
                    'available': j_t[kb] + 1,
                    'episode': eps_t[kb, kt],
                    'clock': clocks_t[kb, kt],
                    'local': locs_t[kb, kt],
                    'cum_disp': cd_t[kb],
                }

    end_o = [obs_vecs[b][-1] for b in range(B)]
    end_i = [obs_ints[b][-1] for b in range(B)]
    end_a = acts_t[:, -1, :].detach().clone()
    end_m = m_steps[:, -1, :].detach().clone()

    trace = {
        'obs_vecs': obs_vecs,
        'obs_ints': obs_ints,
        'acts': acts,
        'obs_t': obs_t,
        'ints_t': ints_t,
        'acts_t': acts_t,
        'pred_1step': pred_records,
        'm': m_steps,
        'z': z_steps,
        'zmr_full': (z_all, m_all, r_all),
        'clock_starts': clock_starts,
        'episodes': ep_list,
        'local_starts': local_starts,
    }
    return trace, pending_pack, (end_o, end_i, end_a, end_m), ce_events


def forward_pairs_batched(
    theta: Dict[str, torch.Tensor],
    obs_t: torch.Tensor,
    ints_t: torch.Tensor,
    acts_t: torch.Tensor,
    entry_a: torch.Tensor,
    entry_m: torch.Tensor,
    slots_m: torch.Tensor,
    slots_mask: torch.Tensor,
    has_mem: torch.Tensor,
    mem_enabled_b: torch.Tensor,
    meta: BatchedSlotMeta,
    g_hold: torch.Tensor,
    cfg: OmegaConfig,
    horizons: Tuple[int, ...] = HORIZONS,
    pre_zmr: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    need_step1_outputs: bool = True,
    return_kv: bool = False,
    op_cache: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    kv_out = None
    if op_cache is None and (meta.any_live or meta.any_hold):
        op_cache = build_op_cache(theta, meta, cfg)
    if pre_zmr is not None:
        z, m, r = pre_zmr
    else:
        if return_kv:
            z, m, r, kv_out = replay_posterior_batched(
                theta, obs_t, acts_t, entry_a, entry_m,
                slots_m, slots_mask, has_mem, mem_enabled_b, cfg, terminal=True, return_kv=True,
            )
        else:
            z, m, r = replay_posterior_batched(
                theta, obs_t, acts_t, entry_a, entry_m,
                slots_m, slots_mask, has_mem, mem_enabled_b, cfg, terminal=True,
            )
    dev, dt = z.device, z.dtype
    n = acts_t.shape[1]
    zz, mm, rr = z[:, :-1, :], m[:, :-1, :], r[:, :-1, :]

    preds_z, knowns_z, idx_t, idx_s, idx_k = [], [], [], [], []
    y_vecs_list, y_ints_list = [], []
    step1_tr = None

    for k in range(1, max(horizons) + 1):
        N = n - k + 1
        if N <= 0:
            break
        want_s1 = (k == 1) and need_step1_outputs
        tr = transition_unified_batched(
            theta, zz[:, :N, :], mm[:, :N, :], rr[:, :N, :], acts_t[:, k - 1:k - 1 + N, :],
            meta, g_hold, cfg,
            compute_hold=True, compute_disagreement=False,
            return_slot_outputs=want_s1, return_s_aug=want_s1,
            op_cache=op_cache,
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
            y_vecs_list.append(obs_t[:, k:k + N, :])
            y_ints_list.append(ints_t[:, k:k + N])

    zp = torch.cat(preds_z, dim=1)
    zk = torch.cat(knowns_z, dim=1)
    pred_obs = predict_obs_batched(theta, zp, cfg)
    ti = torch.tensor(idx_t, device=dev, dtype=torch.long)
    si = torch.tensor(idx_s, device=dev, dtype=torch.long)
    ki = torch.tensor(idx_k, device=dev, dtype=torch.long)
    yv = torch.cat(y_vecs_list, dim=1)
    yi = torch.cat(y_ints_list, dim=1)

    return {
        'z': z, 'm': m, 'r': r, 'n': n, 'kv_all': kv_out,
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


def build_reference_A_batched(
    theta_ref: Dict[str, torch.Tensor],
    trace_A: Dict[str, Any],
    entry_a: torch.Tensor,
    entry_m: torch.Tensor,
    slots_m: torch.Tensor,
    slots_mask: torch.Tensor,
    has_mem: torch.Tensor,
    mem_enabled_b: torch.Tensor,
    slots_list: List[List[OperatorSlot]],
    meta: BatchedSlotMeta,
    g_entry: torch.Tensor,
    cfg: OmegaConfig,
    reuse_zmr: bool = True,
) -> Dict[str, Any]:
    with torch.no_grad():
        pre_zmr = trace_A.get('zmr_full') if (reuse_zmr and not cfg.use_dfev_context) else None
        f = forward_pairs_batched(
            theta_ref, trace_A['obs_t'], trace_A['ints_t'], trace_A['acts_t'],
            entry_a, entry_m, slots_m, slots_mask, has_mem, mem_enabled_b, meta, g_entry, cfg,
            pre_zmr=pre_zmr, need_step1_outputs=True,
        )
        B = meta.B
        n = f['n']
        z = f['z']
        dev, dt = z.device, z.dtype
        pr1 = torch.cat([z.new_zeros((B, 1, D_CORE)), f['pred'][:, :n, :]], dim=1)
        act_t = torch.cat([entry_a.unsqueeze(1), trace_A['acts_t']], dim=1)
        val_t = torch.cat([z.new_zeros((B, 1, 1)), z.new_ones((B, n, 1))], dim=1)
        f['x_A'] = torch.cat([z, f['m'], pr1, trace_A['obs_t'], act_t, val_t], dim=-1)

        hold_stats = z.new_zeros((B, N_SLOTS_MAX, 6))
        if meta.any_hold:
            e_known = z[:, 1:, :] - f['z_next_known_1']
            hb = meta.hold_flat_b
            hs = meta.hold_flat_s
            h_out = f['hold_outs'][hb, hs]
            h_nu = f['hold_nus'][hb, hs]
            ek_sel = e_known[hb]
            cos_align = F.cosine_similarity(h_out, ek_sel, dim=-1).mean(dim=-1)
            err_before = ek_sel.square().mean(dim=(-2, -1))
            err_after = (ek_sel - h_nu.unsqueeze(-1) * h_out).square().mean(dim=(-2, -1))
            mat_vals = torch.tensor(
                [min(slots_list[bi][si].mature_blocks / 5.0, 1.0)
                 for bi, si in zip(meta.hold_flat_b_cpu, meta.hold_flat_s_cpu)],
                device=dev, dtype=dt,
            )
            hold_stats[hb, hs] = torch.stack([
                err_before, err_after, err_before - err_after, cos_align, h_nu.mean(dim=-1), mat_vals,
            ], dim=-1).detach()
        f['hold_stats'] = hold_stats

        if cfg.is_discrete:
            f['pred_1step'] = f['obs_pred']['logp'][:, :n, :]
        else:
            f['pred_1step'] = torch.cat([f['obs_pred']['mu'][:, :n, :], f['obs_pred']['logstd'][:, :n, :]], dim=-1)
        return f


def refresh_A_boundary_batched(
    theta: Dict[str, torch.Tensor],
    trace_A: Dict[str, Any],
    entry_a: torch.Tensor,
    entry_m: torch.Tensor,
    slots_m: torch.Tensor,
    slots_mask: torch.Tensor,
    has_mem: torch.Tensor,
    mem_enabled_b: torch.Tensor,
    cfg: OmegaConfig,
    return_full_zmr: bool = False,
):
    z_seq, m_seq, r_seq = replay_posterior_batched(
        theta, trace_A['obs_t'], trace_A['acts_t'], entry_a, entry_m,
        slots_m, slots_mask, has_mem, mem_enabled_b, cfg, terminal=return_full_zmr,
    )
    b_o = [trace_A['obs_vecs'][b][-1] for b in range(m_seq.shape[0])]
    b_i = [trace_A['obs_ints'][b][-1] for b in range(m_seq.shape[0])]
    b_a = trace_A['acts_t'][:, -1, :]
    b_m = m_seq[:, -2, :] if return_full_zmr else m_seq[:, -1, :]
    if return_full_zmr:
        return (b_o, b_i, b_a, b_m), (z_seq, m_seq, r_seq)
    return (b_o, b_i, b_a, b_m)


def score_B_multi_horizon_batched(
    theta_K: Dict[str, torch.Tensor],
    A_obs_t: torch.Tensor, A_ints_t: torch.Tensor, A_acts_t: torch.Tensor,
    B_obs_t: torch.Tensor, B_ints_t: torch.Tensor, B_acts_t: torch.Tensor,
    entry_a: torch.Tensor, entry_m: torch.Tensor,
    slots_m: torch.Tensor, slots_mask: torch.Tensor, has_mem: torch.Tensor, mem_enabled_b: torch.Tensor,
    meta: BatchedSlotMeta, g_B: torch.Tensor, cfg: OmegaConfig,
    horizons: Tuple[int, ...] = HORIZONS,
    pre_B_entry_m: Optional[torch.Tensor] = None,
):
    if pre_B_entry_m is None:
        _, m_seq, _ = replay_posterior_batched(
            theta_K, A_obs_t, A_acts_t, entry_a, entry_m,
            slots_m, slots_mask, has_mem, mem_enabled_b, cfg, terminal=False,
        )
        B_entry_m = m_seq[:, -1, :]
    else:
        B_entry_m = pre_B_entry_m
    B_entry_a = A_acts_t[:, -1, :]

    qB = forward_pairs_batched(
        theta_K, B_obs_t, B_ints_t, B_acts_t, B_entry_a, B_entry_m,
        slots_m, slots_mask, has_mem, mem_enabled_b, meta, g_B, cfg,
        horizons=horizons, need_step1_outputs=False,
    )
    nll_elem = obs_nll_per_elem_batched(qB['obs_pred'], qB['y_vec'], qB['y_int'], cfg)
    loss_B = nll_elem.mean(dim=-1)
    nB = qB['n']
    if cfg.is_discrete:
        p1 = qB['obs_pred']['logp'][:, :nB, :]
    else:
        p1 = torch.cat([qB['obs_pred']['mu'][:, :nB, :], qB['obs_pred']['logstd'][:, :nB, :]], dim=-1)
    return loss_B, p1, qB, nll_elem


# =============================================================================
# HYPERNETWORK MATERIALIZATION & PENDING BIRTH REATTACHMENT
# =============================================================================
def materialize_hyper_slot_params_single(eta_b: Dict[str, torch.Tensor], b: int, birth_spec: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    dev = eta_b['hyper_U.weight'].device
    dt = eta_b['hyper_U.weight'].dtype
    seed_feats = birth_spec['seed_feats'].to(device=dev, dtype=dt)
    u_birth = birth_spec['u_birth'].to(device=dev, dtype=dt)
    U_e = birth_spec['U_e'].to(device=dev, dtype=dt)
    m_in_logit = birth_spec['m_in_logit_init'].to(device=dev, dtype=dt)
    noise = {k: v.to(device=dev, dtype=dt) for k, v in birth_spec['noise'].items()}

    def _lin_b(name: str, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, eta_b[name + '.weight'][b], eta_b[name + '.bias'][b])

    h_seed = torch.tanh(_lin_b('seed_enc', seed_feats)).mean(dim=0)
    h_hyp = torch.tanh(_lin_b('hyper_h', torch.cat([h_seed, u_birth], dim=-1)))

    U_w = _lin_b('hyper_U', h_hyp).view(R_OUT, R_BILIN) + 0.02 * noise['U']
    B_w = _lin_b('hyper_B', h_hyp).view(R_OUT, 1) + 0.02 * noise['B']
    beta_c = 0.25 * torch.tanh(_lin_b('hyper_beta', h_hyp))
    A_scale = 0.1 + 0.1 * torch.tanh(_lin_b('hyper_A_scale', h_hyp)).unsqueeze(-1)
    V_scale = 0.1 + 0.1 * torch.tanh(_lin_b('hyper_V_scale', h_hyp)).unsqueeze(-1)

    return {
        'm_in_logit': m_in_logit.clone(),
        'U.weight': U_w, 'U.bias': torch.zeros(R_OUT, device=dev, dtype=dt),
        'B.weight': B_w, 'B.bias': torch.zeros(R_OUT, device=dev, dtype=dt),
        'beta_call': beta_c,
        'A.weight': A_scale * noise['A'], 'A.bias': torch.zeros(R_OUT, device=dev, dtype=dt),
        'V.weight': V_scale * noise['V'], 'V.bias': torch.zeros(R_BILIN, device=dev, dtype=dt),
        'W.weight': 0.1 * noise['W'], 'W.bias': torch.zeros(R_BILIN, device=dev, dtype=dt),
        'pi_out.weight': U_e.clone(), 'pi_out.bias': torch.zeros(D_CORE, device=dev, dtype=dt),
        'phi1.weight': 0.15 * noise['phi1'], 'phi1.bias': torch.zeros(12, device=dev, dtype=dt),
        'phi2.weight': 0.15 * noise['phi2'], 'phi2.bias': torch.zeros(D_PHI, device=dev, dtype=dt),
        'gamma': torch.full((1,), 0.1, device=dev, dtype=dt),
        'mlp1.weight': 0.1 * noise['mlp1'], 'mlp1.bias': torch.zeros(12, device=dev, dtype=dt),
        'mlp2.weight': 0.05 * noise['mlp2'], 'mlp2.bias': torch.zeros(R_OUT, device=dev, dtype=dt),
        'shift1.weight': 0.1 * noise['shift1'], 'shift1.bias': torch.zeros(R_SHIFT, device=dev, dtype=dt),
        'shift2.weight': torch.zeros((D_AUG, R_SHIFT), device=dev, dtype=dt),
        'shift2.bias': torch.zeros(D_AUG, device=dev, dtype=dt),
        'gauge_P.weight': torch.eye(D_CORE, device=dev, dtype=dt),
        'gauge_P.bias': torch.zeros(D_CORE, device=dev, dtype=dt),
    }


def _reattach_pending_hyper_birth_batched(
    theta_i: Dict[str, torch.Tensor],
    eta: Dict[str, torch.Tensor],
    slots_list: List[List[OperatorSlot]],
    meta: BatchedSlotMeta,
) -> Tuple[List[List[int]], torch.Tensor]:
    B = meta.B
    dev = eta['hyper_U.weight'].device
    reattached: List[List[int]] = [[] for _ in range(B)]
    hyper_active = torch.zeros(B, device=dev, dtype=torch.bool)
    if not meta.any_hold:
        return reattached, hyper_active

    pending_pairs = []
    for b in range(B):
        for sid in meta.hold_order[b]:
            sl = slots_list[b][sid]
            if sl.birth_spec is not None and sl.birth_spec.get('pending_meta_credit', False):
                pending_pairs.append((b, sid, sl.birth_spec))
                reattached[b].append(sid)
                hyper_active[b] = True

    if not pending_pairs:
        return reattached, hyper_active

    mat_by_pair = [(b, sid, materialize_hyper_slot_params_single(eta, b, spec)) for (b, sid, spec) in pending_pairs]
    for suf in ('U.weight', 'B.weight', 'beta_call', 'A.weight', 'V.weight'):
        key = OP_BANK_PREFIX + suf
        new_t = theta_i[key].clone()
        for b, sid, mp in mat_by_pair:
            if mp[suf].requires_grad:
                new_t[b, sid] = mp[suf]
        theta_i[key] = new_t

    return reattached, hyper_active


# =============================================================================
# BATCHED K-STEP DIFFERENTIABLE INNER UNROLL (ACTIVE AUTOGRAD + SHARED KV + CACHED WITNESS)
# =============================================================================
def _build_theta_active_masks_and_keys(
    theta: Dict[str, torch.Tensor],
    has_mem: torch.Tensor,
    mem_enabled_b: torch.Tensor,
    meta: BatchedSlotMeta,
) -> Tuple[Dict[str, torch.Tensor], List[str]]:
    """Returns (active_masks, active_keys) skipping provably unused op_bank keys in autograd.grad!"""
    masks: Dict[str, torch.Tensor] = {}
    eff_mem = has_mem & mem_enabled_b
    any_eff_mem = bool(eff_mem.any())
    all_eff_mem = bool(eff_mem.all())
    if not all_eff_mem:
        for k in ('q_ep.weight', 'q_ep.bias', 'k_ep.weight', 'k_ep.bias', 'v_ep.weight', 'v_ep.bias'):
            masks[k] = eff_mem

    active_keys: List[str] = []
    for k in theta:
        if not k.startswith(OP_BANK_PREFIX):
            if (not any_eff_mem) and k.startswith(('q_ep.', 'k_ep.', 'v_ep.')):
                continue
            active_keys.append(k)

    if meta.any_live or meta.any_hold:
        parent_active = meta.is_active & meta.parent_adj.any(dim=-1)
        beta_active = parent_active | meta.is_hold
        for suf in OP_PARAM_SUFFIXES:
            key = OP_BANK_PREFIX + suf
            if suf.startswith('gauge_P'):
                if meta.any_live:
                    masks[key] = meta.is_live
                    active_keys.append(key)
            elif suf.startswith('shift'):
                if meta.has_any_parent:
                    masks[key] = parent_active
                    active_keys.append(key)
            elif suf == 'beta_call':
                if meta.has_any_parent or meta.any_hold:
                    masks[key] = beta_active
                    active_keys.append(key)
            else:
                masks[key] = meta.is_active
                active_keys.append(key)
    return masks, active_keys


def inner_unroll_batched(
    theta_base: Dict[str, torch.Tensor],
    v_init: Dict[str, torch.Tensor],
    eta: Dict[str, torch.Tensor],
    u_init: torch.Tensor,
    c_prev: torch.Tensor,
    trace_A: Dict[str, Any],
    entry_a: torch.Tensor,
    entry_m: torch.Tensor,
    slots_m: torch.Tensor,
    slots_mask: torch.Tensor,
    has_mem: torch.Tensor,
    mem_enabled_b: torch.Tensor,
    lam_lat_b: torch.Tensor,
    slots_list: List[List[OperatorSlot]],
    meta: BatchedSlotMeta,
    ref: Dict[str, Any],
    cfg: OmegaConfig,
    create_graph: bool = True,
    override_meta_slots: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    override_basis_mode: Union[str, Sequence[str]] = 'normal',
    meta_mem_blocked_b: Optional[torch.Tensor] = None,
    witness_pack: Optional[Dict[str, Any]] = None,
    diagnostics: bool = True,
):
    B = meta.B
    sample_t = next(iter(theta_base.values()))
    dev, dt = sample_t.device, sample_t.dtype

    theta_ref_det = detached_dict_b(theta_base, grad=False)
    op_cache_ref = build_op_cache(theta_ref_det, meta, cfg) if meta.any_live else None
    theta_i = dict(theta_base)
    reattached_ids, hyper_active = _reattach_pending_hyper_birth_batched(theta_i, eta, slots_list, meta)
    v_i = dict(v_init)
    u_i = u_init

    has_any_lat = bool((lam_lat_b > 0).any())
    use_meta_targets = (not cfg.fixed_target_only) and has_any_lat
    h_A = trajectory_context_batched(eta, ref['x_A'], cfg) if use_meta_targets else None
    g_hold_last = sample_t.new_zeros((B, N_SLOTS_MAX))
    theta_active_masks, active_theta_keys = _build_theta_active_masks_and_keys(theta_base, has_mem, mem_enabled_b, meta)

    entry_cos_feat = sample_t.new_zeros(B)
    if cfg.gcmp_mode == 'learned_gcmp':
        with torch.enable_grad():
            th_tmp = detached_dict_b(theta_base, grad=True)
            q0 = forward_pairs_batched(
                th_tmp, trace_A['obs_t'], trace_A['ints_t'], trace_A['acts_t'],
                entry_a, entry_m, slots_m, slots_mask, has_mem, mem_enabled_b, meta, g_hold_last.detach(), cfg,
                need_step1_outputs=False,
            )
            lo0 = obs_nll_batched(q0['obs_pred'], q0['y_vec'], q0['y_int'], cfg)
            ll0 = (q0['pred'] - ref['z'][:, ref['s'], :].detach()).square().mean(dim=(-2, -1))
            go0 = grads_dict_b(lo0, th_tmp, retain=True, active_keys=active_theta_keys)
            gl0 = grads_dict_b(ll0, th_tmp, retain=False, active_keys=active_theta_keys)
            dot = sample_t.new_zeros(B)
            no_sq = sample_t.new_zeros(B)
            nl_sq = sample_t.new_zeros(B)
            for k in active_theta_keys:
                va, vb = go0[k], gl0[k]
                if va is not None:
                    dims = tuple(range(1, va.ndim))
                    no_sq = no_sq + va.detach().square().sum(dim=dims)
                if vb is not None:
                    dims = tuple(range(1, vb.ndim))
                    nl_sq = nl_sq + vb.detach().square().sum(dim=dims)
                if va is not None and vb is not None:
                    dims = tuple(range(1, va.ndim))
                    dot = dot + (va.detach() * vb.detach()).sum(dim=dims)
            den = torch.sqrt(no_sq.clamp_min(0.0)) * torch.sqrt(nl_sq.clamp_min(0.0))
            entry_cos_feat = torch.where(den > 1e-18, dot / den.clamp_min(1e-18), sample_t.new_zeros(B))

    need_witness = cfg.use_elastic_gauge and meta.any_live and (witness_pack is not None)
    rows_gpu = []
    for step_i in range(cfg.K_inner):
        if not use_meta_targets:
            z_tilde = ref['z'][:, ref['s'], :].detach()
            g_hold_i = g_hold_last
        else:
            z_tilde, g_hold_i, u_i = meta_scratchpad_targets_and_gates_batched(
                eta, ref, h_A, u_i, c_prev, slots_m, slots_mask, has_mem, mem_enabled_b,
                theta_ref_det, meta, step_i, cfg,
                override_meta_slots=override_meta_slots,
                override_basis_mode=override_basis_mode,
                meta_mem_blocked_b=meta_mem_blocked_b,
                op_cache_ref=op_cache_ref,
            )

        op_cache_i = build_op_cache(theta_i, meta, cfg) if (meta.any_live or meta.any_hold) else None
        q = forward_pairs_batched(
            theta_i, trace_A['obs_t'], trace_A['ints_t'], trace_A['acts_t'],
            entry_a, entry_m, slots_m, slots_mask, has_mem, mem_enabled_b, meta, g_hold_i, cfg,
            need_step1_outputs=meta.any_hold,
            return_kv=need_witness,
            op_cache=op_cache_i,
        )
        if cfg.gcmp_mode == 'full_bp' and not cfg.fixed_target_only:
            alpha_a = torch.sigmoid(eta['beta_anc']).unsqueeze(1)
            z_tgt = z_tilde + alpha_a * (q['z'][:, q['s'], :] - ref['z'][:, ref['s'], :].detach())
        else:
            z_tgt = z_tilde

        L_lat = (q['pred'] - z_tgt).square().mean(dim=(-2, -1))
        L_obs = obs_nll_batched(q['obs_pred'], q['y_vec'], q['y_int'], cfg)
        L_reg = mix_sigreg_loss_batched(q['z'], seed_offset=step_i)
        if need_witness:
            L_gauge = valid_domain_masked_gauge_loss_batched(
                theta_i, slots_list, meta, slots_m, slots_mask, has_mem, mem_enabled_b, cfg,
                witness_pack=witness_pack, pre_kv_all=q['kv_all'], op_cache=op_cache_i,
            )
        else:
            L_gauge = z_tilde.new_zeros(B)

        L_hold_iso = z_tilde.new_zeros(B)
        if meta.any_hold:
            e_ref_known = (ref['z'][:, 1:, :] - ref['z_next_known_1']).detach()
            hb = meta.hold_flat_b
            hs = meta.hold_flat_s
            dz_c = q['hold_outs'][hb, hs]
            nu_ref = ref['hold_nus'][hb, hs].detach()
            res_fit = (nu_ref.unsqueeze(-1) * (dz_c - e_ref_known[hb])).square().mean(dim=(-2, -1))
            l1_sp = (
                torch.sigmoid(theta_i[OP_BANK_PREFIX + 'm_in_logit'][hb, hs]).mean(dim=-1)
                + torch.relu(theta_i[OP_BANK_PREFIX + 'gamma'][hb, hs]).mean(dim=-1)
                + theta_i[OP_BANK_PREFIX + 'beta_call'][hb, hs].abs().mean(dim=-1)
            )
            L_hold_iso = L_hold_iso.index_add(0, hb, res_fit + cfg.lam_hold_l1 * l1_sp)

        use_cg = create_graph and (not cfg.fixed_target_only) and (has_any_lat or cfg.gcmp_mode == 'learned_gcmp')
        gcmp_lam_t = sample_t.new_ones(B)

        if cfg.gcmp_mode in ('fixed_gcmp', 'learned_gcmp') and has_any_lat:
            L_direct = (cfg.lam_obs * L_obs + cfg.lam_reg * L_reg
                        + cfg.lam_gauge * L_gauge + cfg.lam_hold_iso * L_hold_iso)
            g_dir = grads_dict_b(L_direct, theta_i, create=use_cg, retain=True, active_keys=active_theta_keys)
            g_lat_d = grads_dict_b(lam_lat_b * L_lat, theta_i, create=use_cg, retain=use_cg, active_keys=active_theta_keys)
            if cfg.gcmp_mode == 'fixed_gcmp':
                lam_t = sample_t.new_full((B,), float(cfg.gcmp_fixed_lam))
            else:
                step_f = sample_t.new_full((B, 1), step_i / max(cfg.K_inner - 1, 1))
                g_in = torch.cat([u_i, c_prev, entry_cos_feat.unsqueeze(1), step_f], dim=-1)
                lam_t = torch.sigmoid(blin(eta, 'gcmp_fc2', torch.tanh(blin(eta, 'gcmp_fc1', g_in)))).squeeze(-1)
            gcmp_lam_t = lam_t.detach()
            g_th: Dict[str, Optional[torch.Tensor]] = {}
            for k in theta_i:
                gd_k, gl_k = g_dir[k], g_lat_d[k]
                if gd_k is None and gl_k is None:
                    g_th[k] = None
                elif gl_k is None:
                    g_th[k] = gd_k
                elif gd_k is None:
                    g_th[k] = lam_t.reshape((B,) + (1,) * (gl_k.ndim - 1)) * gl_k if _is_upstream_enc_key(k) else gl_k
                else:
                    g_th[k] = (gd_k + lam_t.reshape((B,) + (1,) * (gl_k.ndim - 1)) * gl_k) if _is_upstream_enc_key(k) else (gd_k + gl_k)
        else:
            L_inner = (lam_lat_b * L_lat + cfg.lam_obs * L_obs + cfg.lam_reg * L_reg
                       + cfg.lam_gauge * L_gauge + cfg.lam_hold_iso * L_hold_iso)
            g_th = grads_dict_b(L_inner, theta_i, create=use_cg, retain=use_cg, active_keys=active_theta_keys)

        theta_i, v_i, mom_stats = batched_functional_momentum(
            theta_i, v_i, g_th, B=B, active_masks=theta_active_masks,
            lr=cfg.alpha_inner, mu=cfg.mu_inner, grad_scale_max=cfg.inner_grad_scale_max,
        )
        if not use_cg:
            theta_i = detached_dict_b(theta_i, grad=True)
            v_i = detached_dict_b(v_i, grad=False)

        if meta.any_live or meta.any_hold:
            op_g = {k: val for k, val in g_th.items() if k.startswith(OP_BANK_PREFIX)}
            op_gn = batched_grad_norm(op_g, B, dev, dt, theta_active_masks)
        else:
            op_gn = sample_t.new_zeros(B)

        z_end_det = ref['z'][:, ref['s'], :].detach()
        td_norm = (z_tilde.detach() - z_end_det).norm(dim=-1).mean(dim=-1)
        row_t = {
            'obs': L_obs.detach(),
            'lat': L_lat.detach(),
            'reg': L_reg.detach(),
            'gauge': L_gauge.detach(),
            'hold_iso': L_hold_iso.detach(),
            'target_norm': z_tilde.detach().norm(dim=-1).mean(dim=-1),
            'target_delta_norm': td_norm,
            'pert_ratio': td_norm / (z_end_det.norm(dim=-1).mean(dim=-1) + 1e-8),
            'raw_grad_norm': mom_stats['raw_grad_norm'],
            'eff_grad_norm': mom_stats['eff_grad_norm'],
            'grad_scale_factor': mom_stats['scale_factor'],
            'momentum_norm': mom_stats['momentum_norm'],
            'theta_step_norm': mom_stats['step_norm'],
            'op_grad_norm': op_gn,
            'gcmp_lam': gcmp_lam_t,
        }
        g_hold_last = g_hold_i
        rows_gpu.append(row_t)

    return theta_i, v_i, u_i, g_hold_last, rows_gpu, reattached_ids, hyper_active


# =============================================================================
# STRUCTURAL LIFECYCLE HELPERS (RING-BUFFER CHRONOLOGICAL + CACHE INVALIDATION)
# =============================================================================
def _compute_obs_predictability_gate_gpu(
    buf: RingBatchedMepBuffer, b: int, rec_idx: torch.Tensor, cfg: OmegaConfig, root: int, block_j: int,
) -> Dict[str, Any]:
    dev, dt = buf.device, buf.dtype
    N = int(rec_idx.numel())
    X_hist = torch.cat([
        buf.o_vec[b, rec_idx], buf.o_prev_vec[b, rec_idx],
        buf.a_norm[b, rec_idx], buf.a_prev[b, rec_idx].unsqueeze(-1),
    ], dim=-1)
    Y_obs = buf.o_next_vec[b, rec_idx]

    k = min(cfg.K_nn, N - 1)
    X_std = (X_hist - X_hist.mean(dim=0, keepdim=True)) / (X_hist.std(dim=0, unbiased=False, keepdim=True) + 1e-6)
    dists = torch.cdist(X_std, X_std) + torch.eye(N, device=dev, dtype=dt) * 1e6
    nn_idx = dists.topk(k, largest=False).indices
    var_tot = (Y_obs - Y_obs.mean(dim=0, keepdim=True)).square().sum()
    if float(var_tot.item()) < 1e-12:
        r2_obs = 0.0
    else:
        mse_loc = (Y_obs - Y_obs[nn_idx].mean(dim=1)).square().sum()
        r2_obs = float((1.0 - mse_loc / var_tot).item())
    var_tot_c = var_tot.clamp_min(1e-12)

    pgen = torch.Generator(device='cpu').manual_seed(root * 1301 + block_j * 53 + 7)
    perms = torch.stack([torch.randperm(N, generator=pgen) for _ in range(cfg.n_perm_null)], dim=0).to(dev)
    Yp = Y_obs[perms]
    Yp_nn = Yp[:, nn_idx, :].mean(dim=2)
    mse_p = (Yp - Yp_nn).square().sum(dim=(1, 2))
    null_r2s = (1.0 - mse_p / var_tot_c).cpu().tolist()
    null_r2s.sort()
    null_95 = null_r2s[int(0.95 * (len(null_r2s) - 1))]
    eff_r2_thresh = max(cfg.tau_obs_r2, null_95 + cfg.obs_r2_margin)

    ep_t = buf.episode[b, rec_idx]
    ep_ids = ep_t.cpu().tolist()
    distinct_eps = sorted(set(ep_ids))
    cross_ep_r2 = None
    if len(distinct_eps) >= 2:
        d_ce = torch.cdist(X_std, X_std)
        same_ep = ep_t.unsqueeze(1) == ep_t.unsqueeze(0)
        d_ce = d_ce.masked_fill(same_ep, 1e6)
        k_ce = min(cfg.K_nn, min(sum(1 for e in ep_ids if e != ep) for ep in distinct_eps))
        if k_ce >= 1:
            nn_ce = d_ce.topk(k_ce, largest=False).indices
            mse_ce = (Y_obs - Y_obs[nn_ce].mean(dim=1)).square().sum()
            cross_ep_r2 = float((1.0 - mse_ce / var_tot_c).item())

    return {
        'obs_r2': r2_obs,
        'obs_r2_null95': null_95,
        'obs_r2_thresh': eff_r2_thresh,
        'obs_pass': r2_obs >= eff_r2_thresh,
        'cross_ep_r2': cross_ep_r2,
        'n_episodes': len(distinct_eps),
    }


def spawn_hold_from_mep_batched_one(state: Dict[str, Any], b: int, force_spawn: bool = False) -> Tuple[Optional[OperatorSlot], Dict[str, Any]]:
    """GPU-resident autonomous Hold spawn using exact chronological RingBatchedMepBuffer indices."""
    cfg: OmegaConfig = state['cfgs'][b]
    slots = state['slots'][b]
    empty_slots = [s for s in slots if s.status == 'EMPTY']
    if not empty_slots:
        return None, {'reason': 'no_empty_slot', 'spawned': False}

    buf: RingBatchedMepBuffer = state['mep_buf']
    L = buf.lengths_cpu[b]
    if L < max(cfg.K_seed, cfg.K_nn + 2):
        return None, {'reason': 'insufficient_recent_mep', 'count': L, 'spawned': False}

    j_b = state['j'][b]
    cur_disp = float(state['cum_theta_disp'][b])
    dev, dt = buf.device, buf.dtype

    phys_all = buf.chronological_phys_indices(b)
    c_slice = buf.commit[b, phys_all]
    d_slice = buf.cum_disp[b, phys_all]
    win_mask = ((j_b - c_slice) <= cfg.ver_window) & ((cur_disp - d_slice) <= cfg.max_coord_drift)
    local_sel = win_mask.nonzero(as_tuple=False).squeeze(-1)
    if local_sel.numel() < max(cfg.K_seed, cfg.K_nn + 2):
        win_mask = (j_b - c_slice) <= cfg.ver_window
        local_sel = win_mask.nonzero(as_tuple=False).squeeze(-1)
    if local_sel.numel() < max(cfg.K_seed, cfg.K_nn + 2):
        return None, {'reason': 'insufficient_recent_mep', 'count': int(local_sel.numel()), 'spawned': False}

    rec_idx = phys_all[local_sel]
    N = int(rec_idx.numel())
    z_m = buf.z_core[b, rec_idx]
    m_m = buf.m[b, rec_idx]
    a_m = buf.a_norm[b, rec_idx]
    Q_mat = torch.cat([F.normalize(z_m, dim=-1), F.normalize(m_m, dim=-1), a_m], dim=-1)
    E_raw = buf.e_res[b, rec_idx]
    G_mat = buf.g_down[b, rec_idx]
    T_mat = buf.tau_transport[b, rec_idx]
    amp_ratios = buf.amp_ratio[b, rec_idx]
    dz_base_mat = buf.dz_base[b, rec_idx]

    obs_diag = _compute_obs_predictability_gate_gpu(buf, b, rec_idx, cfg, state['roots'][b], j_b)

    deflate_removed_frac = 0.0
    if cfg.spawn_filter_mode == 'argon_deflation':
        S_ref = torch.cat([z_m, m_m, a_m], dim=-1)
        E_work, deflate_removed_frac = _deflate_residuals(E_raw, S_ref, cfg.deflation_ridge)
    elif cfg.spawn_filter_mode in ('obs_plus_deflation', 'jaric_multistep'):
        E_work, deflate_removed_frac = _deflate_residuals_diagonal(E_raw, dz_base_mat, max(cfg.deflation_ridge, 0.5))
    else:
        E_work = E_raw

    interf_scores = torch.zeros(N, device=dev, dtype=dt)
    mean_amp = float(amp_ratios.mean().item())
    stable_mask = (amp_ratios <= cfg.jaric_amp_cap).to(dtype=dt)
    interf_raw = 2.0 * (E_work * T_mat).sum(dim=-1) * stable_mask
    interf_pos = torch.relu(interf_raw)
    if cfg.spawn_filter_mode == 'jaric_multistep':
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
    best_idx = int(prio.argmax().item())
    best_coh = float(coh[best_idx].item())

    pgen = torch.Generator(device='cpu').manual_seed(state['roots'][b] * 1009 + j_b * 37 + 13)
    perms = torch.stack([torch.randperm(N, generator=pgen) for _ in range(cfg.n_perm_null)], dim=0).to(dev)
    Ep = E_norm[perms]
    Ep_nn = Ep[:, nn_idx, :]
    coh_p = torch.relu((Ep.unsqueeze(2) * Ep_nn).sum(dim=-1).mean(dim=-1))
    null_maxes = coh_p.max(dim=-1).values.cpu().tolist()
    null_maxes.sort()
    tau_null_95 = null_maxes[int(0.95 * (len(null_maxes) - 1))]
    eff_thresh = max(cfg.tau_coh, tau_null_95 + cfg.coh_margin)
    res_coh_pass = best_coh >= eff_thresh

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

    commits_sel = c_slice[local_sel]
    disp_sel = d_slice[local_sel]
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
        'mean_pos_interference': round(float(interf_pos.mean().item()), 5),
        'version_span': int((commits_sel.max() - commits_sel.min()).item()),
        'max_coord_drift_in_win': round(float((cur_disp - disp_sel).max().item()), 5),
    }

    if (not force_spawn) and (not gate_pass):
        diag['spawned'] = False
        return None, diag

    anchor_cos = (E_norm @ E_norm[best_idx]).clamp_min(0.0)
    seed_score = anchor_cos / (dists[best_idx] + 0.1)
    k_seed = min(cfg.K_seed, N)
    seed_local = seed_score.topk(k_seed).indices
    seed_global = rec_idx[seed_local]

    E_seed = E_eff[seed_local]
    G_seed = G_mat[seed_local]
    T_seed = T_mat[seed_local]
    S_aug_seed = buf.s_aug[b, seed_global]

    U_e = _build_operator_output_basis(
        E_seed, G_seed, T_seed if cfg.spawn_filter_mode == 'jaric_multistep' else None, cfg.init_basis_mode
    )
    proj_e = (E_seed @ U_e).norm(dim=-1)
    s_cent = S_aug_seed - S_aug_seed.mean(dim=0)
    e_cent_1 = proj_e - proj_e.mean()
    corr_in = (s_cent.T @ e_cent_1).abs() / (s_cent.norm(dim=0) * e_cent_1.norm() + 1e-8)
    m_prob = (0.2 + 0.6 * corr_in).clamp(0.1, 0.9)
    m_in_logit_init = torch.log(m_prob / (1.0 - m_prob))

    seed_feats = torch.cat([
        buf.z_core[b, seed_global], buf.m[b, seed_global], buf.a_norm[b, seed_global], buf.e_res[b, seed_global]
    ], dim=-1)

    slot = empty_slots[0]
    cid = state['next_creation_id'][b]
    state['next_creation_id'][b] += 1
    state['total_spawns'][b] += 1

    ngen = torch.Generator(device='cpu').manual_seed(state['roots'][b] * 7919 + j_b * 101 + slot.slot_id + cid * 13)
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

    ordered_live = sorted([s for s in slots if s.status == 'LIVE'], key=lambda x: x.creation_id)
    slot.status = 'HOLD'
    slot.creation_id = cid
    slot.rev += 1
    slot.epistemic_tag = 'UNVERIFIED_CANDIDATE'
    slot.promo_source = 'NONE'
    slot.callable_parents = tuple(s.slot_id for s in ordered_live)
    slot.callable_parent_cids = tuple(s.creation_id for s in ordered_live)
    slot.birth_block = j_b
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
        'u_birth': state['u'][b].detach().cpu().clone(),
        'U_e': U_e.detach().cpu().clone(),
        'm_in_logit_init': m_in_logit_init.detach().cpu().clone(),
        'noise': noise,
        'birth_block': j_b,
        'birth_eta_hash': param_hash(unpack_simple_dict_single(state['eta'], b, grad=False)),
        'init_basis_mode': cfg.init_basis_mode,
        'spawn_filter_mode': cfg.spawn_filter_mode,
    }

    with torch.no_grad():
        init_p = materialize_hyper_slot_params_single(state['eta'], b, slot.birth_spec)
        for suf, val in init_p.items():
            key = OP_BANK_PREFIX + suf
            state['theta'][key].data[b, slot.slot_id] = val.detach()
            state['v_theta'][key][b, slot.slot_id].zero_()

    g_init = float(torch.sigmoid(state['eta']['gate_bias_0'][b].detach()).item())
    state['last_g_hold_map'][b][slot.slot_id] = g_init
    invalidate_struct_caches(state, witness_changed=False)
    diag['spawned'] = True
    diag['slot_id'] = slot.slot_id
    diag['creation_id'] = slot.creation_id
    return slot, diag


def promote_hold_to_live_batched_one(
    state: Dict[str, Any], b: int, sl: OperatorSlot, g_final: float,
    promo_source: str = 'POLICY_HEURISTIC', verified_causal: bool = False,
):
    assert sl.status == 'HOLD'
    cfg: OmegaConfig = state['cfgs'][b]
    buf: RingBatchedMepBuffer = state['mep_buf']
    dev, dt = buf.device, buf.dtype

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
    state['last_g_hold_map'][b].pop(sl.slot_id, None)
    invalidate_struct_caches(state, witness_changed=True)

    L = buf.lengths_cpu[b]
    witnesses = []
    if L > 0:
        stride = max(1, L // 8)
        phys_all = buf.chronological_phys_indices(b)
        cand_local = list(range(0, L, stride))[:8]
        M = len(cand_local)
        idx_t = phys_all[torch.tensor(cand_local, device=dev, dtype=torch.long)]
        meta_now = get_cached_slot_meta(state)
        slots_m, slots_mask, has_mem = buf.get_slots_m_view(state['j'])
        mem_en = torch.tensor([c.enable_memory for c in state['cfgs']], device=dev, dtype=torch.bool)

        with torch.enable_grad():
            wb_t = torch.full((M,), b, device=dev, dtype=torch.long)
            ws_t = torch.full((M,), sl.slot_id, device=dev, dtype=torch.long)
            o_t = buf.o_vec[b, idx_t]
            ap_t = buf.a_prev[b, idx_t].unsqueeze(-1)
            mp_t = buf.m_prev[b, idx_t]
            aw_t = buf.a_norm[b, idx_t].detach().clone().requires_grad_(True)
            saug_ref = buf.s_aug[b, idx_t]

            th = state['theta']
            def _lin_b(name: str, x: torch.Tensor) -> torch.Tensor:
                return F.linear(x, th[name + '.weight'][b], th[name + '.bias'][b])

            e = _lin_b('e1', torch.tanh(_lin_b('e0', encode_sensory_b(o_t, cfg))))
            q = _lin_b('q_ep', torch.cat([e, mp_t, ap_t], dim=-1))
            if bool((has_mem[b] & mem_en[b]).item()) and slots_m.shape[1] > 0:
                valid_m = slots_m[b, slots_mask[b]]
                K_m = _lin_b('k_ep', valid_m)
                V_m = _lin_b('v_ep', valid_m)
                w_m = torch.softmax((q @ K_m.T) * (1.0 / math.sqrt(D_CORE)), dim=-1)
                r_w = w_m @ V_m
            else:
                r_w = e.new_zeros((M, D_CORE))
            ih = F.linear(torch.cat([e, ap_t, r_w], dim=-1), th['mem.weight_ih'][b], th['mem.bias_ih'][b])
            hh = F.linear(mp_t, th['mem.weight_hh'][b], th['mem.bias_hh'][b])
            ir, iz, inn = ih.chunk(3, -1)
            hr, hz, hn = hh.chunk(3, -1)
            rg, zg = torch.sigmoid(ir + hr), torch.sigmoid(iz + hz)
            m_cur = (1.0 - zg) * torch.tanh(inn + rg * hn) + zg * mp_t
            z_core = _lin_b('z1', torch.tanh(_lin_b('z0', torch.cat([e, m_cur, r_w], dim=-1))))

            s_aug = torch.cat([z_core, m_cur, aw_t, saug_ref[:, D_CORE + D_MEM + 1:]], dim=-1)
            _, dz_k, _ = run_operator_recursive_batched(th, meta_now, wb_t, ws_t, s_aug, aw_t, cfg)
            z_out = z_core + sl.live_scale * dz_k
            pred_out = F.log_softmax(_lin_b('obs_cat', z_out), dim=-1) if cfg.is_discrete else _lin_b('obs_mu', z_out)
            J_a_all = torch.autograd.grad(pred_out.sum(), aw_t, retain_graph=False)[0].detach().cpu()
            y_ref_all = pred_out.detach().cpu()

        o_cpu = o_t.detach().cpu().tolist()
        on_cpu = buf.o_next_vec[b, idx_t].detach().cpu().tolist()
        ap_cpu = buf.a_prev[b, idx_t].detach().cpu().tolist()
        aw_cpu = buf.a_norm[b, idx_t].squeeze(-1).detach().cpu().tolist()
        mp_cpu = mp_t.detach().cpu()
        sr_cpu = saug_ref.detach().cpu()

        for i in range(M):
            yr = y_ref_all[i].clone()
            witnesses.append({
                'o_vec': list(o_cpu[i]), 'o_next_vec': list(on_cpu[i]),
                'a_prev': float(ap_cpu[i]), 'a_w': float(aw_cpu[i]),
                'm_prev': mp_cpu[i].clone(), 's_aug_ref': sr_cpu[i].clone(),
                'y_ref': yr, 'J_a_ref': J_a_all[i].clone(),
                'sha': hash_tensor(yr), 'mask': 1.0, 'ce_hits': 0,
            })
    sl.witnesses = witnesses
    state['_witness_dirty'] = True
    state['_witness_pack'] = None


def retire_hold_slot_batched_one(state: Dict[str, Any], b: int, sl: OperatorSlot):
    assert sl.status == 'HOLD'
    with torch.no_grad():
        for suf in OP_PARAM_SUFFIXES:
            state['v_theta'][OP_BANK_PREFIX + suf][b, sl.slot_id].zero_()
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
    state['last_g_hold_map'][b].pop(sl.slot_id, None)
    invalidate_struct_caches(state, witness_changed=False)


# =============================================================================
# BATCHED STATE INIT, PERSISTENT SHADOW POOL, PACK/UNPACK & COMPACT SERIALIZATION
# =============================================================================
def _check_batch_shape_compatibility(cfgs: Sequence[OmegaConfig]):
    c0 = cfgs[0]
    shape_attrs = (
        'obs_dim', 'is_discrete', 'use_multiscale_input', 'n_fourier',
        'A_len', 'B_len', 'K_inner', 'meta_profile', 'use_bwd', 'gcmp_mode',
        'fixed_target_only', 'update_eta', 'use_C2_replay', 'use_meta_basis',
        'use_subroutine_call', 'use_step2_scratchpad', 'use_elastic_gauge',
        'use_dfev_context', 'M_cap', 'alpha_inner', 'mu_inner',
        'inner_grad_scale_max', 'lr_eta', 'lr_zeta', 'lam_obs', 'lam_reg',
        'lam_gauge', 'lam_gauge_jac', 'lam_hold_iso', 'lam_hold_l1',
        'lam_anchor_rep', 'lam_gate_l1', 'gcmp_fixed_lam', 'mep_stride',
    )
    for idx, c in enumerate(cfgs[1:], 1):
        for a in shape_attrs:
            if getattr(c, a) != getattr(c0, a):
                raise ValueError(f"Incompatible batch config on attr {a!r}: idx 0 has {getattr(c0, a)!r}, idx {idx} has {getattr(c, a)!r}")


def _new_shadow_pool() -> Dict[str, Any]:
    """Persistent GPU-resident compact Shadow Keep pool.
    `parent_b`: ordered list of parent lifetime indices currently active in `sub_state`."""
    return {'parent_b': [], 'sub_state': None}


def has_active_shadow(state: Dict[str, Any], b: int) -> bool:
    return b in state['shadow_pool']['parent_b']


def active_shadow_count(state: Dict[str, Any]) -> int:
    return len(state['shadow_pool']['parent_b'])


def attach_shadow_single(state: Dict[str, Any], b: int, sh_single_batched: Dict[str, Any]):
    """Attaches a 1-element shadow BatchedLifetimeState for parent b into the persistent GPU pool."""
    pool = state['shadow_pool']
    if b in pool['parent_b']:
        remove_shadows_from_pool(state, [b])
    if pool['sub_state'] is None:
        pool['sub_state'] = sh_single_batched
        pool['parent_b'] = [b]
    else:
        pool['sub_state'] = _concat_batched_states([pool['sub_state'], sh_single_batched])
        pool['parent_b'].append(b)


def remove_shadows_from_pool(state: Dict[str, Any], finished_parent_b: Sequence[int]):
    pool = state['shadow_pool']
    if pool['sub_state'] is None or not finished_parent_b:
        return
    fin_set = set(finished_parent_b)
    keep_idx = [i for i, pb in enumerate(pool['parent_b']) if pb not in fin_set]
    if not keep_idx:
        pool['sub_state'] = None
        pool['parent_b'] = []
    else:
        pool['sub_state'] = _slice_batched_state(pool['sub_state'], keep_idx, for_shadow=True)
        pool['parent_b'] = [pool['parent_b'][i] for i in keep_idx]


def batched_state_init(
    families: Sequence[str],
    roots: Sequence[int],
    cfgs: Optional[Sequence[Optional[OmegaConfig]]] = None,
    device='cpu',
    dtype=torch.float32,
    stream: int = 0,
) -> Dict[str, Any]:
    B = len(families)
    assert B == len(roots) and B >= 1
    if cfgs is None:
        cfgs = [None] * B

    worlds: List[ScalarWorld] = []
    resolved_cfgs: List[OmegaConfig] = []
    thetas, etas, zetas = [], [], []
    o_vecs, o_ints = [], []

    for b in range(B):
        w = ScalarWorld(families[b], int(roots[b]), stream=stream)
        c_in = cfgs[b]
        if c_in is None:
            c = OmegaConfig(obs_dim=w.obs_dim, is_discrete=w.is_discrete)
        else:
            c = copy.deepcopy(c_in)
            c.obs_dim = w.obs_dim
            c.is_discrete = w.is_discrete
        th, et, ze = init_all_params(int(roots[b]), c, device=device, dtype=dtype)
        worlds.append(w)
        resolved_cfgs.append(c)
        thetas.append(th)
        etas.append(et)
        zetas.append(ze)
        o_vecs.append(list(w._obs_vector()))
        o_ints.append(w.x_int if w.is_discrete else 0)

    _check_batch_shape_compatibility(resolved_cfgs)
    cfg0 = resolved_cfgs[0]
    dev = torch.device(device)

    theta_b = pack_theta_list(thetas, dev, dtype)
    eta_b = pack_simple_dict_list(etas, dev, dtype, grad=True)
    zeta_b = pack_simple_dict_list(zetas, dev, dtype, grad=True)

    return {
        'B': B,
        'roots': [int(r) for r in roots],
        'families': list(families),
        'cfgs': resolved_cfgs,
        'cfg0': cfg0,
        'device': dev,
        'dtype': dtype,
        'theta': theta_b,
        'eta': eta_b,
        'zeta': zeta_b,
        'v_theta': {k: torch.zeros_like(v) for k, v in theta_b.items()},
        'adam_eta': {k: (torch.zeros(B, device=dev, dtype=torch.long), torch.zeros_like(v), torch.zeros_like(v)) for k, v in eta_b.items()},
        'adam_zeta': {k: (torch.zeros(B, device=dev, dtype=torch.long), torch.zeros_like(v), torch.zeros_like(v)) for k, v in zeta_b.items()},
        'u': torch.zeros((B, cfg0.d_life), device=dev, dtype=dtype),
        'c': torch.zeros((B, D_SUMMARY), device=dev, dtype=dtype),
        'boundary_o': o_vecs,
        'boundary_i': o_ints,
        'boundary_a': torch.zeros((B, 1), device=dev, dtype=dtype),
        'boundary_m': torch.zeros((B, D_MEM), device=dev, dtype=dtype),
        'mep_buf': RingBatchedMepBuffer(B, cfg0.M_cap, cfg0.obs_dim, dev, dtype),
        'own_anchors': [[] for _ in range(B)],
        'slots': [[OperatorSlot(slot_id=i) for i in range(N_SLOTS_MAX)] for _ in range(B)],
        'next_creation_id': [0] * B,
        'total_spawns': [0] * B,
        'cum_theta_disp': [0.0] * B,
        'last_g_hold_map': [{} for _ in range(B)],
        'shadow_pool': _new_shadow_pool(),
        'shadow_remaining': [0] * B,
        'shadow_action_meta': [None] * B,
        'shadow_live_losses': [[] for _ in range(B)],
        'shadow_keep_losses': [[] for _ in range(B)],
        'zeta_baseline': [0.0] * B,
        'j': [0] * B,
        'outer_count': [0] * B,
        'worlds': worlds,
        'logs': [[] for _ in range(B)],
        '_slot_meta': None,
        '_slot_meta_dirty': True,
        '_witness_pack': None,
        '_witness_dirty': True,
    }


def _pack_anchor_to_gpu(anc: Dict[str, Any], dev, dt) -> Dict[str, Any]:
    if 'A_obs_t' in anc:
        return {
            k: (v.detach().to(dev, torch.long if v.dtype == torch.long else dt).clone() if torch.is_tensor(v) else copy.deepcopy(v))
            for k, v in anc.items()
        }
    A, Btr = anc['A'], anc['B']
    mep_snap = anc.get('M_ep_snap', [])
    if mep_snap:
        snap_m = torch.stack([r['m'].to(dev, dt) for r in mep_snap], dim=0)
    else:
        snap_m = torch.zeros((0, D_MEM), device=dev, dtype=dt)
    return {
        'A_obs_t': torch.tensor(A['obs_vecs'], device=dev, dtype=dt),
        'A_ints_t': torch.tensor(A['obs_ints'], device=dev, dtype=torch.long),
        'A_acts_t': torch.tensor(A['acts'], device=dev, dtype=dt).unsqueeze(-1),
        'B_obs_t': torch.tensor(Btr['obs_vecs'], device=dev, dtype=dt),
        'B_ints_t': torch.tensor(Btr['obs_ints'], device=dev, dtype=torch.long),
        'B_acts_t': torch.tensor(Btr['acts'], device=dev, dtype=dt).unsqueeze(-1),
        'entry_o': list(anc['entry_o']),
        'entry_i': int(anc['entry_i']),
        'entry_a': float(anc['entry_a']),
        'entry_m': anc['entry_m'].detach().to(dev, dt),
        'M_ep_snap_m': snap_m,
        'A_raw': {'obs_vecs': A['obs_vecs'], 'obs_ints': A['obs_ints'], 'acts': A['acts']},
        'B_raw': {'obs_vecs': Btr['obs_vecs'], 'obs_ints': Btr['obs_ints'], 'acts': Btr['acts']},
    }


def pack_single_states(single_states: Sequence[Dict[str, Any]], device=None, dtype=None) -> Dict[str, Any]:
    """Losslessly packs B standard omega_mc0_v22 single-lifetime states into an R6 BatchedLifetimeState."""
    B = len(single_states)
    assert B >= 1
    sample_t = next(iter(single_states[0]['theta'].values()))
    dev = torch.device(sample_t.device if device is None else device)
    dt = sample_t.dtype if dtype is None else dtype

    cfgs = [copy.deepcopy(s['cfg']) for s in single_states]
    _check_batch_shape_compatibility(cfgs)
    cfg0 = cfgs[0]

    theta_b = pack_theta_list([s['theta'] for s in single_states], dev, dt)
    v_theta_b = pack_vtheta_list([s['v_theta'] for s in single_states], dev, dt)
    eta_b = pack_simple_dict_list([s['eta'] for s in single_states], dev, dt, grad=True)
    zeta_b = pack_simple_dict_list([s['zeta'] for s in single_states], dev, dt, grad=True)
    adam_eta_b = pack_adam_list([s['adam_eta'] for s in single_states], dev, dt)
    adam_zeta_b = pack_adam_list([s['adam_zeta'] for s in single_states], dev, dt)

    buf = RingBatchedMepBuffer(B, cfg0.M_cap, cfg0.obs_dim, dev, dt)
    buf.copy_from_single_lists([s['M_ep'] for s in single_states])

    sh_parents = []
    sh_singles = []
    for b, s in enumerate(single_states):
        if s.get('shadow') is not None:
            sh_parents.append(b)
            sh_singles.append(s['shadow'])
    pool = _new_shadow_pool()
    if sh_singles:
        pool['parent_b'] = sh_parents
        pool['sub_state'] = pack_single_states(sh_singles, device=dev, dtype=dt)

    return {
        'B': B,
        'roots': [int(s['root']) for s in single_states],
        'families': [str(s['family']) for s in single_states],
        'cfgs': cfgs,
        'cfg0': cfg0,
        'device': dev,
        'dtype': dt,
        'theta': theta_b,
        'eta': eta_b,
        'zeta': zeta_b,
        'v_theta': v_theta_b,
        'adam_eta': adam_eta_b,
        'adam_zeta': adam_zeta_b,
        'u': torch.stack([s['u'].detach().to(dev, dt) for s in single_states], dim=0),
        'c': torch.stack([s['c'].detach().to(dev, dt) for s in single_states], dim=0),
        'boundary_o': [list(s['boundary'][0]) for s in single_states],
        'boundary_i': [int(s['boundary'][1]) for s in single_states],
        'boundary_a': torch.tensor([[float(s['boundary'][2])] for s in single_states], device=dev, dtype=dt),
        'boundary_m': torch.stack([s['boundary'][3].detach().to(dev, dt) for s in single_states], dim=0),
        'mep_buf': buf,
        'own_anchors': [[_pack_anchor_to_gpu(a, dev, dt) for a in s['own_anchors']] for s in single_states],
        'slots': [copy.deepcopy(s['slots']) for s in single_states],
        'next_creation_id': [int(s['next_creation_id']) for s in single_states],
        'total_spawns': [int(s.get('total_spawns', 0)) for s in single_states],
        'cum_theta_disp': [float(s.get('cum_theta_disp', 0.0)) for s in single_states],
        'last_g_hold_map': [dict(s['last_g_hold_map']) for s in single_states],
        'shadow_pool': pool,
        'shadow_remaining': [int(s['shadow_remaining']) for s in single_states],
        'shadow_action_meta': [copy.deepcopy(s['shadow_action_meta']) for s in single_states],
        'shadow_live_losses': [list(s['shadow_live_losses']) for s in single_states],
        'shadow_keep_losses': [list(s['shadow_keep_losses']) for s in single_states],
        'zeta_baseline': [float(s['zeta_baseline']) for s in single_states],
        'j': [int(s['j']) for s in single_states],
        'outer_count': [int(s['outer_count']) for s in single_states],
        'worlds': [None if s['world'] is None else ScalarWorld.restore(s['world'].export()) for s in single_states],
        'logs': [list(s.get('logs', [])) for s in single_states],
        '_slot_meta': None,
        '_slot_meta_dirty': True,
        '_witness_pack': None,
        '_witness_dirty': True,
    }


def unpack_single_state(state: Dict[str, Any], b: int) -> Dict[str, Any]:
    """Losslessly unpacks lifetime b into an exact standard omega_mc0_v22 single-lifetime state dict."""
    own_anc_single = []
    for anc in state['own_anchors'][b]:
        snap_m = anc['M_ep_snap_m'].detach().cpu()
        mep_snap = [{'m': snap_m[i].clone(), 'sha_m': hash_tensor(snap_m[i]), 'available': 0} for i in range(snap_m.shape[0])]
        own_anc_single.append({
            'A': copy.deepcopy(anc['A_raw']),
            'B': copy.deepcopy(anc['B_raw']),
            'entry_o': list(anc['entry_o']),
            'entry_i': int(anc['entry_i']),
            'entry_a': float(anc['entry_a']),
            'entry_m': anc['entry_m'].detach().cpu().clone(),
            'M_ep_snap': mep_snap,
        })
    pool = state['shadow_pool']
    if b in pool['parent_b']:
        sh_idx = pool['parent_b'].index(b)
        sh_single = unpack_single_state(pool['sub_state'], sh_idx)
    else:
        sh_single = None

    return {
        'root': state['roots'][b],
        'family': state['families'][b],
        'cfg': copy.deepcopy(state['cfgs'][b]),
        'theta': unpack_theta_single(state['theta'], b, grad=True),
        'eta': unpack_simple_dict_single(state['eta'], b, grad=True),
        'zeta': unpack_simple_dict_single(state['zeta'], b, grad=True),
        'v_theta': unpack_theta_single(state['v_theta'], b, grad=False),
        'adam_eta': unpack_adam_single(state['adam_eta'], b),
        'adam_zeta': unpack_adam_single(state['adam_zeta'], b),
        'u': state['u'][b].detach().clone(),
        'c': state['c'][b].detach().clone(),
        'boundary': (list(state['boundary_o'][b]), int(state['boundary_i'][b]),
                     float(state['boundary_a'][b, 0].item()), state['boundary_m'][b].detach().clone()),
        'M_ep': state['mep_buf'].export_single_list(b),
        'own_anchors': own_anc_single,
        'slots': copy.deepcopy(state['slots'][b]),
        'next_creation_id': state['next_creation_id'][b],
        'total_spawns': state['total_spawns'][b],
        'cum_theta_disp': float(state['cum_theta_disp'][b]),
        'last_g_hold_map': dict(state['last_g_hold_map'][b]),
        'shadow': sh_single,
        'shadow_remaining': state['shadow_remaining'][b],
        'shadow_action_meta': copy.deepcopy(state['shadow_action_meta'][b]),
        'shadow_live_losses': list(state['shadow_live_losses'][b]),
        'shadow_keep_losses': list(state['shadow_keep_losses'][b]),
        'zeta_baseline': float(state['zeta_baseline'][b]),
        'j': state['j'][b],
        'outer_count': state['outer_count'][b],
        'world': None if state['worlds'][b] is None else ScalarWorld.restore(state['worlds'][b].export()),
        'logs': list(state['logs'][b]),
    }


def export_compact_single_payload(state: Dict[str, Any], b: int) -> Dict[str, Any]:
    """Fast tensor-native per-lifetime checkpoint payload (~10x faster than unpack_single_state + save_checkpoint).
    Stores stacked op_bank slices + compact RingBatchedMepBuffer tensors without 256-dict Python expansion."""
    pool = state['shadow_pool']
    sh_payload = None
    if b in pool['parent_b']:
        sh_payload = export_compact_single_payload(pool['sub_state'], pool['parent_b'].index(b))
    return {
        'format': 'omega_v22_r6_compact_single_v1',
        'engine_id': ENGINE_ID,
        'root': int(state['roots'][b]),
        'family': str(state['families'][b]),
        'cfg': copy.deepcopy(state['cfgs'][b]),
        'dtype_str': str(state['dtype']),
        'theta': {k: v[b].detach().cpu().clone() for k, v in state['theta'].items()},
        'eta': {k: v[b].detach().cpu().clone() for k, v in state['eta'].items()},
        'zeta': {k: v[b].detach().cpu().clone() for k, v in state['zeta'].items()},
        'v_theta': {k: v[b].detach().cpu().clone() for k, v in state['v_theta'].items()},
        'adam_eta': {k: (int(v[0][b].item()), v[1][b].detach().cpu().clone(), v[2][b].detach().cpu().clone()) for k, v in state['adam_eta'].items()},
        'adam_zeta': {k: (int(v[0][b].item()), v[1][b].detach().cpu().clone(), v[2][b].detach().cpu().clone()) for k, v in state['adam_zeta'].items()},
        'u': state['u'][b].detach().cpu().clone(),
        'c': state['c'][b].detach().cpu().clone(),
        'boundary_o': list(state['boundary_o'][b]),
        'boundary_i': int(state['boundary_i'][b]),
        'boundary_a': float(state['boundary_a'][b, 0].item()),
        'boundary_m': state['boundary_m'][b].detach().cpu().clone(),
        'mep_compact': state['mep_buf'].export_compact_single(b),
        'own_anchors': _tree_to_cpu_clone(state['own_anchors'][b]),
        'slots': copy.deepcopy(state['slots'][b]),
        'next_creation_id': int(state['next_creation_id'][b]),
        'total_spawns': int(state['total_spawns'][b]),
        'cum_theta_disp': float(state['cum_theta_disp'][b]),
        'last_g_hold_map': dict(state['last_g_hold_map'][b]),
        'shadow_compact': sh_payload,
        'shadow_remaining': int(state['shadow_remaining'][b]),
        'shadow_action_meta': _tree_to_cpu_clone(state['shadow_action_meta'][b]),
        'shadow_live_losses': list(state['shadow_live_losses'][b]),
        'shadow_keep_losses': list(state['shadow_keep_losses'][b]),
        'zeta_baseline': float(state['zeta_baseline'][b]),
        'j': int(state['j'][b]),
        'outer_count': int(state['outer_count'][b]),
        'world': None if state['worlds'][b] is None else state['worlds'][b].export(),
        'logs': list(state['logs'][b]),
    }


def pack_compact_single_payloads(payloads: Sequence[Dict[str, Any]], device='cpu', dtype=None) -> Dict[str, Any]:
    """Packs B compact R6 per-lifetime payloads directly into a BatchedLifetimeState on `device`."""
    B = len(payloads)
    assert B >= 1
    dev = torch.device(device)
    dt = (torch.float64 if '64' in payloads[0].get('dtype_str', '32') else torch.float32) if dtype is None else dtype
    cfgs = [copy.deepcopy(p['cfg']) for p in payloads]
    _check_batch_shape_compatibility(cfgs)
    cfg0 = cfgs[0]

    theta_b = {k: torch.stack([p['theta'][k].to(dev, dt) for p in payloads], dim=0).requires_grad_(True) for k in payloads[0]['theta']}
    eta_b = {k: torch.stack([p['eta'][k].to(dev, dt) for p in payloads], dim=0).requires_grad_(True) for k in payloads[0]['eta']}
    zeta_b = {k: torch.stack([p['zeta'][k].to(dev, dt) for p in payloads], dim=0).requires_grad_(True) for k in payloads[0]['zeta']}
    v_theta_b = {k: torch.stack([p['v_theta'][k].to(dev, dt) for p in payloads], dim=0) for k in payloads[0]['v_theta']}
    adam_eta_b = {
        k: (torch.tensor([int(p['adam_eta'][k][0]) for p in payloads], device=dev, dtype=torch.long),
            torch.stack([p['adam_eta'][k][1].to(dev, dt) for p in payloads], dim=0),
            torch.stack([p['adam_eta'][k][2].to(dev, dt) for p in payloads], dim=0))
        for k in payloads[0]['adam_eta']
    }
    adam_zeta_b = {
        k: (torch.tensor([int(p['adam_zeta'][k][0]) for p in payloads], device=dev, dtype=torch.long),
            torch.stack([p['adam_zeta'][k][1].to(dev, dt) for p in payloads], dim=0),
            torch.stack([p['adam_zeta'][k][2].to(dev, dt) for p in payloads], dim=0))
        for k in payloads[0]['adam_zeta']
    }

    buf = RingBatchedMepBuffer(B, cfg0.M_cap, cfg0.obs_dim, dev, dt)
    for b, p in enumerate(payloads):
        buf.load_compact_single(b, p['mep_compact'])

    pool = _new_shadow_pool()
    sh_parents = [b for b, p in enumerate(payloads) if p.get('shadow_compact') is not None]
    if sh_parents:
        pool['parent_b'] = sh_parents
        pool['sub_state'] = pack_compact_single_payloads([payloads[b]['shadow_compact'] for b in sh_parents], device=dev, dtype=dt)

    return {
        'B': B,
        'roots': [int(p['root']) for p in payloads],
        'families': [str(p['family']) for p in payloads],
        'cfgs': cfgs,
        'cfg0': cfg0,
        'device': dev,
        'dtype': dt,
        'theta': theta_b,
        'eta': eta_b,
        'zeta': zeta_b,
        'v_theta': v_theta_b,
        'adam_eta': adam_eta_b,
        'adam_zeta': adam_zeta_b,
        'u': torch.stack([p['u'].to(dev, dt) for p in payloads], dim=0),
        'c': torch.stack([p['c'].to(dev, dt) for p in payloads], dim=0),
        'boundary_o': [list(p['boundary_o']) for p in payloads],
        'boundary_i': [int(p['boundary_i']) for p in payloads],
        'boundary_a': torch.tensor([[float(p['boundary_a'])] for p in payloads], device=dev, dtype=dt),
        'boundary_m': torch.stack([p['boundary_m'].to(dev, dt) for p in payloads], dim=0),
        'mep_buf': buf,
        'own_anchors': [[_pack_anchor_to_gpu(a, dev, dt) for a in p['own_anchors']] for p in payloads],
        'slots': [copy.deepcopy(p['slots']) for p in payloads],
        'next_creation_id': [int(p['next_creation_id']) for p in payloads],
        'total_spawns': [int(p['total_spawns']) for p in payloads],
        'cum_theta_disp': [float(p['cum_theta_disp']) for p in payloads],
        'last_g_hold_map': [dict(p['last_g_hold_map']) for p in payloads],
        'shadow_pool': pool,
        'shadow_remaining': [int(p['shadow_remaining']) for p in payloads],
        'shadow_action_meta': [copy.deepcopy(p['shadow_action_meta']) for p in payloads],
        'shadow_live_losses': [list(p['shadow_live_losses']) for p in payloads],
        'shadow_keep_losses': [list(p['shadow_keep_losses']) for p in payloads],
        'zeta_baseline': [float(p['zeta_baseline']) for p in payloads],
        'j': [int(p['j']) for p in payloads],
        'outer_count': [int(p['outer_count']) for p in payloads],
        'worlds': [None if p['world'] is None else ScalarWorld.restore(p['world']) for p in payloads],
        'logs': [list(p['logs']) for p in payloads],
        '_slot_meta': None,
        '_slot_meta_dirty': True,
        '_witness_pack': None,
        '_witness_dirty': True,
    }


def _slice_batched_state(state: Dict[str, Any], indices: Sequence[int], for_shadow: bool = False) -> Dict[str, Any]:
    """Extracts/replicates a sub-batch of lifetimes with ZERO tensor aliasing (safe for in-memory P17 fork & Shadow Keep!)."""
    idx_list = list(indices)
    dev = state['device']
    idx_t = torch.tensor(idx_list, device=dev, dtype=torch.long)

    def _clone_anc(anc):
        return {
            k: (v.detach().clone() if torch.is_tensor(v) else copy.deepcopy(v))
            for k, v in anc.items()
        }

    pool = _new_shadow_pool()
    if not for_shadow and state['shadow_pool']['sub_state'] is not None:
        old_pb = state['shadow_pool']['parent_b']
        new_pb, take_sh = [], []
        for new_i, orig_b in enumerate(idx_list):
            if orig_b in old_pb:
                new_pb.append(new_i)
                take_sh.append(old_pb.index(orig_b))
        if take_sh:
            pool['parent_b'] = new_pb
            pool['sub_state'] = _slice_batched_state(state['shadow_pool']['sub_state'], take_sh, for_shadow=True)

    return {
        'B': len(idx_list),
        'roots': [state['roots'][i] for i in idx_list],
        'families': [state['families'][i] for i in idx_list],
        'cfgs': [copy.deepcopy(state['cfgs'][i]) for i in idx_list],
        'cfg0': copy.deepcopy(state['cfgs'][idx_list[0]]),
        'device': dev,
        'dtype': state['dtype'],
        'theta': {k: v[idx_t].detach().clone().requires_grad_(True) for k, v in state['theta'].items()},
        'eta': {k: v[idx_t].detach().clone().requires_grad_(True) for k, v in state['eta'].items()},
        'zeta': {k: v[idx_t].detach().clone().requires_grad_(True) for k, v in state['zeta'].items()},
        'v_theta': {k: v[idx_t].detach().clone() for k, v in state['v_theta'].items()},
        'adam_eta': {k: (v[0][idx_t].clone(), v[1][idx_t].detach().clone(), v[2][idx_t].detach().clone()) for k, v in state['adam_eta'].items()},
        'adam_zeta': {k: (v[0][idx_t].clone(), v[1][idx_t].detach().clone(), v[2][idx_t].detach().clone()) for k, v in state['adam_zeta'].items()},
        'u': state['u'][idx_t].detach().clone(),
        'c': state['c'][idx_t].detach().clone(),
        'boundary_o': [list(state['boundary_o'][i]) for i in idx_list],
        'boundary_i': [int(state['boundary_i'][i]) for i in idx_list],
        'boundary_a': state['boundary_a'][idx_t].detach().clone(),
        'boundary_m': state['boundary_m'][idx_t].detach().clone(),
        'mep_buf': state['mep_buf'].clone_subset(idx_list),
        'own_anchors': [[_clone_anc(a) for a in state['own_anchors'][i]] for i in idx_list],
        'slots': [copy.deepcopy(state['slots'][i]) for i in idx_list],
        'next_creation_id': [state['next_creation_id'][i] for i in idx_list],
        'total_spawns': [state['total_spawns'][i] for i in idx_list],
        'cum_theta_disp': [float(state['cum_theta_disp'][i]) for i in idx_list],
        'last_g_hold_map': [dict(state['last_g_hold_map'][i]) for i in idx_list],
        'shadow_pool': pool,
        'shadow_remaining': [0] * len(idx_list) if for_shadow else [state['shadow_remaining'][i] for i in idx_list],
        'shadow_action_meta': [None] * len(idx_list) if for_shadow else [copy.deepcopy(state['shadow_action_meta'][i]) for i in idx_list],
        'shadow_live_losses': [[] for _ in idx_list] if for_shadow else [list(state['shadow_live_losses'][i]) for i in idx_list],
        'shadow_keep_losses': [[] for _ in idx_list] if for_shadow else [list(state['shadow_keep_losses'][i]) for i in idx_list],
        'zeta_baseline': [float(state['zeta_baseline'][i]) for i in idx_list],
        'j': [state['j'][i] for i in idx_list],
        'outer_count': [state['outer_count'][i] for i in idx_list],
        'worlds': [None] * len(idx_list) if for_shadow else [
            None if state['worlds'][i] is None else ScalarWorld.restore(state['worlds'][i].export()) for i in idx_list
        ],
        'logs': [[] for _ in idx_list] if for_shadow else [list(state['logs'][i]) for i in idx_list],
        '_slot_meta': None,
        '_slot_meta_dirty': True,
        '_witness_pack': None,
        '_witness_dirty': True,
    }


def _concat_batched_states(states: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    assert len(states) >= 1
    if len(states) == 1:
        return states[0]
    s0 = states[0]
    dev, dt = s0['device'], s0['dtype']
    B_tot = sum(s['B'] for s in states)

    buf = RingBatchedMepBuffer(B_tot, s0['cfg0'].M_cap, s0['cfg0'].obs_dim, dev, dt)
    pos = 0
    for s in states:
        sb = s['B']
        sbuf = s['mep_buf']
        buf.lengths[pos:pos + sb] = sbuf.lengths
        buf.lengths_cpu[pos:pos + sb] = list(sbuf.lengths_cpu)
        buf.head_cpu[pos:pos + sb] = list(sbuf.head_cpu)
        any_w = any(h != 0 for h in sbuf.head_cpu)
        copy_l = buf.M_cap if any_w else (max(sbuf.lengths_cpu) if sb > 0 else 0)
        if copy_l > 0:
            for f in buf.TENSOR_FIELDS:
                getattr(buf, f)[pos:pos + sb, :copy_l] = getattr(sbuf, f)[:, :copy_l]
        for i in range(sb):
            buf.phases[pos + i] = list(sbuf.phases[i])
            buf.vers[pos + i] = list(sbuf.vers[i])
            buf.view_ids[pos + i] = list(sbuf.view_ids[i])
        pos += sb

    pool = _new_shadow_pool()
    sh_subs, sh_parents = [], []
    offset = 0
    for s in states:
        sp = s['shadow_pool']
        if sp['sub_state'] is not None:
            sh_subs.append(sp['sub_state'])
            sh_parents.extend([offset + pb for pb in sp['parent_b']])
        offset += s['B']
    if sh_subs:
        pool['parent_b'] = sh_parents
        pool['sub_state'] = _concat_batched_states(sh_subs)

    return {
        'B': B_tot,
        'roots': [r for s in states for r in s['roots']],
        'families': [f for s in states for f in s['families']],
        'cfgs': [c for s in states for c in s['cfgs']],
        'cfg0': s0['cfg0'],
        'device': dev,
        'dtype': dt,
        'theta': {k: torch.cat([s['theta'][k].detach() for s in states], dim=0).requires_grad_(True) for k in s0['theta']},
        'eta': {k: torch.cat([s['eta'][k].detach() for s in states], dim=0).requires_grad_(True) for k in s0['eta']},
        'zeta': {k: torch.cat([s['zeta'][k].detach() for s in states], dim=0).requires_grad_(True) for k in s0['zeta']},
        'v_theta': {k: torch.cat([s['v_theta'][k].detach() for s in states], dim=0) for k in s0['v_theta']},
        'adam_eta': {
            k: (torch.cat([s['adam_eta'][k][0] for s in states], dim=0),
                torch.cat([s['adam_eta'][k][1].detach() for s in states], dim=0),
                torch.cat([s['adam_eta'][k][2].detach() for s in states], dim=0))
            for k in s0['adam_eta']
        },
        'adam_zeta': {
            k: (torch.cat([s['adam_zeta'][k][0] for s in states], dim=0),
                torch.cat([s['adam_zeta'][k][1].detach() for s in states], dim=0),
                torch.cat([s['adam_zeta'][k][2].detach() for s in states], dim=0))
            for k in s0['adam_zeta']
        },
        'u': torch.cat([s['u'].detach() for s in states], dim=0),
        'c': torch.cat([s['c'].detach() for s in states], dim=0),
        'boundary_o': [x for s in states for x in s['boundary_o']],
        'boundary_i': [x for s in states for x in s['boundary_i']],
        'boundary_a': torch.cat([s['boundary_a'].detach() for s in states], dim=0),
        'boundary_m': torch.cat([s['boundary_m'].detach() for s in states], dim=0),
        'mep_buf': buf,
        'own_anchors': [x for s in states for x in s['own_anchors']],
        'slots': [x for s in states for x in s['slots']],
        'next_creation_id': [x for s in states for x in s['next_creation_id']],
        'total_spawns': [x for s in states for x in s['total_spawns']],
        'cum_theta_disp': [x for s in states for x in s['cum_theta_disp']],
        'last_g_hold_map': [x for s in states for x in s['last_g_hold_map']],
        'shadow_pool': pool,
        'shadow_remaining': [x for s in states for x in s['shadow_remaining']],
        'shadow_action_meta': [x for s in states for x in s['shadow_action_meta']],
        'shadow_live_losses': [x for s in states for x in s['shadow_live_losses']],
        'shadow_keep_losses': [x for s in states for x in s['shadow_keep_losses']],
        'zeta_baseline': [x for s in states for x in s['zeta_baseline']],
        'j': [x for s in states for x in s['j']],
        'outer_count': [x for s in states for x in s['outer_count']],
        'worlds': [x for s in states for x in s['worlds']],
        'logs': [x for s in states for x in s['logs']],
        '_slot_meta': None,
        '_slot_meta_dirty': True,
        '_witness_pack': None,
        '_witness_dirty': True,
    }


def _epistemic_summary_vec_batched_one(state: Dict[str, Any], b: int, last_B_loss: float) -> torch.Tensor:
    dev, dt = state['device'], state['dtype']
    slots = state['slots'][b]
    n_live = sum(1 for s in slots if s.status == 'LIVE')
    n_hold = sum(1 for s in slots if s.status == 'HOLD')
    max_mature = max((s.mature_blocks for s in slots if s.status == 'HOLD'), default=0)
    max_b_gain = max((sum(s.recent_b_gains[-3:]) / max(1, len(s.recent_b_gains[-3:]))
                      for s in slots if s.status == 'HOLD'), default=0.0)
    ghm = state['last_g_hold_map'][b]
    g_mean = sum(ghm.values()) / max(1, len(ghm))
    c_tail = state['c'][b, -4:].detach().cpu().tolist()
    return torch.tensor([
        math.log1p(max(0.0, last_B_loss)),
        n_live / N_SLOTS_MAX,
        n_hold / N_SLOTS_MAX,
        state['mep_buf'].lengths_cpu[b] / max(1, state['cfgs'][b].M_cap),
        min(max_mature / 5.0, 1.0),
        max(-1.0, min(1.0, max_b_gain * 5.0)),
        g_mean,
        min(state['j'][b] / 50.0, 1.0),
        float(c_tail[0]), float(c_tail[1]), float(c_tail[2]), float(c_tail[3]),
    ], device=dev, dtype=dt)


def _valid_struct_mask_batched_one(state: Dict[str, Any], b: int):
    cfg = state['cfgs'][b]
    slots = state['slots'][b]
    mask = torch.zeros(len(STRUCT_ACTION_NAMES), dtype=torch.bool)
    mask[0] = True
    mep_len = state['mep_buf'].lengths_cpu[b]
    if any(s.status == 'EMPTY' for s in slots) and mep_len >= cfg.K_seed:
        mask[1] = True
    dummy_st = {'total_spawns': state['total_spawns'][b]}
    promotable, retirable = [], []
    for s in slots:
        if s.status == 'HOLD':
            elig = evaluate_hold_promotion_eligibility(s, dummy_st, cfg)
            if elig['eligible']:
                promotable.append(s)
            elif s.mature_blocks >= cfg.hold_max_fail_blocks and elig['mean_recent_gain'] <= 0.0:
                retirable.append(s)
    if promotable:
        mask[2] = True
    live_slots = [s for s in slots if s.status == 'LIVE']
    if len(live_slots) >= 1 and any(any(w['mask'] < 0.5 for w in s.witnesses) for s in live_slots):
        mask[3] = True
    if retirable:
        mask[4] = True
    mask[5] = False
    return mask, promotable, retirable


def _measure_witness_retention_batch(state: Dict[str, Any], indices: Sequence[int]) -> Dict[int, float]:
    """Measures witness retention loss for selected lifetimes without slicing the entire state."""
    meta = get_cached_slot_meta(state)
    if not meta.any_live:
        return {b: 0.0 for b in indices}
    wp = get_cached_witness_pack(state, meta)
    if wp is None:
        return {b: 0.0 for b in indices}
    sm, sk, hm = state['mep_buf'].get_slots_m_view(state['j'])
    me = torch.tensor([c.enable_memory for c in state['cfgs']], device=state['device'], dtype=torch.bool)
    with torch.enable_grad():
        vals = valid_domain_masked_gauge_loss_batched(
            detached_dict_b(state['theta'], grad=False), state['slots'], meta,
            sm, sk, hm, me, state['cfg0'], witness_pack=wp,
        ).detach().cpu().tolist()
    return {b: float(vals[b]) for b in indices}


def _count_params_single(state: Dict[str, Any], b: int) -> Dict[str, int]:
    th, et, ze = state['theta'], state['eta'], state['zeta']
    theta_base = sum(v[b].numel() for k, v in th.items() if not k.startswith(OP_BANK_PREFIX))
    theta_slot0 = sum(v[b, 0].numel() for k, v in th.items() if k.startswith(OP_BANK_PREFIX))
    theta_slots_total = theta_slot0 * N_SLOTS_MAX
    n_act = sum(1 for s in state['slots'][b] if s.status in ('LIVE', 'HOLD'))
    eta_hyper = sum(v[b].numel() for k, v in et.items() if k.startswith(('seed_enc', 'hyper_')))
    eta_scratchpad = sum(v[b].numel() for k, v in et.items() if k.startswith('op_'))
    eta_gcmp = sum(v[b].numel() for k, v in et.items() if k.startswith('gcmp_'))
    eta_total = sum(v[b].numel() for v in et.values())
    zeta_total = sum(v[b].numel() for v in ze.values())
    return {
        'meta_profile': state['cfgs'][b].meta_profile,
        'theta_base': theta_base,
        'theta_single_slot': theta_slot0,
        'theta_slots_all_6': theta_slots_total,
        'theta_active_now': theta_base + theta_slot0 * n_act,
        'eta_total': eta_total,
        'eta_hyper_H': eta_hyper,
        'eta_scratchpad': eta_scratchpad,
        'eta_gcmp': eta_gcmp,
        'zeta_total': zeta_total,
        'grand_total_upper_bound': theta_base + theta_slots_total + eta_total + zeta_total,
    }


def _estimate_flops_single(state: Dict[str, Any], b: int) -> Dict[str, int]:
    th = state['theta']
    base_macs = sum(
        v[b].numel() for k, v in th.items()
        if (not k.startswith(OP_BANK_PREFIX)) and k.endswith(('.weight', '.weight_ih', '.weight_hh'))
    )
    slot_macs = sum(
        v[b, 0].numel() for k, v in th.items()
        if k.startswith(OP_BANK_PREFIX) and k.endswith('.weight')
    )
    slots = state['slots'][b]
    live = [s for s in slots if s.status == 'LIVE']
    hold = [s for s in slots if s.status == 'HOLD']
    live_by_id = {s.slot_id: s for s in live}
    cfg = state['cfgs'][b]

    def _rec_calls(sl: OperatorSlot, depth: int = 0) -> int:
        if depth >= 4:
            return 1
        cnt = 1
        if cfg.use_subroutine_call:
            for pid, pcid in zip(sl.callable_parents, sl.callable_parent_cids):
                ps = live_by_id.get(pid)
                if ps is not None and ps.creation_id == pcid:
                    cnt += _rec_calls(ps, depth + 1)
        return cnt

    total_inv = sum(_rec_calls(s) for s in live) + sum(_rec_calls(s) for s in hold)
    return {
        'base_step_macs': int(base_macs),
        'single_op_macs': int(slot_macs),
        'total_op_invocations_per_step': int(total_inv),
        'total_step_macs': int(base_macs + total_inv * slot_macs),
    }


# =============================================================================
# UNIFIED R6 OMEGA_BLOCK ENGINE (PERSISTENT SHADOW POOL + PER-ELEMENT P17)
# =============================================================================
def omega_block_batched(
    state: Dict[str, Any],
    diagnostics: bool = True,
    override_meta_slots: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    override_basis_mode: Union[str, Sequence[str]] = 'normal',
    meta_mem_blocked_b: Optional[torch.Tensor] = None,
    forced_struct_actions: Optional[List[Optional[str]]] = None,
    external_stream: Optional[Dict[str, Any]] = None,
    disable_struct_policy: bool = False,
    compute_param_hashes: bool = False,
) -> List[Dict[str, Any]]:
    t0 = time.perf_counter()
    B = state['B']
    cfg0: OmegaConfig = state['cfg0']
    dev, dt = state['device'], state['dtype']
    j_list = list(state['j'])

    mem_enabled_b = torch.tensor([c.enable_memory for c in state['cfgs']], device=dev, dtype=torch.bool)
    lam_lat_b = torch.tensor([float(c.lam_lat) for c in state['cfgs']], device=dev, dtype=dt)

    meta = get_cached_slot_meta(state)
    witness_pack = get_cached_witness_pack(state, meta)
    slots_m, slots_mask, has_mem = state['mep_buf'].get_slots_m_view(j_list)
    g_entry = torch.zeros((B, N_SLOTS_MAX), device=dev, dtype=dt)
    if meta.any_hold:
        for b in range(B):
            for sid in meta.hold_order[b]:
                g_entry[b, sid] = float(state['last_g_hold_map'][b].get(sid, 0.05))

    entry_o = [list(x) for x in state['boundary_o']]
    entry_i = list(state['boundary_i'])
    entry_a = state['boundary_a'].detach().clone()
    entry_m = state['boundary_m'].detach().clone()

    p_vers = batched_param_hashes(state['theta'], B, is_theta=True) if compute_param_hashes else [f'b{j_list[b]}:A' for b in range(B)]
    view_ids_list = [() for _ in range(B)]

    # 1. PHASE A COLLECTION
    ext_A = None if external_stream is None else external_stream['A']
    ext_A_meta = None if external_stream is None else external_stream['A_meta']
    A_trace, pending_A, _, ce_A = collect_phase_batched(
        state['theta'], state['slots'], meta, g_entry,
        slots_m, slots_mask, has_mem, mem_enabled_b, view_ids_list,
        state['worlds'], entry_o, entry_i, entry_a, entry_m,
        cfg0.A_len, 'A', j_list, p_vers, cfg0, state['cum_theta_disp'],
        external_trace=ext_A, external_meta=ext_A_meta,
    )
    ref = build_reference_A_batched(
        detached_dict_b(state['theta'], grad=False), A_trace, entry_a, entry_m,
        slots_m, slots_mask, has_mem, mem_enabled_b, state['slots'], meta, g_entry, cfg0,
        reuse_zmr=True,
    )
    parity_A_vec = (ref['pred_1step'] - A_trace['pred_1step']).abs().amax(dim=(1, 2))

    # 2. INNER LOOP (EXACT K-STEP HIGHER-ORDER AUTOGRAD)
    has_any_lat = bool((lam_lat_b > 0).any())
    do_meta_grad = cfg0.update_eta and (not cfg0.fixed_target_only) and (has_any_lat or cfg0.gcmp_mode == 'learned_gcmp')
    theta_K, v_K, u_K, g_B, inner_rows_gpu, reattached, hyper_active = inner_unroll_batched(
        state['theta'], state['v_theta'], state['eta'], state['u'], state['c'],
        A_trace, entry_a, entry_m, slots_m, slots_mask, has_mem, mem_enabled_b, lam_lat_b,
        state['slots'], meta, ref, cfg0,
        create_graph=do_meta_grad,
        override_meta_slots=override_meta_slots,
        override_basis_mode=override_basis_mode,
        meta_mem_blocked_b=meta_mem_blocked_b,
        witness_pack=witness_pack,
        diagnostics=diagnostics,
    )
    assert bool(torch.stack([torch.isfinite(vv).all() for vv in theta_K.values()]).all()), "Non-finite theta_K!"
    theta_K_det = detached_dict_b(theta_K, grad=False)
    g_B_det = g_B.detach()

    # 3. PHASE B COLLECTION
    with torch.no_grad():
        (B_ent_o, B_ent_i, B_ent_a, B_ent_m), post_A_zmr = refresh_A_boundary_batched(
            theta_K_det, A_trace, entry_a, entry_m, slots_m, slots_mask, has_mem, mem_enabled_b, cfg0,
            return_full_zmr=True,
        )
    p_vers_B = batched_param_hashes(theta_K_det, B, is_theta=True) if compute_param_hashes else [f'b{j_list[b]}:B' for b in range(B)]
    ext_B = None if external_stream is None else external_stream['B']
    ext_B_meta = None if external_stream is None else external_stream['B_meta']
    B_trace, pending_B, (end_B_o, end_B_i, end_B_a, end_B_m), ce_B = collect_phase_batched(
        theta_K_det, state['slots'], meta, g_B_det,
        slots_m, slots_mask, has_mem, mem_enabled_b, view_ids_list,
        state['worlds'], B_ent_o, B_ent_i, B_ent_a, B_ent_m,
        cfg0.B_len, 'B', j_list, p_vers_B, cfg0, state['cum_theta_disp'],
        external_trace=ext_B, external_meta=ext_B_meta,
    )

    # 4. DIFFERENTIABLE B REPLAY & EXACT OUTER META-UPDATE
    pre_m_for_B = B_ent_m if not do_meta_grad else None
    L_B_fresh, p1_B, qB_fresh, nll_B_elem = score_B_multi_horizon_batched(
        theta_K, A_trace['obs_t'], A_trace['ints_t'], A_trace['acts_t'],
        B_trace['obs_t'], B_trace['ints_t'], B_trace['acts_t'],
        entry_a, entry_m, slots_m, slots_mask, has_mem, mem_enabled_b, meta, g_B, cfg0,
        pre_B_entry_m=pre_m_for_B,
    )
    parity_B_vec = (p1_B.detach() - B_trace['pred_1step']).abs().amax(dim=(1, 2))

    # Per-Hold-slot independent B gain
    with torch.no_grad():
        if meta.any_hold:
            k_is_h4 = (qB_fresh['k'] == HORIZONS.index(4))
            L_B_h4 = nll_B_elem[:, k_is_h4].mean(dim=-1)
            zmr_B_det = (qB_fresh['z'].detach(), qB_fresh['m'].detach(), qB_fresh['r'].detach())
            for h_rk in range(meta.max_n_hold):
                b_has = [b for b in range(B) if h_rk < len(meta.hold_order[b])]
                if not b_has:
                    continue
                g_zero = g_B_det.clone()
                for b in b_has:
                    g_zero[b, meta.hold_order[b][h_rk]] = 0.0
                q_noc = forward_pairs_batched(
                    theta_K_det, B_trace['obs_t'], B_trace['ints_t'], B_trace['acts_t'],
                    B_ent_a, B_ent_m, slots_m, slots_mask, has_mem, mem_enabled_b,
                    meta, g_zero, cfg0, pre_zmr=zmr_B_det, need_step1_outputs=False,
                )
                nll_noc = obs_nll_per_elem_batched(q_noc['obs_pred'], q_noc['y_vec'], q_noc['y_int'], cfg0)
                L_no_c = nll_noc.mean(dim=-1)
                L_no_c_h4 = nll_noc[:, k_is_h4].mean(dim=-1)
                dt_vec = (L_no_c - L_B_fresh.detach()).cpu().tolist()
                dh4_vec = (L_no_c_h4 - L_B_h4).cpu().tolist()
                for b in b_has:
                    sl = state['slots'][b][meta.hold_order[b][h_rk]]
                    cfg_b = state['cfgs'][b]
                    d_t = float(dt_vec[b])
                    d_h4 = float(dh4_vec[b])
                    ep_b = int(B_trace['episodes'][b])
                    sl.recent_b_gains.append(d_t)
                    sl.recent_h4_gains.append(d_h4)
                    sl.episode_gains.setdefault(ep_b, []).append(d_t)
                    y_clip = max(-1.0, min(1.0, d_t / max(1e-6, cfg_b.avpe_clip_c)))
                    sl.avpe_wealth = min(1e9, sl.avpe_wealth * (1.0 + cfg_b.avpe_eta_bet * y_clip))
                    sl.avpe_steps += 1
                    sl.mature_blocks += 1

    # C2 Replay Anchor loss
    L_B_anchor = L_B_fresh.new_zeros(B)
    if cfg0.use_C2_replay:
        anc_b = [b for b in range(B) if len(state['own_anchors'][b]) > 0]
        if anc_b:
            ancs = [state['own_anchors'][b][-1] for b in anc_b]
            anc_A_obs = torch.stack([a['A_obs_t'] for a in ancs], dim=0)
            anc_A_int = torch.stack([a['A_ints_t'] for a in ancs], dim=0)
            anc_A_act = torch.stack([a['A_acts_t'] for a in ancs], dim=0)
            anc_B_obs = torch.stack([a['B_obs_t'] for a in ancs], dim=0)
            anc_B_int = torch.stack([a['B_ints_t'] for a in ancs], dim=0)
            anc_B_act = torch.stack([a['B_acts_t'] for a in ancs], dim=0)
            anc_ea = torch.tensor([[a['entry_a']] for a in ancs], device=dev, dtype=dt)
            anc_em = torch.stack([a['entry_m'] for a in ancs], dim=0)
            max_sn = max((a['M_ep_snap_m'].shape[0] for a in ancs), default=0)
            anc_sm = torch.zeros((len(anc_b), max_sn, D_MEM), device=dev, dtype=dt)
            anc_msk = torch.zeros((len(anc_b), max_sn), device=dev, dtype=torch.bool)
            for idx_a, a in enumerate(ancs):
                la = a['M_ep_snap_m'].shape[0]
                if la > 0:
                    anc_sm[idx_a, :la] = a['M_ep_snap_m']
                    anc_msk[idx_a, :la] = True
            anc_hm = anc_msk.any(dim=1)
            if len(anc_b) == B:
                L_B_anchor, _, _, _ = score_B_multi_horizon_batched(
                    theta_K, anc_A_obs, anc_A_int, anc_A_act, anc_B_obs, anc_B_int, anc_B_act,
                    anc_ea, anc_em, anc_sm, anc_msk, anc_hm, mem_enabled_b, meta, g_B, cfg0,
                )
            else:
                idx_at = torch.tensor(anc_b, device=dev, dtype=torch.long)
                th_sub = {k: v[idx_at] for k, v in theta_K.items()}
                meta_sub = build_slot_meta([state['slots'][i] for i in anc_b], dev, dt)
                L_sub, _, _, _ = score_B_multi_horizon_batched(
                    th_sub, anc_A_obs, anc_A_int, anc_A_act, anc_B_obs, anc_B_int, anc_B_act,
                    anc_ea, anc_em, anc_sm, anc_msk, anc_hm, mem_enabled_b[idx_at], meta_sub, g_B[idx_at], cfg0,
                )
                L_B_anchor = L_B_anchor.index_add(0, idx_at, L_sub)

    if meta.any_hold:
        n_hold_f = meta.is_hold.sum(dim=-1).to(dtype=dt)
        has_hold_f = (n_hold_f > 0).to(dtype=dt)
        gate_pen = cfg0.lam_gate_l1 * ((g_B * meta.is_hold.to(dtype=dt)).sum(dim=-1) / n_hold_f.clamp_min(1.0)) * has_hold_f
    else:
        gate_pen = L_B_fresh.new_zeros(B)
    L_outer = L_B_fresh + cfg0.lam_anchor_rep * L_B_anchor + gate_pen

    mg_norm_t = torch.zeros(B, device=dev, dtype=dt)
    mg_hyper_t = torch.zeros(B, device=dev, dtype=dt)
    mg_gcmp_t = torch.zeros(B, device=dev, dtype=dt)
    eta_step_t = torch.zeros(B, device=dev, dtype=dt)
    if do_meta_grad:
        modes_b = _resolve_basis_modes(override_basis_mode, B)
        not_blocked_b = torch.tensor([m != 'blocked' for m in modes_b], device=dev, dtype=torch.bool)
        eff_meta_mem = (has_mem & mem_enabled_b) if override_meta_slots is None else (override_meta_slots[2] & mem_enabled_b)
        if meta_mem_blocked_b is not None:
            eff_meta_mem = eff_meta_mem & (~meta_mem_blocked_b)
        has_live_b = meta.is_live.any(dim=1) & not_blocked_b
        has_hold_b = meta.is_hold.any(dim=1)
        has_lat_b = lam_lat_b > 0

        any_mm = bool((eff_meta_mem & has_lat_b).any())
        any_op_meta = bool((has_live_b & has_lat_b).any()) and cfg0.use_meta_basis
        any_gate = bool((has_hold_b & has_lat_b).any())
        any_hyp = bool(hyper_active.any())
        any_gcmp = (cfg0.gcmp_mode == 'learned_gcmp') and bool(has_lat_b.any())

        active_eta_keys = []
        eta_masks: Dict[str, torch.Tensor] = {}
        all_lat = bool(has_lat_b.all())
        for k in state['eta']:
            if k.startswith(('q_ep.', 'k_ep.', 'v_ep.')):
                if any_mm:
                    active_eta_keys.append(k)
                    m_k = eff_meta_mem & has_lat_b
                    if not bool(m_k.all()):
                        eta_masks[k] = m_k
            elif k.startswith('op_'):
                if any_op_meta:
                    active_eta_keys.append(k)
                    m_k = has_live_b & has_lat_b
                    if not bool(m_k.all()):
                        eta_masks[k] = m_k
            elif k.startswith(('gate_head.', 'gate_bias_0')):
                if any_gate:
                    active_eta_keys.append(k)
                    m_k = has_hold_b & has_lat_b
                    if not bool(m_k.all()):
                        eta_masks[k] = m_k
            elif k.startswith(('seed_enc.', 'hyper_')):
                if any_hyp:
                    active_eta_keys.append(k)
                    if not bool(hyper_active.all()):
                        eta_masks[k] = hyper_active
            elif k.startswith('gcmp_'):
                if any_gcmp:
                    active_eta_keys.append(k)
                    if not all_lat:
                        eta_masks[k] = has_lat_b
            else:
                active_eta_keys.append(k)
                if not all_lat:
                    eta_masks[k] = has_lat_b

        mg = grads_dict_b(L_outer, state['eta'], active_keys=active_eta_keys)
        non_none_mg = [vv for vv in mg.values() if vv is not None]
        if non_none_mg:
            assert bool(torch.stack([torch.isfinite(vv).all() for vv in non_none_mg]).all()), "Non-finite meta grad!"

        mg_norm_t = batched_grad_norm(mg, B, dev, dt, eta_masks)
        if any_hyp:
            mg_hyper_t = batched_grad_norm({k: v for k, v in mg.items() if k.startswith(('seed_enc', 'hyper_'))}, B, dev, dt, eta_masks)
        if any_gcmp:
            mg_gcmp_t = batched_grad_norm({k: v for k, v in mg.items() if k.startswith('gcmp_')}, B, dev, dt, eta_masks)
        state['eta'], state['adam_eta'], eta_step_t = batched_adam_none_freeze(
            state['eta'], state['adam_eta'], mg, B=B, active_masks=eta_masks, lr=cfg0.lr_eta,
        )
        for b in range(B):
            state['outer_count'][b] += 1

    # 5. COMMIT PARAMETERS, SUMMARY c, RING M_EP & GPU OWN ANCHORS
    with torch.no_grad():
        post_A = forward_pairs_batched(
            theta_K_det, A_trace['obs_t'], A_trace['ints_t'], A_trace['acts_t'],
            entry_a, entry_m, slots_m, slots_mask, has_mem, mem_enabled_b,
            meta, g_B_det, cfg0, pre_zmr=post_A_zmr, need_step1_outputs=False,
        )
        A_pre = obs_nll_batched(ref['obs_pred'], ref['y_vec'], ref['y_int'], cfg0)
        A_post = obs_nll_batched(post_A['obs_pred'], post_A['y_vec'], post_A['y_int'], cfg0)
        th_diff = {k: theta_K_det[k] - state['theta'][k] for k in state['theta']}
        th_disp_t = batched_grad_norm(th_diff, B, dev, dt)
        base_disp_t = batched_grad_norm({k: v for k, v in th_diff.items() if not k.startswith(OP_BANK_PREFIX)}, B, dev, dt)

        n_live_f = meta.is_live.sum(dim=1).to(dtype=dt)
        n_hold_f = meta.is_hold.sum(dim=1).to(dtype=dt)
        state['c'] = torch.cat([
            ref['z'].mean(dim=1),
            ref['m'].mean(dim=1),
            torch.log1p(torch.stack([
                A_pre.clamp_min(0), A_post.clamp_min(0), L_B_fresh.detach().clamp_min(0),
                th_disp_t, n_live_f, n_hold_f,
            ], dim=-1)),
        ], dim=-1).detach()

        scalar_pack = torch.stack([
            parity_A_vec, parity_B_vec, A_pre, A_post, L_B_fresh.detach(),
            th_disp_t, base_disp_t, mg_norm_t, eta_step_t, mg_hyper_t, mg_gcmp_t,
        ], dim=0).cpu().tolist()
        pA_list, pB_list, Apre_list, Apost_list, LB_list, thd_list, based_list, mgn_list, etas_list, mgh_list, mgg_list = scalar_pack

        assert max(pA_list) < 3e-5, f"Phase A parity violated: {max(pA_list)}"
        assert max(pB_list) < 3e-5, f"Phase B parity violated: {max(pB_list)}"

        g_B_cpu = g_B_det.cpu().tolist() if meta.any_hold else None
        inner_keys = list(inner_rows_gpu[0].keys())
        inner_stacked = torch.stack(
            [torch.stack([step_d[k] for k in inner_keys], dim=0) for step_d in inner_rows_gpu], dim=0
        ).cpu().tolist()

    any_ce = False
    for b in range(B):
        state['cum_theta_disp'][b] = float(state['cum_theta_disp'][b]) + float(based_list[b])
        if meta.any_hold:
            for sid in meta.hold_order[b]:
                sl = state['slots'][b][sid]
                if sl.birth_spec is not None:
                    sl.birth_spec['pending_meta_credit'] = False
                state['last_g_hold_map'][b][sid] = float(g_B_cpu[b][sid])
        if ce_A[b] or ce_B[b]:
            apply_real_counterexamples_to_witnesses({'slots': state['slots'][b]}, ce_A[b] + ce_B[b], state['cfgs'][b])
            any_ce = True
    if any_ce:
        state['_witness_dirty'] = True
        state['_witness_pack'] = None

    snap_m_all, snap_mask_all = state['mep_buf'].snapshot_last_k_m(32)
    state['mep_buf'].append_records_batched(pending_A)
    state['mep_buf'].append_records_batched(pending_B)

    entry_a_cpu = entry_a.squeeze(-1).detach().cpu().tolist()
    for b in range(B):
        valid_sn = snap_m_all[b, snap_mask_all[b]].clone() if snap_m_all.shape[1] > 0 else torch.zeros((0, D_MEM), device=dev, dtype=dt)
        anc_item = {
            'A_obs_t': A_trace['obs_t'][b].detach(),
            'A_ints_t': A_trace['ints_t'][b].detach(),
            'A_acts_t': A_trace['acts_t'][b].detach(),
            'B_obs_t': B_trace['obs_t'][b].detach(),
            'B_ints_t': B_trace['ints_t'][b].detach(),
            'B_acts_t': B_trace['acts_t'][b].detach(),
            'entry_o': list(entry_o[b]),
            'entry_i': int(entry_i[b]),
            'entry_a': float(entry_a_cpu[b]),
            'entry_m': entry_m[b].detach(),
            'M_ep_snap_m': valid_sn,
            'A_raw': {'obs_vecs': A_trace['obs_vecs'][b], 'obs_ints': A_trace['obs_ints'][b], 'acts': A_trace['acts'][b],
                      'clock_start': A_trace['clock_starts'][b], 'episode': A_trace['episodes'][b], 'local_start': A_trace['local_starts'][b]},
            'B_raw': {'obs_vecs': B_trace['obs_vecs'][b], 'obs_ints': B_trace['obs_ints'][b], 'acts': B_trace['acts'][b],
                      'clock_start': B_trace['clock_starts'][b], 'episode': B_trace['episodes'][b], 'local_start': B_trace['local_starts'][b]},
        }
        state['own_anchors'][b] = (state['own_anchors'][b] + [anc_item])[-2:]

    state['theta'] = detached_dict_b(theta_K, grad=True)
    state['v_theta'] = detached_dict_b(v_K, grad=False)
    state['u'] = u_K.detach().clone()
    state['boundary_o'] = end_B_o
    state['boundary_i'] = end_B_i
    state['boundary_a'] = end_B_a
    state['boundary_m'] = end_B_m
    for b in range(B):
        state['j'][b] += 1

    did_resets = [False] * B
    reset_obs_list: List[Optional[Tuple[List[float], int]]] = [None] * B
    if external_stream is not None:
        for b in range(B):
            if external_stream['did_resets'][b]:
                did_resets[b] = True
                ro, ri = external_stream['reset_obs'][b]
                state['boundary_o'][b] = list(ro)
                state['boundary_i'][b] = int(ri)
                state['boundary_a'][b].zero_()
                state['boundary_m'][b].zero_()
    else:
        for b in range(B):
            w_b = state['worlds'][b]
            if w_b is not None and w_b.is_episode_end():
                o_r, i_r = w_b.reset()
                reset_obs_list[b] = (list(o_r), int(i_r))
                state['boundary_o'][b] = list(o_r)
                state['boundary_i'][b] = int(i_r)
                state['boundary_a'][b].zero_()
                state['boundary_m'][b].zero_()
                did_resets[b] = True

    # 6. PERSISTENT COMPACT GPU SHADOW POOL STEP (ZERO PER-BLOCK CONCAT/SLICE!)
    zeta_grad_norms = [0.0] * B
    shadow_reward_infos: List[Optional[Dict[str, Any]]] = [None] * B
    pool = state['shadow_pool']
    if (not disable_struct_policy) and pool['sub_state'] is not None:
        sh_active_b = list(pool['parent_b'])
        sh_batch = pool['sub_state']
        sh_stream = {
            'A': {
                'obs_vecs': [A_trace['obs_vecs'][b] for b in sh_active_b],
                'obs_ints': [A_trace['obs_ints'][b] for b in sh_active_b],
                'acts': [A_trace['acts'][b] for b in sh_active_b],
            },
            'B': {
                'obs_vecs': [B_trace['obs_vecs'][b] for b in sh_active_b],
                'obs_ints': [B_trace['obs_ints'][b] for b in sh_active_b],
                'acts': [B_trace['acts'][b] for b in sh_active_b],
            },
            'A_meta': {
                'clock_starts': [A_trace['clock_starts'][b] for b in sh_active_b],
                'episodes': [A_trace['episodes'][b] for b in sh_active_b],
                'local_starts': [A_trace['local_starts'][b] for b in sh_active_b],
            },
            'B_meta': {
                'clock_starts': [B_trace['clock_starts'][b] for b in sh_active_b],
                'episodes': [B_trace['episodes'][b] for b in sh_active_b],
                'local_starts': [B_trace['local_starts'][b] for b in sh_active_b],
            },
            'did_resets': [did_resets[b] for b in sh_active_b],
            'reset_obs': [reset_obs_list[b] for b in sh_active_b],
        }
        sh_rows = omega_block_batched(
            sh_batch, diagnostics=False, external_stream=sh_stream, disable_struct_policy=True,
            compute_param_hashes=compute_param_hashes,
        )
        finished_pairs: List[Tuple[int, int]] = []  # (parent_b, idx_in_pool)
        for idx_s, b in enumerate(sh_active_b):
            state['shadow_live_losses'][b].append(float(LB_list[b]))
            state['shadow_keep_losses'][b].append(float(sh_rows[idx_s]['B_loss']))
            state['shadow_remaining'][b] -= 1
            if state['shadow_remaining'][b] == 0:
                finished_pairs.append((b, idx_s))

        if finished_pairs:
            fin_bs = [p[0] for p in finished_pairs]
            fin_sh_idxs = [p[1] for p in finished_pairs]
            w_live_map = _measure_witness_retention_batch(state, fin_bs)
            w_sh_map = _measure_witness_retention_batch(sh_batch, fin_sh_idxs)

            zeta_loss = torch.zeros(B, device=dev, dtype=dt)
            zeta_act = torch.zeros(B, device=dev, dtype=torch.bool)
            for b, idx_s in finished_pairs:
                cfg_b = state['cfgs'][b]
                mean_gain = (sum(state['shadow_keep_losses'][b]) - sum(state['shadow_live_losses'][b])) / len(state['shadow_live_losses'][b])
                p_live = _count_params_single(state, b)
                p_sh = _count_params_single(sh_batch, idx_s)
                dp_ratio = (p_live['theta_active_now'] - p_sh['theta_active_now']) / max(1.0, float(p_live['theta_base']))
                f_live = _estimate_flops_single(state, b)
                f_sh = _estimate_flops_single(sh_batch, idx_s)
                df_ratio = (f_live['total_step_macs'] - f_sh['total_step_macs']) / max(1.0, float(f_live['base_step_macs']))
                witness_drop = max(0.0, w_live_map[b] - w_sh_map[idx_s])

                R_struct = (mean_gain
                            - cfg_b.lam_param_cost * dp_ratio
                            - cfg_b.lam_flops_cost * df_ratio
                            - cfg_b.lam_ret_cost * witness_drop)
                adv = R_struct - state['zeta_baseline'][b]
                state['zeta_baseline'][b] = 0.9 * state['zeta_baseline'][b] + 0.1 * R_struct

                s_vec = state['shadow_action_meta'][b]['summary'].to(dev, dt)
                a_idx = state['shadow_action_meta'][b]['action_idx']
                a_mask = state['shadow_action_meta'][b]['mask'].to(dev)
                logits = F.linear(
                    torch.tanh(F.linear(s_vec, state['zeta']['z_fc1.weight'][b], state['zeta']['z_fc1.bias'][b])),
                    state['zeta']['z_fc2.weight'][b], state['zeta']['z_fc2.bias'][b],
                ).masked_fill(~a_mask, -1e9)
                logp_d = F.log_softmax(logits, dim=-1)[a_idx]
                zeta_loss = zeta_loss + F.one_hot(torch.tensor(b, device=dev), B).to(dt) * (-adv * logp_d)
                zeta_act[b] = True

                shadow_reward_infos[b] = {
                    'action': state['shadow_action_meta'][b]['action_name'],
                    'mean_gain': round(mean_gain, 6),
                    'delta_param_ratio': round(dp_ratio, 6),
                    'delta_flops_ratio': round(df_ratio, 6),
                    'witness_drop': round(witness_drop, 6),
                    'R_struct': round(R_struct, 6),
                }
                state['shadow_action_meta'][b] = None

            remove_shadows_from_pool(state, fin_bs)
            gz = grads_dict_b(zeta_loss, state['zeta'])
            z_masks = {k: zeta_act for k in state['zeta']}
            zgn_t = batched_grad_norm(gz, B, dev, dt, z_masks).cpu().tolist()
            state['zeta'], state['adam_zeta'], _ = batched_adam_none_freeze(
                state['zeta'], state['adam_zeta'], gz, B=B, active_masks=z_masks, lr=cfg0.lr_zeta,
            )
            for b in fin_bs:
                zeta_grad_norms[b] = float(zgn_t[b])

    # 7. MESO STRUCTURAL LIFECYCLE ACTIONS
    active_sh_set = set(pool['parent_b'])
    struct_events: List[Dict[str, Any]] = [
        {'action': 'COOLDOWN' if (b in active_sh_set) else 'KEEP'}
        for b in range(B)
    ]
    new_shadow_pairs: List[Tuple[int, Dict[str, Any]]] = []
    if not disable_struct_policy:
        for b in range(B):
            cfg_b = state['cfgs'][b]
            forced_act = None if forced_struct_actions is None else forced_struct_actions[b]
            if (b not in active_sh_set) and cfg_b.enable_shadow_policy and ((j_list[b] + 1) >= cfg_b.warmup_blocks or forced_act is not None):
                s_vec = _epistemic_summary_vec_batched_one(state, b, float(LB_list[b]))
                a_mask, promotable, retirable = _valid_struct_mask_batched_one(state, b)
                dummy_st = {'total_spawns': state['total_spawns'][b]}
                promo_eval_info = [
                    {'slot_id': s_h.slot_id, **evaluate_hold_promotion_eligibility(s_h, dummy_st, cfg_b)}
                    for s_h in state['slots'][b] if s_h.status == 'HOLD'
                ]
                with torch.no_grad():
                    logits = F.linear(
                        torch.tanh(F.linear(s_vec, state['zeta']['z_fc1.weight'][b], state['zeta']['z_fc1.bias'][b])),
                        state['zeta']['z_fc2.weight'][b], state['zeta']['z_fc2.bias'][b],
                    ).masked_fill(~a_mask.to(dev), -1e9)
                    probs = torch.softmax(logits, dim=-1)
                if forced_act is not None:
                    a_idx = STRUCT_ACTION_NAMES.index(forced_act)
                else:
                    pgen = torch.Generator(device='cpu').manual_seed(state['roots'][b] * 313 + j_list[b] * 17 + 5)
                    a_idx = int(torch.multinomial(probs.cpu(), 1, generator=pgen).item())
                action_name = STRUCT_ACTION_NAMES[a_idx]
                ev_b: Dict[str, Any] = {'action': action_name, 'promo_evals': promo_eval_info}

                if action_name != 'KEEP':
                    pre_clone = _slice_batched_state(state, [b], for_shadow=True) if forced_act is None else None
                    executed = False
                    if action_name == 'SPAWN':
                        sp_slot, sp_diag = spawn_hold_from_mep_batched_one(state, b, force_spawn=(forced_act == 'SPAWN'))
                        ev_b['diag'] = sp_diag
                        executed = sp_slot is not None
                    elif action_name == 'PROMOTE':
                        cands = [s for s in state['slots'][b] if s.status == 'HOLD'] if forced_act == 'PROMOTE' else promotable
                        if cands:
                            best_sl = max(cands, key=lambda s: sum(s.recent_b_gains[-cfg_b.N_mature:]) / max(1, len(s.recent_b_gains[-cfg_b.N_mature:])))
                            g_fin = state['last_g_hold_map'][b].get(best_sl.slot_id, 0.1)
                            psrc = ('FORCED_MECHANICAL' if forced_act == 'PROMOTE'
                                    else ('BOUNDED_AVPE' if cfg_b.promo_rule == 'bounded_avpe' else 'POLICY_HEURISTIC'))
                            promote_hold_to_live_batched_one(state, b, best_sl, g_fin, promo_source=psrc)
                            ev_b['promoted_slot'] = best_sl.slot_id
                            ev_b['epistemic_tag'] = best_sl.epistemic_tag
                            executed = True
                    elif action_name == 'REVISE':
                        rev_cands = [s for s in state['slots'][b] if s.status == 'LIVE' and any(w['mask'] < 0.5 for w in s.witnesses)]
                        if rev_cands:
                            sp_slot, sp_diag = spawn_hold_from_mep_batched_one(state, b, force_spawn=True)
                            ev_b['revise_spawn'] = sp_diag
                            executed = sp_slot is not None
                    elif action_name == 'RETIRE_HOLD':
                        r_cands = [s for s in state['slots'][b] if s.status == 'HOLD'] if forced_act == 'RETIRE_HOLD' else retirable
                        if r_cands:
                            worst = min(r_cands, key=lambda s: sum(s.recent_b_gains[-cfg_b.N_mature:]) / max(1, len(s.recent_b_gains[-cfg_b.N_mature:])))
                            ev_b['retired_slot'] = worst.slot_id
                            ev_b['retired_creation_id'] = worst.creation_id
                            retire_hold_slot_batched_one(state, b, worst)
                            executed = True

                    ev_b['executed'] = executed
                    if executed and forced_act is None and pre_clone is not None:
                        new_shadow_pairs.append((b, pre_clone))
                        state['shadow_remaining'][b] = cfg_b.H_struct
                        state['shadow_live_losses'][b] = []
                        state['shadow_keep_losses'][b] = []
                        state['shadow_action_meta'][b] = {
                            'summary': s_vec.detach().cpu(),
                            'action_idx': a_idx,
                            'action_name': action_name,
                            'mask': a_mask.cpu(),
                        }
                struct_events[b] = ev_b

        if new_shadow_pairs:
            to_cat = ([pool['sub_state']] if pool['sub_state'] is not None else []) + [p[1] for p in new_shadow_pairs]
            pool['sub_state'] = _concat_batched_states(to_cat)
            pool['parent_b'].extend([p[0] for p in new_shadow_pairs])

    dt_sec = time.perf_counter() - t0
    mep_lens = list(state['mep_buf'].lengths_cpu)
    rows_out: List[Dict[str, Any]] = []
    for b in range(B):
        inner_b = [
            {inner_keys[ki]: float(inner_stacked[si][ki][b]) for ki in range(len(inner_keys))}
            for si in range(len(inner_stacked))
        ]
        row_b = {
            'block': j_list[b],
            'A_pre': float(Apre_list[b]),
            'A_post': float(Apost_list[b]),
            'B_loss': float(LB_list[b]),
            'parity_A': float(pA_list[b]),
            'parity_B': float(pB_list[b]),
            'theta_disp': float(thd_list[b]),
            'cum_theta_disp': float(state['cum_theta_disp'][b]),
            'meta_grad_norm': float(mgn_list[b]),
            'meta_step_norm': float(etas_list[b]),
            'meta_hyper_grad_norm': float(mgh_list[b]),
            'meta_gcmp_grad_norm': float(mgg_list[b]),
            'zeta_grad_norm': float(zeta_grad_norms[b]),
            'shadow_reward': shadow_reward_infos[b],
            'reattached_birth_slots': reattached[b],
            'n_live': sum(1 for s in state['slots'][b] if s.status == 'LIVE'),
            'n_hold': sum(1 for s in state['slots'][b] if s.status == 'HOLD'),
            'n_mep': int(mep_lens[b]),
            'struct_event': struct_events[b],
            'reset': did_resets[b],
            'inner': inner_b,
            'seconds': dt_sec / B,
            'batch_seconds': dt_sec,
        }
        state['logs'][b].append(row_b)
        rows_out.append(row_b)
    return rows_out


# =============================================================================
# BATCHED MULTI-CONDITION READ-ONLY INDEPENDENT EVALUATION (3*B FUSED ROLLOUTS!)
# =============================================================================
def _tile_meta_3x(meta: BatchedSlotMeta, slots_list: List[List[OperatorSlot]], dev, dt) -> BatchedSlotMeta:
    if (not meta.any_live) and (not meta.any_hold):
        return build_slot_meta(slots_list * 3, dev, dt)
    return build_slot_meta(slots_list * 3, dev, dt)


@torch.no_grad()
def evaluate_independent_batched(
    state: Dict[str, Any],
    stream: int = 501,
    episodes: int = 2,
    eval_steps: int = 64,
    compute_slot_knockouts: bool = False,
) -> List[Dict[str, Any]]:
    """Strictly read-only batched D_eval:
    - Packs normal, action-blocked (a=0), and action-shuffled (reversed) into ONE 3*B GPU pass!
    - Uses batched torch.linalg.svdvals for effective rank."""
    B = state['B']
    cfg0: OmegaConfig = state['cfg0']
    dev, dt = state['device'], state['dtype']
    th = detached_dict_b(state['theta'], grad=False)
    meta = get_cached_slot_meta(state)
    slots_m, slots_mask, has_mem = state['mep_buf'].get_slots_m_view(state['j'])
    mem_enabled_b = torch.tensor([c.enable_memory for c in state['cfgs']], device=dev, dtype=torch.bool)
    g_hold = torch.zeros((B, N_SLOTS_MAX), device=dev, dtype=dt)
    for b in range(B):
        for sid in meta.hold_order[b]:
            g_hold[b, sid] = float(state['last_g_hold_map'][b].get(sid, 0.05))

    # Pre-tile 3x for fused (normal, blocked, shuffled) GPU pass!
    th_3 = {k: v.repeat((3,) + (1,) * (v.ndim - 1)) for k, v in th.items()}
    meta_3 = _tile_meta_3x(meta, state['slots'], dev, dt)
    sm_3 = slots_m.repeat(3, 1, 1)
    sk_3 = slots_mask.repeat(3, 1)
    hm_3 = has_mem.repeat(3)
    me_3 = mem_enabled_b.repeat(3)
    gh_3 = g_hold.repeat(3, 1)
    ea0_3 = torch.zeros((3 * B, 1), device=dev, dtype=dt)
    em0_3 = torch.zeros((3 * B, D_MEM), device=dev, dtype=dt)
    ea0 = torch.zeros((B, 1), device=dev, dtype=dt)
    em0 = torch.zeros((B, D_MEM), device=dev, dtype=dt)

    ep_losses = [[] for _ in range(B)]
    h1_losses = [[] for _ in range(B)]
    h2_losses = [[] for _ in range(B)]
    h4_losses = [[] for _ in range(B)]
    obs_mses = [[] for _ in range(B)]
    var_cals = [[] for _ in range(B)]
    act_blk_losses = [[] for _ in range(B)]
    act_shuf_losses = [[] for _ in range(B)]
    sens_list = [[] for _ in range(B)]
    signed_err_list = [[] for _ in range(B)]
    zero_base_list = [[] for _ in range(B)]
    jac_norms = [[] for _ in range(B)]
    slot_jac_norms: List[Dict[int, List[float]]] = [{sid: [] for sid in meta.live_order[b]} for b in range(B)]
    slot_ko_deltas: List[Dict[int, List[float]]] = [{sid: [] for sid in meta.live_order[b]} for b in range(B)]
    all_live_ko_deltas = [[] for _ in range(B)]
    all_z_ep: List[torch.Tensor] = []

    for ep in range(episodes):
        ws = [ScalarWorld(state['families'][b], state['roots'][b], stream=stream + ep) for b in range(B)]
        o0 = [w._obs_vector() for w in ws]
        i0 = [w.x_int if w.is_discrete else 0 for w in ws]

        obs_vecs, obs_ints, acts, *_ = _roll_worlds_cpu(ws, o0, i0, eval_steps)
        obs_t = torch.tensor(obs_vecs, device=dev, dtype=dt)
        ints_t = torch.tensor(obs_ints, device=dev, dtype=torch.long)
        acts_t = torch.tensor(acts, device=dev, dtype=dt).unsqueeze(-1)

        acts_blk = torch.zeros_like(acts_t)
        acts_shuf = torch.flip(acts_t, dims=[1])

        obs_3 = obs_t.repeat(3, 1, 1)
        ints_3 = ints_t.repeat(3, 1)
        acts_3 = torch.cat([acts_t, acts_blk, acts_shuf], dim=0)

        q3 = forward_pairs_batched(
            th_3, obs_3, ints_3, acts_3, ea0_3, em0_3, sm_3, sk_3, hm_3, me_3,
            meta_3, gh_3, cfg0, horizons=HORIZONS, need_step1_outputs=False,
        )
        z_norm = q3['z'][:B]
        m_norm = q3['m'][:B]
        r_norm = q3['r'][:B]
        all_z_ep.append(z_norm)

        nll_3 = obs_nll_per_elem_batched(q3['obs_pred'], q3['y_vec'], q3['y_int'], cfg0)  # [3B, N_pairs]
        nll_e = nll_3[:B]
        ep_nll_b = nll_e.mean(dim=-1)
        blk_b = nll_3[B:2 * B].mean(dim=-1)
        shuf_b = nll_3[2 * B:3 * B].mean(dim=-1)

        h1_m = q3['k'] == 0
        h2_m = q3['k'] == 1
        h4_m = q3['k'] == 2
        h1_b = nll_e[:, h1_m].mean(dim=-1)
        h2_b = nll_e[:, h2_m].mean(dim=-1)
        h4_b = nll_e[:, h4_m].mean(dim=-1)

        if not cfg0.is_discrete:
            mu1 = q3['obs_pred']['mu'][:B, h1_m, :]
            ls1 = q3['obs_pred']['logstd'][:B, h1_m, :]
            sq_err = (q3['y_vec'][:B, h1_m, :] - mu1).square()
            mse_b = sq_err.mean(dim=(1, 2))
            vc_b = (sq_err / torch.exp(2.0 * ls1)).mean(dim=(1, 2))

        pack_ep = torch.stack([ep_nll_b, h1_b, h2_b, h4_b, blk_b, shuf_b], dim=0).cpu().tolist()
        for b in range(B):
            ep_losses[b].append(pack_ep[0][b])
            h1_losses[b].append(pack_ep[1][b])
            h2_losses[b].append(pack_ep[2][b])
            h4_losses[b].append(pack_ep[3][b])
            act_blk_losses[b].append(pack_ep[4][b])
            act_shuf_losses[b].append(pack_ep[5][b])
        if not cfg0.is_discrete:
            mv_cpu = torch.stack([mse_b, vc_b], dim=0).cpu().tolist()
            for b in range(B):
                obs_mses[b].append(mv_cpu[0][b])
                var_cals[b].append(mv_cpu[1][b])

        if compute_slot_knockouts and meta.any_live:
            zmr_eval = (z_norm, m_norm, r_norm)
            no_live_slots = [[OperatorSlot(slot_id=s.slot_id) if s.status == 'LIVE' else s for s in state['slots'][b]] for b in range(B)]
            meta_none = build_slot_meta(no_live_slots, dev, dt)
            q_none = forward_pairs_batched(
                th, obs_t, ints_t, acts_t, ea0, em0, slots_m, slots_mask, has_mem, mem_enabled_b,
                meta_none, g_hold, cfg0, horizons=HORIZONS, pre_zmr=zmr_eval, need_step1_outputs=False,
            )
            ko_all = (obs_nll_batched(q_none['obs_pred'], q_none['y_vec'], q_none['y_int'], cfg0) - ep_nll_b).cpu().tolist()
            for b in range(B):
                if meta.live_order[b]:
                    all_live_ko_deltas[b].append(float(ko_all[b]))

            for rk in range(meta.max_n_live):
                mod_slots = []
                active_ko_b = []
                for b in range(B):
                    if rk < len(meta.live_order[b]):
                        drop_sid = meta.live_order[b][rk]
                        active_ko_b.append((b, drop_sid))
                        mod_slots.append([OperatorSlot(slot_id=s.slot_id) if s.slot_id == drop_sid else s for s in state['slots'][b]])
                    else:
                        mod_slots.append(state['slots'][b])
                if not active_ko_b:
                    continue
                meta_rem = build_slot_meta(mod_slots, dev, dt)
                q_rem = forward_pairs_batched(
                    th, obs_t, ints_t, acts_t, ea0, em0, slots_m, slots_mask, has_mem, mem_enabled_b,
                    meta_rem, g_hold, cfg0, horizons=HORIZONS, pre_zmr=zmr_eval, need_step1_outputs=False,
                )
                ko_rk = (obs_nll_batched(q_rem['obs_pred'], q_rem['y_vec'], q_rem['y_int'], cfg0) - ep_nll_b).cpu().tolist()
                for b, sid in active_ko_b:
                    slot_ko_deltas[b][sid].append(float(ko_rk[b]))

        probe_ts = [t for t in range(eval_steps) if t % 4 == 0]
        if probe_ts:
            a1_mat, a2_mat, dtrue_mat = [], [], []
            for b in range(B):
                w_cf = ScalarWorld(state['families'][b], state['roots'][b], stream=stream + ep)
                a1_b, a2_b, dt_b = [], [], []
                for t, a1 in enumerate(acts[b]):
                    if t % 4 == 0:
                        a2 = -a1 if abs(a1) > 0.1 else 0.7
                        o1, o2, i1, i2 = counterfactual_action_fork(w_cf, a1, a2)
                        a1_b.append(a1)
                        a2_b.append(a2)
                        if cfg0.is_discrete:
                            dt_b.append((i1, i2))
                        else:
                            dt_b.append([0.0] * len(o1) if w_cf.family == 'null' else [u - v for u, v in zip(o1, o2)])
                    w_cf.step(a1)
                a1_mat.append(a1_b)
                a2_mat.append(a2_b)
                dtrue_mat.append(dt_b)

            idx_p = torch.tensor(probe_ts, device=dev, dtype=torch.long)
            zt = z_norm[:, idx_p, :]
            mt = m_norm[:, idx_p, :]
            rt = r_norm[:, idx_p, :]
            at = torch.tensor(a1_mat, device=dev, dtype=dt).unsqueeze(-1)
            bt = torch.tensor(a2_mat, device=dev, dtype=dt).unsqueeze(-1)

            tr1 = transition_unified_batched(th, zt, mt, rt, at, meta, g_hold, cfg0, return_slot_outputs=False, return_s_aug=meta.any_live)
            tr2 = transition_unified_batched(th, zt, mt, rt, bt, meta, g_hold, cfg0, return_slot_outputs=False, return_s_aug=False)
            p1 = predict_obs_batched(th, tr1['z_next'], cfg0)
            p2 = predict_obs_batched(th, tr2['z_next'], cfg0)

            with torch.enable_grad():
                ar = at.detach().clone().requires_grad_(True)
                tj = transition_unified_batched(th, zt.detach(), mt.detach(), rt.detach(), ar, meta, g_hold.detach(), cfg0, return_slot_outputs=False, return_s_aug=False)
                pj = predict_obs_batched(th, tj['z_next'], cfg0)
                out_j = pj['logp'].sum() if cfg0.is_discrete else pj['mu'].sum()
                jv = torch.autograd.grad(out_j, ar, retain_graph=False)[0]
                jv_cpu = jv.abs().mean(dim=-1).detach().cpu().tolist()
                for b in range(B):
                    jac_norms[b].extend(jv_cpu[b])

                if meta.any_live:
                    lb = meta.live_flat_b
                    ls = meta.live_flat_s
                    ar_s = at[lb].detach().clone().requires_grad_(True)
                    aug_s = torch.cat([
                        zt[lb].detach(), mt[lb].detach(), ar_s,
                        tr1['s_aug'][lb, :, D_CORE + D_MEM + 1:].detach(),
                    ], dim=-1)
                    _, dz_s, _ = run_operator_recursive_batched(th, meta, lb, ls, aug_s, ar_s, cfg0)
                    ls_sel = meta.live_scale[lb, ls].reshape(-1, 1, 1)
                    js_target = (ls_sel * dz_s).square().sum(dim=-1).sqrt().clamp_min(1e-8).sum()
                    js_val = torch.autograd.grad(js_target, ar_s, retain_graph=False)[0].abs().mean(dim=-1).detach().cpu().tolist()
                    for idx_l, (bi, si) in enumerate(zip(meta.live_flat_b_cpu, meta.live_flat_s_cpu)):
                        slot_jac_norms[bi][si].extend(js_val[idx_l])

            if cfg0.is_discrete:
                dp = p1['logp'].exp() - p2['logp'].exp()
                dtrue = torch.zeros_like(dp)
                for b in range(B):
                    if state['families'][b] != 'null':
                        ia = torch.tensor([x[0] for x in dtrue_mat[b]], device=dev, dtype=torch.long) + 31
                        ib = torch.tensor([x[1] for x in dtrue_mat[b]], device=dev, dtype=torch.long) + 31
                        dtrue[b] = (F.one_hot(ia, 63) - F.one_hot(ib, 63)).to(dt)
            else:
                dp = p1['mu'] - p2['mu']
                dtrue = torch.tensor(dtrue_mat, device=dev, dtype=dt)

            cf_vals = torch.stack([
                dp.square().sum(dim=-1),
                (dp - dtrue).square().sum(dim=-1),
                dtrue.square().sum(dim=-1),
            ], dim=0).detach().cpu().tolist()
            for b in range(B):
                sens_list[b].extend(cf_vals[0][b])
                signed_err_list[b].extend(cf_vals[1][b])
                zero_base_list[b].extend(cf_vals[2][b])

    # Batched effective rank & max latent var across all B lifetimes in ONE SVD call!
    Z_all = torch.cat(all_z_ep, dim=1)  # [B, E*(steps+1), D_CORE]
    sv_all = torch.linalg.svdvals(Z_all - Z_all.mean(dim=1, keepdim=True)).square()
    w_sv = sv_all / sv_all.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    eff_ranks = torch.exp(-(w_sv * w_sv.clamp_min(1e-20).log()).sum(dim=-1)).cpu().tolist()
    max_vars = Z_all.var(dim=1, unbiased=False).max(dim=-1).values.cpu().tolist()

    outs: List[Dict[str, Any]] = []
    for b in range(B):
        signed_err = sum(signed_err_list[b]) / max(1, len(signed_err_list[b]))
        zero_base = sum(zero_base_list[b]) / max(1, len(zero_base_list[b]))
        improv_ratio = (zero_base - signed_err) / (zero_base + 1e-12) if zero_base > 1e-12 else 0.0
        norm_err = signed_err / (zero_base + 1e-12) if zero_base > 1e-12 else signed_err
        mean_eval = sum(ep_losses[b]) / len(ep_losses[b])
        out_b: Dict[str, Any] = {
            'eval_loss': mean_eval,
            'open_loop_h1_nll': sum(h1_losses[b]) / len(h1_losses[b]),
            'open_loop_h2_nll': sum(h2_losses[b]) / len(h2_losses[b]),
            'open_loop_h4_nll': sum(h4_losses[b]) / len(h4_losses[b]),
            'obs_mse': (sum(obs_mses[b]) / len(obs_mses[b])) if obs_mses[b] else None,
            'var_calibration_ratio': (sum(var_cals[b]) / len(var_cals[b])) if var_cals[b] else None,
            'action_sensitivity': sum(sens_list[b]) / max(1, len(sens_list[b])),
            'signed_action_err': signed_err,
            'zero_contrast_baseline': zero_base,
            'improvement_vs_zero_baseline': improv_ratio,
            'normalized_action_err': norm_err,
            'action_jacobian_norm': sum(jac_norms[b]) / max(1, len(jac_norms[b])),
            'action_blocked_nll': sum(act_blk_losses[b]) / len(act_blk_losses[b]),
            'action_blocked_delta': (sum(act_blk_losses[b]) / len(act_blk_losses[b])) - mean_eval,
            'action_shuffled_nll': sum(act_shuf_losses[b]) / len(act_shuf_losses[b]),
            'action_shuffled_delta': (sum(act_shuf_losses[b]) / len(act_shuf_losses[b])) - mean_eval,
            'effective_rank': float(eff_ranks[b]),
            'max_latent_var': float(max_vars[b]),
            'slot_action_jacobian_norms': {str(k): (sum(v) / len(v)) for k, v in slot_jac_norms[b].items() if v},
        }
        if compute_slot_knockouts:
            out_b['all_live_knockout_nll_delta'] = (sum(all_live_ko_deltas[b]) / len(all_live_ko_deltas[b])) if all_live_ko_deltas[b] else 0.0
            out_b['slot_knockout_nll_deltas'] = {str(k): (sum(v) / len(v)) for k, v in slot_ko_deltas[b].items() if v}
        outs.append(out_b)
    return outs


# =============================================================================
# BATCHED ATOMIC CHECKPOINT SAVE & LOAD (CPU/CUDA INTEROPERABLE)
# =============================================================================
def _export_batched_state_payload(state: Dict[str, Any]) -> Dict[str, Any]:
    pool = state['shadow_pool']
    return {
        'format': 'omega_v22_r6_batched_v1',
        'engine_id': ENGINE_ID,
        'B': state['B'],
        'roots': list(state['roots']),
        'families': list(state['families']),
        'cfgs': copy.deepcopy(state['cfgs']),
        'dtype_str': str(state['dtype']),
        'theta': _tree_to_cpu_clone(state['theta']),
        'eta': _tree_to_cpu_clone(state['eta']),
        'zeta': _tree_to_cpu_clone(state['zeta']),
        'v_theta': _tree_to_cpu_clone(state['v_theta']),
        'adam_eta': _tree_to_cpu_clone(state['adam_eta']),
        'adam_zeta': _tree_to_cpu_clone(state['adam_zeta']),
        'u': state['u'].detach().cpu().clone(),
        'c': state['c'].detach().cpu().clone(),
        'boundary_o': copy.deepcopy(state['boundary_o']),
        'boundary_i': list(state['boundary_i']),
        'boundary_a': state['boundary_a'].detach().cpu().clone(),
        'boundary_m': state['boundary_m'].detach().cpu().clone(),
        'mep_buf': state['mep_buf'].state_dict(),
        'own_anchors': _tree_to_cpu_clone(state['own_anchors']),
        'slots': copy.deepcopy(state['slots']),
        'next_creation_id': list(state['next_creation_id']),
        'total_spawns': list(state['total_spawns']),
        'cum_theta_disp': list(state['cum_theta_disp']),
        'last_g_hold_map': copy.deepcopy(state['last_g_hold_map']),
        'shadow_pool': {
            'parent_b': list(pool['parent_b']),
            'sub_state': None if pool['sub_state'] is None else _export_batched_state_payload(pool['sub_state']),
        },
        'shadow_remaining': list(state['shadow_remaining']),
        'shadow_action_meta': _tree_to_cpu_clone(state['shadow_action_meta']),
        'shadow_live_losses': copy.deepcopy(state['shadow_live_losses']),
        'shadow_keep_losses': copy.deepcopy(state['shadow_keep_losses']),
        'zeta_baseline': list(state['zeta_baseline']),
        'j': list(state['j']),
        'outer_count': list(state['outer_count']),
        'worlds': [None if w is None else w.export() for w in state['worlds']],
        'logs': copy.deepcopy(state['logs']),
    }


def _restore_batched_state_payload(d: Dict[str, Any], device='cpu') -> Dict[str, Any]:
    dev = torch.device(device)
    dt = torch.float64 if '64' in d.get('dtype_str', '32') else torch.float32

    def _to_dev_dict(td, grad=False):
        return {k: v.to(device=dev, dtype=dt).detach().clone().requires_grad_(grad) for k, v in td.items()}

    def _to_dev_adam(ad):
        return {k: (v[0].to(device=dev, dtype=torch.long), v[1].to(device=dev, dtype=dt), v[2].to(device=dev, dtype=dt)) for k, v in ad.items()}

    def _to_dev_anc(anc):
        out = {}
        for k, v in anc.items():
            if torch.is_tensor(v):
                out[k] = v.to(device=dev, dtype=(torch.long if v.dtype == torch.long else dt))
            else:
                out[k] = copy.deepcopy(v)
        return out

    pool = _new_shadow_pool()
    if 'shadow_pool' in d:
        sp = d['shadow_pool']
        pool['parent_b'] = list(sp['parent_b'])
        pool['sub_state'] = None if sp['sub_state'] is None else _restore_batched_state_payload(sp['sub_state'], device=dev)
    elif 'shadow_states' in d:
        # Backward-compatible R5 batched checkpoint restore!
        sh_subs, sh_parents = [], []
        for idx_b, ss in enumerate(d['shadow_states']):
            if ss is not None:
                sh_parents.append(idx_b)
                sh_subs.append(_restore_batched_state_payload(ss, device=dev))
        if sh_subs:
            pool['parent_b'] = sh_parents
            pool['sub_state'] = _concat_batched_states(sh_subs)

    return {
        'B': d['B'],
        'roots': list(d['roots']),
        'families': list(d['families']),
        'cfgs': copy.deepcopy(d['cfgs']),
        'cfg0': d['cfgs'][0],
        'device': dev,
        'dtype': dt,
        'theta': _to_dev_dict(d['theta'], grad=True),
        'eta': _to_dev_dict(d['eta'], grad=True),
        'zeta': _to_dev_dict(d['zeta'], grad=True),
        'v_theta': _to_dev_dict(d['v_theta'], grad=False),
        'adam_eta': _to_dev_adam(d['adam_eta']),
        'adam_zeta': _to_dev_adam(d['adam_zeta']),
        'u': d['u'].to(device=dev, dtype=dt),
        'c': d['c'].to(device=dev, dtype=dt),
        'boundary_o': copy.deepcopy(d['boundary_o']),
        'boundary_i': list(d['boundary_i']),
        'boundary_a': d['boundary_a'].to(device=dev, dtype=dt),
        'boundary_m': d['boundary_m'].to(device=dev, dtype=dt),
        'mep_buf': RingBatchedMepBuffer.from_state_dict(d['mep_buf'], dev, dt),
        'own_anchors': [[_to_dev_anc(a) for a in al] for al in d['own_anchors']],
        'slots': copy.deepcopy(d['slots']),
        'next_creation_id': list(d['next_creation_id']),
        'total_spawns': list(d['total_spawns']),
        'cum_theta_disp': list(d['cum_theta_disp']),
        'last_g_hold_map': copy.deepcopy(d['last_g_hold_map']),
        'shadow_pool': pool,
        'shadow_remaining': list(d['shadow_remaining']),
        'shadow_action_meta': copy.deepcopy(d['shadow_action_meta']),
        'shadow_live_losses': copy.deepcopy(d['shadow_live_losses']),
        'shadow_keep_losses': copy.deepcopy(d['shadow_keep_losses']),
        'zeta_baseline': list(d['zeta_baseline']),
        'j': list(d['j']),
        'outer_count': list(d['outer_count']),
        'worlds': [None if w is None else ScalarWorld.restore(w) for w in d['worlds']],
        'logs': copy.deepcopy(d['logs']),
        '_slot_meta': None,
        '_slot_meta_dirty': True,
        '_witness_pack': None,
        '_witness_dirty': True,
    }


def save_batched_checkpoint(state: Dict[str, Any], path: Union[Path, str], extra: Optional[Dict[str, Any]] = None):
    payload = _export_batched_state_payload(state)
    payload['torch_rng'] = torch.get_rng_state()
    if state['device'].type == 'cuda':
        payload['cuda_rng'] = torch.cuda.get_rng_state_all()
    if extra is not None:
        payload['extra'] = extra
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_batched_checkpoint(path: Union[Path, str], device='cpu') -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    d = torch.load(path, map_location='cpu', weights_only=False)
    state = _restore_batched_state_payload(d, device=device)
    torch.set_rng_state(d['torch_rng'].cpu())
    if state['device'].type == 'cuda' and 'cuda_rng' in d:
        torch.cuda.set_rng_state_all([x.cpu() for x in d['cuda_rng']])
    return state, d.get('extra')
