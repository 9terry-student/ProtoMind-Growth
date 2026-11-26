"""ProtoMind-OMEGA v2.2 R6 — Dual-Path CUDA / CPU Mechanism Canary & Mixed-Device Regression Gate.

Permanently resolves BOTH R5 Canary defects:
  1. Removes obsolete `from runner_omega import ...` (self-contained imports from R6 modules).
  2. Enforces & verifies the official Device Placement Contract (`load_single_checkpoint_safe` +
     `verify_single_state_device_contract`), eliminating the CPU/CUDA mixed-device `M_ep` RuntimeError!

Scope: FORCED_MECHANISM_ONLY — verifies CUDA/CPU execution, higher-order GCMP & Hypernetwork
gradients, Shadow Keep, batched checkpoint replay, Batched P17, and single-state mixed-device safety.
Not evidence of autonomous scientific discovery.
"""
from __future__ import annotations
import argparse
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import torch

import omega_mc0_v22 as om
import omega_mc0_v22_r6 as r6
import p17_batched
from omega_mc0_v22 import OmegaConfig


def initialize_cuda(device: str):
    requested = torch.device(device)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; no CPU fallback')
    torch.cuda.init()
    idx = requested.index if requested.index is not None else torch.cuda.current_device()
    if not 0 <= idx < torch.cuda.device_count():
        raise RuntimeError(
            f'Invalid local CUDA index {idx}; visible_count={torch.cuda.device_count()}, '
            f'CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")}'
        )
    torch.cuda.set_device(idx)
    probe = torch.ones(1, device=torch.device('cuda', idx), dtype=torch.float32)
    torch.cuda.synchronize(idx)
    assert probe.is_cuda and probe.device.index == idx and probe.item() == 1.0
    del probe
    stats: Dict[str, Any] = {
        'reset_status': 'PASS', 'reset_error': None, 'local_index': idx,
        'visible_count': torch.cuda.device_count(),
        'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
    }
    try:
        torch.cuda.reset_peak_memory_stats(idx)
    except RuntimeError as exc:
        stats.update(reset_status='UNAVAILABLE', reset_error=str(exc))
    return idx, stats


def _run_mixed_device_single_checkpoint_regression(device: str) -> Dict[str, Any]:
    """Explicit regression test for R5 Canary Bug #2:
    Saves a single-state checkpoint containing M_ep + LIVE + Witness + Shadow on `device`,
    restores via `load_single_checkpoint_safe(ck, device=device)`, verifies the strict
    Device Placement Contract, and runs 2 continuation blocks appending new M_ep records."""
    cfg = OmegaConfig(
        gcmp_mode='learned_gcmp', enable_shadow_policy=True, warmup_blocks=100,
        H_struct=2, K_seed=8, use_C2_replay=True, spawn_filter_mode='jaric_multistep',
    )
    s = om.state_init('cont_hidden', 30702, cfg=cfg, device=device, dtype=torch.float32)
    for _ in range(2):
        om.omega_block(s, diagnostics=False)
    k1, _ = om.spawn_hold_from_mep(s, cfg, force_spawn=True)
    assert k1 is not None
    r = om.omega_block(s, diagnostics=False)
    om.promote_hold_to_live(s, k1, s['last_g_hold_map'][k1.slot_id], [s['own_anchors'][-1]['A'], s['own_anchors'][-1]['B']], cfg, promo_source='FORCED_MECHANICAL')
    pre = om._clone_for_shadow(s)
    k2, _ = om.spawn_hold_from_mep(s, cfg, force_spawn=True)
    assert k2 is not None
    mask, *_ = om._valid_struct_mask(s, cfg)
    s.update(
        shadow=pre, shadow_remaining=2, shadow_live_losses=[], shadow_keep_losses=[],
        shadow_action_meta={'summary': om._epistemic_summary_vec(s, r['B_loss']).cpu(), 'action_idx': 1, 'action_name': 'SPAWN', 'mask': mask.cpu()},
    )
    om.omega_block(s, diagnostics=False)
    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / 'single_mixed_dev_reg.pt'
        om.save_checkpoint(s, ck)
        q = r6.load_single_checkpoint_safe(ck, device=device)
        r6.verify_single_state_device_contract(q, device)
        # Continue BOTH original and restored states -> appends NEW M_ep records (previously crashed on CUDA!)
        r1 = om.omega_block(s, diagnostics=False)
        r2 = om.omega_block(q, diagnostics=False)
        assert abs(r1['B_loss'] - r2['B_loss']) < 1e-6, f"Single ckpt replay mismatch: {r1['B_loss']} vs {r2['B_loss']}"
        assert om.param_hash(s['theta']) == om.param_hash(q['theta'])
        assert om.param_hash(s['eta']) == om.param_hash(q['eta'])
        # Also force a spawn after restore to ensure M_ep tensor stacking works across old+new records!
        sp_post, _ = om.spawn_hold_from_mep(q, cfg, force_spawn=True)
        assert sp_post is not None
    return {'status': 'PASS', 'replay_exact_hash': True, 'post_restore_mep_spawn_ok': True}


def run(device: str) -> Dict[str, Any]:
    torch.set_num_threads(1)
    cuda_idx, cuda_stats = None, None
    if device.startswith('cuda'):
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        cuda_idx, cuda_stats = initialize_cuda(device)
        device = f'cuda:{cuda_idx}'

    t0 = time.perf_counter()

    # 1. Mixed-device single-state checkpoint regression test (permanently guards Canary Bug #2)
    single_reg = _run_mixed_device_single_checkpoint_regression(device)

    # 2. Native R6 Batched Canary (B=2, learned_gcmp, Hypernetwork, LIVE+Witness, Persistent Shadow Pool, Batched P17)
    cfg = OmegaConfig(
        gcmp_mode='learned_gcmp', enable_shadow_policy=True, warmup_blocks=100,
        H_struct=2, K_seed=8, use_C2_replay=True, spawn_filter_mode='jaric_multistep',
    )
    bst = r6.batched_state_init(['cont_hidden', 'coupled_e1'], [30702, 30703], cfgs=[cfg, cfg], device=device, dtype=torch.float32)
    rows_all = []
    for _ in range(2):
        rows_all.extend(r6.omega_block_batched(bst, diagnostics=False))

    k1_0, _ = r6.spawn_hold_from_mep_batched_one(bst, 0, force_spawn=True)
    k1_1, _ = r6.spawn_hold_from_mep_batched_one(bst, 1, force_spawn=True)
    assert k1_0 is not None and k1_1 is not None
    r_hyp = r6.omega_block_batched(bst, diagnostics=False)
    rows_all.extend(r_hyp)
    assert all(r['meta_hyper_grad_norm'] > 0 for r in r_hyp), "Hypernetwork birth credit grad == 0"

    r6.promote_hold_to_live_batched_one(bst, 0, k1_0, bst['last_g_hold_map'][0][k1_0.slot_id], promo_source='FORCED_MECHANICAL')
    r6.promote_hold_to_live_batched_one(bst, 1, k1_1, bst['last_g_hold_map'][1][k1_1.slot_id], promo_source='FORCED_MECHANICAL')

    for b in range(2):
        pre = r6._slice_batched_state(bst, [b], for_shadow=True)
        k2, _ = r6.spawn_hold_from_mep_batched_one(bst, b, force_spawn=True)
        assert k2 is not None
        mask, *_ = r6._valid_struct_mask_batched_one(bst, b)
        r6.attach_shadow_single(bst, b, pre)
        bst['shadow_remaining'][b] = 2
        bst['shadow_live_losses'][b] = []
        bst['shadow_keep_losses'][b] = []
        bst['shadow_action_meta'][b] = {
            'summary': r6._epistemic_summary_vec_batched_one(bst, b, r_hyp[b]['B_loss']).cpu(),
            'action_idx': 1, 'action_name': 'SPAWN', 'mask': mask.cpu(),
        }

    r_sh1 = r6.omega_block_batched(bst, diagnostics=False)
    rows_all.extend(r_sh1)
    assert all(r['meta_hyper_grad_norm'] > 0 for r in r_sh1) and bst['shadow_remaining'] == [1, 1]

    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / 'r6_canary.pt'
        r6.save_batched_checkpoint(bst, ck)
        bst_r, _ = r6.load_batched_checkpoint(ck, device=device)
        r_orig = r6.omega_block_batched(bst, diagnostics=False)
        r_rest = r6.omega_block_batched(bst_r, diagnostics=False)
    rows_all.extend(r_orig)

    assert r6.batched_param_hashes(bst['theta'], 2, is_theta=True) == r6.batched_param_hashes(bst_r['theta'], 2, is_theta=True)
    assert r6.batched_param_hashes(bst['eta'], 2, is_theta=False) == r6.batched_param_hashes(bst_r['eta'], 2, is_theta=False)
    assert r6.active_shadow_count(bst) == 0 and all(r['shadow_reward'] is not None for r in r_orig)
    assert all(torch.isfinite(torch.tensor([r['B_loss'], r['meta_grad_norm'], r['meta_gcmp_grad_norm']])).all() for r in rows_all)
    assert max(r['meta_gcmp_grad_norm'] for r in rows_all) > 0

    # Batched P17 probe across both lifetimes (8 branches simultaneously!)
    p17_list = p17_batched.run_p17_posthoc_batched(bst, n_probe_blocks=1, episodes=1, eval_steps=16)
    assert all(p['paired_external_experience_verified'] and 'basis_blocked' in p['modes'] and 'meta_mem_blocked' in p['modes'] for p in p17_list)

    peak_bytes = None
    if cuda_idx is not None:
        torch.cuda.synchronize(cuda_idx)
        try:
            peak_bytes = torch.cuda.max_memory_allocated(cuda_idx)
            cuda_stats['read_status'] = 'PASS'
        except RuntimeError as exc:
            cuda_stats.update(read_status='UNAVAILABLE', read_error=str(exc))

    return {
        'status': 'PASS',
        'engine_id': r6.ENGINE_ID,
        'scope': 'FORCED_MECHANISM_ONLY',
        'device': device,
        'device_name': torch.cuda.get_device_name(device) if device.startswith('cuda') else 'cpu',
        'seconds': round(time.perf_counter() - t0, 3),
        'single_mixed_device_regression': single_reg,
        'max_parity_A': max(r['parity_A'] for r in rows_all),
        'max_parity_B': max(r['parity_B'] for r in rows_all),
        'max_gcmp_grad': max(r['meta_gcmp_grad_norm'] for r in rows_all),
        'max_hyper_grad': max(r['meta_hyper_grad_norm'] for r in rows_all),
        'batched_checkpoint_exact': True,
        'batched_p17_verified': all(p['paired_external_experience_verified'] for p in p17_list),
        'shadow_rewards': [r['shadow_reward'] for r in r_orig],
        'cuda_peak_bytes': peak_bytes,
        'cuda_allocator_telemetry': cuda_stats,
    }


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    rep = run(args.device)
    Path(args.out).write_text(json.dumps(rep, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(rep, indent=2), flush=True)
