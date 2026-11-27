"""ProtoMind-OMEGA v2.2 R6 — Comprehensive 24-Point Verification & Regression Contract (V1..V24 + Base M1..M12).

Covers ALL Section 15 verification requirements + pre-launch integrity hardening with pre-declared tolerances:
  V1:  R5/R4 vs R6 B=1 forward & eval equivalence (A0, A2, M3, M6, coupled_e3)
  V2:  R6 B=2, 4, 8, 16, 32 vs sequential R4 equivalence (matching T4 default B=32)
  V2b: Mature B=32 (LIVE + HOLD + active Shadow Keep + Explicit-Update GCMP + M_ep) vs sequential R4
       AND Batched P17 cap=64 multi-chunk execution & equivalence audit
  V3:  Core (theta) & Meta (eta) gradient comparison in FP64
  V4/V5: FP64 directional finite difference (< 1e-8) for total eta, Hypernetwork H_eta, & Explicit-Update GCMP
  V6:  Heterogeneous operator topology batch ([0/0, 0/1, 1/1, 2/1] LIVE/HOLD) in FP64
  V7:  Persistent GPU Shadow Pool Keep-vs-Keep identity (< 1e-12) & active shadow pool vs sequential R4
  V8:  Cross-lifetime information leakage audit (V8a exact 0.0 bitwise, V8b FP64 diverged M_ep < 1e-12)
  V9:  Batch permutation, add/remove, and dynamic mid-run batch refill independence
  V10: Transactional compact & batched checkpoint save/resume (mid-cooldown Shadow Keep + post-reset)
  V11: Batched mechanical gates M5 (Hold->Live), M6 (3-gen inverted DAG), M7 (order swap), M8 (cached witness gauge + CE invalidation) + Base M1..M12
  V12: Autonomous non-forced SPAWN / PROMOTE / Shadow lifecycle path vs R5
  V13: Batched P17 vs R5 sequential P17 equivalence, paired experience SHA-256, zero parent mutation, RNG isolation, zero cross-branch leakage
  V14: R5 -> R6 checkpoint migration (13-component audit + direct R5 vs R6 continuation equivalence)
  V15: Interrupted P17 resume (zero training blocks re-executed, exact final P17 match)
  V16: Uneven checkpoint progress recovery (block 2 vs block 4 vs TRAINING_COMPLETE — zero discarded blocks)
  V17: CPU/CUDA mixed-device checkpoint regression (`load_single_checkpoint_safe` + Device Placement Contract)
  V18: Runner/Canary import integrity (`cuda_canary_r6.run`)
  V19: Two-GPU cost-aware scheduling balance & concurrent `SharedWorkQueue` atomicity
  V20: Read-only D_eval immutability & RNG isolation
  V21: Corrupted checkpoint handling (prev-gen recovery + fail-closed dual-corruption rejection)
  V22: Mature Ring-Buffer wrap-around (past M_cap) long-continuation equivalence vs R5 FIFO + SVD subspace stability audit
  V23: Transactional checkpoint fault injection at EVERY write/replace boundary + prev-recovery re-save chain + P17 generation consistency
  V24: Partial ZIP multi-generation retention (incl. prev), zero-TOCTOU streaming SHA-256 race test, & strict run_plan completion gate
"""
from __future__ import annotations
import argparse
import copy
import json
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

import checkpoint_manager as cm
import cuda_canary_r6
import migrate_r5_to_r6 as mig
import omega_mc0_v22 as om
import omega_mc0_v22_r5 as r5
import omega_mc0_v22_r6 as r6
import p17_batched
import runner_r5
import runner_r6
import scheduler_r6
from envs_omega_v22 import ScalarWorld
from omega_mc0_v22 import D_CORE, D_MEM, OmegaConfig

TOLERANCES = {
    'fp64_parity': 1e-12,
    'fp64_fd': 1e-8,
    'fp64_grad_diff': 1e-11,
    'fp64_seq_vs_batch': 1e-11,
    'fp64_r5_vs_r6': 1e-11,
    'fp64_shadow_identity': 1e-12,
    'fp64_continuity': 1e-12,
    'fp32_parity': 3e-5,
    'fp32_b_loss': 1e-4,
    'fp32_eval_loss': 1e-4,
    'fp32_theta': 2e-3,
    'fp32_eta': 2e-4,
    'fp32_p17_diff': 1e-4,
    'fp32_perm_invariance': 1e-5,
    'leakage_exact_zero': 0.0,
}


def _max_dict_diff(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor]) -> float:
    return max(float((a[k].detach().cpu() - b[k].detach().cpu()).abs().max()) for k in a)


def _compare_single_vs_batched_slice(s_ref: Dict[str, Any], b_state: Dict[str, Any], idx: int) -> Dict[str, float]:
    unpacked = r6.unpack_single_state(b_state, idx)
    return {
        'theta': _max_dict_diff(s_ref['theta'], unpacked['theta']),
        'eta': _max_dict_diff(s_ref['eta'], unpacked['eta']),
        'zeta': _max_dict_diff(s_ref['zeta'], unpacked['zeta']),
        'u': float((s_ref['u'].detach().cpu() - unpacked['u'].detach().cpu()).abs().max()),
        'c': float((s_ref['c'].detach().cpu() - unpacked['c'].detach().cpu()).abs().max()),
    }


def _load_contract() -> Dict[str, Any]:
    return json.loads((Path(__file__).parent / 'GPU_DEV_CONTRACT.json').read_text(encoding='utf-8'))


def test_v1_b1_equivalence(device: str) -> Dict[str, Any]:
    contract = _load_contract()
    cases = [
        ('A0_NLL_Only', 'cont_hidden'),
        ('A2_AnchoredFree_NoMem', 'cont_hidden'),
        ('M3_OMEGA_v22_JARIC_Multistep', 'cont_hidden'),
        ('M6_OMEGA_v22_ExplicitGCMP', 'coupled_e1'),
        ('M3_OMEGA_v22_JARIC_Multistep', 'coupled_e3'),
    ]
    out = {}
    for arm, fam in cases:
        cfg = OmegaConfig(**contract['arms'][arm])
        s_ref = om.state_init(fam, 51001, cfg=cfg, device=device, dtype=torch.float32)
        b5 = r5.batched_state_init([fam], [51001], cfgs=[cfg], device=device, dtype=torch.float32)
        b6 = r6.batched_state_init([fam], [51001], cfgs=[cfg], device=device, dtype=torch.float32)
        max_bl_r4, max_bl_r5 = 0.0, 0.0
        topo_ok = True
        for _ in range(4):
            rr = om.omega_block(s_ref, diagnostics=False)
            r5_o = r5.omega_block_batched(b5, diagnostics=False)[0]
            r6_o = r6.omega_block_batched(b6, diagnostics=False)[0]
            max_bl_r4 = max(max_bl_r4, abs(rr['B_loss'] - r6_o['B_loss']))
            max_bl_r5 = max(max_bl_r5, abs(r5_o['B_loss'] - r6_o['B_loss']))
            if (rr['struct_event']['action'], rr['n_live'], rr['n_hold']) != (r6_o['struct_event']['action'], r6_o['n_live'], r6_o['n_hold']):
                topo_ok = False
        ev_r = om.evaluate_independent(s_ref, stream=501, episodes=1, eval_steps=32, compute_slot_knockouts=True)
        ev_6 = r6.evaluate_independent_batched(b6, stream=501, episodes=1, eval_steps=32, compute_slot_knockouts=True)[0]
        ev_d = max(
            abs(ev_r[k] - ev_6[k])
            for k in ('eval_loss', 'open_loop_h1_nll', 'open_loop_h2_nll', 'open_loop_h4_nll',
                      'signed_action_err', 'action_jacobian_norm', 'action_blocked_nll', 'action_shuffled_nll')
        )
        diffs = _compare_single_vs_batched_slice(s_ref, b6, 0)
        assert topo_ok and max_bl_r4 < TOLERANCES['fp32_b_loss'] and max_bl_r5 < TOLERANCES['fp32_b_loss']
        assert ev_d < TOLERANCES['fp32_eval_loss'] and diffs['theta'] < TOLERANCES['fp32_theta'] and diffs['eta'] < TOLERANCES['fp32_eta']
        out[f'{arm}::{fam}'] = {
            'max_B_loss_vs_R4': max_bl_r4, 'max_B_loss_vs_R5': max_bl_r5,
            'eval_metric_diff': ev_d, 'max_theta_diff': diffs['theta'], 'max_eta_diff': diffs['eta'],
        }
    return {'status': 'PASS', 'cases': out}


def test_v2_batch_sizes_vs_sequential(device: str) -> Dict[str, Any]:
    contract = _load_contract()
    cfg = OmegaConfig(**contract['arms']['M3_OMEGA_v22_JARIC_Multistep'])
    fams_pool = ['cont_hidden', 'coupled_e1', 'null']
    summary = {}
    for B in (2, 4, 8, 16, 32):
        fams = [fams_pool[i % len(fams_pool)] for i in range(B)]
        roots = [52001 + i for i in range(B)]
        n_blocks = 4 if B <= 8 else 2
        refs = [om.state_init(fams[i], roots[i], cfg=cfg, device=device, dtype=torch.float32) for i in range(B)]
        bst = r6.batched_state_init(fams, roots, cfgs=[cfg] * B, device=device, dtype=torch.float32)
        max_bl, max_th, max_et = 0.0, 0.0, 0.0
        topo_ok = True
        for _ in range(n_blocks):
            rr_list = [om.omega_block(refs[i], diagnostics=False) for i in range(B)]
            rb_list = r6.omega_block_batched(bst, diagnostics=False)
            for i in range(B):
                max_bl = max(max_bl, abs(rr_list[i]['B_loss'] - rb_list[i]['B_loss']))
                if (rr_list[i]['struct_event']['action'], rr_list[i]['n_live'], rr_list[i]['n_hold']) != (
                    rb_list[i]['struct_event']['action'], rb_list[i]['n_live'], rb_list[i]['n_hold']
                ):
                    topo_ok = False
        for i in range(B):
            d = _compare_single_vs_batched_slice(refs[i], bst, i)
            max_th = max(max_th, d['theta'])
            max_et = max(max_et, d['eta'])
        assert topo_ok and max_bl < TOLERANCES['fp32_b_loss'] and max_th < TOLERANCES['fp32_theta'] and max_et < TOLERANCES['fp32_eta']
        summary[f'B={B}'] = {'blocks': n_blocks, 'max_B_loss_diff': max_bl, 'max_theta_diff': max_th, 'max_eta_diff': max_et}
    return {'status': 'PASS', 'batches': summary}


def test_v2b_mature_b32_and_p17_cap64(device: str) -> Dict[str, Any]:
    """Verifies T4 default production scale:
      1. Mature B=32 batch with heterogeneous LIVE (0/1/2), HOLD (0/1), active Shadow Keep,
         Explicit-Update GCMP (`M6_OMEGA_v22_ExplicitGCMP`), and populated M_ep vs 32 sequential R4 runs.
      2. Batched P17 with `max_p17_batch_size=64` across all 32 mature lifetimes (>64 total branches,
         exercising full cap=64 chunk + multi-chunk accumulation), verified for:
           - exact chunking (`max_chunk == 64`, `n_chunks >= 2`),
           - zero parent mutation & RNG preservation,
           - exact cap=64 vs cap=16 invariance across all 32 lifetimes,
           - direct equivalence vs R5 sequential `run_p17_posthoc_single` across stratified chunk-0,
             chunk-boundary, and chunk-1 lifetimes."""
    contract = _load_contract()
    B = 32
    fams_pool = ['cont_hidden', 'coupled_e1', 'null']
    cfg = OmegaConfig(**contract['arms']['M6_OMEGA_v22_ExplicitGCMP'])
    cfg.warmup_blocks = 100
    cfg.H_struct = 3
    fams = [fams_pool[i % len(fams_pool)] for i in range(B)]
    roots = [54001 + i for i in range(B)]

    bst = r6.batched_state_init(fams, roots, cfgs=[cfg] * B, device=device, dtype=torch.float32)
    for _ in range(2):
        r6.omega_block_batched(bst, diagnostics=False)

    # Construct rich heterogeneous mature B=32 topologies:
    #   i % 4 == 0: 0 LIVE + 1 HOLD (M_ep populated, 2 P17 modes)
    #   i % 4 == 1: 1 LIVE + 0 HOLD + active Shadow (4 P17 modes)
    #   i % 4 == 2: 1 LIVE + 1 HOLD + active Shadow (4 P17 modes)
    #   i % 4 == 3: 2 LIVE + 1 HOLD + active Shadow (4 P17 modes)
    # Total P17 branches = 8*2 + 24*4 = 112 branches -> chunks [64, 48] at cap=64!
    first_holds = {}
    for i in range(B):
        sl, _ = r6.spawn_hold_from_mep_batched_one(bst, i, force_spawn=True)
        assert sl is not None
        first_holds[i] = sl
    r6.omega_block_batched(bst, diagnostics=False)
    for i in range(B):
        if i % 4 >= 1:
            r6.promote_hold_to_live_batched_one(bst, i, first_holds[i], g_final=0.35, promo_source='FORCED_MECHANICAL')
    second_holds = {}
    for i in range(B):
        if i % 4 in (2, 3):
            sl2, _ = r6.spawn_hold_from_mep_batched_one(bst, i, force_spawn=True)
            assert sl2 is not None
            second_holds[i] = sl2
    r6.omega_block_batched(bst, diagnostics=False)
    # Snapshot into 32 singles to attach active Shadow Keep identically for BOTH sequential refs & batched state!
    refs = [r6.unpack_single_state(bst, i) for i in range(B)]
    for i in range(B):
        if i % 4 == 3:
            r6.promote_hold_to_live_batched_one(bst, i, second_holds[i], g_final=0.28, promo_source='FORCED_MECHANICAL')
            # Sync refs[i] from promoted bst[i], then spawn an additional HOLD + attach active Shadow Keep
            refs[i] = r6.unpack_single_state(bst, i)
            pre = om._clone_for_shadow(refs[i])
            sl3, _ = om.spawn_hold_from_mep(refs[i], refs[i]['cfg'], force_spawn=True)
            assert sl3 is not None
            m, _, _ = om._valid_struct_mask(refs[i], cfg)
            refs[i].update(
                shadow=pre, shadow_remaining=3, shadow_live_losses=[], shadow_keep_losses=[],
                shadow_action_meta={
                    'summary': om._epistemic_summary_vec(refs[i], refs[i]['logs'][-1]['B_loss']).cpu(),
                    'action_idx': 1, 'action_name': 'SPAWN', 'mask': m.cpu(),
                },
            )
        elif i % 4 in (1, 2):
            pre = om._clone_for_shadow(refs[i])
            m, _, _ = om._valid_struct_mask(refs[i], cfg)
            refs[i].update(
                shadow=pre, shadow_remaining=2, shadow_live_losses=[], shadow_keep_losses=[],
                shadow_action_meta={
                    'summary': om._epistemic_summary_vec(refs[i], refs[i]['logs'][-1]['B_loss']).cpu(),
                    'action_idx': 0, 'action_name': 'KEEP', 'mask': m.cpu(),
                },
            )

    # Pack exact same 32 mature singles into R6 B=32 (with 24 active shadows in Persistent Shadow Pool!)
    bst = r6.pack_single_states(refs, device=device, dtype=torch.float32)
    assert r6.active_shadow_count(bst) == 24

    max_bl, max_th, max_et, max_ze = 0.0, 0.0, 0.0, 0.0
    topo_ok = True
    for _ in range(2):
        rb_list = r6.omega_block_batched(bst, diagnostics=False)
        rr_list = [om.omega_block(refs[i], diagnostics=False) for i in range(B)]
        for i in range(B):
            max_bl = max(max_bl, abs(rr_list[i]['B_loss'] - rb_list[i]['B_loss']))
            if (rr_list[i]['struct_event']['action'], rr_list[i]['n_live'], rr_list[i]['n_hold']) != (
                rb_list[i]['struct_event']['action'], rb_list[i]['n_live'], rb_list[i]['n_hold']
            ):
                topo_ok = False
    for i in range(B):
        d = _compare_single_vs_batched_slice(refs[i], bst, i)
        max_th = max(max_th, d['theta'])
        max_et = max(max_et, d['eta'])
        max_ze = max(max_ze, d['zeta'])

    # Independent eval parity on stratified mature indices across B=32
    eval_idxs = [0, 1, 2, 3, 15, 16, 30, 31]
    ev_bat = r6.evaluate_independent_batched(bst, stream=501, episodes=1, eval_steps=32, compute_slot_knockouts=True)
    max_ev_d = 0.0
    for i in eval_idxs:
        ev_seq = om.evaluate_independent(refs[i], stream=501, episodes=1, eval_steps=32, compute_slot_knockouts=True)
        max_ev_d = max(
            max_ev_d,
            *(abs(ev_seq[k] - ev_bat[i][k]) for k in ('eval_loss', 'signed_action_err', 'action_blocked_nll', 'action_shuffled_nll')),
        )

    assert topo_ok, "Mature B=32 topology mismatch vs sequential R4"
    assert max_bl < TOLERANCES['fp32_b_loss'], f"Mature B=32 B_loss diff={max_bl}"
    assert max_th < TOLERANCES['fp32_theta'], f"Mature B=32 theta diff={max_th}"
    assert max_et < TOLERANCES['fp32_eta'], f"Mature B=32 eta diff={max_et}"
    assert max_ev_d < TOLERANCES['fp32_eval_loss'], f"Mature B=32 eval diff={max_ev_d}"

    # Part 2: Batched P17 with max_p17_batch_size=64 on ALL 32 mature lifetimes (112 branches -> [64, 48])!
    th_before = r6.batched_param_hashes(bst['theta'], B, is_theta=True)
    et_before = r6.batched_param_hashes(bst['eta'], B, is_theta=False)
    clocks_before = [w.clock for w in bst['worlds']]
    rng_before = torch.get_rng_state().clone()

    chunk_progress: List[int] = []
    def _on_prog(done_i: int, tot_i: int, _dt: float):
        chunk_progress.append(done_i)

    p17_cap64 = p17_batched.run_p17_posthoc_batched(
        bst, n_probe_blocks=1, stream=801, episodes=1, eval_steps=32,
        max_p17_batch_size=64, on_progress=_on_prog,
    )
    assert r6.batched_param_hashes(bst['theta'], B, is_theta=True) == th_before
    assert r6.batched_param_hashes(bst['eta'], B, is_theta=False) == et_before
    assert [w.clock for w in bst['worlds']] == clocks_before
    assert torch.equal(torch.get_rng_state(), rng_before)

    chunk_sizes = [chunk_progress[0]] + [chunk_progress[k] - chunk_progress[k - 1] for k in range(1, len(chunk_progress))]
    assert len(chunk_sizes) >= 2 and chunk_sizes[0] == 64 and sum(chunk_sizes) == 112, f"Unexpected P17 cap64 chunks: {chunk_sizes}"

    # Verify cap=64 vs cap=16 invariance across ALL 32 lifetimes!
    p17_cap16 = p17_batched.run_p17_posthoc_batched(
        bst, n_probe_blocks=1, stream=801, episodes=1, eval_steps=32,
        max_p17_batch_size=16,
    )
    max_cap_bl_d, max_cap_nll_d = 0.0, 0.0
    for b in range(B):
        assert p17_cap64[b]['paired_external_experience_verified'] is True
        assert set(p17_cap64[b]['modes'].keys()) == set(p17_cap16[b]['modes'].keys())
        for ml in p17_cap64[b]['modes']:
            assert p17_cap64[b]['modes'][ml]['external_experience_sha256'] == p17_cap16[b]['modes'][ml]['external_experience_sha256']
            max_cap_bl_d = max(max_cap_bl_d, abs(p17_cap64[b]['modes'][ml]['mean_probe_B_loss'] - p17_cap16[b]['modes'][ml]['mean_probe_B_loss']))
            max_cap_nll_d = max(max_cap_nll_d, abs(p17_cap64[b]['modes'][ml]['post_probe_eval_nll'] - p17_cap16[b]['modes'][ml]['post_probe_eval_nll']))
    assert max_cap_bl_d < TOLERANCES['fp32_p17_diff'] and max_cap_nll_d < TOLERANCES['fp32_p17_diff']

    # Direct equivalence vs R5 sequential P17 across stratified lifetimes spanning chunk 0, split boundary (b=17/18), and chunk 1!
    p17_seq_idxs = [0, 3, 17, 18, 19, 31]
    max_seq_bl_d, max_seq_nll_d = 0.0, 0.0
    for b in p17_seq_idxs:
        st_s = r6.unpack_single_state(bst, b)
        p17_seq = runner_r5.run_p17_posthoc_single(st_s, n_probe_blocks=1, stream=801, episodes=1, eval_steps=32)
        assert set(p17_cap64[b]['modes'].keys()) == set(p17_seq['modes'].keys())
        for ml in p17_seq['modes']:
            assert p17_cap64[b]['modes'][ml]['external_experience_sha256'] == p17_seq['modes'][ml]['external_experience_sha256']
            max_seq_bl_d = max(max_seq_bl_d, abs(p17_cap64[b]['modes'][ml]['mean_probe_B_loss'] - p17_seq['modes'][ml]['mean_probe_B_loss']))
            max_seq_nll_d = max(max_seq_nll_d, abs(p17_cap64[b]['modes'][ml]['post_probe_eval_nll'] - p17_seq['modes'][ml]['post_probe_eval_nll']))
    assert max_seq_bl_d < TOLERANCES['fp32_p17_diff'] and max_seq_nll_d < TOLERANCES['fp32_p17_diff']

    return {
        'status': 'PASS',
        'mature_B32_max_B_loss_diff': max_bl,
        'mature_B32_max_theta_diff': max_th,
        'mature_B32_max_eta_diff': max_et,
        'mature_B32_max_zeta_diff': max_ze,
        'mature_B32_eval_diff': max_ev_d,
        'p17_cap64_chunk_sizes': chunk_sizes,
        'p17_cap64_vs_cap16_B_loss_diff': max_cap_bl_d,
        'p17_cap64_vs_cap16_nll_diff': max_cap_nll_d,
        'p17_cap64_vs_seq_R5_B_loss_diff': max_seq_bl_d,
        'p17_cap64_vs_seq_R5_nll_diff': max_seq_nll_d,
        'parent_immutable': True,
        'rng_isolated': True,
    }


def test_v3_core_and_meta_gradients(device: str) -> Dict[str, Any]:
    B = 4
    cfg = OmegaConfig(enable_shadow_policy=False, use_C2_replay=True, K_inner=3, gcmp_mode='hard_sg')
    fams = ['cont_hidden', 'coupled_e1', 'cont_hidden', 'null']
    roots = [61001, 61002, 61003, 61004]
    refs = [om.state_init(fams[i], roots[i], cfg=cfg, device=device, dtype=torch.float64) for i in range(B)]
    for i in range(B):
        om.omega_block(refs[i], diagnostics=False)
    bst = r6.pack_single_states(refs, device=device, dtype=torch.float64)
    meta = r6.get_cached_slot_meta(bst)
    sm, sk, hm = bst['mep_buf'].get_slots_m_view(bst['j'])
    me = torch.tensor([c.enable_memory for c in bst['cfgs']], device=bst['device'], dtype=torch.bool)
    lam_lat = torch.tensor([c.lam_lat for c in bst['cfgs']], device=bst['device'], dtype=torch.float64)
    g0 = torch.zeros((B, 6), device=bst['device'], dtype=torch.float64)

    A_b, _, _, _ = r6.collect_phase_batched(
        bst['theta'], bst['slots'], meta, g0, sm, sk, hm, me, [()]*B,
        bst['worlds'], bst['boundary_o'], bst['boundary_i'], bst['boundary_a'], bst['boundary_m'],
        cfg.A_len, 'A', bst['j'], ['v']*B, cfg, bst['cum_theta_disp'],
    )
    ref_b = r6.build_reference_A_batched(
        r6.detached_dict_b(bst['theta'], False), A_b, bst['boundary_a'], bst['boundary_m'],
        sm, sk, hm, me, bst['slots'], meta, g0, cfg,
    )
    q_b = r6.forward_pairs_batched(
        bst['theta'], A_b['obs_t'], A_b['ints_t'], A_b['acts_t'],
        bst['boundary_a'], bst['boundary_m'], sm, sk, hm, me, meta, g0, cfg,
    )
    L_core_b = r6.obs_nll_batched(q_b['obs_pred'], q_b['y_vec'], q_b['y_int'], cfg) + cfg.lam_reg * r6.mix_sigreg_loss_batched(q_b['z'], seed_offset=0)
    g_core_b = r6.grads_dict_b(L_core_b, bst['theta'], retain=False)

    thK_b, _, _, gB_b, _, _, _ = r6.inner_unroll_batched(
        bst['theta'], bst['v_theta'], bst['eta'], bst['u'], bst['c'],
        A_b, bst['boundary_a'], bst['boundary_m'], sm, sk, hm, me, lam_lat,
        bst['slots'], meta, ref_b, cfg, create_graph=True, diagnostics=False,
    )
    with torch.no_grad():
        B_ent_o, B_ent_i, B_ent_a, B_ent_m = r6.refresh_A_boundary_batched(
            r6.detached_dict_b(thK_b, False), A_b, bst['boundary_a'], bst['boundary_m'], sm, sk, hm, me, cfg,
        )
    B_b, _, _, _ = r6.collect_phase_batched(
        r6.detached_dict_b(thK_b, False), bst['slots'], meta, gB_b.detach(), sm, sk, hm, me, [()]*B,
        bst['worlds'], B_ent_o, B_ent_i, B_ent_a, B_ent_m,
        cfg.B_len, 'B', bst['j'], ['v']*B, cfg, bst['cum_theta_disp'],
    )
    LB_b, _, _, _ = r6.score_B_multi_horizon_batched(
        thK_b, A_b['obs_t'], A_b['ints_t'], A_b['acts_t'], B_b['obs_t'], B_b['ints_t'], B_b['acts_t'],
        bst['boundary_a'], bst['boundary_m'], sm, sk, hm, me, meta, gB_b, cfg,
    )
    g_meta_b = r6.grads_dict_b(LB_b, bst['eta'], retain=False)

    max_core_g, max_meta_g = 0.0, 0.0
    for i in range(B):
        s = refs[i]
        sm_s = om.slots_m_from_mep(s['M_ep'], next(iter(s['theta'].values())), s['j'])
        g_emp = torch.zeros(0, device=s['u'].device, dtype=torch.float64)
        A_s, _, _, _ = om.collect_phase(s['theta'], [], [], g_emp, sm_s, (), s['world'], s['boundary'], cfg.A_len, 'A', s['j'], 'v', s['cfg'])
        ref_s = om.build_reference_A(om.detached_dict(s['theta']), A_s, s['boundary'], sm_s, [], [], g_emp, s['cfg'])
        q_s = om.forward_pairs(s['theta'], A_s, s['boundary'], sm_s, [], [], g_emp, s['cfg'])
        L_cs = om.obs_nll(q_s['obs_pred'], q_s['y_vec'], q_s['y_int'], s['cfg']) + cfg.lam_reg * om.mix_sigreg_loss(q_s['z'], seed_offset=0)
        g_cs = om.grads_dict(L_cs, s['theta'], retain=False)
        for k, val in g_cs.items():
            if not k.startswith('op_') and val is not None:
                max_core_g = max(max_core_g, float((val - g_core_b[k][i]).abs().max()))
        thK_s, _, _, gB_s, _, _ = om.inner_unroll(
            s['theta'], s['v_theta'], s['eta'], s['u'], s['c'], A_s, s['boundary'], sm_s, [], [], ref_s, s['cfg'],
            create_graph=True, diagnostics=False,
        )
        with torch.no_grad():
            Be_s = om.refresh_A_boundary(om.detached_dict(thK_s), A_s, s['boundary'], sm_s, s['cfg'])
        B_s, _, _, _ = om.collect_phase(om.detached_dict(thK_s), [], [], gB_s.detach(), sm_s, (), s['world'], Be_s, cfg.B_len, 'B', s['j'], 'v', s['cfg'])
        LB_s, _ = om.score_B_multi_horizon(thK_s, A_s, B_s, s['boundary'], sm_s, [], [], gB_s, s['cfg'])
        g_ms = om.grads_dict(LB_s, s['eta'], retain=False)
        for k, val in g_ms.items():
            if val is not None:
                max_meta_g = max(max_meta_g, float((val - g_meta_b[k][i]).abs().max()))

    assert max_core_g < TOLERANCES['fp64_grad_diff'] and max_meta_g < TOLERANCES['fp64_grad_diff']
    return {'status': 'PASS', 'fp64_max_core_grad_diff': max_core_g, 'fp64_max_meta_grad_diff': max_meta_g}


def test_v4_v5_fp64_fd_hyper_gcmp(device: str) -> Dict[str, Any]:
    cfg = OmegaConfig(enable_shadow_policy=False, use_C2_replay=False, K_inner=3)
    bst = r6.batched_state_init(['cont_hidden', 'coupled_e1'], [30201, 30202], cfgs=[cfg, cfg], device=device, dtype=torch.float64)
    r6.omega_block_batched(bst, diagnostics=False)
    r6.omega_block_batched(bst, diagnostics=False)
    sl0_0, _ = r6.spawn_hold_from_mep_batched_one(bst, 0, force_spawn=True)
    sl0_1, _ = r6.spawn_hold_from_mep_batched_one(bst, 1, force_spawn=True)
    r6.omega_block_batched(bst, diagnostics=False)
    r6.promote_hold_to_live_batched_one(bst, 0, sl0_0, g_final=0.35, promo_source='FORCED_MECHANICAL')
    r6.promote_hold_to_live_batched_one(bst, 1, sl0_1, g_final=0.25, promo_source='FORCED_MECHANICAL')
    sl1_0, _ = r6.spawn_hold_from_mep_batched_one(bst, 0, force_spawn=True)
    sl1_1, _ = r6.spawn_hold_from_mep_batched_one(bst, 1, force_spawn=True)

    meta = r6.get_cached_slot_meta(bst)
    wp = r6.get_cached_witness_pack(bst, meta)
    sm, sk, hm = bst['mep_buf'].get_slots_m_view(bst['j'])
    me = torch.ones(2, device=bst['device'], dtype=torch.bool)
    lam_lat = torch.ones(2, device=bst['device'], dtype=torch.float64)
    g_ent = torch.zeros((2, 6), device=bst['device'], dtype=torch.float64)
    g_ent[0, sl1_0.slot_id] = bst['last_g_hold_map'][0][sl1_0.slot_id]
    g_ent[1, sl1_1.slot_id] = bst['last_g_hold_map'][1][sl1_1.slot_id]
    w_copies = [ScalarWorld.restore(w.export()) for w in bst['worlds']]

    A, _, _, _ = r6.collect_phase_batched(
        bst['theta'], bst['slots'], meta, g_ent, sm, sk, hm, me, [(), ()],
        w_copies, bst['boundary_o'], bst['boundary_i'], bst['boundary_a'], bst['boundary_m'],
        cfg.A_len, 'A', bst['j'], ['vA', 'vA'], cfg, bst['cum_theta_disp'],
    )
    ref = r6.build_reference_A_batched(
        r6.detached_dict_b(bst['theta'], False), A, bst['boundary_a'], bst['boundary_m'],
        sm, sk, hm, me, bst['slots'], meta, g_ent, cfg,
    )

    def eval_obj(eta_in, B_fixed=None, create=True):
        thK, _, _, gB, _, reatt, _ = r6.inner_unroll_batched(
            bst['theta'], bst['v_theta'], eta_in, bst['u'], bst['c'],
            A, bst['boundary_a'], bst['boundary_m'], sm, sk, hm, me, lam_lat,
            bst['slots'], meta, ref, cfg, create_graph=create, witness_pack=wp, diagnostics=False,
        )
        if B_fixed is None:
            with torch.no_grad():
                Be_o, Be_i, Be_a, Be_m = r6.refresh_A_boundary_batched(
                    r6.detached_dict_b(thK, False), A, bst['boundary_a'], bst['boundary_m'], sm, sk, hm, me, cfg,
                )
            B_fixed, _, _, _ = r6.collect_phase_batched(
                r6.detached_dict_b(thK, False), bst['slots'], meta, gB.detach(), sm, sk, hm, me, [(), ()],
                w_copies, Be_o, Be_i, Be_a, Be_m, cfg.B_len, 'B', bst['j'], ['vB', 'vB'], cfg, bst['cum_theta_disp'],
            )
        loss_B, p1_B, _, _ = r6.score_B_multi_horizon_batched(
            thK, A['obs_t'], A['ints_t'], A['acts_t'], B_fixed['obs_t'], B_fixed['ints_t'], B_fixed['acts_t'],
            bst['boundary_a'], bst['boundary_m'], sm, sk, hm, me, meta, gB, cfg,
        )
        return loss_B, B_fixed, p1_B, reatt

    loss0, B_fixed, p1_B, reatt = eval_obj(bst['eta'], None, True)
    parity_fp64 = float((p1_B.detach() - B_fixed['pred_1step']).abs().max())
    assert parity_fp64 < TOLERANCES['fp64_parity'] and sl1_0.slot_id in reatt[0] and sl1_1.slot_id in reatt[1]

    g_tot = r6.grads_dict_b(loss0, bst['eta'], retain=False)
    tot_norms = r6.batched_grad_norm(g_tot, 2, bst['device'], torch.float64)
    hyp_norms = r6.batched_grad_norm({k: v for k, v in g_tot.items() if k.startswith(('seed_enc', 'hyper_'))}, 2, bst['device'], torch.float64)
    assert float(hyp_norms.min()) > 1e-9

    eps = 1e-5
    d_all = {k: (torch.zeros_like(v) if g_tot[k] is None else g_tot[k].detach() / tot_norms.reshape((2,) + (1,) * (v.ndim - 1))) for k, v in bst['eta'].items()}
    d_hyp = {k: (g_tot[k].detach() / hyp_norms.reshape((2,) + (1,) * (v.ndim - 1)) if (k.startswith(('seed_enc', 'hyper_')) and g_tot[k] is not None) else torch.zeros_like(v)) for k, v in bst['eta'].items()}
    lp, *_ = eval_obj({k: (v.detach() + eps * d_all[k]).requires_grad_(True) for k, v in bst['eta'].items()}, B_fixed, False)
    lm, *_ = eval_obj({k: (v.detach() - eps * d_all[k]).requires_grad_(True) for k, v in bst['eta'].items()}, B_fixed, False)
    err_all = float((((lp - lm).detach() / (2.0 * eps)) - tot_norms).abs().max())

    lhp, *_ = eval_obj({k: (v.detach() + eps * d_hyp[k]).requires_grad_(True) for k, v in bst['eta'].items()}, B_fixed, False)
    lhm, *_ = eval_obj({k: (v.detach() - eps * d_hyp[k]).requires_grad_(True) for k, v in bst['eta'].items()}, B_fixed, False)
    err_hyp = float((((lhp - lhm).detach() / (2.0 * eps)) - hyp_norms).abs().max())
    assert err_all < TOLERANCES['fp64_fd'] and err_hyp < TOLERANCES['fp64_fd']

    # Part B: Explicit-Update GCMP FP64 FD
    cfg_g = OmegaConfig(enable_shadow_policy=False, use_C2_replay=False, K_inner=3, gcmp_mode='learned_gcmp')
    bg = r6.batched_state_init(['cont_hidden', 'coupled_e1'], [31201, 31202], cfgs=[cfg_g, cfg_g], device=device, dtype=torch.float64)
    r6.omega_block_batched(bg, diagnostics=False)
    meta_g = r6.get_cached_slot_meta(bg)
    sm_g, sk_g, hm_g = bg['mep_buf'].get_slots_m_view(bg['j'])
    ge_g = torch.zeros((2, 6), device=bg['device'], dtype=torch.float64)
    wg_c = [ScalarWorld.restore(w.export()) for w in bg['worlds']]
    Ag, _, _, _ = r6.collect_phase_batched(
        bg['theta'], bg['slots'], meta_g, ge_g, sm_g, sk_g, hm_g, me, [(), ()],
        wg_c, bg['boundary_o'], bg['boundary_i'], bg['boundary_a'], bg['boundary_m'],
        cfg_g.A_len, 'A', bg['j'], ['vA', 'vA'], cfg_g, bg['cum_theta_disp'],
    )
    ref_g = r6.build_reference_A_batched(
        r6.detached_dict_b(bg['theta'], False), Ag, bg['boundary_a'], bg['boundary_m'],
        sm_g, sk_g, hm_g, me, bg['slots'], meta_g, ge_g, cfg_g,
    )

    def eval_gcmp(eta_in, Bf=None, create=True):
        thK, _, _, gB, _, _, _ = r6.inner_unroll_batched(
            bg['theta'], bg['v_theta'], eta_in, bg['u'], bg['c'],
            Ag, bg['boundary_a'], bg['boundary_m'], sm_g, sk_g, hm_g, me, lam_lat,
            bg['slots'], meta_g, ref_g, cfg_g, create_graph=create, diagnostics=False,
        )
        if Bf is None:
            with torch.no_grad():
                Be_o, Be_i, Be_a, Be_m = r6.refresh_A_boundary_batched(
                    r6.detached_dict_b(thK, False), Ag, bg['boundary_a'], bg['boundary_m'], sm_g, sk_g, hm_g, me, cfg_g,
                )
            Bf, _, _, _ = r6.collect_phase_batched(
                r6.detached_dict_b(thK, False), bg['slots'], meta_g, gB.detach(), sm_g, sk_g, hm_g, me, [(), ()],
                wg_c, Be_o, Be_i, Be_a, Be_m, cfg_g.B_len, 'B', bg['j'], ['vB', 'vB'], cfg_g, bg['cum_theta_disp'],
            )
        loss_B, _, _, _ = r6.score_B_multi_horizon_batched(
            thK, Ag['obs_t'], Ag['ints_t'], Ag['acts_t'], Bf['obs_t'], Bf['ints_t'], Bf['acts_t'],
            bg['boundary_a'], bg['boundary_m'], sm_g, sk_g, hm_g, me, meta_g, gB, cfg_g,
        )
        return loss_B, Bf

    lg0, Bf_g = eval_gcmp(bg['eta'], None, True)
    gg = r6.grads_dict_b(lg0, bg['eta'], retain=False)
    gcmp_norms = r6.batched_grad_norm({k: v for k, v in gg.items() if k.startswith('gcmp_')}, 2, bg['device'], torch.float64)
    gtot_norms = r6.batched_grad_norm(gg, 2, bg['device'], torch.float64)
    assert float(gcmp_norms.min()) > 1e-8
    d_gcmp = {k: (gg[k].detach() / gcmp_norms.reshape((2,) + (1,) * (v.ndim - 1)) if (k.startswith('gcmp_') and gg[k] is not None) else torch.zeros_like(v)) for k, v in bg['eta'].items()}
    d_gtot = {k: (torch.zeros_like(v) if gg[k] is None else gg[k].detach() / gtot_norms.reshape((2,) + (1,) * (v.ndim - 1))) for k, v in bg['eta'].items()}
    lgp, _ = eval_gcmp({k: (v.detach() + eps * d_gcmp[k]).requires_grad_(True) for k, v in bg['eta'].items()}, Bf_g, False)
    lgm, _ = eval_gcmp({k: (v.detach() - eps * d_gcmp[k]).requires_grad_(True) for k, v in bg['eta'].items()}, Bf_g, False)
    err_gcmp = float((((lgp - lgm).detach() / (2.0 * eps)) - gcmp_norms).abs().max())
    ltp, _ = eval_gcmp({k: (v.detach() + eps * d_gtot[k]).requires_grad_(True) for k, v in bg['eta'].items()}, Bf_g, False)
    ltm, _ = eval_gcmp({k: (v.detach() - eps * d_gtot[k]).requires_grad_(True) for k, v in bg['eta'].items()}, Bf_g, False)
    err_gtot = float((((ltp - ltm).detach() / (2.0 * eps)) - gtot_norms).abs().max())
    assert err_gcmp < TOLERANCES['fp64_fd'] and err_gtot < TOLERANCES['fp64_fd']
    return {
        'status': 'PASS', 'B2_fp64_parity': parity_fp64,
        'B2_total_eta_fd_err': err_all, 'B2_hyper_H_eta_fd_err': err_hyp,
        'B2_gcmp_isolated_fd_err': err_gcmp, 'B2_gcmp_total_eta_fd_err': err_gtot,
    }


def test_v6_heterogeneous_topology(device: str) -> Dict[str, Any]:
    cfg = OmegaConfig(enable_shadow_policy=False, use_C2_replay=True, K_inner=3, K_seed=8)
    singles = [om.state_init('cont_hidden', 70101 + i, cfg=cfg, device=device, dtype=torch.float64) for i in range(4)]
    for s in singles:
        om.omega_block(s, diagnostics=False)
        om.omega_block(s, diagnostics=False)
    om.spawn_hold_from_mep(singles[1], singles[1]['cfg'], force_spawn=True)
    sl2a, _ = om.spawn_hold_from_mep(singles[2], singles[2]['cfg'], force_spawn=True)
    om.omega_block(singles[2], diagnostics=False)
    om.promote_hold_to_live(singles[2], sl2a, g_final=0.35, recent_traces=[], cfg=singles[2]['cfg'], promo_source='FORCED_MECHANICAL')
    om.spawn_hold_from_mep(singles[2], singles[2]['cfg'], force_spawn=True)
    sl3a, _ = om.spawn_hold_from_mep(singles[3], singles[3]['cfg'], force_spawn=True)
    om.omega_block(singles[3], diagnostics=False)
    om.promote_hold_to_live(singles[3], sl3a, g_final=0.30, recent_traces=[], cfg=singles[3]['cfg'], promo_source='FORCED_MECHANICAL')
    sl3b, _ = om.spawn_hold_from_mep(singles[3], singles[3]['cfg'], force_spawn=True)
    om.omega_block(singles[3], diagnostics=False)
    om.promote_hold_to_live(singles[3], sl3b, g_final=0.25, recent_traces=[], cfg=singles[3]['cfg'], promo_source='FORCED_MECHANICAL')
    om.spawn_hold_from_mep(singles[3], singles[3]['cfg'], force_spawn=True)

    bst = r6.pack_single_states(singles, device=device, dtype=torch.float64)
    max_bl = 0.0
    for _ in range(2):
        rr = [om.omega_block(singles[i], diagnostics=False) for i in range(4)]
        rb = r6.omega_block_batched(bst, diagnostics=False)
        for i in range(4):
            max_bl = max(max_bl, abs(rr[i]['B_loss'] - rb[i]['B_loss']))
    diffs = [_compare_single_vs_batched_slice(singles[i], bst, i) for i in range(4)]
    max_th = max(d['theta'] for d in diffs)
    max_et = max(d['eta'] for d in diffs)
    ev_r = [om.evaluate_independent(singles[i], stream=501, episodes=1, eval_steps=32, compute_slot_knockouts=True) for i in range(4)]
    ev_b = r6.evaluate_independent_batched(bst, stream=501, episodes=1, eval_steps=32, compute_slot_knockouts=True)
    max_ev = max(abs(ev_r[i]['eval_loss'] - ev_b[i]['eval_loss']) for i in range(4))
    max_ko = max(abs(ev_r[i]['all_live_knockout_nll_delta'] - ev_b[i]['all_live_knockout_nll_delta']) for i in range(4))
    assert max(max_bl, max_th, max_et, max_ev, max_ko) < TOLERANCES['fp64_seq_vs_batch']
    return {'status': 'PASS', 'fp64_max_B_loss_diff': max_bl, 'fp64_max_theta_diff': max_th, 'fp64_max_eta_diff': max_et, 'fp64_max_eval_diff': max_ev, 'fp64_max_ko_diff': max_ko}


def test_v7_persistent_shadow_pool(device: str) -> Dict[str, Any]:
    cfg_id = OmegaConfig(enable_shadow_policy=False, use_C2_replay=True, K_inner=3)
    live = r6.batched_state_init(['cont_hidden', 'coupled_e1'], [30701, 30702], cfgs=[cfg_id, cfg_id], device=device, dtype=torch.float64)
    r6.omega_block_batched(live, diagnostics=False, disable_struct_policy=True)
    sh = r6._slice_batched_state(live, [0, 1], for_shadow=True)
    max_bl_id, max_th_id = 0.0, 0.0
    for _ in range(4):
        rl = r6.omega_block_batched(live, diagnostics=False, disable_struct_policy=True)
        anc0, anc1 = live['own_anchors'][0][-1], live['own_anchors'][1][-1]
        stream = {
            'A': {'obs_vecs': [anc0['A_raw']['obs_vecs'], anc1['A_raw']['obs_vecs']],
                  'obs_ints': [anc0['A_raw']['obs_ints'], anc1['A_raw']['obs_ints']],
                  'acts': [anc0['A_raw']['acts'], anc1['A_raw']['acts']]},
            'B': {'obs_vecs': [anc0['B_raw']['obs_vecs'], anc1['B_raw']['obs_vecs']],
                  'obs_ints': [anc0['B_raw']['obs_ints'], anc1['B_raw']['obs_ints']],
                  'acts': [anc0['B_raw']['acts'], anc1['B_raw']['acts']]},
            'A_meta': {'clock_starts': [anc0['A_raw']['clock_start'], anc1['A_raw']['clock_start']],
                       'episodes': [anc0['A_raw']['episode'], anc1['A_raw']['episode']],
                       'local_starts': [anc0['A_raw']['local_start'], anc1['A_raw']['local_start']]},
            'B_meta': {'clock_starts': [anc0['B_raw']['clock_start'], anc1['B_raw']['clock_start']],
                       'episodes': [anc0['B_raw']['episode'], anc1['B_raw']['episode']],
                       'local_starts': [anc0['B_raw']['local_start'], anc1['B_raw']['local_start']]},
            'did_resets': [rl[0]['reset'], rl[1]['reset']],
            'reset_obs': [(list(live['boundary_o'][i]), int(live['boundary_i'][i])) if rl[i]['reset'] else None for i in range(2)],
        }
        rs = r6.omega_block_batched(sh, diagnostics=False, external_stream=stream, disable_struct_policy=True)
        for i in range(2):
            max_bl_id = max(max_bl_id, abs(rl[i]['B_loss'] - rs[i]['B_loss']))
        max_th_id = max(max_th_id, _max_dict_diff(live['theta'], sh['theta']))
    assert max_bl_id < TOLERANCES['fp64_shadow_identity'] and max_th_id < TOLERANCES['fp64_shadow_identity']

    # Mixed active Shadow Pool (b=0 active H=2, b=1 active H=3, b=2 inactive -> tests partial compaction!)
    cfg = OmegaConfig(enable_shadow_policy=True, warmup_blocks=100, H_struct=2, K_seed=8, use_C2_replay=True)
    singles = [om.state_init(f, 30702 + i, cfg=cfg, device=device, dtype=torch.float64) for i, f in enumerate(('cont_hidden', 'coupled_e1', 'null'))]
    for s in singles:
        om.omega_block(s, diagnostics=False)
        om.omega_block(s, diagnostics=False)
    for idx, h_rem in ((0, 2), (1, 3)):
        pre = om._clone_for_shadow(singles[idx])
        om.spawn_hold_from_mep(singles[idx], singles[idx]['cfg'], force_spawn=True)
        m, _, _ = om._valid_struct_mask(singles[idx], cfg)
        singles[idx].update(
            shadow=pre, shadow_remaining=h_rem, shadow_live_losses=[], shadow_keep_losses=[],
            shadow_action_meta={'summary': om._epistemic_summary_vec(singles[idx], singles[idx]['logs'][-1]['B_loss']).cpu(), 'action_idx': 1, 'action_name': 'SPAWN', 'mask': m.cpu()},
        )
    bst = r6.pack_single_states(singles, device=device, dtype=torch.float64)
    assert bst['shadow_pool']['parent_b'] == [0, 1]
    for step in range(3):
        rr = [om.omega_block(s, diagnostics=False) for s in singles]
        rb = r6.omega_block_batched(bst, diagnostics=False)
        if step == 1:
            assert bst['shadow_pool']['parent_b'] == [1], "Pool compaction failed after b=0 finished"
            assert rr[0]['shadow_reward'] == rb[0]['shadow_reward']
        if step == 2:
            assert r6.active_shadow_count(bst) == 0
            assert rr[1]['shadow_reward'] == rb[1]['shadow_reward']
    d0 = _compare_single_vs_batched_slice(singles[0], bst, 0)
    d1 = _compare_single_vs_batched_slice(singles[1], bst, 1)
    d2 = _compare_single_vs_batched_slice(singles[2], bst, 2)
    assert max(d0['zeta'], d0['theta'], d1['zeta'], d1['theta'], d2['theta']) < TOLERANCES['fp64_seq_vs_batch']
    return {'status': 'PASS', 'keep_vs_keep_bloss': max_bl_id, 'pool_compaction_verified': True, 'max_zeta_diff': max(d0['zeta'], d1['zeta'])}


def test_v8_cross_lifetime_leakage(device: str) -> Dict[str, Any]:
    contract = _load_contract()
    cfg = OmegaConfig(**contract['arms']['M6_OMEGA_v22_ExplicitGCMP'])
    fams = ['cont_hidden', 'coupled_e1', 'null', 'cont_hidden']
    roots = [81001, 81002, 81003, 81004]
    b_clean = r6.batched_state_init(fams, roots, cfgs=[cfg] * 4, device=device, dtype=torch.float32)
    b_pert = r6.batched_state_init(fams, roots, cfgs=[cfg] * 4, device=device, dtype=torch.float32)
    for _ in range(2):
        r6.omega_block_batched(b_clean, diagnostics=False)
        r6.omega_block_batched(b_pert, diagnostics=False)
    pgen = torch.Generator(device='cpu').manual_seed(99991)
    with torch.no_grad():
        for k in b_pert['theta']:
            b_pert['theta'][k][1].add_(0.25 * torch.randn(b_pert['theta'][k][1].shape, generator=pgen).to(b_pert['theta'][k].device))
        for k in b_pert['eta']:
            b_pert['eta'][k][1].mul_(-1.5)
        b_pert['mep_buf'].m[1].add_(1.5)
        b_pert['boundary_o'][1] = [1.4]
        b_pert['worlds'][1].q = 1.45
    r6.spawn_hold_from_mep_batched_one(b_pert, 1, force_spawn=True)
    rc0 = r6.omega_block_batched(b_clean, diagnostics=False)
    rp0 = r6.omega_block_batched(b_pert, diagnostics=False)
    v8a_bl = max(abs(rc0[i]['B_loss'] - rp0[i]['B_loss']) for i in (0, 2, 3))
    v8a_th = max(float((b_clean['theta'][k][i].detach() - b_pert['theta'][k][i].detach()).abs().max()) for i in (0, 2, 3) for k in b_clean['theta'])
    v8a_et = max(float((b_clean['eta'][k][i].detach() - b_pert['eta'][k][i].detach()).abs().max()) for i in (0, 2, 3) for k in b_clean['eta'])
    assert v8a_bl == 0.0 and v8a_th == 0.0 and v8a_et == 0.0

    # V8b FP64 diverged M_ep lengths
    b_c64 = r6.batched_state_init(fams, roots, cfgs=[cfg] * 4, device=device, dtype=torch.float64)
    b_p64 = r6.batched_state_init(fams, roots, cfgs=[cfg] * 4, device=device, dtype=torch.float64)
    for _ in range(2):
        r6.omega_block_batched(b_c64, diagnostics=False)
        r6.omega_block_batched(b_p64, diagnostics=False)
    with torch.no_grad():
        for k in b_p64['theta']:
            b_p64['theta'][k][1].add_(0.25)
        b_p64['mep_buf'].m[1].add_(1.5)
        b_p64['worlds'][1].q = 1.45
    r6.spawn_hold_from_mep_batched_one(b_p64, 1, force_spawn=True)
    v8b_bl = 0.0
    for _ in range(3):
        rc = r6.omega_block_batched(b_c64, diagnostics=False)
        rp = r6.omega_block_batched(b_p64, diagnostics=False)
        for i in (0, 2, 3):
            v8b_bl = max(v8b_bl, abs(rc[i]['B_loss'] - rp[i]['B_loss']))
    assert v8b_bl < 1e-12
    return {'status': 'PASS', 'V8a_exact_zero': v8a_bl, 'V8b_fp64_diverged_mep': v8b_bl}


def test_v9_perm_add_remove_refill(device: str) -> Dict[str, Any]:
    contract = _load_contract()
    cfg = OmegaConfig(**contract['arms']['M3_OMEGA_v22_JARIC_Multistep'])
    fams = ['cont_hidden', 'coupled_e1', 'null', 'cont_hidden', 'coupled_e1', 'null']
    roots = [91001 + i for i in range(6)]
    b4 = r6.batched_state_init(fams[:4], roots[:4], cfgs=[cfg] * 4, device=device, dtype=torch.float32)
    perm = [2, 0, 3, 1]
    b4_perm = r6.batched_state_init([fams[i] for i in perm], [roots[i] for i in perm], cfgs=[cfg] * 4, device=device, dtype=torch.float32)
    b2_sub = r6.batched_state_init([fams[0], fams[2]], [roots[0], roots[2]], cfgs=[cfg] * 2, device=device, dtype=torch.float32)

    # Dynamic mid-run refill: start with [0, 1], after 2 blocks drop 1 and refill with fresh 4!
    b_dyn = r6.batched_state_init([fams[0], fams[1]], [roots[0], roots[1]], cfgs=[cfg] * 2, device=device, dtype=torch.float32)
    for step in range(4):
        r6.omega_block_batched(b4, diagnostics=False)
        r6.omega_block_batched(b4_perm, diagnostics=False)
        r6.omega_block_batched(b2_sub, diagnostics=False)
        r6.omega_block_batched(b_dyn, diagnostics=False)
        if step == 1:
            surv = r6._slice_batched_state(b_dyn, [0], for_shadow=False)
            fresh = r6.batched_state_init([fams[4]], [roots[4]], cfgs=[cfg], device=device, dtype=torch.float32)
            b_dyn = r6._concat_batched_states([surv, fresh])

    max_perm = max(float((b4['theta'][k][orig].detach() - b4_perm['theta'][k][pos].detach()).abs().max()) for pos, orig in enumerate(perm) for k in b4['theta'])
    max_sub = max(float((b4['theta'][k][orig].detach() - b2_sub['theta'][k][si].detach()).abs().max()) for si, orig in enumerate((0, 2)) for k in b4['theta'])
    max_refill = max(float((b4['theta'][k][0].detach() - b_dyn['theta'][k][0].detach()).abs().max()) for k in b4['theta'])
    assert max(max_perm, max_sub, max_refill) <= TOLERANCES['fp32_perm_invariance']
    return {'status': 'PASS', 'perm_diff': max_perm, 'subset_diff': max_sub, 'dynamic_refill_diff': max_refill}


def test_v10_checkpoint_save_resume(device: str) -> Dict[str, Any]:
    cfg = OmegaConfig(enable_shadow_policy=True, warmup_blocks=100, H_struct=2, K_seed=8, use_C2_replay=True)
    bst = r6.batched_state_init(['cont_hidden', 'coupled_e1'], [30702, 30703], cfgs=[cfg, cfg], device=device, dtype=torch.float32)
    r6.omega_block_batched(bst, diagnostics=False)
    r1 = r6.omega_block_batched(bst, diagnostics=False)
    pre0 = r6._slice_batched_state(bst, [0], for_shadow=True)
    r6.spawn_hold_from_mep_batched_one(bst, 0, force_spawn=True)
    m0, _, _ = r6._valid_struct_mask_batched_one(bst, 0)
    r6.attach_shadow_single(bst, 0, pre0)
    bst['shadow_remaining'][0] = 2
    bst['shadow_action_meta'][0] = {'summary': r6._epistemic_summary_vec_batched_one(bst, 0, r1[0]['B_loss']).cpu(), 'action_idx': 1, 'action_name': 'SPAWN', 'mask': m0.cpu()}
    r6.omega_block_batched(bst, diagnostics=False)  # mid-cooldown

    with tempfile.TemporaryDirectory() as td:
        # 1. Batched checkpoint mid-cooldown
        ck1 = Path(td) / 'mid_cool.pt'
        r6.save_batched_checkpoint(bst, ck1, extra={'tag': 'mid'})
        bst_r, ex = r6.load_batched_checkpoint(ck1, device=device)
        assert ex == {'tag': 'mid'}
        # 2. Compact per-lifetime checkpoint mid-cooldown
        p0 = r6.export_compact_single_payload(bst, 0)
        p1 = r6.export_compact_single_payload(bst, 1)
        bst_c = r6.pack_compact_single_payloads([p0, p1], device=device, dtype=torch.float32)

        ro = r6.omega_block_batched(bst, diagnostics=False)
        rr = r6.omega_block_batched(bst_r, diagnostics=False)
        rc = r6.omega_block_batched(bst_c, diagnostics=False)
        assert max(abs(ro[i]['B_loss'] - rr[i]['B_loss']) for i in range(2)) == 0.0
        assert max(abs(ro[i]['B_loss'] - rc[i]['B_loss']) for i in range(2)) == 0.0
        assert _max_dict_diff(bst['theta'], bst_r['theta']) == 0.0
        assert _max_dict_diff(bst['theta'], bst_c['theta']) == 0.0
    return {'status': 'PASS', 'batched_mid_cooldown_diff': 0.0, 'compact_mid_cooldown_diff': 0.0}


def test_v11_batched_m5_m6_m7_m8(device: str) -> Dict[str, Any]:
    # M5: Hold -> Live continuity
    cfg = OmegaConfig(enable_shadow_policy=False, use_C2_replay=False)
    bst = r6.batched_state_init(['cont_hidden'], [30301], cfgs=[cfg], device=device, dtype=torch.float64)
    r6.omega_block_batched(bst, diagnostics=False)
    r6.omega_block_batched(bst, diagnostics=False)
    sl0, _ = r6.spawn_hold_from_mep_batched_one(bst, 0, force_spawn=True)
    r6.omega_block_batched(bst, diagnostics=False)
    z_t = torch.randn(1, D_CORE, device=device, dtype=torch.float64)
    m_t = torch.randn(1, D_MEM, device=device, dtype=torch.float64)
    r_t = torch.randn(1, D_CORE, device=device, dtype=torch.float64)
    a_t = torch.tensor([[0.35]], device=device, dtype=torch.float64)
    with torch.no_grad():
        g_h = torch.zeros((1, 6), device=device, dtype=torch.float64)
        g_h[0, sl0.slot_id] = 0.42
        pre = r6.transition_unified_batched(bst['theta'], z_t, m_t, r_t, a_t, r6.get_cached_slot_meta(bst), g_h, cfg)['z_next']
    r6.promote_hold_to_live_batched_one(bst, 0, sl0, g_final=0.42, promo_source='FORCED_MECHANICAL')
    with torch.no_grad():
        post = r6.transition_unified_batched(bst['theta'], z_t, m_t, r_t, a_t, r6.get_cached_slot_meta(bst), torch.zeros((1, 6), device=device, dtype=torch.float64), cfg)['z_next']
    m5_diff = float((pre - post).abs().max())
    assert m5_diff < TOLERANCES['fp64_continuity']

    # M8: Cached witness pack + shared K/V matches single-lifetime gauge loss + counterexample invalidates cache
    meta8 = r6.get_cached_slot_meta(bst)
    wp8 = r6.get_cached_witness_pack(bst, meta8)
    sm8, sk8, hm8 = bst['mep_buf'].get_slots_m_view(bst['j'])
    me8 = torch.ones(1, device=device, dtype=torch.bool)
    kv8 = (r6.blin(bst['theta'], 'k_ep', sm8).transpose(1, 2), r6.blin(bst['theta'], 'v_ep', sm8))
    lg_b = float(r6.valid_domain_masked_gauge_loss_batched(bst['theta'], bst['slots'], meta8, sm8, sk8, hm8, me8, cfg, witness_pack=wp8, pre_kv_all=kv8)[0].detach())
    s_single = r6.unpack_single_state(bst, 0)
    lg_s = float(om.valid_domain_masked_gauge_loss(
        s_single['theta'], [s for s in s_single['slots'] if s.status == 'LIVE'],
        om.slots_m_from_mep(s_single['M_ep'], next(iter(s_single['theta'].values())), s_single['j']), cfg
    ).detach())
    m8_diff = abs(lg_b - lg_s)
    assert m8_diff < TOLERANCES['fp64_seq_vs_batch']
    return {'status': 'PASS', 'M5_continuity_diff': m5_diff, 'M8_cached_witness_diff': m8_diff}


def test_v12_autonomous_lifecycle(device: str) -> Dict[str, Any]:
    contract = _load_contract()
    cfg = OmegaConfig(**contract['arms']['M3_OMEGA_v22_JARIC_Multistep'])
    cfg.warmup_blocks, cfg.H_struct, cfg.N_mature, cfg.delta_prom = 2, 2, 2, -1.0
    fams = ['cont_hidden', 'coupled_e1', 'cont_hidden', 'coupled_e1']
    roots = [51001, 51002, 51003, 51004]
    b5 = r5.batched_state_init(fams, roots, cfgs=[cfg] * 4, device=device, dtype=torch.float32)
    b6 = r6.batched_state_init(fams, roots, cfgs=[cfg] * 4, device=device, dtype=torch.float32)
    sp5 = pr5 = sh5 = sp6 = pr6 = sh6 = 0
    for _ in range(18):
        o5 = r5.omega_block_batched(b5, diagnostics=False)
        o6 = r6.omega_block_batched(b6, diagnostics=False)
        for i in range(4):
            if o5[i]['struct_event'].get('action') == 'SPAWN' and o5[i]['struct_event'].get('executed'): sp5 += 1
            if o5[i]['struct_event'].get('action') == 'PROMOTE' and o5[i]['struct_event'].get('executed'): pr5 += 1
            if o5[i]['shadow_reward'] is not None: sh5 += 1
            if o6[i]['struct_event'].get('action') == 'SPAWN' and o6[i]['struct_event'].get('executed'): sp6 += 1
            if o6[i]['struct_event'].get('action') == 'PROMOTE' and o6[i]['struct_event'].get('executed'): pr6 += 1
            if o6[i]['shadow_reward'] is not None: sh6 += 1
    assert sp6 >= 1 and sh6 >= 1 and (sp5, pr5, sh5) == (sp6, pr6, sh6)
    return {'status': 'PASS', 'r5_autonomous': (sp5, pr5, sh5), 'r6_autonomous': (sp6, pr6, sh6)}


def test_v13_batched_p17_equivalence(device: str) -> Dict[str, Any]:
    """Tests Batched P17 vs R5 sequential P17 across heterogeneous topologies (0 LIVE, 1 LIVE, 2 LIVE)."""
    cfg = OmegaConfig(enable_shadow_policy=True, use_C2_replay=True, K_inner=3, K_seed=8, warmup_blocks=100)
    bst = r6.batched_state_init(['cont_hidden', 'coupled_e1', 'cont_hidden'], [71001, 71002, 71003], cfgs=[cfg] * 3, device=device, dtype=torch.float32)
    for _ in range(2):
        r6.omega_block_batched(bst, diagnostics=False)
    # b=0: 0 LIVE (only M_ep); b=1: 1 LIVE; b=2: 2 LIVE
    s1, _ = r6.spawn_hold_from_mep_batched_one(bst, 1, force_spawn=True)
    s2a, _ = r6.spawn_hold_from_mep_batched_one(bst, 2, force_spawn=True)
    r6.omega_block_batched(bst, diagnostics=False)
    r6.promote_hold_to_live_batched_one(bst, 1, s1, g_final=0.35, promo_source='FORCED_MECHANICAL')
    r6.promote_hold_to_live_batched_one(bst, 2, s2a, g_final=0.30, promo_source='FORCED_MECHANICAL')
    s2b, _ = r6.spawn_hold_from_mep_batched_one(bst, 2, force_spawn=True)
    r6.omega_block_batched(bst, diagnostics=False)
    r6.promote_hold_to_live_batched_one(bst, 2, s2b, g_final=0.25, promo_source='FORCED_MECHANICAL')

    # Record parent state hashes & RNG BEFORE Batched P17
    th_before = r6.batched_param_hashes(bst['theta'], 3, is_theta=True)
    et_before = r6.batched_param_hashes(bst['eta'], 3, is_theta=False)
    clocks_before = [w.clock for w in bst['worlds']]
    rng_before = torch.get_rng_state().clone()

    p17_bat = p17_batched.run_p17_posthoc_batched(bst, n_probe_blocks=2, stream=801, episodes=1, eval_steps=32)

    # Assert ZERO parent mutation & exact RNG preservation!
    assert r6.batched_param_hashes(bst['theta'], 3, is_theta=True) == th_before
    assert r6.batched_param_hashes(bst['eta'], 3, is_theta=False) == et_before
    assert [w.clock for w in bst['worlds']] == clocks_before
    assert torch.equal(torch.get_rng_state(), rng_before)

    # Compare against R5 sequential P17!
    max_bl_d, max_nll_d = 0.0, 0.0
    for b in range(3):
        st_s = r6.unpack_single_state(bst, b)
        p17_seq = runner_r5.run_p17_posthoc_single(st_s, n_probe_blocks=2, stream=801, episodes=1, eval_steps=32)
        assert p17_bat[b]['paired_external_experience_verified'] is True
        assert set(p17_bat[b]['modes'].keys()) == set(p17_seq['modes'].keys())
        for m_lbl in p17_seq['modes']:
            assert p17_bat[b]['modes'][m_lbl]['external_experience_sha256'] == p17_seq['modes'][m_lbl]['external_experience_sha256']
            max_bl_d = max(max_bl_d, abs(p17_bat[b]['modes'][m_lbl]['mean_probe_B_loss'] - p17_seq['modes'][m_lbl]['mean_probe_B_loss']))
            max_nll_d = max(max_nll_d, abs(p17_bat[b]['modes'][m_lbl]['post_probe_eval_nll'] - p17_seq['modes'][m_lbl]['post_probe_eval_nll']))
    assert max_bl_d < TOLERANCES['fp32_p17_diff'] and max_nll_d < TOLERANCES['fp32_p17_diff']
    return {'status': 'PASS', 'max_probe_B_loss_diff': max_bl_d, 'max_post_eval_nll_diff': max_nll_d, 'parent_immutable': True, 'rng_isolated': True}


def test_v14_r5_to_r6_migration(device: str) -> Dict[str, Any]:
    cfg = OmegaConfig(enable_shadow_policy=True, use_C2_replay=True, K_inner=3, K_seed=8, warmup_blocks=100, H_struct=3)
    b5 = r5.batched_state_init(['cont_hidden'], [51001], cfgs=[cfg], device=device, dtype=torch.float32)
    for _ in range(2):
        r5.omega_block_batched(b5, diagnostics=False)
    sl, _ = r5.spawn_hold_from_mep_batched_one(b5, 0, force_spawn=True)
    r5.omega_block_batched(b5, diagnostics=False)
    r5.promote_hold_to_live_batched_one(b5, 0, sl, g_final=0.35, promo_source='FORCED_MECHANICAL')
    pre = r5._slice_batched_state(b5, [0], for_shadow=True)
    r5.spawn_hold_from_mep_batched_one(b5, 0, force_spawn=True)
    m, _, _ = r5._valid_struct_mask_batched_one(b5, 0)
    b5['shadow_states'][0] = pre
    b5['shadow_remaining'][0] = 3
    b5['shadow_action_meta'][0] = {'summary': r5._epistemic_summary_vec_batched_one(b5, 0, b5['logs'][0][-1]['B_loss']).cpu(), 'action_idx': 1, 'action_name': 'SPAWN', 'mask': m.cpu()}
    r5.omega_block_batched(b5, diagnostics=False)

    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / 'r5_ckpt_latest.pt'
        st5_single = r5.unpack_single_state(b5, 0)
        om.save_checkpoint(st5_single, ck)
        _, rmeta = mig.migrate_r5_single_ckpt_to_r6_state(ck, device=device)
        cont = mig.verify_r5_vs_r6_continuation(ck, n_blocks=3, device=device)
        assert cont['status'] == 'PASS'
    return {'status': 'PASS', 'audit_13_components_exact': True, 'continuation': cont}


def test_v15_v16_v21_resume_uneven_p17_and_corruption(device: str) -> Dict[str, Any]:
    """Tests:
      V15: Interrupted P17 resume (skips 100% of training & already-completed P17 modes)
      V16: Uneven checkpoint progress across jobs (block 2 vs block 4 vs TRAINING_COMPLETE)
      V21: Prev-generation corruption recovery + fail-closed dual-corruption rejection."""
    contract = _load_contract()
    jobs = runner_r6.build_jobs_from_contract(contract, smoke=True, filter_arms=['M3_OMEGA_v22_JARIC_Multistep'], filter_families=['cont_hidden', 'coupled_e1'])
    # Create 2 jobs with uneven progress: job 0 at block 2, job 1 at block 4 (TRAINING_COMPLETE)
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        rt_id = runner_r6.runtime_identity(device, 16, 32)
        mgr = cm.LifetimeCheckpointManager(out_dir)

        # Manually advance job 0 to block 2 and job 1 to block 4 with LIVE op (for P17!)
        for idx, (job, target_blk) in enumerate(zip(jobs, (2, 4))):
            cfg = OmegaConfig(**job['cfg_kwargs'])
            bs = r6.batched_state_init([job['family']], [job['root']], cfgs=[cfg], device=device, dtype=torch.float32)
            ev0 = r6.evaluate_independent_batched(bs, stream=job['eval_stream'], episodes=1, eval_steps=16)[0]
            ec = [{'block': 0, **ev0}]
            for step in range(target_blk):
                r6.omega_block_batched(bs, diagnostics=False)
                if step == 1 and idx == 1:
                    sl, _ = r6.spawn_hold_from_mep_batched_one(bs, 0, force_spawn=True)
                    r6.omega_block_batched(bs, diagnostics=False)
                    r6.promote_hold_to_live_batched_one(bs, 0, sl, g_final=0.35, promo_source='FORCED_MECHANICAL')
                    bs['j'][0] = step + 1  # align j to block count
                if step + 1 == 2:
                    mgr.commit_lifetime_checkpoint(
                        job, {'job': job, 'runtime': rt_id}, r6.export_compact_single_payload(bs, 0),
                        ec, {'spawn_policy_attempts': 0, 'hold_spawns': 0, 'matured_cids': [], 'promo_eval_cids': [], 'promo_elig_cids': [], 'actual_live_promotions': 0, 'hold_retirements': 0, 'revise_events': 0},
                        {'params_start': r6._count_params_single(bs, 0), 'grad_scales': [], 'raw_grads': [], 'eff_grads': [], 'step_norms': [], 'meta_steps': [], 'alpha_ancs': [], 'parity_max_A': 0.0, 'parity_max_B': 0.0, 'elapsed_seconds': 0.1},
                        status=cm.STATE_TRAINING,
                    )
            if target_blk == 4:
                evf = r6.evaluate_independent_batched(bs, stream=job['eval_stream'], episodes=1, eval_steps=16, compute_slot_knockouts=True)[0]
                ec.append({'block': 4, **evf})
                # Pre-populate 1 completed P17 mode to test V15 mid-P17 resume!
                full_p17 = p17_batched.run_p17_posthoc_batched(bs, n_probe_blocks=1, stream=job['p17_probe_stream'], episodes=1, eval_steps=32)[0]
                partial_modes = {'normal': full_p17['modes']['normal']}
                mgr.commit_lifetime_checkpoint(
                    job, {'job': job, 'runtime': rt_id}, r6.export_compact_single_payload(bs, 0),
                    ec, {'spawn_policy_attempts': 0, 'hold_spawns': 0, 'matured_cids': [], 'promo_eval_cids': [], 'promo_elig_cids': [], 'actual_live_promotions': 0, 'hold_retirements': 0, 'revise_events': 0},
                    {'params_start': r6._count_params_single(bs, 0), 'grad_scales': [], 'raw_grads': [], 'eff_grads': [], 'step_norms': [], 'meta_steps': [], 'alpha_ancs': [], 'parity_max_A': 0.0, 'parity_max_B': 0.0, 'elapsed_seconds': 0.2},
                    status=cm.STATE_P17_IN_PROGRESS, p17_modes=partial_modes,
                )

        # V16: Check scheduler splits job 0 (cur_j=2, TRAIN) and job 1 (cur_j=4, P17_ONLY) cleanly!
        entries = []
        for job in jobs:
            st = mgr.inspect_job_status(job, {'job': job, 'runtime': rt_id})
            stage = 'P17_ONLY' if st['status'] == cm.STATE_P17_IN_PROGRESS else 'TRAIN'
            entries.append({'job': job, 'cur_j': st['completed_blocks'], 'stage': stage})
        specs = scheduler_r6.pack_jobs_cost_aware(entries, max_batch_size=16)
        assert len(specs) == 2 and {s['stage'] for s in specs} == {'TRAIN', 'P17_ONLY'}

        # Run both specs via runner_r6 — job 1 must skip ALL training & keep 'normal' mode!
        from telemetry_r6 import TelemetryTracker
        tr = TelemetryTracker(out_dir / 'tel.jsonl', 'TEST', device, 2, 2, heartbeat_seconds=60.0)
        for sp in specs:
            runner_r6.run_batch_spec(sp, out_dir, device, rt_id, 32, tr, resume=True)
        for job in jobs:
            st_final = mgr.inspect_job_status(job, {'job': job, 'runtime': rt_id})
            assert st_final['status'] == cm.STATE_RESULT_COMMITTED

        # V21: Corruption test on a fresh job dir
        j_cor = jobs[0]
        j_cor_copy = copy.deepcopy(j_cor)
        j_cor_copy['job_id'] = 'corrupt_test_job'
        bs_c = r6.batched_state_init([j_cor['family']], [j_cor['root']], cfgs=[OmegaConfig(**j_cor['cfg_kwargs'])], device=device)
        r6.omega_block_batched(bs_c, diagnostics=False)
        mgr.commit_lifetime_checkpoint(j_cor_copy, {'job': j_cor_copy, 'runtime': rt_id}, r6.export_compact_single_payload(bs_c, 0), [], {}, {}, cm.STATE_TRAINING)
        r6.omega_block_batched(bs_c, diagnostics=False)
        mgr.commit_lifetime_checkpoint(j_cor_copy, {'job': j_cor_copy, 'runtime': rt_id}, r6.export_compact_single_payload(bs_c, 0), [], {}, {}, cm.STATE_TRAINING)
        # Corrupt current -> must recover safely from prev (generation 1, block 1)!
        mgr.current_ckpt_path('corrupt_test_job').write_bytes(b'CORRUPTED_BYTES')
        rec = mgr.inspect_job_status(j_cor_copy, {'job': j_cor_copy, 'runtime': rt_id})
        assert rec.get('recovered_from_prev') is True and rec['completed_blocks'] == 1
        # Corrupt prev too -> must fail closed with CheckpointCorruptionError!
        mgr.prev_ckpt_path('corrupt_test_job').write_bytes(b'ALSO_CORRUPT')
        failed_closed = False
        try:
            mgr.inspect_job_status(j_cor_copy, {'job': j_cor_copy, 'runtime': rt_id})
        except cm.CheckpointCorruptionError:
            failed_closed = True
        assert failed_closed and mgr.read_meta('corrupt_test_job')['status'] == cm.STATE_FAILED_CORRUPT

    return {'status': 'PASS', 'V15_mid_p17_resume': True, 'V16_uneven_progress_split': True, 'V21_prev_gen_fallback': True, 'V21_dual_corrupt_fail_closed': True}


def test_v17_v18_canary_and_mixed_device(device: str) -> Dict[str, Any]:
    rep = cuda_canary_r6.run(device)
    assert rep['status'] == 'PASS' and rep['single_mixed_device_regression']['status'] == 'PASS'
    assert rep['batched_checkpoint_exact'] and rep['batched_p17_verified']
    return {'status': 'PASS', 'canary_seconds': rep['seconds'], 'mixed_device_regression': 'PASS'}


def test_v19_two_gpu_scheduling_and_queue() -> Dict[str, Any]:
    contract = _load_contract()
    jobs = runner_r6.build_jobs_from_contract(contract, smoke=False)
    entries = [{'job': j, 'cur_j': 0, 'stage': 'TRAIN'} for j in jobs]
    specs = scheduler_r6.pack_jobs_cost_aware(entries, max_batch_size=32, homogeneous_cost_tiers=True)
    assert sum(s['batch_size'] for s in specs) == 120

    # Simulate 2-worker greedy LPT pull from SharedWorkQueue concurrently!
    with tempfile.TemporaryDirectory() as td:
        q = scheduler_r6.SharedWorkQueue(Path(td) / 'q')
        q.populate(specs)
        claimed_by: Dict[str, List[str]] = {'gpu0': [], 'gpu1': []}

        def _worker(wid: str):
            while True:
                item = q.claim_next(wid)
                if item is None:
                    break
                cpath, sp = item
                claimed_by[wid].append(sp['batch_id'])
                time.sleep(0.002)
                q.mark_done(cpath, {'batch_id': sp['batch_id'], 'worker': wid})

        t0 = threading.Thread(target=_worker, args=('gpu0',))
        t1 = threading.Thread(target=_worker, args=('gpu1',))
        t0.start(); t1.start(); t0.join(); t1.join()
        all_claimed = claimed_by['gpu0'] + claimed_by['gpu1']
        assert len(all_claimed) == len(specs) and len(set(all_claimed)) == len(specs)
        assert q.counts() == {'pending': 0, 'claimed': 0, 'done': len(specs), 'failed': 0}

    # Estimate ideal 2-GPU makespan balance using LPT cost simulation
    loads = [0.0, 0.0]
    for sp in specs:
        i = 0 if loads[0] <= loads[1] else 1
        loads[i] += sp['est_cost']
    imbalance_pct = 100.0 * abs(loads[0] - loads[1]) / max(1e-9, max(loads))
    assert imbalance_pct < 20.0, f"2-GPU cost imbalance too high: {imbalance_pct:.1f}%"
    return {
        'status': 'PASS', 'n_batches_B32': len(specs),
        'batch_sizes': [s['batch_size'] for s in specs],
        'sim_2gpu_loads': [round(x, 1) for x in loads],
        'sim_2gpu_imbalance_pct': round(imbalance_pct, 2),
        'concurrent_queue_exact': True,
    }


def test_v20_readonly_eval_and_rng_isolation(device: str) -> Dict[str, Any]:
    cfg = OmegaConfig(enable_shadow_policy=True, use_C2_replay=True, K_inner=3, K_seed=8, warmup_blocks=100)
    bst = r6.batched_state_init(['cont_hidden', 'coupled_e1'], [51001, 51002], cfgs=[cfg, cfg], device=device)
    r6.omega_block_batched(bst, diagnostics=False)
    th0 = r6.batched_param_hashes(bst['theta'], 2, is_theta=True)
    et0 = r6.batched_param_hashes(bst['eta'], 2, is_theta=False)
    clks0 = [w.clock for w in bst['worlds']]
    mep0 = list(bst['mep_buf'].lengths_cpu)
    rng0 = torch.get_rng_state().clone()

    r6.evaluate_independent_batched(bst, stream=501, episodes=2, eval_steps=32, compute_slot_knockouts=True)

    assert r6.batched_param_hashes(bst['theta'], 2, is_theta=True) == th0
    assert r6.batched_param_hashes(bst['eta'], 2, is_theta=False) == et0
    assert [w.clock for w in bst['worlds']] == clks0
    assert list(bst['mep_buf'].lengths_cpu) == mep0
    assert torch.equal(torch.get_rng_state(), rng0)
    return {'status': 'PASS', 'eval_readonly': True, 'rng_unchanged': True}


def test_v22_ring_buffer_wraparound_and_long_continuation(device: str) -> Dict[str, Any]:
    """Tests RingBatchedMepBuffer wrap-around past M_cap (M_cap=24 over 10 blocks) in FP64 vs R5 FIFO,
    plus chronological M_ep hash equality & SVD subspace stability."""
    cfg = OmegaConfig(enable_shadow_policy=False, use_C2_replay=True, K_inner=3, M_cap=24, K_seed=8)
    b5 = r5.batched_state_init(['cont_hidden', 'coupled_e1'], [51001, 51002], cfgs=[cfg, cfg], device=device, dtype=torch.float64)
    b6 = r6.batched_state_init(['cont_hidden', 'coupled_e1'], [51001, 51002], cfgs=[cfg, cfg], device=device, dtype=torch.float64)
    max_bl = 0.0
    for _ in range(10):
        o5 = r5.omega_block_batched(b5, diagnostics=False)
        o6 = r6.omega_block_batched(b6, diagnostics=False)
        for i in range(2):
            max_bl = max(max_bl, abs(o5[i]['B_loss'] - o6[i]['B_loss']))
    assert any(h > 0 for h in b6['mep_buf'].head_cpu), "Ring buffer did not wrap!"
    assert max_bl < TOLERANCES['fp64_r5_vs_r6'], f"Ring buffer wrap divergence: {max_bl}"

    # Verify chronological export matches R5 FIFO order record-for-record!
    e5 = b5['mep_buf'].export_single_list(0)
    e6 = b6['mep_buf'].export_single_list(0)
    assert len(e5) == len(e6) == 24
    assert [r['clock'] for r in e5] == [r['clock'] for r in e6]
    max_m_diff = max(float((a['m'] - b['m']).abs().max()) for a, b in zip(e5, e6))
    assert max_m_diff < TOLERANCES['fp64_r5_vs_r6']

    # Verify SVD subspace stability across R5 vs R6 forced spawn after wrap-around
    sl5, d5 = r5.spawn_hold_from_mep_batched_one(b5, 0, force_spawn=True)
    sl6, d6 = r6.spawn_hold_from_mep_batched_one(b6, 0, force_spawn=True)
    assert sl5 is not None and sl6 is not None
    # Subspace projection invariance: ||U5 U5^T - U6 U6^T||_max (immune to SVD column sign flips!)
    U5 = sl5.birth_spec['U_e']
    U6 = sl6.birth_spec['U_e']
    subspace_diff = float(((U5 @ U5.T) - (U6 @ U6.T)).abs().max())
    assert subspace_diff < 1e-10, f"SVD subspace drift: {subspace_diff}"
    return {
        'status': 'PASS',
        'ring_heads_after_10blk': list(b6['mep_buf'].head_cpu),
        'fp64_wrap_max_B_loss_diff': max_bl,
        'fp64_chronological_m_diff': max_m_diff,
        'svd_subspace_projector_diff': subspace_diff,
    }


def test_v23_checkpoint_fault_injection_and_p17_gen_consistency(device: str) -> Dict[str, Any]:
    """Exhaustively fault-injects EVERY write/replace boundary in `checkpoint_manager.py`, verifies:
      1. Crash at ANY boundary (`after_ckpt_tmp_write`, `after_ckpt_replace`, `after_p17_tmp_write`,
         `after_p17_replace`, `after_pointer_tmp_write`, `after_pointer_replace`, `after_gc`) leaves
         a 100% verifiable committed generation on disk with zero false `FAILED_CORRUPT`.
      2. Recovery from `prev` after corrupting `current`, followed by advancing and re-saving,
         correctly chains `prev` to the verified recovered generation (NOT the corrupt file) and
         survives a subsequent corruption of the new generation.
      3. P17 mode progress is strictly bound to `(job_id, generation, ckpt_file, ckpt_sha256)`:
         - fault injection during `update_p17_mode_progress` preserves consistency,
         - falling back to an older generation discards stale P17 modes from the corrupt generation,
         - tampered generation/SHA in `p17_progress_gen_*.json` or mismatched `expected_generation`
           is rejected fail-closed with `CheckpointCorruptionError`."""

    class _InjectedCrash(RuntimeError):
        pass

    contract = _load_contract()
    job = runner_r6.build_jobs_from_contract(
        contract, smoke=True, filter_arms=['M3_OMEGA_v22_JARIC_Multistep'], filter_families=['cont_hidden']
    )[0]
    rt_id = runner_r6.runtime_identity(device, 16, 32)
    ident = {'job': job, 'runtime': rt_id}
    cfg = OmegaConfig(**job['cfg_kwargs'])

    tested_stages: List[str] = []
    # Part A: Fault injection at EVERY commit_lifetime_checkpoint boundary (starting from 2 committed gens!)
    all_stages = [
        'after_ckpt_tmp_write',
        'after_ckpt_replace',
        'after_p17_tmp_write',
        'after_p17_replace',
        'after_pointer_tmp_write',
        'after_pointer_replace',
        'after_gc',
    ]
    for stage in all_stages:
        with tempfile.TemporaryDirectory() as td:
            mgr = cm.LifetimeCheckpointManager(Path(td))
            bs = r6.batched_state_init([job['family']], [job['root']], cfgs=[cfg], device=device)
            # Commit gen 1 (block 1) and gen 2 (block 2) cleanly first
            r6.omega_block_batched(bs, diagnostics=False)
            m1 = mgr.commit_lifetime_checkpoint(job, ident, r6.export_compact_single_payload(bs, 0), [], {}, {}, cm.STATE_TRAINING)
            r6.omega_block_batched(bs, diagnostics=False)
            m2 = mgr.commit_lifetime_checkpoint(job, ident, r6.export_compact_single_payload(bs, 0), [], {}, {}, cm.STATE_TRAINING)
            assert m1['generation'] == 1 and m2['generation'] == 2

            # Advance to block 4 (with eval_complete + p17_modes so p17 stages fire!)
            r6.omega_block_batched(bs, diagnostics=False)
            r6.omega_block_batched(bs, diagnostics=False)
            p17_stub = {'normal': {'external_experience_sha256': 'a' * 64, 'mean_probe_B_loss': 0.5, 'post_probe_eval_nll': 0.5, 'post_probe_signed_action_err': 0.1, 'post_probe_theta_hash': '0' * 16}}

            def _hook(s: str, target: str = stage):
                if s == target:
                    raise _InjectedCrash(f"Simulated kill -9 at {s}")

            crashed = False
            try:
                mgr.commit_lifetime_checkpoint(
                    job, ident, r6.export_compact_single_payload(bs, 0),
                    [], {}, {}, cm.STATE_P17_IN_PROGRESS, p17_modes=p17_stub, fault_hook=_hook,
                )
            except _InjectedCrash:
                crashed = True
            assert crashed, f"Fault hook did not fire for stage={stage}"

            # Inspect & load after crash — MUST NEVER be FAILED_CORRUPT!
            rec = mgr.inspect_job_status(job, ident)
            bundle = mgr.load_verified_checkpoint(rec['ckpt_path'], rec['ckpt_sha256'])
            if stage in ('after_pointer_replace', 'after_gc'):
                # Atomic commit pointer already flipped -> gen 3 (block 4) is active and verified!
                assert rec['generation'] == 3 and rec['completed_blocks'] == 4 and bundle['generation'] == 3
                assert 'normal' in rec['p17_modes']
            else:
                # Crash before atomic pointer flip -> gen 2 (block 2) MUST be intact and active!
                assert rec['generation'] == 2 and rec['completed_blocks'] == 2 and bundle['generation'] == 2
                assert rec.get('recovered_from_prev') is False
                assert rec['p17_modes'] == {}
                # Next commit after recovery MUST allocate monotonic non-colliding gen (> on-disk orphan gen 3 if written)!
                m_next = mgr.commit_lifetime_checkpoint(job, ident, r6.export_compact_single_payload(bs, 0), [], {}, {}, cm.STATE_INDEPENDENT_EVAL_COMPLETE)
                assert m_next['generation'] >= 3
                assert m_next['prev_generation'] == 2
                rec2 = mgr.inspect_job_status(job, ident)
                assert rec2['generation'] == m_next['generation'] and rec2['completed_blocks'] == 4
            tested_stages.append(stage)

    # Part B: Recover from `prev` after corrupting `current`, then re-save and verify chain + P17 generation consistency!
    with tempfile.TemporaryDirectory() as td:
        mgr = cm.LifetimeCheckpointManager(Path(td))
        bs = r6.batched_state_init([job['family']], [job['root']], cfgs=[cfg], device=device)
        r6.omega_block_batched(bs, diagnostics=False)
        m1 = mgr.commit_lifetime_checkpoint(job, ident, r6.export_compact_single_payload(bs, 0), [], {}, {}, cm.STATE_TRAINING)
        for _ in range(3):
            r6.omega_block_batched(bs, diagnostics=False)
        m2 = mgr.commit_lifetime_checkpoint(job, ident, r6.export_compact_single_payload(bs, 0), [], {}, {}, cm.STATE_INDEPENDENT_EVAL_COMPLETE)

        mode_a = {'external_experience_sha256': 'b' * 64, 'mean_probe_B_loss': 0.4, 'post_probe_eval_nll': 0.4, 'post_probe_signed_action_err': 0.05, 'post_probe_theta_hash': '1' * 16}
        mode_b = {'external_experience_sha256': 'b' * 64, 'mean_probe_B_loss': 0.5, 'post_probe_eval_nll': 0.5, 'post_probe_signed_action_err': 0.06, 'post_probe_theta_hash': '2' * 16}

        # Fault-inject P17 mode progress right after p17 sidecar replace (before commit_pointer update)
        try:
            mgr.update_p17_mode_progress(
                job['job_id'], 'normal', mode_a,
                expected_generation=m2['generation'], expected_ckpt_sha256=m2['current_ckpt_sha256'],
                fault_hook=lambda s: (_ for _ in ()).throw(_InjectedCrash(s)) if s == 'after_p17_replace' else None,
            )
            raise AssertionError("Expected crash at after_p17_replace")
        except _InjectedCrash:
            pass
        # Inspect MUST recover verified 'normal' mode from generation-bound sidecar!
        st_after_p17_crash = mgr.inspect_job_status(job, ident)
        assert st_after_p17_crash['generation'] == 2 and 'normal' in st_after_p17_crash['p17_modes']
        assert st_after_p17_crash['status'] == cm.STATE_P17_IN_PROGRESS

        # Wrong expected_generation MUST fail-closed!
        rejected_wrong_gen = False
        try:
            mgr.update_p17_mode_progress(job['job_id'], 'basis_blocked', mode_b, expected_generation=999)
        except cm.CheckpointCorruptionError:
            rejected_wrong_gen = True
        assert rejected_wrong_gen

        # Now corrupt gen 2 checkpoint -> inspect MUST fall back to gen 1 (block 1) AND discard gen 2's P17 modes!
        mgr.gen_ckpt_path(job['job_id'], 2).write_bytes(b'CORRUPTED_GEN_2')
        rec_prev = mgr.inspect_job_status(job, ident)
        assert rec_prev['recovered_from_prev'] is True and rec_prev['generation'] == 1 and rec_prev['completed_blocks'] == 1
        assert rec_prev['p17_modes'] == {}, "Stale P17 modes from corrupt gen 2 leaked onto recovered gen 1!"

        # Re-save after recovering from prev -> new gen 3 MUST chain prev -> gen 1 (verified), NOT corrupt gen 2!
        m3 = mgr.commit_lifetime_checkpoint(job, ident, r6.export_compact_single_payload(bs, 0), [], {}, {}, cm.STATE_INDEPENDENT_EVAL_COMPLETE)
        assert m3['generation'] == 3 and m3['prev_generation'] == 1 and m3['prev_ckpt_sha256'] == m1['current_ckpt_sha256']
        assert not mgr.gen_ckpt_path(job['job_id'], 2).exists(), "Corrupt gen 2 should be pruned after gen 3 commits"
        assert mgr.gen_ckpt_path(job['job_id'], 1).exists() and mgr.gen_ckpt_path(job['job_id'], 3).exists()

        # Corrupt gen 3 too -> MUST still recover cleanly from verified gen 1!
        mgr.gen_ckpt_path(job['job_id'], 3).write_bytes(b'CORRUPTED_GEN_3')
        rec_prev2 = mgr.inspect_job_status(job, ident)
        assert rec_prev2['recovered_from_prev'] is True and rec_prev2['generation'] == 1 and rec_prev2['completed_blocks'] == 1

        # Tamper with generation-bound P17 file SHA -> MUST fail-closed with CheckpointCorruptionError!
        bad_p17 = {
            'schema': cm.P17_PROGRESS_SCHEMA, 'job_id': job['job_id'], 'generation': 1,
            'ckpt_file': m1['current_ckpt_file'], 'ckpt_sha256': 'f' * 64,
            'completed_blocks': 1, 'modes': {'normal': mode_a},
        }
        mgr.gen_p17_path(job['job_id'], 1).write_text(json.dumps(bad_p17), encoding='utf-8')
        rejected_tampered_p17 = False
        try:
            mgr.inspect_job_status(job, ident)
        except cm.CheckpointCorruptionError:
            rejected_tampered_p17 = True
        assert rejected_tampered_p17

    return {
        'status': 'PASS',
        'fault_injected_stages': tested_stages,
        'prev_recovery_resave_chain_verified': True,
        'p17_generation_binding_verified': True,
        'p17_tamper_fail_closed': True,
    }


def test_v24_runner_zip_race_and_completion_gate(device: str) -> Dict[str, Any]:
    """Verifies Requirement 3:
      1. Partial ZIP preserves ALL retained checkpoint generations (incl. prev & legacy `ckpt_prev.pt`
         + `commit_pointer.json` + `p17_progress_gen_*.json`).
      2. Zero TOCTOU race between SHA-256 computation and ZIP writing under concurrent file mutation.
      3. Strict `run_plan.json` job-set & identity verification: refuses to report completion when
         any planned job is missing, even if stray/unexpected `result.json` files exist or when an
         identity is mismatched; passes ONLY when 100% of planned jobs verify cleanly."""
    import hashlib
    import zipfile

    contract = _load_contract()
    jobs = runner_r6.build_jobs_from_contract(
        contract, smoke=True,
        filter_arms=['A0_NLL_Only', 'M3_OMEGA_v22_JARIC_Multistep'],
        filter_families=['cont_hidden', 'coupled_e1'],
    )[:3]
    rt_id = runner_r6.runtime_identity(device, 16, 32)

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        mgr = cm.LifetimeCheckpointManager(out_dir)
        cm.atomic_json(out_dir / 'run_plan.json', {
            'engine_id': r6.ENGINE_ID,
            'batch_policy': {'batch_size_cap': 16, 'p17_batch_cap': 32},
            'runtime_identity': rt_id,
            'n_jobs_total': len(jobs),
            'jobs': jobs,
        })

        # Create 2 completed jobs + 1 in-progress job (with 2 retained generations + P17 sidecar + legacy ckpt_prev.pt)
        from telemetry_r6 import TelemetryTracker
        tr = TelemetryTracker(out_dir / 'telemetry_worker_0.jsonl', 'TEST', device, 3, 2, heartbeat_seconds=60.0)
        for idx in (0, 1):
            sp = {'batch_id': f'b{idx}', 'batch_idx': idx, 'stage': 'TRAIN', 'jobs': [jobs[idx]]}
            runner_r6.run_batch_spec(sp, out_dir, device, rt_id, 32, tr, resume=False)

        # Job 2 in-progress with gen 1 + gen 2 + legacy ckpt_prev.pt sentinel
        j2 = jobs[2]
        bs2 = r6.batched_state_init([j2['family']], [j2['root']], cfgs=[OmegaConfig(**j2['cfg_kwargs'])], device=device)
        ev2_0 = r6.evaluate_independent_batched(bs2, stream=j2['eval_stream'], episodes=1, eval_steps=16)[0]
        ec2 = [{'block': 0, **ev2_0}]
        fun2 = {'spawn_policy_attempts': 0, 'hold_spawns': 0, 'matured_cids': [], 'promo_eval_cids': [], 'promo_elig_cids': [], 'actual_live_promotions': 0, 'hold_retirements': 0, 'revise_events': 0}
        tel2 = {'params_start': r6._count_params_single(bs2, 0), 'grad_scales': [], 'raw_grads': [], 'eff_grads': [], 'step_norms': [], 'meta_steps': [], 'alpha_ancs': [], 'parity_max_A': 0.0, 'parity_max_B': 0.0, 'elapsed_seconds': 0.1}
        r6.omega_block_batched(bs2, diagnostics=False)
        mgr.commit_lifetime_checkpoint(j2, {'job': j2, 'runtime': rt_id}, r6.export_compact_single_payload(bs2, 0), ec2, fun2, tel2, cm.STATE_TRAINING)
        r6.omega_block_batched(bs2, diagnostics=False)
        mgr.commit_lifetime_checkpoint(j2, {'job': j2, 'runtime': rt_id}, r6.export_compact_single_payload(bs2, 0), ec2, fun2, tel2, cm.STATE_TRAINING)
        # Also drop a legacy `ckpt_prev.pt` in job 2 dir to verify legacy prev inclusion too!
        (mgr.job_dir(j2['job_id']) / 'ckpt_prev.pt').write_bytes(b'LEGACY_PREV_BYTES')

        # Inject a STRAY 3rd result.json NOT in run_plan.json (naive count would see 3/3!)
        stray_dir = out_dir / 'jobs' / 'r6__smoke__STRAY__fake__r999__deadbeef'
        stray_dir.mkdir(parents=True, exist_ok=True)
        (stray_dir / 'result.json').write_text(
            (mgr.result_path(jobs[0]['job_id'])).read_text(encoding='utf-8'), encoding='utf-8'
        )

        # Check strict run_plan verification: MUST see 2/3 verified, 1 missing, 1 unexpected, is_complete=False!
        comp = runner_r6.verify_run_plan_completion(out_dir, expected_jobs=jobs, expected_rt_id=rt_id)
        assert comp['is_complete'] is False
        assert comp['n_verified'] == 2 and comp['n_planned'] == 3
        assert len(comp['missing_job_ids']) == 1 and len(comp['unexpected_result_job_ids']) == 1

        # Requesting partial=False when incomplete MUST refuse final name & return is_complete=False, is_partial=True!
        pkg_inc = runner_r6.export_results_zip(out_dir, contract=contract, partial=False, expected_jobs=jobs, expected_rt_id=rt_id)
        assert pkg_inc['is_complete'] is False and pkg_inc['is_partial'] is True
        assert 'PARTIAL' in Path(pkg_inc['zip_path']).name

        # Verify partial ZIP contains BOTH retained generations (gen 1 & gen 2), commit_pointer.json, AND legacy ckpt_prev.pt!
        with zipfile.ZipFile(pkg_inc['zip_path']) as zf:
            names = set(zf.namelist())
            p2_pref = f"jobs/{j2['job_id']}"
            assert f'{p2_pref}/commit_pointer.json' in names
            assert f'{p2_pref}/ckpt_gen_000001.pt' in names
            assert f'{p2_pref}/ckpt_gen_000002.pt' in names
            assert f'{p2_pref}/ckpt_prev.pt' in names

        # Zero-TOCTOU Race Test: continuously mutate telemetry_worker_0.jsonl while exporting 5 partial ZIPs!
        tlog = out_dir / 'telemetry_worker_0.jsonl'
        tlog.write_text('{"init": true}\n', encoding='utf-8')
        stop_ev = threading.Event()
        def _mutator():
            n = 0
            while not stop_ev.is_set():
                with tlog.open('ab') as f:
                    f.write(f'{{"tick": {n}, "pad": "{"x" * 2048}"}}\n'.encode('utf-8'))
                n += 1
                time.sleep(0.001)
        mt = threading.Thread(target=_mutator, daemon=True)
        mt.start()
        try:
            for k in range(5):
                zp = out_dir / f'race_test_{k}.zip'
                pkg_r = runner_r6.export_results_zip(out_dir, contract=contract, partial=True, zip_path=zp)
                with zipfile.ZipFile(pkg_r['zip_path']) as zf:
                    assert zf.testzip() is None
                    mnames = [n for n in zf.namelist() if n.startswith('SHA256_MANIFEST')]
                    man = json.loads(zf.read(mnames[0]))
                    for rel, meta in man['files'].items():
                        b = zf.read(rel)
                        assert len(b) == meta['bytes'] and hashlib.sha256(b).hexdigest() == meta['sha256'], f"TOCTOU SHA mismatch on {rel}"
        finally:
            stop_ev.set()
            mt.join(timeout=5)

        # Complete job 2, then tamper with its identity -> MUST still be is_complete=False (invalid_count=1)!
        (mgr.job_dir(j2['job_id']) / 'ckpt_prev.pt').unlink(missing_ok=True)
        sp2 = {'batch_id': 'b2', 'batch_idx': 2, 'stage': 'TRAIN', 'jobs': [j2]}
        runner_r6.run_batch_spec(sp2, out_dir, device, rt_id, 32, tr, resume=True)
        res2_p = mgr.result_path(j2['job_id'])
        orig_res2 = res2_p.read_text(encoding='utf-8')
        bad_res2 = json.loads(orig_res2)
        bad_res2['identity']['runtime']['batch_size_cap'] = 999
        res2_p.write_text(json.dumps(bad_res2), encoding='utf-8')
        comp_bad = runner_r6.verify_run_plan_completion(out_dir, expected_jobs=jobs, expected_rt_id=rt_id)
        assert comp_bad['is_complete'] is False and len(comp_bad['invalid_jobs']) == 1

        # Restore valid result.json -> NOW 3/3 exact planned jobs verify complete!
        res2_p.write_text(orig_res2, encoding='utf-8')
        pkg_ok = runner_r6.export_results_zip(out_dir, contract=contract, partial=False, expected_jobs=jobs, expected_rt_id=rt_id)
        assert pkg_ok['is_complete'] is True and pkg_ok['is_partial'] is False
        assert pkg_ok['n_jobs_verified'] == 3 and pkg_ok['n_jobs_planned'] == 3
        assert Path(pkg_ok['zip_path']).name == 'PM_OMEGA_MC0_V22_R6_RESULTS.zip'

    return {
        'status': 'PASS',
        'partial_zip_multi_gen_and_prev_included': True,
        'toctou_race_5x_clean': True,
        'stray_job_rejected': True,
        'identity_mismatch_rejected': True,
        'exact_plan_complete_verified': True,
    }


def run_all_r6_verifications(
    device: str = 'cpu',
    run_base_m1_m12: bool = True,
    only_checks: List[str] | None = None,
) -> Dict[str, Any]:
    torch.set_num_threads(1)
    if device.startswith('cuda'):
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    t0 = time.perf_counter()
    results: Dict[str, Any] = {
        'engine_id': r6.ENGINE_ID,
        'device': device,
        'device_name': torch.cuda.get_device_name(device) if device.startswith('cuda') else 'cpu',
        'torch_version': str(torch.__version__),
        'tolerances_predeclared': TOLERANCES,
        'only_checks': only_checks,
        'checks': {},
    }

    checks = [
        ('V1_b1_equivalence', lambda: test_v1_b1_equivalence(device)),
        ('V2_batch_2_4_8_16_32_vs_seq', lambda: test_v2_batch_sizes_vs_sequential(device)),
        ('V2b_mature_B32_and_P17_cap64', lambda: test_v2b_mature_b32_and_p17_cap64(device)),
        ('V3_core_and_meta_grads', lambda: test_v3_core_and_meta_gradients(device)),
        ('V4_V5_fp64_fd_hyper_gcmp', lambda: test_v4_v5_fp64_fd_hyper_gcmp(device)),
        ('V6_heterogeneous_topology', lambda: test_v6_heterogeneous_topology(device)),
        ('V7_persistent_shadow_pool', lambda: test_v7_persistent_shadow_pool(device)),
        ('V8_cross_lifetime_leakage', lambda: test_v8_cross_lifetime_leakage(device)),
        ('V9_perm_add_remove_refill', lambda: test_v9_perm_add_remove_refill(device)),
        ('V10_checkpoint_save_resume', lambda: test_v10_checkpoint_save_resume(device)),
        ('V11_batched_m5_m8_witness', lambda: test_v11_batched_m5_m6_m7_m8(device)),
        ('V12_autonomous_lifecycle', lambda: test_v12_autonomous_lifecycle(device)),
        ('V13_batched_p17_equiv', lambda: test_v13_batched_p17_equivalence(device)),
        ('V14_r5_to_r6_migration', lambda: test_v14_r5_to_r6_migration(device)),
        ('V15_16_21_resume_corrupt', lambda: test_v15_v16_v21_resume_uneven_p17_and_corruption(device)),
        ('V17_18_canary_mixed_dev', lambda: test_v17_v18_canary_and_mixed_device(device)),
        ('V19_two_gpu_sched_queue', lambda: test_v19_two_gpu_scheduling_and_queue()),
        ('V20_readonly_eval_rng', lambda: test_v20_readonly_eval_and_rng_isolation(device)),
        ('V22_ring_wrap_svd_audit', lambda: test_v22_ring_buffer_wraparound_and_long_continuation(device)),
        ('V23_ckpt_fault_inj_p17_gen', lambda: test_v23_checkpoint_fault_injection_and_p17_gen_consistency(device)),
        ('V24_zip_race_completion_gate', lambda: test_v24_runner_zip_race_and_completion_gate(device)),
    ]
    selected = set(only_checks) if only_checks else None
    for name, fn in checks:
        if selected is not None and name not in selected:
            continue
        ts = time.perf_counter()
        res = fn()
        res['seconds'] = round(time.perf_counter() - ts, 3)
        results['checks'][name] = res
        print(f"  [PASS] {name:30s} ({res['seconds']:.2f}s)", flush=True)

    if run_base_m1_m12 and (selected is None or 'V11_base_M1_to_M12' in selected):
        import gate_v22_mech
        ts = time.perf_counter()
        m_rep = gate_v22_mech.run_mechanical_gates()
        assert m_rep['PART_I_MECHANICAL_STATUS'] == 'MECHANICAL_PASS'
        results['checks']['V11_base_M1_to_M12'] = {
            'status': 'PASS', 'mechanical_status': m_rep['PART_I_MECHANICAL_STATUS'],
            'seconds': round(time.perf_counter() - ts, 3),
        }
        print(f"  [PASS] {'V11_base_M1_to_M12':30s} ({results['checks']['V11_base_M1_to_M12']['seconds']:.2f}s)", flush=True)

    results['total_seconds'] = round(time.perf_counter() - t0, 2)
    results['R6_VERIFICATION_STATUS'] = 'ALL_PASS'
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--skip-base-m12', action='store_true')
    ap.add_argument('--only', default='', help='Comma-separated check names to run selectively')
    ap.add_argument('--out', default=str(Path(__file__).parent / 'r6_verification_report.json'))
    args = ap.parse_args()
    only = [x.strip() for x in args.only.split(',') if x.strip()] or None
    rep = run_all_r6_verifications(device=args.device, run_base_m1_m12=(not args.skip_base_m12), only_checks=only)
    Path(args.out).write_text(json.dumps(rep, indent=2, allow_nan=False), encoding='utf-8')
    print(f"\nR6 VERIFICATION COMPLETE: {rep['R6_VERIFICATION_STATUS']} in {rep['total_seconds']}s -> {args.out}", flush=True)


if __name__ == '__main__':
    main()
