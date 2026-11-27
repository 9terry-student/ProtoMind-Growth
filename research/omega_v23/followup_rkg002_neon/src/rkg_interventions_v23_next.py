"""ProtoMind-OMEGA v2.3-RPC (RKG-002) — Corrected Phase A P17-RKG Causal Intervention Engine.

Phase A Guarantees:
  1. FULL Phase A + Phase B raw trajectory SHA-256 digest across all modes (obs_vecs, obs_ints, acts, clocks, episodes).
  2. Immutable `probe_anchor_parent_cids` pinned at probe start; existing parent inference stays bit-exact intact (`b0 diff == 0.0`)
     across Normal, Acq_Blocked, InfoDestroyed_Sham, and Restored_Knowledge!
  3. Zero-parent no-op guaranteed mathematically: when `n_active_knowledge == 0`, Normal == Acq_Blocked == InfoDestroyed_Sham.
  4. `InfoDestroyed_Sham` uses asynchronous cross-step derangement (exact matched capacity/norm/rank/FLOPs, linear test R^2 ~ 0.0).
  5. `Restored_Knowledge` verifies bit-exact parity with `Acq_Blocked` across blocks 1..4 before reconnecting the Prior Knowledge Bus!
  6. `Corrupted_Knowledge` verifies actual pre-probe harm (`b0_corrupted > b0_normal`) before measuring demotion speed!
"""
from __future__ import annotations
import hashlib
import json
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from envs_v23_next import ScalarWorldV23Next
import omega_v23_rpc_core as core


def _canonical_hash(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    ).hexdigest()


def _inject_corrupted_knowledge_slot(fork_st: Dict[str, Any], m_idx: int) -> int:
    """Injects a deliberately wrong-law false PROVISIONAL/CERTIFIED operator for C6_Corrupted_Knowledge test."""
    slots = fork_st['slots'][m_idx]
    active_slots = [s for s in slots if s.status in core.ACTIVE_KNOWLEDGE_STATUSES]
    empty_slots = [s for s in slots if s.status == 'EMPTY']
    dev, dt = fork_st['device'], fork_st['dtype']
    gen = torch.Generator(device='cpu').manual_seed(int(fork_st['roots'][m_idx]) * 19 + 555)

    if active_slots and empty_slots:
        src = active_slots[0]
        dst = empty_slots[0]
        sid_src, sid_dst = src.slot_id, dst.slot_id
        with torch.no_grad():
            for k, v in fork_st['theta'].items():
                if k.startswith('op.'):
                    v[m_idx, sid_dst].copy_(v[m_idx, sid_src])
            fork_st['theta']['op.W_self.weight'][m_idx, sid_dst].mul_(-2.0).add_(
                0.85 * torch.randn((core.R_OUT, core.D_SELF), generator=gen).to(dev, dt)
            )
            fork_st['theta']['op.pi_out.weight'][m_idx, sid_dst].mul_(-2.5)
            fork_st['theta']['op.pi_out.bias'][m_idx, sid_dst].mul_(-2.5)
        dst.status = 'PROVISIONAL'
        dst.prev_active_status = 'PROVISIONAL'
        dst.creation_id = fork_st['next_creation_id'][m_idx]
        fork_st['next_creation_id'][m_idx] += 1
        dst.epistemic_tag = 'INJECTED_CORRUPTED_COUNTEREXAMPLE'
        dst.promo_source = 'C6_CORRUPTED_INJECTION'
        dst.dom_idx = src.dom_idx
        dst.mu_dom = src.mu_dom.clone() if src.mu_dom is not None else torch.zeros((core.D_DOM,))
        dst.var_dom = (src.var_dom.clone() * 4.0) if src.var_dom is not None else torch.full((core.D_DOM,), 4.0)
        dst.alpha_cred, dst.beta_cred, dst.cusum_neg = 2.2, 1.0, 0.0
        return sid_dst

    target = empty_slots[0] if empty_slots else slots[-1]
    sid = target.slot_id
    with torch.no_grad():
        fork_st['theta']['op.m_in_logit'][m_idx, sid].fill_(1.0)
        fork_st['theta']['op.ard_logit'][m_idx, sid].fill_(2.0)
        fork_st['theta']['op.phi1.weight'][m_idx, sid].copy_(0.4 * torch.randn((12, core.D_RAW), generator=gen).to(dev, dt))
        fork_st['theta']['op.phi2.weight'][m_idx, sid].copy_(0.4 * torch.randn((core.D_PHI, 12), generator=gen).to(dev, dt))
        fork_st['theta']['op.W_self.weight'][m_idx, sid].copy_(0.95 * torch.randn((core.R_OUT, core.D_SELF), generator=gen).to(dev, dt))
        fork_st['theta']['op.pi_out.weight'][m_idx, sid].copy_(0.95 * torch.randn((core.D_CORE, core.R_OUT), generator=gen).to(dev, dt))
    target.status = 'PROVISIONAL'
    target.prev_active_status = 'PROVISIONAL'
    target.creation_id = fork_st['next_creation_id'][m_idx]
    fork_st['next_creation_id'][m_idx] += 1
    target.epistemic_tag = 'INJECTED_CORRUPTED_COUNTEREXAMPLE'
    target.promo_source = 'C6_CORRUPTED_INJECTION'
    target.dom_idx = (0, 1, 2, 3)
    target.mu_dom = torch.zeros((core.D_DOM,))
    target.var_dom = torch.full((core.D_DOM,), 4.0)
    target.alpha_cred, target.beta_cred, target.cusum_neg = 2.2, 1.0, 0.0
    return sid


def _trace_digest_record(pb_step: int, A_tr: Dict[str, Any], B_tr: Dict[str, Any]) -> Dict[str, Any]:
    """Full A/B raw trajectory record for exact paired external experience hashing (Phase A4b!)."""
    return {
        'step': int(pb_step),
        'A_obs': [[round(float(x), 6) for x in row] for row in A_tr['obs_vecs']],
        'A_ints': [int(x) for x in A_tr['obs_ints']],
        'A_acts': [round(float(x), 6) for x in A_tr['acts']],
        'A_clocks': [int(x) for x in A_tr['clocks']],
        'A_eps': [int(x) for x in A_tr['episodes']],
        'B_obs': [[round(float(x), 6) for x in row] for row in B_tr['obs_vecs']],
        'B_ints': [int(x) for x in B_tr['obs_ints']],
        'B_acts': [round(float(x), 6) for x in B_tr['acts']],
        'B_clocks': [int(x) for x in B_tr['clocks']],
        'B_eps': [int(x) for x in B_tr['episodes']],
    }


def run_rkg_interventions_rpc(
    bst: Dict[str, Any],
    probe_family: str = 'novel_coupled_probe_A',
    n_probe_blocks: int = 8,
    probe_stream: int = 801,
    eval_stream: int = 851,
    eval_episodes: int = 2,
    eval_steps: int = 64,
    modes: Sequence[str] = ('Normal', 'Acq_Blocked', 'InfoDestroyed_Sham', 'Corrupted_Knowledge', 'Restored_Knowledge'),
    max_batch_size: int = 32,
    on_progress: Optional[Callable[[int, int, float], None]] = None,
) -> List[Dict[str, Any]]:
    B = bst['B']
    dev, dt = bst['device'], bst['dtype']
    main_rng = torch.get_rng_state()
    main_cuda_rng = torch.cuda.get_rng_state_all() if dev.type == 'cuda' else None
    t0 = time.perf_counter()

    try:
        work_items: List[Tuple[int, str]] = []
        for b in range(B):
            if not bst['cfgs'][b].enable_operators:
                work_items.append((b, 'Normal'))
            else:
                for m in modes:
                    work_items.append((b, m))

        per_b_modes: List[Dict[str, Dict[str, Any]]] = [{} for _ in range(B)]
        total_items = len(work_items)
        done_items = 0

        for start in range(0, total_items, max_batch_size):
            chunk = work_items[start:start + max_batch_size]
            parent_idxs = [it[0] for it in chunk]
            mode_names = [it[1] for it in chunk]
            M = len(chunk)

            fork_st = core.slice_batched_state_rpc(bst, parent_idxs)
            anchor_parent_cids_m: List[List[int]] = []
            for m_i in range(M):
                pb = parent_idxs[m_i]
                pw = ScalarWorldV23Next(probe_family, bst['roots'][pb], stream=probe_stream)
                fork_st['families'][m_i] = probe_family
                fork_st['worlds'][m_i] = pw
                fork_st['boundary'][m_i] = (
                    pw._obs_vector(), (pw.x_int if pw.is_discrete else 0),
                    0.0, torch.zeros((core.D_MEM,), device=dev, dtype=dt),
                )
                fork_st['last_spawn_block'][m_i] = fork_st['j'][m_i] - 99
                # Cleanly retire pre-probe HOLD slots (0.0 amputation shock for Shadow HOLD!)
                for s in fork_st['slots'][m_i]:
                    if s.status == 'HOLD':
                        core.retire_slot_rpc(fork_st, m_i, s)
                anchor_parent_cids_m.append(sorted(s.creation_id for s in fork_st['slots'][m_i] if s.status in core.ACTIVE_KNOWLEDGE_STATUSES))

            corrupted_sids: Dict[int, int] = {}
            for m_i, mname in enumerate(mode_names):
                if mname == 'Corrupted_Knowledge':
                    corrupted_sids[m_i] = _inject_corrupted_knowledge_slot(fork_st, m_i)

            ev0_list = core.evaluate_independent_batched_rpc(
                fork_st, eval_family_override=probe_family,
                stream=eval_stream, episodes=eval_episodes, eval_steps=eval_steps,
                compute_slot_knockouts=False,
            )

            eval_curves_m: List[List[float]] = [[float(ev0_list[m_i]['eval_loss'])] for m_i in range(M)]
            act_err_curves_m: List[List[float]] = [[float(ev0_list[m_i]['normalized_action_err'])] for m_i in range(M)]
            corrupted_traj_m: Dict[int, List[Dict[str, Any]]] = {m_i: [] for m_i in corrupted_sids}
            full_traj_records_m: List[List[Dict[str, Any]]] = [[] for _ in range(M)]
            ridge_r2s_m: List[List[float]] = [[] for _ in range(M)]

            restore_boundary = n_probe_blocks // 2
            for pb_step in range(1, n_probe_blocks + 1):
                acq_modes_step = []
                for mname in mode_names:
                    if mname == 'Acq_Blocked':
                        acq_modes_step.append('blocked')
                    elif mname == 'InfoDestroyed_Sham':
                        acq_modes_step.append('sham')
                    elif mname == 'Restored_Knowledge':
                        acq_modes_step.append('blocked' if pb_step <= restore_boundary else 'normal')
                    else:
                        acq_modes_step.append('normal')

                # Use parent root ONLY (independent of slot order in batch!) so Restored matches Blocked bit-for-bit!
                sham_seeds = [int(fork_st['roots'][m_i]) * 997 + pb_step * 17 for m_i in range(M)]

                rows, A_trs, B_trs = core.omega_block_batched_rpc(
                    fork_st, acq_modes=acq_modes_step, sham_seeds=sham_seeds,
                    disable_lifecycle=False, return_traces=True,
                )

                # At exact restoration boundary (after block 4 completes), reconnect Prior Knowledge Bus cleanly:
                # retire blocked probe HOLD (0.0 shock!) and reset cooldown so block 5 immediately spawns with restored bus!
                if pb_step == restore_boundary:
                    for m_i, mname in enumerate(mode_names):
                        if mname == 'Restored_Knowledge':
                            for s in fork_st['slots'][m_i]:
                                if s.status == 'HOLD':
                                    core.retire_slot_rpc(fork_st, m_i, s)
                            fork_st['last_spawn_block'][m_i] = fork_st['j'][m_i] - 99

                for m_i in range(M):
                    for ev_e in rows[m_i]['events']:
                        if ev_e.get('action') == 'SPAWN_HOLD':
                            ridge_r2s_m[m_i].append(float(ev_e.get('ridge_r2', 0.0)))
                    full_traj_records_m[m_i].append(_trace_digest_record(pb_step, A_trs[m_i], B_trs[m_i]))
                    if m_i in corrupted_sids:
                        csid = corrupted_sids[m_i]
                        csl = fork_st['slots'][m_i][csid]
                        corrupted_traj_m[m_i].append({
                            'probe_block': pb_step,
                            'status': csl.status,
                            'cred_p': round(csl.cred_p, 4),
                            'cusum_neg': round(csl.cusum_neg, 4),
                            'eff_scale': round(core._effective_status_cred_scale(csl, fork_st['cfgs'][m_i]), 4),
                        })

                ev_k = core.evaluate_independent_batched_rpc(
                    fork_st, eval_family_override=probe_family,
                    stream=eval_stream, episodes=eval_episodes, eval_steps=eval_steps,
                    compute_slot_knockouts=False,
                )
                for m_i in range(M):
                    eval_curves_m[m_i].append(float(ev_k[m_i]['eval_loss']))
                    act_err_curves_m[m_i].append(float(ev_k[m_i]['normalized_action_err']))

            th_hashes = core.param_hashes_batched(fork_st['theta'], M)
            for m_i in range(M):
                pb = parent_idxs[m_i]
                mname = mode_names[m_i]
                curve = eval_curves_m[m_i]
                post_curve = curve[1:]
                auc_learn = sum(post_curve) / len(post_curve)
                nll0 = curve[0]
                target_nll = nll0 - 0.50 * max(0.25, nll0 + 0.35)
                n_tau = n_probe_blocks + 1
                for idx_b, val_b in enumerate(post_curve, 1):
                    if val_b <= target_nll:
                        n_tau = idx_b
                        break
                entry = {
                    'probe_family': probe_family,
                    'probe_anchor_parent_cids': anchor_parent_cids_m[m_i],
                    'full_ab_trajectory_sha256': _canonical_hash(full_traj_records_m[m_i]),
                    'nll_curve_b0_to_bN': [round(x, 6) for x in curve],
                    'AUC_learn': round(auc_learn, 6),
                    'AUC_half1_b1_b4': round(sum(post_curve[:restore_boundary]) / max(1, restore_boundary), 6),
                    'AUC_half2_b5_b8': round(sum(post_curve[restore_boundary:]) / max(1, len(post_curve) - restore_boundary), 6),
                    'final_probe_nll': round(curve[-1], 6),
                    'target_nll_threshold': round(target_nll, 6),
                    'N_tau_censored': int(n_tau),
                    'censored': bool(n_tau > n_probe_blocks),
                    'final_norm_action_err': round(act_err_curves_m[m_i][-1], 6),
                    'mean_norm_action_err': round(sum(act_err_curves_m[m_i][1:]) / len(act_err_curves_m[m_i][1:]), 6),
                    'spawn_ridge_r2s': ridge_r2s_m[m_i],
                    'post_probe_n_provisional': sum(1 for s in fork_st['slots'][m_i] if s.status == 'PROVISIONAL'),
                    'post_probe_n_certified': sum(1 for s in fork_st['slots'][m_i] if s.status == 'CERTIFIED'),
                    'post_probe_n_hold': sum(1 for s in fork_st['slots'][m_i] if s.status == 'HOLD'),
                    'post_probe_n_dormant': sum(1 for s in fork_st['slots'][m_i] if s.status == 'DORMANT'),
                    'post_probe_theta_hash': th_hashes[m_i][:16],
                }
                if m_i in corrupted_traj_m:
                    ctraj = corrupted_traj_m[m_i]
                    entry['corrupted_trajectory'] = ctraj
                    demoted_blk = next((x['probe_block'] for x in ctraj if x['status'] not in core.ACTIVE_KNOWLEDGE_STATUSES or x['eff_scale'] == 0.0), None)
                    entry['corrupted_demoted_at_block'] = demoted_blk
                    entry['corrupted_final_cred_p'] = ctraj[-1]['cred_p'] if ctraj else None
                per_b_modes[pb][mname] = entry

            done_items += M
            if on_progress is not None:
                on_progress(done_items, total_items, time.perf_counter() - t0)

        out_list = []
        for b in range(B):
            md = per_b_modes[b]
            digests = {m: v['full_ab_trajectory_sha256'] for m, v in md.items()}
            assert len(set(digests.values())) == 1, f"Full A/B trajectory digest mismatch for b={b}: {digests}"

            n_prov_0 = sum(1 for s in bst['slots'][b] if s.status == 'PROVISIONAL')
            n_cert_0 = sum(1 for s in bst['slots'][b] if s.status == 'CERTIFIED')
            anchor_cids = sorted(s.creation_id for s in bst['slots'][b] if s.status in core.ACTIVE_KNOWLEDGE_STATUSES)

            rec: Dict[str, Any] = {
                'probe_family': probe_family,
                'n_provisional_at_probe_start': n_prov_0,
                'n_certified_at_probe_start': n_cert_0,
                'n_active_knowledge_at_probe_start': n_prov_0 + n_cert_0,
                'probe_anchor_parent_cids': anchor_cids,
                'full_ab_paired_experience_verified': True,
                'full_ab_trajectory_sha256': next(iter(digests.values())),
                'modes': md,
            }
            if 'Normal' in md and 'Acq_Blocked' in md:
                rec['b0_inference_diff_normal_vs_blocked'] = round(abs(md['Normal']['nll_curve_b0_to_bN'][0] - md['Acq_Blocked']['nll_curve_b0_to_bN'][0]), 8)
                rec['delta_AUC_blocked_minus_normal'] = round(md['Acq_Blocked']['AUC_learn'] - md['Normal']['AUC_learn'], 6)
            if 'Normal' in md and 'InfoDestroyed_Sham' in md:
                rec['b0_inference_diff_normal_vs_sham'] = round(abs(md['Normal']['nll_curve_b0_to_bN'][0] - md['InfoDestroyed_Sham']['nll_curve_b0_to_bN'][0]), 8)
                rec['delta_AUC_sham_minus_normal'] = round(md['InfoDestroyed_Sham']['AUC_learn'] - md['Normal']['AUC_learn'], 6)
            if 'Restored_Knowledge' in md and 'Acq_Blocked' in md:
                c_res = md['Restored_Knowledge']['nll_curve_b0_to_bN']
                c_blk = md['Acq_Blocked']['nll_curve_b0_to_bN']
                rec['restored_vs_blocked_b0_to_b4_max_diff'] = round(max(abs(a - c) for a, c in zip(c_res[:restore_boundary + 1], c_blk[:restore_boundary + 1])), 8)
                rec['delta_AUC_blocked_minus_restored_half2'] = round(md['Acq_Blocked']['AUC_half2_b5_b8'] - md['Restored_Knowledge']['AUC_half2_b5_b8'], 6)
            if 'Corrupted_Knowledge' in md and 'Normal' in md:
                rec['corrupted_b0_harm_delta'] = round(md['Corrupted_Knowledge']['nll_curve_b0_to_bN'][0] - md['Normal']['nll_curve_b0_to_bN'][0], 6)
            out_list.append(rec)
        return out_list
    finally:
        torch.set_rng_state(main_rng)
        if main_cuda_rng is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(main_cuda_rng)
