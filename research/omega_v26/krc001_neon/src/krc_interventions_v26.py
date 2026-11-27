"""OMEGA v2.6-KRC Causal Interventions (Phase B4 Direct Child-Creation Test + Zero-Bias Matched Probe).

Implements:
1. `run_child_creation_causal_test` (Phase B4 — 6-way parent intervention on creating a NEW compositional child K_j):
   - Real_Parents
   - Parents_Blocked_During_Learning
   - Irrelevant_Parents
   - ConstNorm_Sham_Parents
   - Corrupted_Parents
   - Post_Creation_Parent_Ablation (train with Real_Parents, ablate parents AFTER creation!)
   Measures child learning AUC, censored N_tau, non-copy novelty score, and unseen-composition OOD generalization!
2. `run_krc_probe_intervention`:
   - Zero forced parent output (`ParentOut_OFF`), equal persistent Adam, ConstNorm_Sham, Restored_Knowledge,
     Train x Eval cross-check, and right-censored N_tau.
"""
from __future__ import annotations

import copy
import hashlib
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from envs_v26_krc import OBS_DIM, collect_batch_episodes, trajectory_sha256
from omega_v26_krc_core import (
    FunctionalRevision,
    OmegaV26KRCModel,
    TRACE_DIM,
    compute_invariant_trace,
    compute_non_copy_novelty,
)


def _param_digest(model: nn.Module) -> str:
    h = hashlib.sha256()
    for k in sorted(model.state_dict().keys()):
        h.update(k.encode('utf-8'))
        h.update(model.state_dict()[k].detach().cpu().numpy().astype(np.float32).tobytes())
    return h.hexdigest()[:16]


def run_child_creation_causal_test(
    base_model: OmegaV26KRCModel,
    target_family: str,
    ood_family: str,
    root_seed: int,
    n_child_blocks: int = 8,
    train_stream: int = 701,
    eval_stream: int = 751,
    ood_stream: int = 771,
    steps: int = 32,
    device: str = 'cpu',
) -> Dict[str, Any]:
    """Phase B4: Direct causal test of whether immutable parent revisions accelerate creation of a NEW child revision K_j!"""
    tr_blocks = [collect_batch_episodes(target_family, root_seed, train_stream, b, n_episodes=4, steps=steps, device=device) for b in range(n_child_blocks)]
    ev_batch = collect_batch_episodes(target_family, root_seed, eval_stream, 0, n_episodes=4, steps=steps, device=device)
    ood_batch = collect_batch_episodes(ood_family, root_seed, ood_stream, 0, n_episodes=4, steps=steps, action_override_mode='eval_c13_c24', device=device)
    traj_sha = trajectory_sha256(tr_blocks + [ev_batch, ood_batch])

    # Freeze base backbone prediction on train/eval/ood so ALL 6 child conditions learn the EXACT same residual target!
    m_frozen = copy.deepcopy(base_model)
    m_frozen.probe_mode_active = True
    m_frozen.probe_anchor_keys = []  # base-only fixed residual target!
    with torch.no_grad():
        tr_cache = []
        for tb in tr_blocks:
            o = m_frozen.forward_sequence(tb['obs'], tb['act'], mediation_mode='Knowledge_Blocked')
            tr_cache.append((o['x_trace'], o['mu'], o['logvar'], tb['obs'][:, 1:, :], m_frozen.eval_archived_dag(o['x_trace'])))
        ev_o = m_frozen.forward_sequence(ev_batch['obs'], ev_batch['act'], mediation_mode='Knowledge_Blocked')
        ev_x, ev_mu, ev_lv, ev_tgt = ev_o['x_trace'], ev_o['mu'], ev_o['logvar'], ev_batch['obs'][:, 1:, :]
        ev_arch = m_frozen.eval_archived_dag(ev_x)

        ood_o = m_frozen.forward_sequence(ood_batch['obs'], ood_batch['act'], mediation_mode='Knowledge_Blocked')
        ood_x, ood_mu, ood_lv, ood_tgt = ood_o['x_trace'], ood_o['mu'], ood_o['logvar'], ood_batch['obs'][:, 1:, :]
        ood_arch = m_frozen.eval_archived_dag(ood_x)

    # Autonomously select top relevant parents from block 0 seed residual!
    seed_x, seed_mu, _, seed_tgt, _ = tr_cache[0]
    real_parents, real_depth = m_frozen._select_parents_autonomously(seed_x, seed_tgt - seed_mu)
    all_arch_keys = sorted(m_frozen.certified_archive.keys())
    # Construct irrelevant parents: certified revisions NOT in real_parents (or shifted if all selected)
    irrel_pool = [k for k in all_arch_keys if k not in real_parents]
    if not irrel_pool and len(all_arch_keys) >= 2:
        irrel_pool = list(reversed(all_arch_keys))[:len(real_parents)]
    irrel_parents = irrel_pool[:max(1, len(real_parents))] if real_parents else []

    base_ev_nll = float(m_frozen.gaussian_nll_per_step(ev_mu, ev_lv, ev_tgt).mean().item())
    target_tau = base_ev_nll - 0.15  # clear improvement threshold over frozen base!

    mode_specs = [
        ('Real_Parents', real_parents, 'Real_Parents'),
        ('Parents_Blocked_During_Learning', real_parents, 'Parents_Blocked_During_Learning'),
        ('Irrelevant_Parents', irrel_parents, 'Real_Parents'),
        ('ConstNorm_Sham_Parents', real_parents, 'ConstNorm_Sham_Parents'),
        ('Corrupted_Parents', real_parents, 'Corrupted_Parents'),
    ]

    results: Dict[str, Any] = {}
    trained_real_child: Optional[FunctionalRevision] = None

    for label, pkeys, omode in mode_specs:
        torch.manual_seed((root_seed * 13331 + 42) % (2**31 - 1))
        child = FunctionalRevision(TRACE_DIM, OBS_DIM, rank=m_frozen.cfg.rev_rank, ctx_hidden=m_frozen.cfg.ctx_hidden).to(device)
        # Always include ALL child parameters in identical persistent Adam!
        opt = torch.optim.Adam(child.parameters(), lr=8.0e-3)

        def _eval_child(x_in, mu_b, lv_b, tgt, arch_c, eval_omode: str) -> Tuple[float, float]:
            with torch.no_grad():
                pb = m_frozen._assemble_parent_bus(x_in, pkeys, arch_c, override_mode=eval_omode, sham_seed=91, step_offset=0)
                c_j, _, F_j = child.forward_rev(x_in, pb)
                nll = float(m_frozen.gaussian_nll_per_step(mu_b + c_j * F_j, lv_b, tgt).mean().item())
                p_outs = [arch_c[pk][0] * arch_c[pk][2] for pk in pkeys if pk in arch_c]
                nov = compute_non_copy_novelty(p_outs, c_j * F_j) if eval_omode == 'Real_Parents' else 1.0
                return nll, nov

        nll0, _ = _eval_child(ev_x, ev_mu, ev_lv, ev_tgt, ev_arch, omode)
        curve = [nll0]
        last_nov = 1.0
        for b in range(n_child_blocks):
            x_t, mu_t, lv_t, tgt_t, arch_t = tr_cache[b]
            pb_t = m_frozen._assemble_parent_bus(x_t, pkeys, arch_t, override_mode=omode, sham_seed=91 + b, step_offset=b * steps)
            for _ in range(8):
                opt.zero_grad()
                c_j, _, F_j = child.forward_rev(x_t, pb_t)
                loss = m_frozen.gaussian_nll_per_step(mu_t + c_j * F_j, lv_t, tgt_t).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(child.parameters(), 3.0)
                opt.step()
            nll_b, last_nov = _eval_child(ev_x, ev_mu, ev_lv, ev_tgt, ev_arch, omode)
            curve.append(nll_b)

        ood_nll, _ = _eval_child(ood_x, ood_mu, ood_lv, ood_tgt, ood_arch, omode)
        hit = next((idx for idx, v in enumerate(curve[1:], start=1) if v <= target_tau), None)
        results[label] = {
            'b0_nll': round(curve[0], 6),
            'AUC_learn': round(float(np.mean(curve[1:])), 6),
            'final_nll': round(curve[-1], 6),
            'gain_over_frozen_base': round(base_ev_nll - curve[-1], 6),
            'ood_unseen_comp_nll': round(ood_nll, 6),
            'non_copy_novelty': round(last_nov, 4),
            'N_tau_blocks': hit if hit is not None else n_child_blocks,
            'N_tau_censored': (hit is None),
            'curve': [round(x, 6) for x in curve],
        }
        if label == 'Real_Parents':
            trained_real_child = copy.deepcopy(child)

    # 6th condition: Post_Creation_Parent_Ablation (train with Real_Parents, then zero parent calls at eval!)
    if trained_real_child is not None:
        with torch.no_grad():
            c_a, _, F_a = trained_real_child.forward_rev(ev_x, None)
            abl_ev = float(m_frozen.gaussian_nll_per_step(ev_mu + c_a * F_a, ev_lv, ev_tgt).mean().item())
            c_o, _, F_o = trained_real_child.forward_rev(ood_x, None)
            abl_ood = float(m_frozen.gaussian_nll_per_step(ood_mu + c_o * F_o, ood_lv, ood_tgt).mean().item())
        results['Post_Creation_Parent_Ablation'] = {
            'final_nll_parents_ablated': round(abl_ev, 6),
            'post_creation_drop_nats': round(abl_ev - results['Real_Parents']['final_nll'], 6),
            'ood_nll_parents_ablated': round(abl_ood, 6),
        }

    return {
        'target_family': target_family,
        'ood_family': ood_family,
        'n_selected_real_parents': len(real_parents),
        'real_parents': real_parents,
        'irrelevant_parents': irrel_parents,
        'frozen_base_ev_nll': round(base_ev_nll, 6),
        'trajectory_sha256': traj_sha,
        'modes': results,
        'delta_vs_blocked': round(results['Parents_Blocked_During_Learning']['AUC_learn'] - results['Real_Parents']['AUC_learn'], 6),
        'delta_vs_irrelevant': round(results['Irrelevant_Parents']['AUC_learn'] - results['Real_Parents']['AUC_learn'], 6),
        'delta_vs_constnorm_sham': round(results['ConstNorm_Sham_Parents']['AUC_learn'] - results['Real_Parents']['AUC_learn'], 6),
        'delta_vs_corrupted': round(results['Corrupted_Parents']['AUC_learn'] - results['Real_Parents']['AUC_learn'], 6),
    }


def run_krc_probe_intervention(
    base_model: OmegaV26KRCModel,
    probe_family: str,
    root_seed: int,
    n_probe_blocks: int = 8,
    probe_stream: int = 801,
    eval_stream: int = 851,
    n_train_eps: int = 4,
    n_eval_eps: int = 4,
    steps: int = 32,
    modes: Tuple[str, ...] = ('Normal', 'Knowledge_Blocked', 'ConstNorm_Sham', 'Restored_Knowledge'),
    target_nll_tau: float = -0.35,
    action_override_mode: str = 'passive',
    device: str = 'cpu',
) -> Dict[str, Any]:
    """Zero-Parent-Bias causal probe with Equal Persistent Adam, ConstNorm_Sham, and Train x Eval separation."""
    train_blocks = [
        collect_batch_episodes(probe_family, root_seed, probe_stream, b, n_episodes=n_train_eps, steps=steps, action_override_mode=action_override_mode, device=device)
        for b in range(n_probe_blocks)
    ]
    eval_batch = collect_batch_episodes(probe_family, root_seed, eval_stream, 0, n_episodes=n_eval_eps, steps=steps, action_override_mode=action_override_mode, device=device)
    traj_sha = trajectory_sha256(train_blocks + [eval_batch])

    anchor_keys = sorted(base_model.certified_archive.keys())
    half_b = n_probe_blocks // 2
    mode_results: Dict[str, Any] = {}

    for mode in modes:
        m = copy.deepcopy(base_model)
        seed_p = (int(root_seed) * 10007 + sum(ord(c) for c in probe_family)) % (2**31 - 1)
        torch.manual_seed(seed_p)
        m.replay_rng = np.random.default_rng(seed_p + 17)
        if m.reparam_bank is not None:
            m.reparam_bank.reset_bank_adapter()
            m.probe_mode_active = True
            m.probe_anchor_keys = list(anchor_keys)

        probe_params = list(m._base_parameters()) + (list(m.reparam_bank.parameters()) if m.reparam_bank is not None else [])
        probe_opt = torch.optim.Adam(probe_params, lr=m.cfg.lr_probe)

        eff_b0 = 'Knowledge_Blocked' if mode == 'Restored_Knowledge' else mode
        ev0_s = m.evaluate_batch(eval_batch['obs'], eval_batch['act'], mediation_mode=eff_b0, sham_seed=91, step_offset=0)
        ev0_o = m.evaluate_batch(eval_batch['obs'], eval_batch['act'], mediation_mode='Knowledge_Blocked', sham_seed=91, step_offset=0)
        nll_same, nll_off = [ev0_s['eval_nll']], [ev0_o['eval_nll']]

        for b in range(n_probe_blocks):
            cur_mode = ('Knowledge_Blocked' if b < half_b else 'Normal') if mode == 'Restored_Knowledge' else mode
            tb = train_blocks[b]
            B, T, _ = tb['act'].shape
            m.stats_env_steps_probe += int(B * T)
            for ep_i in range(m.cfg.probe_epochs_per_block):
                probe_opt.zero_grad()
                out = m.forward_sequence(tb['obs'], tb['act'], mediation_mode=cur_mode, sham_seed=91 + b, step_offset=b * steps)
                tgt = tb['obs'][:, 1:, :]
                nll = m.gaussian_nll_per_step(out['mu'], out['logvar'], tgt).mean()
                l1 = m.gaussian_nll_per_step(out['mu1'], out['logvar'].detach(), tgt)
                l2 = m.gaussian_nll_per_step(out['mu2'], out['logvar'].detach(), tgt)
                mask = ((torch.arange(B, device=tb['obs'].device) + ep_i) % 2 == 0).float().view(B, 1)
                loss = nll + 0.25 * (mask * l1 + (1.0 - mask) * l2).mean()
                rep = m._sample_replay(max(2, B // 2), tb['obs'].device)
                if rep is not None:
                    ro, ra = rep
                    rout = m.forward_sequence(ro, ra, mediation_mode=cur_mode, sham_seed=91 + b, step_offset=b * steps)
                    loss = loss + m.cfg.replay_weight * m.gaussian_nll_per_step(rout['mu'], rout['logvar'], ro[:, 1:, :]).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(probe_params, 3.0)
                probe_opt.step()
                m.stats_train_flops += m._step_flops(is_backward=True) * float(B * T)

            ev_s = m.evaluate_batch(eval_batch['obs'], eval_batch['act'], mediation_mode=cur_mode, sham_seed=91 + b, step_offset=0)
            ev_o = m.evaluate_batch(eval_batch['obs'], eval_batch['act'], mediation_mode='Knowledge_Blocked', sham_seed=91 + b, step_offset=0)
            nll_same.append(ev_s['eval_nll'])
            nll_off.append(ev_o['eval_nll'])

        hit = next((idx for idx, val in enumerate(nll_same[1:], start=1) if val <= target_nll_tau), None)
        mode_results[mode] = {
            'nll_curve_same': [round(x, 6) for x in nll_same],
            'nll_curve_med_off': [round(x, 6) for x in nll_off],
            'AUC_learn': round(float(np.mean(nll_same[1:])), 6),
            'AUC_med_off_eval': round(float(np.mean(nll_off[1:])), 6),
            'AUC_half2': round(float(np.mean(nll_same[half_b + 1:])), 6),
            'final_probe_nll': round(nll_same[-1], 6),
            'N_tau_blocks': hit if hit is not None else n_probe_blocks,
            'N_tau_censored': (hit is None),
            'post_probe_param_hash': _param_digest(m),
        }

    out: Dict[str, Any] = {
        'probe_family': probe_family,
        'n_archived_parents': len(anchor_keys),
        'full_trajectory_sha256': traj_sha,
        'modes': mode_results,
    }
    if 'Normal' in mode_results and 'Knowledge_Blocked' in mode_results:
        out['b0_diff_blk'] = round(abs(mode_results['Normal']['nll_curve_same'][0] - mode_results['Knowledge_Blocked']['nll_curve_same'][0]), 10)
        out['delta_vs_blocked'] = round(mode_results['Knowledge_Blocked']['AUC_learn'] - mode_results['Normal']['AUC_learn'], 6)
        out['delta_med_off_eval'] = round(mode_results['Knowledge_Blocked']['AUC_med_off_eval'] - mode_results['Normal']['AUC_med_off_eval'], 6)
    if 'Normal' in mode_results and 'ConstNorm_Sham' in mode_results:
        out['b0_diff_shm'] = round(abs(mode_results['Normal']['nll_curve_same'][0] - mode_results['ConstNorm_Sham']['nll_curve_same'][0]), 10)
        out['delta_vs_sham'] = round(mode_results['ConstNorm_Sham']['AUC_learn'] - mode_results['Normal']['AUC_learn'], 6)
    if 'Knowledge_Blocked' in mode_results and 'Restored_Knowledge' in mode_results:
        b_c, r_c = mode_results['Knowledge_Blocked']['nll_curve_same'], mode_results['Restored_Knowledge']['nll_curve_same']
        out['restored_half1_max_diff'] = round(max(abs(b_c[i] - r_c[i]) for i in range(half_b + 1)), 10)
        out['delta_restored_h2'] = round(mode_results['Knowledge_Blocked']['AUC_half2'] - mode_results['Restored_Knowledge']['AUC_half2'], 6)
    return out
