"""OMEGA v2.4-SKD Staged CPU/GPU DEV Runner (SKD_001_V24_DEV_CONTRACT).

Executes:
- Stage S1 (Architecture & Causal Mediation under strict Passive Exogenous actions):
  * E1_monolithic_dense (Monolithic-favorable) + E1_dense_novel_probe
  * E2_compositional_reemerge (SKD-favorable 3-stage + re-emergence) + stage probes @ b16, b32 + E2_comp_probe_A
  * E3_counterexample_local (Local M1 sign-flip counterexample while M2 stays valid)
  * E4_hard_chaotic_drift (Both-can-fail stress world)
  * E5_null_noise (Pure unlearnable noise null control)
  * E6_reg_coupled_e3 (v2.2/v2.3 regression continuity)
- Stage S2 (Independent Active Inquiry + Yoked Experience-Swap on E7_action_disambig & E5_null_noise):
  * Passive_Exogenous, Random_BudgetMatched, Active_SKD_Inquiry
  * Yoked_ActiveData_to_PassiveSKD, Yoked_ActiveData_to_SKD_NoMed, Yoked_ActiveData_to_Monolithic

Strict P13 guarantees:
- Hard provenance hash binding on every job JSON (NO silent reuse across source/contract edits!).
- Exact resource accounting (max_params, active_params, train_flops_est, eval_flops_est, env_steps).
- Absolute paired effect sizes (Delta_NLL in nats = control - target, paired Cohen's dz, win counts).
- Confirmation roots (62001..62012, 72001..72012) and confirmation worlds are strictly guarded.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import math
import os
import pathlib
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

SRC_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from envs_v24_skd import (
    LOCKED_CONFIRM_ROOTS,
    LOCKED_CONFIRM_WORLDS,
    collect_batch_episodes,
    trajectory_sha256,
)
from infra_v24 import (
    atomic_write_json,
    compute_provenance_bundle,
    export_verified_zip,
    load_verified_cached_result,
)
from omega_v24_skd_core import (
    ENGINE_ID,
    OmegaV24SKDModel,
    collect_active_or_policy_episodes,
    make_arm_config,
)
from skd_interventions_v24 import run_skd_causal_probe

DEV_ROOTS = [71001, 71002, 71003, 71004]


def _paired_stats(ctrl: List[float], target: List[float]) -> Dict[str, Any]:
    """Computes absolute paired NLL gain = ctrl - target (positive = target better), Cohen's dz, and wins."""
    diffs = [c - t for c, t in zip(ctrl, target)]
    mean_d = float(statistics.mean(diffs))
    sd_d = float(statistics.stdev(diffs)) if len(diffs) >= 2 else 0.0
    dz = mean_d / sd_d if sd_d > 1e-12 else (float('inf') if abs(mean_d) > 1e-12 else 0.0)
    wins = sum(1 for d in diffs if d > 0.0)
    return {
        'mean_delta_nats': round(mean_d, 6),
        'std_delta_nats': round(sd_d, 6),
        'paired_cohens_dz': round(dz, 4) if math.isfinite(dz) else None,
        'wins': f'{wins}/{len(diffs)}',
        'per_root_delta_nats': [round(d, 6) for d in diffs],
    }


def run_s1_job(spec: Dict[str, Any]) -> Dict[str, Any]:
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    torch.set_num_threads(1)

    fam = spec['family']
    arm = spec['arm']
    root = int(spec['root'])
    n_blocks = int(spec['n_blocks'])
    device = spec.get('device', 'cpu')
    out_path = pathlib.Path(spec['out_file'])
    prov = spec['provenance']

    assert root not in LOCKED_CONFIRM_ROOTS, f'FORBIDDEN confirmation root: {root}'
    assert fam not in LOCKED_CONFIRM_WORLDS, f'FORBIDDEN confirmation world: {fam}'

    cached = load_verified_cached_result(out_path, prov, allow_reuse=spec.get('allow_verified_reuse', False))
    if cached is not None:
        return cached

    t0 = time.perf_counter()
    cfg = make_arm_config(arm)
    model = OmegaV24SKDModel(cfg, root_seed=root).to(device)

    steps = 32
    n_tr_eps = 4
    n_val_eps = 3

    # Build fixed independent evaluation sets
    if fam == 'E2_compositional_reemerge':
        ev_m1 = collect_batch_episodes(fam, root, 501, 0, n_episodes=4, steps=steps, eval_context='stage1_m1_m2', action_override_mode='eval_m1', device=device)
        ev_m2 = collect_batch_episodes(fam, root, 502, 0, n_episodes=4, steps=steps, eval_context='stage1_m1_m2', action_override_mode='eval_m2', device=device)
        ev_m3 = collect_batch_episodes(fam, root, 503, 0, n_episodes=4, steps=steps, eval_context='stage2_m3_only', action_override_mode='eval_m3', device=device)
    elif fam == 'E3_counterexample_local':
        ev_m1_pre = collect_batch_episodes(fam, root, 511, 0, n_episodes=4, steps=steps, eval_context='eval_m1_pre', action_override_mode='eval_m1', device=device)
        ev_m1_post = collect_batch_episodes(fam, root, 512, 0, n_episodes=4, steps=steps, eval_context='eval_m1_post', action_override_mode='eval_m1', device=device)
        ev_m2_ref = collect_batch_episodes(fam, root, 513, 0, n_episodes=4, steps=steps, eval_context='eval_m2', action_override_mode='eval_m2', device=device)
    else:
        ev_std = collect_batch_episodes(fam, root, 501, 0, n_episodes=4, steps=steps, device=device)

    eval_curve = []
    stage_probes: Dict[str, Any] = {}
    stage2_out_of_ctx_demotions = 0
    m1_demotion_rel_block: Optional[int] = None
    e3_pre_flip_m2_nll: Optional[float] = None
    e3_post_flip_m2_nll: Optional[float] = None
    e3_post_flip_m1_curve: List[float] = []

    for b in range(n_blocks):
        tb = collect_batch_episodes(fam, root, 101, b, n_episodes=n_tr_eps, steps=steps, device=device)
        vb = collect_batch_episodes(fam, root, 151, b, n_episodes=n_val_eps, steps=steps, device=device)
        pre_dem = model.event_counts.get('DEMOTE_DORMANT', 0)
        model.train_on_block(tb['obs'], tb['act'], vb['obs'], vb['act'])
        post_dem = model.event_counts.get('DEMOTE_DORMANT', 0)

        if fam == 'E2_compositional_reemerge' and 16 <= b < 32:
            if post_dem > pre_dem:
                stage2_out_of_ctx_demotions += (post_dem - pre_dem)

        if fam == 'E3_counterexample_local':
            if b == 17:
                e3_pre_flip_m2_nll = model.evaluate_batch(ev_m2_ref['obs'], ev_m2_ref['act'])['eval_nll']
            if b >= 18:
                if post_dem > pre_dem and m1_demotion_rel_block is None:
                    m1_demotion_rel_block = (b - 18) + 1
                if (b - 18) < 6:
                    e3_post_flip_m1_curve.append(model.evaluate_batch(ev_m1_post['obs'], ev_m1_post['act'])['eval_nll'])

        cur_j = b + 1
        # Stage probes on E2 for recursive efficiency growth (C5)
        if fam == 'E2_compositional_reemerge' and spec.get('run_stage_probes') and cur_j in (16, 32):
            sp_modes = ('Normal', 'Knowledge_Blocked', 'Nonlinear_Sham') if cfg.enable_units else ('Normal',)
            stage_probes[f'after_block_{cur_j}'] = run_skd_causal_probe(
                model, 'E2_comp_probe_A', root, n_probe_blocks=8,
                probe_stream=801, eval_stream=851, n_train_eps=4, n_eval_eps=4, steps=steps,
                modes=sp_modes, device=device,
            )

        if (cur_j % 8 == 0) or (cur_j == n_blocks):
            is_end = (cur_j == n_blocks)
            if fam == 'E2_compositional_reemerge':
                r1 = model.evaluate_batch(ev_m1['obs'], ev_m1['act'], compute_knockouts=is_end)
                r2 = model.evaluate_batch(ev_m2['obs'], ev_m2['act'], compute_knockouts=False)
                r3 = model.evaluate_batch(ev_m3['obs'], ev_m3['act'], compute_knockouts=False)
                bal_nll = round((r1['eval_nll'] + r2['eval_nll'] + r3['eval_nll']) / 3.0, 6)
                eval_curve.append({
                    'block': cur_j, 'eval_nll': bal_nll,
                    'm1_nll': r1['eval_nll'], 'm2_nll': r2['eval_nll'], 'm3_nll': r3['eval_nll'],
                    'm1_r2': r1['eval_r2'],
                    **({k: r1[k] for k in ('joint_knockout_nats', 'indiv_knockout_nats', 'local_knockout_nats') if k in r1}),
                })
            elif fam == 'E3_counterexample_local':
                r1p = model.evaluate_batch(ev_m1_post['obs'], ev_m1_post['act'], compute_knockouts=is_end)
                r2 = model.evaluate_batch(ev_m2_ref['obs'], ev_m2_ref['act'], compute_knockouts=False)
                if is_end:
                    e3_post_flip_m2_nll = r2['eval_nll']
                eval_curve.append({
                    'block': cur_j,
                    'eval_nll': round(0.5 * (r1p['eval_nll'] + r2['eval_nll']), 6),
                    'm1_post_nll': r1p['eval_nll'], 'm2_nll': r2['eval_nll'],
                })
            else:
                ev_r = model.evaluate_batch(ev_std['obs'], ev_std['act'], compute_knockouts=is_end)
                eval_curve.append({'block': cur_j, **ev_r})

    # Novel probe causal intervention at end of lifetime
    probe_res = None
    if spec.get('probe_family'):
        p_modes = ('Normal', 'Knowledge_Blocked', 'Nonlinear_Sham', 'Restored_Knowledge') if cfg.enable_units else ('Normal',)
        probe_res = run_skd_causal_probe(
            model, spec['probe_family'], root, n_probe_blocks=int(spec.get('probe_blocks', 8)),
            probe_stream=801, eval_stream=851, n_train_eps=4, n_eval_eps=4, steps=steps,
            modes=p_modes, device=device,
        )

    res = {
        'stage': 'S1_Architecture_Passive',
        'engine_id': ENGINE_ID,
        'provenance': prov,
        'family': fam,
        'arm': arm,
        'root': root,
        'n_blocks': n_blocks,
        'wall_seconds': round(time.perf_counter() - t0, 2),
        'resources': model.get_resource_accounting(),
        'event_counts': model.event_counts,
        'units_summary': [
            {
                'slot': i, 'status': u.status, 'unit_id': u.unit_id, 'born_block': u.born_block,
                'active_blocks': u.active_blocks, 'preserved_inactive_blocks': u.preserved_inactive_blocks,
                'e_cert': round(u.e_cert, 3), 's_harm': round(u.s_harm, 3),
                'last_ctx_cov': round(u.last_ctx_cov, 4), 'last_local_gain': round(u.last_local_gain, 4),
            }
            for i, u in enumerate(model.units) if u.status != 'EMPTY'
        ],
        'eval_curve': eval_curve,
        'eval_end': eval_curve[-1] if eval_curve else None,
        'stage_probes': stage_probes,
        'probe_interventions': probe_res,
        'extra_diag': {
            'stage2_out_of_ctx_demotions': stage2_out_of_ctx_demotions,
            'e3_m1_demotion_rel_block': m1_demotion_rel_block,
            'e3_pre_flip_m2_nll': e3_pre_flip_m2_nll,
            'e3_post_flip_m2_nll': e3_post_flip_m2_nll,
            'e3_m2_degradation_nats': round((e3_post_flip_m2_nll - e3_pre_flip_m2_nll), 6) if (e3_pre_flip_m2_nll is not None and e3_post_flip_m2_nll is not None) else None,
            'e3_post_flip_m1_curve': [round(x, 6) for x in e3_post_flip_m1_curve],
        },
    }
    atomic_write_json(out_path, res)
    return res


def run_s2_root_bundle(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Runs Stage S2 (Active Inquiry + Passive + Random + Yoked Experience-Swap) for one (family, root)."""
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    torch.set_num_threads(1)

    fam = spec['family']
    root = int(spec['root'])
    n_blocks = int(spec['n_blocks'])
    device = spec.get('device', 'cpu')
    out_path = pathlib.Path(spec['out_file'])
    prov = spec['provenance']

    assert root not in LOCKED_CONFIRM_ROOTS, f'FORBIDDEN confirmation root: {root}'
    assert fam not in LOCKED_CONFIRM_WORLDS, f'FORBIDDEN confirmation world: {fam}'

    cached = load_verified_cached_result(out_path, prov, allow_reuse=spec.get('allow_verified_reuse', False))
    if cached is not None:
        return cached

    t0 = time.perf_counter()
    steps = 32
    n_tr_eps = 4
    n_val_eps = 3

    # Independent held-out full-space intervention test set!
    eval_mode = 'eval_full_disambig' if fam == 'E7_action_disambig' else 'passive'
    ev_test = collect_batch_episodes(fam, root, 601, 0, n_episodes=8, steps=steps, action_override_mode=eval_mode, device=device)

    policy_results: Dict[str, Any] = {}
    recorded_active_train: List[Dict[str, Any]] = []
    recorded_active_val: List[Dict[str, Any]] = []

    # 1. Run Active_SKD_Inquiry FIRST and record exact (obs, act) trajectories for Yoked Experience-Swap!
    for pol in ('Active_SKD_Inquiry', 'Passive_Exogenous', 'Random_BudgetMatched'):
        m = OmegaV24SKDModel(make_arm_config('SKD_Unified'), root_seed=root).to(device)
        decoy_rates, probe_rates = [], []
        curve = []
        for b in range(n_blocks):
            # Warmup 2 blocks with broad random actions on Active so heteroscedastic logvar sees noise channel
            eff_pol = 'Random_BudgetMatched' if (pol == 'Active_SKD_Inquiry' and b < 2) else pol
            tb = collect_active_or_policy_episodes(m, fam, root, 101, b, n_episodes=n_tr_eps, steps=steps, policy=eff_pol, device=device)
            vb = collect_active_or_policy_episodes(m, fam, root, 151, b, n_episodes=n_val_eps, steps=steps, policy=eff_pol, device=device)
            if pol == 'Active_SKD_Inquiry':
                recorded_active_train.append(tb)
                recorded_active_val.append(vb)
            if b >= 2:
                decoy_rates.append(tb['decoy_rate'])
                probe_rates.append(tb['probe_rate'])
            m.train_on_block(tb['obs'], tb['act'], vb['obs'], vb['act'])
            if ((b + 1) % 7 == 0) or (b + 1 == n_blocks):
                ev = m.evaluate_batch(ev_test['obs'], ev_test['act'], compute_knockouts=(b + 1 == n_blocks))
                curve.append({'block': b + 1, **ev})
        policy_results[pol] = {
            'arm': 'SKD_Unified',
            'policy': pol,
            'mean_decoy_rate': round(float(np.mean(decoy_rates)) if decoy_rates else 0.0, 4),
            'mean_probe_rate': round(float(np.mean(probe_rates)) if probe_rates else 0.0, 4),
            'eval_curve': curve,
            'eval_end': curve[-1],
            'resources': m.get_resource_accounting(),
            'event_counts': m.event_counts,
        }

    active_traj_sha = trajectory_sha256(recorded_active_train)

    # 2. Yoked Experience-Swap: feed the EXACT Active_SKD_Inquiry trajectories passively into:
    #    (a) fresh SKD_Unified (with fresh RNG seed), (b) SKD_NoMediation, (c) Monolithic_MaxMatched
    for yoked_name, arm_name in [
        ('Yoked_ActiveData_to_PassiveSKD', 'SKD_Unified'),
        ('Yoked_ActiveData_to_SKD_NoMed', 'SKD_NoMediation'),
        ('Yoked_ActiveData_to_Monolithic', 'Monolithic_MaxMatched'),
    ]:
        m = OmegaV24SKDModel(make_arm_config(arm_name), root_seed=root).to(device)
        curve = []
        for b in range(n_blocks):
            tb = recorded_active_train[b]
            vb = recorded_active_val[b]
            m.train_on_block(tb['obs'], tb['act'], vb['obs'], vb['act'])
            if ((b + 1) % 7 == 0) or (b + 1 == n_blocks):
                ev = m.evaluate_batch(ev_test['obs'], ev_test['act'], compute_knockouts=(b + 1 == n_blocks))
                curve.append({'block': b + 1, **ev})
        policy_results[yoked_name] = {
            'arm': arm_name,
            'policy': yoked_name,
            'yoked_trajectory_sha256': active_traj_sha,
            'eval_curve': curve,
            'eval_end': curve[-1],
            'resources': m.get_resource_accounting(),
            'event_counts': m.event_counts,
        }

    # Also run Passive_Exogenous on Monolithic_MaxMatched for clean 2x2 decomposition!
    m_mp = OmegaV24SKDModel(make_arm_config('Monolithic_MaxMatched'), root_seed=root).to(device)
    curve_mp = []
    for b in range(n_blocks):
        tb = collect_batch_episodes(fam, root, 101, b, n_episodes=n_tr_eps, steps=steps, action_override_mode='passive', device=device)
        vb = collect_batch_episodes(fam, root, 151, b, n_episodes=n_val_eps, steps=steps, action_override_mode='passive', device=device)
        m_mp.train_on_block(tb['obs'], tb['act'], vb['obs'], vb['act'])
        if ((b + 1) % 7 == 0) or (b + 1 == n_blocks):
            curve_mp.append({'block': b + 1, **m_mp.evaluate_batch(ev_test['obs'], ev_test['act'])})
    policy_results['Passive_Monolithic'] = {
        'arm': 'Monolithic_MaxMatched',
        'policy': 'Passive_Exogenous',
        'eval_curve': curve_mp,
        'eval_end': curve_mp[-1],
        'resources': m_mp.get_resource_accounting(),
    }

    res = {
        'stage': 'S2_Active_Inquiry_Yoked',
        'engine_id': ENGINE_ID,
        'provenance': prov,
        'family': fam,
        'root': root,
        'n_blocks': n_blocks,
        'wall_seconds': round(time.perf_counter() - t0, 2),
        'active_trajectory_sha256': active_traj_sha,
        'policies': policy_results,
    }
    atomic_write_json(out_path, res)
    return res


def build_dev_specs(out_dir: pathlib.Path, prov: Dict[str, Any], roots: List[int], device: str = 'cpu') -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    jobs_dir = out_dir / 'jobs'
    jobs_dir.mkdir(parents=True, exist_ok=True)
    s1_specs: List[Dict[str, Any]] = []
    all_5_arms = ['Monolithic_MaxMatched', 'Monolithic_ActiveMatched', 'Legacy_RPC_Additive', 'SKD_Unified', 'SKD_NoMediation']
    core_3_arms = ['Monolithic_MaxMatched', 'Legacy_RPC_Additive', 'SKD_Unified']

    s1_envs = [
        ('E1_monolithic_dense', 36, 'E1_dense_novel_probe', 8, False, all_5_arms),
        ('E2_compositional_reemerge', 48, 'E2_comp_probe_A', 8, True, all_5_arms),
        ('E3_counterexample_local', 36, None, 0, False, ['Monolithic_MaxMatched', 'Legacy_RPC_Additive', 'SKD_Unified']),
        ('E4_hard_chaotic_drift', 36, None, 0, False, core_3_arms),
        ('E5_null_noise', 24, None, 0, False, ['Legacy_RPC_Additive', 'SKD_Unified']),
        ('E6_reg_coupled_e3', 36, None, 0, False, core_3_arms),
    ]
    for fam, nb, pfam, pblk, sp, arms in s1_envs:
        for arm in arms:
            for rt in roots:
                s1_specs.append({
                    'family': fam, 'arm': arm, 'root': rt, 'n_blocks': nb,
                    'probe_family': pfam, 'probe_blocks': pblk, 'run_stage_probes': sp,
                    'device': device, 'provenance': prov,
                    'out_file': str(jobs_dir / f'S1__{fam}__{arm}__r{rt}.json'),
                })

    s2_specs: List[Dict[str, Any]] = []
    for fam, nb in [('E7_action_disambig', 28), ('E5_null_noise', 20)]:
        for rt in roots:
            s2_specs.append({
                'family': fam, 'root': rt, 'n_blocks': nb,
                'device': device, 'provenance': prov,
                'out_file': str(jobs_dir / f'S2__{fam}__r{rt}.json'),
            })
    return s1_specs, s2_specs


def aggregate_dev_summary(s1_results: List[Dict[str, Any]], s2_results: List[Dict[str, Any]], prov: Dict[str, Any], out_path: pathlib.Path) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        'engine_id': ENGINE_ID,
        'provenance': prov,
        'n_s1_jobs': len(s1_results),
        'n_s2_bundles': len(s2_results),
        'stage_s1': {},
        'stage_s2': {},
    }

    # Aggregate S1 by (family, arm)
    by_fa: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in s1_results:
        by_fa.setdefault((r['family'], r['arm']), []).append(r)

    for (fam, arm), rows in sorted(by_fa.items()):
        rows.sort(key=lambda x: int(x['root']))
        fam_d = summary['stage_s1'].setdefault(fam, {})
        end_nlls = [r['eval_end']['eval_nll'] for r in rows]
        act_params = [r['resources']['active_params'] for r in rows]
        max_params = [r['resources']['max_params'] for r in rows]
        tr_flops = [r['resources']['train_flops_est'] for r in rows]
        ev_flops = [r['resources']['eval_flops_est'] for r in rows]
        n_prov = [r['resources']['n_provisional'] for r in rows]
        n_cert = [r['resources']['n_certified'] for r in rows]
        n_act = [r['resources']['n_active_units'] for r in rows]
        wall = [r['wall_seconds'] for r in rows]

        entry: Dict[str, Any] = {
            'n_roots': len(rows),
            'mean_end_nll': round(statistics.mean(end_nlls), 6),
            'per_root_end_nll': [round(x, 6) for x in end_nlls],
            'mean_active_params': round(statistics.mean(act_params), 1),
            'max_params': max_params[0],
            'mean_train_gflops': round(statistics.mean(tr_flops) / 1e9, 4),
            'mean_eval_gflops': round(statistics.mean(ev_flops) / 1e9, 4),
            'total_active_units_end': sum(n_act),
            'total_prov_end': sum(n_prov),
            'total_cert_end': sum(n_cert),
            'mean_wall_sec': round(statistics.mean(wall), 2),
        }

        if fam == 'E2_compositional_reemerge':
            m1_nlls = [r['eval_end']['m1_nll'] for r in rows]
            kos = [r['eval_end'].get('joint_knockout_nats', 0.0) for r in rows]
            s2_dems = [r['extra_diag']['stage2_out_of_ctx_demotions'] for r in rows]
            entry['mean_m1_reemerge_nll'] = round(statistics.mean(m1_nlls), 6)
            entry['mean_m1_joint_ko_nats'] = round(statistics.mean(kos), 6)
            entry['total_stage2_out_of_ctx_demotions'] = sum(s2_dems)
            entry['total_preserved_inactive_unit_blocks'] = sum(
                sum(u['preserved_inactive_blocks'] for u in r['units_summary']) for r in rows
            )

        if fam == 'E3_counterexample_local':
            m1p = [r['eval_end']['m1_post_nll'] for r in rows]
            m2 = [r['eval_end']['m2_nll'] for r in rows]
            m2_deg = [r['extra_diag']['e3_m2_degradation_nats'] for r in rows if r['extra_diag']['e3_m2_degradation_nats'] is not None]
            dem_blks = [r['extra_diag']['e3_m1_demotion_rel_block'] for r in rows]
            entry['mean_m1_post_nll'] = round(statistics.mean(m1p), 6)
            entry['mean_m2_nll'] = round(statistics.mean(m2), 6)
            entry['mean_m2_degradation_nats'] = round(statistics.mean(m2_deg), 6) if m2_deg else None
            entry['m1_demotion_rel_blocks'] = dem_blks
            entry['m1_demoted_within_4blk'] = f"{sum(1 for x in dem_blks if x is not None and x <= 4)}/{len(dem_blks)}"

        # Probe causal interventions
        if rows[0].get('probe_interventions'):
            norm_aucs = [r['probe_interventions']['modes']['Normal']['AUC_learn'] for r in rows]
            entry['probe_normal_mean_auc'] = round(statistics.mean(norm_aucs), 6)
            entry['probe_normal_per_root_auc'] = [round(x, 6) for x in norm_aucs]
            if 'Knowledge_Blocked' in rows[0]['probe_interventions']['modes']:
                blk_aucs = [r['probe_interventions']['modes']['Knowledge_Blocked']['AUC_learn'] for r in rows]
                shm_aucs = [r['probe_interventions']['modes']['Nonlinear_Sham']['AUC_learn'] for r in rows]
                entry['probe_blocked_mean_auc'] = round(statistics.mean(blk_aucs), 6)
                entry['probe_sham_mean_auc'] = round(statistics.mean(shm_aucs), 6)
                entry['paired_gain_normal_vs_blocked'] = _paired_stats(blk_aucs, norm_aucs)
                entry['paired_gain_normal_vs_sham'] = _paired_stats(shm_aucs, norm_aucs)
                entry['max_b0_diff_blocked'] = max(r['probe_interventions']['b0_diff_normal_vs_blocked'] for r in rows)
                entry['max_b0_diff_sham'] = max(r['probe_interventions']['b0_diff_normal_vs_sham'] for r in rows)
                if 'Restored_Knowledge' in rows[0]['probe_interventions']['modes']:
                    h2_gains = [r['probe_interventions']['delta_nats_blocked_minus_restored_half2'] for r in rows]
                    entry['mean_restored_half2_gain_nats'] = round(statistics.mean(h2_gains), 6)
            # Stage probes recursive trajectory
            if rows[0].get('stage_probes'):
                sp_agg = {}
                for spk in sorted(rows[0]['stage_probes'].keys()):
                    n_sp = [r['stage_probes'][spk]['modes']['Normal']['AUC_learn'] for r in rows]
                    sp_e = {'normal_auc': round(statistics.mean(n_sp), 6)}
                    if 'Knowledge_Blocked' in rows[0]['stage_probes'][spk]['modes']:
                        b_sp = [r['stage_probes'][spk]['modes']['Knowledge_Blocked']['AUC_learn'] for r in rows]
                        s_sp = [r['stage_probes'][spk]['modes']['Nonlinear_Sham']['AUC_learn'] for r in rows]
                        sp_e['vs_blocked'] = _paired_stats(b_sp, n_sp)
                        sp_e['vs_sham'] = _paired_stats(s_sp, n_sp)
                    sp_agg[spk] = sp_e
                entry['stage_probes_summary'] = sp_agg

        fam_d[arm] = entry

    # Add head-to-head paired comparisons on E1 and E2 (SKD_Unified vs Monolithic_Max, Monolithic_Active, Legacy_RPC, SKD_NoMed)
    h2h: Dict[str, Any] = {}
    for fam in ('E1_monolithic_dense', 'E2_compositional_reemerge'):
        if fam in summary['stage_s1'] and 'SKD_Unified' in summary['stage_s1'][fam]:
            skd_aucs = summary['stage_s1'][fam]['SKD_Unified']['probe_normal_per_root_auc']
            h2h[fam] = {}
            for opp in ('Monolithic_MaxMatched', 'Monolithic_ActiveMatched', 'Legacy_RPC_Additive', 'SKD_NoMediation'):
                if opp in summary['stage_s1'][fam]:
                    opp_aucs = summary['stage_s1'][fam][opp]['probe_normal_per_root_auc']
                    h2h[fam][f'SKD_Unified_vs_{opp}_probe_auc'] = _paired_stats(opp_aucs, skd_aucs)
            if fam == 'E2_compositional_reemerge' and (fam, 'SKD_Unified') in by_fa:
                skd_m1 = [r['eval_end']['m1_nll'] for r in sorted(by_fa[(fam, 'SKD_Unified')], key=lambda x: x['root'])]
                for opp in ('Monolithic_MaxMatched', 'Monolithic_ActiveMatched', 'Legacy_RPC_Additive'):
                    if (fam, opp) in by_fa:
                        opp_m1 = [r['eval_end']['m1_nll'] for r in sorted(by_fa[(fam, opp)], key=lambda x: x['root'])]
                        h2h[fam][f'SKD_Unified_vs_{opp}_m1_reemerge'] = _paired_stats(opp_m1, skd_m1)
    summary['head_to_head_s1'] = h2h

    # Aggregate S2 by family
    by_s2: Dict[str, List[Dict[str, Any]]] = {}
    for r in s2_results:
        by_s2.setdefault(r['family'], []).append(r)

    for fam, rows in sorted(by_s2.items()):
        rows.sort(key=lambda x: int(x['root']))
        pol_names = list(rows[0]['policies'].keys())
        pol_agg = {}
        for pn in pol_names:
            nlls = [r['policies'][pn]['eval_end']['eval_nll'] for r in rows]
            r2s = [r['policies'][pn]['eval_end']['eval_r2'] for r in rows]
            pol_agg[pn] = {
                'mean_eval_nll': round(statistics.mean(nlls), 6),
                'per_root_eval_nll': [round(x, 6) for x in nlls],
                'mean_eval_r2': round(statistics.mean(r2s), 6),
                'mean_decoy_rate': round(statistics.mean([r['policies'][pn].get('mean_decoy_rate', 0.0) for r in rows]), 4) if 'mean_decoy_rate' in rows[0]['policies'][pn] else None,
                'mean_probe_rate': round(statistics.mean([r['policies'][pn].get('mean_probe_rate', 0.0) for r in rows]), 4) if 'mean_probe_rate' in rows[0]['policies'][pn] else None,
                'total_cert_end': sum(r['policies'][pn]['resources']['n_certified'] for r in rows),
            }
        # Clean causal decomposition for S2
        act_n = pol_agg['Active_SKD_Inquiry']['per_root_eval_nll']
        pas_n = pol_agg['Passive_Exogenous']['per_root_eval_nll']
        rnd_n = pol_agg['Random_BudgetMatched']['per_root_eval_nll']
        yok_skd = pol_agg['Yoked_ActiveData_to_PassiveSKD']['per_root_eval_nll']
        yok_mono = pol_agg['Yoked_ActiveData_to_Monolithic']['per_root_eval_nll']
        pas_mono = pol_agg['Passive_Monolithic']['per_root_eval_nll']
        summary['stage_s2'][fam] = {
            'policies': pol_agg,
            'comparisons': {
                'Active_SKD_vs_Passive_SKD': _paired_stats(pas_n, act_n),
                'Active_SKD_vs_Random_SKD': _paired_stats(rnd_n, act_n),
                'Yoked_ActiveData_Mono_vs_Passive_Mono': _paired_stats(pas_mono, yok_mono),
                'Active_SKD_vs_Yoked_ActiveData_Mono': _paired_stats(yok_mono, act_n),
                'Yoked_ActiveData_SKD_vs_Passive_SKD': _paired_stats(pas_n, yok_skd),
            },
        }

    atomic_write_json(out_path, summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-id', default='skd001_dev1')
    parser.add_argument('--workers', type=int, default=max(1, min(8, (os.cpu_count() or 4) // 2)))
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--roots', default='71001,71002,71003,71004')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    roots = [int(x.strip()) for x in args.roots.split(',') if x.strip()]
    if args.smoke:
        roots = roots[:1]

    out_dir = ROOT_DIR / 'cpu_dev_results' / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    prov = compute_provenance_bundle(SRC_DIR, ROOT_DIR / 'SKD_001_DEV_CONTRACT.json', args.run_id, args.device)
    s1_specs, s2_specs = build_dev_specs(out_dir, prov, roots, device=args.device)
    if args.smoke:
        s1_specs = [s for s in s1_specs if s['family'] == 'E2_compositional_reemerge' and s['arm'] in ('Monolithic_MaxMatched', 'SKD_Unified')]
        s2_specs = [s for s in s2_specs if s['family'] == 'E7_action_disambig']

    total_jobs = len(s1_specs) + len(s2_specs)
    print(f'[RKG/SKD-001] Starting {args.run_id}: {len(s1_specs)} S1 jobs + {len(s2_specs)} S2 bundles = {total_jobs} total on {args.device} (workers={args.workers})')
    print(f'  Provenance combined SHA-256: {prov["combined_provenance_sha256"][:16]}...')
    t_start = time.perf_counter()

    s1_results: List[Dict[str, Any]] = []
    s2_results: List[Dict[str, Any]] = []
    if args.workers > 1 and args.device == 'cpu':
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs1 = {ex.submit(run_s1_job, sp): sp for sp in s1_specs}
            futs2 = {ex.submit(run_s2_root_bundle, sp): sp for sp in s2_specs}
            done_n = 0
            for fut in concurrent.futures.as_completed(list(futs1.keys()) + list(futs2.keys())):
                r = fut.result()
                done_n += 1
                if fut in futs1:
                    s1_results.append(r)
                    print(f'  [{done_n}/{total_jobs}] S1 {r["family"]} | {r["arm"]} | r{r["root"]} -> end={r["eval_end"]["eval_nll"]:.4f} ({r["wall_seconds"]:.1f}s)', flush=True)
                else:
                    s2_results.append(r)
                    act_e = r['policies']['Active_SKD_Inquiry']['eval_end']['eval_nll']
                    pas_e = r['policies']['Passive_Exogenous']['eval_end']['eval_nll']
                    print(f'  [{done_n}/{total_jobs}] S2 {r["family"]} | r{r["root"]} -> Active={act_e:.4f} vs Passive={pas_e:.4f} ({r["wall_seconds"]:.1f}s)', flush=True)
    else:
        done_n = 0
        for sp in s1_specs:
            r = run_s1_job(sp)
            s1_results.append(r)
            done_n += 1
            print(f'  [{done_n}/{total_jobs}] S1 {r["family"]} | {r["arm"]} | r{r["root"]} -> end={r["eval_end"]["eval_nll"]:.4f} ({r["wall_seconds"]:.1f}s)', flush=True)
        for sp in s2_specs:
            r = run_s2_root_bundle(sp)
            s2_results.append(r)
            done_n += 1
            act_e = r['policies']['Active_SKD_Inquiry']['eval_end']['eval_nll']
            pas_e = r['policies']['Passive_Exogenous']['eval_end']['eval_nll']
            print(f'  [{done_n}/{total_jobs}] S2 {r["family"]} | r{r["root"]} -> Active={act_e:.4f} vs Passive={pas_e:.4f} ({r["wall_seconds"]:.1f}s)', flush=True)

    summary_path = out_dir / f'summary_{args.run_id}.json'
    summary = aggregate_dev_summary(s1_results, s2_results, prov, summary_path)
    zip_path = export_verified_zip(out_dir, out_dir / f'PM_OMEGA_V24_{args.run_id.upper()}', is_complete=True, expected_job_count=total_jobs, completed_job_count=len(s1_results) + len(s2_results))
    print(f'[DONE] {args.run_id} completed in {time.perf_counter() - t_start:.1f}s -> {summary_path} | ZIP={zip_path.name}')


if __name__ == '__main__':
    main()
