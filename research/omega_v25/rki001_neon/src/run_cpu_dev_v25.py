"""OMEGA v2.5-RKI Staged CPU/GPU DEV Runner (RKI_001_V25_DEV_CONTRACT).

Executes:
- Stage F2/F3/F5 (Immutable Revisions, Zero-Influence Selective Reuse, K1->K2->K3 Chain, Passive Actions):
  * V1_dense_entangled_long (+ V1_dense_probe) — Monolithic-favorable
  * V2_k1_k2_k3_chain_long (+ stage probes @ b12 C12, b24 C123, b48 C123) — 6-mech long-horizon chain + M2 counterexample + M1 re-emergence
  * E2_compositional_reemerge (+ E2_comp_probe_A) — v2.4 regression
  * E3_counterexample_local — immutable revision branching under local M1 counterexample
  * V3_chaotic_unlearnable — both-can-fail stress world
  * E5_null_noise — pure unlearnable noise control
- Stage F4 (Autonomous Inquiry Goals + Full Phase D4 Controls + Full Train+Val Yoked Provenance):
  * E7_action_disambig & E5_null_noise across 8 policies:
    Passive, Random_BudgetMatched, SKD_Active_UncertOnly, RKI_Active_InquiryGoal,
    RKI_Active_NoGoal_Ablation, Active_Monolithic, Yoked_RKI_Data_to_Monolithic, Yoked_RKI_Data_to_NoMed.
"""
from __future__ import annotations

import argparse
import concurrent.futures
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

from envs_v25_rki import (
    LOCKED_CONFIRM_ROOTS,
    LOCKED_CONFIRM_WORLDS,
    collect_batch_episodes,
    trajectory_sha256,
)
from infra_v25 import (
    atomic_write_json,
    compute_provenance_bundle,
    export_verified_zip,
    load_verified_cached_result,
)
from omega_v25_rki_core import (
    ENGINE_ID,
    OmegaV25RKIModel,
    collect_policy_episodes_v25,
    make_arm_config,
)
from rki_interventions_v25 import run_rki_causal_probe

DEV_ROOTS = [81001, 81002, 81003, 81004]


def _paired(ctrl: List[float], tgt: List[float]) -> Dict[str, Any]:
    diffs = [c - t for c, t in zip(ctrl, tgt)]
    md = float(statistics.mean(diffs))
    sd = float(statistics.stdev(diffs)) if len(diffs) >= 2 else 0.0
    dz = md / sd if sd > 1e-12 else (float('inf') if abs(md) > 1e-12 else 0.0)
    wins = sum(1 for d in diffs if d > 0.0)
    return {
        'mean_delta_nats': round(md, 6),
        'std_delta_nats': round(sd, 6),
        'paired_cohens_dz': round(dz, 4) if math.isfinite(dz) else None,
        'wins': f'{wins}/{len(diffs)}',
        'per_root_delta_nats': [round(d, 6) for d in diffs],
    }


def run_f235_job(spec: Dict[str, Any]) -> Dict[str, Any]:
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

    assert root not in LOCKED_CONFIRM_ROOTS, f'FORBIDDEN confirm root: {root}'
    assert fam not in LOCKED_CONFIRM_WORLDS, f'FORBIDDEN confirm world: {fam}'

    cached = load_verified_cached_result(out_path, prov, allow_reuse=spec.get('allow_verified_reuse', False))
    if cached is not None:
        return cached

    t0 = time.perf_counter()
    cfg = make_arm_config(arm)
    model = OmegaV25RKIModel(cfg, root_seed=root).to(device)
    steps, n_tr, n_val = 32, 4, 3

    # Independent fixed eval sets
    if fam in ('E2_compositional_reemerge', 'V2_k1_k2_k3_chain_long'):
        ctx_m1 = 'stage1_m1_m2'
        ev_m1 = collect_batch_episodes(fam, root, 501, 0, n_episodes=4, steps=steps, eval_context=ctx_m1, action_override_mode='eval_m1', device=device)
        ev_m2 = collect_batch_episodes(fam, root, 502, 0, n_episodes=4, steps=steps, eval_context=ctx_m1, action_override_mode='eval_m2', device=device)
        ev_m3 = collect_batch_episodes(fam, root, 503, 0, n_episodes=4, steps=steps, eval_context='stage2_m3_only' if fam == 'E2_compositional_reemerge' else 'stage2_m3_m4_c12', action_override_mode='eval_m3', device=device)
    elif fam == 'E3_counterexample_local':
        ev_m1_post = collect_batch_episodes(fam, root, 512, 0, n_episodes=4, steps=steps, eval_context='eval_m1_post', action_override_mode='eval_m1', device=device)
        ev_m2_ref = collect_batch_episodes(fam, root, 513, 0, n_episodes=4, steps=steps, eval_context='eval_m2', action_override_mode='eval_m2', device=device)
    else:
        ev_std = collect_batch_episodes(fam, root, 501, 0, n_episodes=4, steps=steps, device=device)

    eval_curve = []
    stage_probes: Dict[str, Any] = {}
    stage_probe_map: Dict[int, str] = {int(k): v for k, v in (spec.get('stage_probe_map') or {}).items()}
    e3_dem_rel_blk: Optional[int] = None
    e3_branch_rel_blk: Optional[int] = None
    e3_pre_m2: Optional[float] = None
    e3_post_m2: Optional[float] = None

    for b in range(n_blocks):
        tb = collect_batch_episodes(fam, root, 101, b, n_episodes=n_tr, steps=steps, device=device)
        vb = collect_batch_episodes(fam, root, 151, b, n_episodes=n_val, steps=steps, device=device)
        pre_dem = model.event_counts.get('DEMOTE_SUPERSEDED', 0)
        pre_br = sum(1 for e in model.event_log if e.get('reason') == 'COUNTEREXAMPLE_REVISION')
        model.train_lifetime_block(tb['obs'], tb['act'], vb['obs'], vb['act'])
        post_dem = model.event_counts.get('DEMOTE_SUPERSEDED', 0)
        post_br = sum(1 for e in model.event_log if e.get('reason') == 'COUNTEREXAMPLE_REVISION')

        if fam == 'E3_counterexample_local':
            if b == 17:
                e3_pre_m2 = model.evaluate_batch(ev_m2_ref['obs'], ev_m2_ref['act'])['eval_nll']
            if b >= 18:
                if post_dem > pre_dem and e3_dem_rel_blk is None:
                    e3_dem_rel_blk = (b - 18) + 1
                if post_br > pre_br and e3_branch_rel_blk is None:
                    e3_branch_rel_blk = (b - 18) + 1

        cur_j = b + 1
        if cur_j in stage_probe_map:
            pfam = stage_probe_map[cur_j]
            pmodes = ('Normal', 'Knowledge_Blocked', 'ConstNorm_Sham', 'Restored_Knowledge') if cfg.enable_revisions else ('Normal',)
            stage_probes[f'after_b{cur_j}_{pfam}'] = run_rki_causal_probe(
                model, pfam, root, n_probe_blocks=int(spec.get('probe_blocks', 8)),
                probe_stream=801, eval_stream=851, n_train_eps=4, n_eval_eps=4, steps=steps,
                modes=pmodes, device=device,
            )

        if (cur_j % 12 == 0) or (cur_j == n_blocks):
            is_end = (cur_j == n_blocks)
            if fam in ('E2_compositional_reemerge', 'V2_k1_k2_k3_chain_long'):
                r1 = model.evaluate_batch(ev_m1['obs'], ev_m1['act'], compute_knockouts=is_end)
                r2 = model.evaluate_batch(ev_m2['obs'], ev_m2['act'])
                r3 = model.evaluate_batch(ev_m3['obs'], ev_m3['act'])
                eval_curve.append({
                    'block': cur_j,
                    'eval_nll': round((r1['eval_nll'] + r2['eval_nll'] + r3['eval_nll']) / 3.0, 6),
                    'm1_nll': r1['eval_nll'], 'm2_nll': r2['eval_nll'], 'm3_nll': r3['eval_nll'],
                    'm1_joint_ko_nats': r1.get('joint_knockout_nats', 0.0),
                })
            elif fam == 'E3_counterexample_local':
                r1p = model.evaluate_batch(ev_m1_post['obs'], ev_m1_post['act'], compute_knockouts=is_end)
                r2 = model.evaluate_batch(ev_m2_ref['obs'], ev_m2_ref['act'])
                if is_end:
                    e3_post_m2 = r2['eval_nll']
                eval_curve.append({'block': cur_j, 'eval_nll': round(0.5 * (r1p['eval_nll'] + r2['eval_nll']), 6), 'm1_post_nll': r1p['eval_nll'], 'm2_nll': r2['eval_nll']})
            else:
                eval_curve.append({'block': cur_j, **model.evaluate_batch(ev_std['obs'], ev_std['act'], compute_knockouts=is_end)})

    probe_end = None
    if spec.get('probe_family'):
        pmodes = ('Normal', 'Knowledge_Blocked', 'ConstNorm_Sham', 'Restored_Knowledge') if cfg.enable_revisions else ('Normal',)
        probe_end = run_rki_causal_probe(
            model, spec['probe_family'], root, n_probe_blocks=int(spec.get('probe_blocks', 8)),
            probe_stream=801, eval_stream=851, n_train_eps=4, n_eval_eps=4, steps=steps,
            modes=pmodes, device=device,
        )

    res = {
        'stage': 'F235_Architecture_Revision_Chain',
        'engine_id': ENGINE_ID,
        'provenance': prov,
        'family': fam, 'arm': arm, 'root': root, 'n_blocks': n_blocks,
        'wall_seconds': round(time.perf_counter() - t0, 2),
        'resources': model.get_resource_accounting(),
        'event_counts': model.event_counts,
        'revisions_summary': [
            {
                'slot': i, 'status': r.status, 'concept_id': r.concept_id, 'rev_num': r.rev_num,
                'parents': r.parent_revs, 'reason': r.branch_reason, 'born_block': r.born_block,
                'preserved_inactive_blocks': r.preserved_inactive_blocks,
                'witness_drift': round(r.measure_witness_drift(torch.device(device)), 10),
            }
            for i, r in enumerate(model.revisions) if r.status != 'EMPTY'
        ],
        'eval_curve': eval_curve,
        'eval_end': eval_curve[-1],
        'stage_probes': stage_probes,
        'probe_interventions': probe_end,
        'extra_diag': {
            'e3_dem_rel_blk': e3_dem_rel_blk,
            'e3_branch_rel_blk': e3_branch_rel_blk,
            'e3_m2_degradation_nats': round(e3_post_m2 - e3_pre_m2, 6) if (e3_pre_m2 is not None and e3_post_m2 is not None) else None,
            'n_compositional_children': sum(1 for r in model.revisions if r.status != 'EMPTY' and r.branch_reason == 'COMPOSITIONAL_CHILD'),
            'n_counterexample_branches': sum(1 for r in model.revisions if r.status != 'EMPTY' and r.branch_reason == 'COUNTEREXAMPLE_REVISION'),
            'total_preserved_inactive_blocks': sum(r.preserved_inactive_blocks for r in model.revisions if r.status != 'EMPTY'),
        },
    }
    atomic_write_json(out_path, res)
    return res


def run_f4_bundle(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Stage F4: Full 8-policy Phase D4 active inquiry & yoked experience-swap bundle for one (family, root)."""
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

    assert root not in LOCKED_CONFIRM_ROOTS and fam not in LOCKED_CONFIRM_WORLDS
    cached = load_verified_cached_result(out_path, prov, allow_reuse=spec.get('allow_verified_reuse', False))
    if cached is not None:
        return cached

    t0 = time.perf_counter()
    steps, n_tr, n_val = 32, 4, 3
    eval_mode = 'eval_full_disambig' if fam == 'E7_action_disambig' else 'passive'
    ev_test = collect_batch_episodes(fam, root, 601, 0, n_episodes=8, steps=steps, action_override_mode=eval_mode, device=device)

    # Fixed unbiased internal validation batches (fixing v2.4 A3 #7!)
    val_batches = [
        collect_batch_episodes(fam, root, 151, b, n_episodes=n_val, steps=steps, action_override_mode='random_budget', device=device)
        for b in range(n_blocks)
    ]

    policy_results: Dict[str, Any] = {}
    recorded_rki_train: List[Dict[str, Any]] = []

    run_defs = [
        ('RKI_Active_InquiryGoal', 'RKI_Unified', 'RKI_Active_InquiryGoal'),
        ('RKI_Active_NoGoal_Ablation', 'RKI_Unified', 'RKI_Active_NoGoal_Ablation'),
        ('SKD_Active_UncertOnly', 'SKD_v24_Baseline', 'SKD_Active_UncertOnly'),
        ('Active_Monolithic', 'Monolithic_MaxMatched_StdReplay', 'Active_Monolithic'),
        ('Passive', 'RKI_Unified', 'Passive'),
        ('Random_BudgetMatched', 'RKI_Unified', 'Random_BudgetMatched'),
    ]

    for label, arm_name, pol_name in run_defs:
        m = OmegaV25RKIModel(make_arm_config(arm_name), root_seed=root).to(device)
        decoy_r, probe_r = [], []
        curve = []
        for b in range(n_blocks):
            is_act = pol_name not in ('Passive', 'Random_BudgetMatched')
            eff_pol = 'Random_BudgetMatched' if (is_act and b < 2) else pol_name
            tb = collect_policy_episodes_v25(m, fam, root, 101, b, n_episodes=n_tr, steps=steps, policy=eff_pol, device=device)
            if label == 'RKI_Active_InquiryGoal':
                recorded_rki_train.append(tb)
            if b >= 2:
                decoy_r.append(tb['decoy_rate'])
                probe_r.append(tb['probe_rate'])
            m.train_lifetime_block(tb['obs'], tb['act'], val_batches[b]['obs'], val_batches[b]['act'])
            if ((b + 1) % 7 == 0) or (b + 1 == n_blocks):
                curve.append({'block': b + 1, **m.evaluate_batch(ev_test['obs'], ev_test['act'])})
        policy_results[label] = {
            'arm': arm_name, 'policy': pol_name,
            'mean_decoy_rate': round(float(np.mean(decoy_r)) if decoy_r else 0.0, 4),
            'mean_probe_rate': round(float(np.mean(probe_r)) if probe_r else 0.0, 4),
            'inquiry_goal_counts': m.inquiry_goal_counts,
            'eval_end': curve[-1], 'eval_curve': curve,
            'resources': m.get_resource_accounting(),
        }

    # Full train + val trajectory SHA-256 (fixing v2.4 A3 #8!)
    full_yoked_sha = trajectory_sha256(recorded_rki_train + val_batches)

    # Yoked experience-swap controls (feeding exact RKI_Active_InquiryGoal train + val data passively!)
    for y_label, arm_name in [
        ('Yoked_RKI_Data_to_Monolithic', 'Monolithic_MaxMatched_StdReplay'),
        ('Yoked_RKI_Data_to_NoMed', 'RKI_NoMediation'),
    ]:
        m = OmegaV25RKIModel(make_arm_config(arm_name), root_seed=root).to(device)
        curve = []
        for b in range(n_blocks):
            m.train_lifetime_block(recorded_rki_train[b]['obs'], recorded_rki_train[b]['act'], val_batches[b]['obs'], val_batches[b]['act'])
            if ((b + 1) % 7 == 0) or (b + 1 == n_blocks):
                curve.append({'block': b + 1, **m.evaluate_batch(ev_test['obs'], ev_test['act'])})
        policy_results[y_label] = {
            'arm': arm_name, 'policy': y_label,
            'full_train_val_yoked_sha256': full_yoked_sha,
            'eval_end': curve[-1], 'eval_curve': curve,
            'resources': m.get_resource_accounting(),
        }

    res = {
        'stage': 'F4_Active_Inquiry_And_Goals',
        'engine_id': ENGINE_ID,
        'provenance': prov,
        'family': fam, 'root': root, 'n_blocks': n_blocks,
        'wall_seconds': round(time.perf_counter() - t0, 2),
        'full_train_val_yoked_sha256': full_yoked_sha,
        'policies': policy_results,
    }
    atomic_write_json(out_path, res)
    return res


def build_dev_specs(out_dir: pathlib.Path, prov: Dict[str, Any], roots: List[int], device: str = 'cpu') -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    jobs_dir = out_dir / 'jobs'
    jobs_dir.mkdir(parents=True, exist_ok=True)
    f235_specs: List[Dict[str, Any]] = []

    arms_v2 = ['Monolithic_MaxMatched_StdReplay', 'Monolithic_MaxMatched_LargeReplay', 'Monolithic_ActiveMatched', 'SKD_v24_Baseline', 'RKI_Unified', 'RKI_NoMediation']
    arms_e2 = ['Monolithic_MaxMatched_StdReplay', 'Monolithic_ActiveMatched', 'SKD_v24_Baseline', 'RKI_Unified', 'RKI_NoMediation']
    arms_v1 = ['Monolithic_MaxMatched_StdReplay', 'Monolithic_ActiveMatched', 'RKI_Unified', 'RKI_NoMediation']
    arms_3 = ['Monolithic_MaxMatched_StdReplay', 'SKD_v24_Baseline', 'RKI_Unified']

    envs_cfg = [
        ('V1_dense_entangled_long', 36, 'V1_dense_probe', 8, {}, arms_v1),
        ('V2_k1_k2_k3_chain_long', 48, None, 8, {'12': 'V2_probe_C12', '24': 'V2_probe_C123', '48': 'V2_probe_C123'}, arms_v2),
        ('E2_compositional_reemerge', 48, 'E2_comp_probe_A', 8, {}, arms_e2),
        ('E3_counterexample_local', 36, None, 0, {}, arms_3),
        ('V3_chaotic_unlearnable', 32, None, 0, {}, arms_3),
        ('E5_null_noise', 24, None, 0, {}, ['SKD_v24_Baseline', 'RKI_Unified']),
    ]
    for fam, nb, pfam, pblk, sp_map, arms in envs_cfg:
        for arm in arms:
            for rt in roots:
                f235_specs.append({
                    'family': fam, 'arm': arm, 'root': rt, 'n_blocks': nb,
                    'probe_family': pfam, 'probe_blocks': pblk, 'stage_probe_map': sp_map,
                    'device': device, 'provenance': prov,
                    'out_file': str(jobs_dir / f'F235__{fam}__{arm}__r{rt}.json'),
                })

    f4_specs: List[Dict[str, Any]] = []
    for fam, nb in [('E7_action_disambig', 28), ('E5_null_noise', 20)]:
        for rt in roots:
            f4_specs.append({
                'family': fam, 'root': rt, 'n_blocks': nb,
                'device': device, 'provenance': prov,
                'out_file': str(jobs_dir / f'F4__{fam}__r{rt}.json'),
            })
    return f235_specs, f4_specs


def aggregate_summary(f235: List[Dict[str, Any]], f4: List[Dict[str, Any]], prov: Dict[str, Any], out_path: pathlib.Path) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        'engine_id': ENGINE_ID, 'provenance': prov,
        'n_f235_jobs': len(f235), 'n_f4_bundles': len(f4),
        'stage_f235': {}, 'head_to_head': {}, 'stage_f4': {},
    }
    by_fa: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in f235:
        by_fa.setdefault((r['family'], r['arm']), []).append(r)

    for (fam, arm), rows in sorted(by_fa.items()):
        rows.sort(key=lambda x: int(x['root']))
        fd = summary['stage_f235'].setdefault(fam, {})
        entry: Dict[str, Any] = {
            'n_roots': len(rows),
            'mean_end_nll': round(statistics.mean([r['eval_end']['eval_nll'] for r in rows]), 6),
            'per_root_end_nll': [r['eval_end']['eval_nll'] for r in rows],
            'mean_active_params': round(statistics.mean([r['resources']['active_params'] for r in rows]), 1),
            'max_params': rows[0]['resources']['max_params'],
            'mean_train_gflops': round(statistics.mean([r['resources']['train_flops_est'] for r in rows]) / 1e9, 4),
            'mean_eval_gflops': round(statistics.mean([r['resources']['eval_flops_est'] for r in rows]) / 1e9, 4),
            'total_active_revs': sum(r['resources']['n_active_revisions'] for r in rows),
            'total_certified': sum(r['resources']['n_certified'] for r in rows),
            'total_superseded': sum(r['resources']['n_superseded_dormant'] for r in rows),
            'max_witness_drift': max(r['resources']['max_certified_witness_drift'] for r in rows),
            'total_preserved_inactive_blocks': sum(r['extra_diag']['total_preserved_inactive_blocks'] for r in rows),
            'total_compositional_children': sum(r['extra_diag']['n_compositional_children'] for r in rows),
            'total_counterexample_branches': sum(r['extra_diag']['n_counterexample_branches'] for r in rows),
            'mean_wall_sec': round(statistics.mean([r['wall_seconds'] for r in rows]), 2),
        }
        if fam in ('E2_compositional_reemerge', 'V2_k1_k2_k3_chain_long'):
            entry['mean_m1_reemerge_nll'] = round(statistics.mean([r['eval_end']['m1_nll'] for r in rows]), 6)
            entry['mean_m1_joint_ko_nats'] = round(statistics.mean([r['eval_end'].get('m1_joint_ko_nats', 0.0) for r in rows]), 6)
        if fam == 'E3_counterexample_local':
            entry['mean_m1_post_nll'] = round(statistics.mean([r['eval_end']['m1_post_nll'] for r in rows]), 6)
            entry['mean_m2_nll'] = round(statistics.mean([r['eval_end']['m2_nll'] for r in rows]), 6)
            degs = [r['extra_diag']['e3_m2_degradation_nats'] for r in rows if r['extra_diag']['e3_m2_degradation_nats'] is not None]
            entry['mean_m2_degradation_nats'] = round(statistics.mean(degs), 6) if degs else None
            dems = [r['extra_diag']['e3_dem_rel_blk'] for r in rows]
            brs = [r['extra_diag']['e3_branch_rel_blk'] for r in rows]
            entry['demoted_within_4blk'] = f"{sum(1 for x in dems if x is not None and x <= 4)}/{len(dems)}"
            entry['branched_within_4blk'] = f"{sum(1 for x in brs if x is not None and x <= 4)}/{len(brs)}"
            entry['dem_rel_blks'] = dems
            entry['branch_rel_blks'] = brs

        def _agg_probe(p_list: List[Dict[str, Any]]) -> Dict[str, Any]:
            n_auc = [p['modes']['Normal']['AUC_learn'] for p in p_list]
            n_tau = [p['modes']['Normal']['N_tau_blocks'] for p in p_list]
            n_cen = sum(1 for p in p_list if p['modes']['Normal']['N_tau_censored'])
            out_p: Dict[str, Any] = {
                'normal_mean_auc': round(statistics.mean(n_auc), 6),
                'normal_per_root_auc': n_auc,
                'normal_mean_N_tau': round(statistics.mean(n_tau), 2),
                'normal_censored_count': f'{n_cen}/{len(p_list)}',
            }
            if 'Knowledge_Blocked' in p_list[0]['modes']:
                b_auc = [p['modes']['Knowledge_Blocked']['AUC_learn'] for p in p_list]
                s_auc = [p['modes']['ConstNorm_Sham']['AUC_learn'] for p in p_list]
                n_off = [p['modes']['Normal']['AUC_med_off_eval'] for p in p_list]
                b_off = [p['modes']['Knowledge_Blocked']['AUC_med_off_eval'] for p in p_list]
                out_p['blocked_mean_auc'] = round(statistics.mean(b_auc), 6)
                out_p['sham_mean_auc'] = round(statistics.mean(s_auc), 6)
                out_p['vs_blocked'] = _paired(b_auc, n_auc)
                out_p['vs_constnorm_sham'] = _paired(s_auc, n_auc)
                out_p['backbone_transfer_med_off_eval'] = _paired(b_off, n_off)
                out_p['max_b0_diff_blk'] = max(p['b0_diff_normal_vs_blocked'] for p in p_list)
                out_p['max_b0_diff_shm'] = max(p['b0_diff_normal_vs_sham'] for p in p_list)
                out_p['mean_restored_h2_gain'] = round(statistics.mean([p['delta_nats_blocked_minus_restored_half2'] for p in p_list]), 6)
            return out_p

        if rows[0].get('probe_interventions'):
            entry['probe_end'] = _agg_probe([r['probe_interventions'] for r in rows])
        if rows[0].get('stage_probes'):
            entry['stage_probes'] = {
                spk: _agg_probe([r['stage_probes'][spk] for r in rows])
                for spk in sorted(rows[0]['stage_probes'].keys())
            }
        fd[arm] = entry

    # Head-to-head paired comparisons on V1, E2, V2
    for fam, pk in [('V1_dense_entangled_long', 'probe_end'), ('E2_compositional_reemerge', 'probe_end'), ('V2_k1_k2_k3_chain_long', 'after_b48_V2_probe_C123')]:
        if fam in summary['stage_f235'] and 'RKI_Unified' in summary['stage_f235'][fam]:
            rki_d = summary['stage_f235'][fam]['RKI_Unified']
            rki_aucs = rki_d['probe_end']['normal_per_root_auc'] if pk == 'probe_end' else rki_d['stage_probes'][pk]['normal_per_root_auc']
            h2 = {}
            for opp, od in summary['stage_f235'][fam].items():
                if opp == 'RKI_Unified':
                    continue
                opp_aucs = od['probe_end']['normal_per_root_auc'] if pk == 'probe_end' else od['stage_probes'][pk]['normal_per_root_auc']
                h2[f'RKI_Unified_vs_{opp}'] = _paired(opp_aucs, rki_aucs)
            summary['head_to_head'][fam] = h2

    # Stage F4 aggregation
    by_f4: Dict[str, List[Dict[str, Any]]] = {}
    for r in f4:
        by_f4.setdefault(r['family'], []).append(r)
    for fam, rows in sorted(by_f4.items()):
        rows.sort(key=lambda x: int(x['root']))
        pnames = list(rows[0]['policies'].keys())
        pagg = {}
        for pn in pnames:
            nlls = [r['policies'][pn]['eval_end']['eval_nll'] for r in rows]
            r2s = [r['policies'][pn]['eval_end']['eval_r2'] for r in rows]
            c_gf = [r['policies'][pn]['resources']['cand_eval_flops_est'] / 1e9 for r in rows]
            t_gf = [r['policies'][pn]['resources']['train_flops_est'] / 1e9 for r in rows]
            pagg[pn] = {
                'mean_eval_nll': round(statistics.mean(nlls), 6),
                'per_root_eval_nll': nlls,
                'mean_eval_r2': round(statistics.mean(r2s), 6),
                'mean_decoy_rate': round(statistics.mean([r['policies'][pn].get('mean_decoy_rate', 0.0) for r in rows]), 4) if 'mean_decoy_rate' in rows[0]['policies'][pn] else None,
                'mean_probe_rate': round(statistics.mean([r['policies'][pn].get('mean_probe_rate', 0.0) for r in rows]), 4) if 'mean_probe_rate' in rows[0]['policies'][pn] else None,
                'mean_cand_eval_gflops': round(statistics.mean(c_gf), 4),
                'mean_train_gflops': round(statistics.mean(t_gf), 4),
                'total_cert_end': sum(r['policies'][pn]['resources']['n_certified'] for r in rows),
            }
        rki_a = pagg['RKI_Active_InquiryGoal']['per_root_eval_nll']
        summary['stage_f4'][fam] = {
            'policies': pagg,
            'comparisons': {
                'RKI_Active_vs_Passive': _paired(pagg['Passive']['per_root_eval_nll'], rki_a),
                'RKI_Active_vs_Random': _paired(pagg['Random_BudgetMatched']['per_root_eval_nll'], rki_a),
                'RKI_Active_vs_SKD_Active': _paired(pagg['SKD_Active_UncertOnly']['per_root_eval_nll'], rki_a),
                'RKI_Active_vs_NoGoal_Ablation': _paired(pagg['RKI_Active_NoGoal_Ablation']['per_root_eval_nll'], rki_a),
                'RKI_Active_vs_Active_Monolithic': _paired(pagg['Active_Monolithic']['per_root_eval_nll'], rki_a),
                'RKI_Active_vs_Yoked_Monolithic': _paired(pagg['Yoked_RKI_Data_to_Monolithic']['per_root_eval_nll'], rki_a),
                'RKI_Active_vs_Yoked_NoMed': _paired(pagg['Yoked_RKI_Data_to_NoMed']['per_root_eval_nll'], rki_a),
            },
        }
    atomic_write_json(out_path, summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-id', default='rki001_dev1')
    parser.add_argument('--workers', type=int, default=max(1, min(8, (os.cpu_count() or 4) // 2)))
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--roots', default='81001,81002,81003,81004')
    args = parser.parse_args()

    roots = [int(x.strip()) for x in args.roots.split(',') if x.strip()]
    out_dir = ROOT_DIR / 'cpu_dev_results' / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    prov = compute_provenance_bundle(SRC_DIR, ROOT_DIR / 'RKI_001_DEV_CONTRACT.json', args.run_id, args.device)
    s_f235, s_f4 = build_dev_specs(out_dir, prov, roots, device=args.device)
    total = len(s_f235) + len(s_f4)
    print(f'[RKI-001] Starting {args.run_id}: {len(s_f235)} F235 jobs + {len(s_f4)} F4 bundles = {total} total on {args.device} (workers={args.workers})')
    print(f'  Provenance combined SHA-256: {prov["combined_provenance_sha256"][:16]}...')
    t0 = time.perf_counter()

    r_f235, r_f4 = [], []
    if args.workers > 1 and args.device == 'cpu':
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            f1 = {ex.submit(run_f235_job, sp): sp for sp in s_f235}
            f2 = {ex.submit(run_f4_bundle, sp): sp for sp in s_f4}
            done = 0
            for fut in concurrent.futures.as_completed(list(f1.keys()) + list(f2.keys())):
                r = fut.result()
                done += 1
                if fut in f1:
                    r_f235.append(r)
                    print(f'  [{done}/{total}] F235 {r["family"]} | {r["arm"]} | r{r["root"]} -> end={r["eval_end"]["eval_nll"]:.4f} cert={r["resources"]["n_certified"]} ({r["wall_seconds"]:.1f}s)', flush=True)
                else:
                    r_f4.append(r)
                    ra = r['policies']['RKI_Active_InquiryGoal']['eval_end']['eval_nll']
                    rp = r['policies']['Passive']['eval_end']['eval_nll']
                    print(f'  [{done}/{total}] F4 {r["family"]} | r{r["root"]} -> RKI_Active={ra:.4f} vs Passive={rp:.4f} ({r["wall_seconds"]:.1f}s)', flush=True)
    else:
        for sp in s_f235:
            r_f235.append(run_f235_job(sp))
        for sp in s_f4:
            r_f4.append(run_f4_bundle(sp))

    sp_out = out_dir / f'summary_{args.run_id}.json'
    aggregate_summary(r_f235, r_f4, prov, sp_out)
    zp = export_verified_zip(out_dir, out_dir / f'PM_OMEGA_V25_{args.run_id.upper()}', is_complete=True, expected_job_count=total, completed_job_count=len(r_f235) + len(r_f4))
    print(f'[DONE] {args.run_id} finished in {time.perf_counter() - t0:.1f}s -> {sp_out} | ZIP={zp.name}')


if __name__ == '__main__':
    main()
