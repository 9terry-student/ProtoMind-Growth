"""OMEGA v2.6-KRC Staged CPU Scientific DEV Runner (KRC_001_V26_DEV_CONTRACT, CPU-Only).

Executes:
- F2 + F3 (Functional Composition DAG, 6-Way Direct Child-Creation Causal Test, Difficulty-Matched K1 Chain
  at b0 -> b12 -> b24 -> b36, Unseen Compositional Probe, Balanced Spectrum E1/E3/V3/E5, 7 Comparative Arms)
- F4 (Closed-Loop Endogenous Inquiry on K2_closed_loop_inquiry_revision, E7_action_disambig, E5_null_noise
  across ALL 10 Phase D4 policies & Yoked Experience-Swap controls!)
- Complete 10-Axis Pareto Resource Accounting & Fail-Closed SHA-256 Provenance!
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

from envs_v26_krc import (
    LOCKED_CONFIRM_ROOTS,
    LOCKED_CONFIRM_WORLDS,
    collect_batch_episodes,
    trajectory_sha256,
)
from infra_v26 import atomic_write_json, compute_provenance_bundle, load_verified_cached_result
from krc_interventions_v26 import run_child_creation_causal_test, run_krc_probe_intervention
from omega_v26_krc_core import (
    ENGINE_ID,
    OmegaV26KRCModel,
    collect_policy_episodes_v26,
    make_arm_config,
)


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


def run_f23_job(spec: Dict[str, Any]) -> Dict[str, Any]:
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    torch.set_num_threads(1)

    fam, arm, root, n_blocks = spec['family'], spec['arm'], int(spec['root']), int(spec['n_blocks'])
    out_path = pathlib.Path(spec['out_file'])
    prov = spec['provenance']
    assert root not in LOCKED_CONFIRM_ROOTS and fam not in LOCKED_CONFIRM_WORLDS

    cached = load_verified_cached_result(out_path, prov, allow_reuse=spec.get('allow_verified_reuse', False))
    if cached is not None:
        return cached

    t0 = time.perf_counter()
    cfg = make_arm_config(arm)
    model = OmegaV26KRCModel(cfg, root_seed=root)
    steps, n_tr, n_val = 32, 4, 3

    # Independent fixed eval batches
    if fam == 'K1_recursive_chain_matched':
        ev_sets = [
            collect_batch_episodes(fam, root, 501, 0, n_episodes=4, steps=steps, eval_context='stage1_m1_m2', action_override_mode='eval_m1'),
            collect_batch_episodes(fam, root, 502, 0, n_episodes=4, steps=steps, eval_context='stage1_m1_m2', action_override_mode='eval_m2'),
            collect_batch_episodes(fam, root, 503, 0, n_episodes=4, steps=steps, eval_context='stage2_m3_c12', action_override_mode='eval_m3'),
            collect_batch_episodes(fam, root, 504, 0, n_episodes=4, steps=steps, eval_context='stage3_m4_c23', action_override_mode='eval_m4'),
        ]
    elif fam == 'E3_counterexample_local':
        ev_m1_post = collect_batch_episodes(fam, root, 512, 0, n_episodes=4, steps=steps, eval_context='eval_m1_post', action_override_mode='eval_m1')
        ev_m2_ref = collect_batch_episodes(fam, root, 513, 0, n_episodes=4, steps=steps, eval_context='eval_m2', action_override_mode='eval_m2')
    else:
        ev_std = collect_batch_episodes(fam, root, 501, 0, n_episodes=4, steps=steps)

    matched_stage_probes: Dict[str, Any] = {}
    pmodes = ('Normal', 'Knowledge_Blocked', 'ConstNorm_Sham', 'Restored_Knowledge') if cfg.enable_revisions else ('Normal',)

    # A4 FIX: Evaluate IDENTICAL-DIFFICULTY target probe at b=0 (cold-start!) for K1_recursive_chain_matched!
    if fam == 'K1_recursive_chain_matched':
        matched_stage_probes['b00'] = run_krc_probe_intervention(
            model, 'K1_target_matched_C1234', root, n_probe_blocks=8,
            probe_stream=801, eval_stream=851, n_train_eps=4, n_eval_eps=4, steps=steps, modes=pmodes,
        )

    eval_curve = []
    e3_pre_m2, e3_post_m2 = None, None
    e3_dem_blk, e3_branch_blk = None, None

    for b in range(n_blocks):
        tb = collect_batch_episodes(fam, root, 101, b, n_episodes=n_tr, steps=steps)
        vb = collect_batch_episodes(fam, root, 151, b, n_episodes=n_val, steps=steps)
        pre_dem = model.event_counts.get('DEMOTE_SUPERSEDED', 0)
        pre_br = sum(1 for e in model.event_log if e.get('reason') == 'COUNTEREXAMPLE_REVISION')
        model.train_lifetime_block(tb['obs'], tb['act'], vb['obs'], vb['act'])
        post_dem = model.event_counts.get('DEMOTE_SUPERSEDED', 0)
        post_br = sum(1 for e in model.event_log if e.get('reason') == 'COUNTEREXAMPLE_REVISION')

        if fam == 'E3_counterexample_local':
            if b == 17:
                e3_pre_m2 = model.evaluate_batch(ev_m2_ref['obs'], ev_m2_ref['act'])['eval_nll']
            if b >= 18:
                if post_dem > pre_dem and e3_dem_blk is None:
                    e3_dem_blk = (b - 18) + 1
                if post_br > pre_br and e3_branch_blk is None:
                    e3_branch_blk = (b - 18) + 1

        cur_j = b + 1
        # A4 FIX: Evaluate EXACT SAME target probe `K1_target_matched_C1234` at b=12, b=24, b=36!
        if fam == 'K1_recursive_chain_matched' and cur_j in (12, 24, 36):
            matched_stage_probes[f'b{cur_j:02d}'] = run_krc_probe_intervention(
                model, 'K1_target_matched_C1234', root, n_probe_blocks=8,
                probe_stream=801, eval_stream=851, n_train_eps=4, n_eval_eps=4, steps=steps, modes=pmodes,
            )

        if (cur_j % 12 == 0) or (cur_j == n_blocks):
            is_end = (cur_j == n_blocks)
            if fam == 'K1_recursive_chain_matched':
                rs = [model.evaluate_batch(ev['obs'], ev['act'], compute_knockouts=is_end) for ev in ev_sets]
                eval_curve.append({
                    'block': cur_j,
                    'eval_nll': round(float(statistics.mean([r['eval_nll'] for r in rs])), 6),
                    'backbone_only_nll': round(float(statistics.mean([r['backbone_only_nll'] for r in rs])), 6) if is_end else None,
                    'joint_ko_nats': round(float(statistics.mean([r['joint_knockout_nats'] for r in rs])), 6) if is_end else None,
                })
            elif fam == 'E3_counterexample_local':
                r1 = model.evaluate_batch(ev_m1_post['obs'], ev_m1_post['act'], compute_knockouts=is_end)
                r2 = model.evaluate_batch(ev_m2_ref['obs'], ev_m2_ref['act'])
                if is_end:
                    e3_post_m2 = r2['eval_nll']
                eval_curve.append({'block': cur_j, 'eval_nll': round(0.5 * (r1['eval_nll'] + r2['eval_nll']), 6), 'm1_post_nll': r1['eval_nll'], 'm2_nll': r2['eval_nll']})
            else:
                eval_curve.append({'block': cur_j, **model.evaluate_batch(ev_std['obs'], ev_std['act'], compute_knockouts=is_end)})

    # Unseen compositional probe & Direct 6-way Child-Creation Causal Test (Phase B4 / F2!)
    unseen_probe = None
    child_creation_test = None
    if fam == 'K1_recursive_chain_matched':
        unseen_probe = run_krc_probe_intervention(
            model, 'K1_probe_unseen_C13_C24', root, n_probe_blocks=8,
            probe_stream=811, eval_stream=861, n_train_eps=4, n_eval_eps=4, steps=steps,
            modes=pmodes, action_override_mode='eval_c13_c24',
        )
        if arm in ('KRC_Unified', 'KRC_NoComposition', 'RKI_v25_Baseline'):
            child_creation_test = run_child_creation_causal_test(
                model, 'K1_target_matched_C1234', 'K1_probe_unseen_C13_C24', root,
                n_child_blocks=8, steps=steps,
            )
    elif fam == 'E1_dense_monolithic':
        unseen_probe = run_krc_probe_intervention(
            model, 'E1_dense_probe', root, n_probe_blocks=8,
            probe_stream=801, eval_stream=851, n_train_eps=4, n_eval_eps=4, steps=steps, modes=pmodes,
        )

    res = {
        'stage': 'F23_FuncComp_MatchedChain',
        'engine_id': ENGINE_ID, 'provenance': prov,
        'family': fam, 'arm': arm, 'root': root, 'n_blocks': n_blocks,
        'wall_seconds': round(time.perf_counter() - t0, 2),
        'resources': model.get_resource_accounting(),
        'event_counts': model.event_counts,
        'dag_archive_summary': [
            {'key': list(k), 'depth': r.dag_depth, 'parents': [list(p) for p in r.parent_revs], 'novelty': round(r.novelty_score, 4), 'reason': r.branch_reason}
            for k, r in sorted(model.certified_archive.items())
        ],
        'eval_curve': eval_curve,
        'eval_end': eval_curve[-1],
        'matched_stage_probes': matched_stage_probes,
        'unseen_probe': unseen_probe,
        'child_creation_causal_test': child_creation_test,
        'extra_diag': {
            'e3_dem_blk': e3_dem_blk, 'e3_branch_blk': e3_branch_blk,
            'e3_m2_degradation_nats': round(e3_post_m2 - e3_pre_m2, 6) if (e3_pre_m2 is not None and e3_post_m2 is not None) else None,
        },
    }
    atomic_write_json(out_path, res)
    return res


def run_f4_bundle(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Stage F4: Full 10-Policy Closed-Loop Endogenous Inquiry & Yoked Swap Suite."""
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    torch.set_num_threads(1)

    fam, root, n_blocks = spec['family'], int(spec['root']), int(spec['n_blocks'])
    out_path = pathlib.Path(spec['out_file'])
    prov = spec['provenance']
    assert root not in LOCKED_CONFIRM_ROOTS and fam not in LOCKED_CONFIRM_WORLDS

    cached = load_verified_cached_result(out_path, prov, allow_reuse=spec.get('allow_verified_reuse', False))
    if cached is not None:
        return cached

    t0 = time.perf_counter()
    steps, n_tr, n_val = 32, 4, 3
    eval_mode = 'eval_full_disambig' if fam in ('E7_action_disambig', 'K2_closed_loop_inquiry_revision') else 'passive'
    eval_ctx = 'post_flip' if fam == 'K2_closed_loop_inquiry_revision' else None
    ev_test = collect_batch_episodes(fam, root, 601, 0, n_episodes=8, steps=steps, eval_context=eval_ctx, action_override_mode=eval_mode)
    val_batches = [
        collect_batch_episodes(fam, root, 151, b, n_episodes=n_val, steps=steps, action_override_mode='random_budget')
        for b in range(n_blocks)
    ]

    run_defs = [
        ('KRC_Endogenous_Inquiry', 'KRC_Unified', 'KRC_Endogenous_Inquiry'),
        ('RKI_Schedule_Active', 'KRC_Unified', 'RKI_Schedule_Active'),
        ('KRC_NoGoal_Ablation', 'KRC_Unified', 'KRC_NoGoal_Ablation'),
        ('KRC_NoCompetingHead_Ablation', 'KRC_Unified', 'KRC_NoCompetingHead_Ablation'),
        ('SKD_Active_UncertOnly', 'RKI_v25_Baseline', 'SKD_Active_UncertOnly'),
        ('Active_Monolithic', 'Monolithic_ActiveMatched', 'Active_Monolithic'),
        ('Passive', 'KRC_Unified', 'Passive'),
        ('Random_BudgetMatched', 'KRC_Unified', 'Random_BudgetMatched'),
    ]

    pol_res: Dict[str, Any] = {}
    recorded_krc_train: List[Dict[str, Any]] = []

    for label, arm_name, pol_name in run_defs:
        m = OmegaV26KRCModel(make_arm_config(arm_name), root_seed=root)
        decoy_r, probe_r = [], []
        curve = []
        for b in range(n_blocks):
            is_act = pol_name not in ('Passive', 'Random_BudgetMatched')
            eff_pol = 'Random_BudgetMatched' if (is_act and b < 2) else pol_name
            tb = collect_policy_episodes_v26(m, fam, root, 101, b, n_episodes=n_tr, steps=steps, policy=eff_pol)
            if label == 'KRC_Endogenous_Inquiry':
                recorded_krc_train.append(tb)
            if b >= 2:
                decoy_r.append(tb['decoy_rate'])
                probe_r.append(tb['probe_rate'])
            m.train_lifetime_block(tb['obs'], tb['act'], val_batches[b]['obs'], val_batches[b]['act'])
            if ((b + 1) % 8 == 0) or (b + 1 == n_blocks):
                curve.append({'block': b + 1, **m.evaluate_batch(ev_test['obs'], ev_test['act'])})
        pol_res[label] = {
            'arm': arm_name, 'policy': pol_name,
            'mean_decoy_rate': round(float(np.mean(decoy_r)) if decoy_r else 0.0, 4),
            'mean_probe_rate': round(float(np.mean(probe_r)) if probe_r else 0.0, 4),
            'inquiry_goal_counts': m.inquiry_goal_counts,
            'elp_ema_end': {k: round(v, 4) for k, v in m.elp_ema.items()},
            'eval_end': curve[-1], 'eval_curve': curve,
            'resources': m.get_resource_accounting(),
            'event_counts': m.event_counts,
        }

    full_yoked_sha = trajectory_sha256(recorded_krc_train + val_batches)
    for y_label, arm_name in [
        ('Yoked_KRC_to_Monolithic', 'Monolithic_ActiveMatched'),
        ('Yoked_KRC_to_NoComp', 'KRC_NoComposition'),
    ]:
        m = OmegaV26KRCModel(make_arm_config(arm_name), root_seed=root)
        curve = []
        for b in range(n_blocks):
            m.train_lifetime_block(recorded_krc_train[b]['obs'], recorded_krc_train[b]['act'], val_batches[b]['obs'], val_batches[b]['act'])
            if ((b + 1) % 8 == 0) or (b + 1 == n_blocks):
                curve.append({'block': b + 1, **m.evaluate_batch(ev_test['obs'], ev_test['act'])})
        pol_res[y_label] = {
            'arm': arm_name, 'policy': y_label, 'full_yoked_sha256': full_yoked_sha,
            'eval_end': curve[-1], 'eval_curve': curve, 'resources': m.get_resource_accounting(),
        }

    res = {
        'stage': 'F4_ClosedLoop_Endogenous_Inquiry',
        'engine_id': ENGINE_ID, 'provenance': prov,
        'family': fam, 'root': root, 'n_blocks': n_blocks,
        'wall_seconds': round(time.perf_counter() - t0, 2),
        'full_yoked_sha256': full_yoked_sha,
        'policies': pol_res,
    }
    atomic_write_json(out_path, res)
    return res


def build_specs(out_dir: pathlib.Path, prov: Dict[str, Any], roots: List[int]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    jdir = out_dir / 'jobs'
    jdir.mkdir(parents=True, exist_ok=True)
    f23_specs: List[Dict[str, Any]] = []

    arms_k1 = ['Monolithic_SameWidth', 'Monolithic_ActiveMatched', 'Monolithic_MaxMatched', 'RKI_v25_Baseline', 'KRC_Unified', 'KRC_NoComposition', 'KRC_Internalize']
    arms_e1 = ['Monolithic_SameWidth', 'Monolithic_ActiveMatched', 'Monolithic_MaxMatched', 'KRC_Unified', 'KRC_Internalize']
    arms_3 = ['Monolithic_ActiveMatched', 'RKI_v25_Baseline', 'KRC_Unified']

    for fam, nb, arms in [
        ('K1_recursive_chain_matched', 36, arms_k1),
        ('E1_dense_monolithic', 32, arms_e1),
        ('E3_counterexample_local', 36, arms_3),
        ('V3_chaotic_unlearnable', 28, arms_3),
        ('E5_null_noise', 24, ['RKI_v25_Baseline', 'KRC_Unified']),
    ]:
        for arm in arms:
            for rt in roots:
                f23_specs.append({
                    'family': fam, 'arm': arm, 'root': rt, 'n_blocks': nb,
                    'provenance': prov, 'out_file': str(jdir / f'F23__{fam}__{arm}__r{rt}.json'),
                })

    f4_specs = [
        {'family': fam, 'root': rt, 'n_blocks': nb, 'provenance': prov, 'out_file': str(jdir / f'F4__{fam}__r{rt}.json')}
        for fam, nb in [('K2_closed_loop_inquiry_revision', 32), ('E7_action_disambig', 28), ('E5_null_noise', 20)]
        for rt in roots
    ]
    return f23_specs, f4_specs


def aggregate_summary(f23: List[Dict[str, Any]], f4: List[Dict[str, Any]], prov: Dict[str, Any], out_path: pathlib.Path) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        'engine_id': ENGINE_ID, 'provenance': prov,
        'n_f23_jobs': len(f23), 'n_f4_bundles': len(f4),
        'stage_f23': {}, 'f2_child_creation_causal': {}, 'head_to_head': {}, 'stage_f4': {},
    }
    by_fa: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in f23:
        by_fa.setdefault((r['family'], r['arm']), []).append(r)

    for (fam, arm), rows in sorted(by_fa.items()):
        rows.sort(key=lambda x: int(x['root']))
        fd = summary['stage_f23'].setdefault(fam, {})
        novs = [r['resources']['mean_child_non_copy_novelty'] for r in rows if r['resources']['mean_child_non_copy_novelty'] is not None]
        entry: Dict[str, Any] = {
            'n_roots': len(rows),
            'mean_end_nll': round(statistics.mean([r['eval_end']['eval_nll'] for r in rows]), 6),
            'mean_active_params': round(statistics.mean([r['resources']['active_params'] for r in rows]), 1),
            'max_params': rows[0]['resources']['max_params'],
            'mean_mem_kb': round(statistics.mean([r['resources']['memory_bytes_est'] for r in rows]) / 1024.0, 2),
            'mean_train_gflops': round(statistics.mean([r['resources']['train_flops_est'] for r in rows]) / 1e9, 4),
            'mean_parent_call_gflops': round(statistics.mean([r['resources']['parent_call_flops_est'] for r in rows]) / 1e9, 4),
            'mean_eval_gflops': round(statistics.mean([r['resources']['eval_flops_est'] for r in rows]) / 1e9, 4),
            'total_cert_archive': sum(r['resources']['n_certified_archive_total'] for r in rows),
            'total_func_comp_children': sum(r['resources']['n_func_comp_children_cert'] for r in rows),
            'total_depth2_recursive': sum(r['resources']['n_depth2_recursive_cert'] for r in rows),
            'mean_child_novelty': round(statistics.mean(novs), 4) if novs else None,
            'max_witness_drift': max(r['resources']['max_certified_witness_drift'] for r in rows),
            'mean_wall_sec': round(statistics.mean([r['wall_seconds'] for r in rows]), 2),
        }
        if fam == 'K1_recursive_chain_matched':
            entry['mean_backbone_only_nll'] = round(statistics.mean([r['eval_end']['backbone_only_nll'] for r in rows]), 6)
            entry['mean_joint_ko_nats'] = round(statistics.mean([r['eval_end']['joint_ko_nats'] for r in rows]), 6)
            # Identical-difficulty recursive curve b00 -> b12 -> b24 -> b36!
            msp = {}
            for sk in ('b00', 'b12', 'b24', 'b36'):
                ps = [r['matched_stage_probes'][sk] for r in rows]
                n_aucs = [p['modes']['Normal']['AUC_learn'] for p in ps]
                n_taus = [p['modes']['Normal']['N_tau_blocks'] for p in ps]
                se: Dict[str, Any] = {'normal_auc': round(statistics.mean(n_aucs), 6), 'per_root_auc': n_aucs, 'mean_N_tau': round(statistics.mean(n_taus), 2)}
                if 'Knowledge_Blocked' in ps[0]['modes']:
                    b_aucs = [p['modes']['Knowledge_Blocked']['AUC_learn'] for p in ps]
                    s_aucs = [p['modes']['ConstNorm_Sham']['AUC_learn'] for p in ps]
                    se['vs_blocked'] = _paired(b_aucs, n_aucs)
                    se['vs_constnorm_sham'] = _paired(s_aucs, n_aucs)
                    se['mean_restored_h2'] = round(statistics.mean([p['delta_restored_h2'] for p in ps]), 6)
                msp[sk] = se
            entry['matched_stage_probes'] = msp
            entry['recursive_gain_b36_vs_b00'] = _paired(msp['b00']['per_root_auc'], msp['b36']['per_root_auc'])
            entry['recursive_gain_b36_vs_b12'] = _paired(msp['b12']['per_root_auc'], msp['b36']['per_root_auc'])

        if rows[0].get('unseen_probe'):
            up = [r['unseen_probe'] for r in rows]
            n_u = [p['modes']['Normal']['AUC_learn'] for p in up]
            ue: Dict[str, Any] = {'normal_auc': round(statistics.mean(n_u), 6), 'per_root_auc': n_u}
            if 'Knowledge_Blocked' in up[0]['modes']:
                ue['vs_blocked'] = _paired([p['modes']['Knowledge_Blocked']['AUC_learn'] for p in up], n_u)
                ue['vs_constnorm_sham'] = _paired([p['modes']['ConstNorm_Sham']['AUC_learn'] for p in up], n_u)
            entry['unseen_probe'] = ue

        if fam == 'E3_counterexample_local':
            degs = [r['extra_diag']['e3_m2_degradation_nats'] for r in rows if r['extra_diag']['e3_m2_degradation_nats'] is not None]
            entry['mean_m2_degradation_nats'] = round(statistics.mean(degs), 6) if degs else None
            entry['dem_blks'] = [r['extra_diag']['e3_dem_blk'] for r in rows]
            entry['branch_blks'] = [r['extra_diag']['e3_branch_blk'] for r in rows]

        # F2 6-Way Direct Child-Creation Causal Test!
        if rows[0].get('child_creation_causal_test'):
            cc = [r['child_creation_causal_test'] for r in rows]
            real_a = [c['modes']['Real_Parents']['AUC_learn'] for c in cc]
            blk_a = [c['modes']['Parents_Blocked_During_Learning']['AUC_learn'] for c in cc]
            irr_a = [c['modes']['Irrelevant_Parents']['AUC_learn'] for c in cc]
            shm_a = [c['modes']['ConstNorm_Sham_Parents']['AUC_learn'] for c in cc]
            cor_a = [c['modes']['Corrupted_Parents']['AUC_learn'] for c in cc]
            summary['f2_child_creation_causal'][arm] = {
                'mean_selected_parents': round(statistics.mean([c['n_selected_real_parents'] for c in cc]), 2),
                'real_parents_auc': round(statistics.mean(real_a), 6),
                'real_parents_novelty': round(statistics.mean([c['modes']['Real_Parents']['non_copy_novelty'] for c in cc]), 4),
                'real_parents_N_tau': round(statistics.mean([c['modes']['Real_Parents']['N_tau_blocks'] for c in cc]), 2),
                'blocked_N_tau': round(statistics.mean([c['modes']['Parents_Blocked_During_Learning']['N_tau_blocks'] for c in cc]), 2),
                'vs_blocked_during_learning': _paired(blk_a, real_a),
                'vs_irrelevant_parents': _paired(irr_a, real_a),
                'vs_constnorm_sham_parents': _paired(shm_a, real_a),
                'vs_corrupted_parents': _paired(cor_a, real_a),
                'real_ood_nll': round(statistics.mean([c['modes']['Real_Parents']['ood_unseen_comp_nll'] for c in cc]), 6),
                'blocked_ood_nll': round(statistics.mean([c['modes']['Parents_Blocked_During_Learning']['ood_unseen_comp_nll'] for c in cc]), 6),
                'post_creation_ablation_drop_nats': round(statistics.mean([c['modes']['Post_Creation_Parent_Ablation']['post_creation_drop_nats'] for c in cc]), 6),
            }
        fd[arm] = entry

    # Head-to-head on K1 (b36 matched target & unseen C13_C24) and E1
    if 'K1_recursive_chain_matched' in summary['stage_f23'] and 'KRC_Unified' in summary['stage_f23']['K1_recursive_chain_matched']:
        kd = summary['stage_f23']['K1_recursive_chain_matched']
        krc_b36 = kd['KRC_Unified']['matched_stage_probes']['b36']['per_root_auc']
        krc_uns = kd['KRC_Unified']['unseen_probe']['per_root_auc']
        h2_k1 = {}
        for opp, od in kd.items():
            if opp == 'KRC_Unified':
                continue
            h2_k1[f'KRC_vs_{opp}_b36_matched'] = _paired(od['matched_stage_probes']['b36']['per_root_auc'], krc_b36)
            h2_k1[f'KRC_vs_{opp}_unseen_C13_C24'] = _paired(od['unseen_probe']['per_root_auc'], krc_uns)
        summary['head_to_head']['K1_recursive_chain_matched'] = h2_k1

    if 'E1_dense_monolithic' in summary['stage_f23'] and 'KRC_Unified' in summary['stage_f23']['E1_dense_monolithic']:
        ed = summary['stage_f23']['E1_dense_monolithic']
        krc_e1 = ed['KRC_Unified']['unseen_probe']['per_root_auc']
        summary['head_to_head']['E1_dense_monolithic'] = {
            f'KRC_vs_{opp}_probe': _paired(od['unseen_probe']['per_root_auc'], krc_e1)
            for opp, od in ed.items() if opp != 'KRC_Unified'
        }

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
            pagg[pn] = {
                'mean_eval_nll': round(statistics.mean(nlls), 6),
                'per_root_eval_nll': nlls,
                'mean_eval_r2': round(statistics.mean(r2s), 6),
                'mean_decoy_rate': round(statistics.mean([r['policies'][pn].get('mean_decoy_rate', 0.0) for r in rows]), 4) if 'mean_decoy_rate' in rows[0]['policies'][pn] else None,
                'mean_probe_rate': round(statistics.mean([r['policies'][pn].get('mean_probe_rate', 0.0) for r in rows]), 4) if 'mean_probe_rate' in rows[0]['policies'][pn] else None,
                'mean_cand_eval_gflops': round(statistics.mean([r['policies'][pn]['resources']['cand_eval_flops_est'] / 1e9 for r in rows]), 4),
                'mean_train_gflops': round(statistics.mean([r['policies'][pn]['resources']['train_flops_est'] / 1e9 for r in rows]), 4),
                'total_cert_archive': sum(r['policies'][pn]['resources']['n_certified_archive_total'] for r in rows),
                'total_ce_branches': sum(r['policies'][pn].get('event_counts', {}).get('DEMOTE_SUPERSEDED', 0) for r in rows),
            }
        ka = pagg['KRC_Endogenous_Inquiry']['per_root_eval_nll']
        summary['stage_f4'][fam] = {
            'policies': pagg,
            'comparisons': {
                f'KRC_Endogenous_vs_{opp}': _paired(pagg[opp]['per_root_eval_nll'], ka)
                for opp in pnames if opp != 'KRC_Endogenous_Inquiry'
            },
        }
    atomic_write_json(out_path, summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-id', default='krc001_dev1')
    parser.add_argument('--workers', type=int, default=max(1, min(8, (os.cpu_count() or 4) // 2)))
    parser.add_argument('--roots', default='91001,91002,91003,91004')
    args = parser.parse_args()

    roots = [int(x.strip()) for x in args.roots.split(',') if x.strip()]
    out_dir = ROOT_DIR / 'cpu_dev_results' / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    prov = compute_provenance_bundle(SRC_DIR, ROOT_DIR / 'KRC_001_DEV_CONTRACT.json', args.run_id)
    s_f23, s_f4 = build_specs(out_dir, prov, roots)
    total = len(s_f23) + len(s_f4)
    print(f'[KRC-001] Starting {args.run_id}: {len(s_f23)} F23 jobs + {len(s_f4)} F4 bundles = {total} total on CPU (workers={args.workers})')
    print(f'  Provenance combined SHA-256: {prov["combined_provenance_sha256"][:16]}...')
    t0 = time.perf_counter()

    r_f23, r_f4 = [], []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        f1 = {ex.submit(run_f23_job, sp): sp for sp in s_f23}
        f2 = {ex.submit(run_f4_bundle, sp): sp for sp in s_f4}
        done = 0
        for fut in concurrent.futures.as_completed(list(f1.keys()) + list(f2.keys())):
            r = fut.result()
            done += 1
            if fut in f1:
                r_f23.append(r)
                print(f'  [{done}/{total}] F23 {r["family"]} | {r["arm"]} | r{r["root"]} -> end={r["eval_end"]["eval_nll"]:.4f} cert={r["resources"]["n_certified_archive_total"]} d1+={r["resources"]["n_func_comp_children_cert"]} ({r["wall_seconds"]:.1f}s)', flush=True)
            else:
                r_f4.append(r)
                ka = r['policies']['KRC_Endogenous_Inquiry']['eval_end']['eval_nll']
                pa = r['policies']['Passive']['eval_end']['eval_nll']
                print(f'  [{done}/{total}] F4 {r["family"]} | r{r["root"]} -> KRC_Endo={ka:.4f} vs Passive={pa:.4f} ({r["wall_seconds"]:.1f}s)', flush=True)

    sp_out = out_dir / f'summary_{args.run_id}.json'
    aggregate_summary(r_f23, r_f4, prov, sp_out)
    print(f'[DONE] {args.run_id} finished in {time.perf_counter() - t0:.1f}s -> {sp_out}')


if __name__ == '__main__':
    main()
