"""Independent audit of Neon Run 1 raw results (81 local JSONs) and Phase A causal defects.
Does NOT modify any existing file in omega_v23_rkg_neon/ or ChatGPT handover archive.
"""
from __future__ import annotations
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import torch
torch.set_num_threads(1)

ORIG_ROOT = Path(r"g:\내 드라이브\ProtoMind-Archive\omega_v23_rkg_neon")
ORIG_JOBS = ORIG_ROOT / "cpu_dev_results" / "run1_preregistered" / "jobs"
OUT_PATH = Path(r"g:\내 드라이브\ProtoMind-Archive\omega_v23_rkg_followup_neon\forensic\independent_handover_audit.json")

sys.path.insert(0, str(ORIG_ROOT / "src"))
import omega_v23_core as core


def audit_run1_raw() -> dict:
    files = sorted(ORIG_JOBS.glob("*.json"))
    docs = [json.loads(p.read_text(encoding='utf-8')) for p in files]
    by_grp = defaultdict(list)
    for d in docs:
        by_grp[(d['exp_group'], d['family'], d['arm'])].append(d)

    exp2_table = {}
    for arm in ('C0_Equal_Budget_Monolithic', 'C2_Replay_Only', 'B2_A2_EBRD_Only', 'B3_A3_RKOA_Only', 'B4_V23_NoKML', 'C3_V23_CKP_EBRD'):
        dlist = sorted(by_grp[('Exp2_rkg_3stage', 'rkg_3stage_curriculum', arm)], key=lambda x: x['root'])
        md_norm = [x['rkg_interventions']['modes']['C3_Normal']['AUC_learn'] for x in dlist]
        rec = {
            'n': len(dlist),
            'normal_auc_mean': round(sum(md_norm) / len(md_norm), 6),
            'normal_aucs_by_root': {x['root']: x['rkg_interventions']['modes']['C3_Normal']['AUC_learn'] for x in dlist},
            'spawns': sum(x['total_spawns'] for x in dlist),
            'promotions': sum(x['event_counts'].get('PROMOTE_LIVE', 0) for x in dlist),
            'live_end': sum(x['eval_end']['n_live'] for x in dlist),
            'end_eval_loss_mean': round(sum(x['eval_end']['eval_loss'] for x in dlist) / len(dlist), 6),
            'stage3_b40_e3': round(sum(c['e3_eval_loss'] for x in dlist for c in x['stage3_entry_curve'] if c['stage3_rel_block'] == 0) / len(dlist), 6),
            'stage3_b64_e3': round(sum(c['e3_eval_loss'] for x in dlist for c in x['stage3_entry_curve'] if c['stage3_rel_block'] == 24) / len(dlist), 6),
            'wall_s_mean': round(sum(x['wall_seconds'] for x in dlist) / len(dlist), 2),
        }
        if 'C4_Acq_Blocked' in dlist[0]['rkg_interventions']['modes']:
            for m in ('C4_Acq_Blocked', 'C5_Capacity_Matched_Sham', 'C6_Corrupted_Knowledge', 'C7_Restored_Knowledge'):
                vs = [x['rkg_interventions']['modes'][m]['AUC_learn'] for x in dlist]
                rec[f'{m}_auc_mean'] = round(sum(vs) / len(vs), 6)
            rec['C6_demoted_blocks'] = [x['rkg_interventions']['modes']['C6_Corrupted_Knowledge']['corrupted_demoted_at_block'] for x in dlist]
            rec['normal_beats_blocked'] = sum(1 for x in dlist if x['rkg_interventions']['modes']['C3_Normal']['AUC_learn'] < x['rkg_interventions']['modes']['C4_Acq_Blocked']['AUC_learn'])
            rec['normal_beats_sham'] = sum(1 for x in dlist if x['rkg_interventions']['modes']['C3_Normal']['AUC_learn'] < x['rkg_interventions']['modes']['C5_Capacity_Matched_Sham']['AUC_learn'])
            rec['joint_ko_by_root'] = {x['root']: x['eval_end'].get('all_live_knockout_nll_delta', 0.0) for x in dlist}
            rec['meta_plast_by_root'] = {x['root']: x['meta_plast'] for x in dlist}
            rec['active_slots_by_root'] = {x['root']: x['active_slots'] for x in dlist}
        exp2_table[arm] = rec

    # Deep diagnostic: WHY did C3 get 0 LIVE promotions and WHY did C2 beat C3 on probe?
    c3_docs = sorted(by_grp[('Exp2_rkg_3stage', 'rkg_3stage_curriculum', 'C3_V23_CKP_EBRD')], key=lambda x: x['root'])
    c2_docs = sorted(by_grp[('Exp2_rkg_3stage', 'rkg_3stage_curriculum', 'C2_Replay_Only')], key=lambda x: x['root'])
    b3_docs = sorted(by_grp[('Exp2_rkg_3stage', 'rkg_3stage_curriculum', 'B3_A3_RKOA_Only')], key=lambda x: x['root'])
    c3_vs_c2_probe_curves = {}
    for c3, c2, b3 in zip(c3_docs, c2_docs, b3_docs):
        r = c3['root']
        c3_vs_c2_probe_curves[r] = {
            'C2_b0_to_b8': c2['rkg_interventions']['modes']['C3_Normal']['nll_curve_b0_to_bN'],
            'C3_b0_to_b8': c3['rkg_interventions']['modes']['C3_Normal']['nll_curve_b0_to_bN'],
            'B3_b0_to_b8': b3['rkg_interventions']['modes']['C3_Normal']['nll_curve_b0_to_bN'],
            'C3_end_slots': c3['active_slots'],
            'C3_events': c3['event_counts'],
            'B3_events': b3['event_counts'],
            'C3_b64_e3_loss': [c['e3_eval_loss'] for c in c3['stage3_entry_curve']],
            'C2_b64_e3_loss': [c['e3_eval_loss'] for c in c2['stage3_entry_curve']],
            'B3_b64_e3_loss': [c['e3_eval_loss'] for c in b3['stage3_entry_curve']],
        }

    # Exp3 negative controls
    exp3_table = {}
    for fam in ('null', 'nuisance_coupled', 'episode_random'):
        exp3_table[fam] = {}
        for arm in ('C3_V23_CKP_EBRD', 'B3_A3_RKOA_Only'):
            dlist = sorted(by_grp[('Exp3_negative_controls', fam, arm)], key=lambda x: x['root'])
            exp3_table[fam][arm] = {
                'n': len(dlist),
                'spawns': sum(x['total_spawns'] for x in dlist),
                'promotions': sum(x['event_counts'].get('PROMOTE_LIVE', 0) for x in dlist),
                'demotions': sum(x['event_counts'].get('DEMOTE_TO_DORMANT', 0) for x in dlist),
                'live_end': sum(x['eval_end']['n_live'] for x in dlist),
                'nuisance_dom_slots': sum(x['extra_diag'].get('nuisance_support_probe', {}).get('n_nuisance_dominated', 0) for x in dlist),
                'nuisance_ratios': [x['extra_diag'].get('nuisance_support_probe', {}).get('nuisance_sensitivity_ratios', []) for x in dlist],
            }

    # Exp1 E3 root 51002
    exp1_51002 = {}
    for (_, fam, arm), dlist in sorted(by_grp.items()):
        if fam == 'coupled_e3':
            r51002 = next((x for x in dlist if x['root'] == 51002), None)
            if r51002:
                b48 = next((c['eval_loss'] for c in r51002['eval_curve'] if c['block'] == 48), None)
                b64 = r51002['eval_end']['eval_loss']
                exp1_51002[arm] = {'b48': b48, 'b64': b64, 'delta': round(b64 - b48, 6), 'live': r51002['eval_end']['n_live']}

    return {
        'local_run1_count': len(docs),
        'exp2_table': exp2_table,
        'c3_vs_c2_probe_curves': c3_vs_c2_probe_curves,
        'exp3_table': exp3_table,
        'exp1_51002': exp1_51002,
    }


def audit_phase_a_mechanisms() -> dict:
    # A1: Reproduce parentless Blocked side-effect in _module_separated_momentum_step
    bst = core.batched_state_init_v23(['coupled_e3'], [51001], arm_names=['C3_V23_CKP_EBRD'])
    for _ in range(4):
        core.omega_block_batched_v23(bst, disable_lifecycle=True)
    sl0, _ = core.spawn_hold_single_v23(bst, 0, force_spawn=True)
    assert sl0 is not None and len(sl0.callable_parents) == 0
    bst['meta_plast'][0].alpha_self = 1.5  # Realistic post-learning value!

    grads = {k: torch.full_like(v, 0.1) for k, v in bst['theta'].items()}
    th_n, _ = core._module_separated_momentum_step(bst['theta'], bst['v_theta'], grads, bst['slots'], bst['meta_plast'], bst['cfgs'], acq_modes=['normal'])
    th_b, _ = core._module_separated_momentum_step(bst['theta'], bst['v_theta'], grads, bst['slots'], bst['meta_plast'], bst['cfgs'], acq_modes=['blocked'])
    th_s, _ = core._module_separated_momentum_step(bst['theta'], bst['v_theta'], grads, bst['slots'], bst['meta_plast'], bst['cfgs'], acq_modes=['sham'])
    a1_diff_nb = max(float((th_n[k] - th_b[k]).abs().max()) for k in th_n)
    a1_diff_ns = max(float((th_n[k] - th_s[k]).abs().max()) for k in th_n)

    # A2: Test whether s_aug leaks LIVE parent phi_live & dsum_live into HOLD phi_k even when acq_mode=='blocked'!
    core.promote_hold_single_v23(bst, 0, sl0, (), promo_source='FORCED_MECHANICAL')
    sl1, _ = core.spawn_hold_single_v23(bst, 0, force_spawn=True)
    assert sl1 is not None and sl0.slot_id in sl1.callable_parents
    s_base = torch.randn((8, core.D_AUG))
    s_pert = s_base.clone()
    # Perturb ONLY parent 0's phi_live slice (indices 33..37) and dsum_live (index 57) in s_aug!
    s_pert[:, 33:37] += 1.0
    s_pert[:, 57] += 1.0
    a_t = torch.zeros((8, 1))
    phi_p_z = torch.zeros((8, core.N_SLOTS_MAX, core.D_PHI))
    live_by_id = {sl0.slot_id: sl0}
    with torch.no_grad():
        phi_b1, dz_b1, _ = core.run_operator_single_v23(bst['theta'], 0, sl1, s_base, a_t, phi_p_z, live_by_id, bst['cfgs'][0], acq_mode='blocked')
        phi_b2, dz_b2, _ = core.run_operator_single_v23(bst['theta'], 0, sl1, s_pert, a_t, phi_p_z, live_by_id, bst['cfgs'][0], acq_mode='blocked')
    a2_saug_leak_phi = float((phi_b1 - phi_b2).abs().max())
    a2_saug_leak_dz = float((dz_b1 - dz_b2).abs().max())

    # A3: Test whether fixed orthogonal rotation + roll Sham preserves linear/quadratic predictability (information leak!)
    gen = torch.Generator().manual_seed(77)
    N = 96
    phi_true = torch.randn((N, core.N_SLOTS_MAX, core.D_PHI), generator=gen)
    phi_true[:, 2:, :] = 0.0  # 2 active LIVE parents
    a_syn = torch.empty((N, 1)).uniform_(-1, 1, generator=gen)
    # Linear + quadratic target of true parent coordinates
    p0 = phi_true[:, 0, :]
    Y = torch.stack([
        0.9 * p0[:, 0] - 0.7 * p0[:, 1] + 0.5 * p0[:, 2],
        0.8 * (p0[:, 0] ** 2) + 0.6 * p0[:, 0] * a_syn[:, 0],
        -0.5 * p0[:, 3] + 0.4 * p0[:, 1] * p0[:, 2],
    ], dim=-1)
    # Split train/test (64/32)
    def _ridge_test_r2(X_tr, Y_tr, X_te, Y_te, lam=0.5):
        W = torch.linalg.solve(X_tr.T @ X_tr + lam * torch.eye(X_tr.shape[1]), X_tr.T @ Y_tr)
        Yh = X_te @ W
        return float(1.0 - (Y_te - Yh).square().sum() / (Y_te - Y_te.mean(0, keepdim=True)).square().sum())

    D_norm = core._build_dict_features(phi_true.unsqueeze(0), a_syn.unsqueeze(0)).squeeze(0)
    phi_sham_old = core._apply_sham_transform(phi_true.unsqueeze(0), 12345).squeeze(0)
    D_sham_old = core._build_dict_features(phi_sham_old.unsqueeze(0), a_syn.unsqueeze(0)).squeeze(0)
    # Compare with time-permuted / independent matched-norm Gaussian sham (true information destruction!)
    perm = torch.randperm(N, generator=torch.Generator().manual_seed(999))
    phi_sham_perm = phi_true[perm].clone()
    D_sham_perm = core._build_dict_features(phi_sham_perm.unsqueeze(0), a_syn.unsqueeze(0)).squeeze(0)

    r2_norm = _ridge_test_r2(D_norm[:64], Y[:64], D_norm[64:], Y[64:])
    r2_old_sham = _ridge_test_r2(D_sham_old[:64], Y[:64], D_sham_old[64:], Y[64:])
    r2_perm_sham = _ridge_test_r2(D_sham_perm[:64], Y[:64], D_sham_perm[64:], Y[64:])

    # Linear-only check on raw phi_p (24D -> 3D)
    X_lin_norm = phi_true.reshape(N, -1)
    X_lin_old_sham = phi_sham_old.reshape(N, -1)
    X_lin_perm_sham = phi_sham_perm.reshape(N, -1)
    r2_lin_norm = _ridge_test_r2(X_lin_norm[:64], Y[:64, :1], X_lin_norm[64:], Y[64:, :1], lam=1e-3)
    r2_lin_old_sham = _ridge_test_r2(X_lin_old_sham[:64], Y[:64, :1], X_lin_old_sham[64:], Y[64:, :1], lam=1e-3)
    r2_lin_perm_sham = _ridge_test_r2(X_lin_perm_sham[:64], Y[:64, :1], X_lin_perm_sham[64:], Y[64:, :1], lam=1e-3)

    # A4: Check B2 vs B4 config identity
    cfg_b2 = vars(core.make_arm_config('B2_A2_EBRD_Only', obs_dim=2))
    cfg_b4 = vars(core.make_arm_config('B4_V23_NoKML', obs_dim=2))
    b2_b4_diffs = {k: (cfg_b2[k], cfg_b4[k]) for k in cfg_b2 if cfg_b2[k] != cfg_b4[k]}

    return {
        'A1_parentless_blocked_side_effect': {
            'verified': a1_diff_nb > 0.0,
            'max_normal_minus_blocked_with_0_parents': round(a1_diff_nb, 10),
            'max_normal_minus_sham_with_0_parents': round(a1_diff_ns, 10),
        },
        'A2_saug_blocked_leakage': {
            'verified': a2_saug_leak_dz > 0.0,
            'max_phi_change_from_parent_saug_under_blocked': round(a2_saug_leak_phi, 6),
            'max_dz_change_from_parent_saug_under_blocked': round(a2_saug_leak_dz, 6),
        },
        'A3_old_orthogonal_sham_information_leak': {
            'verified': r2_lin_old_sham > 0.90,
            'linear_target_test_R2_normal': round(r2_lin_norm, 4),
            'linear_target_test_R2_old_ortho_sham': round(r2_lin_old_sham, 4),
            'linear_target_test_R2_time_shuffled_sham': round(r2_lin_perm_sham, 4),
            'dict_poly_test_R2_normal': round(r2_norm, 4),
            'dict_poly_test_R2_old_ortho_sham': round(r2_old_sham, 4),
            'dict_poly_test_R2_time_shuffled_sham': round(r2_perm_sham, 4),
        },
        'A4_B2_vs_B4_config_diffs': b2_b4_diffs,
    }


def main():
    rep = {
        'run1_independent_audit': audit_run1_raw(),
        'phase_a_mechanism_audit': audit_phase_a_mechanisms(),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
