"""ProtoMind-OMEGA v2.3-RPC (RKG-002) — Parallel CPU DEV Follow-Up Experiment Suite (Phase C/D).

Executes the exact pre-registered 100-lifetime DEV matrix in `RKG_002_FOLLOWUP_DEV_CONTRACT.json`:
  - ExpA: `rkg_3stage_curriculum` (8 arms x 4 DEV roots = 32 lifetimes; unbiased multistage eval + stage probes + 5-mode P17-RKG)
  - ExpB: `stage3_coldstart` (3 arms x 4 DEV roots = 12 lifetimes; 24 blks + 5-mode P17-RKG)
  - ExpC: `coupled_e3` (5 arms x 4 DEV roots = 20 lifetimes; 64 blks + root 51002 B48->B64 + supercritical domain probe)
  - ExpD: `null`, `nuisance_coupled`, `episode_random` (3 arms x 3 fams x 4 DEV roots = 36 lifetimes)

Strictly DEV roots [51001, 51002, 51003, 51004] and `novel_coupled_probe_A` ONLY.
Confirmation roots [62001..62012] and `novel_coupled_probe_B_confirm` are strictly guarded & untouched.
Fixes the Run 1 scalar-tensor indexing bug in `_probe_supercritical_domain` via `.reshape(-1).mean().item()`.
"""
from __future__ import annotations
import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

DEV_ROOTS = [51001, 51002, 51003, 51004]
CONFIRM_GUARD = set(range(62001, 62013))


def _probe_supercritical_domain_rpc(bst, b: int = 0) -> Dict[str, Any]:
    import torch
    import omega_v23_rpc_core as core
    from envs_v23_next import ScalarWorldV23Next

    active_slots = [s for s in bst['slots'][b] if s.status in core.ACTIVE_KNOWLEDGE_STATUSES]
    if not active_slots:
        return {'n_active': 0}

    dev, dt = bst['device'], bst['dtype']
    th = core.detached_dict(bst['theta'], grad=False)
    cfg = bst['cfgs'][b]
    mep_sm = bst['mep'][b].slots_m_tensor(bst['j'][b], dev, dt)
    w = ScalarWorldV23Next('coupled_e3', bst['roots'][b], stream=501)

    sub_nus, sup_nus = [], []
    sub_abst, sup_abst, sub_tot, sup_tot = 0, 0, 0, 0

    for mode_tag in ('subcritical', 'supercritical'):
        o_v, _ = w.reset()
        if mode_tag == 'supercritical':
            w.q, w.v, w.u = 1.65, 1.75, 0.2
            o_v = w._obs_vector()
        a_prev = 0.0
        m_cur = torch.zeros((1, core.D_MEM), device=dev, dtype=dt)
        with torch.no_grad():
            for _ in range(48):
                o_t = torch.tensor([o_v], device=dev, dtype=dt)
                ap_t = torch.tensor([[a_prev]], device=dev, dtype=dt)
                zc, m_cur, r = core.observe_core_batched(th, o_t, ap_t, m_cur, [mep_sm], cfg)
                a = w.act_exogenous()
                a_t = torch.tensor([[a]], device=dev, dtype=dt)
                tr = core.transition_batched_rpc(th, zc, m_cur, r, a_t, [bst['slots'][b]], [cfg])
                nm = float(tr['nu_max'].reshape(-1)[0].item())
                dis = float(tr['disagreement'].reshape(-1)[0].item())
                dec = core.p11_decision(nm, dis, cfg)
                vals = [float(tr['active_nus'][0][s.slot_id].reshape(-1).mean().item()) for s in active_slots]
                if mode_tag == 'subcritical':
                    sub_nus.extend(vals)
                    sub_tot += 1
                    if dec != 'APPROVED':
                        sub_abst += 1
                else:
                    sup_nus.extend(vals)
                    sup_tot += 1
                    if dec != 'APPROVED':
                        sup_abst += 1
                o_v, _ = w.step(a)
                a_prev = a
    sub_m = sum(sub_nus) / max(1, len(sub_nus))
    sup_m = sum(sup_nus) / max(1, len(sup_nus))
    return {
        'n_active': len(active_slots),
        'subcritical_nu_mean': round(sub_m, 4),
        'supercritical_nu_mean': round(sup_m, 4),
        'sub_minus_sup_gap': round(sub_m - sup_m, 4),
        'subcritical_non_approved_rate': round(sub_abst / max(1, sub_tot), 4),
        'supercritical_non_approved_rate': round(sup_abst / max(1, sup_tot), 4),
    }


def _check_nuisance_support_rpc(bst, b: int = 0) -> Dict[str, Any]:
    import torch
    import omega_v23_rpc_core as core

    active_slots = [s for s in bst['slots'][b] if s.status in core.ACTIVE_KNOWLEDGE_STATUSES]
    if not active_slots:
        return {'n_active': 0, 'n_nuisance_dominated': 0, 'n_certified_nuisance_dominated': 0, 'ratios': []}

    dev, dt = bst['device'], bst['dtype']
    th = core.detached_dict(bst['theta'], grad=False)
    cfg = bst['cfgs'][b]
    mep_sm = bst['mep'][b].slots_m_tensor(bst['j'][b], dev, dt)
    ratios = []
    cert_dom = 0
    with torch.no_grad():
        m_z = torch.zeros((1, core.D_MEM), device=dev, dtype=dt)
        ap_t = torch.zeros((1, 1), device=dev, dtype=dt)
        a_t = torch.zeros((1, 1), device=dev, dtype=dt)
        o0 = torch.tensor([[0.0, 0.0]], device=dev, dtype=dt)
        o_task = torch.tensor([[1.0, 0.0]], device=dev, dtype=dt)
        o_nuis = torch.tensor([[0.0, 1.0]], device=dev, dtype=dt)
        zc0, m0, r0 = core.observe_core_batched(th, o0, ap_t, m_z, [mep_sm], cfg)
        zct, mt, rt = core.observe_core_batched(th, o_task, ap_t, m_z, [mep_sm], cfg)
        zcn, mn, rn = core.observe_core_batched(th, o_nuis, ap_t, m_z, [mep_sm], cfg)
        tr0 = core.transition_batched_rpc(th, zc0, m0, r0, a_t, [bst['slots'][b]], [cfg])
        trt = core.transition_batched_rpc(th, zct, mt, rt, a_t, [bst['slots'][b]], [cfg])
        trn = core.transition_batched_rpc(th, zcn, mn, rn, a_t, [bst['slots'][b]], [cfg])
        for sl in active_slots:
            sid = sl.slot_id
            dt_n = float((trt['active_outs'][0][sid] - tr0['active_outs'][0][sid]).norm())
            dn_n = float((trn['active_outs'][0][sid] - tr0['active_outs'][0][sid]).norm())
            rat = round(dn_n / max(1e-8, dt_n + dn_n), 4)
            ratios.append(rat)
            if rat > 0.50 and sl.status == 'CERTIFIED':
                cert_dom += 1
    return {
        'n_active': len(active_slots),
        'n_nuisance_dominated': sum(1 for r in ratios if r > 0.50),
        'n_certified_nuisance_dominated': cert_dom,
        'nuisance_sensitivity_ratios': ratios,
    }


def run_single_job(spec: Dict[str, Any]) -> Dict[str, Any]:
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    import torch
    torch.set_num_threads(1)

    sys.path.insert(0, str(SRC_DIR))
    import omega_v23_rpc_core as core
    import rkg_interventions_v23_next as rkg

    assert int(spec['root']) not in CONFIRM_GUARD, f"FORBIDDEN confirmation root: {spec['root']}"
    out_path = Path(spec['out_file'])
    if out_path.exists() and not spec.get('overwrite', False):
        return json.loads(out_path.read_text(encoding='utf-8'))

    t0 = time.perf_counter()
    fam, root, arm = spec['family'], int(spec['root']), spec['arm']
    n_blocks, eval_every = int(spec['n_blocks']), int(spec['eval_every'])

    bst = core.batched_state_init_rpc([fam], [root], arm_names=[arm], device='cpu')

    def _eval(comp_ko: bool):
        if fam == 'rkg_3stage_curriculum':
            return core.evaluate_multistage_curriculum_rpc(bst, stream=501, episodes=2, eval_steps=64, compute_slot_knockouts=comp_ko)[0]
        return core.evaluate_independent_batched_rpc(bst, stream=501, episodes=2, eval_steps=64, compute_slot_knockouts=comp_ko)[0]

    ev0 = _eval(comp_ko=False)
    eval_curve = [{'block': 0, **ev0}]
    stage_probes: Dict[str, Any] = {}
    stage3_entry_curve = []
    event_counts: Dict[str, int] = {}

    if fam == 'stage3_coldstart':
        stage3_entry_curve.append({'block': 0, 'stage3_rel_block': 0, 'e3_eval_loss': ev0['eval_loss'], 'e3_act_err': ev0['normalized_action_err']})

    for _ in range(n_blocks):
        row = core.omega_block_batched_rpc(bst)[0]
        cur_j = int(bst['j'][0])
        for ev in row['events']:
            act = ev.get('action', 'OTHER')
            event_counts[act] = event_counts.get(act, 0) + 1

        if fam == 'rkg_3stage_curriculum' and cur_j in (40, 44, 48, 56, 64):
            ev_s3 = core.evaluate_independent_batched_rpc(bst, eval_family_override='rkg_stage3_eval', stream=521, episodes=2, eval_steps=64, compute_slot_knockouts=False)[0]
            stage3_entry_curve.append({'block': cur_j, 'stage3_rel_block': cur_j - 40, 'e3_eval_loss': ev_s3['eval_loss'], 'e3_act_err': ev_s3['normalized_action_err']})
        elif fam == 'stage3_coldstart' and cur_j in (4, 8, 16, 24):
            ev_s3 = core.evaluate_independent_batched_rpc(bst, eval_family_override='rkg_stage3_eval', stream=521, episodes=2, eval_steps=64, compute_slot_knockouts=False)[0]
            stage3_entry_curve.append({'block': cur_j, 'stage3_rel_block': cur_j, 'e3_eval_loss': ev_s3['eval_loss'], 'e3_act_err': ev_s3['normalized_action_err']})

        if fam == 'rkg_3stage_curriculum' and spec.get('run_stage_probes') and cur_j in (20, 40):
            sp_modes = ('Normal', 'Acq_Blocked', 'InfoDestroyed_Sham') if bst['cfgs'][0].enable_operators else ('Normal',)
            stage_probes[f'after_block_{cur_j}'] = rkg.run_rkg_interventions_rpc(
                bst, probe_family='novel_coupled_probe_A', n_probe_blocks=8,
                probe_stream=801, eval_stream=851, eval_episodes=2, eval_steps=64, modes=sp_modes,
            )[0]

        if (cur_j % eval_every == 0) or (cur_j == n_blocks):
            eval_curve.append({'block': cur_j, **_eval(comp_ko=(cur_j == n_blocks))})

    extra_diag: Dict[str, Any] = {}
    if fam == 'coupled_e3':
        extra_diag['supercritical_domain_probe'] = _probe_supercritical_domain_rpc(bst, 0)
    if fam == 'nuisance_coupled':
        extra_diag['nuisance_support_probe'] = _check_nuisance_support_rpc(bst, 0)

    rkg_res = None
    if spec.get('run_rkg_probe', False):
        rkg_res = rkg.run_rkg_interventions_rpc(
            bst, probe_family='novel_coupled_probe_A', n_probe_blocks=8,
            probe_stream=801, eval_stream=851, eval_episodes=2, eval_steps=64,
        )[0]

    slots_summary = [
        {
            'slot_id': s.slot_id, 'status': s.status, 'creation_id': s.creation_id,
            'birth_rank': s.birth_rank, 'cert_birth_rank': s.cert_birth_rank,
            'birth_block': s.birth_block, 'prov_block': s.prov_block, 'cert_block': s.cert_block,
            'mature_blocks': s.mature_blocks, 'cert_mature_blocks': s.cert_mature_blocks,
            'promo_source': s.promo_source, 'epistemic_tag': s.epistemic_tag,
            'callable_parents': list(s.callable_parents), 'callable_parent_cids': list(s.callable_parent_cids),
            'causal_parents': list(s.causal_parents), 'causal_parent_cids': list(s.causal_parent_cids),
            'eproc_log_wealth': round(s.eproc_log_wealth, 4), 'cred_p': round(s.cred_p, 4),
            'cusum_neg': round(s.cusum_neg, 4),
        }
        for s in bst['slots'][0] if s.status != 'EMPTY'
    ]

    doc = {
        'exp_group': spec['exp_group'], 'tag': spec['tag'], 'engine_id': core.ENGINE_ID_V23_RPC,
        'arm': arm, 'family': fam, 'root': root, 'n_blocks': n_blocks,
        'wall_seconds': round(time.perf_counter() - t0, 2),
        'params': core.count_parameters_rpc(bst, 0), 'macs': core.estimate_step_macs_rpc(bst, 0),
        'total_spawns': int(bst['total_spawns'][0]), 'total_cert_attempts': int(bst['total_cert_attempts'][0]),
        'event_counts': event_counts, 'active_slots': slots_summary,
        'meta_plast': vars(bst['meta_plast'][0]),
        'eval_curve': eval_curve, 'eval_end': eval_curve[-1],
        'stage3_entry_curve': stage3_entry_curve, 'stage_probes': stage_probes,
        'rkg_interventions': rkg_res, 'extra_diag': extra_diag,
        'mep_sha_verified': bool(bst['mep'][0].verify_all_sha()),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding='utf-8')
    return doc


def build_rkg002_specs(out_dir: Path, tag: str, overwrite: bool = False) -> List[Dict[str, Any]]:
    jobs_dir = out_dir / 'jobs'
    specs = []
    # ExpA: Primary 3-stage curriculum (8 arms x 4 DEV roots = 32 lifetimes)
    for arm in ('C2_Replay_Only', 'C0_Replay_Monolithic', 'L_Legacy_B3_RKOA', 'L_Legacy_C3_CKP_EBRD',
                'A_Provisional_Only', 'B_CertDemote_Only', 'M_Unified_RPC', 'M_Unified_NoKML'):
        for r in DEV_ROOTS:
            specs.append({
                'exp_group': 'ExpA_RKG_Curriculum', 'tag': tag, 'arm': arm, 'family': 'rkg_3stage_curriculum',
                'root': r, 'n_blocks': 64, 'eval_every': 16, 'run_rkg_probe': True,
                'run_stage_probes': arm in ('M_Unified_RPC', 'M_Unified_NoKML', 'L_Legacy_B3_RKOA', 'C2_Replay_Only'),
                'overwrite': overwrite, 'out_file': str(jobs_dir / f"expA__rkg_3stage__{arm}__r{r}.json"),
            })
    # ExpB: Stage-3 Cold-Start control (3 arms x 4 DEV roots = 12 lifetimes)
    for arm in ('C2_Replay_Only', 'M_Unified_RPC', 'M_Unified_NoKML'):
        for r in DEV_ROOTS:
            specs.append({
                'exp_group': 'ExpB_Stage3_ColdStart', 'tag': tag, 'arm': arm, 'family': 'stage3_coldstart',
                'root': r, 'n_blocks': 24, 'eval_every': 8, 'run_rkg_probe': True, 'run_stage_probes': False,
                'overwrite': overwrite, 'out_file': str(jobs_dir / f"expB__stage3_coldstart__{arm}__r{r}.json"),
            })
    # ExpC: coupled_e3 retention & root 51002 counterexample (5 arms x 4 DEV roots = 20 lifetimes)
    for arm in ('C2_Replay_Only', 'C0_Replay_Monolithic', 'L_Legacy_B3_RKOA', 'M_Unified_RPC', 'M_Unified_NoKML'):
        for r in DEV_ROOTS:
            specs.append({
                'exp_group': 'ExpC_E3_Retention', 'tag': tag, 'arm': arm, 'family': 'coupled_e3',
                'root': r, 'n_blocks': 64, 'eval_every': 16, 'run_rkg_probe': False, 'run_stage_probes': False,
                'overwrite': overwrite, 'out_file': str(jobs_dir / f"expC__coupled_e3__{arm}__r{r}.json"),
            })
    # ExpD: Negative & false-knowledge controls (3 arms x 3 fams x 4 DEV roots = 36 lifetimes)
    for fam in ('null', 'nuisance_coupled', 'episode_random'):
        for arm in ('L_Legacy_B3_RKOA', 'A_Provisional_Only', 'M_Unified_RPC'):
            for r in DEV_ROOTS:
                specs.append({
                    'exp_group': 'ExpD_Negative_Controls', 'tag': tag, 'arm': arm, 'family': fam,
                    'root': r, 'n_blocks': 64, 'eval_every': 32, 'run_rkg_probe': False, 'run_stage_probes': False,
                    'overwrite': overwrite, 'out_file': str(jobs_dir / f"expD__{fam}__{arm}__r{r}.json"),
                })
    return specs


def summarize_rkg002(docs: List[Dict[str, Any]], out_dir: Path, tag: str) -> Dict[str, Any]:
    import runner_v23_next as r23

    def _m(xs):
        return round(sum(xs) / len(xs), 6) if xs else None

    by_k: Dict[tuple, List[Dict[str, Any]]] = {}
    for d in docs:
        by_k.setdefault((d['exp_group'], d['family'], d['arm']), []).append(d)
    for k in by_k:
        by_k[k].sort(key=lambda x: x['root'])

    summary: Dict[str, Any] = {'tag': tag, 'n_lifetimes': len(docs), 'ExpA_RKG_Curriculum': {}, 'ExpB_Stage3_ColdStart': {}, 'ExpC_E3_Retention': {}, 'ExpD_Negative_Controls': {}, 'paired_wilcoxon_ExpA': {}}

    for (grp, fam, arm), dlist in sorted(by_k.items()):
        if grp == 'ExpA_RKG_Curriculum':
            aucs_n = [x['rkg_interventions']['modes']['Normal']['AUC_learn'] for x in dlist]
            rec = {
                'n': len(dlist),
                'balanced_end_nll': _m([x['eval_end']['eval_loss'] for x in dlist]),
                'stage1_end_nll': _m([x['eval_end'].get('stage1_eval_loss', 0.0) for x in dlist]),
                'stage2_end_nll': _m([x['eval_end'].get('stage2_eval_loss', 0.0) for x in dlist]),
                'stage3_end_nll': _m([x['eval_end'].get('stage3_eval_loss', 0.0) for x in dlist]),
                'total_spawns': sum(x['total_spawns'] for x in dlist),
                'prov_promotions': sum(x['event_counts'].get('PROMOTE_PROVISIONAL', 0) for x in dlist),
                'cert_promotions': sum(x['event_counts'].get('CERTIFY_PROVISIONAL', 0) + x['event_counts'].get('PROMOTE_CERTIFIED', 0) for x in dlist),
                'demotions': sum(x['event_counts'].get('DEMOTE_TO_DORMANT', 0) for x in dlist),
                'reactivations': sum(x['event_counts'].get('REACTIVATE', 0) for x in dlist),
                'end_provisional': sum(x['eval_end']['n_provisional'] for x in dlist),
                'end_certified': sum(x['eval_end']['n_certified'] for x in dlist),
                'end_active_knowledge': sum(x['eval_end']['n_active_knowledge'] for x in dlist),
                'causal_parent_cid_links': sum(len(s['causal_parent_cids']) for x in dlist for s in x['active_slots'] if s['status'] in ('PROVISIONAL', 'CERTIFIED')),
                'probe_AUC_Normal_mean': _m(aucs_n),
                'probe_AUC_Normal_by_root': {x['root']: x['rkg_interventions']['modes']['Normal']['AUC_learn'] for x in dlist},
                'probe_act_err_Normal': _m([x['rkg_interventions']['modes']['Normal']['mean_norm_action_err'] for x in dlist]),
                'probe_N_tau_Normal': _m([x['rkg_interventions']['modes']['Normal']['N_tau_censored'] for x in dlist]),
                'active_params_mean': _m([x['params']['theta_active_now'] for x in dlist]),
                'active_macs_mean': _m([x['macs']['active_step_macs'] for x in dlist]),
                'wall_s_mean': _m([x['wall_seconds'] for x in dlist]),
            }
            act_docs = [x for x in dlist if x['eval_end']['n_active_knowledge'] > 0]
            if act_docs:
                kos = [x['eval_end'].get('all_active_knockout_nll_delta', 0.0) for x in act_docs]
                rec['joint_ko_positive_frac'] = round(sum(1 for v in kos if v > 0) / len(kos), 4)
                rec['joint_ko_mean'] = _m(kos)
            md0 = dlist[0]['rkg_interventions']['modes']
            if 'Acq_Blocked' in md0:
                aucs_b = [x['rkg_interventions']['modes']['Acq_Blocked']['AUC_learn'] for x in dlist]
                aucs_s = [x['rkg_interventions']['modes']['InfoDestroyed_Sham']['AUC_learn'] for x in dlist]
                aucs_c = [x['rkg_interventions']['modes']['Corrupted_Knowledge']['AUC_learn'] for x in dlist]
                aucs_r = [x['rkg_interventions']['modes']['Restored_Knowledge']['AUC_learn'] for x in dlist]
                cor_dem = [x['rkg_interventions']['modes']['Corrupted_Knowledge'].get('corrupted_demoted_at_block') for x in dlist]
                # Strict ITT (zero-active-knowledge lifetimes contribute 0.0 to Blocked/Sham delta!)
                itt_blk = [(b - n) if x['rkg_interventions']['n_active_knowledge_at_probe_start'] > 0 else 0.0 for x, n, b in zip(dlist, aucs_n, aucs_b)]
                itt_shm = [(s - n) if x['rkg_interventions']['n_active_knowledge_at_probe_start'] > 0 else 0.0 for x, n, s in zip(dlist, aucs_n, aucs_s)]
                rec.update({
                    'probe_AUC_Blocked_mean': _m(aucs_b),
                    'probe_AUC_Sham_mean': _m(aucs_s),
                    'probe_AUC_Corrupted_mean': _m(aucs_c),
                    'probe_AUC_Restored_mean': _m(aucs_r),
                    'delta_Blocked_minus_Normal_ITT': _m(itt_blk),
                    'delta_Sham_minus_Normal_ITT': _m(itt_shm),
                    'delta_Blocked_minus_Restored_half2': _m([x['rkg_interventions']['delta_AUC_blocked_minus_restored_half2'] for x in dlist]),
                    'max_b0_inference_diff': max(x['rkg_interventions']['b0_inference_diff_normal_vs_blocked'] for x in dlist),
                    'max_restored_b0_b4_parity_diff': max(x['rkg_interventions']['restored_vs_blocked_b0_to_b4_max_diff'] for x in dlist),
                    'C6_corrupted_b0_harm_mean': _m([x['rkg_interventions']['corrupted_b0_harm_delta'] for x in dlist]),
                    'C6_corrupted_demoted_le3': sum(1 for v in cor_dem if v is not None and v <= 3),
                    'C6_corrupted_demote_blocks': cor_dem,
                })
                if dlist[0]['stage_probes']:
                    rec['level3_stage_probes'] = {
                        'b20_Normal': _m([x['stage_probes']['after_block_20']['modes']['Normal']['AUC_learn'] for x in dlist]),
                        'b20_Blocked': _m([x['stage_probes']['after_block_20']['modes']['Acq_Blocked']['AUC_learn'] for x in dlist]),
                        'b20_Sham': _m([x['stage_probes']['after_block_20']['modes']['InfoDestroyed_Sham']['AUC_learn'] for x in dlist]),
                        'b40_Normal': _m([x['stage_probes']['after_block_40']['modes']['Normal']['AUC_learn'] for x in dlist]),
                        'b40_Blocked': _m([x['stage_probes']['after_block_40']['modes']['Acq_Blocked']['AUC_learn'] for x in dlist]),
                        'b40_Sham': _m([x['stage_probes']['after_block_40']['modes']['InfoDestroyed_Sham']['AUC_learn'] for x in dlist]),
                        'b64_Normal': _m(aucs_n), 'b64_Blocked': _m(aucs_b), 'b64_Sham': _m(aucs_s),
                    }
            elif dlist[0]['stage_probes']:
                rec['level3_stage_probes'] = {
                    'b20_Normal': _m([x['stage_probes']['after_block_20']['modes']['Normal']['AUC_learn'] for x in dlist]),
                    'b40_Normal': _m([x['stage_probes']['after_block_40']['modes']['Normal']['AUC_learn'] for x in dlist]),
                    'b64_Normal': _m(aucs_n),
                }
            summary['ExpA_RKG_Curriculum'][arm] = rec

        elif grp == 'ExpB_Stage3_ColdStart':
            summary['ExpB_Stage3_ColdStart'][arm] = {
                'n': len(dlist),
                's3_b0_nll': _m([c['e3_eval_loss'] for x in dlist for c in x['stage3_entry_curve'] if c['stage3_rel_block'] == 0]),
                's3_b8_nll': _m([c['e3_eval_loss'] for x in dlist for c in x['stage3_entry_curve'] if c['stage3_rel_block'] == 8]),
                's3_b24_nll': _m([c['e3_eval_loss'] for x in dlist for c in x['stage3_entry_curve'] if c['stage3_rel_block'] == 24]),
                'probe_AUC_Normal_mean': _m([x['rkg_interventions']['modes']['Normal']['AUC_learn'] for x in dlist]),
                'end_active_knowledge': sum(x['eval_end']['n_active_knowledge'] for x in dlist),
            }

        elif grp == 'ExpC_E3_Retention':
            r51002 = next((x for x in dlist if x['root'] == 51002), None)
            b48 = next((c['eval_loss'] for c in r51002['eval_curve'] if c['block'] == 48), None) if r51002 else None
            b64 = r51002['eval_end']['eval_loss'] if r51002 else None
            act_d = [x for x in dlist if x['eval_end']['n_active_knowledge'] > 0]
            sup_p = [x['extra_diag'].get('supercritical_domain_probe', {}) for x in act_d if x['extra_diag'].get('supercritical_domain_probe', {}).get('n_active', 0) > 0]
            summary['ExpC_E3_Retention'][arm] = {
                'n': len(dlist),
                'mean_b64_nll': _m([x['eval_end']['eval_loss'] for x in dlist]),
                'mean_b64_mse': _m([x['eval_end']['obs_mse'] for x in dlist if x['eval_end']['obs_mse'] is not None]),
                'root_51002_b48': b48, 'root_51002_b64': b64,
                'root_51002_delta_b64_minus_b48': round(b64 - b48, 6) if (b48 is not None and b64 is not None) else None,
                'end_provisional': sum(x['eval_end']['n_provisional'] for x in dlist),
                'end_certified': sum(x['eval_end']['n_certified'] for x in dlist),
                'joint_ko_mean': _m([x['eval_end'].get('all_active_knockout_nll_delta', 0.0) for x in act_d]),
                'subcritical_nu_mean': _m([p['subcritical_nu_mean'] for p in sup_p]),
                'supercritical_nu_mean': _m([p['supercritical_nu_mean'] for p in sup_p]),
                'supercritical_abstain_mean': _m([p['supercritical_non_approved_rate'] for p in sup_p]),
            }

        elif grp == 'ExpD_Negative_Controls':
            summary['ExpD_Negative_Controls'].setdefault(fam, {})[arm] = {
                'n': len(dlist),
                'spawns': sum(x['total_spawns'] for x in dlist),
                'prov_promotions': sum(x['event_counts'].get('PROMOTE_PROVISIONAL', 0) for x in dlist),
                'cert_promotions': sum(x['event_counts'].get('CERTIFY_PROVISIONAL', 0) + x['event_counts'].get('PROMOTE_CERTIFIED', 0) for x in dlist),
                'demotions': sum(x['event_counts'].get('DEMOTE_TO_DORMANT', 0) for x in dlist),
                'end_provisional': sum(x['eval_end']['n_provisional'] for x in dlist),
                'end_certified': sum(x['eval_end']['n_certified'] for x in dlist),
                'nuisance_dom_active': sum(x['extra_diag'].get('nuisance_support_probe', {}).get('n_nuisance_dominated', 0) for x in dlist),
                'nuisance_dom_certified': sum(x['extra_diag'].get('nuisance_support_probe', {}).get('n_certified_nuisance_dominated', 0) for x in dlist),
            }

    # Exact Paired Wilcoxon on ExpA for M_Unified_RPC & L_Legacy_B3_RKOA
    for focus in ('M_Unified_RPC', 'A_Provisional_Only', 'L_Legacy_B3_RKOA'):
        key = ('ExpA_RKG_Curriculum', 'rkg_3stage_curriculum', focus)
        if key not in by_k:
            continue
        fd = by_k[key]
        c2d = by_k.get(('ExpA_RKG_Curriculum', 'rkg_3stage_curriculum', 'C2_Replay_Only'), [])
        c0d = by_k.get(('ExpA_RKG_Curriculum', 'rkg_3stage_curriculum', 'C0_Replay_Monolithic'), [])
        nkmd = by_k.get(('ExpA_RKG_Curriculum', 'rkg_3stage_curriculum', 'M_Unified_NoKML'), [])
        d_blk = [(x['rkg_interventions']['modes']['Acq_Blocked']['AUC_learn'] - x['rkg_interventions']['modes']['Normal']['AUC_learn']) if x['rkg_interventions']['n_active_knowledge_at_probe_start'] > 0 else 0.0 for x in fd]
        d_shm = [(x['rkg_interventions']['modes']['InfoDestroyed_Sham']['AUC_learn'] - x['rkg_interventions']['modes']['Normal']['AUC_learn']) if x['rkg_interventions']['n_active_knowledge_at_probe_start'] > 0 else 0.0 for x in fd]
        d_c2 = [c2['rkg_interventions']['modes']['Normal']['AUC_learn'] - x['rkg_interventions']['modes']['Normal']['AUC_learn'] for x, c2 in zip(fd, c2d)] if len(c2d) == len(fd) else []
        d_c0 = [c0['rkg_interventions']['modes']['Normal']['AUC_learn'] - x['rkg_interventions']['modes']['Normal']['AUC_learn'] for x, c0 in zip(fd, c0d)] if len(c0d) == len(fd) else []
        d_nk = [nk['rkg_interventions']['modes']['Normal']['AUC_learn'] - x['rkg_interventions']['modes']['Normal']['AUC_learn'] for x, nk in zip(fd, nkmd)] if len(nkmd) == len(fd) else []
        tests = {
            'vs_Acq_Blocked_ITT': r23.exact_paired_wilcoxon(d_blk),
            'vs_InfoDestroyed_Sham_ITT': r23.exact_paired_wilcoxon(d_shm),
            'vs_C2_Replay_Only': r23.exact_paired_wilcoxon(d_c2) if d_c2 else None,
            'vs_C0_Replay_Monolithic': r23.exact_paired_wilcoxon(d_c0) if d_c0 else None,
            'vs_M_Unified_NoKML': r23.exact_paired_wilcoxon(d_nk) if d_nk else None,
        }
        p1 = {k: v['p_one_sided'] for k, v in tests.items() if v is not None}
        summary['paired_wilcoxon_ExpA'][focus] = {
            'tests': tests,
            'holm_bonferroni_one_sided': r23.holm_bonferroni(p1),
            'per_root_diffs_vs_Blocked': [round(d, 6) for d in d_blk],
            'per_root_diffs_vs_Sham': [round(d, 6) for d in d_shm],
        }

    (out_dir / f'summary_{tag}.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', type=str, required=True)
    ap.add_argument('--tag', type=str, default='rkg002_dev1')
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = build_rkg002_specs(out_dir, args.tag, overwrite=args.overwrite)
    print(f"[RKG-002 CPU DEV {args.tag}] Launching {len(specs)} lifetimes across {args.workers} workers (DEV roots {DEV_ROOTS} ONLY)...", flush=True)

    t0 = time.perf_counter()
    docs, done = [], 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_single_job, sp) for sp in specs]
        for fut in concurrent.futures.as_completed(futs):
            d = fut.result()
            docs.append(d)
            done += 1
            if done % 10 == 0 or done == len(specs):
                print(
                    f"  [{done:3d}/{len(specs)}] elapsed={time.perf_counter()-t0:.1f}s | "
                    f"last={d['exp_group']}/{d['family']}/{d['arm']}/r{d['root']} "
                    f"nll={d['eval_end']['eval_loss']:.3f} prov={d['eval_end']['n_provisional']} cert={d['eval_end']['n_certified']}",
                    flush=True,
                )

    summary = summarize_rkg002(docs, out_dir, args.tag)
    print(f"\n[RKG-002 CPU DEV {args.tag}] COMPLETE ({len(docs)}/{len(specs)}) in {time.perf_counter()-t0:.1f}s!", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
