"""OMEGA v2.5-RKI Essential Mechanical, Functional-Invariance, and Causal Verification (11-Point Suite)."""
from __future__ import annotations

import copy
import json
import pathlib
import sys
import time
from typing import Any, Dict

import numpy as np
import torch

SRC_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from envs_v25_rki import RKIWorld, collect_batch_episodes, trajectory_sha256
from infra_v25 import atomic_write_json, compute_provenance_bundle, load_verified_cached_result
from omega_v25_rki_core import ENGINE_ID, OmegaV25RKIModel, collect_policy_episodes_v25, make_arm_config
from rki_interventions_v25 import run_rki_causal_probe, verify_4way_constnorm_sham


def run_verification(device: str = 'cpu', out_json: pathlib.Path | None = None) -> Dict[str, Any]:
    t0 = time.perf_counter()
    checks: Dict[str, Any] = {}

    # M1: Resource budget fairness across all arms
    budgets = {}
    for arm in ['Monolithic_MaxMatched_StdReplay', 'Monolithic_ActiveMatched', 'SKD_v24_Baseline', 'RKI_Unified', 'RKI_NoMediation']:
        m = OmegaV25RKIModel(make_arm_config(arm), root_seed=81001).to(device)
        budgets[arm] = m.get_resource_accounting()
    rki_max = budgets['RKI_Unified']['max_params']
    mono_max = budgets['Monolithic_MaxMatched_StdReplay']['max_params']
    rki_4act = budgets['RKI_Unified']['base_params'] + 4 * budgets['RKI_Unified']['per_rev_params'] + budgets['RKI_Unified']['bank_adapter_params']
    mono_act = budgets['Monolithic_ActiveMatched']['active_params']
    m1_pass = (0.85 <= mono_max / max(1, rki_max) <= 1.25) and (0.85 <= mono_act / max(1, rki_4act) <= 1.25)
    checks['M1_resource_budget_fairness'] = {
        'pass': m1_pass, 'rki_max': rki_max, 'mono_max': mono_max,
        'rki_4active_plus_bank': rki_4act, 'mono_active_matched': mono_act,
    }

    # M2: Encoder-Invariant Functional Witness 0.0 Drift despite heavy shared GRU updates!
    m2 = OmegaV25RKIModel(make_arm_config('RKI_Unified'), root_seed=81001).to(device)
    b_ev = collect_batch_episodes('E2_compositional_reemerge', 81001, 201, 0, n_episodes=4, steps=24, device=device)
    m2.revisions[0].status = 'CERTIFIED'
    m2.revisions[0].concept_id = 1
    m2.revisions[0].rev_num = 1
    with torch.no_grad():
        m2.revisions[0].F_out.weight.normal_(0.0, 0.35)
        _, _, x_tr = m2.encode_sequence(b_ev['obs'], b_ev['act'])
        m2.revisions[0].record_functional_witness(x_tr)
    # Heavily update shared GRU & base MLP for 6 blocks on a completely different world (V1 dense)!
    for b in range(6):
        tb = collect_batch_episodes('V1_dense_entangled_long', 81001, 101, b, n_episodes=3, steps=24, device=device)
        vb = collect_batch_episodes('V1_dense_entangled_long', 81001, 151, b, n_episodes=2, steps=24, device=device)
        m2.train_lifetime_block(tb['obs'], tb['act'], vb['obs'], vb['act'])
    w_drift = m2.revisions[0].measure_witness_drift(torch.device(device))
    checks['M2_encoder_invariant_witness_zero_drift'] = {'pass': w_drift == 0.0, 'witness_drift': w_drift}

    # M3: Zero-Influence Selective Reuse WITHOUT Gradient Starvation!
    m3 = OmegaV25RKIModel(make_arm_config('RKI_Unified'), root_seed=81002).to(device)
    m3.revisions[0].status = 'CERTIFIED'
    with torch.no_grad():
        m3.revisions[0].F_out.weight.normal_(0.0, 0.35)
        m3.revisions[0].ctx_fc2.bias.fill_(1.0)
    m3.reparam_bank.reset_bank_adapter()
    m3.probe_mode_active = True
    m3.probe_anchor_slots = [0]
    b_p = collect_batch_episodes('E2_comp_probe_A', 81002, 301, 0, n_episodes=4, steps=24, device=device)
    # Step 0: exact 0.0 perturbation vs Knowledge_Blocked
    ev_n0 = m3.evaluate_batch(b_p['obs'], b_p['act'], mediation_mode='Normal')['eval_nll']
    ev_b0 = m3.evaluate_batch(b_p['obs'], b_p['act'], mediation_mode='Knowledge_Blocked')['eval_nll']
    # Step 1: non-zero gradient on outer projections (film_gamma, film_beta, comp_out)
    opt3 = torch.optim.Adam(list(m3._base_parameters()) + list(m3.reparam_bank.parameters()), lr=5e-3)
    opt3.zero_grad()
    out1 = m3.forward_sequence(b_p['obs'], b_p['act'], mediation_mode='Normal')
    m3.gaussian_nll_per_step(out1['mu'], out1['logvar'], b_p['obs'][:, 1:, :]).mean().backward()
    step1_outer_grad = max(
        float(m3.reparam_bank.film_gamma.weight.grad.abs().max().item()),
        float(m3.reparam_bank.film_beta.weight.grad.abs().max().item()),
        float(m3.reparam_bank.comp_out.weight.grad.abs().max().item()),
    )
    opt3.step()
    # Step 2: non-zero gradient flowing into internal selector/combiner (prior_fc, pair_p1)!
    opt3.zero_grad()
    out2 = m3.forward_sequence(b_p['obs'], b_p['act'], mediation_mode='Normal')
    m3.gaussian_nll_per_step(out2['mu'], out2['logvar'], b_p['obs'][:, 1:, :]).mean().backward()
    step2_inner_grad = max(
        float(m3.reparam_bank.prior_fc.weight.grad.abs().max().item()),
        float(m3.reparam_bank.pair_p1.weight.grad.abs().max().item()),
    )
    checks['M3_zero_influence_no_gradient_starvation'] = {
        'pass': (abs(ev_n0 - ev_b0) == 0.0 and step1_outer_grad > 1e-4 and step2_inner_grad > 1e-5),
        'b0_perturbation': abs(ev_n0 - ev_b0),
        'step1_outer_grad_max': round(step1_outer_grad, 6),
        'step2_inner_selector_grad_max': round(step2_inner_grad, 6),
    }

    # M4: Zero-Parent Exact No-Op (Normal == Blocked == ConstNorm_Sham == 0.0 + identical param hash)
    m4 = OmegaV25RKIModel(make_arm_config('RKI_Unified'), root_seed=81001).to(device)
    r4 = run_rki_causal_probe(m4, 'E2_comp_probe_A', 81001, n_probe_blocks=4, n_train_eps=2, n_eval_eps=2, steps=16, device=device)
    d_nb = abs(r4['modes']['Normal']['AUC_learn'] - r4['modes']['Knowledge_Blocked']['AUC_learn'])
    d_ns = abs(r4['modes']['Normal']['AUC_learn'] - r4['modes']['ConstNorm_Sham']['AUC_learn'])
    h_eq = (r4['modes']['Normal']['post_probe_param_hash'] == r4['modes']['Knowledge_Blocked']['post_probe_param_hash'] == r4['modes']['ConstNorm_Sham']['post_probe_param_hash'])
    checks['M4_zero_parent_exact_noop'] = {'pass': (d_nb == 0.0 and d_ns == 0.0 and h_eq), 'diff_nb': d_nb, 'diff_ns': d_ns, 'hash_eq': h_eq}

    # M5: Active-Parent Causal Isolation & Restored Half-1 Exact Parity
    m5 = OmegaV25RKIModel(make_arm_config('RKI_Unified'), root_seed=81002).to(device)
    for idx in (0, 1):
        m5.revisions[idx].status = 'CERTIFIED'
        with torch.no_grad():
            m5.revisions[idx].F_out.weight.normal_(0.0, 0.30)
            m5.revisions[idx].ctx_fc2.bias.fill_(0.8)
    r5 = run_rki_causal_probe(m5, 'E2_comp_probe_A', 81002, n_probe_blocks=4, n_train_eps=2, n_eval_eps=2, steps=16, device=device)
    # Check zero grad on reparam_bank under Knowledge_Blocked
    mg = copy.deepcopy(m5)
    mg.reparam_bank.reset_bank_adapter()
    mg.probe_mode_active = True
    mg.probe_anchor_slots = [0, 1]
    ob = mg.forward_sequence(b_p['obs'], b_p['act'], mediation_mode='Knowledge_Blocked')
    mg.gaussian_nll_per_step(ob['mu'], ob['logvar'], b_p['obs'][:, 1:, :]).mean().backward()
    max_bg = max((float(p.grad.abs().max().item()) if p.grad is not None else 0.0) for p in mg.reparam_bank.parameters())
    checks['M5_active_parent_isolation_and_restored_parity'] = {
        'pass': (r5['b0_diff_normal_vs_blocked'] == 0.0 and r5['b0_diff_normal_vs_sham'] == 0.0 and r5['restored_vs_blocked_half1_max_diff'] == 0.0 and max_bg == 0.0),
        'b0_diff_blk': r5['b0_diff_normal_vs_blocked'],
        'b0_diff_shm': r5['b0_diff_normal_vs_sham'],
        'restored_half1_max_diff': r5['restored_vs_blocked_half1_max_diff'],
        'max_bank_grad_blocked': max_bg,
    }

    # M6: 4-Way ConstNorm Sham Verification (Zero norm-vs-ctx leak + Linear R^2 + 2-Layer MLP R^2 + dCor!)
    with torch.no_grad():
        b_big = collect_batch_episodes('E2_comp_probe_A', 81002, 401, 0, n_episodes=12, steps=24, device=device)
        _, _, x_big = m5.encode_sequence(b_big['obs'], b_big['act'])
        m_real = m5._build_readonly_bank_bus(x_big, [0, 1], mediation_mode='Normal', sham_seed=77, step_offset=0)
        m_sham = m5._build_readonly_bank_bus(x_big, [0, 1], mediation_mode='ConstNorm_Sham', sham_seed=77, step_offset=0)
        c_gates = torch.cat([m5.revisions[0].forward_rev(x_big)[0], m5.revisions[1].forward_rev(x_big)[0]], dim=-1)
        tgt = torch.cat([x_big[..., :4], torch.sin(x_big[..., 12:15])], dim=-1)
    sh = verify_4way_constnorm_sham(m_real, m_sham, c_gates, tgt, m5.slot_feat_dim, [0, 1])
    m6_pass = (
        sh['max_rms_norm_diff'] < 1e-5
        and sh['max_sham_norm_corr_with_ctx_gate'] < 1e-5
        and sh['real_nonlinear_mlp_r2'] > 0.35
        and sh['sham_linear_r2'] <= 0.05
        and sh['sham_nonlinear_mlp_r2'] <= 0.05
        and sh['sham_dcor'] < 0.55 * sh['real_dcor']
    )
    checks['M6_4way_constnorm_sham_destruction'] = {'pass': m6_pass, **sh}

    # M7: Immutable Revision Counterexample Demotion + Child Branching + Zero Overwrite + Out-of-Context Preservation!
    m7 = OmegaV25RKIModel(make_arm_config('RKI_Unified'), root_seed=81003).to(device)
    vb_m1 = collect_batch_episodes('E3_counterexample_local', 81003, 301, 20, n_episodes=4, steps=24, eval_context='eval_m1_post', action_override_mode='eval_m1', device=device)
    with torch.no_grad():
        _, _, x_w = m7.encode_sequence(vb_m1['obs'], vb_m1['act'])
        # Slot 0: CERTIFIED M1 revision (active on a[0] -> index 12 of x_tilde!), strongly harmful on post-flip!
        # Slot 1: CERTIFIED M2 revision (active on a[1] -> index 13 of x_tilde!), OUT OF CONTEXT on M1 batch!
        for idx, ch, cid in ((0, 12, 1), (1, 13, 2)):
            rv = m7.revisions[idx]
            rv.status = 'CERTIFIED'
            rv.concept_id = cid
            rv.rev_num = 1
            rv.ctx_fc1.weight.zero_()
            rv.ctx_fc1.bias.zero_()
            rv.ctx_fc1.weight[0, ch] = 6.0
            rv.ctx_fc1.bias[0] = -1.8
            rv.ctx_fc2.weight.zero_()
            rv.ctx_fc2.weight[0, 0] = 5.0
            rv.ctx_fc2.bias.fill_(-2.5)
            rv.F_out.weight.fill_(1.5)
            rv.phi_fc1.weight.fill_(0.3)
            rv.phi_fc2.weight.fill_(0.3)
            rv.record_functional_witness(x_w)
    dem_blk = None
    for sb in range(1, 5):
        m7.train_lifetime_block(vb_m1['obs'], vb_m1['act'], vb_m1['obs'], vb_m1['act'])
        if m7.revisions[0].status == 'SUPERSEDED_DORMANT' and dem_blk is None:
            dem_blk = sb
    # Check child revision K_1^(2) spawned with parent_revs=[(1, 1)] and K_1^(1) witness drift == 0.0!
    child_found = any(r.concept_id == 1 and r.rev_num == 2 and r.parent_revs == [(1, 1)] and r.branch_reason == 'COUNTEREXAMPLE_REVISION' for r in m7.revisions)
    k1_w_drift = m7.revisions[0].measure_witness_drift(torch.device(device))
    k2_w_drift = m7.revisions[1].measure_witness_drift(torch.device(device))
    checks['M7_immutable_revision_branching_and_preservation'] = {
        'pass': (dem_blk is not None and dem_blk <= 2 and child_found and k1_w_drift == 0.0 and k2_w_drift == 0.0 and m7.revisions[1].status == 'CERTIFIED' and m7.revisions[1].preserved_inactive_blocks == 4),
        'k1_demoted_at_block': dem_blk,
        'k1_rev2_child_branched': child_found,
        'k1_immutable_witness_drift': k1_w_drift,
        'k2_out_of_ctx_status': m7.revisions[1].status,
        'k2_preserved_blocks': m7.revisions[1].preserved_inactive_blocks,
    }

    # M8: Null Pure Noise Zero Certification
    m8 = OmegaV25RKIModel(make_arm_config('RKI_Unified'), root_seed=81001).to(device)
    for b in range(10):
        tb = collect_batch_episodes('E5_null_noise', 81001, 101, b, n_episodes=3, steps=24, device=device)
        vb = collect_batch_episodes('E5_null_noise', 81001, 151, b, n_episodes=2, steps=24, device=device)
        m8.train_lifetime_block(tb['obs'], tb['act'], vb['obs'], vb['act'])
    acc8 = m8.get_resource_accounting()
    checks['M8_null_noise_zero_certification'] = {'pass': acc8['n_certified'] == 0, 'n_certified': acc8['n_certified'], 'n_provisional': acc8['n_provisional']}

    # M9: Phase D Autonomous Inquiry Goal Formation + Anti-Noisy-TV + Separate Cand-Eval FLOPs Accounting
    m9 = OmegaV25RKIModel(make_arm_config('RKI_Unified'), root_seed=81001).to(device)
    for b in range(6):
        tb = collect_batch_episodes('E7_action_disambig', 81001, 101, b, n_episodes=4, steps=24, action_override_mode='random_budget', device=device)
        vb = collect_batch_episodes('E7_action_disambig', 81001, 151, b, n_episodes=2, steps=24, action_override_mode='random_budget', device=device)
        m9.train_lifetime_block(tb['obs'], tb['act'], vb['obs'], vb['act'])
    ep9 = collect_policy_episodes_v25(m9, 'E7_action_disambig', 81001, 501, 7, n_episodes=4, steps=24, policy='RKI_Active_InquiryGoal', device=device)
    acc9 = m9.get_resource_accounting()
    checks['M9_inquiry_goal_anti_noisy_tv_and_cost_accounting'] = {
        'pass': (ep9['decoy_rate'] < 0.25 and ep9['probe_rate'] > 0.50 and acc9['cand_eval_flops_est'] > 0 and len(m9.inquiry_goal_counts) >= 1),
        'decoy_rate': round(ep9['decoy_rate'], 4),
        'probe_rate': round(ep9['probe_rate'], 4),
        'goal_selected': ep9.get('inquiry_goal'),
        'cand_eval_mflops': round(acc9['cand_eval_flops_est'] / 1e6, 3),
    }

    # M10: Fail-Closed Provenance Hash Refusal
    tmp_p = ROOT_DIR / 'reports' / '_tmp_v25_prov.json'
    prov_ok = compute_provenance_bundle(SRC_DIR, ROOT_DIR / 'RKI_001_DEV_CONTRACT.json', 'mech_v25', device)
    atomic_write_json(tmp_p, {'provenance': prov_ok})
    ok1 = load_verified_cached_result(tmp_p, prov_ok, allow_reuse=True) is not None
    p_bad = dict(prov_ok); p_bad['core_sha256'] = 'f' * 64
    ok2 = load_verified_cached_result(tmp_p, p_bad, allow_reuse=True) is None
    tmp_p.unlink(missing_ok=True)
    checks['M10_fail_closed_provenance_guard'] = {'pass': (ok1 and ok2)}

    # M11: Locked Confirmation Guards (v2.3, v2.4, AND v2.5!)
    guard_ok = True
    for fam, rt in [('V2_chain_confirm', 81001), ('E7_disambig_confirm', 81001), ('E2_comp_probe_A', 82001), ('E2_comp_probe_A', 72001), ('E2_comp_probe_A', 62001)]:
        try:
            RKIWorld(fam, rt, allow_confirm=False)
            guard_ok = False
        except AssertionError:
            pass
    checks['M11_locked_confirmation_guards'] = {'pass': guard_ok}

    n_pass = sum(1 for v in checks.values() if v['pass'])
    summary = {
        'engine_id': ENGINE_ID,
        'verdict': 'MECHANICAL_PASS' if n_pass == len(checks) else 'MECHANICAL_FAIL',
        'passed': f'{n_pass}/{len(checks)}',
        'wall_seconds': round(time.perf_counter() - t0, 2),
        'provenance': compute_provenance_bundle(SRC_DIR, ROOT_DIR / 'RKI_001_DEV_CONTRACT.json', 'mech_verify_v25', device),
        'checks': checks,
    }
    if out_json is not None:
        atomic_write_json(out_json, summary)
    return summary


if __name__ == '__main__':
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = ROOT_DIR / 'reports' / f'v25_rki_mech_verification_{dev}.json'
    res = run_verification(device=dev, out_json=out)
    print(f"VERDICT: {res['verdict']} ({res['passed']}) in {res['wall_seconds']}s on {dev}")
    for k, v in res['checks'].items():
        print(f"  [{'PASS' if v['pass'] else 'FAIL'}] {k}: {v}")
    if res['verdict'] != 'MECHANICAL_PASS':
        sys.exit(1)
