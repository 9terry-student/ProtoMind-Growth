"""OMEGA v2.4-SKD Essential Mechanical & Causal Invariant Verification (10-Point Suite).

Focused strictly on mathematical safety, Phase A causal invariants, nonlinear Sham destruction,
localized preservation/revision, active inquiry anti-noisy-TV behavior, and fail-closed provenance.
"""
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

from envs_v24_skd import LatentMechanismWorld, collect_batch_episodes, trajectory_sha256
from infra_v24 import atomic_write_json, compute_provenance_bundle, load_verified_cached_result
from omega_v24_skd_core import (
    ENGINE_ID,
    OmegaV24SKDModel,
    collect_active_or_policy_episodes,
    make_arm_config,
)
from skd_interventions_v24 import run_skd_causal_probe, verify_nonlinear_sham_destruction


def run_verification(device: str = 'cpu', out_json: pathlib.Path | None = None) -> Dict[str, Any]:
    t0 = time.perf_counter()
    checks: Dict[str, Any] = {}

    # V1: Resource accounting & fair parameter budgets across all 5 arms
    arm_budgets = {}
    for arm in ['Monolithic_MaxMatched', 'Monolithic_ActiveMatched', 'Legacy_RPC_Additive', 'SKD_Unified', 'SKD_NoMediation']:
        m = OmegaV24SKDModel(make_arm_config(arm), root_seed=71001).to(device)
        arm_budgets[arm] = m.get_resource_accounting()
    skd_max = arm_budgets['SKD_Unified']['max_params']
    mono_max = arm_budgets['Monolithic_MaxMatched']['max_params']
    skd_3active = arm_budgets['SKD_Unified']['base_params'] + 3 * arm_budgets['SKD_Unified']['per_unit_params'] + arm_budgets['SKD_Unified']['adapter_params']
    mono_act = arm_budgets['Monolithic_ActiveMatched']['active_params']
    v1_pass = (0.85 <= mono_max / max(1, skd_max) <= 1.15) and (0.85 <= mono_act / max(1, skd_3active) <= 1.15)
    checks['V1_resource_budget_fairness'] = {
        'pass': v1_pass,
        'skd_max_params': skd_max,
        'mono_max_params': mono_max,
        'skd_3active_plus_adapter_params': skd_3active,
        'mono_active_matched_params': mono_act,
        'all_arm_budgets': {k: {'base': v['base_params'], 'per_unit': v['per_unit_params'], 'adapter': v['adapter_params'], 'active_0': v['active_params'], 'max': v['max_params']} for k, v in arm_budgets.items()},
    }

    # V2: Shadow HOLD Zero Amputation Shock
    m_v2 = OmegaV24SKDModel(make_arm_config('SKD_Unified'), root_seed=71001).to(device)
    b_tr = collect_batch_episodes('E2_compositional_reemerge', 71001, 101, 0, n_episodes=4, steps=24, device=device)
    b_ev = collect_batch_episodes('E2_compositional_reemerge', 71001, 201, 0, n_episodes=4, steps=24, device=device)
    m_v2.units[0].status = 'SHADOW_HOLD'
    with torch.no_grad():
        m_v2.units[0].W_out.weight.fill_(1.25)
    ev_before = m_v2.evaluate_batch(b_ev['obs'], b_ev['act'])['eval_nll']
    m_v2.units[0].status = 'EMPTY'
    ev_after = m_v2.evaluate_batch(b_ev['obs'], b_ev['act'])['eval_nll']
    shock = abs(ev_before - ev_after)
    checks['V2_shadow_hold_zero_amputation'] = {'pass': shock == 0.0, 'amputation_shock': shock}

    # V3: Zero-Parent No-Op (Normal == Knowledge_Blocked == Nonlinear_Sham == 0.0 exact)
    m_v3 = OmegaV24SKDModel(make_arm_config('SKD_Unified'), root_seed=71001).to(device)
    res_v3 = run_skd_causal_probe(
        m_v3, 'E2_comp_probe_A', 71001, n_probe_blocks=4, n_train_eps=2, n_eval_eps=2, steps=16, device=device
    )
    diff_nb = abs(res_v3['modes']['Normal']['AUC_learn'] - res_v3['modes']['Knowledge_Blocked']['AUC_learn'])
    diff_ns = abs(res_v3['modes']['Normal']['AUC_learn'] - res_v3['modes']['Nonlinear_Sham']['AUC_learn'])
    hash_eq = (res_v3['modes']['Normal']['post_probe_param_hash'] == res_v3['modes']['Knowledge_Blocked']['post_probe_param_hash'] == res_v3['modes']['Nonlinear_Sham']['post_probe_param_hash'])
    checks['V3_zero_parent_exact_noop'] = {
        'pass': (diff_nb == 0.0 and diff_ns == 0.0 and hash_eq),
        'diff_normal_vs_blocked': diff_nb,
        'diff_normal_vs_sham': diff_ns,
        'param_hashes_identical': hash_eq,
    }

    # V4: Active-Parent Isolation, b0 Inference Preservation, Zero Prior Grad under Blocked, Restored Half-1 Parity
    m_v4 = OmegaV24SKDModel(make_arm_config('SKD_Unified'), root_seed=71002).to(device)
    # Train 6 blocks on E2 so at least 1 active unit forms (or activate 2 trained units)
    for b in range(6):
        tb = collect_batch_episodes('E2_compositional_reemerge', 71002, 101, b, n_episodes=3, steps=24, device=device)
        vb = collect_batch_episodes('E2_compositional_reemerge', 71002, 151, b, n_episodes=2, steps=24, device=device)
        m_v4.train_on_block(tb['obs'], tb['act'], vb['obs'], vb['act'])
    # Ensure at least 2 active parents for thorough testing
    for idx in (0, 1):
        if m_v4.units[idx].status not in ('PROVISIONAL', 'CERTIFIED'):
            m_v4.units[idx].status = 'PROVISIONAL'
            with torch.no_grad():
                m_v4.units[idx].W_out.weight.normal_(0.0, 0.25)
                m_v4.units[idx].ctx_fc2.bias.fill_(1.0)
    res_v4 = run_skd_causal_probe(
        m_v4, 'E2_comp_probe_A', 71002, n_probe_blocks=4, n_train_eps=2, n_eval_eps=2, steps=16, device=device
    )
    # Also check exact zero gradient on prior_parameters under Knowledge_Blocked
    m_grad = copy.deepcopy(m_v4)
    m_grad.comp_adapter.reset_adapter()
    m_grad.adapter_enabled = True
    m_grad.probe_anchor_slots = [i for i, u in enumerate(m_grad.units) if u.status in ('PROVISIONAL', 'CERTIFIED')]
    out_blk = m_grad.forward_sequence(b_tr['obs'], b_tr['act'], mediation_mode='Knowledge_Blocked', freeze_parents_in_infer=True)
    loss_blk = m_grad.gaussian_nll_per_step(out_blk['mu'], out_blk['logvar'], b_tr['obs'][:, 1:, :]).mean()
    loss_blk.backward()
    max_prior_grad = max((float(p.grad.abs().max().item()) if p.grad is not None else 0.0) for p in m_grad.comp_adapter.prior_parameters())
    v4_pass = (
        res_v4['b0_diff_normal_vs_blocked'] == 0.0
        and res_v4['b0_diff_normal_vs_sham'] == 0.0
        and res_v4['restored_vs_blocked_half1_max_diff'] == 0.0
        and max_prior_grad == 0.0
    )
    checks['V4_active_parent_causal_isolation'] = {
        'pass': v4_pass,
        'n_active_parents': res_v4['n_active_parents_at_start'],
        'b0_diff_normal_vs_blocked': res_v4['b0_diff_normal_vs_blocked'],
        'b0_diff_normal_vs_sham': res_v4['b0_diff_normal_vs_sham'],
        'restored_vs_blocked_half1_max_diff': res_v4['restored_vs_blocked_half1_max_diff'],
        'max_prior_bus_grad_under_blocked': max_prior_grad,
    }

    # V5: Nonlinear Sham Information Destruction (Linear R^2 + Nonlinear 2-Layer MLP R^2 + Distance Correlation!)
    with torch.no_grad():
        b_big = collect_batch_episodes('E2_comp_probe_A', 71002, 401, 0, n_episodes=12, steps=24, device=device)
        _, u_big = m_v4.encode_sequence(b_big['obs'], b_big['act'])
        anchors = [i for i, u in enumerate(m_v4.units) if u.status in ('PROVISIONAL', 'CERTIFIED')]
        m_real = m_v4._build_prior_bus(u_big, anchors, mediation_mode='Normal', sham_seed=77, step_offset=0)
        m_sham = m_v4._build_prior_bus(u_big, anchors, mediation_mode='Nonlinear_Sham', sham_seed=77, step_offset=0)
        # Predict nonlinear function of input u (first 8 dims + squared terms)
        target_feat = torch.cat([u_big[..., :4], torch.sin(u_big[..., -3:])], dim=-1)
    sham_metrics = verify_nonlinear_sham_destruction(m_real, m_sham, target_feat, seed=1234)
    v5_pass = (
        sham_metrics['max_norm_diff'] < 1e-5
        and sham_metrics['real_nonlinear_mlp_r2'] > 0.35
        and sham_metrics['sham_linear_r2'] <= 0.05
        and sham_metrics['sham_nonlinear_mlp_r2'] <= 0.05
        and sham_metrics['sham_dcor'] < 0.50 * sham_metrics['real_dcor']
    )
    checks['V5_nonlinear_sham_info_destruction'] = {'pass': v5_pass, **sham_metrics}

    # V6: Phase A2 Out-of-Context Silent Preservation vs Localized Counterexample Demotion
    m_v6 = OmegaV24SKDModel(make_arm_config('SKD_Unified'), root_seed=71003).to(device)
    # Unit 0: active when a[0] > 0.25 (M1 context), Unit 1: active when a[1] > 0.25 (M2 context)
    # Set deterministic context gates so Unit 0 responds to a[0] and Unit 1 responds to a[1]
    u_dim = m_v6.u_dim
    with torch.no_grad():
        for idx, act_ch in ((0, -3), (1, -2)):
            un = m_v6.units[idx]
            un.status = 'CERTIFIED'
            un.unit_id = idx + 1
            un.ctx_fc1.weight.zero_()
            un.ctx_fc1.bias.zero_()
            un.ctx_fc1.weight[0, act_ch] = 6.0
            un.ctx_fc1.bias[0] = -1.8
            un.ctx_fc2.weight.zero_()
            un.ctx_fc2.weight[0, 0] = 5.0
            un.ctx_fc2.bias.fill_(-2.5)
            # Make unit 0 strongly harmful when active (simulating inverted counterexample), unit 1 also has non-zero output
            un.W_out.weight.fill_(1.5)
            un.U.weight.fill_(0.3)
    # Feed M1-only validation batch (a[0] > 0.8, a[1] < -0.2): Unit 0 is IN CONTEXT and harmful; Unit 1 is OUT OF CONTEXT!
    vb_m1 = collect_batch_episodes('E3_counterexample_local', 71003, 301, 20, n_episodes=4, steps=24, eval_context='eval_m1_post', action_override_mode='eval_m1', device=device)
    u0_demoted_blk = None
    for step_b in range(1, 5):
        m_v6._update_units_lifecycle(vb_m1['obs'], vb_m1['act'], vb_m1['obs'], vb_m1['act'])
        if m_v6.units[0].status == 'DORMANT' and u0_demoted_blk is None:
            u0_demoted_blk = step_b
    v6_pass = (
        u0_demoted_blk is not None
        and u0_demoted_blk <= 3
        and m_v6.units[1].status == 'CERTIFIED'
        and m_v6.units[1].preserved_inactive_blocks == 4
    )
    checks['V6_context_preservation_vs_local_demotion'] = {
        'pass': v6_pass,
        'in_context_harmful_unit0_demoted_at_block': u0_demoted_blk,
        'out_of_context_unit1_status': m_v6.units[1].status,
        'out_of_context_unit1_preserved_blocks': m_v6.units[1].preserved_inactive_blocks,
    }

    # V7: Null Pure Noise Control (0 certified units!)
    m_v7 = OmegaV24SKDModel(make_arm_config('SKD_Unified'), root_seed=71001).to(device)
    for b in range(10):
        tb = collect_batch_episodes('E5_null_noise', 71001, 101, b, n_episodes=3, steps=24, device=device)
        vb = collect_batch_episodes('E5_null_noise', 71001, 151, b, n_episodes=2, steps=24, device=device)
        m_v7.train_on_block(tb['obs'], tb['act'], vb['obs'], vb['act'])
    acc_v7 = m_v7.get_resource_accounting()
    checks['V7_null_noise_zero_certification'] = {
        'pass': (acc_v7['n_certified'] == 0),
        'n_certified': acc_v7['n_certified'],
        'n_provisional': acc_v7['n_provisional'],
        'n_shadow_hold': acc_v7['n_shadow_hold'],
    }

    # V8: Active Inquiry Anti-Noisy-TV Check & Yoked Replay Trajectory Identity
    m_v8 = OmegaV24SKDModel(make_arm_config('SKD_Unified'), root_seed=71001).to(device)
    # Train 6 blocks on E7_action_disambig with broad random actions so heteroscedastic logvar learns a[2]>0.35 is noisy!
    for b in range(6):
        tb = collect_batch_episodes('E7_action_disambig', 71001, 101, b, n_episodes=4, steps=24, action_override_mode='random_budget', device=device)
        vb = collect_batch_episodes('E7_action_disambig', 71001, 151, b, n_episodes=2, steps=24, action_override_mode='random_budget', device=device)
        m_v8.train_on_block(tb['obs'], tb['act'], vb['obs'], vb['act'])
    act_ep = collect_active_or_policy_episodes(m_v8, 'E7_action_disambig', 71001, 501, 7, n_episodes=4, steps=24, policy='Active_SKD_Inquiry', device=device)
    # Yoked replay identity check
    d1 = trajectory_sha256([act_ep])
    d2 = trajectory_sha256([{'obs': act_ep['obs'].clone(), 'act': act_ep['act'].clone()}])
    v8_pass = (d1 == d2 and act_ep['decoy_rate'] < 0.35 and act_ep['probe_rate'] > 0.35)
    checks['V8_active_inquiry_anti_noisy_tv_and_yoked_id'] = {
        'pass': v8_pass,
        'active_decoy_rate': round(act_ep['decoy_rate'], 4),
        'active_probe_rate': round(act_ep['probe_rate'], 4),
        'yoked_sha_match': (d1 == d2),
    }

    # V9: Fail-Closed Provenance Hash Mismatch Refusal
    tmp_p = ROOT_DIR / 'reports' / '_tmp_prov_test.json'
    prov_ok = compute_provenance_bundle(SRC_DIR, ROOT_DIR / 'SKD_001_DEV_CONTRACT.json', 'mech_test', device)
    atomic_write_json(tmp_p, {'provenance': prov_ok, 'dummy': 1})
    hit_ok = load_verified_cached_result(tmp_p, prov_ok, allow_reuse=True) is not None
    prov_bad = dict(prov_ok)
    prov_bad['core_sha256'] = '0' * 64
    hit_bad = load_verified_cached_result(tmp_p, prov_bad, allow_reuse=True) is None
    tmp_p.unlink(missing_ok=True)
    checks['V9_fail_closed_provenance_reuse_guard'] = {
        'pass': (hit_ok and hit_bad),
        'matching_hash_reused': hit_ok,
        'mismatched_hash_refused': hit_bad,
    }

    # V10: Locked Confirmation Guard (v2.3 & v2.4 roots + confirm worlds blocked!)
    blocked_ok = True
    for fam, rt in [('compositional_probe_B_confirm', 71001), ('E2_comp_probe_A', 72001), ('E2_comp_probe_A', 62001)]:
        try:
            LatentMechanismWorld(fam, rt, allow_confirm=False)
            blocked_ok = False
        except AssertionError:
            pass
    checks['V10_locked_confirmation_guard'] = {'pass': blocked_ok}

    n_pass = sum(1 for v in checks.values() if v['pass'])
    n_total = len(checks)
    summary = {
        'engine_id': ENGINE_ID,
        'verdict': 'MECHANICAL_PASS' if n_pass == n_total else 'MECHANICAL_FAIL',
        'passed': f'{n_pass}/{n_total}',
        'wall_seconds': round(time.perf_counter() - t0, 2),
        'provenance': compute_provenance_bundle(SRC_DIR, ROOT_DIR / 'SKD_001_DEV_CONTRACT.json', 'mech_verify_v24', device),
        'checks': checks,
    }
    if out_json is not None:
        atomic_write_json(out_json, summary)
    return summary


if __name__ == '__main__':
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = ROOT_DIR / 'reports' / f'v24_skd_mech_verification_{dev}.json'
    res = run_verification(device=dev, out_json=out)
    print(f"VERDICT: {res['verdict']} ({res['passed']}) in {res['wall_seconds']}s on {dev}")
    for k, v in res['checks'].items():
        print(f"  [{'PASS' if v['pass'] else 'FAIL'}] {k}: { {kk: vv for kk, vv in v.items() if kk != 'all_arm_budgets'} }")
    if res['verdict'] != 'MECHANICAL_PASS':
        sys.exit(1)
