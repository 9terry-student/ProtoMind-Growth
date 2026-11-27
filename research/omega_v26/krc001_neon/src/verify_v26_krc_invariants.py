"""OMEGA v2.6-KRC Essential 10-Point Scientific Invariant Verification (CPU-Only)."""
from __future__ import annotations

import copy
import inspect
import pathlib
import sys
import time
from typing import Any, Dict

import numpy as np
import torch

SRC_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from envs_v26_krc import KRCWorld, OBS_DIM, collect_batch_episodes
from infra_v26 import atomic_write_json, compute_provenance_bundle, load_verified_cached_result
from krc_interventions_v26 import run_child_creation_causal_test, run_krc_probe_intervention
from omega_v26_krc_core import (
    ENGINE_ID,
    FunctionalRevision,
    MAX_DAG_DEPTH,
    OmegaV26KRCModel,
    TRACE_DIM,
    collect_policy_episodes_v26,
    compute_non_copy_novelty,
    make_arm_config,
)


def run_invariants() -> Dict[str, Any]:
    t0 = time.perf_counter()
    checks: Dict[str, Any] = {}

    # I1: Zero-parent exact no-op
    m1 = OmegaV26KRCModel(make_arm_config('KRC_Unified'), root_seed=91001)
    r1 = run_krc_probe_intervention(m1, 'K1_target_matched_C1234', 91001, n_probe_blocks=4, n_train_eps=2, n_eval_eps=2, steps=16)
    d_nb = abs(r1['modes']['Normal']['AUC_learn'] - r1['modes']['Knowledge_Blocked']['AUC_learn'])
    d_ns = abs(r1['modes']['Normal']['AUC_learn'] - r1['modes']['ConstNorm_Sham']['AUC_learn'])
    h_eq = (r1['modes']['Normal']['post_probe_param_hash'] == r1['modes']['Knowledge_Blocked']['post_probe_param_hash'] == r1['modes']['ConstNorm_Sham']['post_probe_param_hash'])
    checks['I1_zero_parent_exact_noop'] = {'pass': (d_nb == 0.0 and d_ns == 0.0 and h_eq), 'diff_nb': d_nb, 'diff_ns': d_ns, 'hash_eq': h_eq}

    # I2: ACTUAL Functional Parent Invocation + Non-Zero Gradient Flow into Child Parent-Composition Weights!
    m2 = OmegaV26KRCModel(make_arm_config('KRC_Unified'), root_seed=91001)
    b_ev = collect_batch_episodes('K1_target_matched_C1234', 91001, 201, 0, n_episodes=3, steps=20)
    p1 = FunctionalRevision(TRACE_DIM, OBS_DIM)
    with torch.no_grad():
        p1.F_out.weight.normal_(0.0, 0.5)
        p1.ctx_fc2.bias.fill_(1.2)
    p1.concept_id, p1.rev_num, p1.dag_depth, p1.status = 1, 1, 0, 'CERTIFIED'
    m2.certified_archive[(1, 1)] = p1
    _, _, x_tr = m2.encode_sequence(b_ev['obs'], b_ev['act'])
    cache_a = m2.eval_archived_dag(x_tr)
    pb_a = m2._assemble_parent_bus(x_tr, [(1, 1)], cache_a)

    child = FunctionalRevision(TRACE_DIM, OBS_DIM)
    with torch.no_grad():
        child.F_out.weight.normal_(0.0, 0.3)
    _, _, F_with_par = child.forward_rev(x_tr, pb_a)
    _, _, F_no_par = child.forward_rev(x_tr, None)
    par_effect = float((F_with_par - F_no_par).abs().max().item())
    # Backprop check into par_fc & par_a & par_pair!
    loss_i2 = ((F_with_par - b_ev['obs'][:, 1:, :]) ** 2).mean()
    loss_i2.backward()
    grad_par = max(float(child.par_fc.weight.grad.abs().max().item()), float(child.par_a.weight.grad.abs().max().item()), float(child.par_pair.weight.grad.abs().max().item()))
    checks['I2_actual_parent_call_and_child_grad'] = {
        'pass': (par_effect > 1e-3 and grad_par > 1e-4),
        'parent_functional_effect_max': round(par_effect, 6),
        'child_parent_branch_grad_max': round(grad_par, 6),
    }

    # I3: Recursive Multi-Depth Witness 0.0 Drift even AFTER parent branches to rev_num=2 & GRU updates!
    m3 = copy.deepcopy(m2)
    child_c = copy.deepcopy(child)
    child_c.concept_id, child_c.rev_num, child_c.dag_depth, child_c.parent_revs, child_c.status = 2, 1, 1, [(1, 1)], 'CERTIFIED'
    with torch.no_grad():
        child_c.record_witness(x_tr, pb_a)
    for p in child_c.parameters():
        p.requires_grad_(False)
    m3.certified_archive[(2, 1)] = child_c
    # Now branch parent (1, 1) -> new revision (1, 2) with totally different weights AND update GRU 4 blocks!
    p1_rev2 = copy.deepcopy(p1)
    with torch.no_grad():
        p1_rev2.F_out.weight.mul_(-2.5)
    p1_rev2.rev_num = 2
    m3.certified_archive[(1, 2)] = p1_rev2
    for b in range(4):
        tb = collect_batch_episodes('E1_dense_monolithic', 91001, 101, b, n_episodes=3, steps=20)
        vb = collect_batch_episodes('E1_dense_monolithic', 91001, 151, b, n_episodes=2, steps=20)
        m3.train_lifetime_block(tb['obs'], tb['act'], vb['obs'], vb['act'])
    acc3 = m3.get_resource_accounting()
    checks['I3_recursive_depth1_witness_zero_drift_after_parent_branch'] = {
        'pass': (acc3['max_certified_witness_drift'] == 0.0 and (1, 1) in m3.certified_archive and (1, 2) in m3.certified_archive),
        'max_witness_drift': acc3['max_certified_witness_drift'],
    }

    # I4: Non-Copy Novelty Gate (Linear copy -> ~0.0 rejected; Nonlinear bilinear product -> >0.25 accepted!)
    torch.manual_seed(7)
    u1 = torch.randn(128, OBS_DIM)
    u2 = torch.randn(128, OBS_DIM)
    lin_copy = 0.7 * u1 - 0.4 * u2
    nonlin_new = torch.sin(1.8 * u1 * u2) + 0.5 * (u1 ** 2 - u2 ** 2)
    nov_copy = compute_non_copy_novelty([u1, u2], lin_copy)
    nov_new = compute_non_copy_novelty([u1, u2], nonlin_new)
    checks['I4_non_copy_novelty_gate'] = {
        'pass': (nov_copy < 0.05 and nov_new >= 0.30),
        'linear_copy_novelty': round(nov_copy, 6),
        'nonlinear_new_novelty': round(nov_new, 6),
    }

    # I5: ConstNorm Sham Zero Norm-vs-Context Leakage & Corrupted Parent Difference
    with torch.no_grad():
        pb_real = m3._assemble_parent_bus(x_tr, [(1, 1)], m3.eval_archived_dag(x_tr), override_mode='Real_Parents')
        pb_sham = m3._assemble_parent_bus(x_tr, [(1, 1)], m3.eval_archived_dag(x_tr), override_mode='ConstNorm_Sham_Parents', sham_seed=55)
        pb_corr = m3._assemble_parent_bus(x_tr, [(1, 1)], m3.eval_archived_dag(x_tr), override_mode='Corrupted_Parents')
        c_p1 = m3.certified_archive[(1, 1)].forward_rev(x_tr)[0].reshape(-1).numpy()
        n_shm = pb_sham[..., :16].norm(dim=-1).reshape(-1).numpy()
        corr_norm = abs(float(np.corrcoef(c_p1, n_shm)[0, 1])) if (np.std(n_shm) > 1e-6 and np.std(c_p1) > 1e-6) else 0.0
        corr_diff = float((pb_real - pb_corr).abs().mean().item())
    checks['I5_constnorm_sham_and_corrupted_parent_isolation'] = {
        'pass': (corr_norm < 1e-5 and corr_diff > 0.05),
        'sham_norm_corr_with_ctx': round(corr_norm, 8),
        'corrupted_parent_diff': round(corr_diff, 6),
    }

    # I6: DAG Acyclicity & Bounded Depth (<= MAX_DAG_DEPTH=2)
    m6 = copy.deepcopy(m3)
    d2_rev = copy.deepcopy(child_c)
    d2_rev.concept_id, d2_rev.rev_num, d2_rev.dag_depth, d2_rev.parent_revs = 3, 1, 2, [(2, 1)]
    m6.certified_archive[(3, 1)] = d2_rev
    # Selecting parents MUST skip depth==2 revision (3, 1) so no depth>=3 cycle/explosion can form!
    pkeys_sel, sel_depth = m6._select_parents_autonomously(x_tr, b_ev['obs'][:, 1:, :])
    checks['I6_dag_acyclicity_and_depth_bound'] = {
        'pass': ((3, 1) not in pkeys_sel and sel_depth <= MAX_DAG_DEPTH),
        'selected_parents': pkeys_sel,
        'resulting_depth': sel_depth,
    }

    # I7: Train x Eval Separation & Restored Half-1 Exact Parity
    r7 = run_krc_probe_intervention(m3, 'K1_target_matched_C1234', 91002, n_probe_blocks=4, n_train_eps=2, n_eval_eps=2, steps=16)
    checks['I7_train_eval_separation_and_restored_parity'] = {
        'pass': (r7['b0_diff_blk'] == 0.0 and r7['b0_diff_shm'] == 0.0 and r7['restored_half1_max_diff'] == 0.0 and 'delta_med_off_eval' in r7),
        'b0_diff_blk': r7['b0_diff_blk'],
        'restored_half1_max_diff': r7['restored_half1_max_diff'],
    }

    # I8: Endogenous Inquiry Zero-Schedule Check + Anti-Noisy-TV + Separate Cost Accounting
    sel_src = inspect.getsource(OmegaV26KRCModel.select_endogenous_inquiry_action)
    endo_branch_src = sel_src.rsplit('else:', 1)[1]
    endo_code_only = '\n'.join(ln.split('#', 1)[0] for ln in endo_branch_src.splitlines())
    has_block_schedule = ('block_count' in endo_code_only)
    m8 = OmegaV26KRCModel(make_arm_config('KRC_Unified'), root_seed=91001)
    for b in range(6):
        tb = collect_batch_episodes('E7_action_disambig', 91001, 101, b, n_episodes=4, steps=24, action_override_mode='random_budget')
        vb = collect_batch_episodes('E7_action_disambig', 91001, 151, b, n_episodes=2, steps=24, action_override_mode='random_budget')
        m8.train_lifetime_block(tb['obs'], tb['act'], vb['obs'], vb['act'])
    ep8 = collect_policy_episodes_v26(m8, 'E7_action_disambig', 91001, 501, 7, n_episodes=4, steps=24, policy='KRC_Endogenous_Inquiry')
    acc8 = m8.get_resource_accounting()
    checks['I8_endogenous_inquiry_zero_schedule_and_anti_noisy_tv'] = {
        'pass': ((not has_block_schedule) and ep8['decoy_rate'] < 0.25 and ep8['probe_rate'] > 0.50 and acc8['cand_eval_flops_est'] > 0),
        'zero_block_schedule_in_endogenous_branch': (not has_block_schedule),
        'decoy_rate': round(ep8['decoy_rate'], 4),
        'probe_rate': round(ep8['probe_rate'], 4),
        'dominant_goal': ep8['dominant_goal'],
        'cand_eval_mflops': round(acc8['cand_eval_flops_est'] / 1e6, 3),
    }

    # I9: Null Pure Noise Zero Certification & Cold-Start Info Boundary
    m9 = OmegaV26KRCModel(make_arm_config('KRC_Unified'), root_seed=91001)
    for b in range(10):
        tb = collect_batch_episodes('E5_null_noise', 91001, 101, b, n_episodes=3, steps=24)
        vb = collect_batch_episodes('E5_null_noise', 91001, 151, b, n_episodes=2, steps=24)
        m9.train_lifetime_block(tb['obs'], tb['act'], vb['obs'], vb['act'])
    acc9 = m9.get_resource_accounting()
    checks['I9_null_zero_cert_and_cold_start_boundary'] = {
        'pass': (acc9['n_certified_archive_total'] == 0),
        'n_certified_archive_total': acc9['n_certified_archive_total'],
    }

    # I10: Fail-Closed Provenance & 4-Gen Locked Confirmation Guards
    tmp_p = ROOT_DIR / 'reports' / '_tmp_v26_prov.json'
    prov_ok = compute_provenance_bundle(SRC_DIR, ROOT_DIR / 'KRC_001_DEV_CONTRACT.json', 'inv_v26')
    atomic_write_json(tmp_p, {'provenance': prov_ok})
    ok1 = load_verified_cached_result(tmp_p, prov_ok, allow_reuse=True) is not None
    p_bad = dict(prov_ok); p_bad['core_sha256'] = 'a' * 64
    ok2 = load_verified_cached_result(tmp_p, p_bad, allow_reuse=True) is None
    tmp_p.unlink(missing_ok=True)
    guard_ok = True
    for fam, rt in [('K1_chain_confirm', 91001), ('K2_closed_loop_confirm', 91001), ('E5_null_noise', 92001), ('E5_null_noise', 82001), ('E5_null_noise', 72001), ('E5_null_noise', 62001)]:
        try:
            KRCWorld(fam, rt, allow_confirm=False)
            guard_ok = False
        except AssertionError:
            pass
    checks['I10_fail_closed_provenance_and_4gen_confirm_guards'] = {'pass': (ok1 and ok2 and guard_ok)}

    n_pass = sum(1 for v in checks.values() if v['pass'])
    summary = {
        'engine_id': ENGINE_ID,
        'verdict': 'MECHANICAL_PASS' if n_pass == len(checks) else 'MECHANICAL_FAIL',
        'passed': f'{n_pass}/{len(checks)}',
        'wall_seconds': round(time.perf_counter() - t0, 2),
        'provenance': compute_provenance_bundle(SRC_DIR, ROOT_DIR / 'KRC_001_DEV_CONTRACT.json', 'invariants_v26'),
        'checks': checks,
    }
    atomic_write_json(ROOT_DIR / 'reports' / 'v26_krc_invariants_cpu.json', summary)
    return summary


if __name__ == '__main__':
    res = run_invariants()
    print(f"VERDICT: {res['verdict']} ({res['passed']}) in {res['wall_seconds']}s on cpu")
    for k, v in res['checks'].items():
        print(f"  [{'PASS' if v['pass'] else 'FAIL'}] {k}: {v}")
    if res['verdict'] != 'MECHANICAL_PASS':
        sys.exit(1)
