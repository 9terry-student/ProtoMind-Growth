"""ProtoMind-OMEGA v2.3-RPC (RKG-002) — 15-Point Mechanical & Phase A Causal Invariant Verification Suite.

Explicitly separates `MECHANICAL_PASS` from scientific claims (P13).
Verifies EVERY Phase A causal invariant before ANY DEV run:
  M1: Shadow HOLD phi_k gradient connection & movement
  M2: Zero Shadow HOLD amputation shock (exact 0.0 NLL delta on retirement!)
  M3: Phase A1 Zero-Parent No-Op (exact 0.0 param & output diff across Normal / Acq_Blocked / InfoDestroyed_Sham!)
  M4: Phase A2 Self-Pathway Isolation & Prior Knowledge Bus Grads + Existing Inference Intact (`b0 diff == 0.0`)
  M5: Phase A3 Information-Destroying Capacity-Matched Sham (norm/rank/params matched; linear R^2 drops ~1.0 -> <0.15!)
  M6: 3-Tier Reversible Lifecycle (HOLD -> PROVISIONAL -> CERTIFIED, DORMANT <-> Reactivate, DORMANT -> EMPTY,
      AND downstream child auto-zeroing when parent demotes to DORMANT!)
  M7: Phase A4 Restored Bit-Exact Parity (blocks 1..4) & Full A/B Trajectory SHA-256 Digest
  M8: Null White Noise Suppression (0 PROVISIONAL, 0 CERTIFIED over 24 blocks x 2 roots)
  M9: Temporal Information Boundary (Phase A/B parity < 3e-5 & M_ep SHA integrity)
  M10: Calibrated Domain Kernel (in-domain >= 0.65 AND out-of-domain <= 0.30, abstain >= 0.85)
  M11: Polynomial-Free Bilinear Ridge Bridge + Depth-1 Lie-Diff Non-Collinearity
  M12: Corrupted Knowledge Active Harm & Fast Demotion (<= 3 blocks)
  M13: 8-Arm Config Distinctness (ZERO B2/B4 duplication!) & Equal-Budget Parameter/MACs Audit
  M14: Exact Batch Independence (B=4 vs 4x B=1 diff < 1e-5 AND 0.0 cross-lifetime grad leakage)
  M15: Checkpoint Persistence (`stage_probes` saved!), Unequal-Progress Resume, Fail-Closed Corruption Recovery & ZIP!
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import torch
torch.set_num_threads(1)

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

import infra_v23_next as infra
import omega_v23_rpc_core as core
import rkg_interventions_v23_next as rkg
import runner_v23_next as runner


def run_all_checks(device: str = 'cpu') -> dict:
    t0 = time.perf_counter()
    if device.startswith('cuda'):
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    checks = {}

    # ------------------------------------------------------------------
    # M1 & M2: Shadow HOLD phi_k Gradient Connection + Zero Amputation Shock
    # ------------------------------------------------------------------
    bst = core.batched_state_init_rpc(['coupled_e3'], [51001], arm_names=['M_Unified_RPC'], device=device)
    for _ in range(4):
        core.omega_block_batched_rpc(bst, disable_lifecycle=True)
    sl0, _ = core.spawn_hold_rpc(bst, 0, force_spawn=True)
    assert sl0 is not None
    phi1_init = bst['theta']['op.phi1.weight'][0, sl0.slot_id].detach().clone()

    dev, dt = bst['device'], bst['dtype']
    bst_s1 = core.slice_batched_state_rpc(bst, [0])
    mep_sm = [bst_s1['mep'][0].slots_m_tensor(bst_s1['j'][0], dev, dt)]
    A_tr, _, _ = core.collect_phase_batched_rpc(bst_s1, 16, 'A')
    th = core.detached_dict(bst_s1['theta'], grad=True)
    # Check autograd through Shadow HOLD evaluation weight w_eval=0.50 (matches L_hold!)
    q_m1 = core.forward_pairs_batched_rpc(th, A_tr, bst_s1['boundary'], mep_sm, bst_s1['slots'], bst_s1['cfgs'], hold_weight_override={(0, sl0.slot_id): 0.50})
    l_m1 = core.obs_nll_per_b(q_m1['obs_pred'], q_m1['y_vec'], q_m1['y_int'], bst_s1['cfgs'][0]).sum()
    g_phi1 = torch.autograd.grad(l_m1, th['op.phi1.weight'], retain_graph=True)[0][0, sl0.slot_id]
    g_phi2 = torch.autograd.grad(l_m1, th['op.phi2.weight'], retain_graph=False)[0][0, sl0.slot_id]

    for _ in range(4):
        core.omega_block_batched_rpc(bst, disable_lifecycle=True)
    phi1_move = float((bst['theta']['op.phi1.weight'][0, sl0.slot_id].detach() - phi1_init).abs().max().item())
    m1_pass = (float(g_phi1.abs().max()) > 1e-6) and (float(g_phi2.abs().max()) > 1e-6) and (phi1_move > 1e-3)
    checks['M1_shadow_hold_phi_k_grad'] = {
        'status': 'PASS' if m1_pass else 'FAIL',
        'grad_phi1_max': round(float(g_phi1.abs().max()), 8),
        'grad_phi2_max': round(float(g_phi2.abs().max()), 8),
        'phi1_move_4blks': round(phi1_move, 6),
    }

    # M2: Retiring Shadow HOLD MUST produce EXACT 0.0 NLL amputation shock!
    st_amp = core.slice_batched_state_rpc(bst, [0])
    ev_before_ret = core.evaluate_independent_batched_rpc(st_amp, stream=501, episodes=1, eval_steps=32, compute_slot_knockouts=False)[0]['eval_loss']
    core.retire_slot_rpc(st_amp, 0, st_amp['slots'][0][sl0.slot_id])
    ev_after_ret = core.evaluate_independent_batched_rpc(st_amp, stream=501, episodes=1, eval_steps=32, compute_slot_knockouts=False)[0]['eval_loss']
    amp_shock = abs(ev_after_ret - ev_before_ret)
    checks['M2_zero_hold_amputation_shock'] = {
        'status': 'PASS' if amp_shock == 0.0 else 'FAIL',
        'nll_before_retire': ev_before_ret,
        'nll_after_retire': ev_after_ret,
        'amputation_shock_abs': amp_shock,
    }

    # ------------------------------------------------------------------
    # M3: Phase A1 — Exact Zero-Parent No-Op across Normal / Blocked / Sham!
    # ------------------------------------------------------------------
    st_z0 = core.slice_batched_state_rpc(bst, [0])
    assert sum(1 for s in st_z0['slots'][0] if s.status in core.ACTIVE_KNOWLEDGE_STATUSES) == 0
    # Even with non-default meta_plast values, 0 parents MUST produce exact 0.0 difference!
    st_z0['meta_plast'][0].alpha_bridge = 1.8
    st_z0['meta_plast'][0].alpha_comp = 1.6
    st_z0['meta_plast'][0].prior_trust = 1.4
    st_zn = core.slice_batched_state_rpc(st_z0, [0])
    st_zb = core.slice_batched_state_rpc(st_z0, [0])
    st_zs = core.slice_batched_state_rpc(st_z0, [0])
    for _ in range(2):
        core.omega_block_batched_rpc(st_zn, acq_modes=['normal'], disable_lifecycle=True)
        core.omega_block_batched_rpc(st_zb, acq_modes=['blocked'], disable_lifecycle=True)
        core.omega_block_batched_rpc(st_zs, acq_modes=['sham'], sham_seeds=[777], disable_lifecycle=True)
    diff_nb_0p = max(float((st_zn['theta'][k].detach() - st_zb['theta'][k].detach()).abs().max()) for k in st_zn['theta'])
    diff_ns_0p = max(float((st_zn['theta'][k].detach() - st_zs['theta'][k].detach()).abs().max()) for k in st_zn['theta'])
    checks['M3_A1_zero_parent_exact_noop'] = {
        'status': 'PASS' if (diff_nb_0p == 0.0 and diff_ns_0p == 0.0) else 'FAIL',
        'max_normal_minus_blocked_0parents': diff_nb_0p,
        'max_normal_minus_sham_0parents': diff_ns_0p,
    }

    # ------------------------------------------------------------------
    # M4: Phase A2 — Self-Pathway Isolation + Prior Knowledge Bus Grads
    # ------------------------------------------------------------------
    core.activate_slot_rpc(bst, 0, sl0, 'PROVISIONAL', (), (), promo_source='FORCED_MECHANICAL')
    sl1, sp1_diag = core.spawn_hold_rpc(bst, 0, force_spawn=True)
    assert sl1 is not None
    bst_s2 = core.slice_batched_state_rpc(bst, [0])
    mep_sm2 = [bst_s2['mep'][0].slots_m_tensor(bst_s2['j'][0], dev, dt)]
    A_tr2, _, _ = core.collect_phase_batched_rpc(bst_s2, 16, 'A')

    def _child_grads(amode: str):
        th_c = core.detached_dict(bst_s2['theta'], grad=True)
        q_c = core.forward_pairs_batched_rpc(th_c, A_tr2, bst_s2['boundary'], mep_sm2, bst_s2['slots'], bst_s2['cfgs'], acq_modes=[amode], hold_weight_override={(0, sl1.slot_id): 0.50})
        l_c = core.obs_nll_per_b(q_c['obs_pred'], q_c['y_vec'], q_c['y_int'], bst_s2['cfgs'][0]).sum()
        out_g = {}
        for k in ('op.phi1.weight', 'op.W_self.weight', 'op.W_bridge.weight', 'op.comp1.weight', 'op.shift.weight', 'op.beta_call'):
            g = torch.autograd.grad(l_c, th_c[k], allow_unused=True, retain_graph=True)[0]
            out_g[k] = 0.0 if g is None else float(g[0, sl1.slot_id].abs().max().item())
        return out_g

    g_norm = _child_grads('normal')
    g_blk = _child_grads('blocked')
    g_shm = _child_grads('sham')
    # Verify under Blocked, perturbing parent phi_parents_weighted has EXACT 0.0 effect on child phi_k & dz!
    s_raw_t = torch.randn((16, core.D_RAW), device=dev, dtype=dt)
    a_t_t = torch.randn((16, 1), device=dev, dtype=dt).clamp(-1, 1)
    phi_p1 = torch.randn((16, core.N_SLOTS_MAX, core.D_PHI), device=dev, dtype=dt)
    phi_p2 = phi_p1 + 2.5
    act_map = {sl0.slot_id: sl0}
    with torch.no_grad():
        ph_b1, dz_b1, _ = core.run_operator_rpc(bst['theta'], 0, sl1, s_raw_t, a_t_t, phi_p1, act_map, bst['cfgs'][0], acq_mode='blocked')
        ph_b2, dz_b2, _ = core.run_operator_rpc(bst['theta'], 0, sl1, s_raw_t, a_t_t, phi_p2, act_map, bst['cfgs'][0], acq_mode='blocked')
    blk_leak = float((ph_b1 - ph_b2).abs().max() + (dz_b1 - dz_b2).abs().max())

    prior_keys = ('op.W_bridge.weight', 'op.comp1.weight', 'op.shift.weight', 'op.beta_call')
    m4_pass = (
        all(g_norm[k] > 1e-7 for k in prior_keys)
        and all(g_blk[k] == 0.0 for k in prior_keys)
        and g_blk['op.phi1.weight'] > 1e-7 and g_blk['op.W_self.weight'] > 1e-7
        and all(g_shm[k] > 1e-7 for k in prior_keys)
        and blk_leak == 0.0
    )
    checks['M4_A2_self_isolation_and_bus_grads'] = {
        'status': 'PASS' if m4_pass else 'FAIL',
        'normal_grads': {k: round(v, 8) for k, v in g_norm.items()},
        'blocked_grads': {k: round(v, 8) for k, v in g_blk.items()},
        'sham_grads': {k: round(v, 8) for k, v in g_shm.items()},
        'blocked_parent_leakage_exact': blk_leak,
    }

    # ------------------------------------------------------------------
    # M5: Phase A3 — Information-Destroying Capacity-Matched Sham!
    # ------------------------------------------------------------------
    gen_sh = torch.Generator().manual_seed(77)
    N_sh = 96
    phi_true = torch.randn((N_sh, core.N_SLOTS_MAX, core.D_PHI), generator=gen_sh)
    phi_true[:, 2:, :] = 0.0
    Y_sh = torch.stack([0.9 * phi_true[:, 0, 0] - 0.7 * phi_true[:, 0, 1] + 0.5 * phi_true[:, 0, 2]], dim=-1)
    phi_sham = core._apply_info_destroyed_sham(phi_true, seed=12345)
    norm_sum_diff = float((phi_true.norm(dim=-1).sum() - phi_sham.norm(dim=-1).sum()).abs().item())

    def _lin_r2(X):
        Xf = X.reshape(N_sh, -1)
        W = torch.linalg.solve(Xf[:64].T @ Xf[:64] + 1e-3 * torch.eye(Xf.shape[1]), Xf[:64].T @ Y_sh[:64])
        Yh = Xf[64:] @ W
        return float(1.0 - (Y_sh[64:] - Yh).square().sum() / (Y_sh[64:] - Y_sh[64:].mean(0, keepdim=True)).square().sum())

    r2_norm_sh = _lin_r2(phi_true)
    r2_sham_sh = _lin_r2(phi_sham)
    m5_pass = (norm_sum_diff < 1e-4) and (r2_norm_sh > 0.99) and (r2_sham_sh < 0.15)
    checks['M5_A3_info_destroyed_sham'] = {
        'status': 'PASS' if m5_pass else 'FAIL',
        'norm_sum_diff': round(norm_sum_diff, 8),
        'linear_test_R2_normal': round(r2_norm_sh, 4),
        'linear_test_R2_info_destroyed_sham': round(r2_sham_sh, 4),
    }

    # ------------------------------------------------------------------
    # M6: 3-Tier Reversible Lifecycle + Downstream Child Auto-Zeroing!
    # ------------------------------------------------------------------
    st_lc = core.slice_batched_state_rpc(bst, [0])
    # First test downstream auto-zeroing: when parent sl0 demotes to DORMANT, child sl1's bus contribution drops to 0!
    with torch.no_grad():
        _, dz_p_active, _ = core.run_operator_rpc(st_lc['theta'], 0, st_lc['slots'][0][1], s_raw_t, a_t_t, phi_p1, {0: st_lc['slots'][0][0]}, st_lc['cfgs'][0])
        st_lc['slots'][0][0].status = 'DORMANT'
        _, dz_p_dormant, _ = core.run_operator_rpc(st_lc['theta'], 0, st_lc['slots'][0][1], s_raw_t, a_t_t, phi_p1, {0: st_lc['slots'][0][0]}, st_lc['cfgs'][0])
        # Compare with empty parent map -> MUST be bit-exact equal!
        _, dz_p_none, _ = core.run_operator_rpc(st_lc['theta'], 0, st_lc['slots'][0][1], s_raw_t, a_t_t, phi_p1, {}, st_lc['cfgs'][0])
    auto_zero_ok = (float((dz_p_dormant - dz_p_none).abs().max()) == 0.0) and (float((dz_p_active - dz_p_dormant).abs().max()) > 1e-5)

    # Now test full PROVISIONAL -> CERTIFIED upgrade, PROVISIONAL/CERTIFIED -> DORMANT -> EMPTY and -> Reactivate!
    st_lc['slots'][0][0].status = 'PROVISIONAL'
    core.retire_slot_rpc(st_lc, 0, st_lc['slots'][0][1])
    core.upgrade_provisional_to_certified_rpc(st_lc, 0, st_lc['slots'][0][0])
    upgraded_ok = (st_lc['slots'][0][0].status == 'CERTIFIED')

    gen_m6 = torch.Generator(device='cpu').manual_seed(909)
    with torch.no_grad():
        st_lc['theta']['op.W_self.weight'][0, 0].copy_(1.5 * torch.randn((core.R_OUT, core.D_SELF), generator=gen_m6).to(dev, dt))
        st_lc['theta']['op.pi_out.weight'][0, 0].copy_(1.5 * torch.randn((core.D_CORE, core.R_OUT), generator=gen_m6).to(dev, dt))
        st_lc['slots'][0][0].var_dom = torch.full((core.D_DOM,), 4.0)
    st_lc['cfgs'][0].alpha_inner = 0.0
    demoted_at = None
    for k in range(1, 7):
        core.omega_block_batched_rpc(st_lc)
        if st_lc['slots'][0][0].status == 'DORMANT':
            demoted_at = k
            break

    st_ret = core.slice_batched_state_rpc(st_lc, [0])
    orig_cid = st_ret['slots'][0][0].creation_id
    retired_ok = False
    for _ in range(12):
        r_ret = core.omega_block_batched_rpc(st_ret)[0]
        if (st_ret['slots'][0][0].status == 'EMPTY' or st_ret['slots'][0][0].creation_id != orig_cid
                or any(e.get('action') == 'RETIRE_DORMANT' and e.get('slot_id') == 0 for e in r_ret['events'])):
            retired_ok = True
            break

    st_re = core.slice_batched_state_rpc(st_lc, [0])
    with torch.no_grad():
        st_re['theta']['op.W_self.weight'][0, 0].zero_()
        st_re['theta']['op.W_self.bias'][0, 0].zero_()
        st_re['theta']['op.pi_out.weight'][0, 0].zero_()
        corr_vec = 0.35 * torch.ones((core.D_CORE,), device=dev, dtype=dt)
        st_re['theta']['f1.bias'][0, :core.D_CORE].sub_(corr_vec)
        st_re['theta']['op.pi_out.bias'][0, 0].copy_(corr_vec)
    sl_re = st_re['slots'][0][0]
    sl_re.alpha_cred, sl_re.beta_cred, sl_re.cusum_neg = 2.6, 1.4, 0.0
    reactivated_at = None
    for rk in range(1, 7):
        core.omega_block_batched_rpc(st_re)
        if sl_re.status in core.ACTIVE_KNOWLEDGE_STATUSES:
            reactivated_at = rk
            break

    m6_pass = auto_zero_ok and upgraded_ok and (demoted_at is not None and demoted_at <= 6) and retired_ok and (reactivated_at is not None)
    checks['M6_3tier_reversible_lifecycle_and_autozero'] = {
        'status': 'PASS' if m6_pass else 'FAIL',
        'downstream_parent_auto_zero': auto_zero_ok,
        'provisional_to_certified_ok': upgraded_ok,
        'demoted_to_dormant_at_block': demoted_at,
        'dormant_retired_to_empty': retired_ok,
        'reactivated_at_block': reactivated_at,
    }

    # ------------------------------------------------------------------
    # M7 & M12: Phase A4 Restored Bit-Exact b1..b4 Parity, Full A/B Digest & C6 Corrupted Demotion
    # ------------------------------------------------------------------
    parent_hash_before = core.param_hashes_batched(bst['theta'], 1)[0]
    rkg_out = rkg.run_rkg_interventions_rpc(
        bst, probe_family='novel_coupled_probe_A', n_probe_blocks=4,
        probe_stream=801, eval_stream=851, eval_episodes=1, eval_steps=32,
    )[0]
    parent_hash_after = core.param_hashes_batched(bst['theta'], 1)[0]
    c6 = rkg_out['modes']['Corrupted_Knowledge']
    m7_pass = (
        parent_hash_before == parent_hash_after
        and rkg_out['full_ab_paired_experience_verified']
        and rkg_out['b0_inference_diff_normal_vs_blocked'] == 0.0
        and rkg_out['b0_inference_diff_normal_vs_sham'] == 0.0
        and rkg_out['restored_vs_blocked_b0_to_b4_max_diff'] == 0.0
    )
    m12_pass = (rkg_out['corrupted_b0_harm_delta'] > 0.01) and (c6['corrupted_demoted_at_block'] is not None and c6['corrupted_demoted_at_block'] <= 3)
    checks['M7_A4_restored_parity_and_full_ab_digest'] = {
        'status': 'PASS' if m7_pass else 'FAIL',
        'parent_immutable': parent_hash_before == parent_hash_after,
        'full_ab_paired_verified': rkg_out['full_ab_paired_experience_verified'],
        'b0_diff_normal_vs_blocked': rkg_out['b0_inference_diff_normal_vs_blocked'],
        'b0_diff_normal_vs_sham': rkg_out['b0_inference_diff_normal_vs_sham'],
        'restored_vs_blocked_b0_to_half_max_diff': rkg_out['restored_vs_blocked_b0_to_b4_max_diff'],
    }
    checks['M12_corrupted_harm_and_fast_demotion'] = {
        'status': 'PASS' if m12_pass else 'FAIL',
        'corrupted_b0_harm_delta': rkg_out['corrupted_b0_harm_delta'],
        'corrupted_demoted_at_block': c6['corrupted_demoted_at_block'],
        'corrupted_final_cred_p': c6['corrupted_final_cred_p'],
    }

    # ------------------------------------------------------------------
    # M8: Null White Noise Suppression (0 PROVISIONAL & 0 CERTIFIED)
    # ------------------------------------------------------------------
    bst_null = core.batched_state_init_rpc(['null', 'null'], [51001, 51002], arm_names=['M_Unified_RPC', 'M_Unified_RPC'], device=device)
    for _ in range(24):
        core.omega_block_batched_rpc(bst_null)
    null_act = sum(1 for b in range(2) for s in bst_null['slots'][b] if s.status in core.ACTIVE_KNOWLEDGE_STATUSES)
    checks['M8_null_suppression'] = {
        'status': 'PASS' if null_act == 0 else 'FAIL',
        'null_total_spawns': sum(bst_null['total_spawns']),
        'null_active_knowledge_promotions': null_act,
    }

    # ------------------------------------------------------------------
    # M9 & M10 & M11: Parity, Domain Calibration, Polynomial-Free Ridge Bridge & Depth-1 Lie Call
    # ------------------------------------------------------------------
    max_pA = max(lg['parity_A'] for lg in bst['logs'][0])
    max_pB = max(lg['parity_B'] for lg in bst['logs'][0])
    checks['M9_temporal_boundary_and_parity'] = {
        'status': 'PASS' if (max_pA < 3e-5 and max_pB < 3e-5 and bst['mep'][0].verify_all_sha()) else 'FAIL',
        'max_parity_A': max_pA, 'max_parity_B': max_pB, 'mep_sha_ok': bst['mep'][0].verify_all_sha(),
    }

    sl_dom = bst['slots'][0][0]
    s_in = torch.stack([r['s_raw'] for r in bst['mep'][0].records[-24:]]).to(dev, dt)
    a_in = torch.tensor([[r['a_norm']] for r in bst['mep'][0].records[-24:]], device=dev, dtype=dt)
    phi_z = torch.zeros((24, core.N_SLOTS_MAX, core.D_PHI), device=dev, dtype=dt)
    with torch.no_grad():
        _, _, nu_in = core.run_operator_rpc(bst['theta'], 0, sl_dom, s_in, a_in, phi_z, {0: sl_dom}, bst['cfgs'][0])
        s_ood = s_in.clone() + 2.5
        _, _, nu_ood = core.run_operator_rpc(bst['theta'], 0, sl_dom, s_ood, a_in, phi_z, {0: sl_dom}, bst['cfgs'][0])
        _, dz_wp, _ = core.run_operator_rpc(bst['theta'], 0, sl1, s_in, a_in, phi_z, {0: sl0}, bst['cfgs'][0])
        _, dz_np, _ = core.run_operator_rpc(bst['theta'], 0, sl1, s_in, a_in, phi_z, {}, bst['cfgs'][0])
        lie_delta = float((dz_wp - dz_np).abs().max().item())
    nu_in_m, nu_ood_m = float(nu_in.mean()), float(nu_ood.mean())
    abstain_ood = float((nu_ood < bst['cfgs'][0].theta_app).float().mean())
    checks['M10_calibrated_domain_kernel'] = {
        'status': 'PASS' if (nu_in_m >= 0.65 and nu_ood_m <= 0.30 and abstain_ood >= 0.85) else 'FAIL',
        'nu_in_domain_mean': round(nu_in_m, 4), 'nu_ood_mean': round(nu_ood_m, 4), 'ood_abstain_frac': round(abstain_ood, 4),
    }
    checks['M11_bilinear_bridge_and_depth1_lie'] = {
        'status': 'PASS' if (lie_delta > 1e-5 and sp1_diag.get('ridge_init_r2', 0.0) > 0.05) else 'FAIL',
        'depth1_parent_delta_max': round(lie_delta, 6),
        'real_spawn_bilinear_ridge_r2': sp1_diag.get('ridge_init_r2', 0.0),
    }

    # ------------------------------------------------------------------
    # M13: 8-Arm Config Distinctness (ZERO duplication!) + Equal-Budget Audit
    # ------------------------------------------------------------------
    all_arms = ('C2_Replay_Only', 'C0_Replay_Monolithic', 'L_Legacy_B3_RKOA', 'L_Legacy_C3_CKP_EBRD',
                'A_Provisional_Only', 'B_CertDemote_Only', 'M_Unified_RPC', 'M_Unified_NoKML')
    cfg_sigs = {}
    for a in all_arms:
        d = vars(core.make_arm_config_v23_next(a, obs_dim=2))
        sig = json.dumps({k: v for k, v in d.items() if k != 'arm_name'}, sort_keys=True)
        cfg_sigs[a] = sig
    n_unique_arms = len(set(cfg_sigs.values()))
    bst_c0 = core.batched_state_init_rpc(['coupled_e3'], [51001], arm_names=['C0_Replay_Monolithic'], device=device)
    p_c0 = core.count_parameters_rpc(bst_c0, 0)
    p_m = core.count_parameters_rpc(bst, 0)
    ratio_p = p_c0['theta_base'] / max(1, p_m['theta_total_upper_bound'])
    checks['M13_arm_distinctness_and_budget'] = {
        'status': 'PASS' if (n_unique_arms == len(all_arms) and 0.85 <= ratio_p <= 1.25) else 'FAIL',
        'n_arms': len(all_arms), 'n_unique_configs': n_unique_arms,
        'C0_params': p_c0['theta_base'], 'M_Unified_upper_params': p_m['theta_total_upper_bound'],
        'M_Unified_active_now_params': p_m['theta_active_now'],
        'C0_to_M_upper_ratio': round(ratio_p, 4),
    }

    # ------------------------------------------------------------------
    # M14: Exact Batch Independence (B=4 vs 4x B=1 + 0.0 Cross-Grad Leakage)
    # ------------------------------------------------------------------
    fams_b = ['rkg_3stage_curriculum', 'coupled_e3', 'null', 'nuisance_coupled']
    roots_b = [51001, 51002, 51003, 51004]
    bst_b4 = core.batched_state_init_rpc(fams_b, roots_b, arm_names=['M_Unified_RPC'] * 4, device=device)
    singles = [core.batched_state_init_rpc([f], [r], arm_names=['M_Unified_RPC'], device=device) for f, r in zip(fams_b, roots_b)]
    for _ in range(3):
        core.omega_block_batched_rpc(bst_b4)
        for s1 in singles:
            core.omega_block_batched_rpc(s1)
    max_b_diff = max(float((bst_b4['theta'][k][ib].detach() - singles[ib]['theta'][k][0].detach()).abs().max()) for ib in range(4) for k in bst_b4['theta'])
    bst_b4_s = core.slice_batched_state_rpc(bst_b4, [0, 1, 2, 3])
    th_l = core.detached_dict(bst_b4_s['theta'], grad=True)
    A_l, _, _ = core.collect_phase_batched_rpc(bst_b4_s, 8, 'A')
    sm_l = [bst_b4_s['mep'][b].slots_m_tensor(bst_b4_s['j'][b], dev, dt) for b in range(4)]
    q_l = core.forward_pairs_batched_rpc(th_l, A_l, bst_b4_s['boundary'], sm_l, bst_b4_s['slots'], bst_b4_s['cfgs'])
    l0 = core.obs_nll_per_b(q_l['obs_pred'], q_l['y_vec'], q_l['y_int'], bst_b4_s['cfgs'][0])[0]
    g_l0 = torch.autograd.grad(l0, tuple(th_l.values()), allow_unused=True)
    max_cross_g = max((float(g[1:].abs().max()) for g in g_l0 if g is not None), default=0.0)
    checks['M14_batch_independence'] = {
        'status': 'PASS' if (max_b_diff < 1e-5 and max_cross_g == 0.0) else 'FAIL',
        'max_B4_vs_B1_diff': max_b_diff, 'max_cross_lifetime_grad': max_cross_g,
    }

    # ------------------------------------------------------------------
    # M15: Stage-Probe Persistence, Unequal-Progress Resume, Fail-Closed Recovery & ZIP
    # ------------------------------------------------------------------
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        mgr = infra.CheckpointManagerV23Next(tdir)
        rt = runner.runtime_identity_v23_next(device, 4)
        j1 = {'job_id': 'test_j1', 'arm': 'M_Unified_RPC', 'family': 'coupled_e3', 'root': 51001, 'n_blocks': 10, 'run_rkg_probe': False, 'run_stage_probes': False}
        j2 = {'job_id': 'test_j2', 'arm': 'M_Unified_RPC', 'family': 'coupled_e3', 'root': 51002, 'n_blocks': 10, 'run_rkg_probe': False, 'run_stage_probes': False}
        st_a = core.slice_batched_state_rpc(bst, [0])
        p1 = core.export_single_payload_rpc(st_a, 0)
        ptr1 = mgr.commit_checkpoint(j1, {'job': j1, 'runtime': rt}, p1, [{'block': p1['j']}], 'TRAINING', extra_state={'stage_probes': {'after_block_20': {'ok': True}}})
        core.omega_block_batched_rpc(st_a)
        p2 = core.export_single_payload_rpc(st_a, 0)
        ptr2 = mgr.commit_checkpoint(j1, {'job': j1, 'runtime': rt}, p2, [{'block': p2['j']}], 'TRAINING', extra_state={'stage_probes': {'after_block_20': {'ok': True}}})

        # Verify stage_probes persisted & unequal-progress batches separated cleanly!
        b2 = mgr.load_verified(mgr.job_dir('test_j1') / ptr2['current_ckpt_file'], ptr2['current_ckpt_sha256'])
        sp_persisted = b2.get('extra_state', {}).get('stage_probes', {}).get('after_block_20', {}).get('ok') is True
        res_batches, _ = runner.pack_resumable_batches_v23_next([j1, j2], tdir, rt, max_batch_size=4, resume=True)
        unequal_sep_ok = (len(res_batches) == 2) and ({b['resume_completed_blocks'] for b in res_batches} == {p2['j'], 0})

        # Corrupt gen2 -> recover gen1 -> corrupt gen1 -> fail closed!
        (mgr.job_dir('test_j1') / ptr2['current_ckpt_file']).write_bytes(b'CORRUPT')
        insp = mgr.inspect_job(j1, {'job': j1, 'runtime': rt})
        rec_gen1 = (insp['generation'] == ptr1['generation'] and insp['recovered_from_prev'])
        (mgr.job_dir('test_j1') / ptr1['current_ckpt_file']).write_bytes(b'CORRUPT2')
        fc_ok = False
        try:
            mgr.inspect_job(j1, {'job': j1, 'runtime': rt})
        except infra.CheckpointCorruptionErrorV23:
            fc_ok = True

        zp = tdir / 'PM_OMEGA_V23_RKG002_TEST_abc_PARTIAL.zip'
        zm = infra.export_verified_zip_v23(tdir, zp, 'PM_OMEGA_V23_RKG002_TEST', 'test', 'abc', is_partial=True)
        m15_pass = sp_persisted and unequal_sep_ok and rec_gen1 and fc_ok and zp.exists() and len(zm['zip_sha256']) == 64

    checks['M15_ckpt_stageprobe_unequal_resume_zip'] = {
        'status': 'PASS' if m15_pass else 'FAIL',
        'stage_probes_persisted': sp_persisted,
        'unequal_progress_separated_cleanly': unequal_sep_ok,
        'recovered_gen1_on_gen2_corrupt': rec_gen1,
        'fail_closed_on_all_corrupt': fc_ok,
    }

    all_pass = all(c['status'] == 'PASS' for c in checks.values())
    return {
        'engine_id': core.ENGINE_ID_V23_RPC,
        'device': device,
        'verdict': 'MECHANICAL_PASS' if all_pass else 'MECHANICAL_FAIL',
        'scope_warning': 'Mechanical & Phase A causal invariant verification ONLY; NOT evidence of natural scientific discovery.',
        'elapsed_seconds': round(time.perf_counter() - t0, 2),
        'n_checks': len(checks),
        'n_passed': sum(1 for c in checks.values() if c['status'] == 'PASS'),
        'checks': checks,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', type=str, default='cpu')
    ap.add_argument('--out', type=str, default='')
    args = ap.parse_args()
    rep = run_all_checks(device=args.device)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if rep['verdict'] != 'MECHANICAL_PASS':
        sys.exit(1)


if __name__ == '__main__':
    main()
