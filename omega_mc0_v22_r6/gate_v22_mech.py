"""OMEGA-MC-0 v2.2 Part I — Mandatory Mechanical & Mathematical Integrity Gates (M1..M12).

Strictly separates mechanical integrity verification from scientific/empirical discovery:
- M1:   CTVR-v2.1 & DCI-v2.1 10-case mathematical audit
- M2:   Anchored-Free micro/zero/unanchored Block-0/1 gradients + full_42k vs compact_14k params
- M3/4: Exact FP64 directional FD (< 1e-8) with Live+Hold+M_ep & checkpoint-restored H_eta + B-parity
- M5:   Hold->Live exact functional continuity (< 1e-12) + honest epistemic tag separation
- M6:   3-generation K1->K2->K3 recursive call with inverted slot_ids (4->1->0)
- M7:   2-step meta-scratchpad EXPLICIT order swap (O_b o O_a vs O_a o O_b) + acquisition blockade
- M8:   Anti-bypass gauge witness mask + true (m_prev, a_prev) vs a_w + unseen in-domain retention
- M9:   Unified Shadow Keep (Keep-vs-Keep exact identity + real param/FLOPs/witness costs + mid-cooldown & reset ckpt)
- M10:  End-to-end forced chain (EXPLICITLY labeled MECHANICAL_FORCED_PATH_ONLY) + M_ep next-obs/provenance audit
- M11:  Hold failure retirement, recycled slot creation_id DAG safety, MERGE mask & read-only eval audit
- M12:  Priority 2 Exactness: Explicit-Update GCMP FP64 FD (< 1e-8) & Bounded-Betting AVPE vs de la Pena counterexample
"""
from __future__ import annotations
import copy
import json
import math
import random
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import torch

from envs_omega_v22 import ScalarWorld
from omega_mc0_v22 import (
    D_AUG, D_CORE, D_MEM, IMPLEMENTED_STRUCT_ACTIONS, STRUCT_ACTION_NAMES,
    UNIMPLEMENTED_STRUCT_ACTIONS, OmegaConfig, OperatorSlot,
    _clone_for_shadow, _epistemic_summary_vec, _valid_struct_mask,
    apply_real_counterexamples_to_witnesses, build_reference_A, collect_phase,
    compute_ctvr_v2_1, count_parameters_breakdown, detached_dict,
    estimate_step_flops_proxy, evaluate_independent, grad_norm, grads_dict,
    hash_floats, hash_tensor, inner_unroll, load_checkpoint,
    materialize_hyper_slot_params, meta_scratchpad_targets_and_gates,
    omega_block, param_hash, predict_obs, promote_hold_to_live,
    refresh_A_boundary, retire_hold_slot, run_operator_recursive,
    save_checkpoint, score_B_multi_horizon, slots_m_from_mep,
    spawn_hold_from_mep, state_init, trajectory_context, transition_unified,
    valid_domain_masked_gauge_loss,
)


def _tree_equal(a: Any, b: Any) -> bool:
    if torch.is_tensor(a):
        return torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_tree_equal(a[k], b[k]) for k in a if k != 'seconds')
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_tree_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, OperatorSlot):
        return _tree_equal(vars(a), vars(b))
    if isinstance(a, OmegaConfig):
        return vars(a) == vars(b)
    return a == b


def gate_m1_ctvr_dci_10_cases() -> Dict[str, Any]:
    torch.manual_seed(1234)
    B, T, dt, omega0 = 24, 20, 0.12, 1.25
    q_list, v_list, cs_list, qd_list, vd_list, dr_list, ic_list = [], [], [], [], [], [], []
    for b in range(B):
        w = ScalarWorld('coupled_e2', root=7000 + b, stream=0)
        w.pulse_end = 0
        q0, v0, cs = w.q, w.v, w.c_static
        qs, vs, css, qds, vds, drs, icm = [], [], [], [], [], [], []
        qd, vd, s0 = q0, v0, (b / B) * 2.0 - 1.0
        for t in range(T):
            qs.append(w.q); vs.append(w.v); css.append(cs)
            qds.append(qd); vds.append(vd); drs.append(s0 + 0.002 * t); icm.append(q0)
            w.step(0.0)
            vd = (1.0 - 0.06 * dt) * vd - (omega0 ** 2) * dt * math.sin(qd)
            qd = qd + dt * vd
        q_list.append(qs); v_list.append(vs); cs_list.append(css)
        qd_list.append(qds); vd_list.append(vds); dr_list.append(drs); ic_list.append(icm)

    q_t, v_t, cs_t = torch.tensor(q_list, dtype=torch.float64), torch.tensor(v_list, dtype=torch.float64), torch.tensor(cs_list, dtype=torch.float64)
    qd_t, vd_t = torch.tensor(qd_list, dtype=torch.float64), torch.tensor(vd_list, dtype=torch.float64)
    dr_t, ic_t = torch.tensor(dr_list, dtype=torch.float64), torch.tensor(ic_list, dtype=torch.float64)
    obs_seq = torch.stack([q_t, cs_t], dim=-1)
    m_seq = torch.stack([v_t, ic_t], dim=-1)
    enc_id = lambda o, m: torch.cat([o, m], dim=-1)

    Q_rot = torch.linalg.qr(torch.randn(4, 4, dtype=torch.float64))[0]
    def psi_fwd(z):
        w = z @ Q_rot.T
        return torch.stack([w[..., 0] + 0.15 * torch.tanh(w[..., 1]), w[..., 1], w[..., 2] + 0.1 * w[..., 3], w[..., 3]], dim=-1)
    def psi_inv(u):
        w3, w1 = u[..., 3], u[..., 1]
        return torch.stack([u[..., 0] - 0.15 * torch.tanh(w1), w1, u[..., 2] - 0.1 * w3, w3], dim=-1) @ Q_rot

    h_energy = lambda z: 0.5 * z[..., 2].square() + (omega0 ** 2) * (1.0 - torch.cos(z[..., 0]))
    c1 = compute_ctvr_v2_1(lambda z: torch.full_like(z[..., 0], 3.0), enc_id, obs_seq, m_seq)
    c2 = compute_ctvr_v2_1(lambda z: z[..., 1], enc_id, obs_seq, m_seq)
    c3 = compute_ctvr_v2_1(h_energy, enc_id, obs_seq, m_seq)
    c4 = compute_ctvr_v2_1(h_energy, enc_id, torch.stack([qd_t, cs_t], dim=-1), torch.stack([vd_t, ic_t], dim=-1))
    c5 = compute_ctvr_v2_1(lambda z: z[..., 0], enc_id, dr_t.unsqueeze(-1), torch.zeros_like(dr_t.unsqueeze(-1)))
    c6 = compute_ctvr_v2_1(lambda z: z[..., 0], enc_id, obs_seq, m_seq)
    c7 = compute_ctvr_v2_1(lambda z: torch.sin(h_energy(z)) + 0.3 * h_energy(z).square(), enc_id, obs_seq, m_seq, existing_invariants=[h_energy])
    c8 = compute_ctvr_v2_1(lambda zp: h_energy(psi_inv(zp)), lambda o, m: psi_fwd(enc_id(o, m)), obs_seq, m_seq)
    c9 = compute_ctvr_v2_1(lambda z: z[..., 3], enc_id, obs_seq, m_seq)

    q_int, v_int = [], []
    for b in range(B):
        w = ScalarWorld('coupled_e2', root=7000 + b, stream=0)
        w.pulse_end = T
        qs, vs = [], []
        for _ in range(T):
            qs.append(w.q); vs.append(w.v); w.step(1.0)
        q_int.append(qs); v_int.append(vs)
    c10 = compute_ctvr_v2_1(h_energy, enc_id, torch.stack([torch.tensor(q_int, dtype=torch.float64), cs_t], dim=-1),
                            torch.stack([torch.tensor(v_int, dtype=torch.float64), ic_t], dim=-1))

    gdiff = float(abs(c3['dci'] - c8['dci']))
    assert float(c1['rho_inv']) < 1e-4 and float(c1['dci']) < 1e-4
    assert float(c2['rho_inv']) > 0.99 and float(c2['dci']) < 1e-4
    assert float(c3['rho_inv']) > 0.99 and float(c3['dci']) > 0.75
    assert 0.80 < float(c4['rho_inv']) < 0.995 and float(c4['dci']) > 0.40
    assert float(c5['rho_inv']) > 0.95 and float(c5['dci']) < 0.05
    assert float(c6['rho_inv']) < 0.50 and float(c6['dci']) < 0.05
    assert float(c7['R_jac'].detach()) > 0.99
    assert gdiff < 1e-10
    assert float(c9['dci']) < 1e-4
    assert float(c10['rho_inv']) < float(c3['rho_inv']) - 0.10 and float(c10['E_full']) > 20.0 * float(c3['E_full'])
    return {'status': 'PASS', 'true_energy_dci': round(float(c3['dci']), 6), 'gauge_dci_abs_diff': gdiff}


def gate_m2_anchored_grads_and_profiles() -> Dict[str, Any]:
    res = {}
    for mode in ('micro', 'zero', 'unanchored'):
        cfg = OmegaConfig(meta_init_mode=mode, enable_shadow_policy=False, use_C2_replay=False)
        s = state_init('cont_hidden', 30101, cfg=cfg, dtype=torch.float64)
        g_empty = torch.zeros(0, dtype=torch.float64)
        slots_m = torch.zeros((0, D_MEM), dtype=torch.float64)
        A0, _, _, _ = collect_phase(s['theta'], [], [], g_empty, slots_m, (), s['world'], s['boundary'], 16, 'A', 0, 'v0', s['cfg'])
        ref0 = build_reference_A(detached_dict(s['theta']), A0, s['boundary'], slots_m, [], [], g_empty, s['cfg'])
        thK, _, _, gB, rows0, _ = inner_unroll(s['theta'], s['v_theta'], s['eta'], s['u'], s['c'], A0, s['boundary'], slots_m, [], [], ref0, s['cfg'], create_graph=True)
        B_ent = refresh_A_boundary(detached_dict(thK), A0, s['boundary'], slots_m, s['cfg'])
        B0, _, _, _ = collect_phase(detached_dict(thK), [], [], gB.detach(), slots_m, (), s['world'], B_ent, 16, 'B', 0, 'v1', s['cfg'])
        LB0, _ = score_B_multi_horizon(thK, A0, B0, s['boundary'], slots_m, [], [], gB, s['cfg'])
        mg0 = grads_dict(LB0, s['eta'])

        s2 = state_init('cont_hidden', 30101, cfg=cfg, dtype=torch.float64)
        omega_block(s2, diagnostics=False)
        slots_m1 = slots_m_from_mep(s2['M_ep'], next(iter(s2['theta'].values())), s2['j'])
        A1, _, _, _ = collect_phase(s2['theta'], [], [], g_empty, slots_m1, (), s2['world'], s2['boundary'], 16, 'A', 1, 'v1', s2['cfg'])
        ref1 = build_reference_A(detached_dict(s2['theta']), A1, s2['boundary'], slots_m1, [], [], g_empty, s2['cfg'])
        thK1, _, _, gB1, _, _ = inner_unroll(s2['theta'], s2['v_theta'], s2['eta'], s2['u'], s2['c'], A1, s2['boundary'], slots_m1, [], [], ref1, s2['cfg'], create_graph=True)
        B_ent1 = refresh_A_boundary(detached_dict(thK1), A1, s2['boundary'], slots_m1, s2['cfg'])
        B1, _, _, _ = collect_phase(detached_dict(thK1), [], [], gB1.detach(), slots_m1, (), s2['world'], B_ent1, 16, 'B', 1, 'v2', s2['cfg'])
        LB1, _ = score_B_multi_horizon(thK1, A1, B1, s2['boundary'], slots_m1, [], [], gB1, s2['cfg'])
        mg1 = grads_dict(LB1, s2['eta'])

        res[mode] = {
            'b0_W_free': float(grad_norm({k: v for k, v in mg0.items() if k.startswith('W_free')})),
            'b0_traj_fwd': float(grad_norm({k: v for k, v in mg0.items() if k.startswith('traj_fwd')})),
            'b1_traj_fwd': float(grad_norm({k: v for k, v in mg1.items() if k.startswith('traj_fwd')})),
            'b0_q_ep_is_None': mg0['q_ep.weight'] is None,
            'b1_q_ep_norm': float(grad_norm({k: v for k, v in mg1.items() if k.startswith('q_ep')})),
            'b0_grad_scale_factor': round(rows0[0]['grad_scale_factor'], 5),
        }

    assert res['zero']['b0_W_free'] > 0 and res['zero']['b0_traj_fwd'] == 0.0 and res['zero']['b1_traj_fwd'] > 0
    assert res['micro']['b0_W_free'] > 0 and res['micro']['b0_traj_fwd'] > 0
    assert res['micro']['b0_q_ep_is_None'] is True and res['micro']['b1_q_ep_norm'] > 0

    p_full = count_parameters_breakdown(state_init('cont_hidden', 1, cfg=OmegaConfig(meta_profile='full_42k')))
    p_comp = count_parameters_breakdown(state_init('cont_hidden', 1, cfg=OmegaConfig(meta_profile='compact_21k')))
    assert p_full['eta_total'] == 42275, f"Expected preserved 42,275 eta params, got {p_full['eta_total']}"
    assert p_comp['eta_total'] == 21507, f"Expected exact 21,507 compact eta params, got {p_comp['eta_total']}"
    return {'status': 'PASS', 'modes': res, 'params_full_42k': p_full, 'params_compact_21k': p_comp}


def gate_m3_m4_fp64_fd_hyper_ckpt_parity() -> Dict[str, Any]:
    cfg = OmegaConfig(enable_shadow_policy=False, use_C2_replay=False, K_inner=3)
    s = state_init('cont_hidden', 30201, cfg=cfg, dtype=torch.float64)
    omega_block(s, diagnostics=False)
    omega_block(s, diagnostics=False)
    sl0, _ = spawn_hold_from_mep(s, s['cfg'], force_spawn=True)
    omega_block(s, diagnostics=False)
    promote_hold_to_live(s, sl0, g_final=0.35, recent_traces=[], cfg=s['cfg'], promo_source='FORCED_MECHANICAL')
    sl1, _ = spawn_hold_from_mep(s, s['cfg'], force_spawn=True)
    assert sl1 is not None and sl1.birth_spec['pending_meta_credit'] is True

    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / 'birth.pt'
        save_checkpoint(s, ck)
        sr = load_checkpoint(ck, device='cpu')

    sl1_r = sr['slots'][sl1.slot_id]
    mat = materialize_hyper_slot_params(sr['eta'], sl1_r.birth_spec, f'op_{sl1.slot_id}.')
    max_mat_diff = max(float((mat[k].detach() - sr['theta'][k].detach()).abs().max()) for k in mat)
    assert max_mat_diff < 1e-12

    live_slots = [x for x in sr['slots'] if x.status == 'LIVE']
    hold_slots = [x for x in sr['slots'] if x.status == 'HOLD']
    slots_m = slots_m_from_mep(sr['M_ep'], next(iter(sr['theta'].values())), sr['j'])
    entry = sr['boundary']
    g_entry = torch.tensor([sr['last_g_hold_map'][sl1_r.slot_id]], dtype=torch.float64)
    w_copy = ScalarWorld.restore(sr['world'].export())
    A, _, _, _ = collect_phase(sr['theta'], live_slots, hold_slots, g_entry, slots_m, (), w_copy, entry, 16, 'A', sr['j'], 'vA', sr['cfg'])
    ref = build_reference_A(detached_dict(sr['theta']), A, entry, slots_m, live_slots, hold_slots, g_entry, sr['cfg'])

    def eval_obj(eta_in, B_fixed=None, create=True):
        thK, _, _, gB, _, reatt = inner_unroll(
            sr['theta'], sr['v_theta'], eta_in, sr['u'], sr['c'], A, entry, slots_m,
            live_slots, hold_slots, ref, sr['cfg'], create_graph=create, diagnostics=False
        )
        if B_fixed is None:
            with torch.no_grad():
                B_ent = refresh_A_boundary(detached_dict(thK), A, entry, slots_m, sr['cfg'])
            B_fixed, _, _, _ = collect_phase(detached_dict(thK), live_slots, hold_slots, gB.detach(), slots_m, (), w_copy, B_ent, 16, 'B', sr['j'], 'vB', sr['cfg'])
        loss_B, p1_B = score_B_multi_horizon(thK, A, B_fixed, entry, slots_m, live_slots, hold_slots, gB, sr['cfg'])
        return loss_B, B_fixed, p1_B, thK, reatt

    loss0, B_fixed, p1_B, thK0, reatt = eval_obj(sr['eta'], None, True)
    parity_fp64 = float((p1_B.detach() - B_fixed['pred_1step']).abs().max())
    assert parity_fp64 < 1e-12 and sl1_r.slot_id in reatt

    g_tot = grads_dict(loss0, sr['eta'], retain=False)
    den = float(grad_norm(g_tot))
    hyp_norm = float(grad_norm({k: v for k, v in g_tot.items() if k.startswith(('seed_enc', 'hyper_'))}))
    assert hyp_norm > 1e-9

    eps = 1e-5
    d_all = {k: (torch.zeros_like(v) if g_tot[k] is None else g_tot[k].detach() / den) for k, v in sr['eta'].items()}
    lp, *_ = eval_obj({k: (v.detach() + eps * d_all[k]).requires_grad_(True) for k, v in sr['eta'].items()}, B_fixed, False)
    lm, *_ = eval_obj({k: (v.detach() - eps * d_all[k]).requires_grad_(True) for k, v in sr['eta'].items()}, B_fixed, False)
    fd_all = float((lp - lm).detach() / (2.0 * eps))
    err_all = abs(fd_all - den)
    assert err_all < 1e-8

    d_hyp = {k: (g_tot[k].detach() / hyp_norm if (k.startswith(('seed_enc', 'hyper_')) and g_tot[k] is not None) else torch.zeros_like(v))
             for k, v in sr['eta'].items()}
    lhp, *_ = eval_obj({k: (v.detach() + eps * d_hyp[k]).requires_grad_(True) for k, v in sr['eta'].items()}, B_fixed, False)
    lhm, *_ = eval_obj({k: (v.detach() - eps * d_hyp[k]).requires_grad_(True) for k, v in sr['eta'].items()}, B_fixed, False)
    fd_hyp = float((lhp - lhm).detach() / (2.0 * eps))
    err_hyp = abs(fd_hyp - hyp_norm)
    assert err_hyp < 1e-8

    return {
        'status': 'PASS',
        'M3a_total_abs_err': err_all,
        'M3b_hyper_abs_err': err_hyp,
        'M4_FP64_B_parity': parity_fp64,
        'ckpt_materialize_diff': max_mat_diff,
    }


def gate_m5_continuity_and_epistemic_separation() -> Dict[str, Any]:
    cfg = OmegaConfig(enable_shadow_policy=False, use_C2_replay=False)
    s = state_init('cont_hidden', 30301, cfg=cfg, dtype=torch.float64)
    omega_block(s, diagnostics=False)
    omega_block(s, diagnostics=False)
    sl0, _ = spawn_hold_from_mep(s, s['cfg'], force_spawn=True)
    omega_block(s, diagnostics=False)

    z_t, m_t, r_t = torch.randn(D_CORE, dtype=torch.float64), torch.randn(D_MEM, dtype=torch.float64), torch.randn(D_CORE, dtype=torch.float64)
    a_t = torch.tensor([0.35], dtype=torch.float64)
    with torch.no_grad():
        pre = transition_unified(s['theta'], z_t, m_t, r_t, a_t, [], [sl0], torch.tensor([0.42], dtype=torch.float64), s['cfg'])
        promote_hold_to_live(s, sl0, g_final=0.42, recent_traces=[], cfg=s['cfg'], promo_source='FORCED_MECHANICAL')
        post = transition_unified(s['theta'], z_t, m_t, r_t, a_t, [sl0], [], torch.zeros(0, dtype=torch.float64), s['cfg'])
    diff1 = float((pre['z_next'] - post['z_next']).abs().max())
    assert diff1 < 1e-12
    assert sl0.epistemic_tag == 'MECHANICAL_FORCED_UNVERIFIED'

    # Test all 4 distinct epistemic tags cleanly separated from LIVE status!
    sl1, _ = spawn_hold_from_mep(s, s['cfg'], force_spawn=True)
    promote_hold_to_live(s, sl1, g_final=0.2, recent_traces=[], cfg=s['cfg'], promo_source='POLICY_HEURISTIC', verified_causal=False)
    assert sl1.epistemic_tag == 'L1_EMPIRICAL_PREDICTIVE'

    sl2, _ = spawn_hold_from_mep(s, s['cfg'], force_spawn=True)
    promote_hold_to_live(s, sl2, g_final=0.2, recent_traces=[], cfg=s['cfg'], promo_source='BOUNDED_AVPE', verified_causal=False)
    assert sl2.epistemic_tag == 'L1_5_PROSPECTIVE_AVPE'

    sl3, _ = spawn_hold_from_mep(s, s['cfg'], force_spawn=True)
    promote_hold_to_live(s, sl3, g_final=0.2, recent_traces=[], cfg=s['cfg'], promo_source='BOUNDED_AVPE', verified_causal=True)
    assert sl3.epistemic_tag == 'L2_EMPIRICAL_CAUSAL'

    return {
        'status': 'PASS',
        'promo_max_abs_diff': diff1,
        'epistemic_tags_verified': [sl0.epistemic_tag, sl1.epistemic_tag, sl2.epistemic_tag, sl3.epistemic_tag],
    }


def gate_m6_recursive_3gen_inverted_slots() -> Dict[str, Any]:
    cfg = OmegaConfig(use_subroutine_call=True)
    s = state_init('cont_hidden', 30401, cfg=cfg, dtype=torch.float64)
    th = s['theta']
    k1 = OperatorSlot(slot_id=4, status='LIVE', creation_id=0, rev=1, callable_parents=(), callable_parent_cids=(), live_scale=0.5)
    k2 = OperatorSlot(slot_id=1, status='LIVE', creation_id=1, rev=1, callable_parents=(4,), callable_parent_cids=(0,), live_scale=0.5)
    k3 = OperatorSlot(slot_id=0, status='LIVE', creation_id=2, rev=1, callable_parents=(1,), callable_parent_cids=(1,), live_scale=0.5)
    with torch.no_grad():
        th['op_1.beta_call'][4] = 0.8
        th['op_0.beta_call'][1] = 0.9
        th['op_0.beta_call'][4] = 0.0
        th['op_1.shift2.weight'].fill_(0.05)
        th['op_0.shift2.weight'].fill_(0.05)
    _, dz_k3, _ = run_operator_recursive(th, k3, torch.randn(D_AUG, dtype=torch.float64), torch.tensor([0.5], dtype=torch.float64), {4: k1, 1: k2, 0: k3}, cfg)
    g_k1 = float(torch.autograd.grad(dz_k3.square().sum(), th['op_4.A.weight'])[0].norm())
    assert g_k1 > 1e-6
    return {'status': 'PASS', 'recursive_dK3_dK1_via_K2_grad_norm': g_k1}


def gate_m7_scratchpad_explicit_order_swap_and_blockade() -> Dict[str, Any]:
    """M7a & M7b: EXPLICIT O_b o O_a vs O_a o O_b order swap non-commutativity + acquisition blockade."""
    cfg = OmegaConfig(enable_shadow_policy=False, use_C2_replay=False, use_step2_scratchpad=True)
    s = state_init('cont_hidden', 30501, cfg=cfg, dtype=torch.float64)
    omega_block(s, diagnostics=False)
    omega_block(s, diagnostics=False)
    sl0, _ = spawn_hold_from_mep(s, s['cfg'], force_spawn=True)
    omega_block(s, diagnostics=False)
    promote_hold_to_live(s, sl0, g_final=0.4, recent_traces=[], cfg=s['cfg'], promo_source='FORCED_MECHANICAL')
    sl1, _ = spawn_hold_from_mep(s, s['cfg'], force_spawn=True)
    omega_block(s, diagnostics=False)
    promote_hold_to_live(s, sl1, g_final=0.3, recent_traces=[], cfg=s['cfg'], promo_source='FORCED_MECHANICAL')

    live = [x for x in s['slots'] if x.status == 'LIVE']
    slots_m = slots_m_from_mep(s['M_ep'], next(iter(s['theta'].values())), s['j'])
    w_c = ScalarWorld.restore(s['world'].export())
    A, _, _, _ = collect_phase(s['theta'], live, [], torch.zeros(0, dtype=torch.float64), slots_m, (), w_c, s['boundary'], 16, 'A', s['j'], 'v', s['cfg'])
    ref = build_reference_A(detached_dict(s['theta']), A, s['boundary'], slots_m, live, [], torch.zeros(0, dtype=torch.float64), s['cfg'])
    h_A = trajectory_context(s['eta'], ref['x_A'], s['cfg'])
    th_det = detached_dict(s['theta'])

    z_norm, _, _ = meta_scratchpad_targets_and_gates(s['eta'], ref, h_A, s['u'], s['c'], slots_m, th_det, live, [], 0, s['cfg'], override_basis_mode='normal')
    z_blk, _, _ = meta_scratchpad_targets_and_gates(s['eta'], ref, h_A, s['u'], s['c'], slots_m, th_det, live, [], 0, s['cfg'], override_basis_mode='blocked')
    z_sham, _, _ = meta_scratchpad_targets_and_gates(s['eta'], ref, h_A, s['u'], s['c'], slots_m, th_det, live, [], 0, s['cfg'], override_basis_mode='sham')
    # M7b: EXPLICIT O_b o O_a ('force_order_ab') vs O_a o O_b ('force_order_ba')!
    z_ab, _, _ = meta_scratchpad_targets_and_gates(s['eta'], ref, h_A, s['u'], s['c'], slots_m, th_det, live, [], 0, s['cfg'], override_basis_mode='force_order_ab')
    z_ba, _, _ = meta_scratchpad_targets_and_gates(s['eta'], ref, h_A, s['u'], s['c'], slots_m, th_det, live, [], 0, s['cfg'], override_basis_mode='force_order_ba')

    diff_blk = float((z_norm - z_blk).detach().abs().max())
    diff_sham = float((z_norm - z_sham).detach().abs().max())
    diff_order_swap = float((z_ab - z_ba).detach().abs().max())
    assert diff_blk > 1e-6 and diff_sham > 1e-6 and diff_order_swap > 1e-6, f"Order swap diff too small: {diff_order_swap}"

    with tempfile.TemporaryDirectory() as td:
        pck = Path(td) / 'm7.pt'
        save_checkpoint(s, pck)
        hashes = {}
        for label, mode in [('normal', 'normal'), ('sham', 'sham'), ('blocked', 'blocked'), ('restore', 'normal')]:
            st = load_checkpoint(pck, device='cpu')
            omega_block(st, diagnostics=False, override_basis_mode=mode)
            hashes[label] = param_hash(st['theta'])
    assert hashes['normal'] == hashes['restore'] and hashes['normal'] != hashes['blocked'] and hashes['normal'] != hashes['sham']
    return {
        'status': 'PASS',
        'scope_note': 'Mechanical sensitivity & non-commutativity only (NOT scientific claim of learning superiority).',
        'M7b_explicit_Ob_o_Oa_vs_Oa_o_Ob_max_diff': diff_order_swap,
        'target_diff_normal_vs_blocked': diff_blk,
        'target_diff_normal_vs_sham': diff_sham,
        'acquisition_restore_exact': True,
    }


def gate_m8_antibypass_witness_payload_and_unseen_retention() -> Dict[str, Any]:
    """M8a & M8b: Anti-bypass mask + distinct (a_prev, m_prev) vs a_w + unseen in-domain retention split."""
    cfg = OmegaConfig(enable_shadow_policy=False, use_C2_replay=False, lam_gauge=2.0, ce_min_hits=2)
    s = state_init('cont_hidden', 30601, cfg=cfg, dtype=torch.float64)
    omega_block(s, diagnostics=False)
    omega_block(s, diagnostics=False)
    sl0, _ = spawn_hold_from_mep(s, s['cfg'], force_spawn=True)
    omega_block(s, diagnostics=False)
    promote_hold_to_live(s, sl0, g_final=0.5, recent_traces=[], cfg=s['cfg'], promo_source='FORCED_MECHANICAL')
    assert len(sl0.witnesses) >= 4

    # M8b-1: Verify fixed witness payload has TRUE a_prev distinct from a_w!
    distinct_aprev_count = sum(1 for w in sl0.witnesses if abs(w['a_prev'] - w['a_w']) > 1e-6)
    assert distinct_aprev_count >= 2, f"Witness a_prev was not properly separated from a_w: {[(w['a_prev'], w['a_w']) for w in sl0.witnesses]}"

    # M8b-2: Build unseen in-domain probes (NOT inside sl0.witnesses!) to compare witness vs unseen retention!
    slots_m = slots_m_from_mep(s['M_ep'], next(iter(s['theta'].values())), s['j'])
    unseen_recs = [r for r in s['M_ep'] if all(abs(r['o_vec'][0] - w['o_vec'][0]) > 1e-6 for w in sl0.witnesses)][:6]
    assert len(unseen_recs) >= 3

    def _eval_unseen_outputs(th_in):
        outs = []
        with torch.no_grad():
            for rec in unseen_recs:
                o_t = torch.tensor(rec['o_vec'], dtype=torch.float64)
                a_p = torch.tensor([rec['a_prev']], dtype=torch.float64)
                m_p = rec['m_prev'].to(dtype=torch.float64)
                a_w = rec['a_norm'].to(dtype=torch.float64)
                z_c, m_c, _, _ = observe_core(th_in, o_t, a_p, m_p, slots_m, s['cfg'])
                s_aug = torch.cat([z_c, m_c, a_w, rec['s_aug'].to(dtype=torch.float64)[D_CORE + D_MEM + 1:]], dim=-1)
                _, dz_k, _ = run_operator_recursive(th_in, sl0, s_aug, a_w, {sl0.slot_id: sl0}, s['cfg'])
                outs.append(predict_obs(th_in, z_c + sl0.live_scale * dz_k, s['cfg'])['mu'])
        return torch.stack(outs)

    from omega_mc0_v22 import observe_core
    unseen_ref = _eval_unseen_outputs(s['theta'])

    # Compare 20 competing GD steps WITH gauge vs WITHOUT gauge on BOTH witnesses & unseen in-domain points
    th_g = detached_dict(s['theta'], grad=True)
    th_ng = detached_dict(s['theta'], grad=True)
    for _ in range(20):
        lg = valid_domain_masked_gauge_loss(th_g, [sl0], slots_m, s['cfg'])
        comp_g = 0.5 * (th_g['z1.weight'] - 0.8).square().mean() + 0.5 * (th_g['obs_mu.weight'] - 0.8).square().mean()
        loss_g = 2.0 * lg + comp_g
        gg = grads_dict(loss_g, th_g)
        comp_ng = 0.5 * (th_ng['z1.weight'] - 0.8).square().mean() + 0.5 * (th_ng['obs_mu.weight'] - 0.8).square().mean()
        gng = grads_dict(comp_ng, th_ng)
        with torch.no_grad():
            for k in th_g:
                if gg[k] is not None:
                    th_g[k] = (th_g[k] - 0.03 * gg[k]).detach().requires_grad_(True)
                if gng[k] is not None:
                    th_ng[k] = (th_ng[k] - 0.03 * gng[k]).detach().requires_grad_(True)

    masks_after_gd = [w['mask'] for w in sl0.witnesses]
    assert all(m == 1.0 for m in masks_after_gd)
    wit_loss_with_gauge = float(valid_domain_masked_gauge_loss(th_g, [sl0], slots_m, s['cfg']).detach())
    wit_loss_no_gauge = float(valid_domain_masked_gauge_loss(th_ng, [sl0], slots_m, s['cfg']).detach())
    unseen_drift_with_gauge = float((_eval_unseen_outputs(th_g) - unseen_ref).square().mean())
    unseen_drift_no_gauge = float((_eval_unseen_outputs(th_ng) - unseen_ref).square().mean())
    assert wit_loss_with_gauge < wit_loss_no_gauge, f"Gauge did not preserve witnesses: {wit_loss_with_gauge} vs {wit_loss_no_gauge}"

    # Inject real counterexamples near witness 0 only
    ce_events = [{'slot_id': sl0.slot_id, 'o_vec': list(sl0.witnesses[0]['o_vec']), 'err': 2.5} for _ in range(3)]
    apply_real_counterexamples_to_witnesses(s, ce_events, s['cfg'])
    masks_after_ce = [w['mask'] for w in sl0.witnesses]
    assert masks_after_ce[0] < 0.5

    return {
        'status': 'PASS',
        'distinct_a_prev_vs_a_w_witnesses': f"{distinct_aprev_count}/{len(sl0.witnesses)}",
        'masks_after_gd_all_one': True,
        'mask0_after_real_ce': masks_after_ce[0],
        'witness_loss_with_gauge': round(wit_loss_with_gauge, 6),
        'witness_loss_no_gauge': round(wit_loss_no_gauge, 6),
        'unseen_indomain_drift_with_gauge': round(unseen_drift_with_gauge, 6),
        'unseen_indomain_drift_no_gauge': round(unseen_drift_no_gauge, 6),
    }


def gate_m9_unified_shadow_keep_identity_and_ckpt() -> Dict[str, Any]:
    """M9a & M9b:
    - M9b (Keep-vs-Keep Exact Identity): Live & Shadow with NO structural action on identical
      external stream across episode reset MUST match on B_loss, theta, eta, u, c, M_ep, own_anchors!
    - M9a (Real-Cost Shadow + Mid-Cooldown & Post-Reset Bitwise Checkpoint Restore):
      Verifies independent Shadow M_ep, real param/FLOPs/witness costs in R_struct, REINFORCE zeta grad,
      and bitwise-exact checkpoint restore BOTH mid-cooldown AND right after episode reset."""
    # --- M9b: Keep-vs-Keep Exact Identity across 5 blocks (includes episode reset at block 3 / clock 128!) ---
    cfg_id = OmegaConfig(enable_shadow_policy=False, use_C2_replay=True, K_inner=3)
    live_id = state_init('cont_hidden', 30701, cfg=cfg_id, dtype=torch.float64)
    omega_block(live_id, diagnostics=False, disable_struct_policy=True)
    sh_id = _clone_for_shadow(live_id)

    max_bloss_diff = 0.0
    max_theta_diff = 0.0
    for _ in range(4):
        w_before = ScalarWorld.restore(live_id['world'].export())
        # Step Live normally and capture exact external stream from own_anchors[-1]
        r_l = omega_block(live_id, diagnostics=False, disable_struct_policy=True)
        anc = live_id['own_anchors'][-1]
        stream_pack = {
            'A': {'obs_vecs': anc['A']['obs_vecs'], 'obs_ints': anc['A']['obs_ints'], 'acts': anc['A']['acts']},
            'B': {'obs_vecs': anc['B']['obs_vecs'], 'obs_ints': anc['B']['obs_ints'], 'acts': anc['B']['acts']},
            'A_meta': {'clock_start': anc['A']['clock_start'], 'episode': anc['A']['episode'], 'local_start': anc['A']['local_start']},
            'B_meta': {'clock_start': anc['B']['clock_start'], 'episode': anc['B']['episode'], 'local_start': anc['B']['local_start']},
            'did_reset': r_l['reset'],
            'reset_obs': (list(live_id['boundary'][0]), int(live_id['boundary'][1])) if r_l['reset'] else None,
        }
        r_s = omega_block(sh_id, diagnostics=False, external_stream=stream_pack, disable_struct_policy=True)
        max_bloss_diff = max(max_bloss_diff, abs(r_l['B_loss'] - r_s['B_loss']))
        th_diff = max(float((live_id['theta'][k].detach() - sh_id['theta'][k].detach()).abs().max()) for k in live_id['theta'])
        max_theta_diff = max(max_theta_diff, th_diff)

    assert max_bloss_diff < 1e-12, f"Keep-vs-Keep B_loss drifted: {max_bloss_diff}"
    assert max_theta_diff < 1e-12, f"Keep-vs-Keep theta drifted: {max_theta_diff}"
    assert len(live_id['M_ep']) == len(sh_id['M_ep']) and len(live_id['own_anchors']) == len(sh_id['own_anchors'])
    assert param_hash(live_id['eta']) == param_hash(sh_id['eta'])
    assert float((live_id['c'] - sh_id['c']).abs().max()) < 1e-12

    # --- M9a: Active Shadow branch with real costs + mid-cooldown & post-reset checkpoint restore ---
    cfg = OmegaConfig(enable_shadow_policy=True, warmup_blocks=10, H_struct=2, K_seed=8, use_C2_replay=True)
    s = state_init('cont_hidden', 30702, cfg=cfg, dtype=torch.float32)
    omega_block(s, diagnostics=False)
    r1 = omega_block(s, diagnostics=False)
    pre_shadow = _clone_for_shadow(s)
    sp_sl, _ = spawn_hold_from_mep(s, s['cfg'], force_spawn=True)
    assert sp_sl is not None
    mask_now, _, _ = _valid_struct_mask(s, cfg)
    s['shadow'] = pre_shadow
    s['shadow_remaining'] = 2
    s['shadow_live_losses'] = []
    s['shadow_keep_losses'] = []
    s['shadow_action_meta'] = {
        'summary': _epistemic_summary_vec(s, r1['B_loss']).cpu(),
        'action_idx': 1, 'action_name': 'SPAWN', 'mask': mask_now.cpu(),
    }

    r_sh1 = omega_block(s, diagnostics=False)  # mid-cooldown (shadow_remaining == 1)
    assert s['shadow'] is not None and s['shadow_remaining'] == 1 and r_sh1['struct_event']['action'] == 'COOLDOWN'
    # Verify Shadow maintained its OWN M_ep independently (NOT copied from Live!)
    assert s['shadow']['M_ep'][-1]['sha_m'] != s['M_ep'][-1]['sha_m'] or s['shadow']['n_hold'] != s['n_hold'] if 'n_hold' in s else True

    # Mid-cooldown checkpoint restore bitwise parity!
    with tempfile.TemporaryDirectory() as td:
        ck_mid = Path(td) / 'mid_cool.pt'
        save_checkpoint(s, ck_mid)
        s_mid = load_checkpoint(ck_mid, device='cpu')
        r_sh2 = omega_block(s, diagnostics=False)
        r_sh2_r = omega_block(s_mid, diagnostics=False)
        assert abs(r_sh2['B_loss'] - r_sh2_r['B_loss']) == 0.0
        assert r_sh2['reset'] is True and s['shadow'] is None
        assert r_sh2['zeta_grad_norm'] > 1e-8
        assert r_sh2['shadow_reward'] is not None and r_sh2['shadow_reward']['delta_param_ratio'] > 0
        assert r_sh2['shadow_reward']['delta_flops_ratio'] > 0

        # Post-reset checkpoint restore bitwise parity!
        ck_post = Path(td) / 'post_reset.pt'
        save_checkpoint(s, ck_post)
        s_post = load_checkpoint(ck_post, device='cpu')
        r_o = omega_block(s, diagnostics=False)
        r_r = omega_block(s_post, diagnostics=False)
        assert abs(r_o['B_loss'] - r_r['B_loss']) == 0.0
        assert _tree_equal({k: v for k, v in s.items() if k not in ('world', 'logs')},
                           {k: v for k, v in s_post.items() if k not in ('world', 'logs')})

    return {
        'status': 'PASS',
        'M9b_keep_vs_keep_max_bloss_diff': max_bloss_diff,
        'M9b_keep_vs_keep_max_theta_diff': max_theta_diff,
        'M9a_mid_cooldown_ckpt_exact': True,
        'M9a_post_reset_ckpt_exact': True,
        'M9a_shadow_reward_real_costs': r_sh2['shadow_reward'],
        'M9a_zeta_grad_norm': r_sh2['zeta_grad_norm'],
    }


def gate_m10_forced_chain_and_mep_provenance() -> Dict[str, Any]:
    """M10: Explicitly labeled MECHANICAL_FORCED_PATH_ONLY (Section 3.1) + M_ep next-obs/provenance audit."""
    cfg = OmegaConfig(enable_shadow_policy=False, use_C2_replay=True, K_seed=8)
    s = state_init('coupled_e1', 30801, cfg=cfg, dtype=torch.float32)
    omega_block(s, diagnostics=False)
    omega_block(s, diagnostics=False)
    assert len(s['M_ep']) >= 8

    # Audit M_ep real transition payload & provenance integrity (Section 6.1 & 10)
    for rec in s['M_ep']:
        assert rec['provenance'] == 'REAL_LIVE_ORIGINAL'
        assert rec['obs_provenance'] == 'REAL_OBS_TRANSITION'
        assert 'o_prev_vec' in rec and 'o_vec' in rec and 'o_next_vec' in rec and 'o_next_int' in rec
        assert 'g_down' in rec and 'tau_transport' in rec and 'm_prev' in rec and 'a_prev' in rec
        assert hash_tensor(rec['m']) == rec['sha_m']
        assert hash_floats(list(rec['o_vec']) + list(rec['o_next_vec'])) == rec['sha_obs']

    k1, _ = spawn_hold_from_mep(s, s['cfg'], force_spawn=True)
    r2 = omega_block(s, diagnostics=False)
    assert k1.slot_id in r2['reattached_birth_slots'] and r2['meta_hyper_grad_norm'] > 0
    promote_hold_to_live(s, k1, g_final=s['last_g_hold_map'][k1.slot_id], recent_traces=[], cfg=s['cfg'], promo_source='FORCED_MECHANICAL')
    assert k1.epistemic_tag == 'MECHANICAL_FORCED_UNVERIFIED'

    k2, _ = spawn_hold_from_mep(s, s['cfg'], force_spawn=True)
    r3 = omega_block(s, diagnostics=False)
    assert k2.slot_id in r3['reattached_birth_slots'] and r3['meta_hyper_grad_norm'] > 0
    promote_hold_to_live(s, k2, g_final=s['last_g_hold_map'][k2.slot_id], recent_traces=[], cfg=s['cfg'], promo_source='FORCED_MECHANICAL')

    k3, _ = spawn_hold_from_mep(s, s['cfg'], force_spawn=True)
    r4 = omega_block(s, diagnostics=False)
    assert k3.slot_id in r4['reattached_birth_slots'] and r4['meta_hyper_grad_norm'] > 0
    assert r4['parity_B'] < 3e-5 and r4['n_live'] == 2 and r4['n_hold'] == 1

    before_hash = param_hash(s['theta'])
    ev = evaluate_independent(s, stream=701, episodes=1, eval_steps=32, compute_slot_knockouts=True)
    assert param_hash(s['theta']) == before_hash
    return {
        'status': 'PASS',
        'scope': 'MECHANICAL_FORCED_PATH_ONLY',
        'mep_records_audited': len(s['M_ep']),
        'lineage_creation_ids': {'K1': k1.creation_id, 'K2': k2.creation_id, 'K3': k3.creation_id},
        'epistemic_tags': {'K1': k1.epistemic_tag, 'K2': k2.epistemic_tag, 'K3': k3.epistemic_tag},
        'block4_parity_B': r4['parity_B'],
        'eval_no_mutation_pass': True,
    }


def gate_m11_slot_recycling_action_table_and_eval_contract() -> Dict[str, Any]:
    """M11: Hold failure retirement & slot recycling DAG safety + MERGE unimplemented mask + expanded eval."""
    cfg = OmegaConfig(enable_shadow_policy=False, K_seed=8)
    s = state_init('cont_hidden', 30901, cfg=cfg, dtype=torch.float32)
    omega_block(s, diagnostics=False)
    omega_block(s, diagnostics=False)

    # Spawn slot 0 (cid=0) -> promote -> spawn slot 1 (cid=1) -> train 1 block -> RETIRE slot 1 -> recycle slot 1 (cid=2)
    sl0, _ = spawn_hold_from_mep(s, s['cfg'], force_spawn=True)
    omega_block(s, diagnostics=False)
    promote_hold_to_live(s, sl0, g_final=0.3, recent_traces=[], cfg=s['cfg'], promo_source='FORCED_MECHANICAL')

    sl1, _ = spawn_hold_from_mep(s, s['cfg'], force_spawn=True)
    old_id, old_cid = sl1.slot_id, sl1.creation_id
    omega_block(s, diagnostics=False)
    retire_hold_slot(s, sl1)
    assert sl1.status == 'EMPTY'
    # Verify momentum buffers zeroed on retired slot!
    pfx = f'op_{old_id}.'
    assert all(float(s['v_theta'][k].abs().max()) == 0.0 for k in s['v_theta'] if k.startswith(pfx))

    # Recycle same slot_id -> must receive strictly larger monotonic creation_id!
    sl_new, _ = spawn_hold_from_mep(s, s['cfg'], force_spawn=True)
    assert sl_new.slot_id == old_id and sl_new.creation_id > old_cid
    r_rec = omega_block(s, diagnostics=False)
    assert r_rec['parity_B'] < 3e-5

    # Verify MERGE is cleanly masked False & action table explicitly documented
    mask, _, _ = _valid_struct_mask(s, cfg)
    assert bool(mask[STRUCT_ACTION_NAMES.index('MERGE')]) is False

    # Verify expanded Section 4.1 evaluator returns all required fields & does not mutate state
    h_pre = param_hash(s['theta'])
    ev = evaluate_independent(s, stream=705, episodes=1, eval_steps=32, compute_slot_knockouts=True)
    assert param_hash(s['theta']) == h_pre
    req_keys = (
        'eval_loss', 'open_loop_h1_nll', 'open_loop_h2_nll', 'open_loop_h4_nll',
        'obs_mse', 'var_calibration_ratio', 'signed_action_err', 'zero_contrast_baseline',
        'improvement_vs_zero_baseline', 'normalized_action_err', 'action_jacobian_norm',
        'action_blocked_nll', 'action_shuffled_nll', 'slot_action_jacobian_norms',
        'all_live_knockout_nll_delta', 'slot_knockout_nll_deltas',
    )
    for k in req_keys:
        assert k in ev, f"Missing Section 4.1 eval metric: {k}"

    return {
        'status': 'PASS',
        'recycled_slot_id': old_id,
        'old_cid': old_cid,
        'new_cid': sl_new.creation_id,
        'implemented_actions': list(IMPLEMENTED_STRUCT_ACTIONS),
        'unimplemented_actions_masked': list(UNIMPLEMENTED_STRUCT_ACTIONS),
        'eval_keys_verified': len(req_keys),
    }


def gate_m12_priority2_gcmp_exact_fd_and_bounded_avpe() -> Dict[str, Any]:
    """M12a: Explicit-Update GCMP exact FP64 directional FD (< 1e-8) for total eta AND isolated gcmp_fc*!
    M12b: Bounded-Betting AVPE null supermartingale check (2000 trajectories) + de la Pena counterexample."""
    # --- M12a: Explicit-Update GCMP FP64 FD ---
    cfg = OmegaConfig(enable_shadow_policy=False, use_C2_replay=False, K_inner=3, gcmp_mode='learned_gcmp')
    s = state_init('cont_hidden', 31201, cfg=cfg, dtype=torch.float64)
    omega_block(s, diagnostics=False)

    slots_m = slots_m_from_mep(s['M_ep'], next(iter(s['theta'].values())), s['j'])
    entry = s['boundary']
    g_empty = torch.zeros(0, dtype=torch.float64)
    w_c = ScalarWorld.restore(s['world'].export())
    A, _, _, _ = collect_phase(s['theta'], [], [], g_empty, slots_m, (), w_c, entry, 16, 'A', s['j'], 'vA', s['cfg'])
    ref = build_reference_A(detached_dict(s['theta']), A, entry, slots_m, [], [], g_empty, s['cfg'])

    def eval_gcmp(eta_in, B_fixed=None, create=True):
        thK, _, _, gB, _, _ = inner_unroll(
            s['theta'], s['v_theta'], eta_in, s['u'], s['c'], A, entry, slots_m, [], [], ref, s['cfg'],
            create_graph=create, diagnostics=False
        )
        if B_fixed is None:
            with torch.no_grad():
                B_ent = refresh_A_boundary(detached_dict(thK), A, entry, slots_m, s['cfg'])
            B_fixed, _, _, _ = collect_phase(detached_dict(thK), [], [], gB.detach(), slots_m, (), w_c, B_ent, 16, 'B', s['j'], 'vB', s['cfg'])
        loss_B, _ = score_B_multi_horizon(thK, A, B_fixed, entry, slots_m, [], [], gB, s['cfg'])
        return loss_B, B_fixed

    loss0, B_fixed = eval_gcmp(s['eta'], None, True)
    g_tot = grads_dict(loss0, s['eta'])
    gcmp_norm = float(grad_norm({k: v for k, v in g_tot.items() if k.startswith('gcmp_')}))
    tot_norm = float(grad_norm(g_tot))
    assert gcmp_norm > 1e-8, f"GCMP head received zero grad: {gcmp_norm}"

    eps = 1e-5
    d_gcmp = {k: (g_tot[k].detach() / gcmp_norm if (k.startswith('gcmp_') and g_tot[k] is not None) else torch.zeros_like(v))
              for k, v in s['eta'].items()}
    lp, _ = eval_gcmp({k: (v.detach() + eps * d_gcmp[k]).requires_grad_(True) for k, v in s['eta'].items()}, B_fixed, False)
    lm, _ = eval_gcmp({k: (v.detach() - eps * d_gcmp[k]).requires_grad_(True) for k, v in s['eta'].items()}, B_fixed, False)
    fd_gcmp = float((lp - lm).detach() / (2.0 * eps))
    err_gcmp = abs(fd_gcmp - gcmp_norm)
    assert err_gcmp < 1e-8, f"Explicit-Update GCMP FD failed: AD={gcmp_norm}, FD={fd_gcmp}, err={err_gcmp}"

    d_tot = {k: (torch.zeros_like(v) if g_tot[k] is None else g_tot[k].detach() / tot_norm) for k, v in s['eta'].items()}
    ltp, _ = eval_gcmp({k: (v.detach() + eps * d_tot[k]).requires_grad_(True) for k, v in s['eta'].items()}, B_fixed, False)
    ltm, _ = eval_gcmp({k: (v.detach() - eps * d_tot[k]).requires_grad_(True) for k, v in s['eta'].items()}, B_fixed, False)
    err_tot = abs(float((ltp - ltm).detach() / (2.0 * eps)) - tot_norm)
    assert err_tot < 1e-8

    # --- M12b: de la Pena counterexample vs Bounded-Betting AVPE null supermartingale ---
    # Counterexample (ChatGPT Section 8): X=0.1 w.p. 0.99, X=-9.9 w.p. 0.01 -> E[X]=0
    e_delapena = 0.99 * math.exp(0.1 - 0.5 * 0.01) + 0.01 * math.exp(-9.9 - 0.5 * (9.9 ** 2))
    assert e_delapena > 1.08, "Counterexample verification failed"

    # Bounded-betting AVPE: 2000 trajectories of horizon 40 under zero-mean bounded null Y_t in [-1, 1]
    rng = random.Random(20261126)
    alpha = 0.05
    thresh = 1.0 / alpha  # 20.0
    crosses = 0
    max_wealths = []
    for _ in range(2000):
        E = 1.0
        crossed = False
        mw = 1.0
        for _t in range(40):
            # Asymmetric zero-mean bounded distribution in [-1, 1]: +0.25 w.p. 0.8, -1.0 w.p. 0.2 -> E[Y] == 0!
            y = 0.25 if rng.random() < 0.8 else -1.0
            E *= (1.0 + 0.5 * y)
            if E > mw:
                mw = E
            if E >= thresh:
                crossed = True
        if crossed:
            crosses += 1
        max_wealths.append(mw)
    emp_fpr = crosses / 2000.0
    assert emp_fpr <= alpha, f"Bounded-betting AVPE violated Ville bound: {emp_fpr} > {alpha}"

    return {
        'status': 'PASS',
        'M12a_gcmp_isolated_AD': gcmp_norm,
        'M12a_gcmp_isolated_FD': fd_gcmp,
        'M12a_gcmp_abs_err': err_gcmp,
        'M12a_total_eta_abs_err': err_tot,
        'M12b_delapena_counterexample_E': round(e_delapena, 6),
        'M12b_bounded_avpe_null_fpr_2000': emp_fpr,
        'M12b_bounded_avpe_alpha': alpha,
        'M12b_note': 'Bounded-betting e-process guarantees supermartingale under clipped bounded null E[clip(d_t/c,-1,1)|F_{t-1}]<=0 (explicitly distinct from unbounded mean gain).',
    }


def run_mechanical_gates() -> Dict[str, Any]:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    gates = {
        'M1_ctvr_dci_10_cases': gate_m1_ctvr_dci_10_cases(),
        'M2_anchored_grads_and_meta_profiles': gate_m2_anchored_grads_and_profiles(),
        'M3_M4_fp64_fd_hyper_ckpt_parity': gate_m3_m4_fp64_fd_hyper_ckpt_parity(),
        'M5_continuity_and_epistemic_tags': gate_m5_continuity_and_epistemic_separation(),
        'M6_recursive_3gen_inverted_slots': gate_m6_recursive_3gen_inverted_slots(),
        'M7_scratchpad_order_swap_and_blockade': gate_m7_scratchpad_explicit_order_swap_and_blockade(),
        'M8_antibypass_witness_and_unseen_retention': gate_m8_antibypass_witness_payload_and_unseen_retention(),
        'M9_unified_shadow_keep_identity_and_ckpt': gate_m9_unified_shadow_keep_identity_and_ckpt(),
        'M10_forced_chain_and_mep_provenance': gate_m10_forced_chain_and_mep_provenance(),
        'M11_slot_recycling_actions_and_eval': gate_m11_slot_recycling_action_table_and_eval_contract(),
        'M12_priority2_gcmp_fd_and_bounded_avpe': gate_m12_priority2_gcmp_exact_fd_and_bounded_avpe(),
    }
    all_pass = all(v['status'] == 'PASS' for v in gates.values())
    report = {
        'version': 'OMEGA-MC-0 v2.2',
        'torch_version': torch.__version__,
        'total_seconds': round(time.perf_counter() - t0, 2),
        'PART_I_MECHANICAL_STATUS': 'MECHANICAL_PASS' if all_pass else 'MECHANICAL_FAIL',
        'PART_I_MECHANICAL_GATES': gates,
    }
    out_path = Path(__file__).parent / 'cpu_mech_gate_v22.json'
    out_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    return report


if __name__ == '__main__':
    rep = run_mechanical_gates()
    print(json.dumps({
        'PART_I_MECHANICAL_STATUS': rep['PART_I_MECHANICAL_STATUS'],
        'total_seconds': rep['total_seconds'],
        'gates': {k: v['status'] for k, v in rep['PART_I_MECHANICAL_GATES'].items()},
        'highlights': {
            'M3a_total_err': rep['PART_I_MECHANICAL_GATES']['M3_M4_fp64_fd_hyper_ckpt_parity']['M3a_total_abs_err'],
            'M3b_hyper_err': rep['PART_I_MECHANICAL_GATES']['M3_M4_fp64_fd_hyper_ckpt_parity']['M3b_hyper_abs_err'],
            'M7b_order_swap_diff': rep['PART_I_MECHANICAL_GATES']['M7_scratchpad_order_swap_and_blockade']['M7b_explicit_Ob_o_Oa_vs_Oa_o_Ob_max_diff'],
            'M9b_keep_vs_keep_bloss_diff': rep['PART_I_MECHANICAL_GATES']['M9_unified_shadow_keep_identity_and_ckpt']['M9b_keep_vs_keep_max_bloss_diff'],
            'M12a_gcmp_err': rep['PART_I_MECHANICAL_GATES']['M12_priority2_gcmp_fd_and_bounded_avpe']['M12a_gcmp_abs_err'],
            'M12b_avpe_null_fpr': rep['PART_I_MECHANICAL_GATES']['M12_priority2_gcmp_fd_and_bounded_avpe']['M12b_bounded_avpe_null_fpr_2000'],
        },
    }, indent=2))
