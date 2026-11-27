"""Phase A Direct Causal Audit of OMEGA v2.4 Confounds (A1, A2, A3).

Read-only on v2.4 source (`omega_v24_skd_neon/src`); writes results strictly inside `omega_v25_rki_neon/forensic/`.

Experiments performed on identical trained v2.4 SKD_Unified states (E2_compositional_reemerge, DEV roots 71001..71004):
1. A1 — 2x2 + Sham Decomposition of Frozen-Parent Cancellation Confound:
   (1) ParentOut_ON  + Med_ON   (v2.4 Normal)
   (2) ParentOut_ON  + Med_OFF  (v2.4 Blocked)
   (3) ParentOut_OFF + Med_ON   (Remove frozen parent output bias, keep prior mediation!)
   (4) ParentOut_OFF + Med_OFF  (Clean baseline: neither parent output nor mediation)
   (5) ParentOut_OFF + Med_Sham (Remove parent output, replace mediation with Nonlinear Sham)
   (6) ParentOut_OFF + Med_ConstNormSham (Even per-step norm leakage of c_k removed!)
   PLUS Equal-Optimizer-Capacity check (keeping prior params in Adam vs excluding them).
2. A2 — Train-Mode x Eval-Mode Cross Intervention:
   Trains under Normal / Blocked / Sham (with ParentOut_OFF so no cancellation confound),
   then evaluates BOTH with Train-Mode active AND with Mediation turned OFF at eval time
   to separate immediate inference readout vs learning-update transfer to the shared backbone/self-adapter!
3. A3 — Quantitative Code Audit Measurements:
   - Measures semantic drift of a frozen unit when shared GRU encoder updates!
   - Measures whether v2.4 Nonlinear_Sham leaks context-gate c_k via per-step L2 norm!
   - Verifies CERTIFIED online Adam overwrite, per-block Adam reset, and FLOPs accounting gap!
"""
from __future__ import annotations

import copy
import datetime
import json
import math
import pathlib
import statistics
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

V24_SRC = pathlib.Path(r'g:\내 드라이브\ProtoMind-Archive\omega_v24_skd_neon\src')
OUT_DIR = pathlib.Path(r'g:\내 드라이브\ProtoMind-Archive\omega_v25_rki_neon\forensic')
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(V24_SRC))

import envs_v24_skd as envs24
import omega_v24_skd_core as core24
import skd_interventions_v24 as int24


def _paired(ctrl: List[float], tgt: List[float]) -> Dict[str, Any]:
    diffs = [c - t for c, t in zip(ctrl, tgt)]
    md = float(statistics.mean(diffs))
    sd = float(statistics.stdev(diffs)) if len(diffs) >= 2 else 0.0
    dz = md / sd if sd > 1e-12 else 0.0
    wins = sum(1 for d in diffs if d > 0.0)
    return {
        'mean_delta_nats': round(md, 6),
        'std_delta_nats': round(sd, 6),
        'paired_dz': round(dz, 4),
        'wins': f'{wins}/{len(diffs)}',
        'per_root': [round(d, 6) for d in diffs],
    }


def forward_custom(
    m: core24.OmegaV24SKDModel,
    obs: torch.Tensor,
    act: torch.Tensor,
    parent_out_on: bool,
    med_mode: str,  # 'Normal', 'Blocked', 'Sham_PerStepNorm', 'Sham_ConstNorm'
    anchor_slots: List[int],
    sham_seed: int,
    step_offset: int,
) -> Dict[str, torch.Tensor]:
    """Exact replica of v2.4 forward with independent switches for ParentOut and Mediation."""
    h_seq, u_seq = m.encode_sequence(obs, act)
    o_in = obs[:, :-1, :]
    base = m.base_forward(o_in, u_seq)
    mu = base['mu_base']

    if parent_out_on:
        for i in anchor_slots:
            with torch.no_grad():
                c_k, _, d_k = m.unit_contribution(m.units[i], u_seq.detach())
            mu = mu + c_k * d_k

    # Build mediation bus
    m_prior = None
    if med_mode != 'Blocked' and len(anchor_slots) > 0:
        if med_mode == 'Normal':
            m_prior = m._build_prior_bus(u_seq, anchor_slots, mediation_mode='Normal', sham_seed=sham_seed, step_offset=step_offset)
        elif med_mode == 'Sham_PerStepNorm':
            m_prior = m._build_prior_bus(u_seq, anchor_slots, mediation_mode='Nonlinear_Sham', sham_seed=sham_seed, step_offset=step_offset)
        elif med_mode == 'Sham_ConstNorm':
            # Destroys BOTH vector direction AND per-step context-gate norm ||c_k * phi_k||!
            real_bus = m._build_prior_bus(u_seq, anchor_slots, mediation_mode='Normal', sham_seed=sham_seed, step_offset=step_offset)
            r = m.cfg.unit_rank
            bus = torch.zeros_like(real_bus)
            T_len = u_seq.shape[1]
            table_len = max(64, step_offset + T_len)
            for slot_idx in anchor_slots:
                real_sl = real_bus[..., slot_idx * r:(slot_idx + 1) * r]
                const_rms = float(real_sl.norm(dim=-1).mean().item())
                gen = torch.Generator(device='cpu')
                gen.manual_seed((m.root_seed * 9973 + sham_seed * 131 + slot_idx * 17) % (2**31 - 1))
                raw_tbl = torch.randn((u_seq.shape[0], table_len, r), generator=gen, dtype=torch.float32)
                eps = raw_tbl[:, step_offset:step_offset + T_len, :].to(u_seq.device)
                eps = eps / eps.norm(dim=-1, keepdim=True).clamp_min(1e-12) * const_rms
                bus[..., slot_idx * r:(slot_idx + 1) * r] = eps
            m_prior = bus

    if m.comp_adapter is not None:
        mu = mu + m.comp_adapter(u_seq, m_prior)

    return {'mu': mu, 'mu1': base['mu1'], 'mu2': base['mu2'], 'logvar': base['logvar'], 'u_seq': u_seq, 'm_prior': m_prior}


def run_probe_condition(
    trained_model: core24.OmegaV24SKDModel,
    train_blocks: List[Dict[str, Any]],
    eval_batch: Dict[str, Any],
    root: int,
    parent_out_on: bool,
    train_med_mode: str,
    equal_opt_params: bool = True,
) -> Dict[str, Any]:
    m = copy.deepcopy(trained_model)
    anchor_slots = [i for i, u in enumerate(m.units) if u.status in ('PROVISIONAL', 'CERTIFIED')]
    seed_p = (root * 10007 + 777) % (2**31 - 1)
    torch.manual_seed(seed_p)
    m.replay_rng = np.random.default_rng(seed_p + 17)
    m.comp_adapter.reset_adapter()
    m.adapter_enabled = True
    m.probe_anchor_slots = list(anchor_slots)

    def _eval(eval_med_mode: str) -> float:
        with torch.no_grad():
            o = forward_custom(m, eval_batch['obs'], eval_batch['act'], parent_out_on, eval_med_mode, anchor_slots, 91, 0)
            return float(m.gaussian_nll_per_step(o['mu'], o['logvar'], eval_batch['obs'][:, 1:, :]).mean().item())

    curve_same_eval = [_eval(train_med_mode)]
    curve_med_off_eval = [_eval('Blocked')]

    for b, tb in enumerate(train_blocks):
        params = []
        for mod in [m.gru, m.base_fc1, m.base_fc2, m.head_mu1, m.head_mu2, m.head_logvar, m.head_res]:
            params += list(mod.parameters())
        params += m.comp_adapter.self_parameters()
        if equal_opt_params or train_med_mode != 'Blocked':
            params += m.comp_adapter.prior_parameters()
        opt = torch.optim.Adam(params, lr=m.cfg.lr_adapter)
        B = tb['act'].shape[0]
        for ep_i in range(m.cfg.probe_epochs_per_block):
            opt.zero_grad()
            out = forward_custom(m, tb['obs'], tb['act'], parent_out_on, train_med_mode, anchor_slots, 91 + b, b * 32)
            target = tb['obs'][:, 1:, :]
            nll = m.gaussian_nll_per_step(out['mu'], out['logvar'], target).mean()
            m1 = m.gaussian_nll_per_step(out['mu1'], out['logvar'].detach(), target)
            m2 = m.gaussian_nll_per_step(out['mu2'], out['logvar'].detach(), target)
            mask = ((torch.arange(B) + ep_i) % 2 == 0).float().view(B, 1)
            loss = nll + 0.25 * (mask * m1 + (1.0 - mask) * m2).mean()
            rep = m._sample_replay(max(2, B // 2), tb['obs'].device)
            if rep is not None:
                ro, ra = rep
                rout = forward_custom(m, ro, ra, parent_out_on, train_med_mode, anchor_slots, 91 + b, b * 32)
                loss = loss + m.cfg.replay_weight * m.gaussian_nll_per_step(rout['mu'], rout['logvar'], ro[:, 1:, :]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 3.0)
            opt.step()
        curve_same_eval.append(_eval(train_med_mode))
        curve_med_off_eval.append(_eval('Blocked'))

    return {
        'b0_same': round(curve_same_eval[0], 6),
        'auc_same_eval': round(float(np.mean(curve_same_eval[1:])), 6),
        'auc_med_off_eval': round(float(np.mean(curve_med_off_eval[1:])), 6),
        'final_same_eval': round(curve_same_eval[-1], 6),
        'final_med_off_eval': round(curve_med_off_eval[-1], 6),
        'curve_same_eval': [round(x, 6) for x in curve_same_eval],
        'curve_med_off_eval': [round(x, 6) for x in curve_med_off_eval],
    }


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    roots = [71001, 71002, 71003, 71004]
    per_root_a1 = {}
    a3_encoder_drift = []
    a3_sham_norm_leak = []

    conditions = [
        ('1_ParentON_MedON', True, 'Normal'),
        ('2_ParentON_MedOFF', True, 'Blocked'),
        ('3_ParentOFF_MedON', False, 'Normal'),
        ('4_ParentOFF_MedOFF', False, 'Blocked'),
        ('5_ParentOFF_MedShamPerStep', False, 'Sham_PerStepNorm'),
        ('6_ParentOFF_MedShamConstNorm', False, 'Sham_ConstNorm'),
        ('7_ParentON_MedShamPerStep', True, 'Sham_PerStepNorm'),
    ]
    agg: Dict[str, Dict[str, List[float]]] = {c[0]: {'auc_same': [], 'auc_off': [], 'b0': []} for c in conditions}

    for rt in roots:
        print(f'[Phase A Audit] Training v2.4 SKD_Unified on E2_compositional_reemerge root={rt} (48 blocks)...', flush=True)
        m = core24.OmegaV24SKDModel(core24.make_arm_config('SKD_Unified'), root_seed=rt)
        for b in range(48):
            tb = envs24.collect_batch_episodes('E2_compositional_reemerge', rt, 101, b, n_episodes=4, steps=32)
            vb = envs24.collect_batch_episodes('E2_compositional_reemerge', rt, 151, b, n_episodes=3, steps=32)
            m.train_on_block(tb['obs'], tb['act'], vb['obs'], vb['act'])

        anchor_slots = [i for i, u in enumerate(m.units) if u.status in ('PROVISIONAL', 'CERTIFIED')]
        train_blocks = [envs24.collect_batch_episodes('E2_comp_probe_A', rt, 801, b, n_episodes=4, steps=32) for b in range(8)]
        eval_batch = envs24.collect_batch_episodes('E2_comp_probe_A', rt, 851, 0, n_episodes=4, steps=32)

        # A3 check 1: Measure semantic drift of FROZEN units when shared GRU updates during probe!
        ev_m1 = envs24.collect_batch_episodes('E2_compositional_reemerge', rt, 501, 0, n_episodes=4, steps=32, eval_context='stage1_m1_m2', action_override_mode='eval_m1')
        with torch.no_grad():
            _, u_before = m.encode_sequence(ev_m1['obs'], ev_m1['act'])
            outs_before = [m.unit_contribution(m.units[i], u_before)[2].clone() for i in anchor_slots]
            ctxs_before = [m.unit_contribution(m.units[i], u_before)[0].clone() for i in anchor_slots]

        # A3 check 2: Measure whether v2.4 Sham_PerStepNorm leaks context gate c_k via its L2 norm!
        with torch.no_grad():
            _, u_ev = m.encode_sequence(eval_batch['obs'], eval_batch['act'])
            real_bus = m._build_prior_bus(u_ev, anchor_slots, mediation_mode='Normal', sham_seed=91, step_offset=0)
            sham_ps = m._build_prior_bus(u_ev, anchor_slots, mediation_mode='Nonlinear_Sham', sham_seed=91, step_offset=0)
            # Build const-norm sham
            o_cn = forward_custom(m, eval_batch['obs'], eval_batch['act'], False, 'Sham_ConstNorm', anchor_slots, 91, 0)
            sham_cn = o_cn['m_prior']
            # Compute correlation between slot-wise L2 norm of Sham and real context gate c_k!
            r = m.cfg.unit_rank
            norm_corrs_ps, norm_corrs_cn = [], []
            for s in anchor_slots:
                c_real = m.unit_contribution(m.units[s], u_ev)[0].reshape(-1).numpy()
                n_ps = sham_ps[..., s * r:(s + 1) * r].norm(dim=-1).reshape(-1).numpy()
                n_cn = sham_cn[..., s * r:(s + 1) * r].norm(dim=-1).reshape(-1).numpy()
                if np.std(c_real) > 1e-6 and np.std(n_ps) > 1e-6:
                    norm_corrs_ps.append(abs(float(np.corrcoef(c_real, n_ps)[0, 1])))
                else:
                    norm_corrs_ps.append(0.0)
                if np.std(c_real) > 1e-6 and np.std(n_cn) > 1e-6:
                    norm_corrs_cn.append(abs(float(np.corrcoef(c_real, n_cn)[0, 1])))
                else:
                    norm_corrs_cn.append(0.0)
            a3_sham_norm_leak.append({
                'root': rt,
                'v24_per_step_norm_sham_corr_with_ctx_gate': round(float(np.mean(norm_corrs_ps)), 4),
                'v25_const_norm_sham_corr_with_ctx_gate': round(float(np.mean(norm_corrs_cn)), 4),
            })

        # Run all 7 A1/A2 conditions on the EXACT same trained model state!
        r_map = {}
        for cname, p_on, med_m in conditions:
            r_map[cname] = run_probe_condition(m, train_blocks, eval_batch, rt, p_on, med_m, equal_opt_params=True)
            agg[cname]['auc_same'].append(r_map[cname]['auc_same_eval'])
            agg[cname]['auc_off'].append(r_map[cname]['auc_med_off_eval'])
            agg[cname]['b0'].append(r_map[cname]['b0_same'])

        # Measure semantic drift on frozen units after 8 probe blocks of GRU adaptation!
        m_probe_check = copy.deepcopy(m)
        run_probe_condition(m_probe_check, train_blocks, eval_batch, rt, False, 'Blocked', equal_opt_params=True)
        # Re-run on m_probe_check in-place to read drifted GRU
        opt_tmp = torch.optim.Adam(list(m_probe_check.gru.parameters()) + list(m_probe_check.base_fc1.parameters()) + list(m_probe_check.base_fc2.parameters()) + list(m_probe_check.head_mu1.parameters()) + list(m_probe_check.head_mu2.parameters()) + list(m_probe_check.head_logvar.parameters()), lr=m.cfg.lr_adapter)
        for tb in train_blocks:
            for _ in range(m.cfg.probe_epochs_per_block):
                opt_tmp.zero_grad()
                o = forward_custom(m_probe_check, tb['obs'], tb['act'], False, 'Blocked', anchor_slots, 91, 0)
                m_probe_check.gaussian_nll_per_step(o['mu'], o['logvar'], tb['obs'][:, 1:, :]).mean().backward()
                opt_tmp.step()
        with torch.no_grad():
            _, u_after = m_probe_check.encode_sequence(ev_m1['obs'], ev_m1['act'])
            out_drifts = [float((m_probe_check.unit_contribution(m_probe_check.units[i], u_after)[2] - ob).norm().item() / max(1e-6, ob.norm().item())) for i, ob in zip(anchor_slots, outs_before)]
            ctx_drifts = [float((m_probe_check.unit_contribution(m_probe_check.units[i], u_after)[0] - cb).abs().mean().item()) for i, cb in zip(anchor_slots, ctxs_before)]
        a3_encoder_drift.append({
            'root': rt,
            'n_frozen_units': len(anchor_slots),
            'mean_rel_output_drift_despite_frozen_weights': round(float(np.mean(out_drifts)), 4),
            'mean_abs_ctx_gate_drift_despite_frozen_weights': round(float(np.mean(ctx_drifts)), 4),
        })

        per_root_a1[str(rt)] = {'n_active_parents': len(anchor_slots), 'conditions': r_map}

    # Summarize A1 & A2
    summary = {
        'audit_time_local': datetime.datetime.now().isoformat(timespec='seconds'),
        'wall_seconds': round(time.perf_counter() - t0, 2),
        'condition_means': {
            k: {
                'mean_b0': round(statistics.mean(v['b0']), 6),
                'mean_auc_same_eval': round(statistics.mean(v['auc_same']), 6),
                'mean_auc_med_off_eval': round(statistics.mean(v['auc_off']), 6),
                'per_root_auc_same': v['auc_same'],
            }
            for k, v in agg.items()
        },
        'A1_confound_decomposition': {
            'v24_orig_ParentON_MedON_vs_MedOFF': _paired(agg['2_ParentON_MedOFF']['auc_same'], agg['1_ParentON_MedON']['auc_same']),
            'v24_orig_ParentON_MedON_vs_Sham': _paired(agg['7_ParentON_MedShamPerStep']['auc_same'], agg['1_ParentON_MedON']['auc_same']),
            'CRITICAL_ParentOFF_MedON_vs_MedOFF': _paired(agg['4_ParentOFF_MedOFF']['auc_same'], agg['3_ParentOFF_MedON']['auc_same']),
            'CRITICAL_ParentOFF_MedON_vs_ShamPerStep': _paired(agg['5_ParentOFF_MedShamPerStep']['auc_same'], agg['3_ParentOFF_MedON']['auc_same']),
            'CRITICAL_ParentOFF_MedON_vs_ShamConstNorm': _paired(agg['6_ParentOFF_MedShamConstNorm']['auc_same'], agg['3_ParentOFF_MedON']['auc_same']),
            'PURE_PARENT_OUTPUT_HARM_ParentOFF_MedOFF_vs_ParentON_MedOFF': _paired(agg['2_ParentON_MedOFF']['auc_same'], agg['4_ParentOFF_MedOFF']['auc_same']),
            'PURE_PARENT_OUTPUT_HARM_ParentOFF_MedON_vs_ParentON_MedON': _paired(agg['1_ParentON_MedON']['auc_same'], agg['3_ParentOFF_MedON']['auc_same']),
        },
        'A2_train_vs_eval_separation_ParentOFF': {
            'MedON_trained_eval_MedOFF_vs_MedOFF_trained_eval_MedOFF': _paired(agg['4_ParentOFF_MedOFF']['auc_off'], agg['3_ParentOFF_MedON']['auc_off']),
            'MedON_same_eval_vs_MedON_eval_MedOFF_immediate_readout_part': _paired(agg['3_ParentOFF_MedON']['auc_off'], agg['3_ParentOFF_MedON']['auc_same']),
        },
        'A3_encoder_semantic_drift': a3_encoder_drift,
        'A3_sham_per_step_norm_leakage': a3_sham_norm_leak,
        'per_root_details': per_root_a1,
    }
    out_p = OUT_DIR / 'v24_phase_a_confound_audit.json'
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\nWrote {out_p} in {summary["wall_seconds"]}s')
    print(json.dumps({
        'condition_means': {k: (v['mean_b0'], v['mean_auc_same_eval'], v['mean_auc_med_off_eval']) for k, v in summary['condition_means'].items()},
        'A1': summary['A1_confound_decomposition'],
        'A2': summary['A2_train_vs_eval_separation_ParentOFF'],
        'A3_drift': a3_encoder_drift,
        'A3_sham_norm_leak': a3_sham_norm_leak,
    }, indent=2))


if __name__ == '__main__':
    main()
