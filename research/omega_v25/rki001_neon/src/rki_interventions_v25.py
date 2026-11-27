"""OMEGA v2.5-RKI Causal Intervention Harness (Zero-Parent-Bias, Train×Eval Cross-Check, 4-Way Sham).

Eliminates ALL Phase A confounds:
- Zero forced frozen parent outputs on novel probes for RKI (zero_parent_bias_on_probe=True).
- Identical persistent Adam optimizer & IDENTICAL parameter set across Normal, Knowledge_Blocked,
  ConstNorm_Sham, and Restored_Knowledge (ZERO optimizer-capacity asymmetry!).
- Exact Train-Mode x Eval-Mode cross evaluation (separating immediate bank readout from backbone transfer).
- Right-censored time-to-target N_tau tracking.
- 4-way Sham verification: (1) Constant-RMS norm vs ctx_gate corr == 0.0, (2) Linear Ridge R^2 <= 0.05,
  (3) 2-layer Nonlinear MLP R^2 <= 0.05, (4) Distance Correlation (dCor) collapse.
"""
from __future__ import annotations

import copy
import hashlib
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from envs_v25_rki import collect_batch_episodes, trajectory_sha256
from omega_v25_rki_core import OmegaV25RKIModel


def _param_digest(model: OmegaV25RKIModel) -> str:
    h = hashlib.sha256()
    for k in sorted(model.state_dict().keys()):
        h.update(k.encode('utf-8'))
        h.update(model.state_dict()[k].detach().cpu().numpy().astype(np.float32).tobytes())
    return h.hexdigest()[:16]


def run_rki_causal_probe(
    base_model: OmegaV25RKIModel,
    probe_family: str,
    root_seed: int,
    n_probe_blocks: int = 8,
    probe_stream: int = 801,
    eval_stream: int = 851,
    n_train_eps: int = 4,
    n_eval_eps: int = 4,
    steps: int = 32,
    modes: Tuple[str, ...] = ('Normal', 'Knowledge_Blocked', 'ConstNorm_Sham', 'Restored_Knowledge'),
    target_nll_tau: float = -0.35,
    device: str = 'cpu',
) -> Dict[str, Any]:
    train_blocks = [
        collect_batch_episodes(probe_family, root_seed, probe_stream, b, n_episodes=n_train_eps, steps=steps, device=device)
        for b in range(n_probe_blocks)
    ]
    eval_batch = collect_batch_episodes(probe_family, root_seed, eval_stream, 0, n_episodes=n_eval_eps, steps=steps, device=device)
    traj_sha = trajectory_sha256(train_blocks + [eval_batch])

    anchor_slots = [i for i, r in enumerate(base_model.revisions) if r.status in ('PROVISIONAL', 'CERTIFIED')]
    half_b = n_probe_blocks // 2
    mode_results: Dict[str, Any] = {}

    for mode in modes:
        m = copy.deepcopy(base_model)
        seed_p = (int(root_seed) * 10007 + sum(ord(c) for c in probe_family)) % (2**31 - 1)
        torch.manual_seed(seed_p)
        m.replay_rng = np.random.default_rng(seed_p + 17)
        if m.reparam_bank is not None:
            m.reparam_bank.reset_bank_adapter()
            m.probe_mode_active = True
            m.probe_anchor_slots = list(anchor_slots)

        # Equal-capacity persistent Adam optimizer across ALL modes!
        probe_params = list(m._base_parameters())
        if m.reparam_bank is not None:
            probe_params += list(m.reparam_bank.parameters())
        probe_opt = torch.optim.Adam(probe_params, lr=m.cfg.lr_probe)

        eff_b0 = 'Knowledge_Blocked' if mode == 'Restored_Knowledge' else mode
        ev0_same = m.evaluate_batch(eval_batch['obs'], eval_batch['act'], mediation_mode=eff_b0, sham_seed=91, step_offset=0)
        ev0_off = m.evaluate_batch(eval_batch['obs'], eval_batch['act'], mediation_mode='Knowledge_Blocked', sham_seed=91, step_offset=0)
        nll_same = [ev0_same['eval_nll']]
        nll_off = [ev0_off['eval_nll']]
        r2_same = [ev0_same['eval_r2']]

        for b in range(n_probe_blocks):
            cur_mode = ('Knowledge_Blocked' if b < half_b else 'Normal') if mode == 'Restored_Knowledge' else mode
            tb = train_blocks[b]
            B, T, _ = tb['act'].shape
            m.stats_env_steps_probe += int(B * T)
            for ep_i in range(m.cfg.probe_epochs_per_block):
                probe_opt.zero_grad()
                out = m.forward_sequence(tb['obs'], tb['act'], mediation_mode=cur_mode, sham_seed=91 + b, step_offset=b * steps)
                target = tb['obs'][:, 1:, :]
                nll = m.gaussian_nll_per_step(out['mu'], out['logvar'], target).mean()
                l1 = m.gaussian_nll_per_step(out['mu1'], out['logvar'].detach(), target)
                l2 = m.gaussian_nll_per_step(out['mu2'], out['logvar'].detach(), target)
                mask = ((torch.arange(B, device=tb['obs'].device) + ep_i) % 2 == 0).float().view(B, 1)
                loss = nll + 0.25 * (mask * l1 + (1.0 - mask) * l2).mean()
                rep = m._sample_replay(max(2, B // 2), tb['obs'].device)
                if rep is not None:
                    ro, ra = rep
                    rout = m.forward_sequence(ro, ra, mediation_mode=cur_mode, sham_seed=91 + b, step_offset=b * steps)
                    loss = loss + m.cfg.replay_weight * m.gaussian_nll_per_step(rout['mu'], rout['logvar'], ro[:, 1:, :]).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(probe_params, 3.0)
                probe_opt.step()
                m.stats_train_flops += m._step_flops(is_backward=True) * float(B * T)

            ev_s = m.evaluate_batch(eval_batch['obs'], eval_batch['act'], mediation_mode=cur_mode, sham_seed=91 + b, step_offset=0)
            ev_o = m.evaluate_batch(eval_batch['obs'], eval_batch['act'], mediation_mode='Knowledge_Blocked', sham_seed=91 + b, step_offset=0)
            nll_same.append(ev_s['eval_nll'])
            nll_off.append(ev_o['eval_nll'])
            r2_same.append(ev_s['eval_r2'])

        # Right-censored time-to-target N_tau
        hit_idx = next((idx for idx, val in enumerate(nll_same[1:], start=1) if val <= target_nll_tau), None)
        mode_results[mode] = {
            'nll_curve_same': [round(x, 6) for x in nll_same],
            'nll_curve_med_off': [round(x, 6) for x in nll_off],
            'AUC_learn': round(float(np.mean(nll_same[1:])), 6),
            'AUC_med_off_eval': round(float(np.mean(nll_off[1:])), 6),
            'AUC_half1': round(float(np.mean(nll_same[1:half_b + 1])), 6),
            'AUC_half2': round(float(np.mean(nll_same[half_b + 1:])), 6),
            'final_probe_nll': round(nll_same[-1], 6),
            'final_probe_r2': round(r2_same[-1], 6),
            'N_tau_blocks': hit_idx if hit_idx is not None else n_probe_blocks,
            'N_tau_censored': (hit_idx is None),
            'post_probe_param_hash': _param_digest(m),
        }

    out: Dict[str, Any] = {
        'probe_family': probe_family,
        'n_active_parents_at_start': len(anchor_slots),
        'anchor_slots': anchor_slots,
        'full_trajectory_sha256': traj_sha,
        'modes': mode_results,
    }
    if 'Normal' in mode_results and 'Knowledge_Blocked' in mode_results:
        out['b0_diff_normal_vs_blocked'] = round(abs(mode_results['Normal']['nll_curve_same'][0] - mode_results['Knowledge_Blocked']['nll_curve_same'][0]), 10)
        out['delta_nats_blocked_minus_normal'] = round(mode_results['Knowledge_Blocked']['AUC_learn'] - mode_results['Normal']['AUC_learn'], 6)
        out['delta_nats_backbone_transfer_med_off_eval'] = round(mode_results['Knowledge_Blocked']['AUC_med_off_eval'] - mode_results['Normal']['AUC_med_off_eval'], 6)
    if 'Normal' in mode_results and 'ConstNorm_Sham' in mode_results:
        out['b0_diff_normal_vs_sham'] = round(abs(mode_results['Normal']['nll_curve_same'][0] - mode_results['ConstNorm_Sham']['nll_curve_same'][0]), 10)
        out['delta_nats_sham_minus_normal'] = round(mode_results['ConstNorm_Sham']['AUC_learn'] - mode_results['Normal']['AUC_learn'], 6)
    if 'Knowledge_Blocked' in mode_results and 'Restored_Knowledge' in mode_results:
        b_c = mode_results['Knowledge_Blocked']['nll_curve_same']
        r_c = mode_results['Restored_Knowledge']['nll_curve_same']
        out['restored_vs_blocked_half1_max_diff'] = round(max(abs(b_c[i] - r_c[i]) for i in range(half_b + 1)), 10)
        out['delta_nats_blocked_minus_restored_half2'] = round(mode_results['Knowledge_Blocked']['AUC_half2'] - mode_results['Restored_Knowledge']['AUC_half2'], 6)
    return out


def distance_correlation(X: np.ndarray, Y: np.ndarray) -> float:
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    a = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
    b = np.linalg.norm(Y[:, None, :] - Y[None, :, :], axis=-1)
    A = a - a.mean(axis=0, keepdims=True) - a.mean(axis=1, keepdims=True) + a.mean()
    B = b - b.mean(axis=0, keepdims=True) - b.mean(axis=1, keepdims=True) + b.mean()
    dcov2_xy = float((A * B).mean())
    denom = math.sqrt(max(1e-18, float((A * A).mean()) * float((B * B).mean())))
    return float(math.sqrt(max(0.0, dcov2_xy) / denom))


def verify_4way_constnorm_sham(
    m_real: torch.Tensor,
    m_sham: torch.Tensor,
    ctx_gates: torch.Tensor,
    target_feat: torch.Tensor,
    slot_feat_dim: int,
    anchor_slots: List[int],
    seed: int = 1234,
) -> Dict[str, float]:
    """4-Way Sham check: (1) Norm-vs-Context-Gate corr == 0.0, (2) Linear Ridge R^2, (3) 2-Layer MLP R^2, (4) dCor."""
    Xr = m_real.detach().cpu().reshape(-1, m_real.shape[-1]).numpy()
    Xs = m_sham.detach().cpu().reshape(-1, m_sham.shape[-1]).numpy()
    Y = target_feat.detach().cpu().reshape(-1, target_feat.shape[-1]).numpy()
    C = ctx_gates.detach().cpu().reshape(-1, ctx_gates.shape[-1]).numpy()

    norm_corrs = []
    rms_diffs = []
    for k_idx, s_idx in enumerate(anchor_slots):
        sl_r = Xr[:, s_idx * slot_feat_dim:(s_idx + 1) * slot_feat_dim]
        sl_s = Xs[:, s_idx * slot_feat_dim:(s_idx + 1) * slot_feat_dim]
        nr = np.linalg.norm(sl_r, axis=-1)
        ns = np.linalg.norm(sl_s, axis=-1)
        rms_diffs.append(abs(float(nr.mean()) - float(ns.mean())))
        if np.std(ns) > 1e-6 and np.std(C[:, k_idx]) > 1e-6:
            norm_corrs.append(abs(float(np.corrcoef(ns, C[:, k_idx])[0, 1])))
        else:
            norm_corrs.append(0.0)

    n = Xr.shape[0]
    split = int(0.7 * n)

    def _ridge_r2(X: np.ndarray) -> float:
        Xtr, Xte, Ytr, Yte = X[:split], X[split:], Y[:split], Y[split:]
        xm, ym = Xtr.mean(0, keepdims=True), Ytr.mean(0, keepdims=True)
        W = np.linalg.solve((Xtr - xm).T @ (Xtr - xm) + 1e-3 * np.eye(X.shape[1]), (Xtr - xm).T @ (Ytr - ym))
        pred = (Xte - xm) @ W + ym
        return 1.0 - float(((Yte - pred) ** 2).sum()) / (float(((Yte - Yte.mean(0, keepdims=True)) ** 2).sum()) + 1e-12)

    def _mlp_r2(X: np.ndarray) -> float:
        torch.manual_seed(seed)
        Xtr, Xte = torch.tensor(X[:split], dtype=torch.float32), torch.tensor(X[split:], dtype=torch.float32)
        Ytr, Yte = torch.tensor(Y[:split], dtype=torch.float32), torch.tensor(Y[split:], dtype=torch.float32)
        net = nn.Sequential(nn.Linear(X.shape[1], 48), nn.Tanh(), nn.Linear(48, 32), nn.Tanh(), nn.Linear(32, Y.shape[1]))
        opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-3)
        for _ in range(160):
            opt.zero_grad()
            ((net(Xtr) - Ytr) ** 2).mean().backward()
            opt.step()
        with torch.no_grad():
            pred = net(Xte)
            return 1.0 - float(((Yte - pred) ** 2).sum().item()) / (float(((Yte - Yte.mean(0, keepdim=True)) ** 2).sum().item()) + 1e-12)

    sub = min(256, n)
    return {
        'max_rms_norm_diff': round(max(rms_diffs) if rms_diffs else 0.0, 8),
        'max_sham_norm_corr_with_ctx_gate': round(max(norm_corrs) if norm_corrs else 0.0, 8),
        'real_linear_r2': round(_ridge_r2(Xr), 6),
        'sham_linear_r2': round(_ridge_r2(Xs), 6),
        'real_nonlinear_mlp_r2': round(_mlp_r2(Xr), 6),
        'sham_nonlinear_mlp_r2': round(_mlp_r2(Xs), 6),
        'real_dcor': round(distance_correlation(Xr[:sub], Y[:sub]), 6),
        'sham_dcor': round(distance_correlation(Xs[:sub], Y[:sub]), 6),
    }
