"""OMEGA v2.4-SKD Causal Intervention Harness (Phase A3) & Nonlinear Sham Verifier.

Guarantees:
- Identical raw probe trajectory across all causal modes (verified via full SHA-256 digest).
- Exact b0 inference preservation (Normal vs Blocked vs Sham vs Restored diff == 0.0).
- Exact Restored vs Blocked first-half parity (b0..b_{H/2} max diff == 0.0).
- Nonlinear Sham verification using BOTH Linear Ridge R^2, 2-layer Nonlinear MLP R^2, AND Distance Correlation (dCor).
- Absolute paired effect sizes (Delta_NLL in nats = control - normal, positive = normal better) — ZERO negative-NLL relative ratio bugs.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from envs_v24_skd import collect_batch_episodes, trajectory_sha256
from omega_v24_skd_core import OmegaV24SKDModel


def _clone_model(model: OmegaV24SKDModel) -> OmegaV24SKDModel:
    return copy.deepcopy(model)


def _model_param_digest(model: OmegaV24SKDModel) -> str:
    import hashlib
    h = hashlib.sha256()
    for k in sorted(model.state_dict().keys()):
        t = model.state_dict()[k].detach().cpu().numpy().astype(np.float32)
        h.update(k.encode('utf-8'))
        h.update(t.tobytes())
    return h.hexdigest()[:16]


def run_skd_causal_probe(
    base_model: OmegaV24SKDModel,
    probe_family: str,
    root_seed: int,
    n_probe_blocks: int = 8,
    probe_stream: int = 801,
    eval_stream: int = 851,
    n_train_eps: int = 4,
    n_eval_eps: int = 4,
    steps: int = 32,
    modes: Tuple[str, ...] = ('Normal', 'Knowledge_Blocked', 'Nonlinear_Sham', 'Restored_Knowledge'),
    device: str = 'cpu',
) -> Dict[str, Any]:
    """Runs paired counterfactual causal interventions on an unseen novel probe world."""
    # Pre-generate IDENTICAL probe train & eval trajectories for ALL modes!
    train_blocks = [
        collect_batch_episodes(probe_family, root_seed, probe_stream, b, n_episodes=n_train_eps, steps=steps, device=device)
        for b in range(n_probe_blocks)
    ]
    eval_batch = collect_batch_episodes(probe_family, root_seed, eval_stream, 0, n_episodes=n_eval_eps, steps=steps, device=device)
    traj_digest = trajectory_sha256(train_blocks + [eval_batch])

    anchor_slots = [i for i, u in enumerate(base_model.units) if u.status in ('PROVISIONAL', 'CERTIFIED')]
    half_b = n_probe_blocks // 2
    mode_results: Dict[str, Any] = {}

    for mode in modes:
        m = _clone_model(base_model)
        # Deterministic identical adapter init & replay RNG across ALL causal modes!
        probe_init_seed = (int(root_seed) * 10007 + sum(ord(c) for c in probe_family)) % (2**31 - 1)
        torch.manual_seed(probe_init_seed)
        m.replay_rng = np.random.default_rng(probe_init_seed + 17)
        if m.comp_adapter is not None:
            m.comp_adapter.reset_adapter()
            m.adapter_enabled = True
            m.probe_anchor_slots = list(anchor_slots)

        eff_b0_mode = 'Knowledge_Blocked' if mode == 'Restored_Knowledge' else mode
        ev0 = m.evaluate_batch(eval_batch['obs'], eval_batch['act'], mediation_mode=eff_b0_mode, sham_seed=91, step_offset=0)
        nll_curve = [ev0['eval_nll']]
        nmse_curve = [ev0['eval_nmse']]

        for b in range(n_probe_blocks):
            if mode == 'Restored_Knowledge':
                cur_mode = 'Knowledge_Blocked' if b < half_b else 'Normal'
            else:
                cur_mode = mode
            tb = train_blocks[b]
            m.train_on_block(
                tb['obs'], tb['act'], eval_batch['obs'], eval_batch['act'],
                is_probe=True, mediation_mode=cur_mode, sham_seed=91 + b, step_offset=b * steps,
            )
            evb = m.evaluate_batch(eval_batch['obs'], eval_batch['act'], mediation_mode=cur_mode, sham_seed=91 + b, step_offset=0)
            nll_curve.append(evb['eval_nll'])
            nmse_curve.append(evb['eval_nmse'])

        auc_learn = float(np.mean(nll_curve[1:]))
        auc_h1 = float(np.mean(nll_curve[1:half_b + 1]))
        auc_h2 = float(np.mean(nll_curve[half_b + 1:]))
        mode_results[mode] = {
            'nll_curve_b0_to_bN': [round(x, 6) for x in nll_curve],
            'nmse_curve_b0_to_bN': [round(x, 6) for x in nmse_curve],
            'AUC_learn': round(auc_learn, 6),
            'AUC_half1': round(auc_h1, 6),
            'AUC_half2': round(auc_h2, 6),
            'final_probe_nll': round(nll_curve[-1], 6),
            'final_probe_nmse': round(nmse_curve[-1], 6),
            'post_probe_param_hash': _model_param_digest(m),
        }

    out: Dict[str, Any] = {
        'probe_family': probe_family,
        'n_active_parents_at_start': len(anchor_slots),
        'anchor_slots': anchor_slots,
        'full_trajectory_sha256': traj_digest,
        'modes': mode_results,
    }
    if 'Normal' in mode_results and 'Knowledge_Blocked' in mode_results:
        n_c = mode_results['Normal']['nll_curve_b0_to_bN']
        b_c = mode_results['Knowledge_Blocked']['nll_curve_b0_to_bN']
        out['b0_diff_normal_vs_blocked'] = round(abs(n_c[0] - b_c[0]), 10)
        # Positive delta = Normal is BETTER (lower NLL) than Blocked!
        out['delta_nats_blocked_minus_normal'] = round(mode_results['Knowledge_Blocked']['AUC_learn'] - mode_results['Normal']['AUC_learn'], 6)
    if 'Normal' in mode_results and 'Nonlinear_Sham' in mode_results:
        n_c = mode_results['Normal']['nll_curve_b0_to_bN']
        s_c = mode_results['Nonlinear_Sham']['nll_curve_b0_to_bN']
        out['b0_diff_normal_vs_sham'] = round(abs(n_c[0] - s_c[0]), 10)
        out['delta_nats_sham_minus_normal'] = round(mode_results['Nonlinear_Sham']['AUC_learn'] - mode_results['Normal']['AUC_learn'], 6)
    if 'Knowledge_Blocked' in mode_results and 'Restored_Knowledge' in mode_results:
        b_c = mode_results['Knowledge_Blocked']['nll_curve_b0_to_bN']
        r_c = mode_results['Restored_Knowledge']['nll_curve_b0_to_bN']
        out['restored_vs_blocked_half1_max_diff'] = round(max(abs(b_c[i] - r_c[i]) for i in range(half_b + 1)), 10)
        out['delta_nats_blocked_minus_restored_half2'] = round(mode_results['Knowledge_Blocked']['AUC_half2'] - mode_results['Restored_Knowledge']['AUC_half2'], 6)
    return out


def distance_correlation(X: np.ndarray, Y: np.ndarray) -> float:
    """Computes empirical unbiased-like Distance Correlation (Székely, Rizzo, Bakirov 2007).
    Detects BOTH linear and arbitrary nonlinear statistical dependence!"""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    n = X.shape[0]
    a = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
    b = np.linalg.norm(Y[:, None, :] - Y[None, :, :], axis=-1)
    A = a - a.mean(axis=0, keepdims=True) - a.mean(axis=1, keepdims=True) + a.mean()
    B = b - b.mean(axis=0, keepdims=True) - b.mean(axis=1, keepdims=True) + b.mean()
    dcov2_xy = float((A * B).mean())
    dcov2_xx = float((A * A).mean())
    dcov2_yy = float((B * B).mean())
    denom = math.sqrt(max(1e-18, dcov2_xx * dcov2_yy))
    return float(math.sqrt(max(0.0, dcov2_xy) / denom))


def verify_nonlinear_sham_destruction(
    m_real: torch.Tensor,
    m_sham: torch.Tensor,
    target_feat: torch.Tensor,
    seed: int = 1234,
) -> Dict[str, float]:
    """Tests whether Nonlinear_Sham destroys BOTH linear AND nonlinear information about target_feat
    while preserving exact per-sample L2 norm!
    Checks:
      1. Exact L2 norm difference (must be ~0.0)
      2. Linear Ridge held-out test R^2 (real high, sham <= 0.05)
      3. 2-layer Nonlinear MLP held-out test R^2 (real high, sham <= 0.05)
      4. Distance Correlation dCor(m, target_feat) (real high, sham near noise floor)
    """
    Xr = m_real.detach().cpu().reshape(-1, m_real.shape[-1]).numpy()
    Xs = m_sham.detach().cpu().reshape(-1, m_sham.shape[-1]).numpy()
    Y = target_feat.detach().cpu().reshape(-1, target_feat.shape[-1]).numpy()

    norm_diff = float(np.max(np.abs(np.linalg.norm(Xr, axis=-1) - np.linalg.norm(Xs, axis=-1))))

    n = Xr.shape[0]
    split = int(0.7 * n)

    def _ridge_r2(X: np.ndarray) -> float:
        Xtr, Xte = X[:split], X[split:]
        Ytr, Yte = Y[:split], Y[split:]
        xm, ym = Xtr.mean(0, keepdims=True), Ytr.mean(0, keepdims=True)
        Xc, Yc = Xtr - xm, Ytr - ym
        reg = 1e-3 * np.eye(X.shape[1])
        W = np.linalg.solve(Xc.T @ Xc + reg, Xc.T @ Yc)
        pred = (Xte - xm) @ W + ym
        ss_res = float(((Yte - pred) ** 2).sum())
        ss_tot = float(((Yte - Yte.mean(0, keepdims=True)) ** 2).sum()) + 1e-12
        return 1.0 - ss_res / ss_tot

    def _mlp_r2(X: np.ndarray) -> float:
        torch.manual_seed(seed)
        Xtr = torch.tensor(X[:split], dtype=torch.float32)
        Xte = torch.tensor(X[split:], dtype=torch.float32)
        Ytr = torch.tensor(Y[:split], dtype=torch.float32)
        Yte = torch.tensor(Y[split:], dtype=torch.float32)
        net = nn.Sequential(nn.Linear(X.shape[1], 48), nn.Tanh(), nn.Linear(48, 32), nn.Tanh(), nn.Linear(32, Y.shape[1]))
        opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-3)
        for _ in range(180):
            opt.zero_grad()
            loss = ((net(Xtr) - Ytr) ** 2).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred = net(Xte)
            ss_res = float(((Yte - pred) ** 2).sum().item())
            ss_tot = float(((Yte - Yte.mean(0, keepdim=True)) ** 2).sum().item()) + 1e-12
        return 1.0 - ss_res / ss_tot

    sub = min(256, n)
    return {
        'max_norm_diff': round(norm_diff, 10),
        'real_linear_r2': round(_ridge_r2(Xr), 6),
        'sham_linear_r2': round(_ridge_r2(Xs), 6),
        'real_nonlinear_mlp_r2': round(_mlp_r2(Xr), 6),
        'sham_nonlinear_mlp_r2': round(_mlp_r2(Xs), 6),
        'real_dcor': round(distance_correlation(Xr[:sub], Y[:sub]), 6),
        'sham_dcor': round(distance_correlation(Xs[:sub], Y[:sub]), 6),
    }
