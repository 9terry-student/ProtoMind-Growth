"""FOUNDATION-014 Track N — Complete Resumable, Budget-Ledgered Neural Runner (G-PROBE + Stage 1 + Stage 2).

Officially approved by user (Option 2, 2026-12-01T21:18:33+09:00):
  - Proposal: F014_TRACK_N_AMENDED_GRADIENT_PROPOSAL_001
  - Total hard CPU cap: 5.0 CPU-h (Stage 1 <= 1.5 CPU-h, Stage 2 <= 3.5 CPU-h)
  - Global CPU ledger: f014_track_n/results/CPU_LEDGER.jsonl (includes G-PROBE, Exp A-F, retries, failures)
  - Strictly enforces Section 5 evaluator isolation (`y_clean` & `eval_truth` NEVER enter Core training!)
  - Logs BOTH actual executed FLOPs AND theoretical sparse active FLOPs, plus parent/search/creation/memory/comm!
"""
from __future__ import annotations
import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.stats import t as t_dist
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent
RESULTS_DIR = CODE_ROOT.parent / "results"
LEDGER_PATH = RESULTS_DIR / "CPU_LEDGER.jsonl"
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(HERE))

from nhfc import (
    guard_gradient_approval,
    execute_gradient_step,
    counterfactual_forward_credit,
    forward_prequential_code_nats,
    UnifiedFEM,
    ingest_unified_fems,
    diagnose_minimum_relaxation,
    CellBeliefLedger,
    Arm0_FreshGRUMLP,
    Arm1_PassiveJEPAVISReg,
    Arm2_ActionCJEPA,
    Arm3_ComputeMatchedNeuralMoE,
    Arm4_QJEPA2Fiber,
    Arm5_NaiveNeuralFL,
    Arm6_NOUSHFCN,
    NeuralCompositeSpecialist,
)
from worlds_f014 import (
    make_nonlinear_world_spec,
    simulate_nonlinear_episode,
    simulate_unlabeled_two_view_world,
)


# =====================================================================
# Global CPU Ledger & Statistical Helpers
# =====================================================================
def ledger_total_cpu_hours() -> float:
    if not LEDGER_PATH.exists():
        return 0.0
    tot = 0.0
    for line in LEDGER_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            tot += float(json.loads(line).get("cpu_hours", 0.0))
        except Exception:
            pass
    return tot


def ledger_append(event: str, cpu_seconds: float, meta: dict | None = None) -> float:
    rec = dict(
        ts=time.strftime("%Y-%m-%dT%H:%M:%S+09:00"),
        event=event,
        cpu_seconds=round(cpu_seconds, 4),
        cpu_hours=round(cpu_seconds / 3600.0, 6),
        meta=meta or {},
    )
    with LEDGER_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    return ledger_total_cpu_hours()


def gmean_ci(ratios: list[float]) -> dict:
    if not ratios:
        return dict(gmean=float("nan"), ci95=[float("nan"), float("nan")], median=float("nan"), wins_lt_1=0, n=0)
    arr = np.maximum(np.asarray(ratios, dtype=float), 1e-12)
    lr = np.log(arr)
    mu = float(np.mean(lr))
    sd = float(np.std(lr, ddof=1)) if len(lr) > 1 else 0.0
    se = sd / math.sqrt(max(len(lr), 1))
    crit = float(t_dist.ppf(0.975, max(len(lr) - 1, 1))) if len(lr) > 1 else 1.96
    return dict(
        gmean=float(math.exp(mu)),
        ci95=[float(math.exp(mu - crit * se)), float(math.exp(mu + crit * se))],
        median=float(np.median(arr)),
        wins_lt_1=int(np.sum(arr < 1.0)),
        n=int(len(arr)),
    )


def _nmse_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2) / max(float(np.var(y_true)), 1e-12))


def linear_probe_r2(Z_tr: np.ndarray, S_tr: np.ndarray, Z_te: np.ndarray, S_te: np.ndarray) -> float:
    """Strictly EVALUATOR_ONLY linear ridge probe measuring latent R^2 on hidden sources (NEVER called by Core!)."""
    Zt = np.atleast_2d(Z_tr)
    St = np.atleast_2d(S_tr)
    if St.shape[0] != Zt.shape[0]:
        St = St.T
    Ze = np.atleast_2d(Z_te)
    Se = np.atleast_2d(S_te)
    if Se.shape[0] != Ze.shape[0]:
        Se = Se.T
    Xa = np.hstack([Zt, np.ones((len(Zt), 1))])
    Xe = np.hstack([Ze, np.ones((len(Ze), 1))])
    reg = np.eye(Xa.shape[1]) * 1e-2
    reg[-1, -1] = 1e-8
    W = np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ St)
    pred = Xe @ W
    var = max(float(np.sum((Se - Se.mean(axis=0, keepdims=True)) ** 2)), 1e-12)
    sse = float(np.sum((Se - pred) ** 2))
    return float(max(0.0, 1.0 - sse / var))


# =====================================================================
# Audited Training Helpers (Tracking Executed vs Theoretical FLOPs!)
# =====================================================================
def _train_jepa(
    model,
    obs_tr: torch.Tensor,
    act_tr: torch.Tensor,
    steps: int,
    lr: float,
    approved: bool,
    cell_req_fn=None,
) -> dict:
    guard_gradient_approval(approved)
    params = list(model.encoder.parameters()) + list(model.predictor.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    B, T, _ = obs_tr.shape
    step_flops_exec = (model.encoder.count_step_flops() + model.predictor.count_step_flops()) * 3
    total_exec_flops = 0
    loss_start = loss_end = 0.0
    grad_norms = []
    cell_req_vals = []

    for st in range(steps):
        aux_req = cell_req_fn(model, obs_tr, act_tr) if cell_req_fn is not None else None
        if hasattr(model, "jepa_loss_with_cell_request"):
            loss, m = model.jepa_loss_with_cell_request(obs_tr, act_tr, aux_cell_energy=aux_req)
        else:
            loss, m = model.jepa_loss(obs_tr, act_tr)
        if st == 0:
            loss_start = float(loss.detach())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        # Audit bidirectional gradient norm into encoder when cell_req_fn is active!
        if cell_req_fn is not None and st in (0, steps // 2, steps - 1):
            gn = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in model.encoder.parameters() if p.grad is not None))
            grad_norms.append(gn)
            cell_req_vals.append(float(m.get("cell_req", 0.0)))
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        opt.step()
        loss_end = float(loss.detach())
        total_exec_flops += int(step_flops_exec * B * T)

    return dict(
        exec_flops=total_exec_flops,
        loss_start=loss_start,
        loss_end=loss_end,
        bidir_active=cell_req_fn is not None,
        bidir_grad_norm_mean=float(np.mean(grad_norms)) if grad_norms else 0.0,
        bidir_cell_req_mean=float(np.mean(cell_req_vals)) if cell_req_vals else 0.0,
    )


def _train_head(
    model,
    obs_tr: torch.Tensor,
    act_tr: torch.Tensor,
    y_tr: torch.Tensor,
    steps: int,
    lr: float,
    approved: bool,
    params_override=None,
    anneal_latch: bool = False,
    include_hold: bool = True,
) -> dict:
    guard_gradient_approval(approved)
    params = list(model.parameters()) if params_override is None else list(params_override)
    opt = torch.optim.Adam(params, lr=lr)
    B, T, _ = obs_tr.shape
    if isinstance(model, Arm3_ComputeMatchedNeuralMoE):
        step_exec = model.count_executed_step_flops() * 3
        step_theo = model.count_step_flops() * 3
    elif isinstance(model, Arm6_NOUSHFCN):
        step_exec = model.count_executed_step_flops(include_hold=include_hold) * 3
        step_theo = model.count_step_flops(all_cells_live=False) * 3
    else:
        step_exec = model.count_step_flops() * 3
        step_theo = step_exec

    exec_flops = theo_flops = 0
    loss_start = loss_end = 0.0
    for st in range(steps):
        if anneal_latch and hasattr(model, "cells"):
            temp = max(0.08, 1.0 * (0.08 / 1.0) ** (st / max(steps - 1, 1)))
            for c in model.cells.values():
                if hasattr(c, "temp"):
                    c.temp = temp
        pred = model(obs_tr, act_tr, include_hold=include_hold) if isinstance(model, Arm6_NOUSHFCN) else model(obs_tr, act_tr)
        loss = F.mse_loss(pred, y_tr)
        if st == 0:
            loss_start = float(loss.detach())
        val = execute_gradient_step(loss, opt, allow_gradient_execution=approved, params=params)
        loss_end = val
        exec_flops += int(step_exec * B * T)
        theo_flops += int(step_theo * B * T)
    return dict(exec_flops=exec_flops, theo_flops=theo_flops, loss_start=loss_start, loss_end=loss_end)


def _hfc_bidirectional_train_cycle(
    m6: Arm6_NOUSHFCN,
    o_tr: torch.Tensor,
    a_tr: torch.Tensor,
    y_tr: torch.Tensor,
    o_va: torch.Tensor,
    a_va: torch.Tensor,
    y_va_np: np.ndarray,
    steps_jepa: int,
    steps_head: int,
    approved: bool,
    allow_promotion: bool = True,
) -> dict:
    """Executes the FULL Section-2 6-Step Bidirectional Knowledge <-> JEPA Loop on Arm-6!

      1. Unlabeled JEPA learning on (o_tr, a_tr) [70% of steps_jepa, ZERO y_obs!]
      2. HOLD heterogeneous cells learn on downstream sensory consequence y_obs [75% of steps_head]
      3. Independent validation (o_va) certifies LIVE cells via Counterfactual Credit + Amortized-MDL
      4. Certified LIVE cells (weights detached/frozen!) send differentiable request back into JEPA E_theta! [30% of steps_jepa]
      5. LIVE cells refine on knowledge-updated JEPA representation z_t' [25% of steps_head]
    Logs EVERY FLOP category (exec, theo, search/val, bidir) and bidirectional gradient norm!
    """
    s_j1 = max(int(0.70 * steps_jepa), 20)
    s_jb = max(steps_jepa - s_j1, 15)
    s_h1 = max(int(0.75 * steps_head), 20)
    s_h2 = max(steps_head - s_h1, 15)

    # Step 1: Unlabeled JEPA pre-learning
    j1 = _train_jepa(m6, o_tr, a_tr, s_j1, 4e-3, approved, cell_req_fn=None)

    # Step 2: HOLD heterogeneous cells train on observable y_obs (annealing event-latch temp)
    cell_params_all = list(m6.cells.parameters()) + list(m6.cell_weights.parameters()) + [m6.bias]
    h1 = _train_head(m6, o_tr, a_tr, y_tr, s_h1, 6e-3, approved, params_override=cell_params_all, anneal_latch=True, include_hold=True)

    # Step 3: Independent forward validation -> Counterfactual Credit + Amortized-MDL promotion (L1/L2)
    B_v, T_v, _ = o_va.shape
    search_val_flops = 0
    promoted_kinds = []
    cf_map = {}
    if allow_promotion:
        with torch.no_grad():
            pred_all_va = m6(o_va, a_va, include_hold=True).numpy().ravel()
            search_val_flops += int(m6.count_executed_step_flops(include_hold=True) * B_v * T_v)
            for cid in list(m6.cells.keys()):
                if cid == "cell_repr_0":
                    continue
                m6.cells[cid].status = "PRUNED"
                pred_wo = m6(o_va, a_va, include_hold=True).numpy().ravel()
                search_val_flops += int(m6.count_executed_step_flops(include_hold=True) * B_v * T_v)
                cf_g = counterfactual_forward_credit(y_va_np, pred_all_va, pred_wo)
                cf_map[cid] = float(cf_g)
                m6.cells[cid].cf_credit_history.append(cf_g)
                cost = 0.0015 * m6.cells[cid].count_step_flops() + 0.004 * m6.cells[cid].count_params()
                if cf_g - cost > 2.0:
                    m6.promote_cell(cid)
                    promoted_kinds.append(m6.cells[cid].cell_kind)
                else:
                    m6.cells[cid].status = "PRUNED"

    # Step 4: ACTUAL Bidirectional Knowledge -> JEPA Request (LIVE cells frozen, gradients flow into E_theta!)
    live_ids = m6.live_cell_ids()
    for p in m6.cells.parameters():
        p.requires_grad_(False)
    for p in m6.cell_weights.parameters():
        p.requires_grad_(False)
    m6.bias.requires_grad_(False)

    def _live_cell_request(mod: Arm6_NOUSHFCN, obs_b: torch.Tensor, act_b: torch.Tensor) -> torch.Tensor:
        pred_live = mod(obs_b, act_b, include_hold=False)
        return F.mse_loss(pred_live, y_tr)

    jb = _train_jepa(m6, o_tr, a_tr, s_jb, 2e-3, approved, cell_req_fn=_live_cell_request)

    # Restore requires_grad on LIVE cells only
    for cid in live_ids:
        for p in m6.cells[cid].parameters():
            p.requires_grad_(True)
        m6.cell_weights[cid].requires_grad_(True)
    m6.bias.requires_grad_(True)

    # Step 5: Refine LIVE cells on the knowledge-updated JEPA representation z_t'!
    live_params = [p for cid in live_ids for p in m6.cells[cid].parameters()] + [m6.cell_weights[cid] for cid in live_ids] + [m6.bias]
    h2 = _train_head(m6, o_tr, a_tr, y_tr, s_h2, 4e-3, approved, params_override=live_params, anneal_latch=False, include_hold=False)

    # Record behavioral anchor probes on o_va for E_repr drift resilience
    with torch.no_grad():
        z_p = m6.encode(o_va[:1], a_va[:1]).squeeze(0).numpy()
        for cid in live_ids:
            m6.cells[cid].anchor_probes = z_p.copy()
            m6.cells[cid].anchor_outputs = m6.cells[cid](torch.tensor(z_p[None])).squeeze().numpy()

    return dict(
        exec_flops=int(j1["exec_flops"] + h1["exec_flops"] + jb["exec_flops"] + h2["exec_flops"] + search_val_flops),
        theo_flops=int(j1["exec_flops"] + h1["theo_flops"] + jb["exec_flops"] + h2["theo_flops"]),
        search_val_flops=int(search_val_flops),
        bidir_grad_norm=float(jb["bidir_grad_norm_mean"]),
        bidir_cell_req_loss=float(jb["bidir_cell_req_mean"]),
        jepa_loss_start=j1["loss_start"],
        jepa_loss_end=jb["loss_end"],
        live_cells=live_ids,
        promoted_kinds=promoted_kinds,
        cf_map=cf_map,
    )


# =====================================================================
# G-PROBE: Short Actual Gradient Timing Probe (Backward + Optimizer Calibration)
# =====================================================================
def run_g_probe(approved: bool) -> dict:
    guard_gradient_approval(approved)
    t_all = time.process_time()
    rng = np.random.default_rng(867050)
    torch.manual_seed(867050)
    spec = make_nonlinear_world_spec(rng, obs_dim=16, n_actions=4)
    eps = [simulate_nonlinear_episode(rng, spec, T=160, regime="compositional_full") for _ in range(4)]
    o_tr = torch.tensor(np.stack([e["obs"] for e in eps]))
    a_tr = torch.tensor(np.stack([e["actions"] for e in eps]))
    y_tr = torch.tensor(np.stack([e["y_obs"] for e in eps]))[:, :, None]

    probe_ms = {}
    n_probe = 15
    bidir_smoke = {}
    for name, ctor in [
        ("Arm0_FreshGRUMLP", lambda: Arm0_FreshGRUMLP(16, 4, hidden_dim=36)),
        ("Arm2_ActionCJEPA", lambda: Arm2_ActionCJEPA(16, 4, hidden_dim=32, latent_dim=8)),
        ("Arm3_ComputeMatchedNeuralMoE", lambda: Arm3_ComputeMatchedNeuralMoE(16, 4, hidden_dim=32, latent_dim=8, n_experts=4, top_k=2, expert_hidden=8)),
        ("Arm6_NOUSHFCN", lambda: Arm6_NOUSHFCN(16, 4, hidden_dim=32, latent_dim=8)),
    ]:
        mod = ctor()
        ts = time.process_time()
        if isinstance(mod, Arm0_FreshGRUMLP):
            _train_head(mod, o_tr, a_tr, y_tr, n_probe, 5e-3, approved)
        elif isinstance(mod, Arm6_NOUSHFCN):
            # Verify the FULL bidirectional cycle executes cleanly & delivers nonzero grad to E_theta!
            binfo = _hfc_bidirectional_train_cycle(
                mod, o_tr, a_tr, y_tr, o_tr[:2], a_tr[:2], y_tr[:2].numpy().ravel(),
                steps_jepa=20, steps_head=20, approved=approved,
            )
            bidir_smoke = dict(
                bidir_grad_norm=round(binfo["bidir_grad_norm"], 6),
                bidir_cell_req_loss=round(binfo["bidir_cell_req_loss"], 6),
                bidir_grad_nonzero=bool(binfo["bidir_grad_norm"] > 0.0),
                live_cells=binfo["live_cells"],
            )
            dt = (time.process_time() - ts) / 40.0 * 1000.0
            probe_ms[name] = round(dt, 2)
            continue
        else:
            _train_jepa(mod, o_tr, a_tr, n_probe // 2, 4e-3, approved)
            _train_head(mod, o_tr, a_tr, y_tr, n_probe - n_probe // 2, 5e-3, approved)
        dt = (time.process_time() - ts) / n_probe * 1000.0
        probe_ms[name] = round(dt, 2)

    cpu_s = time.process_time() - t_all
    cum_h = ledger_append("G_PROBE", cpu_s, {"ms_per_step": probe_ms, "bidir_smoke": bidir_smoke})
    # Calibrate total forecast for n_roots=8, steps_jepa=120, steps_head=120 across Stage 1 + Stage 2
    mean_ms = float(np.mean(list(probe_ms.values())))
    # Stage 1: 4 arms x 2 worlds x 8 roots x 240 steps + Exp E (8 roots x 205 steps)
    est_s1_h = ((4 * 2 * 8 * 240 + 8 * 205) * mean_ms / 1000.0) / 3600.0
    # Stage 2: 3 rem arms x 2 worlds x 8 roots x 240 steps + Exp B (8 roots x 500) + Exp C (8 roots x 1080) + Exp F (8 roots x 3 arms x 14 lives x 90)
    est_s2_h = ((3 * 2 * 8 * 240 + 8 * 500 + 8 * 1080 + 8 * 3 * 14 * 90) * mean_ms / 1000.0) / 3600.0
    out = dict(
        probe_cpu_seconds=round(cpu_s, 3),
        ledger_total_cpu_h=round(cum_h, 5),
        actual_train_step_ms_cpu=probe_ms,
        mean_train_step_ms_cpu=round(mean_ms, 2),
        bidir_autograd_smoke=bidir_smoke,
        calibrated_plan_n8_steps120=dict(
            stage1_est_cpu_h=round(est_s1_h, 3),
            stage2_est_cpu_h=round(est_s2_h, 3),
            total_est_cpu_h=round(est_s1_h + est_s2_h, 3),
            fits_stage1_1p5h=bool(est_s1_h <= 1.2),
            fits_total_5p0h=bool((est_s1_h + est_s2_h) <= 4.0),
        ),
    )
    (RESULTS_DIR / "f014_track_n_gprobe.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# =====================================================================
# Stage 1: Exp A & D (Core 4-Arm + Negative Control + Bidir Check) & Exp E
# =====================================================================
def run_stage1_exp_ad(roots: list[int], steps_jepa: int, steps_head: int, approved: bool, stage_cap_h: float, total_cap_h: float) -> dict:
    guard_gradient_approval(approved)
    t_stage = time.process_time()
    arms = ("arm0_fresh", "arm2_act_jepa", "arm3_moe", "arm6_hfc_n")
    per_root_comp = []
    per_root_neg = []

    for root in roots:
        elapsed_s1_h = (time.process_time() - t_stage) / 3600.0
        if elapsed_s1_h >= stage_cap_h or (ledger_total_cpu_hours() + elapsed_s1_h) >= total_cap_h:
            break
        rng = np.random.default_rng(root)
        torch.manual_seed(root)
        spec = make_nonlinear_world_spec(rng, obs_dim=16, n_actions=4)

        for mode_name, store in [("compositional_full", per_root_comp), ("homogeneous_nonlinear", per_root_neg)]:
            eps_tr = [simulate_nonlinear_episode(rng, spec, T=160, regime=mode_name) for _ in range(4)]
            eps_va = [simulate_nonlinear_episode(rng, spec, T=160, regime=mode_name) for _ in range(2)]
            eps_te = [simulate_nonlinear_episode(rng, spec, T=160, regime=mode_name) for _ in range(2)]

            o_tr = torch.tensor(np.stack([e["obs"] for e in eps_tr]))
            a_tr = torch.tensor(np.stack([e["actions"] for e in eps_tr]))
            y_tr = torch.tensor(np.stack([e["y_obs"] for e in eps_tr]))[:, :, None]
            o_va = torch.tensor(np.stack([e["obs"] for e in eps_va]))
            a_va = torch.tensor(np.stack([e["actions"] for e in eps_va]))
            y_va_np = np.stack([e["y_obs"] for e in eps_va]).ravel()
            o_te = torch.tensor(np.stack([e["obs"] for e in eps_te]))
            a_te = torch.tensor(np.stack([e["actions"] for e in eps_te]))
            y_te_c = np.stack([e["y_clean"] for e in eps_te]).ravel()

            # Evaluator-only hidden ground truth for representation probes (NEVER passed to Core!)
            s_ctrl_tr = np.concatenate([e["eval_truth"]["s_ctrl"] for e in eps_tr], axis=0)
            s_ctrl_te = np.concatenate([e["eval_truth"]["s_ctrl"] for e in eps_te], axis=0)
            s_pass_tr = np.concatenate([e["eval_truth"]["s_pass"] for e in eps_tr], axis=0)
            s_pass_te = np.concatenate([e["eval_truth"]["s_pass"] for e in eps_te], axis=0)
            d_slow_tr = np.concatenate([e["eval_truth"]["d_slow"] for e in eps_tr], axis=0)
            d_slow_te = np.concatenate([e["eval_truth"]["d_slow"] for e in eps_te], axis=0)

            rec = dict(root=root, regime=mode_name, nmse={}, exec_flops={}, theo_flops={}, cpu_s={}, params={}, active_params={}, memory_kb={})

            # Arm-0 Fresh GRU-MLP
            t0 = time.process_time()
            m0 = Arm0_FreshGRUMLP(16, 4, hidden_dim=36)
            h0 = _train_head(m0, o_tr, a_tr, y_tr, steps_jepa + steps_head, 5e-3, approved)
            with torch.no_grad():
                p0 = m0(o_te, a_te).numpy().ravel()
            rec["nmse"]["arm0_fresh"] = _nmse_np(y_te_c, p0)
            rec["exec_flops"]["arm0_fresh"] = h0["exec_flops"]
            rec["theo_flops"]["arm0_fresh"] = h0["theo_flops"]
            rec["cpu_s"]["arm0_fresh"] = round(time.process_time() - t0, 3)
            rec["params"]["arm0_fresh"] = m0.count_params()
            rec["active_params"]["arm0_fresh"] = m0.count_params()
            rec["memory_kb"]["arm0_fresh"] = round(m0.count_params() * 4 / 1024.0, 2)

            # Arm-2 Action-C-JEPA
            t0 = time.process_time()
            m2 = Arm2_ActionCJEPA(16, 4, hidden_dim=32, latent_dim=8)
            j2 = _train_jepa(m2, o_tr, a_tr, steps_jepa, 4e-3, approved)
            h2 = _train_head(m2, o_tr, a_tr, y_tr, steps_head, 5e-3, approved, params_override=m2.readout.parameters())
            with torch.no_grad():
                p2 = m2(o_te, a_te).numpy().ravel()
                z2_tr = m2.encode(o_tr, a_tr).reshape(-1, 8).numpy()
                z2_te = m2.encode(o_te, a_te).reshape(-1, 8).numpy()
            rec["nmse"]["arm2_act_jepa"] = _nmse_np(y_te_c, p2)
            rec["exec_flops"]["arm2_act_jepa"] = j2["exec_flops"] + h2["exec_flops"]
            rec["theo_flops"]["arm2_act_jepa"] = j2["exec_flops"] + h2["theo_flops"]
            rec["cpu_s"]["arm2_act_jepa"] = round(time.process_time() - t0, 3)
            rec["params"]["arm2_act_jepa"] = m2.count_params()
            rec["active_params"]["arm2_act_jepa"] = m2.count_params()
            rec["memory_kb"]["arm2_act_jepa"] = round(m2.count_params() * 4 / 1024.0, 2)
            rec["arm2_repr_r2"] = dict(
                ctrl=linear_probe_r2(z2_tr, s_ctrl_tr, z2_te, s_ctrl_te),
                passive=linear_probe_r2(z2_tr, s_pass_tr, z2_te, s_pass_te),
                distractor=linear_probe_r2(z2_tr, d_slow_tr, z2_te, d_slow_te),
            )

            # Arm-3 Compute-Matched Neural MoE (logging BOTH dense executed & sparse theoretical FLOPs!)
            t0 = time.process_time()
            m3 = Arm3_ComputeMatchedNeuralMoE(16, 4, hidden_dim=32, latent_dim=8, n_experts=4, top_k=2, expert_hidden=8)
            j3 = _train_jepa(m3, o_tr, a_tr, steps_jepa, 4e-3, approved)
            m3_hp = list(m3.router.parameters()) + list(m3.experts.parameters())
            h3 = _train_head(m3, o_tr, a_tr, y_tr, steps_head, 5e-3, approved, params_override=m3_hp)
            with torch.no_grad():
                p3 = m3(o_te, a_te).numpy().ravel()
            rec["nmse"]["arm3_moe"] = _nmse_np(y_te_c, p3)
            rec["exec_flops"]["arm3_moe"] = j3["exec_flops"] + h3["exec_flops"]
            rec["theo_flops"]["arm3_moe"] = j3["exec_flops"] + h3["theo_flops"]
            rec["cpu_s"]["arm3_moe"] = round(time.process_time() - t0, 3)
            rec["params"]["arm3_moe"] = m3.count_params()
            rec["active_params"]["arm3_moe"] = m3.count_params()
            rec["memory_kb"]["arm3_moe"] = round(m3.count_params() * 4 / 1024.0, 2)

            # Arm-6 NOUS-HFC-N (FULL 6-step bidirectional cycle!)
            t0 = time.process_time()
            m6 = Arm6_NOUSHFCN(16, 4, hidden_dim=32, latent_dim=8)
            info6 = _hfc_bidirectional_train_cycle(m6, o_tr, a_tr, y_tr, o_va, a_va, y_va_np, steps_jepa, steps_head, approved)
            with torch.no_grad():
                p6 = m6(o_te, a_te, include_hold=False).numpy().ravel()
                z6_tr = m6.encode(o_tr, a_tr).reshape(-1, 8).numpy()
                z6_te = m6.encode(o_te, a_te).reshape(-1, 8).numpy()
            rec["nmse"]["arm6_hfc_n"] = _nmse_np(y_te_c, p6)
            rec["exec_flops"]["arm6_hfc_n"] = info6["exec_flops"]
            rec["theo_flops"]["arm6_hfc_n"] = info6["theo_flops"]
            rec["cpu_s"]["arm6_hfc_n"] = round(time.process_time() - t0, 3)
            rec["params"]["arm6_hfc_n"] = m6.count_params()
            rec["active_params"]["arm6_hfc_n"] = m6.count_active_params()
            rec["memory_kb"]["arm6_hfc_n"] = round(m6.count_params() * 4 / 1024.0, 2)
            rec["arm6_details"] = dict(
                live_cells=info6["live_cells"],
                n_live=len(info6["live_cells"]),
                promoted_kinds=info6["promoted_kinds"],
                search_val_flops=info6["search_val_flops"],
                bidir_grad_norm=info6["bidir_grad_norm"],
                jepa_loss_start=info6["jepa_loss_start"],
                jepa_loss_end=info6["jepa_loss_end"],
                repr_r2=dict(
                    ctrl=linear_probe_r2(z6_tr, s_ctrl_tr, z6_te, s_ctrl_te),
                    passive=linear_probe_r2(z6_tr, s_pass_tr, z6_te, s_pass_te),
                    distractor=linear_probe_r2(z6_tr, d_slow_tr, z6_te, d_slow_te),
                ),
            )
            store.append(rec)
        # Incremental per-root checkpoint so progress can NEVER be lost!
        (RESULTS_DIR / "exp_a_d_stage1_ckpt.json").write_text(
            json.dumps({"per_root_compositional": per_root_comp, "per_root_negative_control": per_root_neg}, indent=2),
            encoding="utf-8",
        )
        print(f"[Exp A/D] root={root} done ({len(per_root_comp)}/{len(roots)}) | elapsed={(time.process_time()-t_stage):.1f}s", flush=True)

    cpu_s = time.process_time() - t_stage
    ledger_append("STAGE1_EXP_AD", cpu_s, {"n_roots_completed": len(per_root_comp)})

    def _summarize(rows: list[dict]) -> dict:
        if not rows:
            return {}
        out_s = dict(
            n_roots=len(rows),
            mean_nmse={a: float(np.mean([r["nmse"][a] for r in rows])) for a in arms},
            mean_exec_flops={a: float(np.mean([r["exec_flops"][a] for r in rows])) for a in arms},
            mean_theo_flops={a: float(np.mean([r["theo_flops"][a] for r in rows])) for a in arms},
            mean_cpu_s={a: float(np.mean([r["cpu_s"][a] for r in rows])) for a in arms},
            mean_active_params={a: float(np.mean([r["active_params"][a] for r in rows])) for a in arms},
            mean_memory_kb={a: float(np.mean([r["memory_kb"][a] for r in rows])) for a in arms},
            hfc_live_cells_mean=float(np.mean([r["arm6_details"]["n_live"] for r in rows])),
            hfc_bidir_grad_norm_mean=float(np.mean([r["arm6_details"]["bidir_grad_norm"] for r in rows])),
            hfc_repr_r2_mean={
                k: float(np.mean([r["arm6_details"]["repr_r2"][k] for r in rows])) for k in ("ctrl", "passive", "distractor")
            },
            arm2_repr_r2_mean={
                k: float(np.mean([r["arm2_repr_r2"][k] for r in rows])) for k in ("ctrl", "passive", "distractor")
            },
            paired_ratios_arm6_vs={
                other: gmean_ci([r["nmse"]["arm6_hfc_n"] / max(r["nmse"][other], 1e-12) for r in rows])
                for other in ("arm0_fresh", "arm2_act_jepa", "arm3_moe")
            },
        )
        return out_s

    res = dict(
        exp="Stage1_Exp_A_and_D_Core4Arm_and_NegControl",
        cpu_seconds=round(cpu_s, 3),
        compositional_summary=_summarize(per_root_comp),
        negative_control_summary=_summarize(per_root_neg),
        per_root_compositional=per_root_comp,
        per_root_negative_control=per_root_neg,
    )
    (RESULTS_DIR / "exp_a_d_stage1.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def run_stage1_exp_e(roots: list[int], steps: int, approved: bool, stage_cap_h: float, total_cap_h: float) -> dict:
    """Exp E: Compensated Poisoning (Usage vs Counterfactual Credit vs Evaluator Truth separated!) +
    REAL Gradient-Driven Shared Encoder Drift (E_repr) distinguishing affected vs independent cells!
    """
    guard_gradient_approval(approved)
    t0 = time.process_time()
    rows = []
    for root in roots:
        if (time.process_time() - t0) / 3600.0 >= stage_cap_h or (ledger_total_cpu_hours() + (time.process_time() - t0) / 3600.0) >= total_cap_h:
            break
        rng = np.random.default_rng(root)
        torch.manual_seed(root)
        spec = make_nonlinear_world_spec(rng, obs_dim=16, n_actions=4)
        ep_tr = [simulate_nonlinear_episode(rng, spec, T=160, regime="compositional_full") for _ in range(4)]
        ep_va = [simulate_nonlinear_episode(rng, spec, T=160, regime="compositional_full") for _ in range(2)]
        ep_te = [simulate_nonlinear_episode(rng, spec, T=160, regime="compositional_full") for _ in range(2)]
        o_tr = torch.tensor(np.stack([e["obs"] for e in ep_tr]))
        a_tr = torch.tensor(np.stack([e["actions"] for e in ep_tr]))
        y_tr = torch.tensor(np.stack([e["y_obs"] for e in ep_tr]))[:, :, None]
        o_va = torch.tensor(np.stack([e["obs"] for e in ep_va]))
        a_va = torch.tensor(np.stack([e["actions"] for e in ep_va]))
        y_va_np = np.stack([e["y_obs"] for e in ep_va]).ravel()
        o_te = torch.tensor(np.stack([e["obs"] for e in ep_te]))
        a_te = torch.tensor(np.stack([e["actions"] for e in ep_te]))
        y_te_c = np.stack([e["y_clean"] for e in ep_te]).ravel()

        m6 = Arm6_NOUSHFCN(16, 4, hidden_dim=32, latent_dim=8)
        _train_jepa(m6, o_tr, a_tr, steps, 4e-3, approved)
        # Inject poisoned cell_bilin_0 (frozen adversarial weights) while repr+state+latch COMPENSATE it!
        with torch.no_grad():
            for p in m6.cells["cell_bilin_0"].parameters():
                p.normal_(0.0, 2.2)
            m6.cell_weights["cell_bilin_0"].fill_(1.0)
        for p in m6.cells["cell_bilin_0"].parameters():
            p.requires_grad_(False)
        m6.cell_weights["cell_bilin_0"].requires_grad_(False)
        for cid in ("cell_state_0", "cell_bilin_0", "cell_latch_0"):
            m6.promote_cell(cid)

        comp_params = [
            p for cid in ("cell_repr_0", "cell_state_0", "cell_latch_0") for p in m6.cells[cid].parameters()
        ] + [m6.cell_weights[cid] for cid in ("cell_repr_0", "cell_state_0", "cell_latch_0")] + [m6.bias]
        _train_head(m6, o_tr, a_tr, y_tr, steps, 6e-3, approved, params_override=comp_params, anneal_latch=True, include_hold=False)

        # Measure THREE distinct metrics: (1) Usage energy share, (2) Counterfactual Forward Credit, (3) Evaluator Truth!
        with torch.no_grad():
            z_va = m6.encode(o_va, a_va)
            p_all_va = m6(o_va, a_va, include_hold=False).numpy().ravel()
            p_all_te = m6(o_te, a_te, include_hold=False).numpy().ravel()
            nmse_before = _nmse_np(y_te_c, p_all_te)

            out_pois = (m6.cell_weights["cell_bilin_0"] * m6.cells["cell_bilin_0"](z_va)).numpy().ravel()
            out_repr = (m6.cell_weights["cell_repr_0"] * m6.cells["cell_repr_0"](z_va)).numpy().ravel()
            # Metric 1: Usage (poison cell is actively producing large nonzero output -> naive usage says "active"!)
            pois_usage_std = float(np.std(out_pois))
            repr_usage_std = float(np.std(out_repr))

            # Metric 2: Counterfactual Forward Credit on ALL cells
            cf_scores = {}
            for cid in ("cell_repr_0", "cell_state_0", "cell_bilin_0", "cell_latch_0"):
                m6.cells[cid].status = "PRUNED"
                p_wo = m6(o_va, a_va, include_hold=False).numpy().ravel()
                cf_scores[cid] = float(counterfactual_forward_credit(y_va_np, p_all_va, p_wo))
                m6.cells[cid].status = "LIVE"

        # Evict any cell with cf <= 1.0 & recalibrate compensating siblings (E_comp!)
        evicted_ids = [cid for cid, sc in cf_scores.items() if sc <= 1.0]
        for cid in evicted_ids:
            m6.cells[cid].status = "PRUNED"
        live_after = m6.live_cell_ids()
        if live_after:
            refit_p = [p for cid in live_after for p in m6.cells[cid].parameters()] + [m6.cell_weights[cid] for cid in live_after] + [m6.bias]
            _train_head(m6, o_tr, a_tr, y_tr, steps // 2, 5e-3, approved, params_override=refit_p, include_hold=False)
        with torch.no_grad():
            nmse_after = _nmse_np(y_te_c, m6(o_te, a_te, include_hold=False).numpy().ravel())

        # Part 2 of Exp E: REAL gradient-driven shared encoder update drift (E_repr) + re-anchoring!
        # Save anchor probes BEFORE encoder gradient drift
        with torch.no_grad():
            z_anchor_before = m6.encode(o_va[:1], a_va[:1]).squeeze(0).numpy()
            m6.cells["cell_repr_0"].anchor_probes = z_anchor_before.copy()
            m6.cells["cell_repr_0"].anchor_outputs = m6.cells["cell_repr_0"](torch.tensor(z_anchor_before[None])).squeeze().numpy()
            out_indep_before = m6.cells["cell_repr_0"](torch.tensor(z_anchor_before[None])).squeeze().numpy()
        # Drive REAL gradient updates on shared encoder on a shifted context episode!
        ep_sh = [simulate_nonlinear_episode(rng, spec, T=160, regime="regime_bilinear", context_shift=0.35) for _ in range(2)]
        o_sh = torch.tensor(np.stack([e["obs"] for e in ep_sh]))
        a_sh = torch.tensor(np.stack([e["actions"] for e in ep_sh]))
        _train_jepa(m6, o_sh, a_sh, 25, 4e-3, approved)
        with torch.no_grad():
            z_anchor_after = m6.encode(o_va[:1], a_va[:1]).squeeze(0).numpy()
            out_before_reanchor = m6.cells["cell_repr_0"](torch.tensor(z_anchor_after[None])).squeeze().numpy()
            drift_err_before_reanchor = float(np.sqrt(np.mean((out_before_reanchor - out_indep_before) ** 2)))
        drift_err_after_reanchor = m6.cells["cell_repr_0"].fit_behavioral_reanchor(z_anchor_after)

        rows.append(dict(
            root=root,
            poison_usage_std=pois_usage_std,
            repr_usage_std=repr_usage_std,
            cf_scores=cf_scores,
            evicted_ids=evicted_ids,
            poison_evicted="cell_bilin_0" in evicted_ids,
            nmse_before_evict=nmse_before,
            nmse_after_evict_recal=nmse_after,
            recovery_ratio=nmse_after / max(nmse_before, 1e-12),
            encoder_grad_drift_err_before_reanchor=drift_err_before_reanchor,
            encoder_grad_drift_err_after_reanchor=drift_err_after_reanchor,
            reanchor_error_reduction_ratio=drift_err_after_reanchor / max(drift_err_before_reanchor, 1e-12),
        ))
        print(f"[Exp E] root={root} done ({len(rows)}/{len(roots)})", flush=True)

    cpu_s = time.process_time() - t0
    ledger_append("STAGE1_EXP_E", cpu_s, {"n_roots": len(rows)})
    res = dict(
        exp="Stage1_Exp_E_Compensated_Poison_and_Encoder_Grad_Drift",
        cpu_seconds=round(cpu_s, 3),
        n_roots=len(rows),
        poison_nonzero_usage_rate=float(np.mean([r["poison_usage_std"] > 0.1 for r in rows])) if rows else 0.0,
        poison_mean_cf_nats=float(np.mean([r["cf_scores"]["cell_bilin_0"] for r in rows])) if rows else 0.0,
        true_repr_mean_cf_nats=float(np.mean([r["cf_scores"]["cell_repr_0"] for r in rows])) if rows else 0.0,
        poison_eviction_rate=float(np.mean([r["poison_evicted"] for r in rows])) if rows else 0.0,
        recovery_nmse_ratio=gmean_ci([r["recovery_ratio"] for r in rows]),
        encoder_drift_reanchor_ratio=gmean_ci([r["reanchor_error_reduction_ratio"] for r in rows]),
        per_root=rows,
    )
    (RESULTS_DIR / "exp_e_stage1.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# =====================================================================
# Stage 2: Remaining 3 Arms (Arm1/4/5) + Exp B + Exp C + Exp F!
# =====================================================================
def run_stage2_rem3_arms(roots: list[int], steps_jepa: int, steps_head: int, approved: bool, total_cap_h: float) -> dict:
    """Completes the full paired 7-arm matrix on the EXACT same roots as Stage 1!"""
    guard_gradient_approval(approved)
    t0 = time.process_time()
    arms = ("arm1_pass_jepa", "arm4_qjepa_2f", "arm5_naive_fl")
    per_root_comp, per_root_neg = [], []

    for root in roots:
        if ledger_total_cpu_hours() + (time.process_time() - t0) / 3600.0 >= total_cap_h:
            break
        rng = np.random.default_rng(root)
        torch.manual_seed(root)
        spec = make_nonlinear_world_spec(rng, obs_dim=16, n_actions=4)

        for mode_name, store in [("compositional_full", per_root_comp), ("homogeneous_nonlinear", per_root_neg)]:
            eps_tr = [simulate_nonlinear_episode(rng, spec, T=160, regime=mode_name) for _ in range(4)]
            eps_va = [simulate_nonlinear_episode(rng, spec, T=160, regime=mode_name) for _ in range(2)]
            eps_te = [simulate_nonlinear_episode(rng, spec, T=160, regime=mode_name) for _ in range(2)]
            o_tr = torch.tensor(np.stack([e["obs"] for e in eps_tr]))
            a_tr = torch.tensor(np.stack([e["actions"] for e in eps_tr]))
            y_tr = torch.tensor(np.stack([e["y_obs"] for e in eps_tr]))[:, :, None]
            o_te = torch.tensor(np.stack([e["obs"] for e in eps_te]))
            a_te = torch.tensor(np.stack([e["actions"] for e in eps_te]))
            y_te_c = np.stack([e["y_clean"] for e in eps_te]).ravel()

            s_ctrl_tr = np.concatenate([e["eval_truth"]["s_ctrl"] for e in eps_tr], axis=0)
            s_ctrl_te = np.concatenate([e["eval_truth"]["s_ctrl"] for e in eps_te], axis=0)
            d_slow_tr = np.concatenate([e["eval_truth"]["d_slow"] for e in eps_tr], axis=0)
            d_slow_te = np.concatenate([e["eval_truth"]["d_slow"] for e in eps_te], axis=0)

            rec = dict(root=root, regime=mode_name, nmse={}, exec_flops={}, theo_flops={}, cpu_s={}, params={}, active_params={}, memory_kb={})

            # Arm-1 Passive JEPA
            ts = time.process_time()
            m1 = Arm1_PassiveJEPAVISReg(16, 4, hidden_dim=32, latent_dim=8)
            j1 = _train_jepa(m1, o_tr, a_tr, steps_jepa, 4e-3, approved)
            h1 = _train_head(m1, o_tr, a_tr, y_tr, steps_head, 5e-3, approved, params_override=m1.readout.parameters())
            with torch.no_grad():
                p1 = m1(o_te, a_te).numpy().ravel()
                z1_tr = m1.encode(o_tr, a_tr).reshape(-1, 8).numpy()
                z1_te = m1.encode(o_te, a_te).reshape(-1, 8).numpy()
            rec["nmse"]["arm1_pass_jepa"] = _nmse_np(y_te_c, p1)
            rec["exec_flops"]["arm1_pass_jepa"] = j1["exec_flops"] + h1["exec_flops"]
            rec["theo_flops"]["arm1_pass_jepa"] = j1["exec_flops"] + h1["theo_flops"]
            rec["cpu_s"]["arm1_pass_jepa"] = round(time.process_time() - ts, 3)
            rec["params"]["arm1_pass_jepa"] = m1.count_params()
            rec["active_params"]["arm1_pass_jepa"] = m1.count_params()
            rec["memory_kb"]["arm1_pass_jepa"] = round(m1.count_params() * 4 / 1024.0, 2)
            rec["arm1_repr_r2"] = dict(
                ctrl=linear_probe_r2(z1_tr, s_ctrl_tr, z1_te, s_ctrl_te),
                distractor=linear_probe_r2(z1_tr, d_slow_tr, z1_te, d_slow_te),
            )

            # Arm-4 QJEPA 2-Fiber
            ts = time.process_time()
            m4 = Arm4_QJEPA2Fiber(16, 4, hidden_dim=32, d_k=4, d_free=4)
            j4 = _train_jepa(m4, o_tr, a_tr, steps_jepa, 4e-3, approved)
            m4_hp = list(m4.F_K.parameters()) + list(m4.G_K.parameters()) + list(m4.P_free.parameters())
            h4 = _train_head(m4, o_tr, a_tr, y_tr, steps_head, 5e-3, approved, params_override=m4_hp)
            with torch.no_grad():
                p4 = m4(o_te, a_te).numpy().ravel()
            rec["nmse"]["arm4_qjepa_2f"] = _nmse_np(y_te_c, p4)
            rec["exec_flops"]["arm4_qjepa_2f"] = j4["exec_flops"] + h4["exec_flops"]
            rec["theo_flops"]["arm4_qjepa_2f"] = j4["exec_flops"] + h4["theo_flops"]
            rec["cpu_s"]["arm4_qjepa_2f"] = round(time.process_time() - ts, 3)
            rec["params"]["arm4_qjepa_2f"] = m4.count_params()
            rec["active_params"]["arm4_qjepa_2f"] = m4.count_params()
            rec["memory_kb"]["arm4_qjepa_2f"] = round(m4.count_params() * 4 / 1024.0, 2)

            # Arm-5 Naive Neural FL (uncalibrated average across heterogeneous cells)
            ts = time.process_time()
            m5 = Arm5_NaiveNeuralFL(16, 4, hidden_dim=32, latent_dim=8)
            j5 = _train_jepa(m5, o_tr, a_tr, steps_jepa, 4e-3, approved)
            h5 = _train_head(m5, o_tr, a_tr, y_tr, steps_head, 5e-3, approved, params_override=m5.cells.parameters())
            with torch.no_grad():
                p5 = m5(o_te, a_te).numpy().ravel()
            rec["nmse"]["arm5_naive_fl"] = _nmse_np(y_te_c, p5)
            rec["exec_flops"]["arm5_naive_fl"] = j5["exec_flops"] + h5["exec_flops"]
            rec["theo_flops"]["arm5_naive_fl"] = j5["exec_flops"] + h5["theo_flops"]
            rec["cpu_s"]["arm5_naive_fl"] = round(time.process_time() - ts, 3)
            rec["params"]["arm5_naive_fl"] = m5.count_params()
            rec["active_params"]["arm5_naive_fl"] = m5.count_params()
            rec["memory_kb"]["arm5_naive_fl"] = round(m5.count_params() * 4 / 1024.0, 2)

            store.append(rec)
        print(f"[Exp D Rem3] root={root} done ({len(per_root_comp)}/{len(roots)})", flush=True)

    cpu_s = time.process_time() - t0
    ledger_append("STAGE2_EXP_D_REM3", cpu_s, {"n_roots": len(per_root_comp)})
    res = dict(
        exp="Stage2_Exp_D_Remaining_3Arms",
        cpu_seconds=round(cpu_s, 3),
        compositional_mean_nmse={a: float(np.mean([r["nmse"][a] for r in per_root_comp])) for a in arms} if per_root_comp else {},
        negative_control_mean_nmse={a: float(np.mean([r["nmse"][a] for r in per_root_neg])) for a in arms} if per_root_neg else {},
        arm1_passive_repr_r2_comp={
            k: float(np.mean([r["arm1_repr_r2"][k] for r in per_root_comp])) for k in ("ctrl", "distractor")
        } if per_root_comp else {},
        per_root_compositional=per_root_comp,
        per_root_negative_control=per_root_neg,
    )
    (RESULTS_DIR / "exp_d_stage2_rem3.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def run_stage2_exp_b(roots: list[int], steps_jepa: int, steps_head: int, approved: bool, total_cap_h: float) -> dict:
    """Exp B: Unlabeled 8D Two-View Parents -> Explicitly separates (1) External Latent Concatenation vs
    (2) Coordinate-Free UnifiedFEM Federation with Poisoned Peer Filtering + Autonomous Composite Promotion!
    Logs parent pre-training FLOPs separately from child adaptation FLOPs.
    """
    guard_gradient_approval(approved)
    t0 = time.process_time()
    rows = []
    for root in roots:
        if ledger_total_cpu_hours() + (time.process_time() - t0) / 3600.0 >= total_cap_h:
            break
        rng = np.random.default_rng(root)
        torch.manual_seed(root)
        spec = make_nonlinear_world_spec(rng, obs_dim=16, n_actions=4)
        ep1 = [simulate_unlabeled_two_view_world(rng, spec, T=160) for _ in range(4)]
        oA1 = torch.tensor(np.stack([e["obs_A"] for e in ep1]))
        oB1 = torch.tensor(np.stack([e["obs_B"] for e in ep1]))
        ac1 = torch.tensor(np.stack([e["actions"] for e in ep1]))

        # Parents A & B learn 100% UNLABELED (ZERO y_obs, ZERO noisy latent targets!)
        pA = Arm2_ActionCJEPA(8, 4, hidden_dim=24, latent_dim=4)
        pB = Arm2_ActionCJEPA(8, 4, hidden_dim=24, latent_dim=4)
        fA = _train_jepa(pA, oA1, ac1, steps_jepa, 4e-3, approved)
        fB = _train_jepa(pB, oB1, ac1, steps_jepa, 4e-3, approved)
        # Also fit a 1-step behavioral readout per parent on Life-1 y_obs ONLY for UnifiedFEM packet emission
        y1o = torch.tensor(np.stack([e["y_obs"] for e in ep1]))[:, :, None]
        hA = _train_head(pA, oA1, ac1, y1o, steps_head // 2, 5e-3, approved, params_override=pA.readout.parameters())
        hB = _train_head(pB, oB1, ac1, y1o, steps_head // 2, 5e-3, approved, params_override=pB.readout.parameters())
        parent_flops = fA["exec_flops"] + fB["exec_flops"] + hA["exec_flops"] + hB["exec_flops"]

        # Child Life 2: 4 episodes strict Episode-Level Full Forward (FF, e=1..3)!
        ep2 = [simulate_unlabeled_two_view_world(rng, spec, T=160) for _ in range(4)]
        oA2 = torch.tensor(np.stack([e["obs_A"] for e in ep2]))
        oB2 = torch.tensor(np.stack([e["obs_B"] for e in ep2]))
        oF2 = torch.tensor(np.stack([e["obs_full"] for e in ep2]))
        ac2 = torch.tensor(np.stack([e["actions"] for e in ep2]))
        y2o = torch.tensor(np.stack([e["y_obs"] for e in ep2]))[:, :, None]
        y2c = np.stack([e["y_clean"] for e in ep2])

        with torch.no_grad():
            zA2 = pA.encode(oA2, ac2)
            zB2 = pB.encode(oB2, ac2)
            zAB2 = torch.cat([zA2, zB2], dim=-1)  # (4, 160, 8)
            # Coordinate-free behavioral outputs from Parent A & Parent B (+ 2 poisoned/random distractor FEMs!)
            uA2 = pA(oA2, ac2).squeeze(-1).numpy()  # (4, 160)
            uB2 = pB(oB2, ac2).squeeze(-1).numpy()  # (4, 160)
            uP1 = rng.normal(0.0, 2.0, (4, 160)).astype(np.float32)  # Poisoned peer 1
            uP2 = -1.5 * uA2 + rng.normal(0.0, 1.5, (4, 160)).astype(np.float32)  # Adversarial peer 2

        # Gate incoming behavioral FEMs via UnifiedFEM Three-Stage Barrier on episode 0 (tr=100, val=60)!
        X_loc_tr = ep2[0]["obs_full"][:100]
        X_loc_va = ep2[0]["obs_full"][100:]
        y_loc_tr = ep2[0]["y_obs"][:100]
        y_loc_va = ep2[0]["y_obs"][100:]
        def _mk_fems(sl):
            return [
                UnifiedFEM("parent_A", "viewA", "BORROWED_PRIOR", uA2[0, sl], np.zeros(0), X_loc_tr.mean(0), 10.0),
                UnifiedFEM("parent_B", "viewB", "BORROWED_PRIOR", uB2[0, sl], np.zeros(0), X_loc_tr.mean(0), 10.0),
                UnifiedFEM("poison_1", "bad", "BORROWED_PRIOR", uP1[0, sl], np.zeros(0), X_loc_tr.mean(0), 10.0),
                UnifiedFEM("poison_2", "bad", "BORROWED_PRIOR", uP2[0, sl], np.zeros(0), X_loc_tr.mean(0), 10.0),
            ]
        fem_gate = ingest_unified_fems(
            X_loc_tr, y_loc_tr, X_loc_va, y_loc_va, ep2[1]["obs_full"],
            _mk_fems(slice(0, 100)), _mk_fems(slice(100, 160)),
            [UnifiedFEM(n, "t", "BORROWED_PRIOR", arr[1], np.zeros(0), X_loc_tr.mean(0), 10.0)
             for n, arr in [("parent_A", uA2), ("parent_B", uB2), ("poison_1", uP1), ("poison_2", uP2)]],
            cf_threshold_nats=1.5,
        )
        admitted_fems = fem_gate["admitted_ids"]
        poison_rejected = ("poison_1" not in admitted_fems) and ("poison_2" not in admitted_fems)
        true_parents_admitted = int("parent_A" in admitted_fems) + int("parent_B" in admitted_fems)

        # Build UnifiedFEM behavioral stream STRICTLY from admitted peers (NO silent cheat fallback!)
        peer_bank = {"parent_A": uA2, "parent_B": uB2, "poison_1": uP1, "poison_2": uP2}
        if admitted_fems:
            fem_cols = [peer_bank[k] for k in admitted_fems]
            fem_stream = torch.tensor(np.stack(fem_cols, axis=-1), dtype=torch.float32)  # (4, 160, K_admit)
        else:
            # No peers passed Three-Stage Barrier -> zero-feature local fallback (honest rejection!)
            fem_stream = torch.zeros((4, 160, 1), dtype=torch.float32)

        m_concat = NeuralCompositeSpecialist("ext_concat_UAB", n_parents=8, hidden_dim=8)
        m_fem_comp = NeuralCompositeSpecialist("fem_comp_UAB", n_parents=fem_stream.shape[-1], hidden_dim=8)
        m_fr = Arm0_FreshGRUMLP(16, 4, hidden_dim=36)
        m_iso = Arm0_FreshGRUMLP(8, 4, hidden_dim=24)

        opt_cc = torch.optim.Adam(m_concat.parameters(), lr=6e-3)
        opt_fm = torch.optim.Adam(m_fem_comp.parameters(), lr=6e-3)
        opt_fr = torch.optim.Adam(m_fr.parameters(), lr=5e-3)
        opt_is = torch.optim.Adam(m_iso.parameters(), lr=5e-3)

        e_cc, e_fm, e_fr, e_is = [], [], [], []
        n_sub = max(steps_head // 2, 30)
        child_fem_flops = 0
        for ep_idx in range(1, 4):
            for st in range(n_sub):
                tp = max(0.10, 1.0 - 0.9 * st / max(n_sub - 1, 1))
                m_concat.latch.temp = tp
                m_fem_comp.latch.temp = tp
                execute_gradient_step(F.mse_loss(m_concat(zAB2[:ep_idx]), y2o[:ep_idx]), opt_cc, approved, params=m_concat.parameters())
                execute_gradient_step(F.mse_loss(m_fem_comp(fem_stream[:ep_idx]), y2o[:ep_idx]), opt_fm, approved, params=m_fem_comp.parameters())
                execute_gradient_step(F.mse_loss(m_fr(oF2[:ep_idx], ac2[:ep_idx]), y2o[:ep_idx]), opt_fr, approved, params=m_fr.parameters())
                execute_gradient_step(F.mse_loss(m_iso(oA2[:ep_idx], ac2[:ep_idx]), y2o[:ep_idx]), opt_is, approved, params=m_iso.parameters())
                child_fem_flops += int(m_fem_comp.count_step_flops() * 3 * ep_idx * 160)
            with torch.no_grad():
                e_cc.append(_nmse_np(y2c[ep_idx], m_concat(zAB2[ep_idx : ep_idx + 1]).numpy().ravel()))
                e_fm.append(_nmse_np(y2c[ep_idx], m_fem_comp(fem_stream[ep_idx : ep_idx + 1]).numpy().ravel()))
                e_fr.append(_nmse_np(y2c[ep_idx], m_fr(oF2[ep_idx : ep_idx + 1], ac2[ep_idx : ep_idx + 1]).numpy().ravel()))
                e_is.append(_nmse_np(y2c[ep_idx], m_iso(oA2[ep_idx : ep_idx + 1], ac2[ep_idx : ep_idx + 1]).numpy().ravel()))

        gm = lambda xs: float(np.exp(np.mean(np.log(np.maximum(xs, 1e-12)))))
        rows.append(dict(
            root=root,
            admitted_fems=admitted_fems,
            true_parents_admitted=true_parents_admitted,
            poison_rejected=poison_rejected,
            comm_bytes=fem_gate["comm_bytes"],
            parent_pretrain_flops=parent_flops,
            child_fem_adapt_flops=child_fem_flops,
            ff_nmse=dict(external_concat=gm(e_cc), unified_fem_comp=gm(e_fm), fresh_16d=gm(e_fr), isolated_viewA=gm(e_is)),
        ))
        print(f"[Exp B] root={root} done ({len(rows)}/{len(roots)}) admitted={admitted_fems}", flush=True)

    cpu_s = time.process_time() - t0
    ledger_append("STAGE2_EXP_B", cpu_s, {"n_roots": len(rows)})
    res = dict(
        exp="Stage2_Exp_B_Unlabeled_Coop_UnifiedFEM_vs_ExternalConcat",
        cpu_seconds=round(cpu_s, 3),
        n_roots=len(rows),
        mean_true_parents_admitted=float(np.mean([r["true_parents_admitted"] for r in rows])) if rows else 0.0,
        poison_peer_rejection_rate=float(np.mean([r["poison_rejected"] for r in rows])) if rows else 0.0,
        mean_parent_pretrain_flops=float(np.mean([r["parent_pretrain_flops"] for r in rows])) if rows else 0.0,
        mean_child_fem_adapt_flops=float(np.mean([r["child_fem_adapt_flops"] for r in rows])) if rows else 0.0,
        mean_comm_bytes=float(np.mean([r["comm_bytes"] for r in rows])) if rows else 0.0,
        ff_unified_fem_vs_fresh=gmean_ci([r["ff_nmse"]["unified_fem_comp"] / max(r["ff_nmse"]["fresh_16d"], 1e-12) for r in rows]),
        ff_unified_fem_vs_isolated=gmean_ci([r["ff_nmse"]["unified_fem_comp"] / max(r["ff_nmse"]["isolated_viewA"], 1e-12) for r in rows]),
        ff_external_concat_vs_fresh=gmean_ci([r["ff_nmse"]["external_concat"] / max(r["ff_nmse"]["fresh_16d"], 1e-12) for r in rows]),
        ff_unified_fem_vs_external_concat=gmean_ci([r["ff_nmse"]["unified_fem_comp"] / max(r["ff_nmse"]["external_concat"], 1e-12) for r in rows]),
        per_root=rows,
    )
    (RESULTS_DIR / "exp_b_stage2.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def run_stage2_exp_c(roots: list[int], steps_jepa: int, steps_head: int, approved: bool, total_cap_h: float) -> dict:
    """Exp C: ACTUAL Bidirectional Knowledge -> JEPA Representation Learning (4 Arms!):
      1. no_know_jepa      : Fresh Life-2 JEPA with cell_req_fn = None
      2. know_bidir        : Life-1 certified cells guide Life-2 JEPA via differentiable cell_req_fn!
      3. rand_know_bidir   : Random unlearned cells guide Life-2 JEPA via cell_req_fn (control!)
      4. poison_guarded    : Poisoned cells injected -> detected by CF credit & stripped before distorting JEPA!
    Evaluates BOTH Life-2 JEPA latent R^2 (passive cause, controllable, distractor leakage) AND downstream FF NMSE!
    """
    guard_gradient_approval(approved)
    t0 = time.process_time()
    rows = []
    for root in roots:
        if ledger_total_cpu_hours() + (time.process_time() - t0) / 3600.0 >= total_cap_h:
            break
        rng = np.random.default_rng(root)
        torch.manual_seed(root)
        spec = make_nonlinear_world_spec(rng, obs_dim=16, n_actions=4)

        # Life 1: Learn genuine cells & encoder on compositional_full
        ep1_tr = [simulate_nonlinear_episode(rng, spec, T=160, regime="compositional_full") for _ in range(4)]
        ep1_va = [simulate_nonlinear_episode(rng, spec, T=160, regime="compositional_full") for _ in range(2)]
        o1_tr = torch.tensor(np.stack([e["obs"] for e in ep1_tr]))
        a1_tr = torch.tensor(np.stack([e["actions"] for e in ep1_tr]))
        y1_tr = torch.tensor(np.stack([e["y_obs"] for e in ep1_tr]))[:, :, None]
        o1_va = torch.tensor(np.stack([e["obs"] for e in ep1_va]))
        a1_va = torch.tensor(np.stack([e["actions"] for e in ep1_va]))
        y1_va_np = np.stack([e["y_obs"] for e in ep1_va]).ravel()

        life1_mod = Arm6_NOUSHFCN(16, 4, hidden_dim=32, latent_dim=8)
        _hfc_bidirectional_train_cycle(life1_mod, o1_tr, a1_tr, y1_tr, o1_va, a1_va, y1_va_np, steps_jepa, steps_head, approved)

        # Life 2: Context-shifted new life (small training experience: 2 episodes tr, 1 val, 2 te!)
        ep2_tr = [simulate_nonlinear_episode(rng, spec, T=160, regime="compositional_full", context_shift=0.15) for _ in range(2)]
        ep2_va = [simulate_nonlinear_episode(rng, spec, T=160, regime="compositional_full", context_shift=0.15) for _ in range(1)]
        ep2_te = [simulate_nonlinear_episode(rng, spec, T=160, regime="compositional_full", context_shift=0.15) for _ in range(2)]
        o2_tr = torch.tensor(np.stack([e["obs"] for e in ep2_tr]))
        a2_tr = torch.tensor(np.stack([e["actions"] for e in ep2_tr]))
        y2_tr = torch.tensor(np.stack([e["y_obs"] for e in ep2_tr]))[:, :, None]
        o2_va = torch.tensor(np.stack([e["obs"] for e in ep2_va]))
        a2_va = torch.tensor(np.stack([e["actions"] for e in ep2_va]))
        y2_va_np = np.stack([e["y_obs"] for e in ep2_va]).ravel()
        o2_te = torch.tensor(np.stack([e["obs"] for e in ep2_te]))
        a2_te = torch.tensor(np.stack([e["actions"] for e in ep2_te]))
        y2_te_c = np.stack([e["y_clean"] for e in ep2_te]).ravel()

        s_pass_tr = np.concatenate([e["eval_truth"]["s_pass"] for e in ep2_tr], axis=0)
        s_pass_te = np.concatenate([e["eval_truth"]["s_pass"] for e in ep2_te], axis=0)
        d_slow_tr = np.concatenate([e["eval_truth"]["d_slow"] for e in ep2_tr], axis=0)
        d_slow_te = np.concatenate([e["eval_truth"]["d_slow"] for e in ep2_te], axis=0)

        def _eval_life2_arm(mode: str) -> dict:
            m = Arm6_NOUSHFCN(16, 4, hidden_dim=32, latent_dim=8)
            for cid in m.cells:
                m.promote_cell(cid)
            req_fn = None
            gate_passed = None
            poison_caught = False

            if mode == "know_bidir":
                # Check Life-1 borrowed cells on Life-2 o2_va in sender's frame (same pre-transfer gate as poison_guarded!)
                with torch.no_grad():
                    p_good = life1_mod(o2_va, a2_va, include_hold=False).numpy().ravel()
                    p_zero = np.full_like(y2_va_np, float(np.mean(y2_va_np)))
                    cf_good = counterfactual_forward_credit(y2_va_np, p_good, p_zero)
                    gate_passed = bool(cf_good > 0.0)
                # Borrow certified Life-1 cells strictly as frozen BORROWED_PRIOR request senders into fresh Life-2 JEPA!
                m.cells.load_state_dict(copy.deepcopy(life1_mod.cells.state_dict()))
                m.cell_weights.load_state_dict(copy.deepcopy(life1_mod.cell_weights.state_dict()))
                for cid in m.cells:
                    m.cells[cid].status = life1_mod.cells[cid].status
                for p in m.cells.parameters():
                    p.requires_grad_(False)
                req_fn = lambda mod, ob, ab: F.mse_loss(mod(ob, ab, include_hold=False), y2_tr)
            elif mode == "rand_know_bidir":
                # Random unlearned cells sending requests into fresh Life-2 JEPA (same y2_tr signal control!)
                for p in m.cells.parameters():
                    p.requires_grad_(False)
                req_fn = lambda mod, ob, ab: F.mse_loss(mod(ob, ab, include_hold=False), y2_tr)
            elif mode in ("poison_guarded", "poison_unguarded"):
                # Inject poisoned Life-1 cells (adversarial weights) evaluated in sender's frame (life1_mod.encoder)
                pois_sender = copy.deepcopy(life1_mod)
                with torch.no_grad():
                    for p in pois_sender.cells.parameters():
                        p.normal_(0.0, 2.5)
                    p_pois = pois_sender(o2_va, a2_va, include_hold=False).numpy().ravel()
                    p_zero = np.full_like(y2_va_np, float(np.mean(y2_va_np)))
                    cf_check = counterfactual_forward_credit(y2_va_np, p_pois, p_zero)
                    gate_passed = bool(cf_check > 0.0)
                if mode == "poison_guarded" and cf_check <= 0.0:
                    # R4 Relaxation: strip poisoned borrowed cells BEFORE they distort JEPA!
                    poison_caught = True
                    req_fn = None
                else:
                    # Unguarded (or failed gate): poisoned cells actively distort Life-2 JEPA!
                    m.cells.load_state_dict(copy.deepcopy(pois_sender.cells.state_dict()))
                    m.cell_weights.load_state_dict(copy.deepcopy(pois_sender.cell_weights.state_dict()))
                    for cid in m.cells:
                        m.cells[cid].status = pois_sender.cells[cid].status
                    for p in m.cells.parameters():
                        p.requires_grad_(False)
                    req_fn = lambda mod, ob, ab: F.mse_loss(mod(ob, ab, include_hold=False), y2_tr)

            j_res = _train_jepa(m, o2_tr, a2_tr, steps_jepa, 4e-3, approved, cell_req_fn=req_fn)
            # Re-enable cell plasticity & adapt cells on updated Life-2 JEPA representation
            for p in m.cells.parameters():
                p.requires_grad_(True)
            hp = list(m.cells.parameters()) + list(m.cell_weights.parameters()) + [m.bias]
            _train_head(m, o2_tr, a2_tr, y2_tr, steps_head // 2, 5e-3, approved, params_override=hp, anneal_latch=True, include_hold=False)
            with torch.no_grad():
                p_te = m(o2_te, a2_te, include_hold=False).numpy().ravel()
                z_tr = m.encode(o2_tr, a2_tr).reshape(-1, 8).numpy()
                z_te = m.encode(o2_te, a2_te).reshape(-1, 8).numpy()
            return dict(
                nmse=_nmse_np(y2_te_c, p_te),
                passive_r2=linear_probe_r2(z_tr, s_pass_tr, z_te, s_pass_te),
                distractor_r2=linear_probe_r2(z_tr, d_slow_tr, z_te, d_slow_te),
                bidir_grad_norm=j_res["bidir_grad_norm_mean"],
                gate_passed=gate_passed,
                poison_caught=poison_caught,
            )

        rows.append(dict(
            root=root,
            no_know_jepa=_eval_life2_arm("no_know_jepa"),
            know_bidir=_eval_life2_arm("know_bidir"),
            rand_know_bidir=_eval_life2_arm("rand_know_bidir"),
            poison_guarded=_eval_life2_arm("poison_guarded"),
            poison_unguarded=_eval_life2_arm("poison_unguarded"),
        ))
        print(f"[Exp C] root={root} done ({len(rows)}/{len(roots)})", flush=True)

    cpu_s = time.process_time() - t0
    ledger_append("STAGE2_EXP_C", cpu_s, {"n_roots": len(rows)})
    res = dict(
        exp="Stage2_Exp_C_Bidirectional_Knowledge_to_JEPA",
        cpu_seconds=round(cpu_s, 3),
        n_roots=len(rows),
        know_bidir_vs_no_know=gmean_ci([r["know_bidir"]["nmse"] / max(r["no_know_jepa"]["nmse"], 1e-12) for r in rows]),
        know_bidir_vs_rand_know=gmean_ci([r["know_bidir"]["nmse"] / max(r["rand_know_bidir"]["nmse"], 1e-12) for r in rows]),
        rand_know_vs_no_know=gmean_ci([r["rand_know_bidir"]["nmse"] / max(r["no_know_jepa"]["nmse"], 1e-12) for r in rows]),
        poison_guarded_vs_no_know=gmean_ci([r["poison_guarded"]["nmse"] / max(r["no_know_jepa"]["nmse"], 1e-12) for r in rows]),
        poison_guarded_vs_unguarded=gmean_ci([r["poison_guarded"]["nmse"] / max(r["poison_unguarded"]["nmse"], 1e-12) for r in rows]),
        good_know_gate_pass_rate=float(np.mean([bool(r["know_bidir"]["gate_passed"]) for r in rows])) if rows else 0.0,
        poison_pre_jepa_caught_rate=float(np.mean([r["poison_guarded"]["poison_caught"] for r in rows])) if rows else 0.0,
        mean_passive_r2={
            k: float(np.mean([r[k]["passive_r2"] for r in rows]))
            for k in ("no_know_jepa", "know_bidir", "rand_know_bidir", "poison_guarded", "poison_unguarded")
        } if rows else {},
        mean_bidir_grad_norm=float(np.mean([r["know_bidir"]["bidir_grad_norm"] for r in rows])) if rows else 0.0,
        per_root=rows,
    )
    (RESULTS_DIR / "exp_c_stage2.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def run_stage2_exp_f(roots: list[int], steps_per_life: int, approved: bool, total_cap_h: float) -> dict:
    """Exp F: 8-Life Open-Ended Expanding World vs 6-Life Fixed-World Saturation (Section 7 & LCN Prop. 4)!
    Explicitly executes Level-4 dynamic runtime cell spawning (`spawn_dynamic_cell`), archiving (`HISTORICAL`),
    and returning-regime reactivation while charging ALL creation/search/training/active FLOPs!
    """
    guard_gradient_approval(approved)
    t0 = time.process_time()
    open_schedule = [
        "compositional_full",
        "regime_bilinear",
        "regime_latch",
        "compositional_full",     # Return 1
        "regime_velocity_state",  # New structure!
        "regime_open_novel",      # New higher-order structure!
        "regime_latch",           # Return 2
        "regime_open_novel",      # Return 3
    ]
    fixed_schedule = ["compositional_full"] * 6

    rows_open, rows_fixed = [], []
    for root in roots:
        if ledger_total_cpu_hours() + (time.process_time() - t0) / 3600.0 >= total_cap_h:
            break
        rng = np.random.default_rng(root)
        torch.manual_seed(root)
        spec = make_nonlinear_world_spec(rng, obs_dim=16, n_actions=4)

        for track_name, sched, store in [("open_ended_8life", open_schedule, rows_open), ("fixed_world_6life", fixed_schedule, rows_fixed)]:
            m2 = Arm2_ActionCJEPA(16, 4, hidden_dim=32, latent_dim=8)
            m3 = Arm3_ComputeMatchedNeuralMoE(16, 4, hidden_dim=32, latent_dim=8, n_experts=4, top_k=2, expert_hidden=8)
            m6 = Arm6_NOUSHFCN(16, 4, hidden_dim=32, latent_dim=8)

            # Shared initial JEPA warm-start on Life 0 unlabeled stream (identical across all 3 arms!)
            ep0 = [simulate_nonlinear_episode(rng, spec, T=160, regime=sched[0]) for _ in range(3)]
            o0 = torch.tensor(np.stack([e["obs"] for e in ep0]))
            a0 = torch.tensor(np.stack([e["actions"] for e in ep0]))
            f2_pre = _train_jepa(m2, o0, a0, steps_per_life, 4e-3, approved)["exec_flops"]
            f3_pre = _train_jepa(m3, o0, a0, steps_per_life, 4e-3, approved)["exec_flops"]
            f6_pre = _train_jepa(m6, o0, a0, steps_per_life, 4e-3, approved)["exec_flops"]

            life_nmse = {"arm2": [], "arm3_moe": [], "arm6_hfc": []}
            tot_flops = {"arm2": f2_pre, "arm3_moe": f3_pre, "arm6_hfc": f6_pre}
            hfc_spawn_events = 0
            hfc_reactivations = 0
            hfc_creation_search_flops = 0

            for l_idx, reg_name in enumerate(sched):
                ep_tr = [simulate_nonlinear_episode(rng, spec, T=160, regime=reg_name) for _ in range(2)]
                ep_va = [simulate_nonlinear_episode(rng, spec, T=160, regime=reg_name) for _ in range(1)]
                ep_te = [simulate_nonlinear_episode(rng, spec, T=160, regime=reg_name) for _ in range(1)]
                o_tr = torch.tensor(np.stack([e["obs"] for e in ep_tr]))
                a_tr = torch.tensor(np.stack([e["actions"] for e in ep_tr]))
                y_tr = torch.tensor(np.stack([e["y_obs"] for e in ep_tr]))[:, :, None]
                o_va = torch.tensor(np.stack([e["obs"] for e in ep_va]))
                a_va = torch.tensor(np.stack([e["actions"] for e in ep_va]))
                y_va_np = np.stack([e["y_obs"] for e in ep_va]).ravel()
                o_te = torch.tensor(np.stack([e["obs"] for e in ep_te]))
                a_te = torch.tensor(np.stack([e["actions"] for e in ep_te]))
                y_te_c = np.stack([e["y_clean"] for e in ep_te]).ravel()

                # Arm-2 continual update
                h2 = _train_head(m2, o_tr, a_tr, y_tr, steps_per_life, 5e-3, approved, params_override=m2.readout.parameters())
                tot_flops["arm2"] += h2["exec_flops"]
                with torch.no_grad():
                    life_nmse["arm2"].append(_nmse_np(y_te_c, m2(o_te, a_te).numpy().ravel()))

                # Arm-3 MoE continual update
                m3_p = list(m3.router.parameters()) + list(m3.experts.parameters())
                h3 = _train_head(m3, o_tr, a_tr, y_tr, steps_per_life, 5e-3, approved, params_override=m3_p)
                tot_flops["arm3_moe"] += h3["exec_flops"]
                with torch.no_grad():
                    life_nmse["arm3_moe"].append(_nmse_np(y_te_c, m3(o_te, a_te).numpy().ravel()))

                # Arm-6 NOUS-HFC-N: check HISTORICAL reactivation first, else Level-4 dynamic spawn on residual!
                B_v, T_v, _ = o_va.shape
                life_creation_search_flops = 0
                reactivated = False
                if m6.historical_cell_ids():
                    with torch.no_grad():
                        p_cur = m6(o_va, a_va, include_hold=False).numpy().ravel()
                        life_creation_search_flops += int(m6.count_executed_step_flops(include_hold=False) * B_v * T_v)
                        base_c = forward_prequential_code_nats(y_va_np, p_cur)
                        for hcid in list(m6.historical_cell_ids()):
                            m6.reactivate_cell(hcid)
                            p_try = m6(o_va, a_va, include_hold=False).numpy().ravel()
                            life_creation_search_flops += int(m6.count_executed_step_flops(include_hold=False) * B_v * T_v)
                            if base_c - forward_prequential_code_nats(y_va_np, p_try) > 3.0:
                                reactivated = True
                                hfc_reactivations += 1
                                break
                            m6.archive_cell(hcid)

                if l_idx == 0:
                    for cid in list(m6.cells.keys()):
                        m6.promote_cell(cid)
                elif not reactivated and len(m6.cells) < 8:
                    # Check if residual on o_va is high -> Level-4 dynamic spawn of brand-new cell!
                    with torch.no_grad():
                        cur_nmse = _nmse_np(y_va_np, m6(o_va, a_va, include_hold=False).numpy().ravel())
                        life_creation_search_flops += int(m6.count_executed_step_flops(include_hold=False) * B_v * T_v)
                    if cur_nmse > 0.35:
                        kind_cycle = ("neural_state", "neural_event_latch", "neural_bilinear", "neural_repr")
                        new_cid = m6.spawn_dynamic_cell(kind_cycle[l_idx % len(kind_cycle)], tag=f"L{l_idx}")
                        hfc_spawn_events += 1
                        new_p = list(m6.cells[new_cid].parameters()) + [m6.cell_weights[new_cid]]
                        hn = _train_head(m6, o_tr, a_tr, y_tr, steps_per_life // 2, 6e-3, approved, params_override=new_p, anneal_latch=True, include_hold=True)
                        life_creation_search_flops += hn["exec_flops"]
                        m6.promote_cell(new_cid)

                # Adapt LIVE cells on current life, then archive non-contributing cells to HISTORICAL (0 active FLOPs!)
                live_ids = m6.live_cell_ids()
                lp = [p for cid in live_ids for p in m6.cells[cid].parameters()] + [m6.cell_weights[cid] for cid in live_ids] + [m6.bias]
                h6 = _train_head(m6, o_tr, a_tr, y_tr, steps_per_life // 2, 5e-3, approved, params_override=lp, anneal_latch=True, include_hold=False)
                with torch.no_grad():
                    p_all_v = m6(o_va, a_va, include_hold=False).numpy().ravel()
                    life_creation_search_flops += int(m6.count_executed_step_flops(include_hold=False) * B_v * T_v)
                    for cid in list(m6.live_cell_ids()):
                        if len(m6.live_cell_ids()) <= 2:
                            break
                        m6.archive_cell(cid)
                        p_wo = m6(o_va, a_va, include_hold=False).numpy().ravel()
                        life_creation_search_flops += int(m6.count_executed_step_flops(include_hold=False) * B_v * T_v)
                        if counterfactual_forward_credit(y_va_np, p_all_v, p_wo) > 1.5:
                            m6.reactivate_cell(cid)
                    life_nmse["arm6_hfc"].append(_nmse_np(y_te_c, m6(o_te, a_te, include_hold=False).numpy().ravel()))
                hfc_creation_search_flops += life_creation_search_flops
                tot_flops["arm6_hfc"] += h6["exec_flops"] + life_creation_search_flops

            gm = lambda xs: float(np.exp(np.mean(np.log(np.maximum(xs, 1e-12)))))
            store.append(dict(
                root=root,
                life_nmse=life_nmse,
                gmean_nmse={k: gm(v) for k, v in life_nmse.items()},
                total_exec_flops=tot_flops,
                hfc_creation_search_flops=hfc_creation_search_flops,
                hfc_level4_spawns=hfc_spawn_events,
                hfc_reactivations=hfc_reactivations,
                hfc_final_live=len(m6.live_cell_ids()),
                hfc_final_historical=len(m6.historical_cell_ids()),
            ))
        print(f"[Exp F] root={root} done ({len(rows_open)}/{len(roots)})", flush=True)

    cpu_s = time.process_time() - t0
    ledger_append("STAGE2_EXP_F", cpu_s, {"n_roots_open": len(rows_open), "n_roots_fixed": len(rows_fixed)})

    def _sum_track(rows: list[dict]) -> dict:
        if not rows:
            return {}
        return dict(
            n_roots=len(rows),
            hfc_vs_arm3_moe=gmean_ci([r["gmean_nmse"]["arm6_hfc"] / max(r["gmean_nmse"]["arm3_moe"], 1e-12) for r in rows]),
            hfc_vs_arm2_jepa=gmean_ci([r["gmean_nmse"]["arm6_hfc"] / max(r["gmean_nmse"]["arm2"], 1e-12) for r in rows]),
            mean_level4_spawns=float(np.mean([r["hfc_level4_spawns"] for r in rows])),
            mean_reactivations=float(np.mean([r["hfc_reactivations"] for r in rows])),
            mean_final_live_cells=float(np.mean([r["hfc_final_live"] for r in rows])),
            mean_total_flops={k: float(np.mean([r["total_exec_flops"][k] for r in rows])) for k in ("arm2", "arm3_moe", "arm6_hfc")},
            per_life_mean_hfc=[float(np.mean([r["life_nmse"]["arm6_hfc"][i] for r in rows])) for i in range(len(rows[0]["life_nmse"]["arm6_hfc"]))],
            per_life_mean_moe=[float(np.mean([r["life_nmse"]["arm3_moe"][i] for r in rows])) for i in range(len(rows[0]["life_nmse"]["arm3_moe"]))],
        )

    res = dict(
        exp="Stage2_Exp_F_OpenEnded_vs_Fixed_Saturation",
        cpu_seconds=round(cpu_s, 3),
        open_ended_8life_summary=_sum_track(rows_open),
        fixed_world_6life_summary=_sum_track(rows_fixed),
        per_root_open=rows_open,
        per_root_fixed=rows_fixed,
    )
    (RESULTS_DIR / "exp_f_stage2.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    global RESULTS_DIR
    parser = argparse.ArgumentParser(description="FOUNDATION-014 Track N Neural Runner (Approved Option 2)")
    parser.add_argument("--stage", choices=["probe", "smoke", "stage1", "stage2"], required=True)
    parser.add_argument("--approve-gradient-execution", action="store_true")
    parser.add_argument("--n-roots", type=int, default=8)
    parser.add_argument("--steps-jepa", type=int, default=120)
    parser.add_argument("--steps-head", type=int, default=120)
    parser.add_argument("--steps-life", type=int, default=70)
    parser.add_argument("--stage-cap-h", type=float, default=1.45)
    parser.add_argument("--total-cap-h", type=float, default=4.90)
    args = parser.parse_args()

    guard_gradient_approval(args.approve_gradient_execution)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.stage == "probe":
        out = run_g_probe(True)
        print("[G-PROBE]", json.dumps(out, indent=2))
        return

    if args.stage == "smoke":
        # End-to-end 1-root 4-step smoke test of ALL 6 experiments (writes to results/_smoke_tmp/, logs real CPU to ledger!)
        orig_dir = RESULTS_DIR
        RESULTS_DIR = orig_dir / "_smoke_tmp"
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        try:
            run_stage1_exp_ad([867991], 4, 4, True, 0.2, 4.9)
            run_stage1_exp_e([867992], 4, True, 0.2, 4.9)
            run_stage2_rem3_arms([867991], 4, 4, True, 4.9)
            run_stage2_exp_b([867993], 4, 4, True, 4.9)
            run_stage2_exp_c([867994], 4, 4, True, 4.9)
            run_stage2_exp_f([867995], 4, True, 4.9)
            print("[SMOKE_ALL_6_PASS] All 6 Stage1+Stage2 pipelines & summary formatters executed cleanly!", flush=True)
        finally:
            RESULTS_DIR = orig_dir
        return

    if args.stage == "stage1":
        r_ad = run_stage1_exp_ad(
            list(range(867101, 867101 + args.n_roots)), args.steps_jepa, args.steps_head, True, args.stage_cap_h * 0.78, args.total_cap_h
        )
        print("[STAGE1 Exp A/D]", json.dumps(r_ad["compositional_summary"], indent=2))
        print("[STAGE1 NegCtrl]", json.dumps(r_ad["negative_control_summary"], indent=2))
        r_e = run_stage1_exp_e(
            list(range(867501, 867501 + args.n_roots)), max(args.steps_head // 2, 60), True, args.stage_cap_h * 0.22, args.total_cap_h
        )
        print("[STAGE1 Exp E]", json.dumps({k: v for k, v in r_e.items() if k != "per_root"}, indent=2))
        print(f"[STAGE1 DONE] Ledger total CPU-h = {ledger_total_cpu_hours():.4f} / 5.0000")
        return

    if args.stage == "stage2":
        r_rem = run_stage2_rem3_arms(
            list(range(867101, 867101 + args.n_roots)), args.steps_jepa, args.steps_head, True, args.total_cap_h
        )
        print("[STAGE2 Exp D Rem3]", json.dumps({k: v for k, v in r_rem.items() if not k.startswith("per_root")}, indent=2))
        r_b = run_stage2_exp_b(
            list(range(867201, 867201 + args.n_roots)), args.steps_jepa, args.steps_head, True, args.total_cap_h
        )
        print("[STAGE2 Exp B]", json.dumps({k: v for k, v in r_b.items() if k != "per_root"}, indent=2))
        r_c = run_stage2_exp_c(
            list(range(867301, 867301 + args.n_roots)), args.steps_jepa, args.steps_head, True, args.total_cap_h
        )
        print("[STAGE2 Exp C]", json.dumps({k: v for k, v in r_c.items() if k != "per_root"}, indent=2))
        r_f = run_stage2_exp_f(
            list(range(867601, 867601 + args.n_roots)), args.steps_life, True, args.total_cap_h
        )
        print("[STAGE2 Exp F]", json.dumps({k: v for k, v in r_f.items() if not k.startswith("per_root")}, indent=2))
        print(f"[STAGE2 DONE] Ledger total CPU-h = {ledger_total_cpu_hours():.4f} / 5.0000")


if __name__ == "__main__":
    main()
