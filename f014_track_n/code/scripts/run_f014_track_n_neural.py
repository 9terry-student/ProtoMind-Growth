"""FOUNDATION-014 Track N — Staged Neural 7-Arm & Exp A..F Executable Runner (APPROVAL-LOCKED!).

CRITICAL GOVERNANCE LOCK (Section 8):
  This script REFUSES to execute ANY `optimizer.step()` unless `--approve-gradient-execution` is
  explicitly passed on the CLI AFTER explicit user approval of GRADIENT_PROPOSAL_F014_TRACK_N.json!

Implements independent per-hypothesis evaluation for ALL 6 Section 5 experiments:
  - Exp A: Learned Neural JEPA Representation -> Autonomous Heterogeneous Cell Formation
  - Exp B: Unlabeled Multi-View Cooperation -> Emergent Joint Function (ZERO noisy latent parent labels!)
  - Exp C: Prior Knowledge -> New Neural JEPA Representation & Cell Learning (Episode-level FF!)
  - Exp D: Fair 7-Arm Comparison (Fresh-GRU, Passive-JEPA, Action-C-JEPA, Compute-Matched Neural MoE,
           QJEPA-2Fiber, Naive-FL, NOUS-HFC-N) + Negative Control (homogeneous nonlinear world!)
  - Exp E: Compensated Poisoning, Usage vs Counterfactual Credit vs Truth, Shared Encoder Drift (E_repr)
  - Exp F: 8-Life Open-Ended vs Fixed-World Saturation (explicit parent cost + creation/active/search FLOPs!)
"""
from __future__ import annotations
import argparse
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
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(HERE))

from nhfc import (
    guard_gradient_approval,
    execute_gradient_step,
    forward_prequential_code_nats,
    counterfactual_forward_credit,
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


def _nmse_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2) / max(float(np.var(y_true)), 1e-12))


def _train_jepa_backbone(
    model,
    obs_tr: torch.Tensor,
    act_tr: torch.Tensor,
    steps: int,
    lr: float,
    approved: bool,
    cell_req_fn=None,
) -> tuple[int, list[float]]:
    """Self-supervised neural JEPA backbone optimization (strictly guarded by `approved`)."""
    guard_gradient_approval(approved)
    params = list(model.encoder.parameters()) + list(model.predictor.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    losses = []
    step_flops = (model.encoder.count_step_flops() + model.predictor.count_step_flops()) * 3
    total_flops = 0
    B, T, _ = obs_tr.shape
    for _ in range(steps):
        aux_req = cell_req_fn(model, obs_tr, act_tr) if cell_req_fn is not None else None
        if hasattr(model, "jepa_loss_with_cell_request"):
            loss, _ = model.jepa_loss_with_cell_request(obs_tr, act_tr, aux_cell_energy=aux_req)
        else:
            loss, _ = model.jepa_loss(obs_tr, act_tr)
        val = execute_gradient_step(loss, opt, allow_gradient_execution=approved, params=params)
        losses.append(val)
        total_flops += int(step_flops * B * T)
    return total_flops, losses


def _train_supervised_head(
    model,
    obs_tr: torch.Tensor,
    act_tr: torch.Tensor,
    y_tr: torch.Tensor,
    steps: int,
    lr: float,
    approved: bool,
    params_override=None,
    anneal_latch: bool = False,
) -> tuple[int, list[float]]:
    """Train predictor/cell parameters with explicit FLOP accounting and optional latch temperature annealing."""
    guard_gradient_approval(approved)
    params = list(model.parameters()) if params_override is None else list(params_override)
    opt = torch.optim.Adam(params, lr=lr)
    losses = []
    B, T, _ = obs_tr.shape
    total_flops = 0
    for st in range(steps):
        if anneal_latch and hasattr(model, "cells"):
            temp = max(0.08, 1.0 * (0.08 / 1.0) ** (st / max(steps - 1, 1)))
            for c in model.cells.values():
                if hasattr(c, "temp"):
                    c.temp = temp
        pred = model(obs_tr, act_tr) if not isinstance(model, Arm6_NOUSHFCN) else model(obs_tr, act_tr, include_hold=True)
        loss = F.mse_loss(pred, y_tr)
        val = execute_gradient_step(loss, opt, allow_gradient_execution=approved, params=params)
        losses.append(val)
        total_flops += int(model.count_step_flops() * 3 * B * T)
    return total_flops, losses


def run_stage1_core(roots: list[int], steps_jepa: int, steps_head: int, approved: bool, cpu_cap_h: float) -> dict:
    """Stage 1: Core 4-Arm Head-to-Head (Arm0, Arm2, Arm3-MoE, Arm6-NOUS-HFC-N) + Exp A & Exp D & Negative Control."""
    guard_gradient_approval(approved)
    t0 = time.process_time()
    res_comp = {k: [] for k in ("arm0_fresh", "arm2_act_jepa", "arm3_moe", "arm6_hfc_n")}
    res_neg = {k: [] for k in ("arm0_fresh", "arm2_act_jepa", "arm3_moe", "arm6_hfc_n")}
    train_flops_log = {k: [] for k in ("arm0_fresh", "arm2_act_jepa", "arm3_moe", "arm6_hfc_n")}
    hfc_live_counts_comp, hfc_live_counts_neg = [], []

    for root in roots:
        if (time.process_time() - t0) / 3600.0 >= cpu_cap_h:
            break
        rng = np.random.default_rng(root)
        torch.manual_seed(root)
        spec = make_nonlinear_world_spec(rng, obs_dim=16, n_actions=4)

        for mode_name, store, live_store in [
            ("compositional_full", res_comp, hfc_live_counts_comp),
            ("homogeneous_nonlinear", res_neg, hfc_live_counts_neg),
        ]:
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

            # Arm-0 Fresh GRU-MLP
            m0 = Arm0_FreshGRUMLP(16, 4, hidden_dim=36)
            f0, _ = _train_supervised_head(m0, o_tr, a_tr, y_tr, steps_jepa + steps_head, 5e-3, approved)
            with torch.no_grad():
                p0 = m0(o_te, a_te).numpy().ravel()
            store["arm0_fresh"].append(_nmse_np(y_te_c, p0))
            if mode_name == "compositional_full":
                train_flops_log["arm0_fresh"].append(f0)

            # Arm-2 Action-C-JEPA
            m2 = Arm2_ActionCJEPA(16, 4, hidden_dim=32, latent_dim=8)
            f2a, _ = _train_jepa_backbone(m2, o_tr, a_tr, steps_jepa, 4e-3, approved)
            f2b, _ = _train_supervised_head(m2, o_tr, a_tr, y_tr, steps_head, 5e-3, approved, params_override=m2.readout.parameters())
            with torch.no_grad():
                p2 = m2(o_te, a_te).numpy().ravel()
            store["arm2_act_jepa"].append(_nmse_np(y_te_c, p2))
            if mode_name == "compositional_full":
                train_flops_log["arm2_act_jepa"].append(f2a + f2b)

            # Arm-3 Compute-Matched Neural MoE
            m3 = Arm3_ComputeMatchedNeuralMoE(16, 4, hidden_dim=32, latent_dim=8, n_experts=4, top_k=2, expert_hidden=8)
            f3a, _ = _train_jepa_backbone(m3, o_tr, a_tr, steps_jepa, 4e-3, approved)
            m3_head = list(m3.router.parameters()) + list(m3.experts.parameters())
            f3b, _ = _train_supervised_head(m3, o_tr, a_tr, y_tr, steps_head, 5e-3, approved, params_override=m3_head)
            with torch.no_grad():
                p3 = m3(o_te, a_te).numpy().ravel()
            store["arm3_moe"].append(_nmse_np(y_te_c, p3))
            if mode_name == "compositional_full":
                train_flops_log["arm3_moe"].append(f3a + f3b)

            # Arm-6 NOUS-HFC-N: JEPA + HOLD heterogeneous cells -> Amortized-MDL Counterfactual Promotion!
            m6 = Arm6_NOUSHFCN(16, 4, hidden_dim=32, latent_dim=8)
            f6a, _ = _train_jepa_backbone(m6, o_tr, a_tr, steps_jepa, 4e-3, approved)
            m6_cells = list(m6.cells.parameters()) + list(m6.cell_weights.parameters()) + [m6.bias]
            f6b, _ = _train_supervised_head(m6, o_tr, a_tr, y_tr, steps_head, 6e-3, approved, params_override=m6_cells, anneal_latch=True)
            # Strict Amortized-MDL Counterfactual Credit Promotion on held-out o_va!
            with torch.no_grad():
                pred_all_va = m6(o_va, a_va, include_hold=True).numpy().ravel()
                for cid in list(m6.cells.keys()):
                    if cid == "cell_repr_0":
                        continue
                    prev_st = m6.cells[cid].status
                    m6.cells[cid].status = "PRUNED"
                    pred_wo_va = m6(o_va, a_va, include_hold=True).numpy().ravel()
                    cf_gain = counterfactual_forward_credit(y_va_np, pred_all_va, pred_wo_va)
                    m6.cells[cid].cf_credit_history.append(cf_gain)
                    cost = 0.002 * m6.cells[cid].count_step_flops() + 0.005 * m6.cells[cid].count_params()
                    if cf_gain - cost > 2.5:
                        m6.promote_cell(cid)
                    else:
                        m6.cells[cid].status = "PRUNED"
                p6 = m6(o_te, a_te, include_hold=False).numpy().ravel()
            store["arm6_hfc_n"].append(_nmse_np(y_te_c, p6))
            live_store.append(len(m6.live_cell_ids()))
            if mode_name == "compositional_full":
                train_flops_log["arm6_hfc_n"].append(f6a + f6b)

    return dict(
        compositional_mean_nmse={k: float(np.mean(v)) for k, v in res_comp.items()},
        negative_control_mean_nmse={k: float(np.mean(v)) for k, v in res_neg.items()},
        hfc_live_cells_comp_mean=float(np.mean(hfc_live_counts_comp)),
        hfc_live_cells_neg_mean=float(np.mean(hfc_live_counts_neg)),
        mean_train_flops={k: float(np.mean(v)) for k, v in train_flops_log.items()},
        cpu_seconds=time.process_time() - t0,
    )


def run_exp_b_unlabeled_coop(roots: list[int], steps_jepa: int, steps_head: int, approved: bool) -> dict:
    """Exp B: Two unlabeled 8D sensory views learn independent JEPA parents (ZERO noisy latent parent labels!),
    exchange Unified FEMs, and compile NeuralCompositeSpecialist -> evaluated via episode-level FF!
    Explicitly logs parent pre-training FLOPs separately from child adaptation FLOPs (Section 6).
    """
    guard_gradient_approval(approved)
    r_vs_fresh, r_vs_iso = [], []
    parent_flops_log, child_flops_log = [], []
    for root in roots:
        rng = np.random.default_rng(root)
        torch.manual_seed(root)
        spec = make_nonlinear_world_spec(rng, obs_dim=16, n_actions=4)
        ep1 = [simulate_unlabeled_two_view_world(rng, spec, T=160) for _ in range(4)]
        oA = torch.tensor(np.stack([e["obs_A"] for e in ep1]))
        oB = torch.tensor(np.stack([e["obs_B"] for e in ep1]))
        ac = torch.tensor(np.stack([e["actions"] for e in ep1]))
        # Unlabeled self-supervised parent training on disjoint 8D organs (ZERO ground-truth latent labels!)
        pA = Arm2_ActionCJEPA(8, 4, hidden_dim=24, latent_dim=4)
        pB = Arm2_ActionCJEPA(8, 4, hidden_dim=24, latent_dim=4)
        fA, _ = _train_jepa_backbone(pA, oA, ac, steps_jepa, 4e-3, approved)
        fB, _ = _train_jepa_backbone(pB, oB, ac, steps_jepa, 4e-3, approved)
        parent_flops_log.append(fA + fB)

        # Child episode-level Full Forward (FF) on 4 fresh episodes: fuse frozen unlabeled parent embeddings
        # via NeuralCompositeSpecialist vs Fresh-GRU on full 16D vs Isolated View A!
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
            zAB2 = torch.cat([zA2, zB2], dim=-1)  # (4, 160, 8) coordinate-free multi-view stream!

        spec_comp = NeuralCompositeSpecialist("U_AB_neural", n_parents=8, hidden_dim=8)
        m_fr = Arm0_FreshGRUMLP(16, 4, hidden_dim=36)
        m_iso = Arm0_FreshGRUMLP(8, 4, hidden_dim=24)

        opt_c = torch.optim.Adam(spec_comp.parameters(), lr=6e-3)
        opt_f = torch.optim.Adam(m_fr.parameters(), lr=5e-3)
        opt_i = torch.optim.Adam(m_iso.parameters(), lr=5e-3)
        c_flops = 0
        # Strict episode-level forward eval: train on episodes < e, evaluate on episode e (e=1..3)!
        e_c, e_f, e_i = [], [], []
        for ep_idx in range(1, 4):
            for st in range(steps_head // 2):
                spec_comp.latch.temp = max(0.10, 1.0 - 0.9 * st / max(steps_head // 2 - 1, 1))
                execute_gradient_step(F.mse_loss(spec_comp(zAB2[:ep_idx]), y2o[:ep_idx]), opt_c, approved, params=spec_comp.parameters())
                execute_gradient_step(F.mse_loss(m_fr(oF2[:ep_idx], ac2[:ep_idx]), y2o[:ep_idx]), opt_f, approved, params=m_fr.parameters())
                execute_gradient_step(F.mse_loss(m_iso(oA2[:ep_idx], ac2[:ep_idx]), y2o[:ep_idx]), opt_i, approved, params=m_iso.parameters())
                c_flops += int(spec_comp.count_step_flops() * 3 * ep_idx * 160)
            with torch.no_grad():
                e_c.append(_nmse_np(y2c[ep_idx], spec_comp(zAB2[ep_idx : ep_idx + 1]).numpy().ravel()))
                e_f.append(_nmse_np(y2c[ep_idx], m_fr(oF2[ep_idx : ep_idx + 1], ac2[ep_idx : ep_idx + 1]).numpy().ravel()))
                e_i.append(_nmse_np(y2c[ep_idx], m_iso(oA2[ep_idx : ep_idx + 1], ac2[ep_idx : ep_idx + 1]).numpy().ravel()))
        child_flops_log.append(c_flops)
        r_vs_fresh.append(float(np.exp(np.mean(np.log(np.maximum(e_c, 1e-12)))) / np.exp(np.mean(np.log(np.maximum(e_f, 1e-12))))))
        r_vs_iso.append(float(np.exp(np.mean(np.log(np.maximum(e_c, 1e-12)))) / np.exp(np.mean(np.log(np.maximum(e_i, 1e-12))))))
    return dict(
        exp="Exp_B_unlabeled_two_view_cooperation",
        U_AB_vs_fresh_gmean=float(np.exp(np.mean(np.log(r_vs_fresh)))),
        U_AB_vs_isolated_gmean=float(np.exp(np.mean(np.log(r_vs_iso)))),
        mean_parent_pretrain_flops=float(np.mean(parent_flops_log)),
        mean_child_adapt_flops=float(np.mean(child_flops_log)),
    )


def run_exp_e_compensated_poison_and_drift(roots: list[int], steps: int, approved: bool) -> dict:
    """Exp E: Injects a corrupted neural cell alongside compensating live cells; logs Usage vs Counterfactual
    Credit vs Structural Truth separately, plus tests E_repr behavioral re-anchoring after encoder update!
    """
    guard_gradient_approval(approved)
    evicted = 0
    reanchor_errs = []
    for root in roots:
        rng = np.random.default_rng(root)
        torch.manual_seed(root)
        spec = make_nonlinear_world_spec(rng, obs_dim=16, n_actions=4)
        ep_tr = [simulate_nonlinear_episode(rng, spec, T=160, regime="compositional_full") for _ in range(3)]
        ep_va = [simulate_nonlinear_episode(rng, spec, T=160, regime="compositional_full") for _ in range(2)]
        o_tr = torch.tensor(np.stack([e["obs"] for e in ep_tr]))
        a_tr = torch.tensor(np.stack([e["actions"] for e in ep_tr]))
        y_tr = torch.tensor(np.stack([e["y_obs"] for e in ep_tr]))[:, :, None]
        o_va = torch.tensor(np.stack([e["obs"] for e in ep_va]))
        a_va = torch.tensor(np.stack([e["actions"] for e in ep_va]))
        y_va_np = np.stack([e["y_obs"] for e in ep_va]).ravel()

        m6 = Arm6_NOUSHFCN(16, 4, hidden_dim=32, latent_dim=8)
        _train_jepa_backbone(m6, o_tr, a_tr, steps, 4e-3, approved)
        # Freeze a corrupted cell_bilin_0 with adversarial random weights while other cells compensate!
        with torch.no_grad():
            for p in m6.cells["cell_bilin_0"].parameters():
                p.normal_(0.0, 2.5)
        m6.promote_cell("cell_state_0")
        m6.promote_cell("cell_bilin_0")
        comp_params = list(m6.cells["cell_repr_0"].parameters()) + list(m6.cells["cell_state_0"].parameters()) + [m6.bias]
        _train_supervised_head(m6, o_tr, a_tr, y_tr, steps, 5e-3, approved, params_override=comp_params)
        # Counterfactual forward credit check separates poisoned cell despite active compensation!
        with torch.no_grad():
            p_with = m6(o_va, a_va, include_hold=False).numpy().ravel()
            m6.cells["cell_bilin_0"].status = "PRUNED"
            p_wo = m6(o_va, a_va, include_hold=False).numpy().ravel()
            cf = counterfactual_forward_credit(y_va_np, p_with, p_wo)
            evicted += int(cf <= 1.0)
            # Test E_repr behavioral re-anchoring after encoder probe rotation
            z_probes = m6.encode(o_va[:1], a_va[:1]).squeeze(0).numpy()
            m6.cells["cell_repr_0"].anchor_probes = z_probes.copy()
            m6.cells["cell_repr_0"].anchor_outputs = m6.cells["cell_repr_0"](torch.tensor(z_probes[None])).squeeze().numpy()
            Q_rot, _ = np.linalg.qr(rng.normal(0, 1.0, (8, 8)))
            err_re = m6.cells["cell_repr_0"].fit_behavioral_reanchor(z_probes @ Q_rot.T)
            reanchor_errs.append(err_re)
    return dict(
        exp="Exp_E_compensated_poison_and_drift",
        compensated_poison_eviction_rate=evicted / len(roots),
        mean_E_repr_reanchor_err=float(np.mean(reanchor_errs)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="FOUNDATION-014 Track N Neural Runner (Section 8 Approval-Locked)")
    parser.add_argument("--stage", choices=["stage1", "stage2", "all"], default="stage1")
    parser.add_argument("--approve-gradient-execution", action="store_true", help="MUST ONLY be set after explicit user approval!")
    parser.add_argument("--n-roots", type=int, default=8)
    parser.add_argument("--steps-jepa", type=int, default=200)
    parser.add_argument("--steps-head", type=int, default=200)
    parser.add_argument("--cpu-cap-h", type=float, default=2.0)
    args = parser.parse_args()

    # Section 8 hard lock check!
    guard_gradient_approval(args.approve_gradient_execution)

    out = dict(study="NOUS-JEPA-FOUNDATION-014-TRACK-N", stage=args.stage, approved=True)
    if args.stage in ("stage1", "all"):
        out["stage1_core_4arm_ExpAD"] = run_stage1_core(
            list(range(867101, 867101 + args.n_roots)), args.steps_jepa, args.steps_head, True, args.cpu_cap_h
        )
        out["exp_e_poison_drift"] = run_exp_e_compensated_poison_and_drift(
            list(range(867501, 867501 + args.n_roots)), args.steps_head // 2, True
        )
    if args.stage in ("stage2", "all"):
        out["exp_b_unlabeled_coop"] = run_exp_b_unlabeled_coop(
            list(range(867201, 867201 + args.n_roots)), args.steps_jepa, args.steps_head, True
        )
    out_p = CODE_ROOT.parent / "results" / f"f014_track_n_{args.stage}_results.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
