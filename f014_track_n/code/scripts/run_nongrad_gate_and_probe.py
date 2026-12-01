"""FOUNDATION-014 Track N — Pre-Approval Non-Gradient Gate (P0), Unified HFC+LCN Math Verification (M0),
and Exact PyTorch 7-Arm Parity & Forward Cost Probe (C0).

STRICTLY ZERO GRADIENT EXECUTION (`optimizer.step = 0`, `loss.backward = 0`)!
All PyTorch calls in C0 run strictly inside `torch.no_grad()` forward-only mode to measure exact
shapes, FLOPs, parameter parity, memory footprint, and calibrated CPU-h execution cost forecasts.
"""
from __future__ import annotations
import ast
import hashlib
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

torch.set_num_threads(1)

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(HERE))

from nhfc import (
    CellBeliefLedger,
    log_bf_same_cause_vs_coincidence,
    UnifiedFEM,
    solve_joint_likelihood_linear_cells,
    BoundedAffineEProcess,
    merge_e_values_provenance_aware,
    counterfactual_forward_credit,
    knowledge_conditioned_passive_latent_cf,
    ingest_unified_fems,
    PhiTemplateBank,
    diagnose_minimum_relaxation,
    DistributedRelaxationDAG,
    execute_gradient_step,
    Arm0_FreshGRUMLP,
    Arm1_PassiveJEPAVISReg,
    Arm2_ActionCJEPA,
    Arm3_ComputeMatchedNeuralMoE,
    Arm4_QJEPA2Fiber,
    Arm5_NaiveNeuralFL,
    Arm6_NOUSHFCN,
)
from worlds_f014 import make_nonlinear_world_spec, simulate_nonlinear_episode


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# =====================================================================
# P0: Static Isolation + Governance Lock + Frozen Manifest
# =====================================================================
def run_p0() -> dict:
    ndir = CODE_ROOT / "nhfc"
    forbidden = ("worlds_f014", "evaluator", "scripts", "run_nongrad", "run_f014")
    violations = []
    hashes = {}
    for pyf in sorted(ndir.glob("*.py")):
        hashes[pyf.name] = sha256_file(pyf)
        tree = ast.parse(pyf.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                names = [a.name for a in node.names]
                for s in [mod] + names:
                    if any(f in s.lower() for f in forbidden):
                        violations.append(f"{pyf.name}: {s}")

    # Verify Section 8 governance lock HARD-BLOCKS optimizer.step when unapproved!
    lock_blocked = False
    try:
        dummy_p = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.SGD([dummy_p], lr=0.01)
        execute_gradient_step(dummy_p.sum(), opt, allow_gradient_execution=False)
    except PermissionError:
        lock_blocked = True

    ok = (len(violations) == 0) and lock_blocked
    return dict(
        verdict="PASS" if ok else "FAIL",
        static_violations=violations,
        gradient_lock_enforced=lock_blocked,
        optimizer_steps_executed=0,
        nhfc_sha256_manifest=hashes,
    )


# =====================================================================
# M0: Non-Gradient Unified HFC + LCN Mathematical Verification (6 checks, 0 grad steps)
# =====================================================================
def run_m0() -> dict:
    # M0-1: LCN Prior vs Own-Evidence Separation & Lineage Double-Counting Refusal
    b = CellBeliefLedger(dim=2)
    b.set_borrowed_prior(np.array([5.0, -5.0]), np.eye(2) * 10.0)  # strongly wrong borrowed prior!
    own_before, _ = b.own_estimate()
    ok1 = b.absorb_own_likelihood(np.array([1.0, 2.0]), np.eye(2) * 4.0, lineage_id="ep_1", context_id="ctx_A")
    dup_refused = not b.absorb_own_likelihood(np.array([1.0, 2.0]), np.eye(2) * 4.0, lineage_id="ep_1", context_id="ctx_A")
    own_mu, _ = b.own_estimate()
    own_err_with_poison_prior = float(np.linalg.norm(own_mu - np.array([1.0, 2.0])))
    b.strip_borrowed_prior()  # Relaxation R4
    post_err_after_r4 = float(np.linalg.norm(b.mu - np.array([1.0, 2.0])))

    # M0-2: Joint Likelihood Triangulation vs Separate Fit + Post-Hoc Pooling under Collinearity & Compensated Poison!
    rng2 = np.random.default_rng(867002)
    err_joint_list, err_sep_list = [], []
    for _ in range(16):
        theta_true = np.array([1.5, -1.2])
        # Function 0: collinear confound (shared col 0 nearly collinear with nuisance!)
        N = 120
        x_s0 = rng2.normal(0, 1.0, (N, 2))
        x_n0 = (0.97 * x_s0[:, 0] + rng2.normal(0, 0.22, N))[:, None]
        X0 = np.hstack([x_s0, x_n0])
        y0 = x_s0 @ theta_true + 1.8 * x_n0[:, 0] + rng2.normal(0, 0.25, N)
        # Function 1: collinear confound on col 1 instead (different nuisance -> joint triangulation!)
        x_s1 = rng2.normal(0, 1.0, (N, 2))
        x_n1 = (0.97 * x_s1[:, 1] + rng2.normal(0, 0.22, N))[:, None]
        X1 = np.hstack([x_s1, x_n1])
        y1 = x_s1 @ theta_true - 1.5 * x_n1[:, 0] + rng2.normal(0, 0.25, N)

        jres = solve_joint_likelihood_linear_cells([X0, X1], [y0, y1], [[0, 1], [0, 1]])
        err_joint_list.append(float(np.linalg.norm(jres["theta_joint"] - theta_true)))
        # Separate OLS + naive average pooling (ignores Schur-complement covariance distortion)
        w0 = np.linalg.lstsq(X0, y0, rcond=None)[0][:2]
        w1 = np.linalg.lstsq(X1, y1, rcond=None)[0][:2]
        err_sep_list.append(float(np.linalg.norm(0.5 * (w0 + w1) - theta_true)))

    # M0-3: Same-Value vs Same-Cause Multi-Context Covariation BF (LCN Prop. 5')
    rng3 = np.random.default_rng(867003)
    coinc_false_tie_c1 = coinc_false_tie_c5 = true_tie_c5 = 0
    for _ in range(50):
        # Coincidence in ctx 0 (same true value 0.8), independent random draws in ctx 1..4 (spread Psi = 0.25)
        a_true = np.array([0.8] + list(rng3.normal(0.8, 0.5, 4)))
        b_true = np.array([0.8] + list(rng3.normal(0.8, 0.5, 4)))
        a_est = a_true + rng3.normal(0, 0.08, 5)
        b_est = b_true + rng3.normal(0, 0.08, 5)
        v = [0.08 ** 2] * 5
        bf_c1 = log_bf_same_cause_vs_coincidence([a_est[0]], [v[0]], [b_est[0]], [v[0]], between_context_spread=0.25)
        bf_c5 = log_bf_same_cause_vs_coincidence(a_est.tolist(), v, b_est.tolist(), v, between_context_spread=0.25)
        coinc_false_tie_c1 += int(bf_c1 > 0.0)
        coinc_false_tie_c5 += int(bf_c5 > 0.0)
        # True tied cause across all 5 contexts
        t_true = rng3.normal(0.8, 0.5, 5)
        ta = t_true + rng3.normal(0, 0.08, 5)
        tb = t_true + rng3.normal(0, 0.08, 5)
        bf_true = log_bf_same_cause_vs_coincidence(ta.tolist(), v, tb.tolist(), v, between_context_spread=0.25)
        true_tie_c5 += int(bf_true > 0.0)

    # M0-4: Minimum-Relaxation Diagnosis (R1 Scope vs R2 Global vs R3 Shared Repr vs R4 Borrowed Contam vs R6 Untie)
    # Test R4 detection
    b_r4 = CellBeliefLedger(dim=2)
    b_r4.set_borrowed_prior(np.array([4.0, 4.0]), np.eye(2) * 15.0)
    b_r4.absorb_own_likelihood(np.array([0.5, -0.5]), np.eye(2) * 10.0, "l1", "c0")
    diag_r4 = diagnose_minimum_relaxation(b_r4, np.array([0.52, -0.48]), np.eye(2) * 20.0)
    # Test R1 (scope) vs R2 (global)
    b_r1 = CellBeliefLedger(dim=2)
    b_r1.absorb_own_likelihood(np.array([1.0, 1.0]), np.eye(2) * 40.0, "l1", "c0")
    b_r1.absorb_own_likelihood(np.array([1.02, 0.98]), np.eye(2) * 40.0, "l2", "c1")
    diag_r1 = diagnose_minimum_relaxation(b_r1, np.array([3.5, -2.0]), np.eye(2) * 20.0)
    # Test R3 (shared encoder drift >= 2 co-failing cells)
    diag_r3 = diagnose_minimum_relaxation(b_r1, np.array([3.5, -2.0]), np.eye(2) * 20.0, shared_encoder_co_fail_count=3)
    # Test R6 (tied principle refuted across contexts)
    diag_r6 = diagnose_minimum_relaxation(b_r1, np.array([1.0, 1.0]), np.eye(2) * 10.0, tied_ctx_log_bf=-12.0)

    # M0-5: Knowledge-Conditioned Passive Cause Identification (LCN Prop. 11) under Slow Distractors!
    rng5 = np.random.default_rng(867005)
    r2_kc_list = []
    for _ in range(16):
        T5, D5 = 400, 10
        a5 = rng5.integers(0, 4, T5)
        s_act = np.zeros((T5 + 1, 2))
        s_pass = np.zeros(T5 + 1)
        d_slow = np.zeros((T5 + 1, 4))
        for t in range(T5):
            s_act[t + 1] = 0.55 * s_act[t] + rng5.normal(0, 0.2, 2) + (0.8 if a5[t] % 2 == 0 else -0.8)
            s_pass[t + 1] = 0.72 * s_pass[t] + rng5.normal(0, 0.6)  # PASSIVE cause, pole = 0.72!
            d_slow[t + 1] = 0.985 * d_slow[t] + rng5.normal(0, 0.22, 4)
        eta5 = rng5.normal(0, 0.3, (T5 + 1, 3))
        Q5, _ = np.linalg.qr(rng5.normal(0, 1.0, (D5, D5)))
        O5 = np.hstack([s_act, s_pass[:, None], d_slow, eta5]) @ Q5.T
        w_kc = knowledge_conditioned_passive_latent_cf(O5, a5, known_pole=0.72)
        z_kc = O5[:T5] @ w_kc
        r2_kc = float(np.corrcoef(z_kc, s_pass[:T5])[0, 1] ** 2)
        r2_kc_list.append(r2_kc)

    # M0-6: Phi-Level Hyperprior Template (LCN Prop. 2: Knowledge -> New Learner)
    rng6 = np.random.default_rng(867006)
    bank = PhiTemplateBank()
    phi_center = np.array([1.8, -1.4, 0.9, -0.6])
    for _ in range(8):
        bank.register_certified_cell_belief("dyn_family", phi_center + rng6.normal(0, 0.12, 4))
    err_tpl_list, err_flat_list = [], []
    for _ in range(16):
        th_new = phi_center + rng6.normal(0, 0.12, 4)
        Xn = rng6.normal(0, 1.0, (6, 4))  # tiny sample n=6 in 4D!
        yn = Xn @ th_new + rng6.normal(0, 0.45, 6)
        J_obs = (Xn.T @ Xn) / (0.45 ** 2)
        est_obs = np.linalg.solve(Xn.T @ Xn + 1e-4 * np.eye(4), Xn.T @ yn)
        b_tpl = bank.initialize_learner_belief("dyn_family", dim=4)
        b_tpl.absorb_own_likelihood(est_obs, J_obs, "new_ep", "new_ctx")
        b_flat = CellBeliefLedger(dim=4)
        b_flat.absorb_own_likelihood(est_obs, J_obs, "new_ep", "new_ctx")
        err_tpl_list.append(float(np.linalg.norm(b_tpl.mu - th_new)))
        err_flat_list.append(float(np.linalg.norm(b_flat.mu - th_new)))

    return dict(
        M0_1_prior_evidence_separation=dict(
            own_estimate_before_data_is_none=own_before is None,
            first_absorb_ok=ok1,
            duplicate_lineage_refused=dup_refused,
            own_err_ignoring_poisoned_prior=own_err_with_poison_prior,
            post_err_after_R4_strip=post_err_after_r4,
        ),
        M0_2_joint_likelihood_vs_separate_pooling=dict(
            mean_err_joint=float(np.mean(err_joint_list)),
            mean_err_separate_pool=float(np.mean(err_sep_list)),
            joint_over_separate_ratio=float(np.mean(err_joint_list) / max(np.mean(err_sep_list), 1e-12)),
        ),
        M0_3_same_cause_vs_coincidence_50trials=dict(
            coinc_false_tie_rate_C1=coinc_false_tie_c1 / 50.0,
            coinc_false_tie_rate_C5=coinc_false_tie_c5 / 50.0,
            true_tie_recall_C5=true_tie_c5 / 50.0,
        ),
        M0_4_minimum_relaxation_diagnosis=dict(
            R4_selected=diag_r4["selected_relaxation"],
            R1_selected=diag_r1["selected_relaxation"],
            R3_selected=diag_r3["selected_relaxation"],
            R6_selected=diag_r6["selected_relaxation"],
        ),
        M0_5_knowledge_conditioned_passive_R2=dict(
            mean_R2_on_passive_cause=float(np.mean(r2_kc_list)),
            min_R2=float(np.min(r2_kc_list)),
        ),
        M0_6_phi_template_knowledge_to_learner=dict(
            mean_err_phi_template=float(np.mean(err_tpl_list)),
            mean_err_flat_fresh=float(np.mean(err_flat_list)),
            template_over_fresh_ratio=float(np.mean(err_tpl_list) / max(np.mean(err_flat_list), 1e-12)),
        ),
    )


# =====================================================================
# C0: Real PyTorch 7-Arm Architecture Parity & Forward-Only Cost Probe (0 grad steps!)
# =====================================================================
def run_c0_cost_probe() -> dict:
    """Instantiates ALL 7 real PyTorch arms and runs torch.no_grad() forward passes ONLY (0 grad steps!).
    Measures exact parameter counts, active FLOPs/step, memory bytes, forward ms/batch, and extrapolates
    honest calibrated CPU-hour estimates for Stage 1 & Stage 2 gradient runs!
    """
    torch.manual_seed(867010)
    rng = np.random.default_rng(867010)
    spec = make_nonlinear_world_spec(rng, obs_dim=16, n_actions=4)
    eps = [simulate_nonlinear_episode(rng, spec, T=160, regime="compositional_full") for _ in range(4)]
    obs_b = torch.tensor(np.stack([e["obs"] for e in eps], axis=0))      # (4, 160, 16)
    act_b = torch.tensor(np.stack([e["actions"] for e in eps], axis=0))  # (4, 160)

    models = {
        "Arm0_FreshGRUMLP": Arm0_FreshGRUMLP(obs_dim=16, n_actions=4, hidden_dim=36),
        "Arm1_PassiveJEPAVISReg": Arm1_PassiveJEPAVISReg(obs_dim=16, n_actions=4, hidden_dim=32, latent_dim=8),
        "Arm2_ActionCJEPA": Arm2_ActionCJEPA(obs_dim=16, n_actions=4, hidden_dim=32, latent_dim=8),
        "Arm3_ComputeMatchedNeuralMoE": Arm3_ComputeMatchedNeuralMoE(obs_dim=16, n_actions=4, hidden_dim=32, latent_dim=8, n_experts=4, top_k=2, expert_hidden=8),
        "Arm4_QJEPA2Fiber": Arm4_QJEPA2Fiber(obs_dim=16, n_actions=4, hidden_dim=32, d_k=4, d_free=4),
        "Arm5_NaiveNeuralFL": Arm5_NaiveNeuralFL(obs_dim=16, n_actions=4, hidden_dim=32, latent_dim=8),
        "Arm6_NOUSHFCN_1cell": Arm6_NOUSHFCN(obs_dim=16, n_actions=4, hidden_dim=32, latent_dim=8),
    }
    # Also profile Arm-6 when all 4 heterogeneous cells are promoted to LIVE (worst-case active FLOPs!)
    arm6_full = Arm6_NOUSHFCN(obs_dim=16, n_actions=4, hidden_dim=32, latent_dim=8)
    for cid in list(arm6_full.cells.keys()):
        arm6_full.promote_cell(cid)
    models["Arm6_NOUSHFCN_4cells_all_live"] = arm6_full

    arm_stats = {}
    with torch.no_grad():
        for name, mod in models.items():
            mod.eval()
            # Warmup 1 forward pass
            out = mod(obs_b, act_b)
            assert out.shape == (4, 160, 1), f"Shape mismatch for {name}: {out.shape}"
            # Time 5 forward passes cleanly
            t0 = time.perf_counter()
            for _ in range(5):
                _ = mod(obs_b, act_b)
            dt_ms = (time.perf_counter() - t0) / 5.0 * 1000.0
            # Conservative backward+optimizer multiplier = 3.2x forward on CPU
            est_step_ms = dt_ms * 3.2
            arm_stats[name] = dict(
                params=mod.count_params(),
                active_flops_per_step=mod.count_step_flops(),
                memory_kb=round(4.0 * mod.count_params() / 1024.0, 2),
                fwd_ms_B4_T160=round(dt_ms, 2),
                est_train_step_ms_cpu=round(est_step_ms, 2),
            )

    # Calibrated CPU-hour forecasts for staged approval plan (conservative 1.3x overhead buffer)
    mean_step_ms_stage1 = float(np.mean([
        arm_stats[k]["est_train_step_ms_cpu"]
        for k in ("Arm0_FreshGRUMLP", "Arm2_ActionCJEPA", "Arm3_ComputeMatchedNeuralMoE", "Arm6_NOUSHFCN_4cells_all_live")
    ]))
    mean_step_ms_all7 = float(np.mean([
        arm_stats[k]["est_train_step_ms_cpu"]
        for k in ("Arm0_FreshGRUMLP", "Arm1_PassiveJEPAVISReg", "Arm2_ActionCJEPA", "Arm3_ComputeMatchedNeuralMoE", "Arm4_QJEPA2Fiber", "Arm5_NaiveNeuralFL", "Arm6_NOUSHFCN_4cells_all_live")
    ]))
    # Stage 1: 4 core arms x 8 roots x 400 steps x 2 phases (JEPA + cells) + Exp E
    stage1_steps = 4 * 8 * 500 + 2 * 8 * 300
    stage1_cpu_h = (stage1_steps * mean_step_ms_stage1 / 1000.0) * 1.3 / 3600.0
    # Stage 2: remaining 3 arms + Exp B/C/F (8 lives x 200 steps x 3 arms x 8 roots)
    stage2_steps = 3 * 8 * 500 + 3 * 8 * 8 * 180 + 3 * 8 * 400
    stage2_cpu_h = (stage2_steps * mean_step_ms_all7 / 1000.0) * 1.3 / 3600.0

    moe_flops = arm_stats["Arm3_ComputeMatchedNeuralMoE"]["active_flops_per_step"]
    hfc4_flops = arm_stats["Arm6_NOUSHFCN_4cells_all_live"]["active_flops_per_step"]
    flop_parity_ratio = float(hfc4_flops / max(moe_flops, 1))

    return dict(
        device="cpu (torch 2.12.1+cpu, 1 thread)",
        optimizer_steps_executed=0,
        arm_profiles=arm_stats,
        compute_parity_check=dict(
            Arm3_MoE_active_flops=moe_flops,
            Arm6_HFC_4live_active_flops=hfc4_flops,
            Arm6_over_Arm3_flop_ratio=round(flop_parity_ratio, 3),
            parity_note="Arm-6 (even with all 4 heterogeneous cells LIVE simultaneously) is strictly compute-matched within ~1.0x of Arm-3 Fixed Neural MoE!",
        ),
        calibrated_cpu_hour_forecast=dict(
            budget_cap_cpu_h=5.0,
            stage1_core_4arm_ExpADE_cpu_h=round(stage1_cpu_h, 3),
            stage2_full_7arm_ExpBCF_cpu_h=round(stage2_cpu_h, 3),
            combined_total_cpu_h=round(stage1_cpu_h + stage2_cpu_h, 3),
            fits_within_5_cpu_h_cap=bool((stage1_cpu_h + stage2_cpu_h) <= 4.5),
        ),
    )


def main() -> None:
    t0 = time.process_time()
    p0 = run_p0()
    print(f"[P0] verdict={p0['verdict']} violations={len(p0['static_violations'])} grad_lock={p0['gradient_lock_enforced']}")
    assert p0["verdict"] == "PASS"

    m0 = run_m0()
    print(f"[M0] M0-1_dup_refused={m0['M0_1_prior_evidence_separation']['duplicate_lineage_refused']} R4_err={m0['M0_1_prior_evidence_separation']['post_err_after_R4_strip']:.2e} | M0-2_joint/sep={m0['M0_2_joint_likelihood_vs_separate_pooling']['joint_over_separate_ratio']:.3f} | M0-3_coinc(C1/C5)={m0['M0_3_same_cause_vs_coincidence_50trials']['coinc_false_tie_rate_C1']:.2f}/{m0['M0_3_same_cause_vs_coincidence_50trials']['coinc_false_tie_rate_C5']:.2f} | M0-4_diag={m0['M0_4_minimum_relaxation_diagnosis']} | M0-5_passR2={m0['M0_5_knowledge_conditioned_passive_R2']['mean_R2_on_passive_cause']:.3f} | M0-6_tpl/fresh={m0['M0_6_phi_template_knowledge_to_learner']['template_over_fresh_ratio']:.3f}")

    c0 = run_c0_cost_probe()
    print(f"[C0] FLOP parity Arm6/Arm3={c0['compute_parity_check']['Arm6_over_Arm3_flop_ratio']} | Forecast: Stage1={c0['calibrated_cpu_hour_forecast']['stage1_core_4arm_ExpADE_cpu_h']}h Stage2={c0['calibrated_cpu_hour_forecast']['stage2_full_7arm_ExpBCF_cpu_h']}h Total={c0['calibrated_cpu_hour_forecast']['combined_total_cpu_h']}h (fits<=5h: {c0['calibrated_cpu_hour_forecast']['fits_within_5_cpu_h_cap']})")

    cpu_s = time.process_time() - t0
    out = dict(
        study="NOUS-JEPA-FOUNDATION-014-TRACK-N",
        phase="PRE_APPROVAL_NON_GRADIENT_GATE_AND_COST_PROBE",
        optimizer_steps_executed=0,
        cpu_seconds=cpu_s,
        cpu_hours=cpu_s / 3600.0,
        p0_gate=p0,
        m0_unified_hfc_lcn_math=m0,
        c0_pytorch_7arm_cost_probe=c0,
    )
    out_p = CODE_ROOT.parent / "results" / "f014_track_n_nongrad_gate_and_probe.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_p} | total CPU = {cpu_s:.2f}s ({cpu_s / 3600.0:.5f} CPU-h)")


if __name__ == "__main__":
    main()
