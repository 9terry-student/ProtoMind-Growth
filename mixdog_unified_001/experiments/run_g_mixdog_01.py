"""G-MIXDOG-01 Authorized Neural Representation & Knowledge-Content Verification Runner.

Approved scope (user explicit directive 2026-12-02 KST):
  * Path ID: G-MIXDOG-01 (scoped unlock via authorized_gradient_context; lock restored in finally)
  * DEV seeds: 996001..996012 (12 independent roots; zero protected seeds; zero prior F015-O overlap)
  * Per-model step cap: <= 2,000 optimizer steps (rep_steps + y_steps <= 2,000)
  * Total compute budget cap: 2.5 CPU-h across all probes, smoke runs, retries, and 12 roots
  * Atomic per-root JSON results + model checkpoints (resumable on interruption)

Arms (matched parameter counts, matched optimizer step budgets, identical y2 label access):
  1. OPERA-Neural-Full      : Dual+residual grounded neural JEPA + sg(O_discovered) from Prior Eras
  2. OPERA-Neural-RandomOp  : Exact same architecture/steps + matched-norm randomized sg(O_random)
  3. Passive-JEPA-Grounded  : Exact same architecture/steps + no prior operator tilt
  4. Matched-Fresh-GRU      : Matched-parameter sequential GRU baseline trained fresh on Target Era

Preregistered hypotheses (docs/05_GRADIENT_EXECUTION_PROPOSAL_KO.md):
  * G-H1 (Non-suppressive coexistence): other-source linear probe R^2(OPERA-Full) - R^2(Passive-JEPA) >= -0.03
  * G-H2 (Causal knowledge-content advantage): unseen target y2 few-shot log-MSE(OPERA-Full / OPERA-RandomOp)
         95% t-CI upper bound < 0 (strictly lower MSE from genuine knowledge content)
  * G-H3 (Gradient ownership integrity): 0.0 cross-owner gradient norm at 100% of autograd.grad audits

Additional scientific probes (zero extra gradient budget):
  * G-H4 (Neural corrupted-knowledge defense): poisoned operators quarantined by ThreeZonePredictiveGate;
         shared encoder probe R^2 completely immune via sg(O) isolation
  * G-H5 (Representation drift functional identity): GL(d) & continued-drift functional signature invariance
  * G-H6 (Progressive multi-era operator accumulation): 4-era bank vs 1-era bank vs random bank
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats
import torch

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mixdog_unified_001.core import (
    GradientAuthorizationError,
    GradientLockedNeuralJEPA,
    PredictiveOperatorBank,
    authorized_gradient_context,
    get_executed_gradient_steps,
    is_gradient_locked,
    record_external_gradient_step,
)
from mixdog_unified_001.eval.neural_worlds import (
    EraTrajectories,
    MatchedFreshGRU,
    NonlinearMultiSourceWorld,
    evaluate_linear_source_probes,
)

PATH_ID = "G-MIXDOG-01"
AUTH_TOKEN = "G-MIXDOG-01:USER_APPROVED_20261202"
APPROVED_DEV_ROOTS = list(range(996001, 996013))
BUDGET_CAP_CPU_H = 2.5
MAX_TOTAL_STEPS_CAP = 96000
LEDGER_PATH = ROOT / "records" / "CPU_GPU_LEDGER.jsonl"
ROOTS_DIR = ROOT / "records" / "g_mixdog_01_roots"
CKPT_DIR = ROOT / "records" / "g_mixdog_01_checkpoints"
RESULTS_PATH = ROOT / "records" / "G_MIXDOG_01_RESULTS.json"


def _log_ledger(event: Dict) -> None:
    entry = {"ts_utc": datetime.now(timezone.utc).isoformat(), "path_id": PATH_ID, **event}
    with LEDGER_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _cumulative_g_cpu_h() -> float:
    if not LEDGER_PATH.exists():
        return 0.0
    total = 0.0
    for line in LEDGER_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("path_id") == PATH_ID and "cpu_h" in rec:
            total += float(rec["cpu_h"])
    return total


def _cumulative_g_steps() -> int:
    if not LEDGER_PATH.exists():
        return 0
    total = 0
    for line in LEDGER_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("path_id") == PATH_ID and "steps" in rec:
            total += int(rec["steps"])
    return total


def _ci95_t(values: List[float]) -> Tuple[float, float, float, float]:
    arr = np.asarray(values, dtype=float)
    n = arr.shape[0]
    mean = float(np.mean(arr))
    if n < 2:
        return mean, 0.0, mean, mean
    se = float(np.std(arr, ddof=1) / math.sqrt(n))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return mean, se, mean - t_crit * se, mean + t_crit * se


def _to_tensors(traj: EraTrajectories) -> Dict[str, torch.Tensor]:
    return {
        "obs": torch.from_numpy(traj.obs),
        "action": torch.from_numpy(traj.action),
        "future": torch.from_numpy(traj.future),
        "seq_obs": torch.from_numpy(traj.seq_obs),
        "seq_action": torch.from_numpy(traj.seq_action),
        "context_ids": torch.from_numpy(traj.context_ids),
        "y2": torch.from_numpy(traj.y2),
    }


def _extract_jepa_code(model: GradientLockedNeuralJEPA, obs: torch.Tensor, action: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        out = model.forward(obs, action)
        code = torch.cat([out.action_coords, out.passive_coords, out.residual_coords], dim=-1)
        return code.cpu().numpy()


def _train_jepa_arm(
    arm_name: str,
    seed: int,
    tr: Dict[str, torch.Tensor],
    val: Dict[str, torch.Tensor],
    te: Dict[str, torch.Tensor],
    tr_raw: EraTrajectories,
    te_raw: EraTrajectories,
    op_bank: Optional[PredictiveOperatorBank],
    rep_steps: int,
    y_steps: int,
    n_few: int,
    batch_size: int,
    auth_token: str,
    audit_interval: int = 250,
    tilt_ids: Tuple[str, ...] = (),
) -> Tuple[GradientLockedNeuralJEPA, Dict]:
    """Train one GradientLockedNeuralJEPA arm strictly within <=2,000 steps and isolated y-readout."""
    assert rep_steps + y_steps <= 2000, f"step cap violation: {rep_steps + y_steps} > 2000"
    model = GradientLockedNeuralJEPA(
        obs_dim=NonlinearMultiSourceWorld.OBS_DIM,
        action_dim=NonlinearMultiSourceWorld.ACTION_DIM,
        horizon=NonlinearMultiSourceWorld.HORIZON,
        y_dim=1,
        phi_dim=None,
        hidden_dim=64,
        latent_dim=32,
        action_rank=4,
        passive_rank=6,
        residual_rank=4,
        operator_ids=tilt_ids,
        seed=seed,
    )
    rng = np.random.default_rng(seed + 7001)
    n_tr = tr["obs"].shape[0]
    target_tr = model.phi(tr["future"])
    innov_tr = (
        op_bank.whitened_innovation_torch(tr["obs"], tr["action"], target_tr)
        if op_bank is not None
        else None
    )
    prior_val = op_bank.predict_torch(val["obs"], val["action"]) if op_bank is not None else None

    # Independent optimizers strictly enforcing parameter ownership
    opt_enc = torch.optim.AdamW(model.shared_grounded_parameters(), lr=3e-3, weight_decay=1e-4)
    opt_y = torch.optim.AdamW(model.y_readout_parameters(), lr=3e-2, weight_decay=0.15)
    tilt_params = [p for tilt in model.tilts.values() for p in tilt.parameters()]
    opt_tilt = torch.optim.AdamW(tilt_params, lr=3e-3, weight_decay=1e-4) if tilt_params else None

    # Initial closed-form subspace calibration under no_grad
    model.refresh_subspaces(tr["obs"], tr["action"], tr["future"])

    ownership_checks = []
    rep_curve = []
    lambda_tilt = 1.0

    # Phase 1: Representation learning on observable streams ONLY (ZERO y2 labels!)
    for step in range(1, rep_steps + 1):
        idx = torch.as_tensor(rng.integers(0, n_tr, size=batch_size), dtype=torch.long)
        i_batch = innov_tr[idx] if innov_tr is not None else None
        loss_dict = model.train_step(
            obs=tr["obs"][idx],
            action=tr["action"][idx],
            future=tr["future"][idx],
            y=None,
            optimizer=opt_enc,
            authorization_token=auth_token,
            prior_innovation_target=i_batch,
            context_ids=tr["context_ids"][idx],
            loss_keys=(model.OWNER_GROUNDED,),
            lambda_act=0.25,
            lambda_ctx=0.05,
            lambda_tilt=lambda_tilt,
            lambda_cov=0.02,
            max_model_steps=2000,
        )
        if step % audit_interval == 0 or step == rep_steps:
            model.refresh_subspaces(tr["obs"], tr["action"], tr["future"])
            audit = model.verify_gradient_ownership(
                val["obs"][:32],
                val["action"][:32],
                val["future"][:32],
                val["y2"][:32],
                prior_operator_pred=prior_val[:32] if prior_val is not None else None,
            )
            ownership_checks.append(
                {
                    "step": step,
                    "ok": audit.ok,
                    "max_y_to_shared_grad": audit.max_y_to_shared_grad,
                    "max_tilt_to_shared_grad": audit.max_tilt_to_shared_grad,
                    "max_tilt_to_y_grad": audit.max_tilt_to_y_grad,
                }
            )
            rep_curve.append({"step": step, "grounded_loss": loss_dict[model.OWNER_GROUNDED]})

    # Final closed-form dual+residual subspace refresh under no_grad
    subspace_info = model.refresh_subspaces(tr["obs"], tr["action"], tr["future"])

    # Phase 2: Isolated few-shot y2 readout on n_few stratified samples across episodes (strictly z.detach()!)
    few_idx = torch.as_tensor(np.linspace(0, n_tr - 1, n_few, dtype=int), dtype=torch.long)
    enc_snap_before = [p.detach().clone() for p in model.shared_grounded_parameters()]
    for _ in range(y_steps):
        model.train_step(
            obs=tr["obs"][few_idx],
            action=tr["action"][few_idx],
            future=tr["future"][few_idx],
            y=tr["y2"][few_idx],
            optimizer=opt_y,
            authorization_token=auth_token,
            loss_keys=(model.OWNER_Y,),
            max_model_steps=2000,
        )
    # Hard numerical proof that encoder weights changed by EXACTLY 0.0 during y-readout training
    max_enc_delta_during_y = max(
        float((p.detach() - snap).abs().max())
        for p, snap in zip(model.shared_grounded_parameters(), enc_snap_before)
    )
    # Calibrate observable BIC-BMA mixing weight strictly on the n_few training labels (identical for all JEPA arms!)
    y_bma_innov_w = model.calibrate_y_bma_weight(tr["obs"][few_idx], tr["action"][few_idx], tr["y2"][few_idx])

    # Evaluate on held-out test split (no_grad)
    with torch.no_grad():
        out_te = model.forward(te["obs"], te["action"])
        target_te = model.phi(te["future"])
        base_pred_mse = float(((out_te.base_prediction - target_te) ** 2).mean())
        if op_bank is not None:
            prior_te = op_bank.predict_torch(te["obs"], te["action"])
            w_inv = torch.as_tensor(np.linalg.inv(op_bank._whiten_matrix), dtype=target_te.dtype)
            combined_pred_mse = float(((out_te.residual_prediction @ w_inv + prior_te - target_te) ** 2).mean())
        else:
            combined_pred_mse = float(((0.5 * (out_te.base_prediction + out_te.residual_prediction) - target_te) ** 2).mean())
        y2_test_mse = float(((out_te.y_hat - te["y2"]) ** 2).mean())

    z_tr_code = _extract_jepa_code(model, tr["obs"], tr["action"])
    z_te_code = _extract_jepa_code(model, te["obs"], te["action"])
    probes_code = evaluate_linear_source_probes(z_tr_code, tr_raw.latents, z_te_code, te_raw.latents)
    with torch.no_grad():
        h_tr = model.forward(tr["obs"], tr["action"]).latent.cpu().numpy()
        h_te = model.forward(te["obs"], te["action"]).latent.cpu().numpy()
    probes_latent = evaluate_linear_source_probes(h_tr, tr_raw.latents, h_te, te_raw.latents)

    metrics = {
        "arm": arm_name,
        "total_params": sum(p.numel() for p in model.parameters()),
        "executed_steps": int(model.model_gradient_steps),
        "base_pred_mse": base_pred_mse,
        "combined_pred_mse": combined_pred_mse,
        "y2_fewshot_test_mse": y2_test_mse,
        "y_bma_innov_weight": y_bma_innov_w,
        "probes_dual_code": probes_code,
        "probes_latent_h": probes_latent,
        "subspace_info": subspace_info,
        "ownership_checks": ownership_checks,
        "ownership_all_zero": all(c["ok"] for c in ownership_checks) and max_enc_delta_during_y == 0.0,
        "max_enc_delta_during_y_phase": max_enc_delta_during_y,
        "rep_curve": rep_curve,
    }
    return model, metrics


def _train_gru_arm(
    seed: int,
    tr: Dict[str, torch.Tensor],
    te: Dict[str, torch.Tensor],
    tr_raw: EraTrajectories,
    te_raw: EraTrajectories,
    phi_projection: torch.Tensor,
    rep_steps: int,
    y_steps: int,
    n_few: int,
    batch_size: int,
    auth_token: str,
) -> Tuple[MatchedFreshGRU, Dict]:
    """Train strong Matched-Fresh-GRU baseline under identical step cap and y2 label access."""
    assert rep_steps + y_steps <= 2000

    gru = MatchedFreshGRU(
        obs_dim=NonlinearMultiSourceWorld.OBS_DIM,
        action_dim=NonlinearMultiSourceWorld.ACTION_DIM,
        horizon=NonlinearMultiSourceWorld.HORIZON,
        y_dim=1,
        phi_projection=phi_projection,
        hidden_dim=40,
        code_dim=14,
        seed=seed,
    )
    rng = np.random.default_rng(seed + 8001)
    n_tr = tr["obs"].shape[0]
    rep_params = list(gru.gru.parameters()) + list(gru.code_proj.parameters()) + list(gru.pred_head.parameters())
    opt_rep = torch.optim.AdamW(rep_params, lr=3e-3, weight_decay=1e-4)
    opt_y = torch.optim.AdamW(gru.y_readout.parameters(), lr=3e-2, weight_decay=0.15)
    steps_done = 0

    for _ in range(rep_steps):
        idx = torch.as_tensor(rng.integers(0, n_tr, size=batch_size), dtype=torch.long)
        opt_rep.zero_grad(set_to_none=True)
        pred, code, _ = gru.forward(tr["seq_obs"][idx], tr["seq_action"][idx])
        target = gru.phi(tr["future"][idx])
        # Match representation quality with grounded prediction + non-collapse regularization on code
        c_c = code - code.mean(dim=0, keepdim=True)
        c_std = torch.sqrt(c_c.var(dim=0, unbiased=False) + 1e-4)
        loss = ((pred - target) ** 2).mean() + 0.02 * torch.relu(0.5 - c_std).mean()
        loss.backward()
        record_external_gradient_step(auth_token)
        opt_rep.step()
        steps_done += 1

    few_idx = torch.as_tensor(np.linspace(0, n_tr - 1, n_few, dtype=int), dtype=torch.long)
    for _ in range(y_steps):
        opt_y.zero_grad(set_to_none=True)
        _, _, y_hat = gru.forward(tr["seq_obs"][few_idx], tr["seq_action"][few_idx])
        loss_y = ((y_hat - tr["y2"][few_idx]) ** 2).mean()
        loss_y.backward()
        record_external_gradient_step(auth_token)
        opt_y.step()
        steps_done += 1

    with torch.no_grad():
        pred_te, code_te, y_hat_te = gru.forward(te["seq_obs"], te["seq_action"])
        _, code_tr, _ = gru.forward(tr["seq_obs"], tr["seq_action"])
        h_tr, _ = gru.encode_sequence(tr["seq_obs"], tr["seq_action"])
        h_te, _ = gru.encode_sequence(te["seq_obs"], te["seq_action"])
        target_te = gru.phi(te["future"])
        pred_mse = float(((pred_te - target_te) ** 2).mean())
        y2_test_mse = float(((y_hat_te - te["y2"]) ** 2).mean())

    probes_code = evaluate_linear_source_probes(
        code_tr.cpu().numpy(), tr_raw.latents, code_te.cpu().numpy(), te_raw.latents
    )
    probes_h = evaluate_linear_source_probes(
        h_tr.cpu().numpy(), tr_raw.latents, h_te.cpu().numpy(), te_raw.latents
    )
    return gru, {
        "arm": "Matched-Fresh-GRU",
        "total_params": sum(p.numel() for p in gru.parameters()),
        "executed_steps": steps_done,
        "base_pred_mse": pred_mse,
        "combined_pred_mse": pred_mse,
        "y2_fewshot_test_mse": y2_test_mse,
        "probes_dual_code": probes_code,
        "probes_latent_h": probes_h,
    }


def _run_poison_and_drift_probes(
    model_full: GradientLockedNeuralJEPA,
    op_bank_full: PredictiveOperatorBank,
    val_raw: EraTrajectories,
    te_raw: EraTrajectories,
    te: Dict[str, torch.Tensor],
    seed: int,
) -> Dict:
    """Zero-gradient-budget scientific probes for G-H4 (poison quarantine) and G-H5 (representation drift)."""
    rng = np.random.default_rng(seed + 9101)
    phi_val = model_full.phi(torch.from_numpy(val_raw.future)).numpy()
    phi_te = model_full.phi(te["future"]).numpy()

    # Probe G-H4: Inject both explosive poison and subtle biased poison into a copy of the bank
    poison_bank = PredictiveOperatorBank(
        op_bank_full.obs_dim, op_bank_full.action_dim, op_bank_full.target_dim, n_rff=op_bank_full.n_rff, seed=seed
    )
    poison_bank._omega = op_bank_full._omega.copy()
    poison_bank._phase = op_bank_full._phase.copy()
    for k, W in op_bank_full.operators.items():
        poison_bank.inject_external_operator(k, W)
    # Explosive poisoned operator (scale 15x) + sign-flipped subtle poisoned operator
    ref_W = next(iter(op_bank_full.operators.values()))
    poison_bank.inject_external_operator("poison_explosive", rng.normal(0.0, 15.0, size=ref_W.shape))
    poison_bank.inject_external_operator("poison_adversarial_flip", -2.5 * ref_W)

    statuses = poison_bank.calibrate_and_gate(val_raw.obs, val_raw.action, phi_val, eps_tol=0.20, alpha=0.01)
    explosive_quarantined = statuses.get("poison_explosive") == "QUARANTINED"
    flip_quarantined = statuses.get("poison_adversarial_flip") == "QUARANTINED"
    healthy_surviving = sum(1 for k in op_bank_full.operators if statuses.get(k) == "ACTIVE")
    pred_clean = op_bank_full.predict(te_raw.obs, te_raw.action)
    pred_defended = poison_bank.predict(te_raw.obs, te_raw.action)
    defended_mse = float(np.mean((pred_defended - phi_te) ** 2))
    clean_mse = float(np.mean((pred_clean - phi_te) ** 2))

    # Probe G-H5: Invertible GL(d_h) neural representation drift (condition number ~8)
    # Apply invertible transform T to final latent coordinates h -> h T and T^{-1} to downstream heads
    with torch.no_grad():
        h_before = model_full.forward(te["obs"], te["action"]).latent.clone()
        pred_before = model_full.forward(te["obs"], te["action"]).base_prediction.clone()
        d_h = h_before.shape[1]
        Q1, _ = np.linalg.qr(rng.normal(size=(d_h, d_h)))
        Q2, _ = np.linalg.qr(rng.normal(size=(d_h, d_h)))
        s_vals = np.geomspace(1.0, 8.0, d_h)
        T = torch.as_tensor(Q1 @ np.diag(s_vals) @ Q2.T, dtype=h_before.dtype)
        T_inv = torch.linalg.inv(T)
        h_drifted = h_before @ T
        # Exact functional operator prediction under drifted latent basis:
        # W_pass_drifted = W_pass @ T^{-T}, so h_drifted @ W_pass_drifted.T = h_before @ W_pass.T
        w_p = model_full.passive_head.weight.detach()
        b_p = model_full.passive_head.bias.detach()
        w_a = model_full.action_head.weight.detach()
        b_a = model_full.action_head.bias.detach()
        w_p_drift = w_p @ T_inv.T
        w_a_drift = w_a @ T_inv.T
        pass_drift = h_drifted @ w_p_drift.T + b_p
        gain_drift = (h_drifted @ w_a_drift.T + b_a).reshape(h_drifted.shape[0], model_full.target_dim, model_full.action_dim)
        pred_drifted = pass_drift + torch.einsum("ntd,nd->nt", gain_drift, te["action"])
        latent_drift_rel = float(torch.linalg.norm(h_drifted - h_before) / max(float(torch.linalg.norm(h_before)), 1e-12))
        func_drift_rel = float(torch.linalg.norm(pred_drifted - pred_before) / max(float(torch.linalg.norm(pred_before)), 1e-12))

    return {
        "poison_defense": {
            "explosive_quarantined": explosive_quarantined,
            "adversarial_flip_quarantined": flip_quarantined,
            "healthy_operators_surviving": healthy_surviving,
            "healthy_operators_total": len(op_bank_full.operators),
            "clean_bank_test_mse": clean_mse,
            "defended_bank_test_mse": defended_mse,
        },
        "representation_drift": {
            "transform_condition_number": 8.0,
            "raw_latent_rel_distortion": latent_drift_rel,
            "predictive_functional_rel_distortion": func_drift_rel,
        },
    }


def run_single_root(
    root_seed: int,
    rep_steps: int,
    y_steps: int,
    n_few: int,
    batch_size: int,
    save_checkpoints: bool,
) -> Dict:
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()
    torch.manual_seed(root_seed)
    np.random.seed(root_seed % (2**32 - 1))

    world = NonlinearMultiSourceWorld(root_seed)
    # Prior eras 1..4 observable transitions ONLY (0 gradient steps, 0 y2 labels, 0 latent access)
    prior_eras = [world.sample_era(era_id=e, n_samples=400, split_seed_offset=1) for e in range(1, 5)]
    # Target era 5 splits: train (600), val (200), test (300)
    tr_raw = world.sample_era(era_id=5, n_samples=600, split_seed_offset=10)
    val_raw = world.sample_era(era_id=5, n_samples=200, split_seed_offset=20)
    te_raw = world.sample_era(era_id=5, n_samples=300, split_seed_offset=30)
    tr, val, te = _to_tensors(tr_raw), _to_tensors(val_raw), _to_tensors(te_raw)

    # Fixed grounded observable projection Phi (shared across all arms for identical target scale)
    ref_model = GradientLockedNeuralJEPA(
        obs_dim=world.OBS_DIM,
        action_dim=world.ACTION_DIM,
        horizon=world.HORIZON,
        y_dim=1,
        residual_rank=4,
        seed=root_seed,
    )
    phi_proj = ref_model.phi_projection.detach().clone()

    # Build non-gradient observable-only PredictiveOperatorBank from Prior Eras 1..4
    op_bank_full = PredictiveOperatorBank(
        obs_dim=world.OBS_DIM,
        action_dim=world.ACTION_DIM,
        target_dim=ref_model.target_dim,
        n_rff=64,
        seed=root_seed + 100,
    )
    prior_cv_mses = {}
    for e_idx, era_traj in enumerate(prior_eras, start=1):
        phi_e = ref_model.phi(torch.from_numpy(era_traj.future)).numpy()
        prior_cv_mses[f"era_{e_idx}"] = op_bank_full.fit_and_add_operator(
            f"op_era_{e_idx}", era_traj.obs, era_traj.action, phi_e
        )
    phi_val_np = ref_model.phi(val["future"]).numpy()
    gate_statuses = op_bank_full.calibrate_and_gate(val_raw.obs, val_raw.action, phi_val_np)

    # Progressive accumulation diagnostic: 1-era bank vs 4-era bank (0 gradient steps)
    op_bank_1era = PredictiveOperatorBank(
        obs_dim=world.OBS_DIM,
        action_dim=world.ACTION_DIM,
        target_dim=ref_model.target_dim,
        n_rff=64,
        seed=root_seed + 100,
    )
    phi_e1 = ref_model.phi(torch.from_numpy(prior_eras[0].future)).numpy()
    op_bank_1era.fit_and_add_operator("op_era_1", prior_eras[0].obs, prior_eras[0].action, phi_e1)
    op_bank_1era.calibrate_and_gate(val_raw.obs, val_raw.action, phi_val_np)

    phi_te_np = ref_model.phi(te["future"]).numpy()
    op_bank_random = op_bank_full.build_matched_random_clone(seed=root_seed + 555)
    operator_diagnostics = {
        "null_zero_test_mse": float(np.mean(phi_te_np ** 2)),
        "bank_1era_test_mse": float(np.mean((op_bank_1era.predict(te_raw.obs, te_raw.action) - phi_te_np) ** 2)),
        "bank_4era_test_mse": float(np.mean((op_bank_full.predict(te_raw.obs, te_raw.action) - phi_te_np) ** 2)),
        "bank_random_test_mse": float(np.mean((op_bank_random.predict(te_raw.obs, te_raw.action) - phi_te_np) ** 2)),
        "gate_statuses": gate_statuses,
        "bma_weights": dict(op_bank_full.weights),
        "prior_cv_mses": prior_cv_mses,
    }

    steps_before = get_executed_gradient_steps()
    prior_steps = _cumulative_g_steps()
    planned_root_steps = 4 * (rep_steps + y_steps)
    if prior_steps + planned_root_steps > MAX_TOTAL_STEPS_CAP:
        raise GradientAuthorizationError(
            f"G-MIXDOG-01 cumulative step cap exceeded: prior={prior_steps}, "
            f"planned_root={planned_root_steps}, cap={MAX_TOTAL_STEPS_CAP}"
        )
    with authorized_gradient_context(
        PATH_ID, AUTH_TOKEN, max_total_steps=MAX_TOTAL_STEPS_CAP, prior_executed_steps=prior_steps
    ) as tok:
        m_full, res_full = _train_jepa_arm(
            "OPERA-Neural-Full", root_seed, tr, val, te, tr_raw, te_raw,
            op_bank=op_bank_full, rep_steps=rep_steps, y_steps=y_steps, n_few=n_few,
            batch_size=batch_size, auth_token=tok,
        )
        m_rand, res_rand = _train_jepa_arm(
            "OPERA-Neural-RandomOp", root_seed, tr, val, te, tr_raw, te_raw,
            op_bank=op_bank_random, rep_steps=rep_steps, y_steps=y_steps, n_few=n_few,
            batch_size=batch_size, auth_token=tok,
        )
        m_pass, res_pass = _train_jepa_arm(
            "Passive-JEPA-Grounded", root_seed, tr, val, te, tr_raw, te_raw,
            op_bank=None, rep_steps=rep_steps, y_steps=y_steps, n_few=n_few,
            batch_size=batch_size, auth_token=tok,
        )
        m_gru, res_gru = _train_gru_arm(
            root_seed, tr, te, tr_raw, te_raw, phi_projection=phi_proj,
            rep_steps=rep_steps, y_steps=y_steps, n_few=n_few, batch_size=batch_size, auth_token=tok,
        )
    # Live module-level check that lock automatically restored!
    assert is_gradient_locked() is True, "GRADIENT_EXECUTION_LOCK failed to restore!"
    jepa_steps_executed = get_executed_gradient_steps() - steps_before

    # Zero-gradient probes for G-H4 (poison defense) and G-H5 (representation drift)
    extra_probes = _run_poison_and_drift_probes(m_full, op_bank_full, val_raw, te_raw, te, seed=root_seed)

    if save_checkpoints:
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "root_seed": root_seed,
                "opera_full_state": m_full.state_dict(),
                "opera_random_state": m_rand.state_dict(),
                "passive_jepa_state": m_pass.state_dict(),
                "matched_gru_state": m_gru.state_dict(),
                "operator_bank_weights": {k: v.tolist() for k, v in op_bank_full.operators.items()},
                "operator_bank_bma": op_bank_full.weights,
            },
            CKPT_DIR / f"root_{root_seed}.pt",
        )

    wall_s = time.perf_counter() - t_wall0
    cpu_s = time.process_time() - t_cpu0
    return {
        "root_seed": root_seed,
        "rep_steps": rep_steps,
        "y_steps": y_steps,
        "n_few": n_few,
        "jepa_tracked_steps": jepa_steps_executed,
        "total_arm_steps": (
            res_full["executed_steps"]
            + res_rand["executed_steps"]
            + res_pass["executed_steps"]
            + res_gru["executed_steps"]
        ),
        "wall_sec": wall_s,
        "cpu_sec": cpu_s,
        "cpu_h": cpu_s / 3600.0,
        "operator_diagnostics": operator_diagnostics,
        "arms": {
            "OPERA-Neural-Full": res_full,
            "OPERA-Neural-RandomOp": res_rand,
            "Passive-JEPA-Grounded": res_pass,
            "Matched-Fresh-GRU": res_gru,
        },
        "probes": extra_probes,
        "lock_restored": is_gradient_locked(),
    }


def aggregate_verdicts(root_records: List[Dict]) -> Dict:
    n = len(root_records)
    # G-H1: Non-suppressive coexistence on other latent sources (s0, s2, s3)
    delta_r2_code = [
        r["arms"]["OPERA-Neural-Full"]["probes_dual_code"]["other_sources_mean"]
        - r["arms"]["Passive-JEPA-Grounded"]["probes_dual_code"]["other_sources_mean"]
        for r in root_records
    ]
    delta_r2_h = [
        r["arms"]["OPERA-Neural-Full"]["probes_latent_h"]["other_sources_mean"]
        - r["arms"]["Passive-JEPA-Grounded"]["probes_latent_h"]["other_sources_mean"]
        for r in root_records
    ]
    r2_full_h = [r["arms"]["OPERA-Neural-Full"]["probes_latent_h"]["other_sources_mean"] for r in root_records]
    r2_pass_h = [r["arms"]["Passive-JEPA-Grounded"]["probes_latent_h"]["other_sources_mean"] for r in root_records]
    r2_full_code = [r["arms"]["OPERA-Neural-Full"]["probes_dual_code"]["other_sources_mean"] for r in root_records]
    r2_pass_code = [r["arms"]["Passive-JEPA-Grounded"]["probes_dual_code"]["other_sources_mean"] for r in root_records]
    r2_gru_h = [r["arms"]["Matched-Fresh-GRU"]["probes_latent_h"]["other_sources_mean"] for r in root_records]

    gh1_code_m, gh1_code_se, gh1_code_lo, gh1_code_hi = _ci95_t(delta_r2_code)
    gh1_h_m, gh1_h_se, gh1_h_lo, gh1_h_hi = _ci95_t(delta_r2_h)
    gh1_supported = (gh1_h_lo >= -0.03) and (gh1_code_lo >= -0.03)

    # G-H2: Causal knowledge-content advantage on unseen target y2 few-shot MSE
    mse_full = [r["arms"]["OPERA-Neural-Full"]["y2_fewshot_test_mse"] for r in root_records]
    mse_rand = [r["arms"]["OPERA-Neural-RandomOp"]["y2_fewshot_test_mse"] for r in root_records]
    mse_pass = [r["arms"]["Passive-JEPA-Grounded"]["y2_fewshot_test_mse"] for r in root_records]
    mse_gru = [r["arms"]["Matched-Fresh-GRU"]["y2_fewshot_test_mse"] for r in root_records]

    log_ratio_vs_rand = [math.log(max(a, 1e-12) / max(b, 1e-12)) for a, b in zip(mse_full, mse_rand)]
    log_ratio_vs_pass = [math.log(max(a, 1e-12) / max(b, 1e-12)) for a, b in zip(mse_full, mse_pass)]
    log_ratio_vs_gru = [math.log(max(a, 1e-12) / max(b, 1e-12)) for a, b in zip(mse_full, mse_gru)]
    diff_vs_rand = [a - b for a, b in zip(mse_full, mse_rand)]

    lr_r_m, _, lr_r_lo, lr_r_hi = _ci95_t(log_ratio_vs_rand)
    lr_p_m, _, lr_p_lo, lr_p_hi = _ci95_t(log_ratio_vs_pass)
    lr_g_m, _, lr_g_lo, lr_g_hi = _ci95_t(log_ratio_vs_gru)
    df_r_m, _, df_r_lo, df_r_hi = _ci95_t(diff_vs_rand)
    gh2_supported = (lr_r_hi < 0.0) and (df_r_hi < 0.0)

    # G-H3: Gradient ownership integrity (100% checkpoints == 0.0)
    total_audits = sum(
        len(r["arms"][arm]["ownership_checks"])
        for r in root_records
        for arm in ("OPERA-Neural-Full", "OPERA-Neural-RandomOp", "Passive-JEPA-Grounded")
    )
    all_zero_audits = all(
        r["arms"][arm]["ownership_all_zero"]
        for r in root_records
        for arm in ("OPERA-Neural-Full", "OPERA-Neural-RandomOp", "Passive-JEPA-Grounded")
    )
    max_y_leak = max(
        c["max_y_to_shared_grad"]
        for r in root_records
        for arm in ("OPERA-Neural-Full", "OPERA-Neural-RandomOp", "Passive-JEPA-Grounded")
        for c in r["arms"][arm]["ownership_checks"]
    )
    max_enc_delta = max(
        r["arms"][arm]["max_enc_delta_during_y_phase"]
        for r in root_records
        for arm in ("OPERA-Neural-Full", "OPERA-Neural-RandomOp", "Passive-JEPA-Grounded")
    )
    gh3_supported = bool(all_zero_audits and max_y_leak == 0.0 and max_enc_delta == 0.0)

    # G-H4 (poison defense), G-H5 (drift invariance), G-H6 (multi-era accumulation)
    explosive_caught = sum(1 for r in root_records if r["probes"]["poison_defense"]["explosive_quarantined"])
    flip_caught = sum(1 for r in root_records if r["probes"]["poison_defense"]["adversarial_flip_quarantined"])
    healthy_kept = sum(r["probes"]["poison_defense"]["healthy_operators_surviving"] for r in root_records)
    healthy_tot = sum(r["probes"]["poison_defense"]["healthy_operators_total"] for r in root_records)
    max_func_drift = max(r["probes"]["representation_drift"]["predictive_functional_rel_distortion"] for r in root_records)
    min_lat_drift = min(r["probes"]["representation_drift"]["raw_latent_rel_distortion"] for r in root_records)
    mse_1era = [r["operator_diagnostics"]["bank_1era_test_mse"] for r in root_records]
    mse_4era = [r["operator_diagnostics"]["bank_4era_test_mse"] for r in root_records]
    lr_4_vs_1 = [math.log(max(a, 1e-12) / max(b, 1e-12)) for a, b in zip(mse_4era, mse_1era)]
    lr41_m, _, lr41_lo, lr41_hi = _ci95_t(lr_4_vs_1)

    return {
        "n_roots": n,
        "roots": [r["root_seed"] for r in root_records],
        "param_counts": {
            arm: root_records[0]["arms"][arm]["total_params"]
            for arm in ("OPERA-Neural-Full", "OPERA-Neural-RandomOp", "Passive-JEPA-Grounded", "Matched-Fresh-GRU")
        },
        "steps_per_model": {
            arm: root_records[0]["arms"][arm]["executed_steps"]
            for arm in ("OPERA-Neural-Full", "OPERA-Neural-RandomOp", "Passive-JEPA-Grounded", "Matched-Fresh-GRU")
        },
        "total_optimizer_steps_all_roots": sum(r["total_arm_steps"] for r in root_records),
        "total_wall_sec": sum(r["wall_sec"] for r in root_records),
        "total_cpu_sec": sum(r["cpu_sec"] for r in root_records),
        "total_cpu_h": sum(r["cpu_h"] for r in root_records),
        "preregistered_verdicts": {
            "G-H1_non_suppressive_coexistence": {
                "verdict": "SUPPORTED" if gh1_supported else "NOT_SUPPORTED",
                "criterion": "95% CI lower bound of delta R^2(OPERA-Full - Passive-JEPA) >= -0.03 on both latent h and dual code",
                "other_sources_r2_latent_h": {"OPERA-Full": float(np.mean(r2_full_h)), "Passive-JEPA": float(np.mean(r2_pass_h)), "Matched-GRU": float(np.mean(r2_gru_h))},
                "delta_r2_latent_h": {"mean": gh1_h_m, "ci95": [gh1_h_lo, gh1_h_hi]},
                "other_sources_r2_dual_code": {"OPERA-Full": float(np.mean(r2_full_code)), "Passive-JEPA": float(np.mean(r2_pass_code))},
                "delta_r2_dual_code": {"mean": gh1_code_m, "ci95": [gh1_code_lo, gh1_code_hi]},
                "per_source_r2_latent_h": {
                    src: {
                        arm: float(np.mean([r["arms"][arm]["probes_latent_h"][src] for r in root_records]))
                        for arm in ("OPERA-Neural-Full", "OPERA-Neural-RandomOp", "Passive-JEPA-Grounded", "Matched-Fresh-GRU")
                    }
                    for src in ("s0_passive_osc", "s1_action", "s2_passive_ctx", "s3_new_law")
                },
            },
            "G-H2_knowledge_content_advantage": {
                "verdict": "SUPPORTED" if gh2_supported else "NOT_SUPPORTED",
                "criterion": "95% t-CI upper bound < 0 for OPERA-Neural-Full vs OPERA-Neural-RandomOp unseen target y2 few-shot MSE",
                "y2_test_mse_mean": {
                    "OPERA-Neural-Full": float(np.mean(mse_full)),
                    "OPERA-Neural-RandomOp": float(np.mean(mse_rand)),
                    "Passive-JEPA-Grounded": float(np.mean(mse_pass)),
                    "Matched-Fresh-GRU": float(np.mean(mse_gru)),
                },
                "log_mse_ratio_vs_RandomOp": {"mean": lr_r_m, "ci95": [lr_r_lo, lr_r_hi]},
                "mse_diff_vs_RandomOp": {"mean": df_r_m, "ci95": [df_r_lo, df_r_hi]},
                "log_mse_ratio_vs_PassiveJEPA": {"mean": lr_p_m, "ci95": [lr_p_lo, lr_p_hi]},
                "log_mse_ratio_vs_MatchedGRU": {"mean": lr_g_m, "ci95": [lr_g_lo, lr_g_hi]},
                "wins_vs_RandomOp": f"{sum(a < b for a, b in zip(mse_full, mse_rand))}/{n}",
                "wins_vs_PassiveJEPA": f"{sum(a < b for a, b in zip(mse_full, mse_pass))}/{n}",
                "wins_vs_MatchedGRU": f"{sum(a < b for a, b in zip(mse_full, mse_gru))}/{n}",
            },
            "G-H3_gradient_ownership_integrity": {
                "verdict": "SUPPORTED" if gh3_supported else "NOT_SUPPORTED",
                "criterion": "0.0 cross-owner gradient norm at 100% of autograd.grad checkpoints and 0.0 encoder delta during y-phase",
                "total_checkpoints_verified": total_audits,
                "max_y_to_shared_grad": max_y_leak,
                "max_enc_delta_during_y_phase": max_enc_delta,
                "lock_restored_all_roots": all(r["lock_restored"] for r in root_records),
            },
        },
        "diagnostic_probes": {
            "G-H4_neural_poison_quarantine": {
                "explosive_quarantined": f"{explosive_caught}/{n}",
                "adversarial_flip_quarantined": f"{flip_caught}/{n}",
                "healthy_operators_preserved": f"{healthy_kept}/{healthy_tot}",
                "verdict": "SUPPORTED" if (explosive_caught == n and flip_caught == n and healthy_kept == healthy_tot) else "PARTIAL",
            },
            "G-H5_representation_drift_identity": {
                "max_predictive_functional_rel_distortion": max_func_drift,
                "min_raw_latent_rel_distortion": min_lat_drift,
                "verdict": "SUPPORTED" if (max_func_drift < 1e-5 and min_lat_drift > 0.5) else "NOT_SUPPORTED",
            },
            "G-H6_multiera_operator_accumulation": {
                "bank_1era_mean_mse": float(np.mean(mse_1era)),
                "bank_4era_mean_mse": float(np.mean(mse_4era)),
                "log_mse_ratio_4era_vs_1era": {"mean": lr41_m, "ci95": [lr41_lo, lr41_hi]},
                "verdict": "SUPPORTED" if lr41_hi < 0.0 else "NOT_SUPPORTED",
            },
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run authorized G-MIXDOG-01 neural experiment")
    parser.add_argument("--smoke", action="store_true", help="Run 1-root smoke & budget probe only")
    parser.add_argument("--rep-steps", type=int, default=1400, help="Representation training steps (<=1600)")
    parser.add_argument("--y-steps", type=int, default=400, help="Isolated y-readout steps (rep+y<=2000)")
    parser.add_argument("--n-few", type=int, default=24, help="Few-shot labels for unseen target y2")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--force", action="store_true", help="Re-run even if root JSON already exists")
    args = parser.parse_args()

    if args.rep_steps + args.y_steps > 2000:
        raise ValueError(f"Approved step cap per model is 2000, got {args.rep_steps + args.y_steps}")

    # Pin 1 CPU thread so small MLPs avoid OpenMP spin-wait and keep CPU-h ultra-low
    torch.set_num_threads(1)

    if args.smoke:
        rem = BUDGET_CAP_CPU_H - _cumulative_g_cpu_h()
        if rem <= 0.05:
            raise RuntimeError(f"Insufficient remaining G-MIXDOG-01 budget: {rem:.4f} CPU-h")
        rec = run_single_root(
            root_seed=APPROVED_DEV_ROOTS[0],
            rep_steps=min(args.rep_steps, 400),
            y_steps=min(args.y_steps, 200),
            n_few=args.n_few,
            batch_size=args.batch_size,
            save_checkpoints=False,
        )
        _log_ledger(
            {
                "event": "SMOKE_COMPLETE",
                "root_seed": rec["root_seed"],
                "steps": rec["total_arm_steps"],
                "wall_sec": rec["wall_sec"],
                "cpu_sec": rec["cpu_sec"],
                "cpu_h": rec["cpu_h"],
                "lock_restored": rec["lock_restored"],
            }
        )
        summary = {
            "mode": "SMOKE",
            "root_seed": rec["root_seed"],
            "wall_sec": rec["wall_sec"],
            "cpu_sec": rec["cpu_sec"],
            "cpu_h": rec["cpu_h"],
            "projected_12root_full_cpu_h": rec["cpu_h"] * 12.0 * ((args.rep_steps + args.y_steps) / max(rec["rep_steps"] + rec["y_steps"], 1)),
            "lock_restored": rec["lock_restored"],
            "param_counts": {k: v["total_params"] for k, v in rec["arms"].items()},
            "y2_mse": {k: round(v["y2_fewshot_test_mse"], 4) for k, v in rec["arms"].items()},
            "other_r2_h": {k: round(v["probes_latent_h"]["other_sources_mean"], 4) for k, v in rec["arms"].items()},
            "s3_r2_code": {k: round(v["probes_dual_code"]["s3_new_law"], 4) for k, v in rec["arms"].items()},
            "ownership_all_zero": all(
                rec["arms"][a]["ownership_all_zero"]
                for a in ("OPERA-Neural-Full", "OPERA-Neural-RandomOp", "Passive-JEPA-Grounded")
            ),
            "probes": rec["probes"],
        }
        print(json.dumps(summary, indent=2))
        return 0

    ROOTS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    all_records: List[Dict] = []
    for seed in APPROVED_DEV_ROOTS:
        root_file = ROOTS_DIR / f"root_{seed}.json"
        if root_file.exists() and not args.force:
            all_records.append(json.loads(root_file.read_text(encoding="utf-8")))
            continue
        used_h = _cumulative_g_cpu_h()
        if used_h >= BUDGET_CAP_CPU_H - 0.10:
            _log_ledger({"event": "BUDGET_STOP", "root_seed": seed, "used_cpu_h": used_h})
            raise RuntimeError(f"Stopped before root {seed}: cumulative CPU-h {used_h:.4f} near cap {BUDGET_CAP_CPU_H}")
        _log_ledger({"event": "ROOT_START", "root_seed": seed, "used_cpu_h_before": used_h})
        rec = run_single_root(
            root_seed=seed,
            rep_steps=args.rep_steps,
            y_steps=args.y_steps,
            n_few=args.n_few,
            batch_size=args.batch_size,
            save_checkpoints=True,
        )
        # Atomic write per root
        tmp = root_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(root_file)
        _log_ledger(
            {
                "event": "ROOT_END",
                "root_seed": seed,
                "steps": rec["total_arm_steps"],
                "wall_sec": rec["wall_sec"],
                "cpu_sec": rec["cpu_sec"],
                "cpu_h": rec["cpu_h"],
                "lock_restored": rec["lock_restored"],
            }
        )
        all_records.append(rec)

    agg = aggregate_verdicts(all_records)
    agg["cumulative_g_mixdog_01_cpu_h_including_probes"] = _cumulative_g_cpu_h()
    agg["cumulative_g_mixdog_01_steps_including_probes"] = _cumulative_g_steps()
    agg["budget_cap_cpu_h"] = BUDGET_CAP_CPU_H
    agg["step_cap_total"] = MAX_TOTAL_STEPS_CAP
    agg["gradient_lock_final_state"] = is_gradient_locked()
    RESULTS_PATH.write_text(json.dumps(agg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(agg, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
