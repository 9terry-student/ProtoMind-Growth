"""G-MIXDOG-02 Frozen Pre-Execution Runner & 0-Gradient Contract Verifier.

Status: PENDING_USER_APPROVAL (ALL gradient execution hard-blocked by GradientAuthorityLedger
until `records/GRADIENT_REGISTRATION.json` marks `G-MIXDOG-02` as APPROVED).

Fixes ALL audited G-MIXDOG-01 P1/P2/P3 defects:
  * Single pre-commit lease authority (`core/gradient_ledger.py`): atomic OS lockfile,
    hash-chained JSONL, concurrent step & CPU reservation, conservative crash full-charge,
    and unified step counting across JEPA + active tilt + isolated y_readout + GRU + smoke.
  * Fresh DEV seeds `996013..996036` (24 independent roots; 0 collision with protected/prior/G01).
  * Exact total step cap calculated from scratch:
      1 smoke root (2,400) + 24 roots x 4 arms x 1,800 (172,800) + 1 crash margin root (7,200)
      = 182,400 total steps; CPU-h cap = 0.80 CPU-h.
  * Symmetric (O_t, A_t) boundary: ZERO context_ids; Prior-Era-only operator calibration.
  * Output-RMS & exact unit-innovation-energy matched `RandomOp` + independent gating check.
  * Unhandicapped `MatchedStrongGRU` (bottleneck `code_proj` directly in prediction path + 44D hidden).
  * Factored evaluation decomposing: knowledge content vs dimension (4D vs 14D) vs prior
    (Exact Marginal-Likelihood Slab+Innov & symmetric Exact-ML Isotropic for GRU) vs background
    preservation (`y_bg_control`).
  * Per-source worst-source `G2-H1`, active-tilt 3-way `G2-H3`, held-out gross+subtle `G2-H4`,
    empirical gradient-trained drift `G2-H5` (step 600 -> step 1200), and data-matched Era 6
    multi-era transfer `G2-H6` (4-era vs 4-split 1-era matched sample size).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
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
    ActiveLease,
    EnergyMatchedOperatorBank,
    ExactMarginalLikelihoodSlabReadout,
    GradientAuthorityLedger,
    GradientAuthorizationError,
    NeuralOperaG2,
    is_authority_locked,
)
from mixdog_unified_001.eval.neural_worlds_g2 import (
    EraTrajectoriesG2,
    MatchedStrongGRU,
    NonlinearWorldG2,
    evaluate_linear_source_probes_g2,
)

PATH_ID = "G-MIXDOG-02"
APPROVED_DEV_ROOTS = list(range(996013, 996037))  # 24 fresh DEV roots
SMOKE_SEED = 996037  # Dedicated non-reporting smoke/contract seed (never leaks reporting DEV roots!)
MAX_STEPS_PER_MODEL = 2000
PLANNED_REP_STEPS = 1200
PLANNED_TILT_STEPS = 200
PLANNED_Y_STEPS = 400  # 1200 + 200 + 400 = 1800 <= 2000
PLANNED_TOTAL_STEPS_CAP = 182400
PLANNED_CPU_H_CAP = 0.80

REGISTRATION_PATH = ROOT / "records" / "GRADIENT_REGISTRATION.json"
AUTHORITY_LEDGER_PATH = ROOT / "records" / "G_MIXDOG_02_AUTHORITY_LEDGER.jsonl"
ROOTS_DIR = ROOT / "records" / "g_mixdog_02_roots"
CKPT_DIR = ROOT / "records" / "g_mixdog_02_checkpoints"
RESULTS_PATH = ROOT / "records" / "G_MIXDOG_02_RESULTS.json"


def _git_head_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out
    except Exception:
        return "UNKNOWN"


def _ci95_t(values: List[float]) -> Tuple[float, float, float, float]:
    arr = np.asarray(values, dtype=float)
    n = arr.shape[0]
    mean = float(np.mean(arr))
    if n < 2:
        return mean, 0.0, mean, mean
    se = float(np.std(arr, ddof=1) / math.sqrt(n))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return mean, se, mean - t_crit * se, mean + t_crit * se


def _to_tensors(traj: EraTrajectoriesG2) -> Dict[str, torch.Tensor]:
    return {
        "obs": torch.from_numpy(traj.obs),
        "action": torch.from_numpy(traj.action),
        "future": torch.from_numpy(traj.future),
        "seq_obs": torch.from_numpy(traj.seq_obs),
        "seq_action": torch.from_numpy(traj.seq_action),
        "y2_novel": torch.from_numpy(traj.y2_novel),
        "y_bg_control": torch.from_numpy(traj.y_bg_control),
    }


def _build_prior_banks(
    world: NonlinearWorldG2,
    phi_proj: torch.Tensor,
    root_seed: int,
) -> Tuple[
    EnergyMatchedOperatorBank,
    EnergyMatchedOperatorBank,
    EnergyMatchedOperatorBank,
    EnergyMatchedOperatorBank,
    np.ndarray,
    Dict[str, float],
]:
    """Fit Full 4-era bank strictly on Prior Eras 1-4 (ZERO target-era data), plus matched controls.

    Returns:
        bank_full: 4 operators (Eras 1-4, 480 samples each = 1,920 train + 640 prior-val).
        bank_rand_matched: output-RMS-matched forced wrong-knowledge clone.
        bank_1era_matched: 4 operators trained strictly on Era 1 (4 disjoint splits x 480 = 1,920 train
            + 640 Era-1 val) to match sample size and ensemble cardinality 1-to-1 for G2-H6!
        bank_1era_single: auxiliary 1-operator Era-1 bank (480 samples) for diagnostic transparency.
    """
    obs_dim = world.OBS_DIM
    act_dim = world.ACTION_DIM
    tgt_dim = world.HORIZON * obs_dim
    phi_np = phi_proj.detach().cpu().numpy()

    def _phi_np(fut: np.ndarray) -> np.ndarray:
        return (fut @ phi_np).reshape(fut.shape[0], tgt_dim)

    bank_seed = root_seed * 1009 + 11
    rand_seed = root_seed * 1009 + 99
    bank_full = EnergyMatchedOperatorBank(obs_dim, act_dim, tgt_dim, n_rff=64, max_whiten_cond=10.0, seed=bank_seed)
    bank_1era_matched = EnergyMatchedOperatorBank(obs_dim, act_dim, tgt_dim, n_rff=64, max_whiten_cond=10.0, seed=bank_seed)
    bank_1era_single = EnergyMatchedOperatorBank(obs_dim, act_dim, tgt_dim, n_rff=64, max_whiten_cond=10.0, seed=bank_seed)

    prior_val_obs, prior_val_act, prior_val_tgt = [], [], []
    e1_val_obs, e1_val_act, e1_val_tgt = [], [], []
    for era in range(1, 5):
        tr_e = world.sample_era(era_id=era, n_samples=480, split_seed_offset=100 + era)
        va_e = world.sample_era(era_id=era, n_samples=160, split_seed_offset=5000 + era)
        tgt_tr = _phi_np(tr_e.future)
        tgt_va = _phi_np(va_e.future)
        bank_full.fit_and_add_operator(f"op_era_{era}", tr_e.obs, tr_e.action, tgt_tr)
        if era == 1:
            bank_1era_single.fit_and_add_operator("op_era_1", tr_e.obs, tr_e.action, tgt_tr)
        prior_val_obs.append(va_e.obs)
        prior_val_act.append(va_e.action)
        prior_val_tgt.append(tgt_va)

        # Data-matched Era-1-only 4-operator control (4 disjoint splits x 480 train + 4 x 160 val)
        tr_e1 = world.sample_era(era_id=1, n_samples=480, split_seed_offset=1100 + era)
        va_e1 = world.sample_era(era_id=1, n_samples=160, split_seed_offset=5100 + era)
        bank_1era_matched.fit_and_add_operator(f"op_era1_split_{era}", tr_e1.obs, tr_e1.action, _phi_np(tr_e1.future))
        e1_val_obs.append(va_e1.obs)
        e1_val_act.append(va_e1.action)
        e1_val_tgt.append(_phi_np(va_e1.future))

    p_obs = np.concatenate(prior_val_obs, axis=0)
    p_act = np.concatenate(prior_val_act, axis=0)
    p_tgt = np.concatenate(prior_val_tgt, axis=0)
    e1_obs = np.concatenate(e1_val_obs, axis=0)
    e1_act = np.concatenate(e1_val_act, axis=0)
    e1_tgt = np.concatenate(e1_val_tgt, axis=0)

    # Strict Prior-Era-only calibration (ZERO target-era observables!)
    full_statuses = bank_full.calibrate_on_prior_val(p_obs, p_act, p_tgt, enforce_gate=True)
    bank_1era_matched.calibrate_on_prior_val(e1_obs, e1_act, e1_tgt, enforce_gate=True)
    bank_1era_single.calibrate_on_prior_val(e1_obs[:160], e1_act[:160], e1_tgt[:160], enforce_gate=True)

    # Energy-matched forced wrong-knowledge clone (for causal knowledge-content arm)
    bank_rand_matched = bank_full.build_energy_matched_random_clone(
        p_obs, p_act, p_tgt, seed=rand_seed, enforce_gate=False
    )
    # Independently gated random clone (proving gate does NOT copy Full's weights!)
    bank_rand_gated = bank_full.build_energy_matched_random_clone(
        p_obs, p_act, p_tgt, seed=rand_seed, enforce_gate=True
    )

    ref_rms = float(np.sqrt(np.mean(bank_full.predict(p_obs, p_act) ** 2)))
    rand_rms = float(np.sqrt(np.mean(bank_rand_matched.predict(p_obs, p_act) ** 2)))
    diag = {
        "prior_val_full_out_rms": ref_rms,
        "prior_val_rand_out_rms": rand_rms,
        "out_rms_rel_diff": abs(rand_rms - ref_rms) / max(ref_rms, 1e-12),
        "full_whiten_cond": bank_full.whiten_condition_number,
        "rand_whiten_cond": bank_rand_matched.whiten_condition_number,
        "full_active_ops": sum(1 for s in full_statuses.values() if s == "ACTIVE"),
        "rand_independent_gate_quarantined": sum(1 for s in bank_rand_gated.statuses.values() if s == "QUARANTINED"),
        "rand_independent_gate_total": len(bank_rand_gated.statuses),
    }
    return bank_full, bank_rand_matched, bank_1era_matched, bank_1era_single, p_tgt.astype(np.float32), diag


def _factored_readout_eval(
    z_base_tr: np.ndarray,
    z_innov_tr: np.ndarray,
    y_tr: np.ndarray,
    z_base_te: np.ndarray,
    z_innov_te: np.ndarray,
    y_te: np.ndarray,
    ridge: float = 1.0,
) -> Dict[str, float]:
    """Factored evaluation separating dimension (4D vs 14D), isotropic ML, and Slab+Innov ML."""
    z_full_tr = np.concatenate([z_base_tr, z_innov_tr], axis=-1)
    z_full_te = np.concatenate([z_base_te, z_innov_te], axis=-1)

    w14, b14 = ExactMarginalLikelihoodSlabReadout.fit_fixed_ridge(z_full_tr, y_tr, ridge=ridge)
    mse_14d = float(np.mean((z_full_te @ w14 + b14 - y_te) ** 2))

    w4, b4 = ExactMarginalLikelihoodSlabReadout.fit_fixed_ridge(z_innov_tr, y_tr, ridge=ridge)
    mse_4d = float(np.mean((z_innov_te @ w4 + b4 - y_te) ** 2))

    iso_fit = ExactMarginalLikelihoodSlabReadout.fit_isotropic(z_full_tr, y_tr)
    pred_iso = ExactMarginalLikelihoodSlabReadout.predict_single(iso_fit, z_full_te)
    mse_iso = float(np.mean((pred_iso - y_te) ** 2))

    ml_fit = ExactMarginalLikelihoodSlabReadout.fit(z_base_tr, z_innov_tr, y_tr)
    pred_ml = ExactMarginalLikelihoodSlabReadout.predict(ml_fit, z_base_te, z_innov_te)
    mse_ml = float(np.mean((pred_ml - y_te) ** 2))
    return {
        "mse_fixed_ridge_14d": mse_14d,
        "mse_fixed_ridge_4d": mse_4d,
        "mse_exact_ml_iso_14d": mse_iso,
        "mse_exact_ml_slab_innov": mse_ml,
        "ml_innov_prior_share": ml_fit.innov_prior_share,
        "ml_tau_slab_sq": ml_fit.tau_slab_sq,
        "ml_tau_innov_sq": ml_fit.tau_innov_sq,
    }


def run_zero_grad_contract_check(root_seed: int = SMOKE_SEED) -> Dict[str, object]:
    """Execute COMPLETE 0-gradient pre-execution verification contract (Directive §6 & §7).

    Uses a temporary scratch ledger path for lock-denial probes so AUTHORITY_LEDGER_PATH is
    NEVER touched or charged even after G-MIXDOG-02 is approved.
    """
    with tempfile.TemporaryDirectory() as td:
        scratch_ledger = GradientAuthorityLedger(Path(td) / "scratch_ledger.jsonl", REGISTRATION_PATH)
        g01_auth = scratch_ledger.load_path_authorization("G-MIXDOG-01")
        g02_auth = scratch_ledger.load_path_authorization("G-MIXDOG-02")

        g01_blocked = False
        try:
            scratch_ledger.reserve_lease("G-MIXDOG-01", reserved_steps=10, reserved_cpu_h=0.001, run_kind="PROBE")
        except GradientAuthorizationError:
            g01_blocked = True

        # Verify unapproved/pending state blocks reservation using scratch ledger (safe pre- and post-approval)
        g02_is_pending = g02_auth.approval_state == "PENDING_USER_APPROVAL"
        g02_pending_blocked = False
        if g02_is_pending:
            try:
                scratch_ledger.reserve_lease("G-MIXDOG-02", reserved_steps=10, reserved_cpu_h=0.001, run_kind="PROBE")
            except GradientAuthorizationError:
                g02_pending_blocked = True
        else:
            # Post-approval safety check: verify an explicitly PENDING mock registration still fails closed
            mock_reg = Path(td) / "mock_pending.json"
            mock_reg.write_text(
                json.dumps({"registered_paths": [{"path_id": "G-MIXDOG-02", "approval_state": "PENDING_USER_APPROVAL", "proposed_total_steps_cap": 100, "proposed_cpu_hours_cap": 0.1}]}),
                encoding="utf-8",
            )
            try:
                GradientAuthorityLedger(Path(td) / "mock.jsonl", mock_reg).reserve_lease("G-MIXDOG-02", 10, 0.001, "PROBE")
            except GradientAuthorizationError:
                g02_pending_blocked = True

    # 2. Construct world, prior-only banks, and models (0 gradient steps!)
    world = NonlinearWorldG2(root_seed=root_seed)
    tr_raw = world.sample_era(era_id=5, n_samples=960, split_seed_offset=10000)
    te_raw = world.sample_era(era_id=5, n_samples=480, split_seed_offset=20000)
    tr = _to_tensors(tr_raw)
    te = _to_tensors(te_raw)

    m_jepa = NeuralOperaG2(
        obs_dim=world.OBS_DIM,
        action_dim=world.ACTION_DIM,
        horizon=world.HORIZON,
        y_dim=1,
        hidden_dim=64,
        latent_dim=32,
        action_rank=4,
        passive_rank=6,
        residual_rank=4,
        tilt_ids=("op_tilt_0",),
        seed=root_seed,
    )
    m_gru = MatchedStrongGRU(
        obs_dim=world.OBS_DIM,
        action_dim=world.ACTION_DIM,
        horizon=world.HORIZON,
        y_dim=1,
        phi_projection=m_jepa.phi_projection,
        hidden_dim=44,
        code_dim=14,
        seed=root_seed,
    )
    jepa_params = sum(p.numel() for p in m_jepa.parameters())
    jepa_shared_params = sum(p.numel() for p in m_jepa.shared_grounded_parameters())
    gru_params = sum(p.numel() for p in m_gru.parameters())

    bank_full, bank_rand, _, _, p_tgt_np, bank_diag = _build_prior_banks(world, m_jepa.phi_projection, root_seed)
    target_tr = m_jepa.phi(tr["future"])
    p_va_tgt = torch.from_numpy(p_tgt_np)

    innov_full = bank_full.unit_energy_innovation_torch(tr["obs"], tr["action"], target_tr)
    innov_rand = bank_rand.unit_energy_innovation_torch(tr["obs"], tr["action"], target_tr)
    innov_pass, pass_cond = EnergyMatchedOperatorBank.passive_unit_energy_target(p_va_tgt, target_tr, max_whiten_cond=10.0)
    poison_probe = _run_poison_probes_g2(bank_full, world, m_jepa.phi_projection, seed=root_seed)

    e_full = float((innov_full ** 2).mean())
    e_rand = float((innov_rand ** 2).mean())
    e_pass = float((innov_pass ** 2).mean())

    # 3. Non-updating autograd ownership audit (including active tilt!)
    m_jepa.refresh_subspaces(tr["obs"], tr["action"], tr["future"])
    own = m_jepa.verify_gradient_ownership(
        tr["obs"][:32], tr["action"][:32], tr["future"][:32], innov_full[:32], tr["y2_novel"][:32]
    )

    # 4. Non-updating autograd proof that MatchedStrongGRU code_proj receives future-prediction gradient!
    pred_g, _, _, _, _ = m_gru.forward(tr["seq_obs"][:32], tr["seq_action"][:32])
    loss_g = ((pred_g - target_tr[:32]) ** 2).mean()
    g_code_proj = torch.autograd.grad(loss_g, list(m_gru.code_proj.parameters()), allow_unused=True)
    gru_code_grad_norm = max((float(g.abs().max()) for g in g_code_proj if g is not None), default=0.0)

    # 5. Verify train_step refuses to run without active lease (0 steps executed!)
    opt_dummy = torch.optim.SGD(m_jepa.shared_grounded_parameters(), lr=1e-3)
    train_blocked = False
    try:
        m_jepa.train_step(
            tr["obs"][:8], tr["action"][:8], tr["future"][:8], innov_full[:8],
            optimizer=opt_dummy, lease=None, loss_key=m_jepa.OWNER_GROUNDED, model_tag="dry",
        )
    except GradientAuthorizationError:
        train_blocked = True

    # 6. Exact Marginal-Likelihood synthetic separation test (novel vs background target)
    rng = np.random.default_rng(root_seed * 1009 + 777)
    zb_syn = rng.normal(size=(24, 10))
    zi_syn = rng.normal(size=(24, 4))
    y_nov_syn = zi_syn @ np.array([[1.2], [-0.9], [0.5], [0.2]]) + rng.normal(0.0, 0.15, size=(24, 1))
    y_bg_syn = zb_syn[:, :3] @ np.array([[1.0], [-1.1], [0.8]]) + rng.normal(0.0, 0.15, size=(24, 1))
    fit_nov = ExactMarginalLikelihoodSlabReadout.fit(zb_syn, zi_syn, y_nov_syn)
    fit_bg = ExactMarginalLikelihoodSlabReadout.fit(zb_syn, zi_syn, y_bg_syn)

    ok = bool(
        is_authority_locked()
        and g01_auth.approval_state == "CLOSED_DO_NOT_EXECUTE"
        and g01_blocked
        and g02_pending_blocked
        and train_blocked
        and bank_diag["out_rms_rel_diff"] < 1e-6
        and abs(e_full - 1.0) < 1e-5
        and abs(e_rand - 1.0) < 1e-5
        and abs(e_pass - 1.0) < 1e-5
        and bank_diag["full_whiten_cond"] <= 10.01
        and bank_diag["rand_whiten_cond"] <= 10.01
        and pass_cond <= 10.01
        and bank_diag["full_active_ops"] == 4
        and bank_diag["rand_independent_gate_quarantined"] == bank_diag["rand_independent_gate_total"]
        and poison_probe["explosive_quarantined"]
        and poison_probe["flip_quarantined"]
        and poison_probe["healthy_surviving"] == poison_probe["healthy_total"]
        and own.ok
        and gru_code_grad_norm > 1e-4
        and fit_nov.innov_prior_share > 0.75
        and fit_bg.innov_prior_share < 0.25
        and m_jepa.model_gradient_steps == 0
    )
    return {
        "contract_overall": "PASS" if ok else "FAIL",
        "smoke_seed": root_seed,
        "git_head": _git_head_sha(),
        "authority_locked": is_authority_locked(),
        "g01_closed_blocked": g01_blocked,
        "g02_approval_state": g02_auth.approval_state,
        "g02_pending_blocked": g02_pending_blocked,
        "train_step_without_lease_blocked": train_blocked,
        "measured_gradient_steps": int(m_jepa.model_gradient_steps),
        "param_counts": {
            "NeuralOperaG2_total": jepa_params,
            "NeuralOperaG2_shared_encoder": jepa_shared_params,
            "MatchedStrongGRU_total": gru_params,
        },
        "energy_matching": {
            **bank_diag,
            "pass_whiten_cond": pass_cond,
            "unit_innov_energy_full": e_full,
            "unit_innov_energy_rand": e_rand,
            "unit_innov_energy_pass": e_pass,
        },
        "poison_probe_preview": poison_probe,
        "ownership_audit": {
            "ok": own.ok,
            "active_tilt_count": own.active_tilt_count,
            "max_y_to_shared_grad": own.max_y_to_shared_grad,
            "max_tilt_to_shared_grad": own.max_tilt_to_shared_grad,
            "max_tilt_to_y_grad": own.max_tilt_to_y_grad,
        },
        "gru_bottleneck_grad_norm": gru_code_grad_norm,
        "ml_readout_synthetic": {
            "novel_innov_prior_share": fit_nov.innov_prior_share,
            "bg_innov_prior_share": fit_bg.innov_prior_share,
        },
    }


def _train_jepa_arm_g2(
    arm_name: str,
    seed: int,
    tr: Dict[str, torch.Tensor],
    val: Dict[str, torch.Tensor],
    te: Dict[str, torch.Tensor],
    tr_raw: EraTrajectoriesG2,
    te_raw: EraTrajectoriesG2,
    unit_innov_tr: torch.Tensor,
    unit_innov_val: torch.Tensor,
    rep_steps: int,
    tilt_steps: int,
    y_steps: int,
    n_few: int,
    batch_size: int,
    lease: ActiveLease,
    drift_snapshot_step: int = 600,
) -> Tuple[NeuralOperaG2, Dict]:
    """Train one NeuralOperaG2 arm strictly within ActiveLease and evaluate factored metrics + empirical drift."""
    assert rep_steps + tilt_steps + y_steps <= MAX_STEPS_PER_MODEL
    model = NeuralOperaG2(
        obs_dim=NonlinearWorldG2.OBS_DIM,
        action_dim=NonlinearWorldG2.ACTION_DIM,
        horizon=NonlinearWorldG2.HORIZON,
        y_dim=1,
        hidden_dim=64,
        latent_dim=32,
        action_rank=4,
        passive_rank=6,
        residual_rank=4,
        tilt_ids=("op_tilt_0",),
        seed=seed,
    )
    rng = np.random.default_rng(seed + 7101)
    n_tr = tr["obs"].shape[0]
    opt_enc = torch.optim.AdamW(model.shared_grounded_parameters(), lr=3e-3, weight_decay=1e-4)
    opt_tilt = torch.optim.AdamW(model.tilt_parameters(), lr=3e-3, weight_decay=1e-4)
    opt_y = torch.optim.AdamW(model.y_readout_parameters(), lr=3e-2, weight_decay=0.15)
    model.refresh_subspaces(tr["obs"], tr["action"], tr["future"])

    ownership_checks = []
    drift_snap_h: Optional[np.ndarray] = None
    drift_snap_pred: Optional[np.ndarray] = None
    mid_step = min(drift_snapshot_step, max(rep_steps // 2, 1))

    # Phase 1: Observable representation learning (ZERO y labels, ZERO context_ids!)
    for step in range(1, rep_steps + 1):
        idx = torch.as_tensor(rng.integers(0, n_tr, size=batch_size), dtype=torch.long)
        model.train_step(
            obs=tr["obs"][idx],
            action=tr["action"][idx],
            future=tr["future"][idx],
            unit_innovation_target=unit_innov_tr[idx],
            optimizer=opt_enc,
            lease=lease,
            loss_key=model.OWNER_GROUNDED,
            model_tag=arm_name,
            lambda_act=0.25,
            lambda_tilt=1.0,
            lambda_cov=0.02,
        )
        if step == mid_step:
            with torch.no_grad():
                o_mid = model.forward(te["obs"], te["action"])
                drift_snap_h = o_mid.latent.cpu().numpy()
                drift_snap_pred = o_mid.base_prediction.cpu().numpy()
        if step % 300 == 0 or step == rep_steps:
            model.refresh_subspaces(tr["obs"], tr["action"], tr["future"])
            aud = model.verify_gradient_ownership(
                val["obs"][:32], val["action"][:32], val["future"][:32], unit_innov_val[:32], val["y2_novel"][:32]
            )
            ownership_checks.append(
                {
                    "step": step,
                    "ok": aud.ok,
                    "max_y_to_shared_grad": aud.max_y_to_shared_grad,
                    "max_tilt_to_shared_grad": aud.max_tilt_to_shared_grad,
                    "max_tilt_to_y_grad": aud.max_tilt_to_y_grad,
                }
            )

    # Phase 1b: Active predictive-space tilt head training (detached base_prediction -> 0 grad to shared encoder!)
    enc_snap_tilt = [p.detach().clone() for p in model.shared_grounded_parameters()]
    for _ in range(tilt_steps):
        idx = torch.as_tensor(rng.integers(0, n_tr, size=batch_size), dtype=torch.long)
        model.train_step(
            obs=tr["obs"][idx],
            action=tr["action"][idx],
            future=tr["future"][idx],
            unit_innovation_target=unit_innov_tr[idx],
            optimizer=opt_tilt,
            lease=lease,
            loss_key="tilt:op_tilt_0",
            model_tag=arm_name,
        )
    max_enc_delta_tilt = max(
        float((p.detach() - s).abs().max()) for p, s in zip(model.shared_grounded_parameters(), enc_snap_tilt)
    )

    # Final closed-form subspace calibration under no_grad
    model.refresh_subspaces(tr["obs"], tr["action"], tr["future"])

    # Phase 2: Isolated linear y_readout training (strictly detached code -> 0 grad to shared encoder!)
    few_idx = torch.as_tensor(np.linspace(0, n_tr - 1, n_few, dtype=int), dtype=torch.long)
    enc_snap_y = [p.detach().clone() for p in model.shared_grounded_parameters()]
    for _ in range(y_steps):
        model.train_step(
            obs=tr["obs"][few_idx],
            action=tr["action"][few_idx],
            future=tr["future"][few_idx],
            unit_innovation_target=unit_innov_tr[few_idx],
            optimizer=opt_y,
            lease=lease,
            loss_key=model.OWNER_Y,
            model_tag=arm_name,
            y=tr["y2_novel"][few_idx],
        )
    max_enc_delta_y = max(
        float((p.detach() - s).abs().max()) for p, s in zip(model.shared_grounded_parameters(), enc_snap_y)
    )

    # Factored evaluation on held-out test split (ZERO gradient steps)
    with torch.no_grad():
        o_tr = model.forward(tr["obs"], tr["action"])
        o_te = model.forward(te["obs"], te["action"])
        zb_tr = torch.cat([o_tr.action_coords, o_tr.passive_coords], dim=-1).cpu().numpy()
        zi_tr = o_tr.residual_coords.cpu().numpy()
        zb_te = torch.cat([o_te.action_coords, o_te.passive_coords], dim=-1).cpu().numpy()
        zi_te = o_te.residual_coords.cpu().numpy()
        h_tr = o_tr.latent.cpu().numpy()
        h_te = o_te.latent.cpu().numpy()
        y_grad_head_mse = float(((o_te.y_hat - te["y2_novel"]) ** 2).mean())

        # Empirical gradient-trained drift (mid_step -> final rep_steps)
        assert drift_snap_h is not None and drift_snap_pred is not None
        lat_drift = float(np.linalg.norm(h_te - drift_snap_h) / max(np.linalg.norm(drift_snap_h), 1e-8))
        pred_drift = float(
            np.linalg.norm(o_te.base_prediction.cpu().numpy() - drift_snap_pred)
            / max(np.linalg.norm(drift_snap_pred), 1e-8)
        )

    fi = few_idx.cpu().numpy()
    y2_factored = _factored_readout_eval(zb_tr[fi], zi_tr[fi], tr_raw.y2_novel[fi], zb_te, zi_te, te_raw.y2_novel)
    ybg_factored = _factored_readout_eval(zb_tr[fi], zi_tr[fi], tr_raw.y_bg_control[fi], zb_te, zi_te, te_raw.y_bg_control)

    z_code_tr = np.concatenate([zb_tr, zi_tr], axis=-1)
    z_code_te = np.concatenate([zb_te, zi_te], axis=-1)
    probes_code = evaluate_linear_source_probes_g2(z_code_tr, tr_raw.latents, z_code_te, te_raw.latents)
    probes_h = evaluate_linear_source_probes_g2(h_tr, tr_raw.latents, h_te, te_raw.latents)

    return model, {
        "arm": arm_name,
        "total_params": sum(p.numel() for p in model.parameters()),
        "executed_steps": int(model.model_gradient_steps),
        "y2_grad_linear_14d_mse": y_grad_head_mse,
        "y2_factored": y2_factored,
        "y_bg_factored": ybg_factored,
        "probes_dual_code": probes_code,
        "probes_latent_h": probes_h,
        "empirical_drift": {
            "mid_step": mid_step,
            "final_step": rep_steps,
            "raw_latent_rel_drift": lat_drift,
            "predictive_signature_rel_drift": pred_drift,
        },
        "ownership_checks": ownership_checks,
        "max_enc_delta_during_tilt": max_enc_delta_tilt,
        "max_enc_delta_during_y": max_enc_delta_y,
        "ownership_all_zero": (
            all(c["ok"] for c in ownership_checks)
            and max_enc_delta_tilt == 0.0
            and max_enc_delta_y == 0.0
        ),
    }


def _train_gru_arm_g2(
    seed: int,
    tr: Dict[str, torch.Tensor],
    te: Dict[str, torch.Tensor],
    tr_raw: EraTrajectoriesG2,
    te_raw: EraTrajectoriesG2,
    phi_proj: torch.Tensor,
    rep_steps: int,
    y_steps: int,
    n_few: int,
    batch_size: int,
    lease: ActiveLease,
) -> Tuple[MatchedStrongGRU, Dict]:
    """Train unhandicapped MatchedStrongGRU strictly inside ActiveLease (all steps counted!)."""
    arm_name = "Matched-Strong-GRU-G2"
    assert rep_steps + y_steps <= MAX_STEPS_PER_MODEL
    gru = MatchedStrongGRU(
        obs_dim=NonlinearWorldG2.OBS_DIM,
        action_dim=NonlinearWorldG2.ACTION_DIM,
        horizon=NonlinearWorldG2.HORIZON,
        y_dim=1,
        phi_projection=phi_proj,
        hidden_dim=44,
        code_dim=14,
        seed=seed,
    )
    rng = np.random.default_rng(seed + 8101)
    n_tr = tr["obs"].shape[0]
    rep_params = list(gru.gru.parameters()) + list(gru.code_proj.parameters()) + list(gru.pred_head.parameters())
    y_params = list(gru.y_readout_code.parameters()) + list(gru.y_readout_hidden.parameters())
    opt_rep = torch.optim.AdamW(rep_params, lr=3e-3, weight_decay=1e-4)
    opt_y = torch.optim.AdamW(y_params, lr=3e-2, weight_decay=0.15)
    steps_done = 0

    for _ in range(rep_steps):
        idx = torch.as_tensor(rng.integers(0, n_tr, size=batch_size), dtype=torch.long)
        opt_rep.zero_grad(set_to_none=True)
        pred, _, _, _, _ = gru.forward(tr["seq_obs"][idx], tr["seq_action"][idx])
        target = gru.phi(tr["future"][idx])
        loss = ((pred - target) ** 2).mean()
        loss.backward()
        lease.consume_step(model_tag=arm_name)
        opt_rep.step()
        steps_done += 1

    few_idx = torch.as_tensor(np.linspace(0, n_tr - 1, n_few, dtype=int), dtype=torch.long)
    for _ in range(y_steps):
        opt_y.zero_grad(set_to_none=True)
        _, _, _, yc, yh = gru.forward(tr["seq_obs"][few_idx], tr["seq_action"][few_idx])
        loss_y = ((yc - tr["y2_novel"][few_idx]) ** 2).mean() + ((yh - tr["y2_novel"][few_idx]) ** 2).mean()
        loss_y.backward()
        lease.consume_step(model_tag=arm_name)
        opt_y.step()
        steps_done += 1

    with torch.no_grad():
        _, c_tr, h_tr, _, _ = gru.forward(tr["seq_obs"], tr["seq_action"])
        _, c_te, h_te, yc_te, yh_te = gru.forward(te["seq_obs"], te["seq_action"])
        mse_y_code_grad = float(((yc_te - te["y2_novel"]) ** 2).mean())
        mse_y_hid_grad = float(((yh_te - te["y2_novel"]) ** 2).mean())

    fi = few_idx.cpu().numpy()
    c_tr_raw, c_te_raw = c_tr.cpu().numpy(), c_te.cpu().numpy()
    h_tr_raw, h_te_raw = h_tr.cpu().numpy(), h_te.cpu().numpy()
    # Symmetric standardization from observable train split (identical to JEPA coordinate standardization)
    c_tr_s, c_te_s = ExactMarginalLikelihoodSlabReadout.standardize_pair(c_tr_raw, c_te_raw)
    h_tr_s, h_te_s = ExactMarginalLikelihoodSlabReadout.standardize_pair(h_tr_raw, h_te_raw)

    # Symmetric Exact-ML Type-II readout for GRU (eliminating G2-H2 readout asymmetry P1-1!)
    ml_c = ExactMarginalLikelihoodSlabReadout.fit_isotropic(c_tr_s[fi], tr_raw.y2_novel[fi])
    mse_ml_c = float(np.mean((ExactMarginalLikelihoodSlabReadout.predict_single(ml_c, c_te_s) - te_raw.y2_novel) ** 2))
    ml_h = ExactMarginalLikelihoodSlabReadout.fit_isotropic(h_tr_s[fi], tr_raw.y2_novel[fi])
    mse_ml_h = float(np.mean((ExactMarginalLikelihoodSlabReadout.predict_single(ml_h, h_te_s) - te_raw.y2_novel) ** 2))
    ml_bg_c = ExactMarginalLikelihoodSlabReadout.fit_isotropic(c_tr_s[fi], tr_raw.y_bg_control[fi])
    mse_ml_bg_c = float(np.mean((ExactMarginalLikelihoodSlabReadout.predict_single(ml_bg_c, c_te_s) - te_raw.y_bg_control) ** 2))

    wc, bc = ExactMarginalLikelihoodSlabReadout.fit_fixed_ridge(c_tr_s[fi], tr_raw.y2_novel[fi], ridge=1.0)
    wh, bh = ExactMarginalLikelihoodSlabReadout.fit_fixed_ridge(h_tr_s[fi], tr_raw.y2_novel[fi], ridge=1.0)
    wbg_c, bbg_c = ExactMarginalLikelihoodSlabReadout.fit_fixed_ridge(c_tr_s[fi], tr_raw.y_bg_control[fi], ridge=1.0)

    return gru, {
        "arm": arm_name,
        "total_params": sum(p.numel() for p in gru.parameters()),
        "executed_steps": steps_done,
        "y2_grad_code_14d_mse": mse_y_code_grad,
        "y2_grad_hidden_44d_mse": mse_y_hid_grad,
        "y2_exact_ml_code_14d_mse": mse_ml_c,
        "y2_exact_ml_hidden_44d_mse": mse_ml_h,
        "y2_ridge_code_14d_mse": float(np.mean((c_te_s @ wc + bc - te_raw.y2_novel) ** 2)),
        "y2_ridge_hidden_44d_mse": float(np.mean((h_te_s @ wh + bh - te_raw.y2_novel) ** 2)),
        "y_bg_exact_ml_code_14d_mse": mse_ml_bg_c,
        "y_bg_ridge_code_14d_mse": float(np.mean((c_te_s @ wbg_c + bbg_c - te_raw.y_bg_control) ** 2)),
        "probes_dual_code": evaluate_linear_source_probes_g2(c_tr_s, tr_raw.latents, c_te_s, te_raw.latents),
        "probes_latent_h": evaluate_linear_source_probes_g2(h_tr_s, tr_raw.latents, h_te_s, te_raw.latents),
    }


def _run_poison_probes_g2(
    bank_full: EnergyMatchedOperatorBank,
    world: NonlinearWorldG2,
    phi_proj: torch.Tensor,
    seed: int,
) -> Dict[str, object]:
    """Gross + subtle (0.3x, 0.5x RMS) poison probe with STRICTLY DISJOINT calibration and held-out eval splits."""
    rng = np.random.default_rng(seed * 1009 + 4242)
    va_cal = world.sample_era(era_id=1, n_samples=320, split_seed_offset=6001)
    va_eval = world.sample_era(era_id=1, n_samples=320, split_seed_offset=6501)
    phi_np = phi_proj.detach().cpu().numpy()
    tgt_cal = (va_cal.future @ phi_np).reshape(va_cal.future.shape[0], world.HORIZON * world.OBS_DIM)
    tgt_eval = (va_eval.future @ phi_np).reshape(va_eval.future.shape[0], world.HORIZON * world.OBS_DIM)

    # Evaluate BOTH clean and defended banks strictly out-of-sample on va_eval!
    clean_mse = float(np.mean((bank_full.predict(va_eval.obs, va_eval.action) - tgt_eval) ** 2))

    # Build a fresh copy with gross + subtle poisons injected, calibrated strictly on va_cal
    test_bank = EnergyMatchedOperatorBank(
        world.OBS_DIM, world.ACTION_DIM, tgt_cal.shape[1], n_rff=bank_full.n_rff, seed=seed * 1009 + 11
    )
    test_bank._rff_w = bank_full._rff_w.copy()
    test_bank._rff_b = bank_full._rff_b.copy()
    for k, W in bank_full.operators.items():
        test_bank.inject_external_operator(k, W)
    ref_W = next(iter(bank_full.operators.values()))
    rms_W = float(np.sqrt(np.mean(ref_W ** 2)))
    test_bank.inject_external_operator("poison_explosive", rng.normal(0.0, 10.0 * rms_W, size=ref_W.shape))
    test_bank.inject_external_operator("poison_flip", -2.0 * ref_W)
    test_bank.inject_external_operator("poison_subtle_03", ref_W + rng.normal(0.0, 0.3 * rms_W, size=ref_W.shape))
    test_bank.inject_external_operator("poison_subtle_05", ref_W + rng.normal(0.0, 0.5 * rms_W, size=ref_W.shape))
    statuses = test_bank.calibrate_on_prior_val(va_cal.obs, va_cal.action, tgt_cal, eps_tol=0.15, alpha=0.01, enforce_gate=True)
    defended_mse = float(np.mean((test_bank.predict(va_eval.obs, va_eval.action) - tgt_eval) ** 2))
    return {
        "clean_mse": clean_mse,
        "defended_mse": defended_mse,
        "explosive_quarantined": statuses["poison_explosive"] == "QUARANTINED",
        "flip_quarantined": statuses["poison_flip"] == "QUARANTINED",
        "subtle_03_status": statuses["poison_subtle_03"],
        "subtle_03_weight": float(test_bank.weights["poison_subtle_03"]),
        "subtle_05_status": statuses["poison_subtle_05"],
        "subtle_05_weight": float(test_bank.weights["poison_subtle_05"]),
        "healthy_surviving": sum(1 for k in bank_full.operators if statuses[k] == "ACTIVE"),
        "healthy_total": len(bank_full.operators),
    }


def run_single_root_g2(
    root_seed: int,
    ledger: GradientAuthorityLedger,
    rep_steps: int = PLANNED_REP_STEPS,
    tilt_steps: int = PLANNED_TILT_STEPS,
    y_steps: int = PLANNED_Y_STEPS,
    n_few: int = 24,
    batch_size: int = 64,
    run_kind: str = "ROOT",
    save_checkpoints: bool = True,
    output_json_path: Optional[Path] = None,
) -> Dict:
    """Execute one DEV root strictly inside a pre-committed GradientAuthorityLedger lease.

    All post-training diagnostics, atomic checkpoint saves, and atomic root-JSON persistence
    execute BEFORE the lease exits to COMMIT so a failure during persistence conservatively
    ABORTs the lease (allowing clean resume via the crash margin) rather than committing a
    root without its artifact on disk.
    """
    planned_jepa_steps = rep_steps + tilt_steps + y_steps
    planned_gru_steps = rep_steps + tilt_steps + y_steps  # matched exact total step count!
    reserved_steps = 3 * planned_jepa_steps + planned_gru_steps
    reserved_cpu_h = 0.03 if run_kind == "ROOT" else 0.02

    world = NonlinearWorldG2(root_seed=root_seed)
    tr_raw = world.sample_era(era_id=5, n_samples=960, split_seed_offset=10000)
    va_raw = world.sample_era(era_id=5, n_samples=320, split_seed_offset=15000)
    te_raw = world.sample_era(era_id=5, n_samples=480, split_seed_offset=20000)
    tr, va, te = _to_tensors(tr_raw), _to_tensors(va_raw), _to_tensors(te_raw)

    phi_proj = torch.eye(world.OBS_DIM)
    bank_full, bank_rand, bank_1era_matched, bank_1era_single, p_tgt_np, bank_diag = _build_prior_banks(
        world, phi_proj, root_seed
    )

    def _phi_t(fut: torch.Tensor) -> torch.Tensor:
        return (fut @ phi_proj).reshape(fut.shape[0], world.HORIZON * world.OBS_DIM)

    tgt_tr, tgt_va = _phi_t(tr["future"]), _phi_t(va["future"])
    p_va_tgt = torch.from_numpy(p_tgt_np)

    innov_full_tr = bank_full.unit_energy_innovation_torch(tr["obs"], tr["action"], tgt_tr)
    innov_full_va = bank_full.unit_energy_innovation_torch(va["obs"], va["action"], tgt_va)
    innov_rand_tr = bank_rand.unit_energy_innovation_torch(tr["obs"], tr["action"], tgt_tr)
    innov_rand_va = bank_rand.unit_energy_innovation_torch(va["obs"], va["action"], tgt_va)
    innov_pass_tr, _ = EnergyMatchedOperatorBank.passive_unit_energy_target(p_va_tgt, tgt_tr, max_whiten_cond=10.0)
    innov_pass_va, _ = EnergyMatchedOperatorBank.passive_unit_energy_target(p_va_tgt, tgt_va, max_whiten_cond=10.0)

    t_wall0 = time.perf_counter()
    with ledger.execution_lease(
        path_id=PATH_ID,
        reserved_steps=reserved_steps,
        reserved_cpu_h=reserved_cpu_h,
        run_kind=run_kind,
        root_seed=root_seed,
    ) as lease:
        m_full, res_full = _train_jepa_arm_g2(
            "OPERA-G2-Full", root_seed, tr, va, te, tr_raw, te_raw,
            innov_full_tr, innov_full_va, rep_steps, tilt_steps, y_steps, n_few, batch_size, lease,
        )
        m_rand, res_rand = _train_jepa_arm_g2(
            "OPERA-G2-RandomOp-Matched", root_seed, tr, va, te, tr_raw, te_raw,
            innov_rand_tr, innov_rand_va, rep_steps, tilt_steps, y_steps, n_few, batch_size, lease,
        )
        m_pass, res_pass = _train_jepa_arm_g2(
            "Passive-JEPA-G2", root_seed, tr, va, te, tr_raw, te_raw,
            innov_pass_tr, innov_pass_va, rep_steps, tilt_steps, y_steps, n_few, batch_size, lease,
        )
        m_gru, res_gru = _train_gru_arm_g2(
            root_seed, tr, te, tr_raw, te_raw, phi_proj,
            rep_steps=rep_steps + tilt_steps, y_steps=y_steps, n_few=n_few, batch_size=batch_size, lease=lease,
        )

        # Zero-gradient Era 6 transfer, poison diagnostics, checkpoint & root JSON all persist BEFORE COMMIT!
        e6_te = world.sample_era(era_id=6, n_samples=480, split_seed_offset=20006)
        e6_tgt = _phi_t(torch.from_numpy(e6_te.future)).numpy()
        bank_1era_matched_mse = float(np.mean((bank_1era_matched.predict(e6_te.obs, e6_te.action) - e6_tgt) ** 2))
        bank_1era_single_mse = float(np.mean((bank_1era_single.predict(e6_te.obs, e6_te.action) - e6_tgt) ** 2))
        bank_4era_mse = float(np.mean((bank_full.predict(e6_te.obs, e6_te.action) - e6_tgt) ** 2))
        poison_probe = _run_poison_probes_g2(bank_full, world, phi_proj, seed=root_seed)

        if save_checkpoints:
            CKPT_DIR.mkdir(parents=True, exist_ok=True)
            ckpt_path = CKPT_DIR / f"root_{root_seed}.pt"
            ckpt_tmp = ckpt_path.with_suffix(".pt.tmp")
            torch.save(
                {
                    "root_seed": root_seed,
                    "git_head": _git_head_sha(),
                    "opera_full_state": m_full.state_dict(),
                    "opera_rand_state": m_rand.state_dict(),
                    "passive_jepa_state": m_pass.state_dict(),
                    "strong_gru_state": m_gru.state_dict(),
                },
                ckpt_tmp,
            )
            ckpt_tmp.replace(ckpt_path)

        record = {
            "root_seed": root_seed,
            "git_head": _git_head_sha(),
            "executed_steps_total": int(lease.executed_steps),
            "wall_sec": time.perf_counter() - t_wall0,
            "cpu_h": float(lease.elapsed_cpu_h),
            "bank_diagnostics": bank_diag,
            "era6_bank_mse": {
                "bank_1era_matched": bank_1era_matched_mse,
                "bank_1era_single": bank_1era_single_mse,
                "bank_4era": bank_4era_mse,
            },
            "poison_probe": poison_probe,
            "arms": {
                "OPERA-G2-Full": res_full,
                "OPERA-G2-RandomOp-Matched": res_rand,
                "Passive-JEPA-G2": res_pass,
                "Matched-Strong-GRU-G2": res_gru,
            },
        }
        if output_json_path is not None:
            output_json_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = output_json_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            tmp.replace(output_json_path)

    assert is_authority_locked() is True, "Gradient authority failed to re-lock!"
    record["lock_restored"] = True
    return record


def evaluate_g_mixdog_02_verdicts(records: List[Dict]) -> Dict[str, object]:
    """Frozen preregistered statistical decision evaluator for G-MIXDOG-02 (G2-H1 through G2-H6).

    All thresholds are preregistered before ANY gradient step is executed and MUST NOT be relaxed post-hoc.
    """
    n = len(records)

    def _stat(vals: List[float]) -> Dict[str, float]:
        m, se, lo, hi = _ci95_t(vals)
        return {"mean": m, "se": se, "ci95_low": lo, "ci95_high": hi}

    def _log_ratio(num: List[float], den: List[float]) -> Dict[str, object]:
        lr = [math.log(max(a, 1e-12) / max(b, 1e-12)) for a, b in zip(num, den)]
        wins = sum(1 for a, b in zip(num, den) if a < b)
        st = _stat(lr)
        return {**st, "full_wins": wins, "n": len(lr), "mean_num": float(np.mean(num)), "mean_den": float(np.mean(den))}

    # G2-H1: Per-source non-suppressive coexistence (Full vs Passive on 14D dual code)
    s1_full = [r["arms"]["OPERA-G2-Full"]["probes_dual_code"]["s1_action"] for r in records]
    s1_pass = [r["arms"]["Passive-JEPA-G2"]["probes_dual_code"]["s1_action"] for r in records]
    s1_delta = [a - b for a, b in zip(s1_full, s1_pass)]
    per_source_deltas = {}
    for src in ("s0_passive_osc", "s2_passive_ctx", "s3_new_law"):
        d_src = [
            r["arms"]["OPERA-G2-Full"]["probes_dual_code"][src]
            - r["arms"]["Passive-JEPA-G2"]["probes_dual_code"][src]
            for r in records
        ]
        per_source_deltas[src] = _stat(d_src)
    s1_full_st = _stat(s1_full)
    s1_delta_st = _stat(s1_delta)
    h1_pass = bool(
        s1_full_st["ci95_low"] > 0.70
        and s1_delta_st["ci95_low"] > 0.0
        and all(per_source_deltas[s]["ci95_low"] >= -0.03 for s in per_source_deltas)
    )

    # G2-H2: Factored knowledge-content causality on y2_novel
    # Primary: Exact-ML Slab+Innov for JEPA arms vs symmetric Exact-ML Isotropic on standardized GRU code_14d & hidden_44d
    ml_full = [r["arms"]["OPERA-G2-Full"]["y2_factored"]["mse_exact_ml_slab_innov"] for r in records]
    ml_rand = [r["arms"]["OPERA-G2-RandomOp-Matched"]["y2_factored"]["mse_exact_ml_slab_innov"] for r in records]
    ml_pass = [r["arms"]["Passive-JEPA-G2"]["y2_factored"]["mse_exact_ml_slab_innov"] for r in records]
    gru_ml_c14 = [r["arms"]["Matched-Strong-GRU-G2"]["y2_exact_ml_code_14d_mse"] for r in records]
    gru_ml_h44 = [r["arms"]["Matched-Strong-GRU-G2"]["y2_exact_ml_hidden_44d_mse"] for r in records]

    h2_vs_rand = _log_ratio(ml_full, ml_rand)
    h2_vs_pass = _log_ratio(ml_full, ml_pass)
    h2_vs_gru_c14 = _log_ratio(ml_full, gru_ml_c14)
    h2_vs_gru_h44 = _log_ratio(ml_full, gru_ml_h44)

    # Secondary factored probes (isotropic ML, fixed ridge 14D/4D, and background safety)
    iso_full = [r["arms"]["OPERA-G2-Full"]["y2_factored"]["mse_exact_ml_iso_14d"] for r in records]
    r14_full = [r["arms"]["OPERA-G2-Full"]["y2_factored"]["mse_fixed_ridge_14d"] for r in records]
    r14_rand = [r["arms"]["OPERA-G2-RandomOp-Matched"]["y2_factored"]["mse_fixed_ridge_14d"] for r in records]
    r14_pass = [r["arms"]["Passive-JEPA-G2"]["y2_factored"]["mse_fixed_ridge_14d"] for r in records]
    r14_gru = [r["arms"]["Matched-Strong-GRU-G2"]["y2_ridge_code_14d_mse"] for r in records]
    r4_full = [r["arms"]["OPERA-G2-Full"]["y2_factored"]["mse_fixed_ridge_4d"] for r in records]
    r4_rand = [r["arms"]["OPERA-G2-RandomOp-Matched"]["y2_factored"]["mse_fixed_ridge_4d"] for r in records]
    r4_pass = [r["arms"]["Passive-JEPA-G2"]["y2_factored"]["mse_fixed_ridge_4d"] for r in records]
    bg_ml_full = [r["arms"]["OPERA-G2-Full"]["y_bg_factored"]["mse_exact_ml_slab_innov"] for r in records]
    bg_r14_full = [r["arms"]["OPERA-G2-Full"]["y_bg_factored"]["mse_fixed_ridge_14d"] for r in records]
    bg_safety = _log_ratio(bg_ml_full, bg_r14_full)

    h2_pass = bool(
        h2_vs_rand["ci95_high"] < 0.0
        and h2_vs_pass["ci95_high"] < 0.0
        and h2_vs_gru_c14["ci95_high"] < 0.0
        and h2_vs_gru_h44["ci95_high"] < 0.0
        and bg_safety["ci95_high"] <= 0.05
    )

    # G2-H3: Strict 3-way gradient ownership with active tilt across all 3 JEPA arms x N roots
    jepa_arms = ("OPERA-G2-Full", "OPERA-G2-RandomOp-Matched", "Passive-JEPA-G2")
    all_own_ok = all(r["arms"][a]["ownership_all_zero"] for r in records for a in jepa_arms)
    max_tilt_delta = max(r["arms"][a]["max_enc_delta_during_tilt"] for r in records for a in jepa_arms)
    max_y_delta = max(r["arms"][a]["max_enc_delta_during_y"] for r in records for a in jepa_arms)

    # G2-H4: Gross + subtle poison defense + independent RandomOp gating
    expl_rate = float(np.mean([1.0 if r["poison_probe"]["explosive_quarantined"] else 0.0 for r in records]))
    flip_rate = float(np.mean([1.0 if r["poison_probe"]["flip_quarantined"] else 0.0 for r in records]))
    healthy_rate = float(
        np.mean([r["poison_probe"]["healthy_surviving"] / max(r["poison_probe"]["healthy_total"], 1) for r in records])
    )
    rand_gate_rate = float(
        np.mean(
            [
                r["bank_diagnostics"]["rand_independent_gate_quarantined"]
                / max(r["bank_diagnostics"]["rand_independent_gate_total"], 1)
                for r in records
            ]
        )
    )
    mse_ratios = [r["poison_probe"]["defended_mse"] / max(r["poison_probe"]["clean_mse"], 1e-12) for r in records]
    mse_ratio_st = _stat(mse_ratios)
    subtle05_w = _stat([r["poison_probe"]["subtle_05_weight"] for r in records])
    subtle03_w = _stat([r["poison_probe"]["subtle_03_weight"] for r in records])
    h4_pass = bool(
        expl_rate == 1.0
        and flip_rate == 1.0
        and healthy_rate == 1.0
        and rand_gate_rate == 1.0
        and mse_ratio_st["ci95_high"] <= 1.05
        and subtle05_w["mean"] <= 0.15
    )

    # G2-H5: Empirical gradient-trained drift (raw latent vs predictive signature, step 600 -> 1200)
    raw_d = [r["arms"]["OPERA-G2-Full"]["empirical_drift"]["raw_latent_rel_drift"] for r in records]
    pred_d = [r["arms"]["OPERA-G2-Full"]["empirical_drift"]["predictive_signature_rel_drift"] for r in records]
    drift_diff_st = _stat([a - b for a, b in zip(raw_d, pred_d)])
    h5_pass = bool(drift_diff_st["ci95_low"] > 0.0)

    # G2-H6: Multi-era operator bank transfer on unseen Era 6 (data-matched 4-era vs 4-split 1-era!)
    e6_4 = [r["era6_bank_mse"]["bank_4era"] for r in records]
    e6_1m = [r["era6_bank_mse"]["bank_1era_matched"] for r in records]
    h6_lr = _log_ratio(e6_4, e6_1m)
    h6_pass = bool(h6_lr["ci95_high"] < 0.0)

    return {
        "n_roots": n,
        "verdicts": {
            "G2-H1_per_source_coexistence": "SUPPORTED" if h1_pass else "NOT_SUPPORTED",
            "G2-H2_factored_knowledge_causality": "SUPPORTED" if h2_pass else "NOT_SUPPORTED",
            "G2-H3_3way_gradient_ownership": "SUPPORTED" if all_own_ok else "NOT_SUPPORTED",
            "G2-H4_gross_and_subtle_poison_defense": "SUPPORTED" if h4_pass else "NOT_SUPPORTED",
            "G2-H5_empirical_gradient_drift_identity": "SUPPORTED" if h5_pass else "NOT_SUPPORTED",
            "G2-H6_era6_multi_era_bank_transfer": "SUPPORTED" if h6_pass else "NOT_SUPPORTED",
        },
        "details": {
            "G2-H1": {"s1_full": s1_full_st, "s1_delta_vs_passive": s1_delta_st, "per_source_deltas": per_source_deltas},
            "G2-H2": {
                "primary_exact_ml_vs_rand": h2_vs_rand,
                "primary_exact_ml_vs_passive": h2_vs_pass,
                "primary_exact_ml_vs_gru_ml_code14": h2_vs_gru_c14,
                "primary_exact_ml_vs_gru_ml_hid44": h2_vs_gru_h44,
                "bg_control_safety_ml_vs_ridge14": bg_safety,
                "factored_probe_iso_ml_14d_full_vs_gru_code14": _log_ratio(iso_full, gru_ml_c14),
                "factored_probe_iso_ml_14d_full_vs_gru_hid44": _log_ratio(iso_full, gru_ml_h44),
                "factored_probe_A_fixed_ridge_14d_vs_rand": _log_ratio(r14_full, r14_rand),
                "factored_probe_A_fixed_ridge_14d_vs_passive": _log_ratio(r14_full, r14_pass),
                "factored_probe_A_fixed_ridge_14d_vs_gru": _log_ratio(r14_full, r14_gru),
                "factored_probe_B_fixed_ridge_4d_vs_rand": _log_ratio(r4_full, r4_rand),
                "factored_probe_B_fixed_ridge_4d_vs_passive": _log_ratio(r4_full, r4_pass),
            },
            "G2-H3": {"all_zero": all_own_ok, "max_enc_delta_tilt": max_tilt_delta, "max_enc_delta_y": max_y_delta},
            "G2-H4": {
                "explosive_quarantine_rate": expl_rate,
                "flip_quarantine_rate": flip_rate,
                "healthy_survival_rate": healthy_rate,
                "rand_independent_gate_quarantine_rate": rand_gate_rate,
                "defended_over_clean_mse_ratio": mse_ratio_st,
                "subtle_03_weight": subtle03_w,
                "subtle_05_weight": subtle05_w,
            },
            "G2-H5": {"raw_drift": _stat(raw_d), "pred_drift": _stat(pred_d), "raw_minus_pred": drift_diff_st},
            "G2-H6": h6_lr,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="G-MIXDOG-02 frozen pre-execution verifier and runner")
    parser.add_argument("--dry-run-contract", action="store_true", help="Run 0-gradient pre-execution contract check")
    parser.add_argument("--smoke", action="store_true", help="Run 1-root authorized smoke probe (requires APPROVED)")
    parser.add_argument("--n-few", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    torch.set_num_threads(1)

    if args.dry_run_contract:
        report = run_zero_grad_contract_check()
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["contract_overall"] == "PASS" else 1

    ledger = GradientAuthorityLedger(AUTHORITY_LEDGER_PATH, REGISTRATION_PATH)
    if args.smoke:
        rec = run_single_root_g2(
            root_seed=SMOKE_SEED,
            ledger=ledger,
            rep_steps=350,
            tilt_steps=50,
            y_steps=200,
            n_few=args.n_few,
            batch_size=args.batch_size,
            run_kind="SMOKE",
            save_checkpoints=False,
        )
        # Smoke output reports ONLY runtime cost, ownership, and lock integrity (never leaks reporting DEV outcomes)
        smoke_report = {
            "run_kind": "SMOKE",
            "smoke_seed": SMOKE_SEED,
            "git_head": rec["git_head"],
            "executed_steps_total": rec["executed_steps_total"],
            "wall_sec": rec["wall_sec"],
            "cpu_h": rec["cpu_h"],
            "lock_restored": rec["lock_restored"],
            "all_ownership_zero": all(
                rec["arms"][a]["ownership_all_zero"]
                for a in ("OPERA-G2-Full", "OPERA-G2-RandomOp-Matched", "Passive-JEPA-G2")
            ),
        }
        print(json.dumps(smoke_report, indent=2, ensure_ascii=False))
        return 0

    ROOTS_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in APPROVED_DEV_ROOTS:
        rf = ROOTS_DIR / f"root_{seed}.json"
        if rf.exists():
            records.append(json.loads(rf.read_text(encoding="utf-8")))
            continue
        rec = run_single_root_g2(
            root_seed=seed,
            ledger=ledger,
            n_few=args.n_few,
            batch_size=args.batch_size,
            run_kind="ROOT",
            save_checkpoints=True,
            output_json_path=rf,
        )
        records.append(rec)

    verdict_block = evaluate_g_mixdog_02_verdicts(records)
    ledger_summary = ledger.inspect_summary(PATH_ID)
    summary = {
        "path_id": PATH_ID,
        "git_head": _git_head_sha(),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "n_roots": len(records),
        "roots": [r["root_seed"] for r in records],
        "ledger_total_charged_steps": ledger_summary.total_charged_steps,
        "ledger_total_charged_cpu_h": ledger_summary.total_charged_cpu_h,
        "ledger_tip_sha256": ledger_summary.tip_sha256,
        "lock_final": is_authority_locked(),
        **verdict_block,
    }
    RESULTS_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
