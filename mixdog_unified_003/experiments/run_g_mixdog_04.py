from __future__ import annotations

"""Frozen Runner & Verdict Evaluator for Proposed Neural Path G-MIXDOG-04 (UFR-003).

STRICTLY LOCKED TO 0 GRADIENT STEPS PRIOR TO EXPLICIT USER APPROVAL (`PENDING_USER_APPROVAL`).
Design improvements over G-MIXDOG-03 (resolving every post-audit finding):
1. True multi-step (T=16) persistent-state POMDP world + genuine recurrent GRU baseline (weight_hh_l0 updates verified!).
2. Bidirectional Neural <-> Functional coupling:
   - RangeStabilizedSpectralLearner over neural state z_t (fixes G3-H2 overcomplete y_bg blow-up)
   - EmpiricalFunctionalSynthesizer built directly on neural state z_t for out-of-grammar nonlinear law y_nl
   - StateConditionedAdapter taking (z_t, base_pred, a_t) + matched comparison vs selective fine-tuning & LinearSubspaceBaselineG4
3. Hardened GradientAuthorityLedgerV3:
   - COMMIT anchors root_json_sha256 & checkpoint_sha256 directly inside the cryptographic hash chain!
   - LF-canonical JSON serialization everywhere.
   - Automatic archival of exact APPROVED registration snapshot before execution.
4. Strict separation of `audit_gates` (execution/ledger/ownership/recurrence) from `scientific_verdicts`
   (G4-H1..G4-H5) — ZERO hardcoded-True scientific hypotheses!
"""

import argparse
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mixdog_unified_003.core.functional_learner_synthesis import EmpiricalFunctionalSynthesizer
from mixdog_unified_003.core.gradient_ledger_v3 import (
    ActiveLease,
    GradientAuthorityLedgerV3,
    GradientAuthorizationError,
    LedgerSummary,
    atomic_write_lf_json,
    sha256_bytes,
)
from mixdog_unified_003.core.neural_rkc_g4 import (
    OWNER_STATE_ADAPTER,
    OWNER_STATE_GROUNDED,
    NeuralRKCG4,
)
from mixdog_unified_003.core.state_representation import (
    RangeStabilizedSpectralLearner,
    UniformIsotropicRidgeLearner,
)
from mixdog_unified_003.eval.neural_baselines_g4 import (
    LinearSubspaceBaselineG4,
    TunedMultiStepGRUBaselineG4,
)
from mixdog_unified_003.eval.neural_worlds_g4 import generate_neural_g4_world

PKG_ROOT = REPO_ROOT / "mixdog_unified_003"
PATH_ID = "G-MIXDOG-04"
REG_PATH = PKG_ROOT / "records" / "GRADIENT_REGISTRATION.json"
LEDGER_PATH = PKG_ROOT / "records" / "G_MIXDOG_04_AUTHORITY_LEDGER.jsonl"
ROOTS_DIR = PKG_ROOT / "records" / "g04_roots"
CKPT_DIR = PKG_ROOT / "records" / "g04_checkpoints"
SNAPSHOT_DIR = PKG_ROOT / "records" / "approval_snapshots"

DEV_SEEDS = tuple(range(999501, 999525))
SMOKE_SEED = 999525
ARMS = ("NOUS_RKC_G4", "NOUS_RKC_G4_FINETUNE", "PASSIVE_SSM_G4", "TUNED_MULTISTEP_GRU")
STEPS_PHASE1_DEV = 360
STEPS_PHASE2_DEV = 180
STEPS_PER_MODEL_DEV = STEPS_PHASE1_DEV + STEPS_PHASE2_DEV  # 540 <= 600 cap
STEPS_PER_ROOT_DEV = 4 * STEPS_PER_MODEL_DEV  # 2,160
STEPS_SMOKE_MODEL = 120
STEPS_SMOKE_TOTAL = 4 * STEPS_SMOKE_MODEL  # 480
RESERVED_CPU_H_SMOKE = 0.04
RESERVED_CPU_H_ROOT = 0.045  # 0.04 + 24*0.045 + 0.045 = 1.165 <= 1.20 CPU-h cap
BURN_IN = 3


def _atomic_save_checkpoint(path: Path, payload: Dict[str, object]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return sha256_bytes(path.read_bytes())


def _bootstrap_ci(vals: List[float], seed: int = 20261204) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, arr.size, size=(2000, arr.size))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(np.median(arr)),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "n": int(arr.size),
    }


def _rel(a: float, b: float) -> float:
    return float((a - b) / max(abs(b), 1e-12))


def _flat_after_burn(arr: np.ndarray, burn_in: int = BURN_IN) -> np.ndarray:
    sub = arr[:, burn_in:]
    return sub.reshape(-1, sub.shape[-1]) if sub.ndim == 3 else sub.reshape(-1)


def _evaluate_phase1_neural_functional(
    model_or_gru,
    world: Dict[str, object],
    era1_innov_resid: np.ndarray,
    is_gru: bool = False,
) -> Dict[str, float]:
    """Zero-grad evaluation of neural persistent state + RangeStabilizedSpectralLearner + EFU coupling."""
    with torch.no_grad():
        e2tr, e2te = world["era2_tr"], world["era2_te"]
        if is_gru:
            z_tr = model_or_gru(
                torch.from_numpy(e2tr["O"]), torch.from_numpy(e2tr["A_prev"]), torch.from_numpy(e2tr["A_cur"])
            )["z"].numpy()
            z_te = model_or_gru(
                torch.from_numpy(e2te["O"]), torch.from_numpy(e2te["A_prev"]), torch.from_numpy(e2te["A_cur"])
            )["z"].numpy()
        else:
            z_tr = model_or_gru.encode_sequence(torch.from_numpy(e2tr["O"]), torch.from_numpy(e2tr["A_prev"])).numpy()
            z_te = model_or_gru.encode_sequence(torch.from_numpy(e2te["O"]), torch.from_numpy(e2te["A_prev"])).numpy()

    Z_tr = _flat_after_burn(z_tr)
    Z_te = _flat_after_burn(z_te)
    H_tr = _flat_after_burn(e2tr["H"]).astype(np.float64)
    H_te = _flat_after_burn(e2te["H"]).astype(np.float64)
    y2_tr = _flat_after_burn(world["targets_era2_tr"]["y2"]).astype(np.float64)
    y2_te = _flat_after_burn(world["targets_era2_te"]["y2"]).astype(np.float64)
    ybg_tr = _flat_after_burn(world["targets_era2_tr"]["y_bg"]).astype(np.float64)
    ybg_te = _flat_after_burn(world["targets_era2_te"]["y_bg"]).astype(np.float64)
    ynl_tr = _flat_after_burn(world["targets_era2_tr"]["y_nl"]).astype(np.float64)
    ynl_te = _flat_after_burn(world["targets_era2_te"]["y_nl"]).astype(np.float64)

    # 1. Hidden state linear R^2 (dims 8:12 are aliased in raw O_t!)
    zm = Z_tr.mean(axis=0)
    Zc_tr, Zc_te = Z_tr - zm, Z_te - zm
    hm = H_tr.mean(axis=0)
    W_h = np.linalg.solve(Zc_tr.T @ Zc_tr + 1e-2 * np.eye(Zc_tr.shape[1]), Zc_tr.T @ (H_tr - hm))
    H_hat = Zc_te @ W_h + hm
    ss_res = np.sum((H_te - H_hat) ** 2, axis=0)
    ss_tot = np.maximum(np.sum((H_te - H_te.mean(axis=0)) ** 2, axis=0), 1e-12)
    r2_all = 1.0 - ss_res / ss_tot
    hidden_r2 = float(np.mean(r2_all[8:12]))

    # 2. Few-shot (n_few=32) RangeStabilizedSpectralLearner vs UniformIsotropicRidge on y2 & y_bg
    n_few = 32
    spec = RangeStabilizedSpectralLearner(rel_rank_tol=1e-2).fit_spectrum(Z_tr, era1_innov_resid)
    spec.fit_target(Z_tr[:n_few], y2_tr[:n_few])
    y2_spec = float(np.mean((y2_te - spec.predict(Z_te)) ** 2))
    spec.fit_target(Z_tr[:n_few], ybg_tr[:n_few])
    ybg_spec = float(np.mean((ybg_te - spec.predict(Z_te)) ** 2))

    unif_y2 = UniformIsotropicRidgeLearner().fit(Z_tr[:n_few], y2_tr[:n_few])
    y2_unif = float(np.mean((y2_te - unif_y2.predict(Z_te)) ** 2))
    unif_bg = UniformIsotropicRidgeLearner().fit(Z_tr[:n_few], ybg_tr[:n_few])
    ybg_unif = float(np.mean((ybg_te - unif_bg.predict(Z_te)) ** 2))

    # 3. Neural -> EFU bidirectional synthesis on learned neural state z_t for out-of-grammar law y_nl
    n_half = Z_tr.shape[0] // 2
    _, _, vt = np.linalg.svd(Zc_tr[:n_half], full_matrices=False)
    proj8 = vt[: min(8, vt.shape[0])].T
    C_cal = Zc_tr[:n_half] @ proj8
    C_val = Zc_tr[n_half:] @ proj8
    C_te = Zc_te @ proj8
    # Subtract linear readout on z_t first
    w_nl_lin = np.linalg.solve(Zc_tr[:n_half].T @ Zc_tr[:n_half] + 1e-2 * np.eye(Zc_tr.shape[1]), Zc_tr[:n_half].T @ (ynl_tr[:n_half] - ynl_tr[:n_half].mean()))
    lin_cal = Zc_tr[:n_half] @ w_nl_lin + ynl_tr[:n_half].mean()
    lin_val = Zc_tr[n_half:] @ w_nl_lin + ynl_tr[:n_half].mean()
    lin_te = Zc_te @ w_nl_lin + ynl_tr[:n_half].mean()
    ynl_linear_mse = float(np.mean((ynl_te - lin_te) ** 2))

    c_ids = [f"z_c{j}" for j in range(C_cal.shape[1])]
    c_depths = {cid: 0 for cid in c_ids}
    efu_ln, _ = EmpiricalFunctionalSynthesizer(alpha=0.02, n_anchors=16).synthesize(
        c_ids, c_depths, C_cal, ynl_tr[:n_half] - lin_cal, C_val, ynl_tr[n_half:] - lin_val, "efu_neural_ynl"
    )
    if efu_ln is not None:
        in_cols = [c_ids.index(i) for i in efu_ln.input_ids]
        ynl_efu_mse = float(np.mean((ynl_te - (lin_te + efu_ln.predict_fn(C_te[:, in_cols]))) ** 2))
        efu_promoted = 1.0
    else:
        ynl_efu_mse = ynl_linear_mse
        efu_promoted = 0.0

    return {
        "hidden_state_r2": hidden_r2,
        "y2_mse_spectral": y2_spec,
        "y2_mse_uniform": y2_unif,
        "ybg_mse_spectral": ybg_spec,
        "ybg_mse_uniform": ybg_unif,
        "ynl_linear_mse": ynl_linear_mse,
        "ynl_efu_mse": ynl_efu_mse,
        "efu_promoted": efu_promoted,
    }


def run_dry_run_contract(seed: int = SMOKE_SEED) -> Dict[str, object]:
    """Zero-step pre-execution contract verifying lock, 3-way ownership, multi-step GRU recurrence, and checkpoint round-trip."""
    torch.set_num_threads(1)
    world = generate_neural_g4_world(seed, seq_len=16)
    e2 = world["era2_tr"]
    o_seq = torch.from_numpy(e2["O"][:4])
    ap_seq = torch.from_numpy(e2["A_prev"][:4])
    ac_seq = torch.from_numpy(e2["A_cur"][:4])
    on_seq = torch.from_numpy(e2["O_next"][:4])
    y_dum = torch.zeros((4, 16, 1), dtype=torch.float32)

    model = NeuralRKCG4(obs_dim=8, action_dim=4, state_dim=20, hidden_dim=48, seed=seed)
    own_audit = model.zero_step_ownership_and_recurrence_audit(o_seq, ap_seq, ac_seq, on_seq, y_dum)

    gru = TunedMultiStepGRUBaselineG4(obs_dim=8, action_dim=4, hidden_dim=48, seed=seed + 7)
    gru_audit = gru.zero_step_recurrence_audit(o_seq, ap_seq, ac_seq, on_seq)

    # Verify non-neural LinearSubspaceBaselineG4 & memoryless raw O_t
    lin_base = LinearSubspaceBaselineG4(lag=4).fit(world["era1_tr"]["O"], world["era1_tr"]["A_cur"], world["era1_tr"]["O_next"])
    e2_pred_lin = lin_base.predict(e2["O"], e2["A_cur"])
    innov_resid = _flat_after_burn(e2["O_next"] - e2_pred_lin)
    p1_zero = _evaluate_phase1_neural_functional(model, world, innov_resid, is_gru=False)

    # Verify lock enforcement (0 steps!)
    ledger = GradientAuthorityLedgerV3(LEDGER_PATH, REG_PATH)
    auth = ledger.load_path_authorization(PATH_ID)
    lock_blocked = False
    try:
        ledger.reserve_lease(PATH_ID, reserved_steps=10, reserved_cpu_h=0.01, run_kind="SMOKE", root_seed=seed)
    except GradientAuthorizationError:
        lock_blocked = True

    # Verify checkpoint round-trip in memory/temp without touching records
    import io
    buf = io.BytesIO()
    torch.save({"model": model.state_dict(), "gru": gru.state_dict()}, buf)
    ckpt_bytes = buf.tell()
    buf.seek(0)
    reloaded = torch.load(buf, map_location="cpu", weights_only=False)
    m2 = NeuralRKCG4(obs_dim=8, action_dim=4, state_dim=20, hidden_dim=48, seed=seed + 999)
    m2.load_state_dict(reloaded["model"])
    with torch.no_grad():
        diff_ckpt = float((model.encode_sequence(o_seq, ap_seq) - m2.encode_sequence(o_seq, ap_seq)).abs().max().item())

    return {
        "path_id": PATH_ID,
        "approval_state": auth.approval_state,
        "lock_blocked": lock_blocked,
        "executed_gradient_steps": int(model.model_gradient_steps + gru.model_gradient_steps),
        "arms": list(ARMS),
        "ownership_and_recurrence_audit": own_audit,
        "gru_recurrence_audit": gru_audit,
        "zero_step_neural_functional_eval": p1_zero,
        "checkpoint_roundtrip": {"ok": bool(diff_ckpt == 0.0 and ckpt_bytes > 1000), "bytes": ckpt_bytes, "max_diff": diff_ckpt},
        "scientific_hypothesis_keys": [
            "G4-H1_multistep_hidden_state_recovery_beats_memoryless_raw",
            "G4-H2_range_stabilized_neural_spectral_transport_without_ybg_regression",
            "G4-H3_neural_to_efu_bidirectional_nonlinear_gain",
            "G4-H4_state_conditioned_adapter_vs_finetune_era3_comparison",
            "G4-H5_matched_multistep_gru_and_linear_subspace_comparison",
        ],
    }


def evaluate_g4_verdicts(
    roots: List[Dict[str, object]],
    ledger_summary: Optional[LedgerSummary] = None,
    committed_roots: Optional[Dict[int, Dict[str, object]]] = None,
    expected_steps_per_root: int = STEPS_PER_ROOT_DEV,
    max_cpu_hours: float = 1.20,
) -> Dict[str, object]:
    """Frozen evaluator STRICTLY separating Execution/Governance Audit Gates from Scientific Verdicts.

    ZERO hardcoded-True scientific hypotheses!
    """
    # --- 1. Execution & Governance Audit Gates (separate from science!) ---
    own_ok = all(bool(r["ownership_audit"]["ok"]) for r in roots)
    rec_ok = all(
        float(r["recurrence_weight_delta"]["nous_rnn_hh_delta"]) > 0.0
        and float(r["recurrence_weight_delta"]["gru_weight_hh_delta"]) > 0.0
        for r in roots
    )
    ledger_ok = False
    roots_anchored_ok = False
    if ledger_summary is not None and committed_roots is not None:
        ledger_ok = (
            len(ledger_summary.open_lease_ids) == 0
            and ledger_summary.aborted_or_crashed_steps == 0
            and ledger_summary.aborted_or_crashed_cpu_h == 0.0
            and ledger_summary.record_count > 0
            and ledger_summary.total_combined_cpu_h <= max_cpu_hours + 1e-9
        )
        roots_anchored_ok = all(
            int(r["root_seed"]) in committed_roots
            and int(committed_roots[int(r["root_seed"])]["actual_steps"]) == int(expected_steps_per_root)
            and committed_roots[int(r["root_seed"])]["artifact_hashes"].get("checkpoint_sha256") == r.get("checkpoint_sha256")
            for r in roots
        )

    audit_gates = {
        "ownership_3way_all_roots": bool(own_ok),
        "multistep_recurrence_weights_updated": bool(rec_ok),
        "ledger_clean_and_within_combined_cpu_cap": bool(ledger_ok),
        "all_roots_committed_with_anchored_artifact_hashes": bool(roots_anchored_ok),
        "overall_execution_integrity": "PASS" if (own_ok and rec_ok and ledger_ok and roots_anchored_ok) else "FAIL",
    }

    # --- 2. Scientific Hypotheses G4-H1..G4-H5 ---
    h1_r2 = _bootstrap_ci([float(r["NOUS_RKC_G4"]["hidden_state_r2"]) for r in roots], seed=4001)
    h1_diff_raw = _bootstrap_ci(
        [float(r["NOUS_RKC_G4"]["hidden_state_r2"]) - float(r["MEMORYLESS_RAW"]["hidden_state_r2"]) for r in roots],
        seed=4002,
    )
    h2_y2_vs_unif = _bootstrap_ci(
        [_rel(r["NOUS_RKC_G4"]["y2_mse_spectral"], r["PASSIVE_SSM_G4"]["y2_mse_uniform"]) for r in roots], seed=4003
    )
    h2_y2_vs_untr = _bootstrap_ci(
        [_rel(r["NOUS_RKC_G4"]["y2_mse_spectral"], r["UNTRAINED_RKC_G4"]["y2_mse_spectral"]) for r in roots], seed=4004
    )
    h2_ybg_vs_unif = _bootstrap_ci(
        [_rel(r["NOUS_RKC_G4"]["ybg_mse_spectral"], r["PASSIVE_SSM_G4"]["ybg_mse_uniform"]) for r in roots], seed=4005
    )
    h3_ynl_efu_vs_lin = _bootstrap_ci(
        [_rel(r["NOUS_RKC_G4"]["ynl_efu_mse"], r["NOUS_RKC_G4"]["ynl_linear_mse"]) for r in roots], seed=4006
    )
    h4_era3_vs_base = _bootstrap_ci(
        [_rel(r["NOUS_RKC_G4"]["era3_mse"], r["NOUS_RKC_G4"]["era3_mse_base_only"]) for r in roots], seed=4007
    )
    h4_era3_vs_ft = _bootstrap_ci(
        [_rel(r["NOUS_RKC_G4"]["era3_mse"], r["NOUS_RKC_G4_FINETUNE"]["era3_mse"]) for r in roots], seed=4008
    )
    h5_era3_vs_gru = _bootstrap_ci(
        [_rel(r["NOUS_RKC_G4"]["era3_mse"], r["TUNED_MULTISTEP_GRU"]["era3_mse"]) for r in roots], seed=4009
    )
    h5_era3_vs_lin = _bootstrap_ci(
        [_rel(r["NOUS_RKC_G4"]["era3_mse"], r["LINEAR_SUBSPACE_BASE"]["era3_mse"]) for r in roots], seed=4010
    )

    scientific_verdicts = {
        "G4-H1_multistep_hidden_state_recovery_beats_memoryless_raw": (
            "SUPPORTED" if (h1_r2["mean"] >= 0.70 and h1_diff_raw["ci_lo"] > 0.20) else "NOT_SUPPORTED"
        ),
        "G4-H2_range_stabilized_neural_spectral_transport_without_ybg_regression": (
            "SUPPORTED"
            if (h2_y2_vs_unif["ci_hi"] < -0.10 and h2_y2_vs_untr["ci_hi"] < -0.10 and h2_ybg_vs_unif["ci_hi"] <= 0.03)
            else "NOT_SUPPORTED"
        ),
        "G4-H3_neural_to_efu_bidirectional_nonlinear_gain": (
            "SUPPORTED" if (h3_ynl_efu_vs_lin["ci_hi"] < -0.15) else "NOT_SUPPORTED"
        ),
        "G4-H4_state_conditioned_adapter_vs_finetune_era3_comparison": (
            "SUPPORTED" if (h4_era3_vs_base["ci_hi"] < -0.15 and h4_era3_vs_ft["ci_hi"] <= 0.05) else "NOT_SUPPORTED"
        ),
        "G4-H5_matched_multistep_gru_and_linear_subspace_comparison": "DESCRIPTIVE_REPORTED",
    }

    return {
        "audit_gates": audit_gates,
        "scientific_metrics": {
            "h1_hidden_state_r2": h1_r2,
            "h1_hidden_r2_gain_vs_memoryless_raw": h1_diff_raw,
            "h2_y2_rel_vs_passive_unif": h2_y2_vs_unif,
            "h2_y2_rel_vs_untrained_spec": h2_y2_vs_untr,
            "h2_ybg_rel_vs_passive_unif": h2_ybg_vs_unif,
            "h3_ynl_efu_rel_vs_neural_linear": h3_ynl_efu_vs_lin,
            "h4_era3_rel_vs_own_base": h4_era3_vs_base,
            "h4_era3_rel_vs_finetune": h4_era3_vs_ft,
            "h5_era3_rel_vs_multistep_gru": h5_era3_vs_gru,
            "h5_era3_rel_vs_linear_subspace": h5_era3_vs_lin,
        },
        "scientific_verdicts": scientific_verdicts,
    }


def _train_root(
    ledger: GradientAuthorityLedgerV3,
    seed: int,
    run_kind: str,
    p1_steps: int,
    p2_steps: int,
    reserved_cpu_h: float,
    ckpt_path: Path,
    json_path: Path,
) -> Dict[str, object]:
    """Execute one lease-protected root (only reachable after explicit user approval!)."""
    torch.set_num_threads(1)
    t_pre_w0, t_pre_c0 = time.perf_counter(), time.process_time()
    world = generate_neural_g4_world(seed, seq_len=16)
    lin_base = LinearSubspaceBaselineG4(lag=4).fit(world["era1_tr"]["O"], world["era1_tr"]["A_cur"], world["era1_tr"]["O_next"])
    e2_lin_pred = lin_base.predict(world["era2_tr"]["O"], world["era2_tr"]["A_cur"])
    innov_seq = (world["era2_tr"]["O_next"] - e2_lin_pred).astype(np.float32)
    innov_flat = _flat_after_burn(innov_seq).astype(np.float64)
    # Era-3 linear subspace baseline (fitted on Era-3 train)
    lin_e3 = LinearSubspaceBaselineG4(lag=4).fit(world["era3_tr"]["O"], world["era3_tr"]["A_cur"], world["era3_tr"]["O_next"])
    lin_e3_mse = float(
        np.mean((world["era3_te"]["O_next"][:, BURN_IN:, :] - lin_e3.predict(world["era3_te"]["O"], world["era3_te"]["A_cur"])[:, BURN_IN:, :]) ** 2)
    )
    ledger.record_external_precompute(
        PATH_ID,
        stage=f"world_and_subspace_precompute_root_{seed}",
        cpu_h=max(0.0, (time.process_time() - t_pre_c0) / 3600.0),
        wall_sec=max(0.0, time.perf_counter() - t_pre_w0),
        details={"root_seed": int(seed), "run_kind": run_kind},
    )

    reserved_steps = 4 * (p1_steps + p2_steps)
    with ledger.execution_lease(
        PATH_ID, reserved_steps=reserved_steps, reserved_cpu_h=reserved_cpu_h, run_kind=run_kind, root_seed=seed
    ) as lease:
        e2tr, e3tr, e3te = world["era2_tr"], world["era3_tr"], world["era3_te"]
        o2, ap2, ac2, on2 = (torch.from_numpy(e2tr[k]) for k in ("O", "A_prev", "A_cur", "O_next"))
        inn2 = torch.from_numpy(innov_seq)
        o3, ap3, ac3, on3 = (torch.from_numpy(e3tr[k]) for k in ("O", "A_prev", "A_cur", "O_next"))
        o3t, ap3t, ac3t, on3t = (torch.from_numpy(e3te[k]) for k in ("O", "A_prev", "A_cur", "O_next"))

        untrained = NeuralRKCG4(obs_dim=8, action_dim=4, state_dim=20, hidden_dim=48, seed=seed)
        nous = NeuralRKCG4(obs_dim=8, action_dim=4, state_dim=20, hidden_dim=48, seed=seed)
        nous_ft = NeuralRKCG4(obs_dim=8, action_dim=4, state_dim=20, hidden_dim=48, seed=seed)
        passive = NeuralRKCG4(obs_dim=8, action_dim=4, state_dim=20, hidden_dim=48, seed=seed + 100)
        gru = TunedMultiStepGRUBaselineG4(obs_dim=8, action_dim=4, hidden_dim=48, seed=seed + 200)

        init_nous_hh = nous.rnn.weight_hh_l0.detach().clone()
        init_gru_hh = gru.gru.weight_hh_l0.detach().clone()

        own_audit = nous.zero_step_ownership_and_recurrence_audit(o2[:4], ap2[:4], ac2[:4], on2[:4], torch.zeros((4, 16, 1)))

        opt_n_enc = torch.optim.Adam(nous.state_grounded_parameters(), lr=3e-3, weight_decay=1e-4)
        opt_n_ad = torch.optim.Adam(nous.state_adapter_parameters(), lr=3e-3, weight_decay=1e-3)
        opt_ft_enc = torch.optim.Adam(nous_ft.state_grounded_parameters(), lr=3e-3, weight_decay=1e-4)
        opt_p_enc = torch.optim.Adam(passive.state_grounded_parameters(), lr=3e-3, weight_decay=1e-4)
        opt_g = torch.optim.Adam(gru.parameters(), lr=3e-3, weight_decay=1e-4)

        rng_b = np.random.default_rng(seed + 777)
        B2, B3 = o2.shape[0], o3.shape[0]
        bs = 16

        # Phase 1: Matched Era-2 multi-step training across all 4 arms
        for _ in range(p1_steps):
            idx = rng_b.integers(0, B2, size=bs)
            nous.train_step(lease, PATH_ID, "NOUS_RKC_G4", OWNER_STATE_GROUNDED, opt_n_enc, o2[idx], ap2[idx], ac2[idx], on2[idx], innov_target=inn2[idx])
            nous_ft.train_step(lease, PATH_ID, "NOUS_RKC_G4_FINETUNE", OWNER_STATE_GROUNDED, opt_ft_enc, o2[idx], ap2[idx], ac2[idx], on2[idx], innov_target=inn2[idx])
            passive.train_step(lease, PATH_ID, "PASSIVE_SSM_G4", OWNER_STATE_GROUNDED, opt_p_enc, o2[idx], ap2[idx], ac2[idx], on2[idx], innov_target=None)
            gru.train_step(lease, PATH_ID, "TUNED_MULTISTEP_GRU", opt_g, o2[idx], ap2[idx], ac2[idx], on2[idx])

        p1_states = {
            "NOUS_RKC_G4": {k: v.detach().cpu().clone() for k, v in nous.state_dict().items()},
            "NOUS_RKC_G4_FINETUNE": {k: v.detach().cpu().clone() for k, v in nous_ft.state_dict().items()},
            "PASSIVE_SSM_G4": {k: v.detach().cpu().clone() for k, v in passive.state_dict().items()},
            "TUNED_MULTISTEP_GRU": {k: v.detach().cpu().clone() for k, v in gru.state_dict().items()},
        }
        # Phase-1 zero-grad evaluations (before Era-3 drift!)
        res_nous = _evaluate_phase1_neural_functional(nous, world, innov_flat, is_gru=False)
        res_ft = _evaluate_phase1_neural_functional(nous_ft, world, innov_flat, is_gru=False)
        res_pas = _evaluate_phase1_neural_functional(passive, world, innov_flat, is_gru=False)
        res_untr = _evaluate_phase1_neural_functional(untrained, world, innov_flat, is_gru=False)
        res_gru = _evaluate_phase1_neural_functional(gru, world, innov_flat, is_gru=True)

        # Memoryless raw O_t hidden-state R^2 control
        O_tr_f = _flat_after_burn(e2tr["O"]).astype(np.float64)
        O_te_f = _flat_after_burn(world["era2_te"]["O"]).astype(np.float64)
        H_tr_f = _flat_after_burn(e2tr["H"]).astype(np.float64)
        H_te_f = _flat_after_burn(world["era2_te"]["H"]).astype(np.float64)
        om, hm = O_tr_f.mean(axis=0), H_tr_f.mean(axis=0)
        W_raw = np.linalg.solve((O_tr_f - om).T @ (O_tr_f - om) + 1e-2 * np.eye(O_tr_f.shape[1]), (O_tr_f - om).T @ (H_tr_f - hm))
        H_raw_hat = (O_te_f - om) @ W_raw + hm
        r2_raw = 1.0 - np.sum((H_te_f - H_raw_hat) ** 2, axis=0) / np.maximum(np.sum((H_te_f - H_te_f.mean(axis=0)) ** 2, axis=0), 1e-12)

        # Phase 2: Matched Era-3 adaptation across all 4 arms
        for _ in range(p2_steps):
            idx = rng_b.integers(0, B3, size=bs)
            nous.train_step(lease, PATH_ID, "NOUS_RKC_G4", OWNER_STATE_ADAPTER, opt_n_ad, o3[idx], ap3[idx], ac3[idx], on3[idx])
            nous_ft.train_step(lease, PATH_ID, "NOUS_RKC_G4_FINETUNE", OWNER_STATE_GROUNDED, opt_ft_enc, o3[idx], ap3[idx], ac3[idx], on3[idx])
            passive.train_step(lease, PATH_ID, "PASSIVE_SSM_G4", OWNER_STATE_GROUNDED, opt_p_enc, o3[idx], ap3[idx], ac3[idx], on3[idx])
            gru.train_step(lease, PATH_ID, "TUNED_MULTISTEP_GRU", opt_g, o3[idx], ap3[idx], ac3[idx], on3[idx])

        with torch.no_grad():
            o_n = nous(o3t, ap3t, ac3t, use_adapter=True)
            res_nous["era3_mse"] = float(torch.mean((o_n["live_pred"][:, BURN_IN:, :] - on3t[:, BURN_IN:, :]) ** 2).item())
            res_nous["era3_mse_base_only"] = float(torch.mean((o_n["base_pred"][:, BURN_IN:, :] - on3t[:, BURN_IN:, :]) ** 2).item())
            res_ft["era3_mse"] = float(torch.mean((nous_ft(o3t, ap3t, ac3t, use_adapter=False)["base_pred"][:, BURN_IN:, :] - on3t[:, BURN_IN:, :]) ** 2).item())
            res_pas["era3_mse"] = float(torch.mean((passive(o3t, ap3t, ac3t, use_adapter=False)["base_pred"][:, BURN_IN:, :] - on3t[:, BURN_IN:, :]) ** 2).item())
            res_gru["era3_mse"] = float(torch.mean((gru(o3t, ap3t, ac3t)["pred_next"][:, BURN_IN:, :] - on3t[:, BURN_IN:, :]) ** 2).item())

        p2_states = {
            "NOUS_RKC_G4": {k: v.detach().cpu().clone() for k, v in nous.state_dict().items()},
            "NOUS_RKC_G4_FINETUNE": {k: v.detach().cpu().clone() for k, v in nous_ft.state_dict().items()},
            "PASSIVE_SSM_G4": {k: v.detach().cpu().clone() for k, v in passive.state_dict().items()},
            "TUNED_MULTISTEP_GRU": {k: v.detach().cpu().clone() for k, v in gru.state_dict().items()},
        }
        ckpt_sha = _atomic_save_checkpoint(
            ckpt_path,
            {
                "root_seed": int(seed),
                "run_kind": run_kind,
                "model_configs": {
                    "NeuralRKCG4": {"obs_dim": 8, "action_dim": 4, "state_dim": 20, "hidden_dim": 48, "seed": int(seed)},
                    "TunedMultiStepGRUBaselineG4": {"obs_dim": 8, "action_dim": 4, "hidden_dim": 48, "seed": int(seed + 200)},
                },
                "phase1_state_dicts": p1_states,
                "phase2_state_dicts": p2_states,
            },
        )
        root_res = {
            "root_seed": int(seed),
            "NOUS_RKC_G4": res_nous,
            "NOUS_RKC_G4_FINETUNE": res_ft,
            "PASSIVE_SSM_G4": res_pas,
            "UNTRAINED_RKC_G4": res_untr,
            "TUNED_MULTISTEP_GRU": res_gru,
            "MEMORYLESS_RAW": {"hidden_state_r2": float(np.mean(r2_raw[8:12]))},
            "LINEAR_SUBSPACE_BASE": {"era3_mse": lin_e3_mse},
            "ownership_audit": own_audit,
            "recurrence_weight_delta": {
                "nous_rnn_hh_delta": float((nous.rnn.weight_hh_l0.detach() - init_nous_hh).abs().max().item()),
                "gru_weight_hh_delta": float((gru.gru.weight_hh_l0.detach() - init_gru_hh).abs().max().item()),
            },
            "checkpoint_path": ckpt_path.relative_to(PKG_ROOT).as_posix(),
            "checkpoint_sha256": ckpt_sha,
        }
        json_sha = atomic_write_lf_json(json_path, root_res)
        # Anchor BOTH artifact hashes inside the cryptographic COMMIT record!
        lease.attach_artifact_hashes({"root_json_sha256": json_sha, "checkpoint_sha256": ckpt_sha})
        return root_res


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen G-MIXDOG-04 runner (strictly locked prior to user approval).")
    parser.add_argument("--mode", choices=("check-lock", "dry-run-contract", "smoke", "dev24"), default="check-lock")
    args = parser.parse_args()

    ledger = GradientAuthorityLedgerV3(LEDGER_PATH, REG_PATH)
    auth = ledger.load_path_authorization(PATH_ID)

    if args.mode == "check-lock":
        print(f"PATH_ID={PATH_ID} approval_state={auth.approval_state} max_steps={auth.max_total_steps}")
        if auth.approval_state != "APPROVED":
            print("LOCK_VERIFIED: Gradient execution is strictly blocked (0 steps).")
            return
        print("UNLOCKED: approval_state == APPROVED.")
        return

    if args.mode == "dry-run-contract":
        res = run_dry_run_contract(SMOKE_SEED)
        assert res["executed_gradient_steps"] == 0
        assert res["ownership_and_recurrence_audit"]["ok"] is True
        assert res["gru_recurrence_audit"]["ok"] is True
        assert res["checkpoint_roundtrip"]["ok"] is True
        print(
            f"G04_DRY_RUN_CONTRACT_OK approval_state={res['approval_state']} lock_blocked={res['lock_blocked']} "
            f"rnn_hh_grad={res['ownership_and_recurrence_audit']['rnn_weight_hh_grad_max']:.4f} "
            f"gru_hh_grad={res['gru_recurrence_audit']['gru_weight_hh_grad_max']:.4f} "
            f"ckpt_bytes={res['checkpoint_roundtrip']['bytes']}"
        )
        return

    # Both smoke & dev24 require explicit APPROVED state + snapshot archival
    if auth.approval_state != "APPROVED":
        raise GradientAuthorizationError(f"Execution denied: approval_state={auth.approval_state!r} != 'APPROVED'")
    ledger.archive_approval_snapshot(PATH_ID, SNAPSHOT_DIR)

    if args.mode == "smoke":
        _train_root(
            ledger, SMOKE_SEED, "SMOKE", STEPS_SMOKE_MODEL // 2, STEPS_SMOKE_MODEL // 2,
            RESERVED_CPU_H_SMOKE, CKPT_DIR / f"smoke_{SMOKE_SEED}.pt",
            PKG_ROOT / "records" / "G_MIXDOG_04_SMOKE_RESULT.json",
        )
        print("G04_SMOKE_COMPLETE")
        return

    if args.mode == "dev24":
        committed = ledger.committed_roots(PATH_ID)
        roots: List[Dict[str, object]] = []
        for seed in DEV_SEEDS:
            jp = ROOTS_DIR / f"root_{seed}.json"
            cp = CKPT_DIR / f"root_{seed}.pt"
            if seed in committed:
                if not jp.exists() or not cp.exists():
                    raise GradientAuthorizationError(f"Committed root {seed} missing JSON/checkpoint")
                import json
                r = json.loads(jp.read_text(encoding="utf-8"))
                roots.append(r)
            else:
                if jp.exists() or cp.exists():
                    raise GradientAuthorizationError(f"Uncommitted orphan artifact detected for root {seed}")
                roots.append(
                    _train_root(ledger, seed, "ROOT", STEPS_PHASE1_DEV, STEPS_PHASE2_DEV, RESERVED_CPU_H_ROOT, cp, jp)
                )
        summary = ledger.inspect_summary(PATH_ID)
        committed_final = ledger.committed_roots(PATH_ID)
        eval_res = evaluate_g4_verdicts(roots, summary, committed_final, STEPS_PER_ROOT_DEV, auth.max_cpu_hours)
        atomic_write_lf_json(
            PKG_ROOT / "records" / "G_MIXDOG_04_RESULTS.json",
            {
                "path_id": PATH_ID,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "summary": eval_res,
                "roots": roots,
            },
        )
        print("G04_DEV24_COMPLETE")


if __name__ == "__main__":
    main()
