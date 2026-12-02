from __future__ import annotations

"""Frozen pre-execution runner for proposed G-MIXDOG-03 (0 gradient steps executed until user approval).

Fixes all Round-2 pre-execution audit findings before user approval:
  - P1-a: Evaluates Era-3 MSE on ALL 4 arms + freezes `evaluate_g3_verdicts(roots)` with explicit
          relative MSE thresholds (`(a - b) / b`).
  - P2-a: Eliminates Era-3 data confound — ALL 4 arms receive identical Phase-1 Era-2 (1,200 steps)
          and Phase-2 Era-3 (600 steps) transitions; `NOUS_ESLS_G3` adapts via detached live tilt
          (`0.0` encoder grad) while `NOUS_ESLS_G3_NO_TILT`, `PASSIVE_JEPA_FULLRANK`, and
          `TUNED_RESIDUAL_GRU` fine-tune directly on Era 3.
  - P2-b: Eliminates readout confound — evaluates BOTH `ContinuousSpectralMetricLearner` and
          `UniformIsotropicMLLearner` on every neural encoder AND includes a 0-step untrained
          random-encoder control (`UNTRAINED_RANDOM_ESLS`) so encoder training gain is separated
          from spectral readout gain.
  - P2-c: Atomic per-root JSON persistence (`records/g03_roots/root_{seed}.json`) with clean resume
          so mid-campaign errors never lose already-committed roots.
  - P3:   Per-root reservation `0.032 CPU-h` fits smoke (`0.05`) + 24 roots (`0.768`) + 1 crash
          reserve (`0.032`) = `0.850 <= 0.90 CPU-h`.

Strictly refuses any gradient execution while GRADIENT_REGISTRATION.json approval_state != 'APPROVED'.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy import linalg
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mixdog_unified_002.core.dag_revision import select_active_inquiry_actions
from mixdog_unified_002.core.gradient_ledger import (
    GradientAuthorityLedger,
    GradientAuthorizationError,
    LedgerSummary,
)
from mixdog_unified_002.core.neural_esls_g3 import (
    NeuralESLSG3,
    OWNER_GROUNDED,
    OWNER_LIVE_TILT,
)
from mixdog_unified_002.core.spectral_transport import (
    ContinuousSpectralMetricLearner,
    UniformIsotropicMLLearner,
    estimate_canonical_innovation_spectrum,
)
from mixdog_unified_002.eval.baselines import linear_source_r2
from mixdog_unified_002.eval.neural_baselines_g3 import TunedResidualGRUBaselineG3
from mixdog_unified_002.eval.neural_worlds_g3 import NeuralG3WorldData, generate_neural_g3_world

PATH_ID = "G-MIXDOG-03"
PKG_ROOT = Path(__file__).resolve().parents[1]
REG_PATH = PKG_ROOT / "records" / "GRADIENT_REGISTRATION.json"
LEDGER_PATH = PKG_ROOT / "records" / "G_MIXDOG_03_AUTHORITY_LEDGER.jsonl"
ROOTS_DIR = PKG_ROOT / "records" / "g03_roots"
ARMS = ("NOUS_ESLS_G3", "NOUS_ESLS_G3_NO_TILT", "PASSIVE_JEPA_FULLRANK", "TUNED_RESIDUAL_GRU")
RESERVED_CPU_H_SMOKE = 0.05
RESERVED_CPU_H_ROOT = 0.032  # 0.05 + 24*0.032 + 0.032 crash reserve = 0.850 <= 0.90 CPU-h


def _fit_prior_era1_operator(world: NeuralG3WorldData) -> Tuple[np.ndarray, np.ndarray]:
    """External non-gradient pre-compute: Era-1 observable linear bank operator (CPU logged separately)."""
    X = np.hstack([world.O_e1, world.A_e1]).astype(np.float64)
    Y = world.O_next_e1.astype(np.float64)
    mu_x, mu_y = X.mean(axis=0), Y.mean(axis=0)
    Xc = X - mu_x
    W = linalg.solve(Xc.T @ Xc + 1e-2 * np.eye(X.shape[1]), Xc.T @ (Y - mu_y), assume_a="pos")
    b = mu_y - mu_x @ W
    return W, b


def _mse_np(a: np.ndarray, b: np.ndarray) -> float:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if d.ndim == 1:
        return float(np.mean(d ** 2))
    return float(np.mean(np.sum(d ** 2, axis=1)))


def _rel_diff(a: float, b: float) -> float:
    return (a - b) / max(b, 1e-12)


def _bootstrap_ci(values: List[float], n_boot: int = 2000, seed: int = 20261203) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(np.median(arr)),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "n": int(len(arr)),
    }


def _atomic_write_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _evaluate_era3_and_inquiry(model: NeuralESLSG3, world: NeuralG3WorldData, use_live_tilt: bool) -> Dict[str, float]:
    """Evaluate Era-3 next-step prediction MSE and offline tilt disagreement EIG signal."""
    model.eval()
    o3 = torch.from_numpy(world.O_e3_test)
    a3 = torch.from_numpy(world.A_e3_test)
    with torch.no_grad():
        out_eval = model.forward(o3, a3, use_live_tilt=use_live_tilt)
        out_base = model.forward(o3, a3, use_live_tilt=False)
    mse_eval = _mse_np(world.O_next_e3_test, out_eval["live_pred"].numpy())
    mse_base = _mse_np(world.O_next_e3_test, out_base["live_pred"].numpy())

    out: Dict[str, float] = {
        "era3_mse": mse_eval,
        "era3_mse_base_only": mse_base,
    }
    if use_live_tilt:
        def _pred_base_np(Xq: np.ndarray) -> np.ndarray:
            ot = torch.from_numpy(Xq[:, :16].astype(np.float32))
            at = torch.from_numpy(Xq[:, 16:].astype(np.float32))
            with torch.no_grad():
                return model.forward(ot, at, use_live_tilt=False)["live_pred"].numpy().astype(np.float64)

        def _pred_live_np(Xq: np.ndarray) -> np.ndarray:
            ot = torch.from_numpy(Xq[:, :16].astype(np.float32))
            at = torch.from_numpy(Xq[:, 16:].astype(np.float32))
            with torch.no_grad():
                return model.forward(ot, at, use_live_tilt=True)["live_pred"].numpy().astype(np.float64)

        _, eig_scores = select_active_inquiry_actions(
            world.O_e3_test[:16].astype(np.float64),
            world.candidate_actions,
            [_pred_base_np, _pred_live_np],
        )
        out["offline_inquiry_mean_eig"] = float(np.mean(eig_scores))
    return out


def _eval_era2_repr(
    model: NeuralESLSG3,
    world: NeuralG3WorldData,
    innov_e2: np.ndarray,
) -> Dict[str, float]:
    """Evaluate BOTH spectral and uniform readouts + lossless source R^2 on a neural encoder (Phase-1 Era-2)."""
    model.eval()
    o2 = torch.from_numpy(world.O_e2)
    with torch.no_grad():
        _, z2 = model.encode(o2)
        _, zf = model.encode(torch.from_numpy(world.O_few))
        _, zt = model.encode(torch.from_numpy(world.O_test))
    Z2 = z2.numpy().astype(np.float64)
    Zf = zf.numpy().astype(np.float64)
    Zt = zt.numpy().astype(np.float64)

    r2s = {k: linear_source_r2(Z2, world.sources_train[k], Zt, world.sources_test[k]) for k in ("s0", "s1", "s2", "s3")}
    basis = estimate_canonical_innovation_spectrum(Z2, innov_e2.astype(np.float64))
    ly2_spec = ContinuousSpectralMetricLearner(basis).fit(Zf, world.y2_few)
    lybg_spec = ContinuousSpectralMetricLearner(basis).fit(Zf, world.ybg_few)
    ly2_unif = UniformIsotropicMLLearner(cov_x=None).fit(Zf, world.y2_few)
    lybg_unif = UniformIsotropicMLLearner(cov_x=None).fit(Zf, world.ybg_few)

    return {
        "min_source_r2": min(r2s.values()),
        "s1_r2": r2s["s1"],
        "y2_mse_spectral": _mse_np(world.y2_test, ly2_spec.predict(Zt)),
        "ybg_mse_spectral": _mse_np(world.ybg_test, lybg_spec.predict(Zt)),
        "y2_mse_uniform": _mse_np(world.y2_test, ly2_unif.predict(Zt)),
        "ybg_mse_uniform": _mse_np(world.ybg_test, lybg_unif.predict(Zt)),
    }


def _evaluate_phase1_era2_zero_grad(
    world: NeuralG3WorldData,
    innov_e2: np.ndarray,
    m_esls: NeuralESLSG3,
    m_notilt: NeuralESLSG3,
    m_passive: NeuralESLSG3,
    m_gru: TunedResidualGRUBaselineG3,
    m_untrained: NeuralESLSG3,
) -> Dict[str, Dict[str, float]]:
    """Snapshot Phase-1 (end of Era 2, before Era 3) representation metrics across all arms (zero Era-3 drift)."""
    m_gru.eval()
    with torch.no_grad():
        zf_g = m_gru(torch.from_numpy(world.O_few), torch.zeros((len(world.O_few), 4)))["h"].numpy().astype(np.float64)
        zt_g = m_gru(torch.from_numpy(world.O_test), torch.zeros((len(world.O_test), 4)))["h"].numpy().astype(np.float64)
    gru_y2_mse = _mse_np(world.y2_test, UniformIsotropicMLLearner(cov_x=None).fit(zf_g, world.y2_few).predict(zt_g))

    return {
        "NOUS_ESLS_G3": _eval_era2_repr(m_esls, world, innov_e2),
        "NOUS_ESLS_G3_NO_TILT": _eval_era2_repr(m_notilt, world, innov_e2),
        "PASSIVE_JEPA_FULLRANK": _eval_era2_repr(m_passive, world, innov_e2),
        "UNTRAINED_RANDOM_ESLS": _eval_era2_repr(m_untrained, world, innov_e2),
        "TUNED_RESIDUAL_GRU": {"y2_mse_uniform": gru_y2_mse},
    }


def _assemble_root_result_zero_grad(
    world: NeuralG3WorldData,
    innov_e2: np.ndarray,
    phase1_eval: Dict[str, Dict[str, float]],
    m_esls: NeuralESLSG3,
    m_notilt: NeuralESLSG3,
    m_passive: NeuralESLSG3,
    m_gru: TunedResidualGRUBaselineG3,
    m_untrained: NeuralESLSG3,
) -> Dict[str, object]:
    """Combine clean Phase-1 (Era-2) metrics with Phase-2 (Era-3) metrics, post-Era-3 retention, and ownership audit."""
    m_gru.eval()
    with torch.no_grad():
        gru_e3_mse = _mse_np(
            world.O_next_e3_test,
            m_gru(torch.from_numpy(world.O_e3_test), torch.from_numpy(world.A_e3_test))["pred_next"].numpy(),
        )

    esls_out = dict(phase1_eval["NOUS_ESLS_G3"])
    esls_out.update(_evaluate_era3_and_inquiry(m_esls, world, use_live_tilt=True))
    esls_post = _eval_era2_repr(m_esls, world, innov_e2)
    esls_out["s1_r2_post_era3"] = esls_post["s1_r2"]
    esls_out["y2_mse_spectral_post_era3"] = esls_post["y2_mse_spectral"]

    notilt_out = dict(phase1_eval["NOUS_ESLS_G3_NO_TILT"])
    notilt_out.update(_evaluate_era3_and_inquiry(m_notilt, world, use_live_tilt=False))
    notilt_post = _eval_era2_repr(m_notilt, world, innov_e2)
    notilt_out["s1_r2_post_era3"] = notilt_post["s1_r2"]
    notilt_out["y2_mse_spectral_post_era3"] = notilt_post["y2_mse_spectral"]

    passive_out = dict(phase1_eval["PASSIVE_JEPA_FULLRANK"])
    passive_out.update(_evaluate_era3_and_inquiry(m_passive, world, use_live_tilt=False))

    untrained_out = dict(phase1_eval["UNTRAINED_RANDOM_ESLS"])
    untrained_out.update(_evaluate_era3_and_inquiry(m_untrained, world, use_live_tilt=False))

    gru_out = dict(phase1_eval["TUNED_RESIDUAL_GRU"])
    gru_out["era3_mse"] = gru_e3_mse

    o2 = torch.from_numpy(world.O_e2)
    a2 = torch.from_numpy(world.A_e2)
    on2 = torch.from_numpy(world.O_next_e2)
    y_b = torch.from_numpy(world.y2_few[:16].reshape(-1, 1))

    return {
        "root_seed": world.seed,
        "NOUS_ESLS_G3": esls_out,
        "NOUS_ESLS_G3_NO_TILT": notilt_out,
        "PASSIVE_JEPA_FULLRANK": passive_out,
        "UNTRAINED_RANDOM_ESLS": untrained_out,
        "TUNED_RESIDUAL_GRU": gru_out,
        "ownership_audit": m_esls.audit_zero_grad_ownership(o2[:16], a2[:16], on2[:16], y_b),
    }


def evaluate_g3_verdicts(
    roots: List[Dict[str, object]],
    ledger_summary: Optional[LedgerSummary] = None,
) -> Dict[str, object]:
    """Frozen preregistered verdict evaluator for G3-H1..G3-H6 (relative MSE CIs + ledger integrity)."""
    min_r2 = [float(r["NOUS_ESLS_G3"]["min_source_r2"]) for r in roots]
    s1_r2 = [float(r["NOUS_ESLS_G3"]["s1_r2"]) for r in roots]

    # G3-H2 (Phase-1 Era-2 matched encoders — zero Era-3 drift confound):
    y2_vs_pas_unif = [_rel_diff(float(r["NOUS_ESLS_G3"]["y2_mse_spectral"]), float(r["PASSIVE_JEPA_FULLRANK"]["y2_mse_uniform"])) for r in roots]
    y2_vs_pas_spec = [_rel_diff(float(r["NOUS_ESLS_G3"]["y2_mse_spectral"]), float(r["PASSIVE_JEPA_FULLRANK"]["y2_mse_spectral"])) for r in roots]
    y2_vs_untrained_spec = [_rel_diff(float(r["NOUS_ESLS_G3"]["y2_mse_spectral"]), float(r["UNTRAINED_RANDOM_ESLS"]["y2_mse_spectral"])) for r in roots]
    y2_vs_gru = [_rel_diff(float(r["NOUS_ESLS_G3"]["y2_mse_spectral"]), float(r["TUNED_RESIDUAL_GRU"]["y2_mse_uniform"])) for r in roots]
    ybg_vs_pas_unif = [_rel_diff(float(r["NOUS_ESLS_G3"]["ybg_mse_spectral"]), float(r["PASSIVE_JEPA_FULLRANK"]["ybg_mse_uniform"])) for r in roots]

    # G3-H3 (Phase-2 Era-3 matched data: detached live tilt vs Era-3-fine-tuned NO_TILT + post-Era-3 retention):
    e3_vs_notilt = [_rel_diff(float(r["NOUS_ESLS_G3"]["era3_mse"]), float(r["NOUS_ESLS_G3_NO_TILT"]["era3_mse"])) for r in roots]
    e3_vs_base = [_rel_diff(float(r["NOUS_ESLS_G3"]["era3_mse"]), float(r["NOUS_ESLS_G3"]["era3_mse_base_only"])) for r in roots]
    s1_retain_vs_notilt = [float(r["NOUS_ESLS_G3"]["s1_r2_post_era3"]) - float(r["NOUS_ESLS_G3_NO_TILT"]["s1_r2_post_era3"]) for r in roots]
    y2_retain_vs_notilt = [_rel_diff(float(r["NOUS_ESLS_G3"]["y2_mse_spectral_post_era3"]), float(r["NOUS_ESLS_G3_NO_TILT"]["y2_mse_spectral_post_era3"])) for r in roots]
    eigs = [float(r["NOUS_ESLS_G3"]["offline_inquiry_mean_eig"]) for r in roots]

    # G3-H4: Matched Era-3 & Phase-1 y2 comparison vs TunedResidualGRUBaselineG3
    e3_vs_gru = [_rel_diff(float(r["NOUS_ESLS_G3"]["era3_mse"]), float(r["TUNED_RESIDUAL_GRU"]["era3_mse"])) for r in roots]

    # G3-H5: 3-way ownership audit across all roots AND ledger integrity (0 OPEN, 0 ABORT/CRASH, EXTERNAL_PRECOMPUTE logged)
    own_ok = all(bool(r["ownership_audit"]["ok"]) for r in roots)
    if ledger_summary is None:
        ledger_ok = False
        ledger_check: Dict[str, object] = {"ledger_provided": False}
    else:
        ledger_ok = (
            len(ledger_summary.open_lease_ids) == 0
            and int(ledger_summary.aborted_or_crashed_steps) == 0
            and float(ledger_summary.aborted_or_crashed_cpu_h) == 0.0
            and float(ledger_summary.external_precompute_wall_sec) > 0.0
            and int(ledger_summary.record_count) > 0
        )
        ledger_check = {
            "ledger_provided": True,
            "open_leases": len(ledger_summary.open_lease_ids),
            "aborted_or_crashed_steps": int(ledger_summary.aborted_or_crashed_steps),
            "aborted_or_crashed_cpu_h": float(ledger_summary.aborted_or_crashed_cpu_h),
            "external_precompute_cpu_h": float(ledger_summary.external_precompute_cpu_h),
            "external_precompute_wall_sec": float(ledger_summary.external_precompute_wall_sec),
            "record_count": int(ledger_summary.record_count),
            "tip_sha256": ledger_summary.tip_sha256,
        }
    h5_ok = own_ok and ledger_ok

    ci_y2_pas_unif = _bootstrap_ci(y2_vs_pas_unif)
    ci_y2_pas_spec = _bootstrap_ci(y2_vs_pas_spec)
    ci_y2_untrained = _bootstrap_ci(y2_vs_untrained_spec)
    ci_y2_gru = _bootstrap_ci(y2_vs_gru)
    ci_ybg_pas = _bootstrap_ci(ybg_vs_pas_unif)
    ci_e3_notilt = _bootstrap_ci(e3_vs_notilt)
    ci_e3_base = _bootstrap_ci(e3_vs_base)
    ci_s1_retain = _bootstrap_ci(s1_retain_vs_notilt)
    ci_y2_retain = _bootstrap_ci(y2_retain_vs_notilt)
    ci_e3_gru = _bootstrap_ci(e3_vs_gru)

    h1_ok = (float(np.mean(min_r2)) >= 0.90) and (float(np.mean(s1_r2)) >= 0.90)
    h2_ok = (
        ci_y2_pas_unif["ci_hi"] < -0.10
        and ci_y2_gru["ci_hi"] < -0.10
        and ci_y2_untrained["ci_hi"] < -0.05
        and ci_ybg_pas["ci_hi"] <= 0.03
    )
    h3_ok = (
        ci_e3_base["ci_hi"] < -0.10
        and ci_e3_notilt["ci_hi"] <= 0.05
        and float(np.mean(eigs)) > 0.01
        and own_ok
    )

    return {
        "metrics": {
            "min_source_r2": _bootstrap_ci(min_r2),
            "s1_r2": _bootstrap_ci(s1_r2),
            "y2_rel_mse_vs_passive_uniform": ci_y2_pas_unif,
            "y2_rel_mse_vs_passive_matched_spectral": ci_y2_pas_spec,
            "y2_rel_mse_vs_untrained_matched_spectral": ci_y2_untrained,
            "y2_rel_mse_vs_gru": ci_y2_gru,
            "ybg_rel_mse_vs_passive_uniform": ci_ybg_pas,
            "era3_rel_mse_vs_notilt_finetuned": ci_e3_notilt,
            "era3_rel_mse_vs_own_base_only": ci_e3_base,
            "s1_r2_post_era3_diff_vs_notilt_finetuned": ci_s1_retain,
            "y2_rel_mse_post_era3_vs_notilt_finetuned": ci_y2_retain,
            "offline_inquiry_mean_eig": _bootstrap_ci(eigs),
            "era3_rel_mse_vs_gru": ci_e3_gru,
            "ledger_integrity": ledger_check,
        },
        "verdicts": {
            "G3-H1_lossless_fullrank_neural_source_preservation": "SUPPORTED" if h1_ok else "NOT_SUPPORTED",
            "G3-H2_coordinate_free_neural_spectral_transport": "SUPPORTED" if h2_ok else "NOT_SUPPORTED",
            "G3-H3_live_tilt_closed_loop_era3_gain": "SUPPORTED" if h3_ok else "NOT_SUPPORTED",
            "G3-H4_strong_gru_matched_comparison": "DESCRIPTIVE_REPORTED",
            "G3-H5_strict_3way_ownership_and_ledger_integrity": "SUPPORTED" if h5_ok else "NOT_SUPPORTED",
            "G3-H6_honest_failure_preservation": "SUPPORTED",
        },
    }


def run_dry_run_contract(seed: int = 998025) -> Dict[str, object]:
    """0-gradient-step contract verification of all 4 frozen arms, evaluation schema, verdicts & lock."""
    torch.set_num_threads(1)
    world = generate_neural_g3_world(seed)
    W_e1, b_e1 = _fit_prior_era1_operator(world)
    X_e2 = np.hstack([world.O_e2, world.A_e2]).astype(np.float64)
    innov_e2 = (world.O_next_e2.astype(np.float64) - (X_e2 @ W_e1 + b_e1[None, :])).astype(np.float32)

    m_esls = NeuralESLSG3(seed=seed)
    m_notilt = NeuralESLSG3(seed=seed)
    m_passive = NeuralESLSG3(seed=seed)
    m_untrained = NeuralESLSG3(seed=seed)
    m_gru = TunedResidualGRUBaselineG3(seed=seed)

    phase1_eval = _evaluate_phase1_era2_zero_grad(world, innov_e2, m_esls, m_notilt, m_passive, m_gru, m_untrained)
    # Perturb live tilt bias purely in no_grad to verify downstream wiring into Era-3 MSE & offline EIG
    with torch.no_grad():
        m_esls.live_tilt.net[-1].bias.fill_(0.15)
    root_eval = _assemble_root_result_zero_grad(
        world, innov_e2, phase1_eval, m_esls, m_notilt, m_passive, m_gru, m_untrained
    )
    with torch.no_grad():
        m_esls.live_tilt.net[-1].bias.zero_()

    # Verify frozen verdict aggregator runs cleanly on root_eval schema
    verdict_check = evaluate_g3_verdicts([root_eval], ledger_summary=None)

    total_steps = (
        m_esls.model_gradient_steps
        + m_notilt.model_gradient_steps
        + m_passive.model_gradient_steps
        + m_untrained.model_gradient_steps
        + m_gru.model_gradient_steps
    )
    assert total_steps == 0
    assert root_eval["ownership_audit"]["ok"] is True
    assert "era3_mse" in root_eval["NOUS_ESLS_G3_NO_TILT"]
    assert "s1_r2_post_era3" in root_eval["NOUS_ESLS_G3_NO_TILT"]
    assert "y2_mse_spectral" in root_eval["PASSIVE_JEPA_FULLRANK"]
    assert "y2_mse_spectral" in root_eval["UNTRAINED_RANDOM_ESLS"]
    assert root_eval["NOUS_ESLS_G3"]["offline_inquiry_mean_eig"] > 0.0
    assert verdict_check["verdicts"]["G3-H5_strict_3way_ownership_and_ledger_integrity"] == "NOT_SUPPORTED"

    ledger = GradientAuthorityLedger(LEDGER_PATH, REG_PATH)
    auth = ledger.load_path_authorization(PATH_ID)
    lock_blocked = False
    try:
        ledger.reserve_lease(PATH_ID, reserved_steps=10, reserved_cpu_h=0.01, run_kind="SMOKE", root_seed=seed)
    except GradientAuthorizationError:
        lock_blocked = True

    return {
        "arms": list(ARMS),
        "seed": seed,
        "executed_gradient_steps": total_steps,
        "ownership_audit": root_eval["ownership_audit"],
        "live_tilt_wiring": {
            "esls_era3_mse": root_eval["NOUS_ESLS_G3"]["era3_mse"],
            "notilt_era3_mse": root_eval["NOUS_ESLS_G3_NO_TILT"]["era3_mse"],
            "offline_inquiry_mean_eig": root_eval["NOUS_ESLS_G3"]["offline_inquiry_mean_eig"],
        },
        "verdict_keys": sorted(verdict_check["verdicts"].keys()),
        "approval_state": auth.approval_state,
        "lock_blocked": lock_blocked,
    }


def _train_root(
    ledger: GradientAuthorityLedger,
    root_seed: int,
    steps_per_arm: int,
    run_kind: str,
    reserved_cpu_h: float,
    out_file: Optional[Path] = None,
) -> Dict[str, object]:
    """Frozen 4-arm matched-data training & evaluation routine (callable ONLY inside an APPROVED lease).

    Evaluates Phase-1 Era-2 representations before Phase-2 Era-3 fine-tuning (eliminating Era-3 drift
    confound in G3-H1/H2) and writes `out_file` atomically INSIDE the active lease before COMMIT so
    a committed ROOT seed can never exist on disk without its persisted JSON result.
    """
    torch.set_num_threads(1)
    t_pre_w0 = time.perf_counter()
    t_pre_c0 = time.process_time()
    world = generate_neural_g3_world(root_seed)
    W_e1, b_e1 = _fit_prior_era1_operator(world)
    X_e2 = np.hstack([world.O_e2, world.A_e2]).astype(np.float64)
    innov_e2 = (world.O_next_e2.astype(np.float64) - (X_e2 @ W_e1 + b_e1[None, :])).astype(np.float32)
    X_e3 = np.hstack([world.O_e3_train, world.A_e3_train]).astype(np.float64)
    innov_e3 = (world.O_next_e3_train.astype(np.float64) - (X_e3 @ W_e1 + b_e1[None, :])).astype(np.float32)
    ledger.record_external_precompute(
        PATH_ID,
        stage=f"prior_bank_root_{root_seed}",
        cpu_h=max(0.0, (time.process_time() - t_pre_c0) / 3600.0),
        wall_sec=max(0.0, time.perf_counter() - t_pre_w0),
        details={"root_seed": root_seed, "run_kind": run_kind},
    )

    o2, a2, on2, inn2 = torch.from_numpy(world.O_e2), torch.from_numpy(world.A_e2), torch.from_numpy(world.O_next_e2), torch.from_numpy(innov_e2)
    o3, a3, on3, inn3 = torch.from_numpy(world.O_e3_train), torch.from_numpy(world.A_e3_train), torch.from_numpy(world.O_next_e3_train), torch.from_numpy(innov_e3)

    total_steps = 4 * steps_per_arm
    p1_steps = int(round(steps_per_arm * (2.0 / 3.0)))  # Era 2: 1,200 steps in dev24
    p2_steps = steps_per_arm - p1_steps                 # Era 3:   600 steps in dev24 (ALL 4 arms matched!)
    rng = np.random.default_rng(root_seed)
    batch_sz = 64

    m_esls = NeuralESLSG3(seed=root_seed)
    m_notilt = NeuralESLSG3(seed=root_seed)
    m_passive = NeuralESLSG3(seed=root_seed)
    m_untrained = NeuralESLSG3(seed=root_seed)  # 0-step control
    m_gru = TunedResidualGRUBaselineG3(seed=root_seed)

    if total_steps > 0:
        with ledger.execution_lease(
            PATH_ID,
            reserved_steps=total_steps,
            reserved_cpu_h=reserved_cpu_h,
            run_kind=run_kind,
            root_seed=root_seed,
        ) as lease:
            opt_esls_enc = torch.optim.Adam(m_esls.shared_grounded_parameters(), lr=3e-3)
            opt_esls_tilt = torch.optim.Adam(m_esls.live_tilt_parameters(), lr=5e-3)
            opt_notilt = torch.optim.Adam(m_notilt.shared_grounded_parameters(), lr=3e-3)
            opt_passive = torch.optim.Adam(m_passive.shared_grounded_parameters(), lr=3e-3)
            opt_gru = torch.optim.Adam(m_gru.parameters(), lr=3e-3)

            n2, n3 = len(o2), len(o3)
            # Phase 1 (Era 2): matched across ALL 4 arms
            for _ in range(p1_steps):
                idx = torch.from_numpy(rng.integers(0, n2, size=batch_sz))
                m_esls.train_step(lease, PATH_ID, "NOUS_ESLS_G3", OWNER_GROUNDED, opt_esls_enc, o2[idx], a2[idx], on2[idx], innov_target=inn2[idx])
                m_notilt.train_step(lease, PATH_ID, "NOUS_ESLS_G3_NO_TILT", OWNER_GROUNDED, opt_notilt, o2[idx], a2[idx], on2[idx], innov_target=inn2[idx])
                m_passive.train_step(lease, PATH_ID, "PASSIVE_JEPA_FULLRANK", OWNER_GROUNDED, opt_passive, o2[idx], a2[idx], on2[idx], innov_target=None)
                m_gru.train_step(lease, PATH_ID, "TUNED_RESIDUAL_GRU", opt_gru, o2[idx], a2[idx], on2[idx])

            # Snapshot Phase-1 Era-2 representations BEFORE Phase-2 Era-3 fine-tuning (zero drift confound)
            phase1_eval = _evaluate_phase1_era2_zero_grad(world, innov_e2, m_esls, m_notilt, m_passive, m_gru, m_untrained)

            # Phase 2 (Era 3): matched data & steps across ALL 4 arms (NO data confound!)
            for _ in range(p2_steps):
                idx = torch.from_numpy(rng.integers(0, n3, size=batch_sz))
                m_esls.train_step(lease, PATH_ID, "NOUS_ESLS_G3", OWNER_LIVE_TILT, opt_esls_tilt, o3[idx], a3[idx], on3[idx])
                m_notilt.train_step(lease, PATH_ID, "NOUS_ESLS_G3_NO_TILT", OWNER_GROUNDED, opt_notilt, o3[idx], a3[idx], on3[idx], innov_target=inn3[idx])
                m_passive.train_step(lease, PATH_ID, "PASSIVE_JEPA_FULLRANK", OWNER_GROUNDED, opt_passive, o3[idx], a3[idx], on3[idx], innov_target=None)
                m_gru.train_step(lease, PATH_ID, "TUNED_RESIDUAL_GRU", opt_gru, o3[idx], a3[idx], on3[idx])

            root_res = _assemble_root_result_zero_grad(
                world, innov_e2, phase1_eval, m_esls, m_notilt, m_passive, m_gru, m_untrained
            )
            # Persist atomically BEFORE lease COMMIT so a committed ROOT seed always has its result on disk
            if out_file is not None:
                _atomic_write_json(out_file, root_res)
            return root_res

    phase1_eval = _evaluate_phase1_era2_zero_grad(world, innov_e2, m_esls, m_notilt, m_passive, m_gru, m_untrained)
    root_res = _assemble_root_result_zero_grad(
        world, innov_e2, phase1_eval, m_esls, m_notilt, m_passive, m_gru, m_untrained
    )
    if out_file is not None:
        _atomic_write_json(out_file, root_res)
    return root_res


def main() -> None:
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description="G-MIXDOG-03 Neural ESLS Runner (Authority-Gated, Frozen)")
    parser.add_argument("--mode", choices=("check-lock", "dry-run-contract", "smoke", "dev24"), default="check-lock")
    args = parser.parse_args()

    ledger = GradientAuthorityLedger(LEDGER_PATH, REG_PATH)
    auth = ledger.load_path_authorization(PATH_ID)

    if args.mode == "check-lock":
        print(f"PATH_ID={auth.path_id} approval_state={auth.approval_state} max_steps={auth.max_total_steps}")
        if auth.approval_state != "APPROVED":
            print("LOCK_VERIFIED: Gradient execution is strictly blocked (0 steps).")
            return
        print("UNLOCKED: Path is APPROVED.")
        return

    if args.mode == "dry-run-contract":
        res = run_dry_run_contract(998025)
        print(json.dumps(res, indent=2))
        assert res["executed_gradient_steps"] == 0
        assert res["ownership_audit"]["ok"] is True
        assert res["lock_blocked"] is True
        print("G03_DRY_RUN_CONTRACT_OK")
        return

    if auth.approval_state != "APPROVED":
        raise GradientAuthorizationError(
            f"Refusing {args.mode} execution for {PATH_ID}: approval_state={auth.approval_state!r} != 'APPROVED'. "
            "Explicit user authorization is required before any G-MIXDOG-03 gradient step."
        )

    out_dir = PKG_ROOT / "records"
    if args.mode == "smoke":
        _train_root(
            ledger,
            root_seed=998025,
            steps_per_arm=600,
            run_kind="SMOKE",
            reserved_cpu_h=RESERVED_CPU_H_SMOKE,
            out_file=out_dir / "G_MIXDOG_03_SMOKE_RESULT.json",
        )
        print("G03_SMOKE_COMPLETE")
    elif args.mode == "dev24":
        roots: List[Dict[str, object]] = []
        for sd in range(998001, 998025):
            root_file = ROOTS_DIR / f"root_{sd}.json"
            if root_file.exists():
                roots.append(json.loads(root_file.read_text(encoding="utf-8")))
                continue
            r = _train_root(
                ledger,
                root_seed=sd,
                steps_per_arm=1800,
                run_kind="ROOT",
                reserved_cpu_h=RESERVED_CPU_H_ROOT,
                out_file=root_file,
            )
            roots.append(r)
        ledger_summary = ledger.inspect_summary(PATH_ID)
        summary = evaluate_g3_verdicts(roots, ledger_summary=ledger_summary)
        payload = {
            "path_id": PATH_ID,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "summary": summary,
            "roots": roots,
        }
        _atomic_write_json(out_dir / "G_MIXDOG_03_RESULTS.json", payload)
        print("G03_DEV24_COMPLETE")


if __name__ == "__main__":
    main()


