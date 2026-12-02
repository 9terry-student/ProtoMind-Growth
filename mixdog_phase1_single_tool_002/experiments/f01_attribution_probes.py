"""P1ST-002 F01 — non-reporting failure-attribution forensics (0 gradient steps).

Separates four candidate causes of the P1ST-001 non-gradient (B2) and neural residual errors:
  Q1 extrapolation: evaluation states outside the D_train state range.
  Q2 representational ceiling: EVALUATOR_ONLY oracle ridge projection of u onto B2's own feature span.
  Q3 objective under misspecification: B2 Rayleigh ratio at the B2 solution vs the oracle direction.
  Q4 observation information limit: single-observation Cramer-Rao bound for u (nuisance unknown).
  Q5 errors-in-variables: signed OLS slope bias vs lag-instrumented slopes on the same frozen encoder.

Oracle quantities use evaluator-only u and are labelled ORACLE; they never feed any learner.
Seeds: forensics range 2200101-2200108 (SEED_REGISTRY p1st002_non_reporting_ranges).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from mixdog_phase1_single_tool.core.co_jepa_acor import (
    COJEPALearner,
    GeneralRKHSFeatureMap,
    _extract_transitions,
    _fit_operators_ols,
    parallel_sum_psd,
)
from mixdog_phase1_single_tool.eval.g05_eval_and_adjudicator import build_g05_world_bundle
from mixdog_phase1_single_tool.eval.metrics import (
    coordinate_alignment,
    eval_latent_rollout_nmse,
    fit_affine_gauge_z_to_u,
)

ROOTS = list(range(2200101, 2200109))
WORLDS = ("SOW1_sig001", "SOW1_sig008_H10", "SOW3_atanh_H8")
LEARNER_SEED = 2200501
OUT = Path(__file__).resolve().parents[1] / "results" / "f01_attribution_probes_nonreporting.json"


def _g_prime(world_type: str, s: np.ndarray) -> np.ndarray:
    if world_type == "SOW-3":
        return np.stack([1.0 + 0.75 * s**2, 2.0 * s, 1.4 * np.cos(1.4 * s), -1.4 * np.sin(1.4 * s)], -1)
    return np.stack(
        [
            1.0 + 0.25 / np.cosh(s) ** 2,
            0.45 * np.cosh(0.45 * np.clip(s, -4.5, 4.5)),
            -0.35 * np.sin(0.7 * s),
            0.4 * (1.0 + s**2) ** -1.5,
        ],
        -1,
    )


def crb_std_u(world_type: str, u: np.ndarray, sigma: float) -> np.ndarray:
    """Single-observation CRB std for u with the 6 nuisance/echo coordinates as unknown parameters."""
    s = np.tanh(u) if world_type == "SOW-3" else u
    ds_du = 1.0 - s**2 if world_type == "SOW-3" else np.ones_like(u)
    gp = _g_prime(world_type, s)
    out = np.empty_like(u)
    base = np.zeros((10, 7))
    base[0, 3], base[1, 1], base[2, 5], base[3, 4] = 0.25, -0.2, 0.25, 0.25
    for i, col in enumerate(range(1, 7)):
        base[4 + i, col] = 1.0
    for i in range(u.size):
        jac = base.copy()
        jac[:4, 0] = gp[i]
        fis = jac.T @ jac / sigma**2
        eff = fis[0, 0] - fis[0, 1:] @ np.linalg.solve(fis[1:, 1:], fis[1:, 0])
        out[i] = 1.0 / np.sqrt(max(eff * ds_du[i] ** 2, 1e-300))
    return out


def lag_iv_slopes(z_ep: np.ndarray, act_ep: np.ndarray, n_actions: int) -> np.ndarray:
    """Per-action slope Cov(z_{t+1}, z_{t-1}) / Cov(z_t, z_{t-1}) conditioned on a_t."""
    zm1 = z_ep[:, :-2].reshape(-1)
    z0 = z_ep[:, 1:-1].reshape(-1)
    z1 = z_ep[:, 2:].reshape(-1)
    a = act_ep[:, 1:].reshape(-1)
    out = np.empty(n_actions)
    for k in range(n_actions):
        m = a == k
        ins = zm1[m] - zm1[m].mean()
        out[k] = float(np.sum((z1[m] - z1[m].mean()) * ins) / np.sum((z0[m] - z0[m].mean()) * ins))
    return out


def stage1_matrices(psi0: np.ndarray, act: np.ndarray, psi1: np.ndarray, n_actions: int):
    n, p = psi0.shape
    s_nost = np.zeros((p, p))
    by_a = []
    for k in range(n_actions):
        m = act == k
        p0c = psi0[m] - psi0[m].mean(0)
        p1c = psi1[m] - psi1[m].mean(0)
        by_a.append((p0c, p1c))
        s_nost += p1c.T @ p1c
    s_nost /= n
    p0c = psi0 - psi0.mean(0)
    p1c = psi1 - psi1.mean(0)
    w_null, *_ = np.linalg.lstsq(p0c, p1c, rcond=1e-7)
    r = p1c - p0c @ w_null
    s_null = r.T @ r / n
    return by_a, parallel_sum_psd(s_null, s_nost, rel_tol=1e-6)


def rayleigh(w: np.ndarray, by_a, s_cp: np.ndarray, n: int, slopes: np.ndarray) -> float:
    num = sum(float(np.sum(((p1 - g * p0) @ w) ** 2)) for (p0, p1), g in zip(by_a, slopes)) / n
    return num / float(w @ s_cp @ w)


def oracle_projection(psi_tr: np.ndarray, u_tr: np.ndarray, ridge: float = 1e-4) -> np.ndarray:
    pc = psi_tr - psi_tr.mean(0)
    gram = pc.T @ pc / len(pc) + ridge * np.eye(pc.shape[1])
    return np.linalg.solve(gram, pc.T @ (u_tr - u_tr.mean()) / len(pc))


def summarize(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    return {"mean": float(np.mean(arr)), "median": float(np.median(arr)), "min": float(np.min(arr)), "max": float(np.max(arr))}


def run_one(root: int, world_key: str) -> Dict[str, float]:
    b = build_g05_world_bundle(root, world_key)
    spec, n_act = b.spec, b.spec.n_actions
    learner = COJEPALearner(enable_stage2=False, seed=LEARNER_SEED)
    diag = learner.fit(b.train_ds.batch)
    tr = learner.train_ep_indices_
    ep_tr = b.train_ds.batch.slice_episodes(tr)
    u_tr_ep = b.train_ds.canonical_u[tr]
    x_tr = ep_tr.obs.reshape(-1, spec.obs_dim)
    u_tr = u_tr_ep.reshape(-1)
    x_ev = b.eval_id_ds.batch.obs.reshape(-1, spec.obs_dim)
    u_ev = b.eval_id_ds.canonical_u.reshape(-1)
    in_rng = (u_ev >= u_tr.min()) & (u_ev <= u_tr.max())
    gam = np.array([g for g, _ in spec.generators])
    rec: Dict[str, float] = {"status": diag.status, "frac_eval_outside_train_range": float(1.0 - in_rng.mean())}

    z_ev = learner.encode(x_ev)
    rec["b2_abs_corr_all"] = coordinate_alignment(z_ev, u_ev)["abs_corr"]
    rec["b2_abs_corr_in_range"] = coordinate_alignment(z_ev[in_rng], u_ev[in_rng])["abs_corr"]
    b2_slopes = np.array([op.a for op in learner.operators_])
    rec["b2_slope_mae"] = float(np.mean(np.abs(b2_slopes - gam)))
    rec["b2_slope_signed_bias"] = float(np.mean(b2_slopes - gam))
    z_tr_ep = learner.encode(x_tr).reshape(u_tr_ep.shape)
    iv = lag_iv_slopes(z_tr_ep, ep_tr.actions, n_act)
    rec["b2_encoder_lag_iv_slope_mae"] = float(np.mean(np.abs(iv - gam)))
    rec["b2_encoder_lag_iv_signed_bias"] = float(np.mean(iv - gam))
    c1, c0 = fit_affine_gauge_z_to_u(learner.encode(x_tr), u_tr)
    rec["b2_k5_nmse"] = eval_latent_rollout_nmse(learner.rollout_latent, c1, c0, b.eval_id_ds, k=5)

    # ORACLE (EVALUATOR_ONLY): best linear readout of u from B2's own fixed feature span.
    fmap = learner.feature_map_
    psi_tr = fmap.transform(x_tr)
    w_or = oracle_projection(psi_tr, u_tr)
    zo_tr = (psi_tr - psi_tr.mean(0)) @ w_or
    zo_ev = (fmap.transform(x_ev) - psi_tr.mean(0)) @ w_or
    rec["oracle_span_abs_corr_all"] = coordinate_alignment(zo_ev, u_ev)["abs_corr"]
    rec["oracle_span_abs_corr_in_range"] = coordinate_alignment(zo_ev[in_rng], u_ev[in_rng])["abs_corr"]
    zo_tr_ep = zo_tr.reshape(u_tr_ep.shape)
    x0, a0, x1 = _extract_transitions(ep_tr)
    zo0 = (fmap.transform(x0) - psi_tr.mean(0)) @ w_or
    zo1 = (fmap.transform(x1) - psi_tr.mean(0)) @ w_or
    ops_or = _fit_operators_ols(zo0, a0, zo1, n_act)
    sl_or = np.array([op.a for op in ops_or])
    rec["oracle_span_ols_slope_mae"] = float(np.mean(np.abs(sl_or - gam)))
    rec["oracle_span_lag_iv_slope_mae"] = float(np.mean(np.abs(lag_iv_slopes(zo_tr_ep, ep_tr.actions, n_act) - gam)))

    # Q3: Rayleigh ratio of the B2 stage-1 direction vs the oracle direction in the same span.
    psi0, psi1 = fmap.transform(x0), fmap.transform(x1)
    by_a, s_cp = stage1_matrices(psi0, a0, psi1, n_act)
    w_b2 = learner.w_
    sl_b2_raw = np.array([op.a for op in _fit_operators_ols(psi0 @ w_b2, a0, psi1 @ w_b2, n_act)])
    rec["rayleigh_b2"] = rayleigh(w_b2, by_a, s_cp, len(a0), sl_b2_raw)
    rec["rayleigh_oracle"] = rayleigh(w_or, by_a, s_cp, len(a0), sl_or)

    # Larger fixed span (ORACLE): is capacity the limit?
    big = GeneralRKHSFeatureMap(n_landmarks=96, max_pca_dim=80)
    big.fit(x_tr, np.random.default_rng(LEARNER_SEED))
    pb_tr = big.transform(x_tr)
    w_big = oracle_projection(pb_tr, u_tr)
    zb_ev = (big.transform(x_ev) - pb_tr.mean(0)) @ w_big
    rec["oracle_bigspan_abs_corr_all"] = coordinate_alignment(zb_ev, u_ev)["abs_corr"]

    # Q4: CRB on evaluation states.
    crb = crb_std_u(spec.world_type, u_ev, spec.obs_noise_std)
    rel = crb / float(np.std(u_ev))
    rec["crb_rel_median"] = float(np.median(rel))
    rec["crb_rel_p95"] = float(np.quantile(rel, 0.95))
    rec["crb_frac_rel_gt_0p05"] = float(np.mean(rel > 0.05))
    rec["crb_implied_max_abs_corr"] = float(np.sqrt(np.var(u_ev) / (np.var(u_ev) + np.mean(crb**2))))
    return rec


def main() -> int:
    t0, c0 = time.time(), time.process_time()
    out: Dict[str, Dict] = {}
    for wk in WORLDS:
        rows = [run_one(r, wk) for r in ROOTS]
        keys = [k for k in rows[0] if k != "status"]
        out[wk] = {
            "n_roots": len(rows),
            "statuses": [r["status"] for r in rows],
            "summary": {k: summarize([r[k] for r in rows]) for k in keys},
            "per_root": rows,
        }
        print(wk, json.dumps({k: round(v["mean"], 4) for k, v in out[wk]["summary"].items()}), flush=True)
    meta = {
        "study": "P1ST-002",
        "probe": "F01_attribution",
        "reporting": "NON_REPORTING_FORENSICS",
        "roots": ROOTS,
        "learner_seed": LEARNER_SEED,
        "gradient_steps": 0,
        "wall_s": time.time() - t0,
        "cpu_h": (time.process_time() - c0) / 3600.0,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"meta": meta, "worlds": out}, indent=1), encoding="utf-8")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
