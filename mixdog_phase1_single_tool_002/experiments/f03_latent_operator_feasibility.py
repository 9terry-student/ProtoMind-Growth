"""P1ST-002 F03 — non-reporting feasibility probe of the latent-operator measurement model (0 gradient steps).

Hypothesis under probe: the canonical coordinate is a latent zeta with exact affine action dynamics, and the
spectrally purified scalar measurement z(x) (frozen B2 encoder) is a monotone measurement z = phi(zeta) + noise.
Fitting (operators, per-episode zeta_0, monotone piecewise-linear phi) on D_train episodes only, we compare
against B2: operator slope error, coordinate alignment of inferred zeta (filtered from history vs static),
and k-step rollout. ORACLE u is used only for scoring. Seeds: forensics range 2200121-2200126.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import least_squares, nnls

from mixdog_phase1_single_tool.core.co_jepa_acor import COJEPALearner
from mixdog_phase1_single_tool.eval.metrics import coordinate_alignment, fit_affine_gauge_z_to_u
from mixdog_phase1_single_tool.eval.scalar_worlds import create_world_spec, sample_episodes

ROOTS = list(range(2200121, 2200127))
CONDITIONS = (("SOW-1", 0.01), ("SOW-1", 0.08), ("SOW-2", 0.01), ("SOW-3", 0.01))
LEARNER_SEED = 2200501
N_KNOTS = 8
OUT = Path(__file__).resolve().parents[1] / "results" / "f03_latent_operator_feasibility_nonreporting.json"


class MonotonePL:
    """Nondecreasing piecewise-linear phi with linear extension beyond the end knots (NNLS fit)."""

    def __init__(self, knots: np.ndarray, coef: np.ndarray, c0: float) -> None:
        self.knots, self.coef, self.c0 = knots, coef, c0

    @staticmethod
    def basis(zeta: np.ndarray, knots: np.ndarray) -> np.ndarray:
        cols = [np.minimum(zeta, knots[0]) - knots[0]]
        for lo, hi in zip(knots[:-1], knots[1:]):
            cols.append(np.clip(zeta, lo, hi) - lo)
        cols.append(np.maximum(zeta, knots[-1]) - knots[-1])
        return np.stack(cols, -1)

    @classmethod
    def fit(cls, zeta: np.ndarray, z: np.ndarray, n_knots: int) -> "MonotonePL":
        knots = np.quantile(zeta, np.linspace(0.05, 0.95, n_knots))
        b = cls.basis(zeta, knots)
        bm, zm = b.mean(0), z.mean()
        coef, _ = nnls(b - bm, z - zm)
        return cls(knots, coef, float(zm - bm @ coef))

    def __call__(self, zeta: np.ndarray) -> np.ndarray:
        return self.c0 + self.basis(zeta, self.knots) @ self.coef

    def inverse(self, z: np.ndarray) -> np.ndarray:
        grid = np.linspace(self.knots[0] - 6.0, self.knots[-1] + 6.0, 4001)
        vals = self(grid)
        return np.interp(z, vals, grid)


def rollout_states(z0: np.ndarray, actions: np.ndarray, gam: np.ndarray, dlt: np.ndarray) -> np.ndarray:
    n, h = actions.shape
    out = np.empty((n, h + 1))
    out[:, 0] = z0
    for t in range(h):
        out[:, t + 1] = gam[actions[:, t]] * out[:, t] + dlt[actions[:, t]]
    return out


def fit_latent_model(z_ep: np.ndarray, act: np.ndarray, n_act: int, n_iter: int = 15):
    n_ep, _ = z_ep.shape
    zs = (z_ep - z_ep.mean()) / z_ep.std()
    phi = MonotonePL.fit(zs.reshape(-1), zs.reshape(-1), N_KNOTS)
    lg, dlt, zeta0 = np.zeros(n_act), np.zeros(n_act), zs[:, 0].copy()
    for _ in range(n_iter):
        def resid(par):
            g, d, s0 = np.exp(par[:n_act]), par[n_act:2 * n_act], par[2 * n_act:]
            return (phi(rollout_states(s0, act, g, d)) - zs).reshape(-1)
        sol = least_squares(resid, np.concatenate([lg, dlt, zeta0]), method="trf", max_nfev=60)
        lg, dlt, zeta0 = sol.x[:n_act], sol.x[n_act:2 * n_act], sol.x[2 * n_act:]
        zeta = rollout_states(zeta0, act, np.exp(lg), dlt)
        m, s = zeta.mean(), zeta.std()
        # Affine gauge fix: zeta -> (zeta - m)/s conjugates the operators and re-anchors phi.
        dlt = (dlt + (np.exp(lg) - 1.0) * m) / s
        zeta0 = (zeta0 - m) / s
        zeta = (zeta - m) / s
        phi = MonotonePL.fit(zeta.reshape(-1), zs.reshape(-1), N_KNOTS)
    return np.exp(lg), dlt, phi, zs, float(z_ep.mean()), float(z_ep.std()), float(np.mean(sol.fun ** 2))


def infer_zeta0(zs_hist: np.ndarray, act_hist: np.ndarray, gam, dlt, phi) -> np.ndarray:
    """Per-episode zeta_0 from a measured prefix (history-filtered state estimate)."""
    init = phi.inverse(zs_hist[:, 0])
    def resid(s0):
        return (phi(rollout_states(s0, act_hist, gam, dlt)) - zs_hist).reshape(-1)
    return least_squares(resid, init, method="trf", max_nfev=60).x


def run_one(world: str, sigma: float, root: int) -> Dict[str, float]:
    ss = np.random.SeedSequence([root, int(sigma * 1000), int(world[-1])])
    s_spec, s_tr, s_ev = (int(v) for v in ss.generate_state(3, dtype=np.uint32))
    spec = create_world_spec(world, seed=s_spec, obs_noise_std=sigma)
    ds = sample_episodes(spec, n_episodes=180, horizon=5, rng=np.random.default_rng(s_tr))
    ev = sample_episodes(spec, n_episodes=160, horizon=8, rng=np.random.default_rng(s_ev))
    learner = COJEPALearner(enable_stage2=False, seed=LEARNER_SEED)
    learner.fit(ds.batch)
    tr = learner.train_ep_indices_
    ep = ds.batch.slice_episodes(tr)
    n_act = spec.n_actions
    gam_true = np.array([g for g, _ in spec.generators])
    z_tr = learner.encode(ep.obs.reshape(-1, spec.obs_dim)).reshape(ep.n_episodes, -1)
    gam, dlt, phi, zs, zm, zsd, mse = fit_latent_model(z_tr, ep.actions, n_act)
    out = {"b2_slope_mae": float(np.mean(np.abs(np.array([o.a for o in learner.operators_]) - gam_true))),
           "lat_slope_mae": float(np.mean(np.abs(gam - gam_true))), "lat_train_mse": mse}

    u_tr = ds.canonical_u[tr]
    zeta_tr = rollout_states(infer_zeta0(zs, ep.actions, gam, dlt, phi), ep.actions, gam, dlt)
    c1, c0 = fit_affine_gauge_z_to_u(zeta_tr.reshape(-1), u_tr.reshape(-1))
    b1, b0 = fit_affine_gauge_z_to_u(z_tr.reshape(-1), u_tr.reshape(-1))

    zev = (learner.encode(ev.batch.obs.reshape(-1, spec.obs_dim)).reshape(160, -1) - zm) / zsd
    u_ev = ev.canonical_u
    z_static = phi.inverse(zev)
    filt = np.empty_like(u_ev)
    for t in range(u_ev.shape[1]):
        s0 = infer_zeta0(zev[:, : t + 1], ev.batch.actions[:, :t], gam, dlt, phi)
        filt[:, t] = rollout_states(s0, ev.batch.actions[:, :t], gam, dlt)[:, -1]
    out["b2_abs_corr"] = coordinate_alignment(learner.encode(ev.batch.obs.reshape(-1, spec.obs_dim)), u_ev.reshape(-1))["abs_corr"]
    out["lat_static_abs_corr"] = coordinate_alignment(z_static.reshape(-1), u_ev.reshape(-1))["abs_corr"]
    out["lat_filtered_abs_corr"] = coordinate_alignment(filt.reshape(-1), u_ev.reshape(-1))["abs_corr"]
    late = u_ev[:, 6:].reshape(-1)
    out["b2_abs_corr_t6_8"] = coordinate_alignment(learner.encode(ev.batch.obs[:, 6:].reshape(-1, spec.obs_dim)), late)["abs_corr"]
    out["lat_filtered_abs_corr_t6_8"] = coordinate_alignment(filt[:, 6:].reshape(-1), late)["abs_corr"]
    var5 = float(np.var(u_ev[:, 5]))
    pred5 = rollout_states(z_static[:, 0], ev.batch.actions[:, :5], gam, dlt)[:, -1]
    out["lat_k5_nmse"] = float(np.mean((u_ev[:, 5] - (c1 * pred5 + c0)) ** 2) / var5)
    zb5 = learner.rollout_latent(ev.batch.obs[:, 0], ev.batch.actions[:, :5])
    out["b2_k5_nmse"] = float(np.mean((u_ev[:, 5] - (b1 * zb5 + b0)) ** 2) / var5)
    return out


def main() -> int:
    t0, c0 = time.time(), time.process_time()
    res: Dict[str, Dict] = {}
    for world, sigma in CONDITIONS:
        rows: List[Dict[str, float]] = [run_one(world, sigma, r) for r in ROOTS]
        key = f"{world}_sig{sigma:.2f}"
        res[key] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        res[key]["per_root"] = rows
        print(key, json.dumps({k: round(v, 4) for k, v in res[key].items() if k != "per_root"}), flush=True)
    meta = {"study": "P1ST-002", "probe": "F03_latent_operator_feasibility", "reporting": "NON_REPORTING_FORENSICS",
            "roots": ROOTS, "gradient_steps": 0, "wall_s": time.time() - t0, "cpu_h": (time.process_time() - c0) / 3600.0}
    OUT.write_text(json.dumps({"meta": meta, "conditions": res}, indent=1), encoding="utf-8")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
