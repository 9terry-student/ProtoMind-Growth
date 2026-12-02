"""P1ST-002 F04 — non-reporting feasibility probe of cocycle chart linearization (0 gradient steps).

For monotone 1D measurement maps F_a = phi o T_a o phi^{-1} of affine actions T_a(u) = g_a u + d_a, the
log-derivative rho = log h' of the canonical chart h = phi^{-1} solves the LINEAR cohomological equation
    rho(F_a(z)) - rho(z) - c_a = -log F_a'(z),   c_a = log g_a,
uniquely up to an additive constant when the actions generate a dense non-abelian subgroup of Aff+(1).
We estimate F_a by per-action least-squares cubic splines of z_{t+1} on z_t (D_train only), solve the
cocycle system by least squares in a B-spline basis, and score slopes g_a = exp(c_a) and the chart
h = int exp(rho). Measurements: frozen B2 encoder, and ORACLE raw s (identification-only control).
Seeds: forensics range 2200131-2200136.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.interpolate import BSpline, make_lsq_spline

from mixdog_phase1_single_tool.core.co_jepa_acor import COJEPALearner
from mixdog_phase1_single_tool.eval.metrics import coordinate_alignment
from mixdog_phase1_single_tool.eval.scalar_worlds import create_world_spec, sample_episodes

ROOTS = list(range(2200131, 2200137))
CONDITIONS = (("SOW-1", 0.01), ("SOW-1", 0.08), ("SOW-2", 0.01), ("SOW-3", 0.01))
LEARNER_SEED = 2200501
OUT = Path(__file__).resolve().parents[1] / "results" / "f04_cocycle_chart_feasibility_nonreporting.json"


def clamped_knots(lo: float, hi: float, n_interior: int, k: int = 3) -> np.ndarray:
    inner = np.linspace(lo, hi, n_interior + 2)[1:-1]
    return np.concatenate([[lo] * (k + 1), inner, [hi] * (k + 1)])


def fit_action_maps(z0: np.ndarray, act: np.ndarray, z1: np.ndarray, n_act: int, n_int: int = 3):
    maps = []
    for a in range(n_act):
        m = act == a
        x, y = z0[m], z1[m]
        o = np.argsort(x)
        x, y = x[o], y[o]
        lo, hi = np.quantile(x, [0.02, 0.98])
        keep = (x >= lo) & (x <= hi)
        x, y = x[keep], y[keep]
        x = x + np.arange(x.size) * 1e-12
        spl = make_lsq_spline(x, y, clamped_knots(x[0], x[-1], n_int))
        maps.append((spl, spl.derivative(), x[0], x[-1]))
    return maps


def solve_cocycle(z0: np.ndarray, act: np.ndarray, z1: np.ndarray, maps, n_act: int, n_basis_int: int = 6):
    lo, hi = np.quantile(np.concatenate([z0, z1]), [0.005, 0.995])
    knots = clamped_knots(lo, hi, n_basis_int)
    n_b = len(knots) - 4
    rows, rhs, ca_cols = [], [], []
    for a in range(n_act):
        spl, dspl, xl, xh = maps[a]
        m = (act == a) & (z0 >= xl) & (z0 <= xh)
        x = z0[m]
        fx = np.clip(spl(x), lo, hi)
        dx = dspl(x)
        ok = (dx > 1e-3) & (x >= lo) & (x <= hi)
        x, fx, dx = x[ok], fx[ok], dx[ok]
        bf = BSpline.design_matrix(fx, knots, 3).toarray()
        bx = BSpline.design_matrix(x, knots, 3).toarray()
        ca = np.zeros((x.size, n_act))
        ca[:, a] = -1.0
        rows.append(np.concatenate([bf - bx, ca], 1))
        rhs.append(-np.log(dx))
    a_mat, b_vec = np.concatenate(rows), np.concatenate(rhs)
    sol, *_ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
    sv = np.linalg.svd(a_mat, compute_uv=False)
    theta, c = sol[:n_b], sol[n_b:]
    resid = float(np.mean((a_mat @ sol - b_vec) ** 2))
    return knots, theta, np.exp(c), resid, sv


def chart(z: np.ndarray, knots: np.ndarray, theta: np.ndarray) -> np.ndarray:
    lo, hi = knots[0], knots[-1]
    grid = np.linspace(lo, hi, 2001)
    dens = np.exp(BSpline(knots, theta, 3)(grid))
    h = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(grid))])
    zc = np.clip(z, lo, hi)
    return np.interp(zc, grid, h) + dens[0] * np.minimum(z - lo, 0.0) + dens[-1] * np.maximum(z - hi, 0.0)


def run_measure(z_ep: np.ndarray, act_ep: np.ndarray, n_act: int, gam_true: np.ndarray):
    z0 = z_ep[:, :-1].reshape(-1)
    z1 = z_ep[:, 1:].reshape(-1)
    a = act_ep.reshape(-1)
    maps = fit_action_maps(z0, a, z1, n_act)
    knots, theta, gam, resid, sv = solve_cocycle(z0, a, z1, maps, n_act)
    return knots, theta, gam, resid, sv, float(np.mean(np.abs(gam - gam_true)))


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
    gam_true = np.array([g for g, _ in spec.generators])
    out = {"b2_slope_mae": float(np.mean(np.abs(np.array([o.a for o in learner.operators_]) - gam_true)))}
    z_b2 = learner.encode(ep.obs.reshape(-1, spec.obs_dim)).reshape(ep.n_episodes, -1)
    knots, theta, gam, resid, sv, mae = run_measure(z_b2, ep.actions, spec.n_actions, gam_true)
    out.update(coc_slope_mae=mae, coc_resid=resid, coc_sv_ratio_last2=float(sv[-2] / sv[0]),
               coc_sv_ratio_last=float(sv[-1] / sv[0]))
    zev = learner.encode(ev.batch.obs.reshape(-1, spec.obs_dim))
    out["b2_abs_corr"] = coordinate_alignment(zev, ev.canonical_u.reshape(-1))["abs_corr"]
    out["coc_chart_abs_corr"] = coordinate_alignment(chart(zev, knots, theta), ev.canonical_u.reshape(-1))["abs_corr"]
    s_or = ds.raw_s[tr] + sigma * np.random.default_rng(root).standard_normal(ds.raw_s[tr].shape)
    out["oracle_raw_s_coc_slope_mae"] = run_measure(s_or, ep.actions, spec.n_actions, gam_true)[-1]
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
    meta = {"study": "P1ST-002", "probe": "F04_cocycle_chart_feasibility", "reporting": "NON_REPORTING_FORENSICS",
            "roots": ROOTS, "gradient_steps": 0, "wall_s": time.time() - t0, "cpu_h": (time.process_time() - c0) / 3600.0}
    OUT.write_text(json.dumps({"meta": meta, "conditions": res}, indent=1), encoding="utf-8")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
