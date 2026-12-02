"""P1ST-002 F02 — non-reporting objective-landscape forensics (0 gradient steps).

Question: which candidate representation objective prefers the canonical direction over the B2 solution
inside the same fixed feature span, and does the preference depend on observation noise?
For each direction w in {B2 stage-1 solution, ORACLE in-span ridge projection of u} we evaluate three
gauge-invariant ratios that share the B2 dual-excitation denominator w' S_cp w:
  R1   : 1-step profiled residual (the B2 numerator),
  RTRJ : deterministic latent-trajectory residual (episode-wise exact affine trajectory, profiled z0/delta/gamma),
  RIV  : lag-instrumented (2SLS-projected) 1-step residual.
ORACLE uses evaluator-only u. Seeds: forensics range 2200111-2200116.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.optimize import least_squares

from mixdog_phase1_single_tool.core.co_jepa_acor import COJEPALearner, _extract_transitions, _fit_operators_ols
from mixdog_phase1_single_tool.eval.scalar_worlds import create_world_spec, sample_episodes
from mixdog_phase1_single_tool_002.experiments.f01_attribution_probes import oracle_projection, stage1_matrices

ROOTS = list(range(2200111, 2200117))
CONDITIONS = (("SOW-1", 0.0), ("SOW-1", 0.01), ("SOW-1", 0.08), ("SOW-3", 0.0), ("SOW-3", 0.01))
LEARNER_SEED = 2200501
OUT = Path(__file__).resolve().parents[1] / "results" / "f02_objective_landscape_nonreporting.json"


def traj_design(actions: np.ndarray, gam: np.ndarray, n_act: int) -> np.ndarray:
    """Rows (episode, t): episode-wise z0 column scaled by prod(gamma) and per-action delta coefficients."""
    n_ep, horizon = actions.shape
    rows = np.zeros((n_ep * (horizon + 1), n_ep + n_act))
    for e in range(n_ep):
        g_cum, c = 1.0, np.zeros(n_act)
        for t in range(horizon + 1):
            r = e * (horizon + 1) + t
            rows[r, e] = g_cum
            rows[r, n_ep:] = c
            if t < horizon:
                a = actions[e, t]
                c = gam[a] * c
                c[a] += 1.0
                g_cum *= gam[a]
    return rows


def traj_residual_proj(z_ep: np.ndarray, actions: np.ndarray, gam: np.ndarray, n_act: int) -> np.ndarray:
    x = traj_design(actions, gam, n_act)
    zf = z_ep.reshape(-1)
    coef, *_ = np.linalg.lstsq(x, zf, rcond=None)
    return zf - x @ coef


def fit_traj_gamma(z_ep: np.ndarray, actions: np.ndarray, n_act: int, init: np.ndarray) -> np.ndarray:
    res = least_squares(
        lambda lg: traj_residual_proj(z_ep, actions, np.exp(lg), n_act),
        np.log(np.maximum(init, 0.05)),
        method="lm",
        max_nfev=200,
    )
    return np.exp(res.x)


def q_traj(psi_ep: np.ndarray, actions: np.ndarray, gam: np.ndarray, n_act: int) -> np.ndarray:
    n_ep, t1, p = psi_ep.shape
    x = traj_design(actions, gam, n_act)
    pf = psi_ep.reshape(-1, p)
    coef, *_ = np.linalg.lstsq(x, pf, rcond=None)
    r = pf - x @ coef
    return r.T @ r / float(n_ep * (t1 - 1))


def iv_blocks(psi_ep: np.ndarray, actions: np.ndarray, n_act: int, k_pc: int = 8):
    """Per-action (P_H psi_t, P_H psi_{t+1}) with instruments [PCA_k(psi_{t-1}), onehot(a_{t-1})]."""
    n_ep, t1, p = psi_ep.shape
    pm1 = psi_ep[:, :-2].reshape(-1, p)
    p0 = psi_ep[:, 1:-1].reshape(-1, p)
    p1 = psi_ep[:, 2:].reshape(-1, p)
    a_prev = actions[:, :-1].reshape(-1)
    a_cur = actions[:, 1:].reshape(-1)
    c = pm1 - pm1.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    inst = np.concatenate([c @ vt[:k_pc].T, np.eye(n_act)[a_prev][:, 1:]], axis=1)
    out = []
    for a in range(n_act):
        m = a_cur == a
        h = inst[m] - inst[m].mean(0)
        proj = h @ np.linalg.pinv(h)
        out.append((proj @ (p0[m] - p0[m].mean(0)), proj @ (p1[m] - p1[m].mean(0))))
    return out, int(a_cur.size)


def ratios(w: np.ndarray, ctx: Dict) -> Dict[str, float]:
    den = float(w @ ctx["s_cp"] @ w)
    z0, z1 = ctx["psi0"] @ w, ctx["psi1"] @ w
    sl1 = np.array([op.a for op in _fit_operators_ols(z0, ctx["a0"], z1, ctx["n_act"])])
    num1 = sum(float(np.sum(((p1 - g * p0) @ w) ** 2)) for (p0, p1), g in zip(ctx["by_a"], sl1)) / len(ctx["a0"])
    z_ep = ctx["psi_ep"] @ w
    gtr = fit_traj_gamma(z_ep, ctx["act_ep"], ctx["n_act"], sl1)
    numt = float(w @ q_traj(ctx["psi_ep"], ctx["act_ep"], gtr, ctx["n_act"]) @ w)
    numiv, sliv = 0.0, []
    for hp0, hp1 in ctx["iv"]:
        a0, a1 = hp0 @ w, hp1 @ w
        g = float(a0 @ a1 / (a0 @ a0))
        sliv.append(g)
        numiv += float(np.sum((a1 - g * a0) ** 2))
    numiv /= ctx["n_iv"]
    gam = ctx["gam"]
    return {
        "R1": num1 / den,
        "RTRJ": numt / den,
        "RIV": numiv / den,
        "slope_mae_ols": float(np.mean(np.abs(sl1 - gam))),
        "slope_mae_traj": float(np.mean(np.abs(gtr - gam))),
        "slope_mae_iv": float(np.mean(np.abs(np.array(sliv) - gam))),
    }


def run_one(world: str, sigma: float, root: int) -> Dict[str, float]:
    ss = np.random.SeedSequence([root, int(sigma * 1000), 1 if world == "SOW-1" else 3])
    s_spec, s_tr = (int(v) for v in ss.generate_state(2, dtype=np.uint32))
    spec = create_world_spec(world, seed=s_spec, obs_noise_std=sigma)
    ds = sample_episodes(spec, n_episodes=180, horizon=5, rng=np.random.default_rng(s_tr))
    learner = COJEPALearner(enable_stage2=False, seed=LEARNER_SEED)
    learner.fit(ds.batch)
    tr = learner.train_ep_indices_
    ep = ds.batch.slice_episodes(tr)
    fmap, n_act = learner.feature_map_, spec.n_actions
    psi_ep = fmap.transform(ep.obs.reshape(-1, spec.obs_dim)).reshape(ep.n_episodes, ep.horizon + 1, -1)
    x0, a0, x1 = _extract_transitions(ep)
    psi0, psi1 = fmap.transform(x0), fmap.transform(x1)
    by_a, s_cp = stage1_matrices(psi0, a0, psi1, n_act)
    iv, n_iv = iv_blocks(psi_ep, ep.actions, n_act)
    ctx = dict(s_cp=s_cp, psi0=psi0, psi1=psi1, a0=a0, by_a=by_a, n_act=n_act, psi_ep=psi_ep,
               act_ep=ep.actions, iv=iv, n_iv=n_iv, gam=np.array([g for g, _ in spec.generators]))
    u = ds.canonical_u[tr].reshape(-1)
    w_or = oracle_projection(psi_ep.reshape(-1, psi_ep.shape[-1]), u)
    rb, ro = ratios(learner.w_, ctx), ratios(w_or, ctx)
    out = {f"b2_{k}": v for k, v in rb.items()}
    out.update({f"oracle_{k}": v for k, v in ro.items()})
    for k in ("R1", "RTRJ", "RIV"):
        out[f"prefers_oracle_{k}"] = float(ro[k] < rb[k])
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
    meta = {"study": "P1ST-002", "probe": "F02_objective_landscape", "reporting": "NON_REPORTING_FORENSICS",
            "roots": ROOTS, "gradient_steps": 0, "wall_s": time.time() - t0,
            "cpu_h": (time.process_time() - c0) / 3600.0}
    OUT.write_text(json.dumps({"meta": meta, "conditions": res}, indent=1), encoding="utf-8")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
