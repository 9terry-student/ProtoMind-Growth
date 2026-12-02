"""Finite-amplitude, deterministic oracle population risk with a frozen-B2-only gate."""

from mixdog_phase1_single_tool_003.experiments.run_lc2 import REPO, RESULTS, _publish, run_metadata

from dataclasses import asdict
import hashlib
import json
from time import process_time

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import BSpline
from scipy.optimize import minimize

from mixdog_phase1_single_tool.core.co_jepa_acor import COJEPALearner
from mixdog_phase1_single_tool.eval.scalar_worlds import BASE_GENERATORS, step_canonical_state
from mixdog_phase1_single_tool_002.eval.ngv_eval import json_compatible
from mixdog_phase1_single_tool_002.eval.p1st002_worlds import sample_with_state_step
from mixdog_phase1_single_tool_003.core.lc2 import LC2Config, LEARNER_SEED
from mixdog_phase1_single_tool_003.eval.lc2_worlds import CONFIRMATION_WORLD, build_world_bundle
from mixdog_phase1_single_tool_003.experiments.f19_sow9_power import (
    N_CERT, ORACLE_MEASUREMENT_SD, SIGMA, _power, _signal,
)

INPUT = RESULTS / "lc2_devtune_v2_fix_2300212-2300219.json"
OUTPUT = RESULTS / "lc2_devtune_v2_sow9_amplitude_grid_conditioned.json"
GATE_ROOTS = (2300156, 2300157)
COARSE = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.59)
G, D = np.array((*BASE_GENERATORS[:-1], (0.9, 0.3))).T
WORDS = np.indices((6,)*5).reshape(5, -1).T
SPLINE_DIM = LC2Config().n_rho_interior+4
GAUGE = np.linalg.svd(np.eye(SPLINE_DIM)-1/SPLINE_DIM)[0][:, :-1]


def _modified(x, amplitude):
    return 0.9*x+0.3+amplitude*np.sin(1.5*x)


def _population(amplitude, order):
    nodes, quadrature = leggauss(order)
    actions = np.repeat(WORDS, order, axis=0)
    w = np.tile(quadrature/2/len(WORDS), len(WORDS))
    states = np.empty((6, len(w)))
    states[0] = np.tile(0.65*nodes, len(WORDS))
    for i, a in enumerate(actions.T):
        x = states[i]
        states[i+1] = np.where(a == 5, _modified(x, amplitude), G[a]*x+D[a])
    m = _signal(states)
    var = float(np.mean((m*m)@w)-np.mean(m@w)**2+ORACLE_MEASUREMENT_SD**2)
    u_grid = np.linspace(states.min(), states.max(), 1201)
    m_grid = _signal(u_grid)
    inner = np.quantile(m, np.linspace(0, 1, SPLINE_DIM-2)[1:-1])
    knots = np.r_[[m_grid[0]]*4, inner, [m_grid[-1]]*4]
    basis = BSpline.design_matrix(m_grid, knots, 3).toarray() @ GAUGE
    step = (u_grid[-1]-u_grid[0])/(len(u_grid)-1)
    first = u_grid[0]
    initial_hi, initial_w = _interp_indices(m_grid, m[0])
    adj_template = np.zeros((6, len(w)))
    states = None
    return m, var, actions.T, w, m_grid, basis, step, first, initial_hi, initial_w, adj_template


def _interp_indices(grid, vals):
    hi = np.searchsorted(grid, vals).clip(1, len(grid)-1)
    frac = (vals-grid[hi-1])/(grid[hi]-grid[hi-1])
    return hi, frac


def _interpolate(vals, ix, frac):
    return vals[ix-1]+frac*(vals[ix]-vals[ix-1])


def _accumulate(ix, frac, coeff, length):
    return (np.bincount(ix-1, (1-frac)*coeff, minlength=length)+
            np.bincount(ix, frac*coeff, minlength=length))


def _chart(theta, basis, step, first):
    density = np.exp(basis@theta)
    h = np.r_[first, first+(step/2)*np.cumsum(density[:-1]+density[1:])]
    density_grad = density[:, None]*basis
    jac = np.vstack((np.zeros(len(theta)), (step/2)*np.cumsum(density_grad[:-1]+density_grad[1:], axis=0)))
    return h, jac


def _risk(data, params, fixed_h=None):
    m, var, a, w, m_grid, basis, step, first, initial_hi, initial_w, template = data
    chart_free = fixed_h is None
    g, d = np.exp(params[:6]), params[6:12]
    c = None if chart_free else params[12:].reshape(2, 6)
    if chart_free:
        h, h_jac = _chart(params[12:], basis, step, first)
        grad_h = np.zeros(len(h))
    else:
        h, center, scale = fixed_h
    z = template.copy()
    z[0] = _interpolate(h, initial_hi, initial_w)
    t = np.empty_like(a, dtype=float) if c is not None else None
    adj = template.copy()
    loss = 0.0
    for i, action in enumerate(a):
        z[i+1] = g[action]*z[i]+d[action]
        if c is not None:
            t[i] = np.tanh((z[i]-center)/scale)
            z[i+1] += (c[0, action]+c[1, action]*t[i])*t[i]**2
        ix, frac = _interp_indices(h, z[i+1])
        r = _interpolate(m_grid, ix, frac)-m[i+1]
        weighted = w*r
        loss += weighted@r
        adj[i+1] = 2*weighted*(m_grid[ix]-m_grid[ix-1])/(h[ix]-h[ix-1])
        if chart_free:
            grad_h -= _accumulate(ix, frac, adj[i+1], len(h))
    grad = np.zeros_like(params)
    for i in range(len(a)-1, -1, -1):
        action, v = a[i], adj[i+1]
        grad[:6] += np.bincount(action, v*g[action]*z[i], minlength=6)
        grad[6:12] += np.bincount(action, v, minlength=6)
        local = g[action]
        if c is not None:
            f = t[i]
            grad[12:18] += np.bincount(action, v*f*f, minlength=6)
            grad[18:24] += np.bincount(action, v*f*f*f, minlength=6)
            local = local+(2*c[0, action]*f+3*c[1, action]*f*f)*(1-f*f)/scale
        adj[i] += v*local
    if chart_free:
        grad_h += _accumulate(initial_hi, initial_w, adj[0], len(h))
        grad[12:] = grad_h @ h_jac
    return loss/(6*var), grad/(6*var)


def _contrast(amplitude, order, warm=None):
    data = _population(amplitude, order)
    m, var, _, w, m_grid, basis, step, first, *_ = data
    init = np.r_[np.log(G), D, np.zeros(SPLINE_DIM-1)] if warm is None else warm
    def risk(p):
        return _risk(data, p)

    # The affine generators and chart directions have strongly different curvature.
    shifts = 1e-4*np.eye(len(init))
    hessian = np.column_stack([(risk(init+s)[1]-risk(init-s)[1])/(2e-4) for s in shifts])
    eig, vec = np.linalg.eigh((hessian+hessian.T)/2)
    scale_p = 1/np.sqrt(np.maximum(np.sum(vec*vec*np.abs(eig), axis=1), eig[-1]*1e-4))
    n = SPLINE_DIM-1
    bounds = [(np.log(0.3), np.log(2.5))]*6+[(None, None)]*6+[(-3, 3)]*n
    scaled_bounds = [(None if lo is None else (lo-i)/s, None if hi is None else (hi-i)/s)
                     for (lo, hi), i, s in zip(bounds, init, scale_p, strict=True)]

    def scaled(p):
        val, grad = risk(init+p*scale_p)
        return val, grad*scale_p

    options = {"gtol": 7e-7, "ftol": 1e-9, "maxiter": 180, "maxcor": len(init)}
    affine = minimize(scaled, np.zeros(len(init)), jac=True, method="L-BFGS-B", options=options, bounds=scaled_bounds)
    affine.x = init+affine.x*scale_p
    h, _ = _chart(affine.x[12:], basis, step, first)
    z = np.interp(m, m_grid, h)
    center = float(np.mean(z@w))
    scale = float(np.sqrt(np.mean((z*z)@w)-center*center))
    alt = minimize(lambda p: _risk(data, p, (h, center, scale)), np.r_[affine.x[:12], np.zeros(12)],
                   jac=True, method="L-BFGS-B", options=options, bounds=[(np.log(0.3), np.log(2.5))]*6+[(None, None)]*18)
    return {"amplitude": amplitude, "global_min_derivative": 0.9-1.5*amplitude,
            "affine_nmse": float(affine.fun), "nonlinear_nmse": float(alt.fun), "delta": float(affine.fun-alt.fun),
            "measured_state_variance": var, "initializer_nodes": order,
            "affine_converged": bool(affine.success), "nonlinear_converged": bool(alt.success),
            "affine_nfev": affine.nfev+2*len(init), "nonlinear_nfev": alt.nfev,
            "affine_message": str(affine.message), "nonlinear_message": str(alt.message)}, affine.x


def _gate(amplitude):
    def step(spec, u, actions):
        out = step_canonical_state(spec, u, actions)
        use = spec.action_perm[actions] == 5
        out[use] = _modified(u[use], amplitude)
        return out

    rows = []
    for root in GATE_ROOTS:
        bundle = build_world_bundle(root, CONFIRMATION_WORLD)
        arm = COJEPALearner(enable_stage2=False, seed=LEARNER_SEED)
        batch = sample_with_state_step(bundle.spec, 180, 5, np.random.default_rng(bundle.seeds["train"]),
                                       state_step=step).batch
        d = arm.fit(batch)
        rows.append({"root": root, "gate_passed": d.status == "APPROVED", "diagnostics": asdict(d)})
    return rows


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    meta = run_metadata("forensics", list(GATE_ROOTS), probe="f19_sow9_amplitude_grid.py")
    prior = json.loads(INPUT.read_text(encoding="utf-8"))
    ses = [w["arms"]["LC2"]["diagnostics"]["structure_delta"]["se"] for row in prior["roots"]
           for w in row["worlds"].values() if w["sigma"] == SIGMA and w["arms"]["LC2"]["diagnostics"]["structure_delta"]]
    se = float(np.quantile(ses, 0.90))
    start = process_time()
    results, params = {}, {}

    def run(a, order, seed):
        row, x = _contrast(a, order, seed)
        row["power"] = _power(row["delta"], se)
        row["reaches_target"] = row["power"] >= 0.8 and row["affine_converged"] and row["nonlinear_converged"]
        print(a, order, row["delta"], row["power"], row["affine_converged"], row["nonlinear_converged"], flush=True)
        return row, x

    prev = None
    for amplitude in COARSE:
        results[amplitude], params[amplitude] = run(amplitude, 5, prev)
        prev = params[amplitude]
    qualifying = [a for a, row in results.items() if row["reaches_target"]]
    if qualifying:
        first = min(qualifying)
        lower = max((a for a in COARSE if a < first), default=first)
        for i in range(round(100*lower)+1, round(100*first)):
            a = i/100
            results[a], params[a] = run(a, 5, params[lower])
    chosen_candidates = [a for a, row in results.items() if row["reaches_target"]]
    proposed = min(chosen_candidates) if chosen_candidates else None
    refined = []
    while proposed is not None:
        row, _ = run(proposed, 9, params[proposed])
        refined.append(row)
        if row["reaches_target"]:
            break
        proposed = min((a for a in chosen_candidates if a > proposed), default=None)
    if proposed is not None:
        prior_amp = max((a for a in results if a < proposed), default=None)
        if prior_amp is not None:
            row, _ = run(prior_amp, 9, params[prior_amp])
            refined.append(row)
            if row["reaches_target"]:
                proposed = prior_amp
    gate = _gate(proposed) if proposed is not None else []
    _publish(OUTPUT, json_compatible({"run": meta, "world": CONFIRMATION_WORLD,
        "method": "Numerically integrated finite-amplitude oracle population contrast: enumerate all 7776 action words; exact nonlinear recursion; Gaussian expected SSE at a known noiseless start. Optimize affine paths with a monotone spline chart, then tanh²/tanh³ paths on that fixed chart. Response noise cancels from the contrast and enters measured-state variance. No sample-trained LC2, no Taylor expansion.",
        "distinction": "This is an oracle-start population power calculation, not the actual LC2 fitted-measurement and noisy-initial-state risk. Optimizers are local, not globally certified.",
        "sensor_sigma": SIGMA, "measurement_sd": ORACLE_MEASUREMENT_SD, "cert_episodes": N_CERT,
        "se": se, "se_source": INPUT.relative_to(REPO).as_posix(), "se_root_world_count": len(ses),
        "se_source_sha256": hashlib.sha256(INPUT.read_bytes()).hexdigest(),
        "one_sided_alpha": LC2Config().alpha/2, "tau": LC2Config().structure_tolerance,
        "grid": [results[a] for a in sorted(results)], "quadrature_checks": refined, "smallest_amplitude": proposed,
        "gate": gate, "cpu_seconds": process_time()-start}))


if __name__ == "__main__":
    main()
