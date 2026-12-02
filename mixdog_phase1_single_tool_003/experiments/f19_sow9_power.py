"""Analytic local population power for SOW-9; no worlds or learners are fitted."""

from mixdog_phase1_single_tool_003.experiments.run_lc2 import REPO, RESULTS, _publish

import argparse
import hashlib
import json
from pathlib import Path
from time import process_time

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import BSpline
from scipy.optimize import brentq
from scipy.stats import nct, t

from mixdog_phase1_single_tool.eval.scalar_worlds import BASE_GENERATORS, _sensory_features_raw_s
from mixdog_phase1_single_tool_003.core.lc2 import LC2Config
from mixdog_phase1_single_tool_003.eval.lc2_worlds import SOW9_AMPLITUDE

SIGMA = 0.01
N_CERT = 36
HORIZON = 5
ORACLE_MEASUREMENT_SD = SIGMA*np.sqrt(1+0.25**2)


def _signal(u):
    return _sensory_features_raw_s("SOW-1", u)[0]


def _population(amplitude, quadrature_order):
    g, d = np.asarray((*BASE_GENERATORS[:-1], (0.9, 0.3))).T
    words = np.indices((len(g),)*HORIZON).reshape(HORIZON, -1).T
    nodes, weights = leggauss(quadrature_order)
    u = np.empty((len(words), len(nodes), HORIZON+1))
    u0 = np.empty_like(u)
    u[:, :, 0] = u0[:, :, 0] = nodes*0.65
    for i, a in enumerate(words.T):
        x, base = u[:, :, i], u0[:, :, i]
        u[:, :, i+1] = g[a, None]*x+d[a, None]+amplitude*(a[:, None] == 5)*np.sin(1.5*x)
        u0[:, :, i+1] = g[a, None]*base+d[a, None]

    w = weights/2/len(words)
    mean = lambda x: float(np.einsum("ent,n->", x, w)/(HORIZON+1))
    sig = _signal(u)
    var_measurement = mean(sig**2)-mean(sig)**2+ORACLE_MEASUREMENT_SD**2
    center = mean(u0)
    scale = np.sqrt(mean(u0**2)-center*center)
    q = LC2Config().n_rho_interior
    m0 = _signal(u0).ravel()
    sorted_ix = np.argsort(m0)
    mass = np.broadcast_to(w[None, :, None]/(HORIZON+1), u0.shape).ravel()[sorted_ix]
    inner = np.interp(np.linspace(0, 1, q+2)[1:-1], mass.cumsum(), m0[sorted_ix])
    knots = np.r_[[m0.min()]*4, inner, [m0.max()]*4]
    grid = np.linspace(u0.min(), u0.max(), 4001)
    spl = BSpline.design_matrix(_signal(grid).clip(knots[0], knots[-1]), knots, 3).toarray()
    spline = cumulative_trapezoid(spl, grid, axis=0, initial=0)
    basis = np.linalg.svd(np.eye(q+4)-1/(q+4))[0][:, :-1]
    spline = spline @ basis

    def jac_blocks():
        for j in range(0, len(words), 256):
            a = words[j:j+256]
            state = u0[j:j+256]
            n, width, ts = state.shape
            chart = np.stack([np.interp(state, grid, s) for s in spline.T], axis=-1)
            modes = np.zeros((n, width, ts, 12+q+3+12+1))
            pg = np.ones_like(state)
            for v, action in enumerate(a.T):
                prior = state[:, :, v]
                direction = modes[:, :, v+1]
                direction[:] = g[action, None, None]*modes[:, :, v]
                ix = np.arange(n)
                direction[ix, :, action] += prior
                direction[ix, :, action+6] += 1
                direction[:, :, 12:12+q+3] += g[action, None, None]*chart[:, :, v]-chart[:, :, v+1]
                tf = np.tanh((prior-center)/scale)
                direction[ix, :, 12+q+3+action] += tf**2
                direction[ix, :, 18+q+3+action] += tf**3
                direction[:, :, -1] += (action[:, None] == 5)*np.sin(1.5*prior)
                pg[:, :, v+1] = g[action, None]*pg[:, :, v]
            derivative = 1+0.25*(1-np.tanh(state)**2)
            modes *= derivative[..., None]
            pg *= derivative
            projected = np.einsum("entp,ent->enp", modes, pg)/np.sum(pg**2, axis=-1)[..., None]
            yield modes-pg[..., None]*projected[..., None, :]

    n_aff = 12+q+3
    gram = np.zeros((n_aff+13, n_aff+13))
    for block in jac_blocks():
        weighted = (block*np.sqrt(w[None, :, None, None])).reshape(-1, gram.shape[0])
        gram += weighted.T @ weighted
    b = np.linalg.pinv(gram[:n_aff, :n_aff], hermitian=True) @ gram[:n_aff, -1]
    nln = slice(n_aff, -1)
    op_to_nl = np.linalg.pinv(gram[:12, :12], hermitian=True) @ gram[:12, nln]
    alt_gram = gram[nln, nln]-gram[nln, :12] @ op_to_nl
    added_score = gram[nln, -1]-gram[nln, :n_aff] @ b
    c = np.linalg.pinv(alt_gram, hermitian=True) @ added_score
    delta = float(amplitude**2*(added_score @ c)/(HORIZON+1)/var_measurement)

    expected2 = 0.0
    mean_expected = 0.0
    noise_var = 0.0
    for x in jac_blocks():
        residual = amplitude*(x[..., -1]-x[..., :n_aff] @ b)
        difference = amplitude*(x[..., nln] @ c-x[..., :12] @ (op_to_nl @ c))
        expected = (2*residual*difference-difference**2).mean(axis=2)/var_measurement
        mean_expected += float(np.einsum("en,n->", expected, w))
        expected2 += float(np.einsum("en,n->", expected**2, w))
        noise_var += float(np.einsum("ent,n->", difference**2, w))
    noise_var *= 4*ORACLE_MEASUREMENT_SD**2/((HORIZON+1)*var_measurement)**2
    if not np.isclose(delta, mean_expected, atol=1e-12, rtol=1e-7):
        raise ArithmeticError("Population normal equations disagree with integrated episode contrast")
    return {"delta": delta, "var_measured_state": var_measurement,
            "proxy_cert_se": float(np.sqrt((expected2-delta**2+noise_var)/N_CERT)),
            "quadrature_nodes": quadrature_order, "action_words": len(words)}


def _power(delta, se):
    tau = LC2Config().structure_tolerance
    return float(nct.sf(t.ppf(0.975, N_CERT-1), N_CERT-1, (delta-tau)/se))


def _dev_se(path, delta):
    rows = json.loads(path.read_text(encoding="utf-8"))["roots"]
    groups = {}
    for row in rows:
        for name, w in row["worlds"].items():
            d = w["arms"]["LC2"]["diagnostics"]["structure_delta"]
            if w["sigma"] == SIGMA and d and d["se"] > 0:
                groups.setdefault(name, []).append(d["se"])
    values = [v for group in groups.values() for v in group]
    p90 = float(np.quantile(values, 0.90))
    target_delta = brentq(lambda x: _power(x, p90)-0.8, LC2Config().structure_tolerance,
                          LC2Config().structure_tolerance+10*p90)
    amplitude = SOW9_AMPLITUDE*np.sqrt(target_delta/delta)
    return {
        "artifact": path.relative_to(REPO).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "per_world": {name: {"n": len(v), "median_se": float(np.median(v)), "max_se": max(v),
                             "power_at_median": _power(delta, float(np.median(v)))} for name, v in groups.items()},
        "pooled_median_se": float(np.median(values)), "pooled_p90_se": p90, "n": len(values),
        "power_at_pooled_median_se": _power(delta, float(np.median(values))), "power_at_p90_se": _power(delta, p90),
        "amplitude_for_80pct_power_at_p90_se": float(amplitude),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-results", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    out = RESULTS / "lc2_devtune_v2_fix_sow9_power_analytic.json"
    if out.exists():
        parser.error(f"Refusing to overwrite {out}")
    start = process_time()
    pop = _population(SOW9_AMPLITUDE, 24)
    report = {
        "analysis": "Deterministic local population projection at amplitude zero; delta is the leading amplitude-squared term. Profile out the episode initial-state tangent; fit affine plus spline chart tangents, then the tanh²/tanh³ alternative on the same chart.",
        "measurement": "Oracle nuisance-cancelled SOW-1 g1 channel, not learned B2. Denominator is exact quadrature of Var(g1(u)) at the actual amplitude plus Gaussian sensor variance. Under the linearized model, common projected white-noise energy cancels in mean Delta.",
        "limitations": "Finite-amplitude higher orders, learned measurement, finite fit effects and chart misspecification are not identified by the sensor sigma. Amplitude proposal holds empirical SE fixed and uses locally quadratic signal scaling.",
        "amplitude": SOW9_AMPLITUDE, "sensor_sigma": SIGMA, "measurement_noise_sd": ORACLE_MEASUREMENT_SD,
        **pop, "power_at_proxy_se": _power(pop["delta"], pop["proxy_cert_se"]), "cert_episodes": N_CERT,
        "dev_same_sigma": [_dev_se((REPO / p).resolve(), pop["delta"]) for p in args.dev_results],
        "source_sha256": {s.relative_to(REPO).as_posix(): hashlib.sha256(s.read_bytes()).hexdigest()
                          for s in (Path(__file__).resolve(), REPO / "mixdog_phase1_single_tool_003/eval/lc2_worlds.py",
                                    REPO / "mixdog_phase1_single_tool_003/core/lc2.py",
                                    REPO / "mixdog_phase1_single_tool/eval/scalar_worlds.py")},
        "cpu_seconds": process_time()-start,
    }
    _publish(out, report)
    print({k: report[k] for k in ("delta", "proxy_cert_se", "power_at_proxy_se")}, flush=True)


if __name__ == "__main__":
    main()
