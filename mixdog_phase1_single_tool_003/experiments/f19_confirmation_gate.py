"""Confirmation-world precheck: deterministic RMS integration and two frozen B2 gates only."""

from mixdog_phase1_single_tool_003.experiments.run_lc2 import _publish, output_path, run_metadata

import argparse
from dataclasses import asdict
from time import process_time

import numpy as np
from numpy.polynomial.legendre import leggauss

from mixdog_phase1_single_tool.core.co_jepa_acor import COJEPALearner
from mixdog_phase1_single_tool.eval.scalar_worlds import BASE_GENERATORS
from mixdog_phase1_single_tool_002.eval.ngv_eval import json_compatible
from mixdog_phase1_single_tool_003.core.lc2 import LEARNER_SEED
from mixdog_phase1_single_tool_003.eval.lc2_worlds import CONFIRMATION_WORLD, SOW9_AMPLITUDE, build_world_bundle


def analytic_rms():
    b, k = 0.65, 1.5
    v = b*b/3
    cov = -np.cos(k*b)/k + np.sin(k*b)/(b*k*k)
    initial = SOW9_AMPLITUDE*np.sqrt((1-np.sinc(2*k*b/np.pi))/2-cov*cov/v)/np.sqrt(v)
    u, w = leggauss(80)
    u, w = b*u[None, :], w/2
    moments = []
    for _ in range(5):
        f = np.sin(k*u)
        moments.append((np.stack((u, u*u, f, f*f, u*f)) @ w).mean(axis=1))
        u = np.concatenate([g*u+d for g, d in BASE_GENERATORS[:-1]] + [0.9*u+0.3+SOW9_AMPLITUDE*f])
    em, em2, ef, ef2, emf = np.mean(moments, axis=0)
    var = em2-em*em
    excess = ef2-ef*ef-(emf-em*ef)**2/var
    return {
        "amplitude": SOW9_AMPLITUDE,
        "initial_uniform_only_rms_over_sigma_u": float(initial),
        "pooled_action_source_rms_over_sigma_u": float(SOW9_AMPLITUDE*np.sqrt(excess/var)),
        "pooled_sigma_u": float(np.sqrt(var)),
        "method": "Best affine projection removes sine mean and covariance with u. Enumerate action words and integrate the initial uniform distribution by Gauss-Legendre quadrature, weighting source times 0–4 uniformly.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", type=int, nargs=2, required=True)
    args = parser.parse_args()
    metadata = run_metadata("forensics", args.roots, probe="f19_confirmation_gate.py")
    out = output_path("f19_confirmation_gate_nonreporting.json", mode="forensics")
    if out.exists():
        parser.error(f"Refusing to overwrite {out}")
    start = process_time()
    rms = analytic_rms()
    rows = []
    for root in args.roots:
        bundle = build_world_bundle(root, CONFIRMATION_WORLD)
        model = COJEPALearner(enable_stage2=False, seed=LEARNER_SEED)
        cpu = process_time()
        diag = model.fit(bundle.train.batch)
        rows.append({"root": root, "fit_cpu_seconds": process_time()-cpu,
                     "gate_pass": diag.status == "APPROVED", "diagnostics": asdict(diag)})
    _publish(out, json_compatible({"run": metadata, "world": CONFIRMATION_WORLD, "arm": "frozen_B2",
                                   "analytic_rms": rms, "roots": rows,
                                   "cpu_hours": (process_time()-start)/3600}))
    print([(r["root"], r["gate_pass"]) for r in rows], flush=True)


if __name__ == "__main__":
    main()
