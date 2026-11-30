"""Measured CPU projection and descriptive matched-risk point from existing DEV files."""
import argparse
import json
from pathlib import Path

import numpy as np

from direct_run import STEPS, jwrite


def estimate(dev, comparison):
    report = json.loads(comparison.read_text(encoding="utf-8"))
    results = {}
    for env, cell in report["environments"].items():
        with np.load(dev / f"{env}.forecast.npz", allow_pickle=False) as z:
            old = json.loads(z["meta"].item())["calls"]
        baseline = 0.
        for name, timing in old.items():
            parts = name.split(".")
            if len(parts) == 4 and parts[2] in ("P", "R", "D") and parts[3] in ("adapt", "nodes"):
                baseline += timing["cpu_s"] / (3 if parts[3] == "nodes" else 1)
        reset = sum(timing["cpu_s"] for name, timing in cell["calls"].items() if name.endswith((".adapt", ".nodes")))
        points = {}
        for g in (2, 3):
            grid = f"G{g}"
            risks = cell["generations"][grid]["risk_by_T"]
            threshold = risks["P"][-1]
            point = dict(reference="P T24", target=threshold, P_rows_per_lane=g * 24,
                         P_chain_adapt_cpu_s=sum(old[f"G{i+1}.T24.P.adapt"]["cpu_s"] for i in range(g)),
                         matched={})
            for arm, recorded in (("D_concat", "D"), ("D_reset", "D_reset")):
                T = next((T for T, risk in zip(STEPS, risks[recorded]) if risk <= threshold), None)
                point["matched"][arm] = None
                if T is not None:
                    times, suffix = (old, ".D.adapt") if arm == "D_concat" else (cell["calls"], ".adapt")
                    point["matched"][arm] = dict(T=T, rows_per_lane=(g - 1) * 24 + T,
                                                 adapt_cpu_s=times[f"{grid}.T{T}{suffix}"]["cpu_s"])
            points[grid] = point
        results[env] = dict(per_Q1_env_cpu_s=baseline + reset, descriptive_operating_point=points)
    return dict(projection_model_cpu_s=2 * sum(row["per_Q1_env_cpu_s"] for row in results.values()),
                per_env=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", required=True, type=Path)
    parser.add_argument("--comparison", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    jwrite(args.out, estimate(args.dev, args.comparison))
