"""Audit numerical stability and equal-CPU comparisons from AFI's frozen DEV logs."""
import argparse
from pathlib import Path

from runner import digest, put, read
from core import A, LAG
from main_study import prepare
import numpy as np


def eig_diagnostics(m):
    matrices = np.array([op.matrix for op in m.ops]) + m.delta
    lin = matrices[:, :-1, :]
    return float(max(np.linalg.norm(z, 2) for z in lin)), float(max(np.abs(np.linalg.eigvals(lin)).ravel()))


def audit(raw):
    out = {}
    for case, w in raw["dynamics"].items():
        trace = {k: np.asarray(v) for k, v in w["rows"].items()}
        rng = np.random.default_rng(0)
        m = prepare("functional", trace["source_obs"], trace["source_actions"], rng)
        baseline = eig_diagnostics(m)
        o, a = trace["target_obs"], trace["target_actions"]
        for n in range(2, 12):
            m.feed(o[n-LAG+1:n+1], a[n], o[n-LAG+2:n+2])
        m.adapt()
        norm, radius = eig_diagnostics(m)
        actual = w["arms"]["functional"]["risk"]["12"]["long"]["risk"]
        observed_at = {}
        for arm, r in w["arms"].items():
            cells = [(r["source_cpu"] + point["learning_cpu_cumulative"], int(step), point["unseen"]["risk"])
                     for step, point in r["risk"].items()]
            available = {str(b): [row for row in cells if row[0] <= b*10**6] for b in (25, 50, 100, 200)}
            observed_at[arm] = {b: max(seq, key=lambda r: r[1]) if seq else None for b, seq in available.items()}
        out[case] = {"zero": baseline, "few": [norm, radius], "long_12": actual, "matched_core_ms": observed_at}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    data = {}
    for f in sorted(a.run.glob("root-*.json.gz")):
        r = read(f)
        data[r["root"]] = audit(r)
    summary = {}
    for world in next(iter(data.values())):
        cells = [r[world] for r in data.values()]
        radius = np.array([r["few"][1] for r in cells])
        error = np.array([r["long_12"] for r in cells])
        unstable = radius > 1
        summary[world] = {"unstable": float(unstable.mean()), "radii_range": [float(radius.min()), float(radius.max())],
                          "norm_gt_one": float(np.mean([r["few"][0] > 1 for r in cells])),
                          "risk_if_unstable": float(error[unstable].mean()) if unstable.any() else None,
                          "risk_if_stable": float(error[~unstable].mean()) if (~unstable).any() else None,
                          "spearman_like": float(np.corrcoef(radius, np.log(np.maximum(error, .001)))[0,1])}
        limits = {}
        for arm in cells[0]["matched_core_ms"]:
            subsets = {}
            for b in cells[0]["matched_core_ms"][arm]:
                seq = [r["matched_core_ms"][arm][b] for r in cells if r["matched_core_ms"][arm][b] is not None]
                subsets[b] = {"n": len(seq), "mean_risk": float(np.mean([row[2] for row in seq])) if seq else None,
                              "mean_steps": float(np.mean([row[1] for row in seq])) if seq else None}
            limits[arm] = subsets
        summary[world]["matched_core"] = limits
    put(a.output, {"id": "afiProcessAudit001", "complete_sha256": digest(a.run/"COMPLETE.json"),
                   "read_only_roots": len(data), "summary": summary, "all_rows": data})


if __name__ == "__main__":
    main()
