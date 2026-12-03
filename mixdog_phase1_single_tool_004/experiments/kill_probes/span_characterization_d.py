"""Post-unsealing span characterization (docs/05 §7.3; descriptive, not a gate).

For each target operation: least-squares fit on EVAL of a constant plus exactly six sibling operations;
statistic = residual RMSE / target std.
  D world  (blind_tool_worlds_d):  targets = the 16 task ops, predictors = the 6 preparation ops,
                                   structured lifetimes of the main run (2406000+j) and the follow-up (2407000+j).
  v4 world (blind_tool_worlds_v4): targets = the 4 new ops, predictors = the 6 old ops,
                                   structured lifetimes of the KILL-REP main run (2403000+j).
"""
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import blind_tool_worlds_d as world_d  # noqa: E402
import blind_tool_worlds_v4 as world_v4  # noqa: E402
import kill_rec_query_recovery as k  # noqa: E402
import kill_rep_response_bank as h  # noqa: E402


def residual_ratio(target, siblings):
    design = np.column_stack([np.ones(len(h.EVAL))] + siblings)
    coef = np.linalg.lstsq(design, target, rcond=None)[0]
    return float(np.sqrt(np.mean((target - design @ coef) ** 2)) / target.std())


def describe(label, values):
    v = np.asarray(values)
    q = np.quantile(v, [0.0, 0.25, 0.5, 0.75, 1.0])
    return (f"{label}: n={len(v)} min={q[0]:.2e} q25={q[1]:.2e} median={q[2]:.2e} q75={q[3]:.2e} max={q[4]:.2e} "
            f"frac<1e-3={np.mean(v < 1e-3):.3f} frac<1e-2={np.mean(v < 1e-2):.3f}")


def main():
    t0 = time.process_time()
    lines = [__doc__.strip(), ""]
    for tag, base in (("D main", k.MAIN_BASE), ("D follow-up", k.FOLLOW_BASE)):
        by_family, overall = {}, []
        for j in range(k.N_S):
            life = k.load(world_d, base + j)
            ev = [np.asarray(f(h.EVAL), dtype=np.float64) for f in life["ops"]]
            prep, tasks = ev[:k.N_PREP], ev[k.N_PREP:]
            ratios = [residual_ratio(t, prep) for t in tasks]
            by_family.setdefault(life["family"], []).extend(ratios)
            overall.extend(ratios)
        lines.append(describe(f"{tag} all (24 lifetimes x 16 tasks)", overall))
        lines += ["  " + describe(f"{fam}", vals) for fam, vals in sorted(by_family.items())]
    by_family, overall = {}, []
    for j in range(h.N_S):
        life = h.load(world_v4, h.MAIN_BASE + j)
        old = [np.asarray(f(h.EVAL), dtype=np.float64) for f in life["old"]]
        new = [np.asarray(f(h.EVAL), dtype=np.float64) for f in life["new"]]
        ratios = [residual_ratio(t, old) for t in new]
        by_family.setdefault(life["family"], []).extend(ratios)
        overall.extend(ratios)
    lines.append(describe("v4 main all (24 lifetimes x 4 new)", overall))
    lines += ["  " + describe(f"{fam}", vals) for fam, vals in sorted(by_family.items())]
    lines.append(f"cpu_s={time.process_time() - t0:.2f}")
    with open(os.path.join(HERE, "span_characterization_d_output.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
