"""P1ST-004 post-hoc exploratory analysis of the unsealed KILL-TR worlds. No verdict.

KILL-TR closed as not established (main and follow-up INCONCLUSIVE). The opened generator makes
every operation of a lifetime w*A + (1-w)*B for two lifetime-specific responses, i.e. the
operations lie on a one-dimensional affine family. On the already-run lifetimes
(2400330-2400353, 2400400-2400423) this script measures
  1. the accuracy of the stored knowledge (PCHIP on 33 exact samples) per family, and
  2. the queries needed by SPAN: it infers the dimension r of the affine span of its own old
     operations from their exact samples and fits only the r span coordinates of a new operation.
     SPAN-LIB evaluates the span with the learned library; SPAN-EXACT with the exact old
     operations (EVALUATOR_ONLY oracle condition).
G-GEN / L-KNOW Q values at EPS are read from the recorded KILL-TR outputs for pairing.

Usage (repo root): python -B <this>
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np

import blind_tool_worlds as world
from kill_tr_tool_knowledge_reuse import EPS, EVAL, K_GRID, X_OLD, LibOp, q_needed, rmse

RANK_TOL = 1e-6
SEEDS = list(range(2400330, 2400354)) + list(range(2400400, 2400424))
OUTPUTS = ("kill_tr_main_output.txt", "kill_tr_followup_output.txt")


def recorded_q():
    q, seed = {}, None
    for name in OUTPUTS:
        with open(os.path.join(HERE, name), encoding="utf-16") as fh:  # PowerShell `*>` output
            for line in fh:
                head = line.split(maxsplit=1)
                if head and head[0].isdigit():
                    seed = int(head[0])
                    q[seed] = []
                elif line.startswith("  new"):
                    q[seed].append(json.loads(line[line.index("{"):line.index("}") + 1]))
    return q


def span_basis(fns):
    """Affine span of the old operations from their exact grid samples: rank r and a map
    x -> (mean operation, r span directions) evaluated through `fns`."""
    Y = np.column_stack([f(X_OLD) for f in fns])
    s, Vt = np.linalg.svd(Y - Y.mean(1, keepdims=True), full_matrices=False)[1:]
    r = int(np.sum(s > RANK_TOL * s[0]))
    W = Vt[:r].T / s[:r]

    def basis(x):
        M = np.column_stack([f(x) for f in fns])
        mean = M.mean(1)
        return mean, (M - mean[:, None]) @ W

    return r, basis


def span_q(basis, b, truth):
    curve = []
    for k in K_GRID:
        xq = np.linspace(0.0, 1.0, k)
        m, D = basis(xq)
        c = np.linalg.lstsq(D, np.asarray(b(xq), dtype=float) - m, rcond=None)[0]
        mE, DE = basis(EVAL)
        curve.append((rmse(np.clip(mE + DE @ c, 0.0, 1.0), truth), "", ""))
    return q_needed(curve, EPS)


def main():
    t0 = time.process_time()
    rec = recorded_q()
    rows = []
    for seed in SEEDS:
        life = world.make_lifetime(seed)
        exact = list(life["old"])
        lib = [LibOp(f"m{i}", np.asarray(f(X_OLD), dtype=float)) for i, f in enumerate(exact)]
        lib_err = [rmse(m(EVAL), np.asarray(f(EVAL), dtype=float)) for m, f in zip(lib, exact)]
        r_lib, basis_lib = span_basis(lib)
        r_exact, basis_exact = span_basis(exact)
        for j, b in enumerate(life["new"]):
            truth = np.asarray(b(EVAL), dtype=float)
            rows.append({"seed": seed, "family": life["family"], "r": r_lib, "r_exact": r_exact,
                         "lib_err_max": max(lib_err), "gen": rec[seed][j]["gen"], "know": rec[seed][j]["know"],
                         "span_lib": span_q(basis_lib, b, truth), "span_exact": span_q(basis_exact, b, truth)})
    for fam in sorted({r["family"] for r in rows}):
        sub = [r for r in rows if r["family"] == fam]
        out = {"lifetimes": len(sub) // 4, "ops": len(sub),
               "rank_counts": {str(v): sum(r["r"] == v for r in sub) // 4 for v in sorted({r["r"] for r in sub})},
               "lib_rmse_max_median": float(np.median([r["lib_err_max"] for r in sub]))}
        for a in ("gen", "know", "span_lib", "span_exact"):
            q = np.array([r[a] for r in sub], dtype=float)
            out[a] = {"median_Q": float(np.median(q)), "censored": float(np.mean(np.isinf(q)))}
        out["span_lib_lt_know"] = sum(r["span_lib"] < r["know"] for r in sub)
        out["span_lib_gt_know"] = sum(r["span_lib"] > r["know"] for r in sub)
        print(fam, json.dumps(out))
    print(f"cpu_s={time.process_time() - t0:.2f}")


if __name__ == "__main__":
    main()