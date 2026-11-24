"""Isolated pre-execution expressibility diagnostic (Section 4).

Measures the exact oracle minimum Bayes-excess Brier on the 16 sealed holdout contexts
(fitting ONLY on the 48 live contexts' exact probabilities) for:
  1. Best subset mask of order <= 2 (FIX-A grammar)
  2. Best subset mask of order <= 3 (FIX-BIG-A grammar)
  3. Greedy raw-sensor decision tree depth <= 4 (TREE-A grammar)
  4. Depth <= 3 tree with raw sensors + derived role-0/1 binary concepts (GROW+REUSE grammar)
"""
import itertools
import json
from pathlib import Path
import numpy as np

from .world import RepresentationWorld, int_to_bits


def best_subset_holdout_exb(true_grid, live_ctx, sealed_ctx, action, max_order, k=6):
    bits = np.array([int_to_bits(c, k) for c in range(1 << k)], dtype=np.int32)
    y_live = np.array([true_grid[c][action] for c in live_ctx], dtype=np.float64)
    y_seal = np.array([true_grid[c][action] for c in sealed_ctx], dtype=np.float64)
    best = 1.0
    for d in range(max_order + 1):
        for mask in itertools.combinations(range(k), d):
            groups = {}
            for idx_i, c in enumerate(live_ctx):
                key = tuple(int(bits[c, s]) for s in mask)
                groups.setdefault(key, []).append(y_live[idx_i])
            means = {key: float(np.mean(vals)) for key, vals in groups.items()}
            preds = np.array(
                [means.get(tuple(int(bits[c, s]) for s in mask), 0.5) for c in sealed_ctx],
                dtype=np.float64,
            )
            exb = float(np.mean((preds - y_seal) ** 2))
            if exb < best:
                best = exb
    return best


def greedy_tree_holdout_exb(feat_mat, y_all, live_ctx, sealed_ctx, max_depth=4):
    """Fit exact MSE-optimal greedy binary tree on live_ctx features, evaluate on sealed_ctx."""
    def fit(idxs, depth):
        vals = y_all[idxs]
        mean = float(np.mean(vals))
        var = float(np.var(vals))
        if depth >= max_depth or len(idxs) <= 2 or var < 1e-9:
            return ("leaf", mean)
        best_f = None
        best_sse = float(np.sum((vals - mean) ** 2))
        for f in range(feat_mat.shape[1]):
            col = feat_mat[idxs, f]
            l_idx = idxs[col == 0]
            r_idx = idxs[col == 1]
            if len(l_idx) == 0 or len(r_idx) == 0:
                continue
            sse = float(np.sum((y_all[l_idx] - np.mean(y_all[l_idx])) ** 2) + np.sum((y_all[r_idx] - np.mean(y_all[r_idx])) ** 2))
            if sse < best_sse - 1e-9:
                best_sse = sse
                best_f = f
        if best_f is None:
            return ("leaf", mean)
        col = feat_mat[idxs, best_f]
        return ("node", best_f, fit(idxs[col == 0], depth + 1), fit(idxs[col == 1], depth + 1))

    def predict_one(tree, row):
        if tree[0] == "leaf":
            return tree[1]
        _, f, left, right = tree
        return predict_one(right if row[f] else left, row)

    tree = fit(np.array(live_ctx, dtype=np.int32), 0)
    preds = np.array([predict_one(tree, feat_mat[c]) for c in sealed_ctx], dtype=np.float64)
    return float(np.mean((preds - y_all[sealed_ctx]) ** 2))


def run_expressibility_diagnostic(contract, prefix="fix8"):
    ws = contract["world_spec"]
    k = int(ws["n_sensors"])
    raw_feats = np.array([int_to_bits(c, k) for c in range(1 << k)], dtype=np.int32)
    report = {}
    for fam in contract["families"]:
        rows = []
        for idx in range(1, 3):
            w = RepresentationWorld.generate(fam, f"{prefix}-expr-{fam}-{idx:02d}", ws)
            tgrid = w.true_prob_grid(used_actions=None)
            live = w.live_contexts
            sealed = list(w.sealed_contexts)
            # Derived binary features from actions 0 and 1 (latent roles 0, 1)
            r0_act, r1_act = w.roles[0], w.roles[1]
            f0 = np.array([1 if tgrid[c][r0_act] >= 0.5 else 0 for c in range(1 << k)], dtype=np.int32)
            f1 = np.array([1 if tgrid[c][r1_act] >= 0.5 else 0 for c in range(1 << k)], dtype=np.int32)
            ext_feats = np.column_stack([raw_feats, f0, f1])

            for a in w.discoverable_actions():
                y_all = np.array([tgrid[c][a] for c in range(1 << k)], dtype=np.float64)
                e2 = best_subset_holdout_exb(tgrid, live, sealed, a, 2, k)
                e3 = best_subset_holdout_exb(tgrid, live, sealed, a, 3, k)
                et4 = greedy_tree_holdout_exb(raw_feats, y_all, live, sealed, max_depth=4)
                # For reuse: allow derived concepts of OTHER actions only (no self-leakage!)
                if a not in (r0_act, r1_act):
                    er3 = greedy_tree_holdout_exb(ext_feats, y_all, live, sealed, max_depth=3)
                else:
                    er3 = greedy_tree_holdout_exb(raw_feats, y_all, live, sealed, max_depth=3)
                rows.append((e2, e3, et4, er3))
        if rows:
            arr = np.array(rows)
            report[fam] = {
                "n_discoverable_actions": len(rows),
                "fix_order2_holdout_exb": float(np.mean(arr[:, 0])),
                "fix_order3_holdout_exb": float(np.mean(arr[:, 1])),
                "tree_raw_d4_holdout_exb": float(np.mean(arr[:, 2])),
                "grow_reuse_d3_holdout_exb": float(np.mean(arr[:, 3])),
            }
        else:
            report[fam] = {
                "n_discoverable_actions": 0,
                "fix_order2_holdout_exb": 0.0,
                "fix_order3_holdout_exb": 0.0,
                "tree_raw_d4_holdout_exb": 0.0,
                "grow_reuse_d3_holdout_exb": 0.0,
            }
    return report


if __name__ == "__main__":
    contract = json.loads((Path(__file__).resolve().parent / "contract.json").read_text(encoding="utf-8"))
    print(json.dumps(run_expressibility_diagnostic(contract), indent=2))
