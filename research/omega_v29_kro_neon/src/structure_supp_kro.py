"""Supplementary knowledge-structure analysis at block 48 (CRG), with stronger nulls than the registered shuffle.

For each certified revision j, CV ridge R^2 of its output c_j F_j from:
  others  : features of the other certified revisions (registered statistic)
  random  : features of the same number of untrained, identity-seeded random revisions (same architecture, same inputs)
  backbone: the shared backbone representation z_base (60 dims) on the same replay transitions
Replay episodes split in halves (two-fold). The block-48 state is rebuilt and checked against the main run digest.
python structure_supp_kro.py > ../reports/structure_supp.json
"""
import gzip
import json
import sys

import numpy as np

import run_kro as R
from core_kro import Learner, Revision, seed_int, state_digest
from world_kro import OPEN


def cv_r2(X, Y, half):
    out = []
    for a, b in ((half, ~half), (~half, half)):
        Xa, Ya = X[a].reshape(-1, X.shape[-1]), Y[a].reshape(-1, Y.shape[-1])
        Xb, Yb = X[b].reshape(-1, X.shape[-1]), Y[b].reshape(-1, Y.shape[-1])
        xm, ym = Xa.mean(0), Ya.mean(0)
        W = np.linalg.solve((Xa - xm).T @ (Xa - xm) + 1e-2 * np.eye(X.shape[-1]), (Xa - xm).T @ (Ya - ym))
        ss = ((Yb - Yb.mean(0)) ** 2).sum()
        out.append(1 - (((Yb - ((Xb - xm) @ W + ym)) ** 2).sum()) / max(ss, 1e-12))
    return float(np.mean(out))


def root_job(root):
    with gzip.open(R.STUDY / "runs" / "kroMain001" / f"CRG__{root}.json.gz", "rt") as fh:
        d = json.load(fh)
    pre_tr, pre_va, post, tests, digest = R.make_data(root)
    m = Learner(root, "CRG")
    m.audit = R.make_audit()
    for b in range(OPEN):
        m.train_block(pre_tr[b]["obs"], pre_tr[b]["act"], pre_va[b]["obs"], pre_va[b]["act"])
    ok = state_digest(m) == d["pre"]["state"]
    keys = sorted(m.archive)
    if len(keys) < 2:
        return {"root": root, "state_ok": ok, "n": len(keys)}
    obs = np.concatenate([o for o, _ in m.replay]); act = np.concatenate([a for _, a in m.replay])
    out = m.predict(obs, act)
    tr = out["trace"]
    zb = out["zb"].data
    cache = m.eval_archive(tr)
    feats = {k: m.feat(cache[k]) for k in keys}
    E = tr.shape[0]
    half = np.arange(E) < E // 2
    rows = []
    for k in keys:
        Y = cache[k][0] * cache[k][2]
        others = np.concatenate([feats[j] for j in keys if j != k], -1)
        rnd = []
        for i in range(len(keys) - 1):
            r = Revision()
            r.reset(np.random.default_rng(seed_int("kro_struct_random", root, i)))
            r.p["FW"].data[:] = np.random.default_rng(seed_int("kro_struct_randomF", root, i)).normal(0, 0.3, size=(4, 12))
            rnd.append(m.feat(r.forward_np(tr, None)))
        rows.append({"key": list(k), "depth": m.archive[k].depth, "others": cv_r2(others, Y, half),
                     "random": cv_r2(np.concatenate(rnd, -1), Y, half), "backbone": cv_r2(zb, Y, half),
                     "out_rms": float(np.sqrt((Y ** 2).mean()))})
    return {"root": root, "state_ok": ok, "n": len(keys), "rows": rows}


def main():
    res = [root_job(r) for r in R.CONTRACT["roots"]["main_dev"]]
    valid = [x for x in res if x.get("rows")]
    agg = {}
    for k in ("others", "random", "backbone"):
        agg[k] = float(np.mean([np.mean([r[k] for r in x["rows"]]) for x in valid]))
    diff = [np.mean([r["others"] - r["random"] for r in x["rows"]]) for x in valid]
    from analyze_kro import summary
    json.dump({"all_states_ok": all(x["state_ok"] for x in res), "mean_r2": agg,
               "others_minus_random": summary(diff),
               "backbone_minus_others": summary([np.mean([r["backbone"] - r["others"] for r in x["rows"]]) for x in valid]),
               "roots": res}, sys.stdout, indent=1, default=float)


if __name__ == "__main__":
    main()
