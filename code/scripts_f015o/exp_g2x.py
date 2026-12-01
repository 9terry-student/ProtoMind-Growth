"""EXPLORATORY G2-X: structural-residual test after a JOINT polish of the greedy closed-form fit (lcn1.ncell.polish), on
the worlds of the reported G-PR3-2 roots 988921-988930 (no neural training, no optimizer steps): false spawn on f4c and
spawn on f4, with and without polish."""
import numpy as np
from worlds_g2 import G2World
from lcn1 import ncell as N


def run(job):
    root = job["root"]; W = G2World(root); lib = []
    for f in ("f1", "f2", "f3"):
        X, A, y = W.data(f, 4, 0); fe = N.closed_form_search(X, y, lib); lib += [(t, v) for t, v, s, i in fe if i is None]
    out = dict(id=job["id"], root=root)
    for f in ("f4", "f4c"):
        X, A, y = W.data(f, 16, 0); fe = N.closed_form_search(X, y, lib); fp = N.polish(X, y, fe)
        g0 = N.rf_cv_gain(N.windows(X), N.residual(X, y, fe), seed=root); g1 = N.rf_cv_gain(N.windows(X), N.residual(X, y, fp), seed=root)
        out[f] = dict(gain_greedy=g0, gain_polished=g1, spawn_greedy=bool(g0 < -np.log(1.1)), spawn_polished=bool(g1 < -np.log(1.1)),
                      resid_var_greedy=float(N.residual(X, y, fe).var()), resid_var_polished=float(N.residual(X, y, fp).var()))
    return out


def jobs():
    return [dict(id=f"g2x_{r}", root=r, cap_s=600) for r in range(988921, 988931)]
