"""Observation-only hinge estimation, with explicit identifiability constraints."""
import numpy as np


def fit_hinge(u, y, noise, allow_shift=True):
    u, y = np.asarray(u), np.asarray(y)
    if len(u) < 12 or np.ptp(u) < .4:
        return None
    # Threshold is a free parameter, selected using fitting observations only.
    candidates = np.unique(np.quantile(u, np.linspace(.15, .75, 31))) if allow_shift else [0.]
    best = None
    for th in candidates:
        active, inactive = u > th+.05, u < th-.03
        if active.sum() < 5 or inactive.sum() < 3 or np.ptp(u[active]) < .2:
            continue
        phi = np.maximum(u-th, 0.)
        c = float(phi@y / (phi@phi+1e-8))
        if not .15 < c < 5.:
            continue
        mse = float(np.mean((y-c*phi)**2))
        before = float(np.mean(y*y))
        if before-mse < max(.003, .8*before):
            continue
        if float(np.mean(y[inactive]**2)) > max(.0036, 4*noise**2):
            continue
        if best is None or mse < best['mse']:
            best = dict(th=float(th), c=c, mse=mse, init_mse=before, active=int(active.sum()), inactive=int(inactive.sum()), free_parameters=2 if allow_shift else 1)
    return best


def fit_relation(x, y, noise, allow_shift=True):
    best = None
    for d in range(y.shape[1]):
        for k in range(x.shape[1]):
            for direction in (1., -1.):
                for sign in (1., -1.):
                    fit = fit_hinge(direction*x[:, k], sign*y[:, d], noise[d], allow_shift)
                    if fit is None:
                        continue
                    # Select by reduction over all output dimensions; no axis priority.
                    gain = fit['init_mse']-fit['mse']
                    if best is None or gain > best['gain']:
                        best = dict(k=k, d=d, s_dir=direction, th=fit['th'], c=sign*fit['c'], gain=gain,
                                    fit_active=fit['active'], fit_inactive=fit['inactive'], free_parameters=fit['free_parameters'])
    return best
