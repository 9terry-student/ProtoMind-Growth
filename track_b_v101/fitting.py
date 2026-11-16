"""Observation-only hinge estimation, with explicit identifiability constraints."""
import numpy as np


def fit_hinge(u, y, noise, allow_shift=True):
    u, y = np.asarray(u), np.asarray(y)
    if len(u) < 12 or np.ptp(u) < .4:
        return None
    # Threshold is a free parameter, selected using fitting observations only.
    candidates = np.unique(np.quantile(u, np.linspace(.15, .75, 31))) if allow_shift else [0.]
    th = np.asarray(candidates)
    active, inactive = u[:,None] > th+.05, u[:,None] < th-.03
    na, ni = active.sum(axis=0), inactive.sum(axis=0)
    spread = np.max(np.where(active,u[:,None],-np.inf),axis=0)-np.min(np.where(active,u[:,None],np.inf),axis=0)
    phi = np.maximum(u[:,None]-th,0.)
    c = (phi.T@y)/(np.sum(phi*phi,axis=0)+1e-8)
    mse = np.mean((y[:,None]-phi*c)**2,axis=0)
    before = float(np.mean(y*y))
    inact_mse = np.sum(inactive*y[:,None]**2,axis=0)/np.maximum(ni,1)
    valid = (na>=5)&(ni>=3)&(spread>=.2)&(c>.15)&(c<5.)&(before-mse>=max(.003,.8*before))&(inact_mse<=max(.0036,4*noise**2))
    if not valid.any():
        return None
    i=int(np.argmin(np.where(valid,mse,np.inf)))
    return dict(th=float(th[i]),c=float(c[i]),mse=float(mse[i]),init_mse=before,
                active=int(na[i]),inactive=int(ni[i]),free_parameters=2 if allow_shift else 1)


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
