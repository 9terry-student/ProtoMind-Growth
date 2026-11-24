"""Observation-only hinge estimation, with explicit identifiability constraints."""
import numpy as np


def fit_hinge_v101(u, y, noise, allow_shift=True):
    """Preserved v0.10.1 baseline hinge estimator."""
    u, y = np.asarray(u), np.asarray(y)
    if len(u) < 12 or np.ptp(u) < .4:
        return None
    candidates = np.unique(np.quantile(u, np.linspace(.15, .75, 31))) if allow_shift else [0.]
    th = np.asarray(candidates)
    active, inactive = u[:, None] > th + .05, u[:, None] < th - .03
    na, ni = active.sum(axis=0), inactive.sum(axis=0)
    spread = np.max(np.where(active, u[:, None], -np.inf), axis=0) - np.min(np.where(active, u[:, None], np.inf), axis=0)
    phi = np.maximum(u[:, None] - th, 0.)
    c = (phi.T @ y) / (np.sum(phi * phi, axis=0) + 1e-8)
    mse = np.mean((y[:, None] - phi * c) ** 2, axis=0)
    before = float(np.mean(y * y))
    inact_mse = np.sum(inactive * y[:, None] ** 2, axis=0) / np.maximum(ni, 1)
    valid = (na >= 5) & (ni >= 3) & (spread >= .2) & (c > .15) & (c < 5.) & (before - mse >= max(.003, .8 * before)) & (inact_mse <= max(.0036, 4 * noise ** 2))
    if not valid.any():
        return None
    i = int(np.argmin(np.where(valid, mse, np.inf)))
    return dict(th=float(th[i]), c=float(c[i]), mse=float(mse[i]), init_mse=before,
                active=int(na[i]), inactive=int(ni[i]), free_parameters=2 if allow_shift else 1)


def fit_relation_v101(x, y, noise, allow_shift=True):
    """Preserved v0.10.1 baseline relation estimator."""
    best = None
    for d in range(y.shape[1]):
        for k in range(x.shape[1]):
            for direction in (1., -1.):
                for sign in (1., -1.):
                    fit = fit_hinge_v101(direction * x[:, k], sign * y[:, d], noise[d], allow_shift)
                    if fit is None:
                        continue
                    gain = fit['init_mse'] - fit['mse']
                    if best is None or gain > best['gain']:
                        best = dict(k=k, d=d, s_dir=direction, th=fit['th'], c=sign * fit['c'], gain=gain,
                                    fit_active=fit['active'], fit_inactive=fit['inactive'], free_parameters=fit['free_parameters'])
    return best


def fit_hinge(u, y, noise, allow_shift=True):
    """Observation-only hinge estimator with analytical ramp-intercept and small-sample SNR identifiability."""
    u, y = np.asarray(u, dtype=np.float64), np.asarray(y, dtype=np.float64)
    n = len(u)
    if n < 5 or np.ptp(u) < 0.18:
        return None
    before = float(np.mean(y * y))
    noise_floor = float(max(0.025, noise))
    if before < max(0.0012, 1.8 * noise_floor ** 2):
        return None
    max_y = float(np.max(y))
    if max_y < max(0.085, 3.0 * noise_floor):
        return None

    # Require genuine inactive evidence (at least one observation near zero response)
    # Strictly prevents unidentifiable pure affine shifts where all responses are positive.
    near_zero_mask = np.abs(y) <= max(0.05, 1.9 * noise_floor)
    if not near_zero_mask.any():
        return None

    if allow_shift:
        q_cands = np.quantile(u, np.linspace(0.02, 0.90, 45))
        extra_cands = [-0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4]
        pos_idx = np.flatnonzero(y > max(0.05, 2.0 * noise_floor))
        if len(pos_idx) >= 2:
            u_pos = u[pos_idx]
            y_pos = y[pos_idx]
            if np.ptp(u_pos) >= 0.025:
                slope, intercept = np.polyfit(u_pos, y_pos, 1)
                if 0.48 < slope < 4.0:
                    th_lin = float(-intercept / slope)
                    if -0.52 <= th_lin <= 0.52:
                        extra_cands.append(th_lin)
            if len(pos_idx) <= 12:
                for i in range(len(pos_idx)):
                    for j in range(i + 1, len(pos_idx)):
                        du = u_pos[j] - u_pos[i]
                        dy = y_pos[j] - y_pos[i]
                        if abs(du) >= 0.025 and (dy / du) > 0.48:
                            c_sec = dy / du
                            th_sec = u_pos[i] - y_pos[i] / c_sec
                            if -0.52 <= th_sec <= 0.52:
                                extra_cands.append(float(th_sec))
        if near_zero_mask.any():
            max_inact_u = float(np.max(u[near_zero_mask]))
            if -0.52 <= max_inact_u <= 0.52:
                extra_cands.extend([max_inact_u, max_inact_u + 0.015, max_inact_u - 0.015])
        candidates = np.unique(np.clip(np.concatenate([q_cands, np.asarray(extra_cands)]), -0.52, 0.52))
    else:
        candidates = np.asarray([0.0])

    th = candidates[None, :]
    phi = np.maximum(u[:, None] - th, 0.0)
    active = u[:, None] > th + 0.02
    inactive = u[:, None] <= th + 0.005
    na = active.sum(axis=0)
    ni = inactive.sum(axis=0)

    denom = np.sum(phi * phi, axis=0)
    valid_denom = denom > 1e-6
    c = np.where(valid_denom, (phi.T @ y) / np.where(valid_denom, denom, 1.0), 0.0)
    res = y[:, None] - phi * c[None, :]
    mse = np.mean(res * res, axis=0)
    inact_mse = np.sum(inactive * (y[:, None] ** 2), axis=0) / np.maximum(ni, 1)
    act_mse = np.sum(active * (res ** 2), axis=0) / np.maximum(na, 1)

    spread = (
        np.max(np.where(active, u[:, None], -np.inf), axis=0)
        - np.min(np.where(active, u[:, None], np.inf), axis=0)
    )
    spread = np.where(na >= 2, spread, 0.0)

    std_support = (na >= 3) & (ni >= 2) & (spread >= min(0.075, 0.18 * np.ptp(u)))
    low_th_support = (na >= 5) & (ni >= 1) & (spread >= 0.22) & (act_mse <= max(0.0018, 2.0 * noise_floor ** 2))
    high_th_support = (
        (na >= 2)
        & (ni >= 4)
        & (spread >= 0.028)
        & (max_y >= max(0.095, 3.2 * noise_floor))
        & (inact_mse <= max(0.0012, 1.5 * noise_floor ** 2))
        & (act_mse <= max(0.0012, 1.5 * noise_floor ** 2))
    )
    support_ok = std_support | low_th_support | high_th_support

    valid = (
        support_ok
        & (c >= 0.48)
        & (c < 2.50)
        & (before - mse >= max(0.0011, 0.78 * before))
        & (inact_mse <= max(0.0028, 2.8 * noise_floor ** 2))
        & (act_mse <= max(0.0030, 3.0 * noise_floor ** 2))
    )
    if not valid.any():
        return None
    score = mse + 0.30 * inact_mse + 0.30 * act_mse
    i = int(np.argmin(np.where(valid, score, np.inf)))
    return dict(
        th=float(candidates[i]),
        c=float(c[i]),
        mse=float(mse[i]),
        init_mse=before,
        inact_mse=float(inact_mse[i]),
        act_mse=float(act_mse[i]),
        active=int(na[i]),
        inactive=int(ni[i]),
        spread=float(spread[i]),
        free_parameters=2 if allow_shift else 1,
    )


def fit_relation(x, y, noise, allow_shift=True):
    best = None
    for d in range(y.shape[1]):
        for k in range(x.shape[1]):
            for direction in (1.0, -1.0):
                for sign in (1.0, -1.0):
                    fit = fit_hinge(direction * x[:, k], sign * y[:, d], noise[d], allow_shift)
                    if fit is None:
                        continue
                    gain = fit['init_mse'] - fit['mse']
                    rel_gain = gain / max(fit['init_mse'], 1e-6)
                    score = gain * (rel_gain ** 2)
                    if best is None or score > best['score']:
                        best = dict(
                            k=k,
                            d=d,
                            s_dir=direction,
                            th=fit['th'],
                            c=sign * fit['c'],
                            gain=gain,
                            rel_gain=rel_gain,
                            score=score,
                            mse=fit['mse'],
                            init_mse=fit['init_mse'],
                            inact_mse=fit['inact_mse'],
                            act_mse=fit['act_mse'],
                            fit_active=fit['active'],
                            fit_inactive=fit['inactive'],
                            free_parameters=fit['free_parameters'],
                        )
    return best
