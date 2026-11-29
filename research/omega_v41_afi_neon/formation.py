"""Blind continuous formation, matched counterexample controls and held-out common structure."""
from hashlib import sha256
from time import process_time_ns

import numpy as np

from core import A, EYE, LAG, add_bias, solve
from world import BIRTH, birth_world

MODES = ("counter", "permuted", "unsupervised", "unconditional", "flat", "retain", "always_width")


def rows(obs, actions, times, mean, std):
    h = np.stack([obs[t-LAG+1:t+1] for t in times])
    return ((h - mean) / std).reshape(len(times), -1), actions[times], (obs[times+1] - mean) / std


def design(hist, action, axis=None):
    h = add_bias(hist)
    if axis is not None:
        h = np.c_[h, np.tanh(hist @ axis)]
    return (EYE[action, :, None] * h[:, None, :]).reshape(len(h), -1)


def direction(h, response, action):
    expanded = (EYE[action, :, None] * response[:, None, :]).reshape(len(h), -1)
    left, _, _ = np.linalg.svd(h.T @ expanded, full_matrices=False)
    return left[:, 0]


def propose(h, y, a, residual, mode, rng):
    if mode == "unsupervised":
        return np.linalg.svd(h, full_matrices=False)[2][0]
    if mode == "flat":
        r = rng.normal(size=h.shape[1])
        return r / np.linalg.norm(r)
    if mode == "permuted":
        shuffled = residual.copy()
        for action in range(A):
            ix = np.flatnonzero(a == action)
            shuffled[ix] = shuffled[rng.permutation(ix)]
        return direction(h, shuffled, a)
    return direction(h, y if mode == "unconditional" else residual, a)


def fit(h, a, y, base, axis):
    x = design(h, a, axis)
    center = base
    if axis is not None:
        center = np.pad(base.reshape(A, -1, y.shape[1]), ((0, 0), (0, 1), (0, 0))).reshape(x.shape[1], -1)
    return solve(x, y, 3.5, center)


def prediction(hist, a, mean, std, bias, axis):
    current = hist.copy()
    answer = []
    for action in a.T:
        x = ((current - mean) / std).reshape(len(hist), -1)
        value = design(x, action, axis) @ bias * std + mean
        answer.append(value)
        current = np.concatenate([current[:, 1:], value[:, None]], axis=1)
    return np.stack(answer, axis=1)


def independent(model, axis, panel, mean, std, scale):
    result = {}
    for name, (x, a, y) in panel.items():
        pred = prediction(x, a, mean, std, model, axis)
        result[name] = {"risk": float(np.mean((pred - y) ** 2) / scale),
                        "one_step": float(np.mean((pred[:, 0] - y[:, 0]) ** 2) / scale),
                        "prediction_sha256": sha256(pred.tobytes()).hexdigest(), "first_prediction": pred[0].tolist()}
    return result


def common_trial(obs, a, heldout, mean, std, scale, base, formation, x_archive):
    tick = process_time_ns()
    h, action, y = rows(obs, a, np.arange(LAG-1, 24), mean, std)
    h_src, a_src, y_src = (np.concatenate(v) for v in zip(*x_archive))
    active = [np.array(r["axis"]) for r in formation if r["accepted"]]
    selected, concentration = None, None
    if len(active) >= 2:
        x = np.stack(active)
        vals, vecs = np.linalg.eigh(x.T @ x)
        concentration = float(vals[-1] / vals.sum())
        if concentration > .73:
            selected = vecs[:, -1]
    pool = direction(h_src, y_src - design(h_src, a_src) @ base, a_src)
    covariance = np.linalg.svd(h_src, full_matrices=False)[2][0]
    spatial = []
    for cells in x_archive:
        xx, aa, yy = cells
        spatial.append(xx.T @ (yy - design(xx, aa) @ base))
    joint = np.linalg.svd(np.concatenate(spatial, axis=1), full_matrices=False)[0][:, 0]
    controls = {"formed_common": selected, "pooled": pool, "covariance": covariance,
                "joint_svd": joint, "flat": None}
    elapsed = process_time_ns() - tick
    out = {}
    for name, axis in controls.items():
        tick = process_time_ns()
        model = fit(h, action, y, base, axis)
        cpu = process_time_ns() - tick
        tick = process_time_ns()
        result = independent(model, axis, heldout, mean, std, scale)
        out[name] = {"risk": result, "cpu": cpu, "eval_cpu": process_time_ns() - tick,
                     "axis": None if axis is None else axis.tolist(), "coef": model.tolist()}
    return {"arms": out, "integrated": selected is not None, "concentration": concentration,
            "accepted_source_count": len(active), "structure_cpu": elapsed}


def outcome(root, regime):
    obs, acts, cut, panels, new_obs, new_a, heldout, env_cpu = birth_world(root, regime)
    tick = process_time_ns()
    mean, std = obs[:72].mean(axis=0), obs[:72].std(axis=0).clip(.04, None)
    scale = float(obs[:72].var(axis=0).mean().clip(.0025, None))
    h, a, y = rows(obs, acts, np.arange(LAG - 1, 72), mean, std)
    base = solve(design(h, a), y, 2.2)
    source_cpu = process_time_ns() - tick
    meetings = {k: [] for k in MODES}
    x_archive = []
    for start in range(72, 288, 36):
        rng_seed = np.random.SeedSequence([root, BIRTH.index(regime), start, 4104])
        tick = process_time_ns()
        fit_times, val_times = np.arange(start, start+24), np.arange(start+24, start+36)
        h, a, y = rows(obs, acts, fit_times, mean, std)
        ha, aa, ya = rows(obs, acts, val_times, mean, std)
        x_archive.append((h, a, y))
        retained = fit(h, a, y, base, None)
        error = y - design(h, a) @ base
        validation_base = design(ha, aa) @ retained
        trigger = float(np.mean(error ** 2)) > .115
        baseline_cpu = process_time_ns() - tick
        panel_index = int(np.searchsorted(cut, start+35, side="right") - 1)
        for name in MODES:
            rng = np.random.default_rng(rng_seed)
            tick = process_time_ns()
            mode = "unconditional" if name == "always_width" else name
            axis = None if name == "retain" else propose(h, y, a, error, mode, rng)
            candidate = retained if axis is None else fit(h, a, y, base, axis)
            validation_proposal = design(ha, aa, axis) @ candidate
            gains = float(np.mean((ya - validation_base) ** 2 - (ya - validation_proposal) ** 2))
            valid = axis is not None and trigger and gains > .018
            accepted = bool(valid or name == "always_width")
            deployed_axis, deployed = (axis, candidate) if accepted else (None, retained)
            work = process_time_ns() - tick + baseline_cpu
            tick = process_time_ns()
            risk = independent(deployed, deployed_axis, panels[panel_index], mean, std, scale)
            elapsed_eval = process_time_ns() - tick
            meetings[name].append({"start": start, "accepted": accepted, "validated": bool(valid), "trigger": trigger,
                                   "fit_times": fit_times.tolist(), "validation_times": val_times.tolist(),
                                   "validation_gain": gains, "risk": risk, "cpu": work, "eval_cpu": elapsed_eval,
                                   "axis": None if axis is None else axis.tolist(), "coef": deployed.tolist(),
                                   "params": int(candidate.size), "active_bytes": deployed.nbytes + (0 if deployed_axis is None else deployed_axis.nbytes),
                                   "proposal_role": name})
    for i in range(6):
        equated = [meetings[name][i] for name in ("counter", "permuted", "unsupervised", "unconditional", "flat")]
        for key in ("fit_times", "validation_times", "params", "trigger"):
            assert all(s[key] == equated[0][key] for s in equated)
    common = common_trial(new_obs, new_a, heldout, mean, std, scale, base, meetings["counter"], x_archive)
    to_list = lambda p: {name: [a.tolist() for a in data] for name, data in p.items()}
    return {"timeline": {"observations": obs.tolist(), "actions": acts.tolist(),
                         "true_boundaries_evaluator": cut, "panels_evaluator": [to_list(p) for p in panels],
                         "independent_obs": new_obs.tolist(), "independent_actions": new_a.tolist(),
                         "independent_panel_evaluator": to_list(heldout)},
            "source": {"base": base.tolist(), "mean": mean.tolist(), "scale": std.tolist(), "normalizer": scale},
            "arms": meetings, "common": common, "env_cpu": env_cpu, "source_cpu": source_cpu}


def battery(root):
    return {regime: outcome(root, regime) for regime in BIRTH}
