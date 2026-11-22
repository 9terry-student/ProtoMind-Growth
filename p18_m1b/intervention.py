"""Prospective randomized matched blocks over numeric action traces."""
from __future__ import annotations

import itertools

import numpy as np
from scipy.stats import t


BLOCKS = 16
STEPS_PER_BLOCK = 12
ACTION_SCOPE = "IMMEDIATE_PROBE_VS_REFERENCE_IN_TESTED_ACTION_PATH_CONTEXT"


def choose_paths(core, record, state, locked_design):
    """Choose two model-disagreeing steering sequences before seeing outcomes."""
    mapping = {int(s): {int(d): item for d, item in by_dir.items()}
               for s, by_dir in locked_design["steering"].items()}
    usable = [s for s in core.raw_inputs(record) if len(mapping.get(s, {})) == 2]
    # Include independent nuisance axes when only one input is steerable.
    others = [s for s, directions in mapping.items() if s not in usable and len(directions) == 2]
    axes = (usable + others)[:2]
    if len(axes) != 2 or not usable:
        return None
    possibilities = []
    for bits in itertools.product((-1, 1), repeat=2):
        chosen = [mapping[s][d][0] for s, d in zip(axes, bits)]
        if len(set(chosen)) != 2:
            continue
        projected = list(state)
        # Evaluate the independently learned action-wise dynamics.
        for action in chosen:
            projected = [alpha * x + beta for x, (alpha, beta, _) in
                         zip(projected, locked_design["dynamics"][action])]
        val = core.predict_record(record, projected)
        possibilities.append((val, chosen))
    if len(possibilities) < 2:
        return None
    possibilities.sort()
    floor, ceiling = possibilities[0][0], possibilities[-1][0]
    low = [actions for value, actions in possibilities if value <= floor + 0.08]
    high = [actions for value, actions in possibilities if value >= ceiling - 0.08]
    return [low[int(core.rng.integers(len(low)))], high[int(core.rng.integers(len(high)))]]


def analyze(core, record, blocks, control, steering, *, dynamics=None):
    """Eligibility is insufficient until effect levels and steering contrast replicate."""
    target = record["target"]
    alpha = record["model"].get("decay_alpha", 1.0)
    support = {}
    errors, contrasts, start_gap, nuisance_gap, control_abs = [], [], [], [], []
    steering = {int(s): directions for s, directions in steering.items()}
    raw_inputs = core.raw_inputs(record)
    all_relevant = set(raw_inputs)
    natural_count = 0
    for block in blocks:
        per_route = []
        routes = (0, 1, "N") if "N:0" in block else (0, 1)
        for route in routes:
            treatment, reference = (block[f"{route}:{arm}"] for arm in (1, 0))
            left, right = treatment[-1], reference[-1]
            before, after = left["pre"], left["post"]
            cb, ca = right["pre"], right["post"]
            start_gap.append(max(abs(a - b) for a, b in zip(before, cb)))
            controlled = {s for s, directions in steering.items()
                          if any(a in [step["action"] for step in treatment[:-1]] for a, _ in directions.values())}
            others = [s for s in range(core.width) if s not in controlled]
            if others:
                projected = treatment[0]["pre"]
                if dynamics is not None:
                    for step in treatment[:-1]:
                        projected = [a * x + b for x, (a, b, _) in zip(projected, dynamics[step["action"]])]
                nuisance_gap.append(max(abs(projected[s] - before[s]) for s in others))
            effect = (after[target] - alpha * before[target]) - (ca[target] - alpha * cb[target])
            control_abs.append(abs(ca[target] - alpha * cb[target]))
            forecast = core.predict_record(record, before)
            errors.append((effect - forecast) ** 2)
            if route == "N":
                natural_count += 1
            else:
                per_route.append((forecast, effect))
            cell = core.cell(record, before)
            support.setdefault(cell, []).append({"effect": effect, "observed": [before[i] for i in raw_inputs]})
        p0, y0 = per_route[0]
        p1, y1 = per_route[1]
        # Select informative blocks solely by the locked forecasts, before outcomes.
        if abs(p1 - p0) >= 0.35:
            direction = 1 if p1 > p0 else -1
            contrasts.append(direction * (y1 - y0))
    n = len(contrasts)
    lower = None
    if n >= 8:
        mean = float(np.mean(contrasts))
        lower = float(mean - t.ppf(0.95, n - 1) * np.std(contrasts, ddof=1) / np.sqrt(n))
    confirmed = {}
    for cell, rows in support.items():
        values = [r["effect"] for r in rows]
        mean = float(np.mean(values))
        if len(values) >= 2 and abs(mean) >= 0.30 and all(v * mean >= 0.07 for v in values):
            obs = np.asarray([r["observed"] for r in rows])
            confirmed[cell] = {"n": len(rows), "sign": 1 if mean > 0 else -1,
                               "min": obs.min(axis=0).tolist(), "max": obs.max(axis=0).tolist(),
                               "min_signed_effect": float(min(abs(v) for v in values))}
    checks = {
        "matched_start_and_post_steer": bool(start_gap and max(start_gap) <= 0.18),
        "observed_nuisance": bool(nuisance_gap and max(nuisance_gap) <= 0.20),
        "reference_magnitude": bool(control_abs and float(np.mean(control_abs)) <= 0.10),
        "locked_forecast_fidelity": bool(errors and float(np.mean(errors)) <= 0.06),
        "randomized_interaction": lower is not None and lower > 0.30,
        "tested_region": len(confirmed) >= 2,
    }
    return {"scope": ACTION_SCOPE, "control": control, "sensor_mediation": "CAUSAL_UNRESOLVED",
            "qualified": all(checks.values()), "checks": checks, "support": confirmed,
            "independent_blocks": len(blocks), "informative_blocks": n, "contrasts": contrasts,
            "randomized_natural_route_count": natural_count,
            "signed_contrast_lower95": lower, "mse": float(np.mean(errors)),
            "matched_preprobe_gap": max(start_gap), "nuisance_change_max": max(nuisance_gap),
            "raw_inputs": sorted(all_relevant)}
