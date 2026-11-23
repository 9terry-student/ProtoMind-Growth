"""Prospective two-route, randomized probe/reference evidence for numeric goals."""
from collections import defaultdict
from itertools import product

import numpy as np
from scipy.stats import beta, t

from p18_m0_unified.core_unified import digest


BLOCKS = 16
ALPHA = 0.025  # local directional reliability and interaction checks receive separate budgets


def lower_binomial(k, n):
    return float(beta.ppf(ALPHA, k, n + 1 - k)) if k else 0.0


def dynamics(core):
    return [[list(core._dyn_fit(a, j)) for j in range(core.width)] for a in range(core.actions)]


def advance(parameters, action, state):
    return [max(-2.5, min(2.5, alpha * x + bias))
            for x, (alpha, bias, _) in zip(state, parameters[action], strict=True)]


def project(parameters, actions, state):
    for action in actions:
        state = advance(parameters, action, state)
    return state


def steering_actions(core):
    return {item[0]: (sensor, direction) for sensor, directions in core.learned_steering_map().items()
            if len(directions) == 2 for direction, item in directions.items()}


def choose_experiment(core, obs, goal, budget, *, targeted, expansion):
    target, sign, floor = goal
    mapping = steering_actions(core)
    params = dynamics(core)
    proposals, rejected = [], []
    for claim, rec in core.records.items():
        if rec["target"] != target or not core._available(rec):
            continue
        if not targeted and rec["epistemic_status"] != "CAUSAL_VERIFIED":
            rejected.append({"claim": claim, "reason": "BASE_AUTHORITY_REQUIRED"})
            continue
        if not set(core.raw_inputs(rec)) & {s for s, _ in mapping.values()}:
            rejected.append({"claim": claim, "reason": "NO_CONTROLLED_INPUT"})
            continue
        # The reference action is selected using only separate observed training transitions.
        alpha = rec["model"].get("decay_alpha", 1.0)
        neutral = [(float(np.mean([abs(y[target] - alpha * x[target]) for _, x, y in rows])), int(a))
                   for a, rows in core.rows.items() if len(rows) >= 8 and int(a) != rec["action"]]
        if not neutral or min(neutral)[0] > 0.12:
            rejected.append({"claim": claim, "reason": "NO_QUIET_REFERENCE"})
            continue
        control_error, reference = min(neutral)
        paths = [((), list(obs))]
        for depth in range(1, 3):
            for route in product(sorted(mapping), repeat=depth):
                paths.append((route, project(params, route, list(obs))))
        f = [(path, state, sign * core.predict_record(rec, state)) for path, state in paths]
        for route, state, v in f:
            if v < floor + 0.03:
                continue
            for alt, _, lv in f:
                if v - lv < 0.35:
                    continue
                cost = 2 * BLOCKS * (2 + len(route) + len(alt))
                if cost > budget:
                    continue
                already_supported = core._within_scope(rec, state, sign, floor)
                # Variant scores are locked before outcomes. No thresholds depend on successes.
                reach_risk = sum(params[a][mapping[a][0]][2] for a in route + alt)
                score = ((v - lv + (0.4 if not already_supported else 0.0)) / (cost / 64)
                         - control_error - reach_risk if targeted else -cost)
                proposals.append((score, claim, route, alt, v, lv, reference, already_supported))
        if not any(c == claim for _, c, *_ in proposals):
            rejected.append({"claim": claim, "reason": "DISAGREEMENT_OR_BUDGET_TOO_SMALL"})
    if not proposals:
        return None, rejected
    proposals.sort(key=lambda q: (-q[0], q[1], q[2], q[3]))
    score, claim, high, low, hp, lp, reference, already = proposals[0]
    node = core.records[claim]
    return {"claim": claim, "revision": node["revision_id"], "dependencies": node["depends_on"],
            "action": node["action"], "reference": reference, "routes": [list(high), list(low)],
            "predictions": [hp, lp], "start": list(obs), "alpha": node["model"].get("decay_alpha", 1.0),
            "goal": list(goal), "dynamics": params, "steering": {str(a): list(v) for a, v in mapping.items()},
            "score": score, "observed_scope_exists_at_projected_end": already,
            "expansion": expansion, "test_count": BLOCKS, "planned_cost": 2 * BLOCKS * (2 + len(high) + len(low)),
            "alternatives": len(proposals),
            "top_unselected": [{"claim": p[1], "route": p[2], "contrast_route": p[3], "score": p[0]}
                               for p in proposals[1:5]]}, rejected


def analyze_local(core, plan, raw):
    node = core.records[plan["claim"]]
    target, sign, threshold = plan["goal"]
    alpha = plan["alpha"]
    means, hits, reference_errors, forecast_errors, paired_gaps = [], [], [], [], []
    prefixes, terminal = defaultdict(list), []
    matches = node["revision_id"] == plan["revision"] and core._available(node)
    if len(raw) != BLOCKS or not matches:
        return {"qualified": False, "reason": "FIXED_BUDGET_OR_REVISION_MISMATCH"}
    for block in raw:
        values = []
        for i, route in enumerate(plan["routes"]):
            tx, ref = block[f"{i}:1"], block[f"{i}:0"]
            assert [s["action"] for s in tx] == route + [plan["action"]]
            assert [s["action"] for s in ref] == route + [plan["reference"]]
            treatment, control = tx[-1], ref[-1]
            effect = treatment["post"][target] - alpha * treatment["pre"][target]
            ref_delta = control["post"][target] - alpha * control["pre"][target]
            paired_gaps.append(max(abs(a - b) for a,b in zip(treatment["pre"], control["pre"], strict=True)))
            values.append(sign * (effect - ref_delta))
            reference_errors.append(abs(ref_delta))
            forecast = core.predict_record(node, treatment["pre"])
            forecast_errors.append((forecast - effect + ref_delta)**2)
            if i == 0:
                hits.append(sign * effect >= threshold + 0.035 and values[-1] >= threshold)
                terminal.append(treatment["pre"])
                for offset, step in enumerate(tx[:-1]):
                    prefixes[offset].append(step["post"])
        means.append(values[0] - values[1])
    lower = float(np.mean(means) - t.ppf(1-ALPHA, BLOCKS-1) * np.std(means, ddof=1) / np.sqrt(BLOCKS))
    reliability = lower_binomial(sum(hits), BLOCKS)
    checks = {"interaction": lower > 0.28, "context_reliability": reliability >= 0.75,
              "forecast_agreement": float(np.mean(forecast_errors)) <= 0.06,
              "quiet_reference": float(np.mean(reference_errors)) <= 0.10, "matching": max(paired_gaps) <= 0.12}
    bounds = lambda rows: {"lo": np.min(rows, axis=0).tolist(), "hi": np.max(rows, axis=0).tolist()}
    # Scope is a measured tube for this exact origin. Only physical, measured states can enter it.
    return {"qualified": all(checks.values()), "checks": checks, "interaction_lower": lower,
            "conditional_success_lower": reliability, "success_count": sum(hits),
            "locked_forecast_mse": float(np.mean(forecast_errors)), "plan_sha256": digest(plan),
            "revision": plan["revision"], "dependencies": plan["dependencies"],
            "scope_type": "MATCHED_EXACT_ORIGIN_ROUTE_TUBE", "sensor_mediation": "CAUSAL_UNRESOLVED",
            "terminal": bounds(terminal), "path_bounds": [bounds(prefixes[i]) for i in sorted(prefixes)]}
