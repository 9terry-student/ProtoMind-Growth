"""Exploratory, family-specific analysis. Independent of fitting and generation."""
from hashlib import sha256
from math import fsum
import random

from release_gate import require_fresh_admission
from wire import ARMS

CONTRASTS = (("compose", "compute_placebo"), ("joint", "scope"),
             ("scope", "fixed_capacity"), ("compose", "frozen"),
             ("joint", "frozen"), ("compute_placebo", "full"))
OUTPUTS = ("A", "B_composed")
N_WORLDS = 48
BOOTSTRAP_REPS = 10_000


def utility(current, frozen, change):
    if not (change["AB_changed"] and change["function_changed"] and change["C_preserved"]):
        return False
    for output in OUTPUTS:
        post, reference = current["new"][output], frozen["new"][output]
        if not (post["R2"] >= .50 and post["MSE"] < reference["MSE"]
                and post["MSE"] <= .95 * reference["MSE"]):
            return False
        prior, old_frozen = current["old"][output], frozen["old"][output]
        if prior["MSE"] - old_frozen["MSE"] > .02 * prior["SST_over_n"]:
            return False
    return True


def mean(values):
    return fsum(values) / len(values)


def percentile(ordered, probability):
    position = (len(ordered) - 1) * probability
    lower = int(position)
    return ordered[lower] + (position - lower) * (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower])


def draws(rng):
    """One index array per resample. Share each plan across family endpoints."""
    return [tuple(rng.randrange(N_WORLDS) for _ in range(N_WORLDS)) for _ in range(BOOTSTRAP_REPS)]


def fresh_bootstrap_plan(family):
    require_fresh_admission()
    if family not in ("A", "B", "C", "D"):
        raise ValueError("invalid bootstrap family")
    raw = sha256(f"t2-causal-expl-bootstrap-01/{family}".encode("ascii")).digest()
    return draws(random.Random(int.from_bytes(raw, "big")))


def fixed_bootstrap_plan():
    raw = sha256(b"cycle15-exec-lock-hand-bootstrap").digest()
    return draws(random.Random(int.from_bytes(raw, "big")))


def endpoints(candidate, reference):
    result = {}
    for phase in ("old", "new"):
        for name in ("A", "B_composed", "C", "B_direct"):
            for metric in ("SSE", "MSE", "R2"):
                left, right = candidate["metrics"]["post"][phase][name], reference["metrics"]["post"][phase][name]
                sign = -1 if metric == "R2" else 1
                result[f"{phase}/{name}/{metric}"] = sign * (right[metric] - left[metric])
    return result


def _world_pair(world, pair, names):
    pair_id = "/".join(pair)
    faults = list(world.get("pair_faults", {}).get(pair_id, []))
    schedules = world.get("schedules", {})
    if set(schedules) - set(names):
        faults.append("UNEXPECTED_SCHEDULE")
    records = []
    eligible = True
    changed = False
    for name in names:
        arms = schedules.get(name)
        if arms is None:
            faults.append(f"{name}:MISSING_SCHEDULE")
            eligible = False
            continue
        left, right = (arms.get(arm, {"status": "MISSING", "cause": "MISSING_ARM"}) for arm in pair)
        for arm, record in zip(pair, (left, right), strict=True):
            eligible &= record["status"] not in ("INELIGIBLE", "MISSING")
            if record["status"] != "VALID":
                faults.append(f"{name}:{arm}:{record.get('cause') or record['status']}")
        if left["status"] == right["status"] == "VALID":
            records.append((left, right))
            changed |= left["change"]["AB_changed"]
    if faults:
        return None, eligible, False, faults
    deltas = [endpoints(left, right) for left, right in records]
    result = {key: mean([row[key] for row in deltas]) for key in deltas[0]}
    utility_known = all(left["utility"] is not None and right["utility"] is not None for left, right in records)
    result["utility"] = (int(all(left["utility"] for left, _ in records))
                         - int(all(right["utility"] for _, right in records))) if utility_known else None
    return result, eligible, changed, []


def counts(worlds, arm, schedule_names):
    outcome = {"attempted": len(worlds), "eligible": 0, "valid": 0, "AB_changed": 0,
               "useful": 0, "utility_available": 0, "invalid_worlds": {}}
    for i, world in enumerate(worlds):
        records = [world.get("schedules", {}).get(name, {}).get(arm, {"status": "MISSING", "cause": "MISSING_ARM"})
                   for name in schedule_names]
        outcome["eligible"] += all(record["status"] not in ("INELIGIBLE", "MISSING") for record in records)
        reasons = {name: record["cause"] for name, record in zip(schedule_names, records, strict=True)
                   if record["status"] != "VALID"}
        if reasons:
            outcome["invalid_worlds"][i] = reasons
        else:
            outcome["valid"] += 1
            outcome["AB_changed"] += any(record["change"]["AB_changed"] for record in records)
            outcome["utility_available"] += all(record["utility"] is not None for record in records)
            outcome["useful"] += all(record["utility"] is True for record in records)
    return outcome


def family_summary(family, attempts, bootstrap=None, *, expected_count=N_WORLDS):
    """Positions are the intended world roster; None is a retained failed attempt."""
    if family not in ("A", "B", "C", "D") or expected_count < 1 or len(attempts) != expected_count:
        raise ValueError("incorrect full attempted roster")
    names = ("primary", "complement") if family == "D" else ("primary",)
    if bootstrap is not None and (expected_count != N_WORLDS or len(bootstrap) != BOOTSTRAP_REPS
            or any(len(row) != N_WORLDS or any(type(i) is not int or not 0 <= i < N_WORLDS for i in row)
                   for row in bootstrap)):
        raise ValueError("incorrect paired bootstrap plan")
    worlds = [record if record is not None else {} for record in attempts]
    results = {"attempted": len(worlds), "arms": {arm: counts(worlds, arm, names) for arm in ARMS}, "pairs": {}}
    for pair in CONTRASTS:
        valid, eligible, changed, reasons, utility_faults = [], 0, 0, {}, []
        for index, world in enumerate(worlds):
            delta, included, different, faults = _world_pair(world, pair, names)
            eligible += included
            changed += different
            if faults:
                reasons[index] = faults
            else:
                valid.append(delta)
                if delta["utility"] is None:
                    utility_faults.append(index)
        veto = bool(reasons or utility_faults)
        summaries = {}
        for key in valid[0] if valid else ():
            values = [row[key] for row in valid if row[key] is not None]
            if not values:
                continue
            center = mean(values)
            variance = fsum((v - center) ** 2 for v in values) / (len(values) - 1) if len(values) > 1 else None
            interval = None
            if not veto and bootstrap is not None and (key.endswith("/MSE") or key == "utility"):
                ordered = sorted(mean([values[i] for i in sample]) for sample in bootstrap)
                interval = [percentile(ordered, .025), percentile(ordered, .975)]
            summaries[key] = {"mean": center, "sample_variance": variance,
                              "nominal_interval": interval, "world_deltas": values}
        lower = [summaries.get(f"new/{name}/MSE", {}).get("nominal_interval") for name in OUTPUTS]
        results["pairs"]["/".join(pair)] = {"attempted": len(worlds), "eligible": eligible, "valid": len(valid),
            "AB_changed": changed, "invalid_worlds": reasons, "utility_dependency_faults": utility_faults,
            "nominal_veto": veto,
            "exploratory_simultaneous_gain": all(bounds is not None and bounds[0] > 0 for bounds in lower),
            "endpoints": summaries}
    return results
