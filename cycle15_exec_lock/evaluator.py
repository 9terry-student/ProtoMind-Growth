"""Private independent scorer. No training observations or Core fitting imports."""
from math import fsum, isfinite
from wire import checkpoint_bytes, pack, require_keys, vector

CHANNELS = ("A", "B_composed", "C", "B_direct")
PHASES = ("pre", "post")


def state_for(model, x):
    scope = model["scope"]
    active = scope is None or (x[2] > scope["boundary"]) == scope["upper"]
    return model["state"] if active else model["fallback"]


def predictions(model, x):
    """Independent implementation of the pinned X-only prediction formula."""
    state = state_for(model, x)
    a, b, c = state["weights"]
    av = fsum((a[0] * 1, a[1] * x[0], a[2] * x[3]))
    cv = fsum((c[0] * 1, c[1] * x[2], c[2] * x[3]))
    base = b[0] + b[1] * x[1]
    parent = state["parent"]
    return av, base if parent == -1 else base + b[2] * (av if parent == 0 else cv), cv


def validate_query(rows):
    if type(rows) is not list or not rows:
        raise ValueError("missing evaluator query rows")
    for i, row in enumerate(rows):
        require_keys(row, ("id", "X", "regime", "truth", "counterfactual"))
        if row["id"] != f"query/{i:03d}" or type(row["regime"]) is not bool:
            raise ValueError("invalid private ID or regime")
        vector(row["X"], 4)
        vector(row["truth"], 3)
        vector(row["counterfactual"], 3)


def metric(expected, predicted):
    if len(expected) != len(predicted) or not expected or not all(map(isfinite, (*expected, *predicted))):
        raise ValueError("invalid metric inputs")
    n = len(expected)
    mean = fsum(expected) / n
    sse = fsum((y - p) ** 2 for y, p in zip(expected, predicted, strict=True))
    variance = fsum((y - mean) ** 2 for y in expected) / n
    if not variance:
        raise ValueError("ZERO_VARIANCE")
    mse = sse / n
    result = {"n": n, "SSE": sse, "MSE": mse, "SST_over_n": variance, "R2": 1 - mse / variance}
    if not all(map(isfinite, result.values())):
        raise ValueError("NONFINITE_METRIC")
    return result


def deployment_bytes(model, rows, predict=predictions):
    return pack([float(v) for row in rows for v in predict(model, row["X"])])


def d_invariants(left, right, model_left, model_right, core_predict):
    validate_query(left)
    validate_query(right)
    if len(left) != len(right) or sum(r["regime"] for r in left) * 2 != len(left):
        raise ValueError("D requires paired balanced schedules")
    if [r["id"] for r in left] != [r["id"] for r in right]:
        raise ValueError("D query roster mismatch")
    if pack([v for r in left for v in r["X"]]) != pack([v for r in right for v in r["X"]]):
        raise ValueError("D query bytes mismatch")
    if checkpoint_bytes(model_left) != checkpoint_bytes(model_right):
        raise ValueError("D checkpoint bytes mismatch")
    if deployment_bytes(model_left, left, core_predict) != deployment_bytes(model_right, right, core_predict):
        raise ValueError("D Core A/B/C prediction bytes mismatch")
    for first, second in zip(left, right, strict=True):
        if (first["regime"] == second["regime"] or pack(first["truth"]) != pack(second["counterfactual"])
                or pack(second["truth"]) != pack(first["counterfactual"])):
            raise ValueError("D complement truth mismatch")
    return True


def branches(model):
    return {"active": model["state"]} | ({"fallback": model["fallback"]} if model["fallback"] else {})


def change(before, after, frozen, rows):
    prior, common = branches(before), branches(frozen)
    changes = {}
    for name, state in branches(after).items():
        old = prior.get(name, prior["active"])
        changes[name] = {"A": pack(old["weights"][0]) != pack(state["weights"][0]),
                         "B": pack(old["weights"][1]) != pack(state["weights"][1]),
                         "parent": old["parent"] != state["parent"],
                         "C": pack(common["active"]["weights"][2]) != pack(state["weights"][2]),
                         "C_vs_arm_pre": pack(old["weights"][2]) != pack(state["weights"][2])}
    after_y = [predictions(after, row["X"]) for row in rows]
    frozen_y = [predictions(frozen, row["X"]) for row in rows]
    drift = {key: max(abs(a[i] - b[i]) for a, b in zip(after_y, frozen_y, strict=True))
             for i, key in enumerate(CHANNELS[:3])}
    after_c = pack([r[2] for r in after_y])
    c_function_equal = after_c == pack([r[2] for r in frozen_y])
    prior_c_equal = after_c == pack([predictions(before, row["X"])[2] for row in rows])
    return {"branches": changes, "route_changed": before["scope"] != after["scope"],
            "scope": after["scope"], "fallback_enabled": after["fallback"] is not None,
            "packed_bytes": len(checkpoint_bytes(after)), "max_abs_function_drift": drift,
            "AB_changed": any(b["A"] or b["B"] or b["parent"] for b in changes.values()),
            "function_changed": max(drift["A"], drift["B_composed"]) > 1e-12,
            "C_function_equal": c_function_equal,
            "C_preserved_vs_arm_pre": prior_c_equal and not any(b["C_vs_arm_pre"] for b in changes.values()),
            "C_preserved": c_function_equal and not any(b["C"] for b in changes.values())}


def score(model, rows):
    result = {}
    for regime, name in ((False, "old"), (True, "new")):
        targets, values = [], []
        for row in rows:
            if row["regime"] != regime:
                continue
            x, y = row["X"], row["truth"]
            state = state_for(model, x)
            parent = state["parent"]
            b = state["weights"][1]
            direct = b[0] + b[1] * x[1] + (b[2] * y[parent] if parent != -1 else 0)
            values.append((*predictions(model, x), direct))
            targets.append((*y, y[1]))
        result[name] = {name: metric([y[j] for y in targets], [p[j] for p in values])
                        for j, name in enumerate(CHANNELS)}
    return result


def routing(model, rows):
    if model["scope"] is None:
        return {"path": "unscoped", "confusion": None, "oracle": None}
    counts = {"old_to_old": 0, "old_to_new": 0, "new_to_old": 0, "new_to_new": 0}
    errors = {r: {p: [[], [], []] for p in ("deployed", "oracle")} for r in ("old", "new")}
    for row in rows:
        x, y, regime = row["X"], row["truth"], row["regime"]
        right_branch = "state" if regime else "fallback"
        routed = state_for(model, x) is model["state"]
        phase = "new" if regime else "old"
        choice = "new" if routed else "old"
        counts[f"{phase}_to_{choice}"] += 1
        oracle = {"state": model[right_branch], "scope": None, "fallback": None}
        for path, deployment in (("deployed", model), ("oracle", oracle)):
            for j, value in enumerate(predictions(deployment, x)):
                errors[phase][path][j].append((value - y[j]) ** 2)
    return {"path": "scoped", "confusion": counts,
            "oracle": {r: {p: dict(zip(CHANNELS[:3], [fsum(a) / len(a) for a in e], strict=True))
                           for p, e in paths.items()} for r, paths in errors.items()}}
