"""Trusted numeric subprocess. Inputs are scoped JSON, with no evaluator import."""

import hashlib
import json
import math
import sys
import tracemalloc


T1_ARMS = ("00", "01", "10", "11", "fixed")
T2_ARMS = (*T1_ARMS[:4], "retirement", "purge")


def require_keys(obj, keys):
    if not isinstance(obj, dict) or set(obj) != set(keys):
        raise ValueError("unsupported worker packet or checkpoint fields")


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def ridge(features, targets, penalty):
    columns = list(zip(*features))
    n = len(columns)
    matrix = [
        [dot(a, b) + (penalty if i == j else 0) for j, b in enumerate(columns)]
        + [dot(a, targets)]
        for i, a in enumerate(columns)
    ]
    for i in range(n):
        pivot = max(range(i, n), key=lambda row: abs(matrix[row][i]))
        matrix[i], matrix[pivot] = matrix[pivot], matrix[i]
        scale = matrix[i][i]
        if not math.isfinite(scale) or scale == 0:
            raise ValueError("invalid regularized ridge pivot")
        matrix[i] = [value / scale for value in matrix[i]]
        for row in range(n):
            if row != i:
                factor = matrix[row][i]
                matrix[row] = [
                    value - factor * coefficient
                    for value, coefficient in zip(matrix[row], matrix[i], strict=True)
                ]
    return [row[-1] for row in matrix]


def learn_one(public, arm, cfg):
    require_keys(public, ("phase1", "phase2"))
    require_keys(cfg, ("penalty", "steps", "step_size", "head_initial"))
    phase1 = public["phase1"]
    tasks = public["phase2"]
    width = len(phase1[0][0])
    learned = ridge([[1, *x] for x, _ in phase1], [y for _, y in phase1], cfg["penalty"])[1:]
    fixed = [1, *([0] * (width - 1))]
    fixed_heads = [ridge([[1, dot(x, fixed)] for x, _ in task], [y for _, y in task], cfg["penalty"])
                   for task in tasks]
    weights = [list(learned) if arm[0] == "1" else [0] * width for _ in tasks]
    heads = [list(cfg["head_initial"]) for _ in tasks]
    for _ in range(cfg["steps"]):
        gradient_w, gradient_heads = [], []
        for rows, w, head in zip(tasks, weights, heads, strict=True):
            hidden = [dot(x, w) for x, _ in rows]
            error = [dot(head, [1, h]) - row[1] for h, row in zip(hidden, rows, strict=True)]
            n = len(rows)
            gradient_heads.append([math.fsum(error) / n, dot(error, hidden) / n])
            gradient_w.append([
                head[1] * dot(error, column) / n for column in zip(*(x for x, _ in rows))
            ])
        # Materialize both gradients in every factorial arm. Only routing differs.
        shared = [math.fsum(d) / len(tasks) for d in zip(*gradient_w, strict=True)]
        if arm[1] == "1":
            gradient_w = [shared] * len(tasks)
        weights = [
            [value - cfg["step_size"] * d for value, d in zip(w, gradient, strict=True)]
            for w, gradient in zip(weights, gradient_w, strict=True)
        ]
        heads = [
            [value - cfg["step_size"] * d for value, d in zip(head, gradient, strict=True)]
            for head, gradient in zip(heads, gradient_heads, strict=True)
        ]
    # The baseline's unused learned branch balances arithmetic only.
    return {"w": [fixed] * len(tasks), "heads": fixed_heads} if arm == "fixed" else {"w": weights, "heads": heads}


def adapt_one(state, support, penalty):
    require_keys(state, ("w", "heads"))
    hidden = [dot(x, state["w"][0]) for x, _ in support]
    return {**state, "r4": ridge([[1, h, h * h] for h in hidden], [y for _, y in support], penalty)}


def predict_one(state, query, validation, shuffle):
    hidden = [dot(x, state["w"][0]) for x in query]
    head = state["r4"]
    return {
        "r4": [dot(head, [1, h, h * h]) for h in hidden],
        "remove": [head[0]] * len(query),
        "shuffle": [dot(head, [1, hidden[i], hidden[i] ** 2]) for i in shuffle],
        "validation": [
            [dot(head, [1, dot(x, w)]) for x in rows]
            for head, w, rows in zip(state["heads"], state["w"], validation, strict=True)
        ],
    }


def node_features(node, x, observations, parent):
    if node == 1:
        return [1, x[1], 0 if parent == -1 else observations[parent]]
    return [1, x[node], x[3]]


def fit_node(node, rows, parent, penalty):
    return ridge(
        [node_features(node, x, y, parent) for _, x, y in rows],
        [y[node] for _, _, y in rows],
        penalty,
    )


def node_mse(node, weights, rows, parent):
    return math.fsum(
        (dot(weights, node_features(node, x, y, parent)) - y[node]) ** 2
        for _, x, y in rows
    ) / len(rows)


def common_two(public, cfg):
    require_keys(public, ("pre", "graph_validation"))
    require_keys(cfg, ("penalty", "edge_penalty"))
    pre = public["pre"]
    penalty = cfg["penalty"]
    candidates = [(parent, fit_node(1, pre, parent, penalty)) for parent in (-1, 0, 2)]
    parent, b = min(candidates, key=lambda pair: (
        node_mse(1, pair[1], public["graph_validation"], pair[0]) + cfg["edge_penalty"] * (pair[0] != -1)
    ))
    return {"parent": parent, "weights": [fit_node(0, pre, parent, penalty), b, fit_node(2, pre, parent, penalty)]}


def targets(packet):
    require_keys(packet, ("event_detected", "ordered_candidates", "target_limit"))
    if not packet["event_detected"]:
        return []
    return packet["ordered_candidates"][:packet["target_limit"]]


def learn_two(public, pre, arm, selected, cfg):
    needed = {"old", "current", "validation", "events"}
    require_keys(public, needed | ({"archive"} if arm in ("10", "11") else set()))
    require_keys(pre, ("parent", "weights"))
    require_keys(cfg, ("penalty", "replay_rows", "recent_old_rows", "validation_margin"))
    parent = pre["parent"]
    replay = public.get("archive", [])[-cfg["replay_rows"]:]
    rows = public["old"][-(cfg["recent_old_rows"] - len(replay)):] + replay + public["current"]
    post = list(pre["weights"])
    validated, changed, decisions = [], [], []
    for node in selected:
        proposal = fit_node(node, rows, parent, cfg["penalty"])
        prior = node_mse(node, post[node], public["validation"], parent)
        proposed = node_mse(node, proposal, public["validation"], parent)
        accepted = arm == "purge" or proposed + cfg["validation_margin"] < prior
        validated.append(node)
        if accepted:
            if post[node] != proposal:
                changed.append(node)
            post[node] = proposal
        decisions.append({"node": node, "invalidated": arm == "purge", "prior_mse": prior,
                          "proposed_mse": proposed, "accepted": accepted})
    trace = {
        "selected": selected, "validated": validated, "changed": changed,
        "replay": [row[0] for row in replay] if selected else [],
        "fit_ids": [row[0] for row in rows] if selected else [],
        "parent": parent, "c_retained": post[2] == pre["weights"][2],
        "events": public["events"], "decisions": decisions,
        "fit_rows_per_target": len(rows) if selected else 0, "fit_feature_columns": 3,
    }
    return {"pre": pre, "post": {"parent": parent, "weights": post}, "trace": trace}


def predict_two(state, query, c_query):
    weights = state["weights"]
    parent = state["parent"]
    a = [dot(weights[0], node_features(0, x, (), parent)) for x in query]
    c = [dot(weights[2], node_features(2, x, (), parent)) for x in query]
    b = [
        dot(weights[1], node_features(1, x, (av, 0, cv), parent))
        for x, av, cv in zip(query, a, c, strict=True)
    ]
    return {
        "A": a, "B": b,
        "C": [dot(weights[2], node_features(2, x, (), parent)) for x in c_query],
    }


def numeric_vector(values, length):
    return (isinstance(values, list) and len(values) == length
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values))


def validate_one(state, width):
    require_keys(state, ("w", "heads", "r4"))
    if (len(state["w"]) != 3 or len(state["heads"]) != 3
            or not all(numeric_vector(w, width) for w in state["w"])
            or not all(numeric_vector(head, 2) for head in state["heads"])
            or not numeric_vector(state["r4"], 3)):
        raise ValueError("invalid Track 1 checkpoint shape")


def validate_two(state):
    require_keys(state, ("pre", "post"))
    for current in state.values():
        require_keys(current, ("parent", "weights"))
        if (isinstance(current["parent"], bool) or current["parent"] not in (-1, 0, 2)
                or len(current["weights"]) != 3
                or not all(numeric_vector(w, 3) for w in current["weights"])):
            raise ValueError("invalid Track 2 checkpoint graph or shape")


def load_prediction_checkpoints(expected, query_width):
    one = {arm: f"one-{arm}-adapted.json" for arm in T1_ARMS}
    two = {arm: f"two-{arm}-inference.json" for arm in T2_ARMS}
    require_keys(expected, [*one.values(), *two.values()])
    states = {}
    for name in (*one.values(), *two.values()):
        with open(name, "rb") as stream:
            content = stream.read()
        if hashlib.sha256(content).hexdigest() != expected[name]:
            raise ValueError("prediction checkpoint SHA-256 mismatch")
        states[name] = json.loads(content)
    for name in one.values():
        validate_one(states[name], query_width)
    for name in two.values():
        validate_two(states[name])
    return ({arm: states[name] for arm, name in one.items()},
            {arm: states[name] for arm, name in two.items()})


def process(mode, packet):
    if mode == "train-one":
        require_keys(packet, ("public", "arm", "cfg"))
        return learn_one(packet["public"], packet["arm"], packet["cfg"])
    if mode == "reference":
        require_keys(packet, ("public", "cfg"))
        return common_two(packet["public"], packet["cfg"])
    if mode == "select-two":
        return targets(packet)
    if mode == "train-two":
        require_keys(packet, ("public", "pre", "arm", "selected", "cfg"))
        return learn_two(packet["public"], packet["pre"], packet["arm"], packet["selected"], packet["cfg"])
    if mode == "adapt":
        require_keys(packet, ("one", "support", "penalty"))
        require_keys(packet["one"], T1_ARMS)
        return {arm: adapt_one(state, packet["support"], packet["penalty"])
                for arm, state in packet["one"].items()}
    if mode == "predict":
        require_keys(packet, ("checkpoints", "query1", "validation1", "shuffle", "query2", "query_c", "width"))
        if (not all(numeric_vector(x, packet["width"]) for x in packet["query1"])
                or len(packet["validation1"]) != 3
                or not all(numeric_vector(x, packet["width"]) for rows in packet["validation1"] for x in rows)
                or not all(numeric_vector(x, 4) for key in ("query2", "query_c") for x in packet[key])
                or sorted(packet["shuffle"]) != list(range(len(packet["query1"])))):
            raise ValueError("invalid prediction input dimensions or permutation")
        one, two = load_prediction_checkpoints(packet["checkpoints"], packet["width"])
        return {
            "one": {
                arm: predict_one(state, packet["query1"], packet["validation1"], packet["shuffle"])
                for arm, state in one.items()
            },
            "two": {
                arm: {
                    moment: predict_two(state[moment], packet["query2"], packet["query_c"])
                    for moment in ("pre", "post")
                }
                for arm, state in two.items()
            },
        }
    raise ValueError("unknown worker mode")


if __name__ == "__main__":
    tracemalloc.start()
    result = process(sys.argv[1], json.load(sys.stdin))
    response = {"data": result, "peak_python_bytes": tracemalloc.get_traced_memory()[1]}
    print(json.dumps(response, allow_nan=False))
