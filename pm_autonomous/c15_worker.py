"""Trusted numeric subprocess. Inputs are scoped JSON, with no evaluator import."""

import json
import math
import sys
import time
import tracemalloc


T1_ARMS = ("00", "01", "10", "11", "fixed")
T2_ARMS = (*T1_ARMS[:4], "retirement", "purge")


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def ridge(features, targets):
    columns = list(zip(*features))
    n = len(columns)
    matrix = [
        [dot(a, b) + (1e-8 if i == j else 0) for j, b in enumerate(columns)]
        + [dot(a, targets)]
        for i, a in enumerate(columns)
    ]
    for i in range(n):
        pivot = max(range(i, n), key=lambda row: abs(matrix[row][i]))
        matrix[i], matrix[pivot] = matrix[pivot], matrix[i]
        scale = matrix[i][i]
        matrix[i] = [value / scale for value in matrix[i]]
        for row in range(n):
            if row != i:
                factor = matrix[row][i]
                matrix[row] = [
                    value - factor * coefficient
                    for value, coefficient in zip(matrix[row], matrix[i], strict=True)
                ]
    return [row[-1] for row in matrix]


def learn_one(public, arm):
    phase1 = public["phase1"]
    tasks = public["phase2"]
    width = len(phase1[0][0])
    learned = ridge([[1, *x] for x, _ in phase1], [y for _, y in phase1])[1:]
    if arm == "fixed":
        w = [1, *([0] * (width - 1))]
        heads = [ridge([[1, dot(x, w)] for x, _ in task], [y for _, y in task]) for task in tasks]
        return {"w": [w] * 3, "heads": heads}
    weights = [list(learned) if arm[0] == "1" else [0] * width for _ in tasks]
    heads = [[0, 0.5] for _ in tasks]
    for _ in range(32):
        gradient_w, gradient_heads = [], []
        for rows, w, head in zip(tasks, weights, heads, strict=True):
            hidden = [dot(x, w) for x, _ in rows]
            error = [dot(head, [1, h]) - row[1] for h, row in zip(hidden, rows, strict=True)]
            n = len(rows)
            gradient_heads.append([math.fsum(error) / n, dot(error, hidden) / n])
            gradient_w.append([
                head[1] * dot(error, column) / n for column in zip(*(x for x, _ in rows))
            ])
        if arm[1] == "1":
            gradient_w = [[math.fsum(d) / 3 for d in zip(*gradient_w)]] * 3
        weights = [
            [value - 0.04 * d for value, d in zip(w, gradient, strict=True)]
            for w, gradient in zip(weights, gradient_w, strict=True)
        ]
        heads = [
            [value - 0.04 * d for value, d in zip(head, gradient, strict=True)]
            for head, gradient in zip(heads, gradient_heads, strict=True)
        ]
    return {"w": weights, "heads": heads}


def adapt_one(state, support):
    hidden = [dot(x, state["w"][0]) for x, _ in support]
    return {**state, "r4": ridge([[1, h, h * h] for h in hidden], [y for _, y in support])}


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
        return [1, x[1]] if parent == -1 else [1, x[1], observations[parent]]
    return [1, x[node], x[3]]


def fit_node(node, rows, parent):
    return ridge(
        [node_features(node, x, y, parent) for _, x, y in rows],
        [y[node] for _, _, y in rows],
    )


def node_mse(node, weights, rows, parent):
    return math.fsum(
        (dot(weights, node_features(node, x, y, parent)) - y[node]) ** 2
        for _, x, y in rows
    ) / len(rows)


def common_two(public):
    pre = public["pre"]
    candidates = [(parent, fit_node(1, pre, parent)) for parent in (-1, 0, 2)]
    parent, b = min(candidates, key=lambda pair: (
        node_mse(1, pair[1], public["graph_validation"], pair[0]) + 0.0001 * (pair[0] != -1)
    ))
    return {"parent": parent, "weights": [fit_node(0, pre, parent), b, fit_node(2, pre, parent)]}


def targets(arm, events, priority, children):
    if not events or arm == "retirement":
        return []
    if arm == "purge":
        return [0, 1, 2]
    return [0, (children or priority)[0]]


def learn_two(public, pre, arm):
    parent = pre["parent"]
    replay = public.get("archive", [])[-8:]
    rows = public["old"][-(24 - len(replay)):] + replay + public["current"]
    selected = targets(arm, public["events"], public["priority"], public.get("children", []))
    post = list(pre["weights"])
    validated, changed, decisions = [], [], []
    for node in selected:
        proposal = fit_node(node, rows, parent)
        prior = node_mse(node, post[node], public["validation"], parent)
        proposed = node_mse(node, proposal, public["validation"], parent)
        accepted = arm == "purge" or proposed + 1e-12 < prior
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


def process(mode, packet):
    if mode == "train-one":
        return learn_one(packet["public"], packet["arm"])
    if mode == "reference":
        return common_two(packet)
    if mode == "train-two":
        return learn_two(packet["public"], packet["pre"], packet["arm"])
    if mode == "adapt":
        return {arm: adapt_one(state, packet["support"]) for arm, state in packet["one"].items()}
    if mode == "predict":
        return {
            "one": {
                arm: predict_one(state, packet["query1"], packet["validation1"], packet["shuffle"])
                for arm, state in packet["one"].items()
            },
            "two": {
                arm: {
                    moment: predict_two(state[moment], packet["query2"], packet["query_c"])
                    for moment in ("pre", "post")
                }
                for arm, state in packet["two"].items()
            },
        }
    raise ValueError("unknown worker mode")


if __name__ == "__main__":
    tracemalloc.start()
    result = process(sys.argv[1], json.load(sys.stdin))
    response = {"data": result, "peak_python_bytes": tracemalloc.get_traced_memory()[1]}
    response["cpu"] = time.process_time()
    print(json.dumps(response, allow_nan=False))
