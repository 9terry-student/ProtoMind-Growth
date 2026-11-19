"""Cooperative Cycle 15 candidate worker for versioned inference and V1 policies."""
import hashlib
import json
import math
from pathlib import Path
import sys

# Isolated Python omits the script directory. Use exactly the audited sibling.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c15_worker as legacy


ARMS = (*legacy.T1_ARMS[:4], "retirement", "purge")
NODES = (0, 1, 2)


def rows_valid(rows, width, out_width):
    return isinstance(rows, list) and all(
        isinstance(item, list) and len(item) == 3 and isinstance(item[0], str)
        and legacy.numeric_vector(item[1], width) and legacy.numeric_vector(item[2], out_width)
        for item in rows
    )


def baseline(packet):
    arm = packet["arm"]
    keys = {"arm", "current", "penalty", "margin"}
    legacy.require_keys(packet, keys | ({"recent", "parent"} if arm == "retirement"
                                       else {"validation", "cooccurring", "edge_penalty"}))
    current = packet["current"]
    if not rows_valid(current, 4, 3) or len(current) != 8:
        raise ValueError("baseline requires eight current observation rows")
    penalty = packet["penalty"]
    if arm == "retirement":
        recent, parent = packet["recent"], packet["parent"]
        if not rows_valid(recent, 4, 3) or len(recent) != 16 or type(parent) is not int or parent not in (-1, 0, 2):
            raise ValueError("invalid retirement window or parent")
        rows = recent + current
        weights = [legacy.fit_node(node, rows, parent, penalty) for node in NODES]
        return {"state": {"parent": parent, "weights": weights}, "gates": [True]*3,
                "trace": {"fit_ids": [row[0] for row in rows], "fit_calls": 3, "fit_columns": [3]*3,
                          "gate_rows": 0, "invalidated": [], "selected": list(NODES), "decisions": []}}
    if arm != "purge" or packet["cooccurring"] != list(NODES):
        raise ValueError("unexpected purge segment membership")
    validation = packet["validation"]
    if not rows_valid(validation, 4, 3) or len(validation) != 12:
        raise ValueError("invalid purge gate sample")
    weights, gates, decisions = [None]*3, [False]*3, []
    fit_columns = []
    parent = -1
    for node in (0, 2, 1):
        levels = [y[node] for _, _, y in current]
        fallback = [math.fsum(levels) / (len(levels) + penalty), 0, 0]
        fit_columns.append(1)
        candidates = [-1] + ([p for p in (0, 2) if gates[p]] if node == 1 else [])
        trials = []
        for edge in candidates:
            coeff = legacy.fit_node(node, current, edge, penalty)
            loss = legacy.node_mse(node, coeff, validation, edge)
            trials.append((edge, coeff, loss))
            fit_columns.append(3)
        fallback_loss = legacy.node_mse(node, fallback, validation, -1)
        eligible = [t for t in trials if t[2] + packet["margin"] < fallback_loss]
        chosen, proposal, loss = min(eligible, key=lambda t: t[2] + packet["edge_penalty"] * (t[0] != -1),
                                     default=(-1, fallback, fallback_loss))
        gates[node] = bool(eligible)
        weights[node] = proposal
        if node == 1 and gates[node]:
            parent = chosen
        decisions.append({"node": node, "gate_open": gates[node], "selected_parent": chosen,
                          "fallback_mse": fallback_loss, "candidate_mse": loss,
                          "candidate_losses": [[edge, err] for edge, _, err in trials]})
    return {"state": {"parent": parent, "weights": weights}, "gates": gates,
            "trace": {"fit_ids": [row[0] for row in current], "fit_calls": len(fit_columns),
                      "fit_columns": fit_columns, "gate_rows": len(validation),
                      "gate_evaluations": len(fit_columns), "invalidated": packet["cooccurring"],
                      "selected": list(NODES), "decisions": decisions}}


def reconstruct(mode, packet):
    keys = {"expected_sha256", "world", "arm", "phase"}
    query = {"query1", "validation1", "shuffle"} if mode == "one" else {"query2", "query_c"}
    extra = {"support", "penalty"} if mode == "adapt" else query
    legacy.require_keys(packet, keys | extra)
    arm, phase = packet["arm"], packet["phase"]
    allowed_arms = legacy.T1_ARMS if mode in ("one", "adapt") else ARMS
    allowed_phases = {"one": {"adapted"}, "adapt": {"frozen"}, "two": {"pre", "post"}}
    if arm not in allowed_arms or phase not in allowed_phases[mode]:
        raise ValueError("wrong arm or checkpoint phase")
    name = f"{mode if mode != 'adapt' else 'one'}-{arm}-{phase}.json"
    data = Path(name).read_bytes()
    if hashlib.sha256(data).hexdigest() != packet["expected_sha256"]:
        raise ValueError("checkpoint SHA-256 mismatch")
    document = json.loads(data)
    legacy.require_keys(document, {"schema", "world", "arm", "phase", "state"})
    if (document["schema"], document["world"], document["arm"], document["phase"]) != (
            "pm_c15_checkpoint_candidate_3", packet["world"], arm, phase):
        raise ValueError("checkpoint identity mismatch")
    state = document["state"]
    if mode == "adapt":
        legacy.require_keys(state, {"w", "heads"})
        legacy.validate_one({**state, "r4": [0, 0, 0]}, 6)
        support = packet["support"]
        if len(support) != 24 or not all(isinstance(row, list) and len(row) == 2
                                        and legacy.numeric_vector(row[0], 6)
                                        and legacy.numeric_vector([row[1]], 1) for row in support):
            raise ValueError("invalid R4 support")
        return legacy.adapt_one(state, support, packet["penalty"])
    if mode == "one":
        legacy.validate_one(state, 6)
        rows, validation, shuffle = (packet[k] for k in ("query1", "validation1", "shuffle"))
        if (len(rows) != 120 or len(validation) != 3 or any(len(group) != 40 for group in validation)
                or not all(legacy.numeric_vector(x, 6) for x in rows + sum(validation, []))
                or any(type(i) is not int for i in shuffle) or sorted(shuffle) != list(range(120))):
            raise ValueError("invalid R4 query shape or permutation")
        return legacy.predict_one(state, rows, validation, shuffle)
    legacy.require_keys(state, {"parent", "weights", "gates"})
    numeric = {k: state[k] for k in ("parent", "weights")}
    legacy.validate_two({"pre": numeric, "post": numeric})
    if (type(state["parent"]) is not int or not isinstance(state["gates"], list)
            or len(state["gates"]) != 3 or any(type(x) is not bool for x in state["gates"])
            or (state["parent"] != -1 and not (state["gates"][1] and state["gates"][state["parent"]]))
            or (state["parent"] == -1 and state["weights"][1][2] != 0)
            or any(not on and any(state["weights"][i][1:]) for i, on in enumerate(state["gates"]))):
        raise ValueError("invalid gate, parent type or zero column")
    rows, c_rows = packet["query2"], packet["query_c"]
    if (len(rows) != 240 or len(c_rows) != 180
            or not all(legacy.numeric_vector(x, 4) for x in rows + c_rows)):
        raise ValueError("invalid Track 2 query shape")
    return legacy.predict_two(numeric, rows, c_rows)


if __name__ == "__main__":
    mode, packet = sys.argv[1], json.load(sys.stdin)
    result = baseline(packet) if mode == "baseline" else reconstruct(mode, packet)
    print(json.dumps(result, allow_nan=False))
