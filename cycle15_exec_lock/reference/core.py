"""Core-only module for the synthetic Track 2 mechanism comparison."""
from copy import deepcopy
from math import fsum
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import c15_worker as v2
    from c15_lock_worker import baseline
else:
    from pm_autonomous import c15_worker as v2
    from pm_autonomous.c15_lock_worker import baseline


ARMS = ("full", "compose", "scope", "joint", "retirement", "purge")
MARGIN = 1e-12


def mse(errors):
    return fsum(x*x for x in errors) / len(errors)


def route(x, scope):
    return scope is not None and ((x[2] > scope["boundary"]) == scope["upper"])


def learn_scope(rows, prior, residual_threshold):
    ranked = sorted((x[2], abs(v2.dot(prior[0], [1, x[0], x[3]]) - y[0]) > residual_threshold)
                    for _, x, y in rows)
    n = len(ranked)
    total = sum(hit for _, hit in ranked)
    count, best_gain, best, trials = 0, 0.10, None, 0
    for j, (context, hit) in enumerate(ranked[:-1], 1):
        count += hit
        if min(j, n-j) < 8 or context == ranked[j][0]:
            continue
        trials += 1
        lower, upper = count/j, (total-count)/(n-j)
        direction = upper > lower
        if max(lower, upper) <= 0.5 or min(lower, upper) >= 0.5:
            continue
        gain = (j/n) * ((n-j)/n) * (upper-lower)**2
        if gain > best_gain:
            best_gain = gain
            best = {"boundary": (context + ranked[j][0]) / 2, "upper": direction, "gain": gain}
    return best, trials


def predict(model, row):
    _, x, y = row
    state = model["state"]
    if model["scope"] is not None and not route(x, model["scope"]):
        state = model["fallback"]
    a, c = (v2.dot(state["weights"][node], [1, x[node], x[3]]) for node in (0, 2))
    p = state["parent"]
    w = state["weights"][1]
    b = w[0] + w[1]*x[1]
    return (a, b + (w[2]*(a if p == 0 else c) if p != -1 else 0),
            c, b + (w[2]*y[p] if p != -1 else 0))


def wrap(state, scope=None, fallback=None):
    return {"state": state, "scope": scope, "fallback": fallback}


def errors(model, rows):
    residuals = [(predict(model, row), row[2]) for row in rows]
    return {key: mse([pred[i]-truth[min(i, 1) if i == 3 else i] for pred, truth in residuals])
            for i, key in enumerate(("A", "B_composed", "C", "B_direct"))}


def fit(packet):
    v2.require_keys(packet, ("pre", "public", "cfg", "scope_error", "event", "arm"))
    arm, pre, public, cfg = (packet[k] for k in ("arm", "pre", "public", "cfg"))
    v2.require_keys(public, ("old", "archive", "current", "validation", "events"))
    if arm not in ARMS or bool(public["events"]) != packet["event"]:
        raise ValueError("invalid development policy packet")
    before = wrap(pre)
    penalty = cfg["penalty"]
    if arm == "retirement":
        windows = [public["old"], public["old"][-16:] + public["current"]]
        results = [baseline({"arm": arm, "current": rows[-8:], "recent": rows[:16],
                             "parent": pre["parent"], "penalty": penalty, "margin": MARGIN}) for rows in windows]
        return {"pre": wrap(results[0]["state"]), "post": wrap(results[1]["state"]),
                "trace": {"path": "scheduled_replacement", "updates_offered": 2,
                          "boundaries": [r["trace"] for r in results], "fit_calls": 6}}
    selected = v2.targets({"event_detected": packet["event"], "ordered_candidates": [0, 1, 2] if
                           pre["parent"] == 0 else [0, 2, 1], "target_limit": 2})
    if not selected:
        return {"pre": before, "post": before, "trace": {"path": "no_event", "fit_calls": 0,
                                                          "updates_offered": 1, "selected": []}}
    if arm == "purge":
        result = baseline({"arm": arm, "current": public["current"], "validation": public["validation"],
                           "cooccurring": [0, 1, 2], "penalty": penalty, "margin": MARGIN, "edge_penalty": .0001})
        return {"pre": before, "post": wrap(result["state"]),
                "trace": dict(result["trace"], path="purge_and_regate", updates_offered=1)}
    if len(public["archive"]) < cfg["replay_rows"]:
        raise ValueError("insufficient eligible replay for common V2 comparison")
    if arm == "full":
        result = v2.learn_two(public, pre, "11", selected, cfg)
        return {"pre": before, "post": wrap(result["post"]),
                "trace": dict(result["trace"], path="direct_gate", updates_offered=1,
                              fit_calls=len(selected), validation_passes=2*len(selected))}
    replay = public["archive"][-cfg["replay_rows"]:]
    rows = public["old"][-(cfg["recent_old_rows"]-len(replay)):] + replay + public["current"]
    scope, trials = (learn_scope(rows, pre["weights"], packet["scope_error"])
                     if arm in ("scope", "joint") else (None, 0))
    validation = public["validation"]
    gate_rows = [r for r in validation if route(r[1], scope)] if scope is not None else validation
    if len(gate_rows) < 4:
        scope, gate_rows = None, validation
    fit_rows = [r for r in rows if route(r[1], scope)] if scope is not None else rows
    state = deepcopy(pre)
    deployed_scope = {k: scope[k] for k in ("boundary", "upper")} if scope else None
    path = wrap(state, deployed_scope, pre if scope else None)
    decisions = []
    for node in selected:
        proposal = v2.fit_node(node, fit_rows, pre["parent"], penalty)
        previous = state["weights"][node]
        losses = [v2.node_mse(node, w, gate_rows, pre["parent"]) for w in (previous, proposal)]
        composed = None
        accepted = losses[1] + MARGIN < losses[0]
        if node == 1 and arm in ("compose", "joint"):
            old_composed = errors(path, gate_rows)["B_composed"]
            state["weights"][node] = proposal
            new_composed = errors(path, gate_rows)["B_composed"]
            state["weights"][node] = previous
            composed = [old_composed, new_composed]
            accepted = accepted and new_composed + MARGIN < old_composed
        if accepted:
            state["weights"][node] = proposal
        decisions.append({"node": node, "direct_mse": losses, "composed_B_mse": composed, "accepted": accepted})
    initial_loss, final_loss = errors(before, validation), errors(path, validation)
    rolled_back = arm in ("compose", "joint") and final_loss["B_composed"] > initial_loss["B_composed"] + MARGIN
    after = before if rolled_back else path
    return {"pre": before, "post": after, "trace": {
        "path": "joint_rollback" if rolled_back else "scoped" if scope else "global",
        "scope_candidate": scope, "scope_split_trials": trials,
        "split_rows": len(rows) if arm in ("scope", "joint") else 0,
        "updates_offered": 1, "selected": selected, "fit_calls": len(selected),
        "fit_feature_columns": 3, "fit_ids": [r[0] for r in fit_rows],
        "replay": [r[0] for r in replay], "validation_ids": [r[0] for r in gate_rows],
        "held_out_of_scope_validation_ids": [r[0] for r in validation if r not in gate_rows],
        "decisions": decisions, "validation_pre": initial_loss, "validation_candidate": final_loss,
        "validation_passes": 2*len(selected) + 2 + 2*sum(d["composed_B_mse"] is not None for d in decisions),
        "B_parent_path_revalidated": any(d["composed_B_mse"] is not None for d in decisions),
        "changed": [node for node in selected if pre["weights"][node] != after["state"]["weights"][node]],
    }}


def main():
    import time
    packet = json.load(sys.stdin)
    started = time.process_time()
    result = fit(packet)
    result["worker_mechanism_cpu_seconds"] = time.process_time() - started
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
