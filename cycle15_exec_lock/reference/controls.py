"""Add three synthetic-only controls without altering the historical six arms."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import historical_core as original
else:
    from cycle15_followup_b import core as original

ARMS = (*original.ARMS, "frozen", "compute_placebo", "fixed_capacity")


def fit(packet):
    v2 = original.v2
    v2.require_keys(packet, ("pre", "public", "cfg", "scope_error", "event", "arm", "fixed_upper"))
    arm = packet["arm"]
    pre, public, cfg = (packet[key] for key in ("pre", "public", "cfg"))
    v2.require_keys(public, ("old", "archive", "current", "validation", "events"))
    v2.require_keys(pre, ("weights", "parent"))
    v2.require_keys(cfg, ("penalty", "replay_rows", "recent_old_rows", "validation_margin"))
    if arm not in ARMS or type(packet["fixed_upper"]) is not bool or type(packet["event"]) is not bool:
        raise ValueError("invalid exploratory control packet")
    if bool(public["events"]) != packet["event"]:
        raise ValueError("inconsistent observed event")
    if arm in original.ARMS:
        return original.fit({key: value for key, value in packet.items() if key != "fixed_upper"})

    before = original.wrap(pre)
    selected = v2.targets({"event_detected": packet["event"],
                           "ordered_candidates": [0, 1, 2] if pre["parent"] == 0 else [0, 2, 1],
                           "target_limit": 2})
    trace = {"updates_offered": int(arm != "frozen"), "fit_calls": 0, "decisions": [],
             "selected": [], "validation_calls": [], "changed": [], "scope_split_trials": 0}
    if arm == "frozen" or not selected:
        trace["path"] = "frozen" if arm == "frozen" else "no_event"
        return {"pre": before, "post": before, "trace": trace}
    if len(public["archive"]) < cfg["replay_rows"]:
        raise ValueError("insufficient eligible replay for common V2 comparison")
    replay = public["archive"][-cfg["replay_rows"]:]
    rows = public["old"][-(cfg["recent_old_rows"] - len(replay)):] + replay + public["current"]
    validation = public["validation"]
    scope = {"boundary": 0.0, "upper": packet["fixed_upper"]} if arm == "fixed_capacity" else None
    gate = [row for row in validation if original.route(row[1], scope)] if scope else validation
    if len(gate) < 4:
        scope, gate = None, validation
    fit_rows = [row for row in rows if original.route(row[1], scope)] if scope else rows
    state = deepcopy(pre)
    after = original.wrap(state, scope, pre if scope else None)
    calls = trace["validation_calls"]

    def model_errors(model, observations):
        calls.append({"kernel": "all_outputs", "rows": len(observations)})
        return original.errors(model, observations)

    for node in selected:
        previous = state["weights"][node]
        proposal = v2.fit_node(node, fit_rows, pre["parent"], cfg["penalty"])
        calls.extend({"kernel": "direct_node", "rows": len(gate)} for _ in range(2))
        direct = [v2.node_mse(node, weights, gate, pre["parent"]) for weights in (previous, proposal)]
        composed = None
        if node == 1 and arm == "compute_placebo":
            prior_loss = model_errors(after, gate)["B_composed"]
            state["weights"][node] = proposal
            composed = [prior_loss, model_errors(after, gate)["B_composed"]]
            state["weights"][node] = previous
        accepted = direct[1] + original.MARGIN < direct[0]
        if accepted:
            state["weights"][node] = proposal
        trace["decisions"].append({"node": node, "direct_mse": direct, "composed_B_mse": composed,
                                   "accepted": accepted})
    trace.update(path="scoped" if scope else "global", selected=selected, fit_calls=len(selected),
                 fit_ids=[row[0] for row in fit_rows], replay=[row[0] for row in replay],
                 validation_ids=[row[0] for row in gate], validation_pre=model_errors(before, validation),
                 validation_candidate=model_errors(after, validation),
                 changed=[node for node in selected if pre["weights"][node] != state["weights"][node]])
    return {"pre": before, "post": after, "trace": trace}


def main():
    packet = json.load(sys.stdin)
    started = time.process_time()
    result = fit(packet)
    result["worker_mechanism_cpu_seconds"] = time.process_time() - started
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
