"""Instrumented staged policy. This file only receives observable observations."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "reference"))
from pm_autonomous import c15_worker as v2
from pm_autonomous.c15_lock_worker import baseline
from core import MARGIN, errors, learn_scope, route, wrap
from wire import ARMS, canonical, checkpoint_bytes, decode, pack, require_keys, rows, state_bytes

SPEC = json.loads((HERE / "reference/pm_autonomous/c15_spec.json").read_bytes())
TRACK = SPEC["track2"]
PENALTY = SPEC["ridge"]["penalty"]
CFG = {key: TRACK[key] for key in ("replay_rows", "recent_old_rows", "validation_margin")} | {"penalty": PENALTY}
REPLAY_REQUIRED = ("full", "compose", "scope", "joint", "compute_placebo", "fixed_capacity")


def ids(observations):
    return [r[0] for r in observations]


def digest(data):
    return sha256(data).hexdigest()


def propose(arm, pre, public, event, fixed_upper):
    before = wrap(pre)
    trace = {"path": "no_event", "state": "NO_UPDATE", "selected": [], "fits": [],
             "validation": [], "decisions": [], "fit_ids": [], "gate_ids": [],
             "replay_ids": [], "split_ids": [], "scope_candidate": None, "fallback": False,
             "split_trials": 0, "parent": pre["parent"], "rolled_back": False}

    def result(post, *, prior=before, status="VALID", cause=None):
        return {"status": status, "cause": cause, "pre": prior, "post": post, "trace": trace}

    if arm == "frozen":
        trace["path"] = "frozen"
        return result(before)

    if arm == "retirement":
        states = []
        trace.update(path="scheduled_replacement", state="APPROVED")
        for roster in (public["old"], public["old"][-16:] + public["current"]):
            base = baseline({"arm": arm, "current": roster[-8:], "recent": roster[:16],
                             "parent": pre["parent"], "penalty": PENALTY, "margin": MARGIN})
            states.append(wrap(base["state"]))
            trace.setdefault("boundaries", []).append(base["trace"])
        return result(states[1], prior=states[0])

    if not event:
        return result(before)

    if arm == "purge":
        base = baseline({"arm": arm, "current": public["current"], "validation": public["validation"],
                         "cooccurring": [0, 1, 2], "penalty": PENALTY, "margin": MARGIN,
                         "edge_penalty": TRACK["graph_edge_penalty"]})
        trace.update(path="purge_and_regate", state="APPROVED", baseline=base["trace"],
                     gate_ids=ids(public["validation"]), fit_ids=ids(public["current"]))
        return result(wrap(base["state"]))

    if len(public["archive"]) < CFG["replay_rows"]:
        trace["path"] = "replay_insufficient"
        return result(None, status="INELIGIBLE", cause="REPLAY_INSUFFICIENT")

    selected = v2.targets({"event_detected": event, "ordered_candidates":
                           [0, 1, 2] if pre["parent"] == 0 else [0, 2, 1], "target_limit": TRACK["max_targets"]})
    replay = public["archive"][-CFG["replay_rows"]:]
    mix = public["old"][-(CFG["recent_old_rows"] - len(replay)):] + replay + public["current"]
    full_gate = public["validation"]
    trace.update(replay_ids=ids(replay), selected=selected, state="REJECTED")
    scope = None
    if arm in ("scope", "joint"):
        scope, trace["split_trials"] = learn_scope(mix, pre["weights"], TRACK["event_threshold"])
        trace["split_ids"] = ids(mix)
    if arm == "fixed_capacity":
        scope = {"boundary": 0.0, "upper": fixed_upper}
    trace["scope_candidate"] = scope
    gate = [row for row in full_gate if route(row[1], scope)] if scope is not None else full_gate
    if len(gate) < 4:
        scope, gate = None, full_gate
        trace["fallback"] = True
    trace["path"] = "scoped" if scope else "global"
    deployed_scope = {k: scope[k] for k in ("boundary", "upper")} if scope is not None else None
    fits = [row for row in mix if route(row[1], scope)] if scope is not None else mix
    trace.update(gate_ids=ids(gate), fit_ids=ids(fits))
    if not fits:
        return result(None, status="INVALID", cause="EMPTY_ROUTED_FIT")

    state = deepcopy(pre)
    candidate = wrap(state, deployed_scope, pre if scope else None)
    gated = arm in ("compose", "joint")
    check_local = gated or arm == "compute_placebo"

    def direct(node, side, coefficients):
        loss = v2.node_mse(node, coefficients, gate, pre["parent"])
        trace["validation"].append({"stage": "node", "node": node, "side": side,
            "kernel": "direct_node", "arity": [3, 1], "ids": ids(gate), "row_visits": len(gate), "scalar_losses": len(gate),
            "operands": digest(pack(coefficients)), "loss": loss})
        return loss

    def all_outputs(stage, node, side, model, roster):
        losses = errors(model, roster)
        trace["validation"].append({"stage": stage, "node": node, "side": side,
            "kernel": "all_outputs", "arity": [3, 4], "ids": ids(roster), "row_visits": len(roster), "scalar_losses": len(roster) * 4,
            "operands": digest(checkpoint_bytes(model)), "loss": losses})
        return losses["B_composed"]

    for node in selected:
        old = state["weights"][node]
        new = v2.fit_node(node, fits, pre["parent"], PENALTY)
        trace["fits"].append({"node": node, "ids": ids(fits), "arity": 3, "parent": pre["parent"],
                              "proposal": pack(new).hex()})
        prior_loss, new_loss = direct(node, "incumbent", old), direct(node, "proposal", new)
        margin = CFG["validation_margin"] if arm == "full" else MARGIN
        passed = new_loss + margin < prior_loss
        if node == 1 and check_local:
            old_comp = all_outputs("B_conjunct", node, "incumbent", candidate, gate)
            state["weights"][node] = new
            new_comp = all_outputs("B_conjunct", node, "proposal", candidate, gate)
            state["weights"][node] = old
            if gated:
                passed = passed and new_comp + MARGIN < old_comp
        if passed:
            state["weights"][node] = new
        trace["decisions"].append({"node": node, "accepted": passed})
    if arm != "full":
        pre_loss = all_outputs("end", None, "pre", before, full_gate)
        end_loss = all_outputs("end", None, "candidate", candidate, full_gate)
        if gated and end_loss > pre_loss + MARGIN:
            trace.update(path="rollback", state="ROLLED_BACK", rolled_back=True)
            return result(before)
    if any(d["accepted"] for d in trace["decisions"]):
        trace["state"] = "APPROVED"
    return result(candidate)


def run(packet):
    require_keys(packet, ("observations", "fixed_upper"))
    if type(packet["fixed_upper"]) is not bool:
        raise ValueError("fixed route coin must be boolean")
    observed = rows(packet["observations"])
    started = time.process_time()
    pre = v2.common_two({"pre": observed["reference"], "graph_validation": observed["graph-gate"]},
                        {"penalty": PENALTY, "edge_penalty": TRACK["graph_edge_penalty"]})
    state_bytes(pre)
    prefit_cpu = time.process_time() - started

    def exceeds(row):
        _, x, y = row
        return abs(v2.dot(pre["weights"][0], [1, x[0], x[3]]) - y[0]) > TRACK["event_threshold"]

    event = exceeds(observed["current"][0])
    public = {"old": observed["recent"], "archive": [r for r in observed["archive"] if exceeds(r)],
              "current": observed["current"], "validation": observed["validation"]}
    results = {}
    for arm in ARMS:
        started = time.process_time()
        try:
            record = propose(arm, pre, public, event, packet["fixed_upper"])
            if record["post"] is not None:
                checkpoint_bytes(record["post"])
        except (ArithmeticError, ValueError) as exc:
            record = {"status": "INVALID", "cause": f"ARM_NUMERIC:{type(exc).__name__}",
                      "pre": wrap(pre), "post": None, "trace": {"path": "error"}}
        record["mechanism_cpu_seconds"] = time.process_time() - started
        results[arm] = record
    return {"prefit_cpu_seconds": prefit_cpu, "pre": wrap(pre), "event": event, "arms": results,
            "cpu_seconds": time.process_time()}


if __name__ == "__main__":
    print(canonical(run(decode(sys.stdin.buffer.read()))).decode("ascii"))
