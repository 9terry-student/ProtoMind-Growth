"""Recalculate formative endpoints from original checkpoints and query rows."""
import argparse
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
from statistics import mean, variance
from struct import pack

from cycle15_followup_b.audit import KEYS, load, prediction, require_close

SOURCE = Path("evidence/c15_followup_b")
PAIRS = (("compose", "full"), ("scope", "full"), ("joint", "full"), ("joint", "scope"),
         ("joint", "compose"), ("joint", "retirement"), ("joint", "purge"),
         ("compose", "frozen"), ("compose", "compute_placebo"), ("scope", "fixed_capacity"),
         ("joint", "frozen"), ("compute_placebo", "full"))


def payload(model):
    raw = b""
    for state in (model["state"], model["fallback"]):
        if state is not None:
            raw += pack("<9db", *(x for weights in state["weights"] for x in weights), state["parent"])
    scope = model["scope"]
    return raw + (pack("<dB", scope["boundary"], scope["upper"]) if scope else b"")


def score(pre, post, rows):
    before = [prediction(pre, row) for row in rows]
    after = [prediction(post, row) for row in rows]
    result = {}
    for i, key in enumerate(KEYS):
        target = [row[2][1 if i == 3 else i] for row in rows]
        n = len(target)
        center = fsum(target)/n
        sst = fsum((y-center)**2 for y in target)
        result[key] = {"n": n, "SST": sst, "target_variance_ddof0": sst/n}
        for phase, predicted in (("pre", before), ("post", after)):
            sse = fsum((y-p[i])**2 for y, p in zip(target, predicted, strict=True))
            result[key][phase] = {"SSE": sse, "MSE": sse/n, "R2": 1-sse/sst}
        result[key]["delta_post_minus_pre"] = difference(result[key]["post"], result[key]["pre"])
        drift = [b[i]-a[i] for a, b in zip(before, after, strict=True)]
        result[key]["function_drift_MSE"] = fsum(x*x for x in drift)/n
        result[key]["function_drift_max_abs"] = max(map(abs, drift))
    return result


def difference(left, right):
    return {key: left[key]-right[key] for key in ("SSE", "MSE", "R2")}


def workload(arm, trace):
    if "validation_calls" in trace:
        direct = sum(call["rows"] for call in trace["validation_calls"] if call["kernel"] == "direct_node")
        all_outputs = sum(call["rows"] for call in trace["validation_calls"] if call["kernel"] == "all_outputs")
        passes = len(trace["validation_calls"])
    elif arm == "purge":
        direct, all_outputs = trace["gate_rows"]*trace["gate_evaluations"], 0
        passes = trace["gate_evaluations"]
    elif arm == "retirement":
        direct, all_outputs, passes = 0, 0, 0
    elif arm == "full":
        passes = trace["validation_passes"]
        direct, all_outputs = 12*passes, 0
    else:
        gate_rows = len(trace["validation_ids"])
        direct = 2*len(trace["decisions"])*gate_rows
        composed_checks = sum(d["composed_B_mse"] is not None for d in trace["decisions"])
        all_outputs = 2*(gate_rows+len(trace["held_out_of_scope_validation_ids"])) + 2*composed_checks*gate_rows
        passes = trace["validation_passes"]
    return {"direct_node_row_visits": direct, "all_output_row_visits": all_outputs,
            "scalar_squared_losses": direct+4*all_outputs, "kernel_calls": passes}


def decompose(arm, pre, post, trace, queries, usage):
    decisions = trace.get("decisions", [])
    attempts = trace["fit_calls"] if arm == "retirement" else len(decisions)
    approved = attempts if arm == "retirement" else sum(
        decision.get("accepted", decision.get("gate_open", False)) for decision in decisions)
    rolled_back = trace["path"] == "joint_rollback"
    scoped = post["scope"] is not None
    route_matrix = {group: {"n": len(rows), "routed_new": sum(
        not scoped or (r[1][2] > post["scope"]["boundary"]) == post["scope"]["upper"] for r in rows)}
        for group, rows in queries.items()}
    errors = route_matrix["prior"]["routed_new"] + (route_matrix["current"]["n"] - route_matrix["current"]["routed_new"])
    coefficients = {key: pre["state"]["weights"][i] != post["state"]["weights"][i]
                    or (scoped and pre["state"]["weights"][i] != post["fallback"]["weights"][i])
                    for i, key in enumerate(("A", "B", "C"))}
    return {"update_opportunities": trace["updates_offered"], "node_attempts": attempts,
            "post_reference_node_attempts": attempts//2 if arm == "retirement" else attempts,
            "gate_approvals_including_retirement_autocommit": approved,
            "post_reference_approvals": approved//2 if arm == "retirement" else approved,
            "proposal_approvals_after_rollback": 0 if rolled_back else approved,
            "rolled_back": rolled_back, "coefficients_changed": coefficients,
            "parent_changed": pre["state"]["parent"] != post["state"]["parent"],
            "checkpoint_unchanged": pre == post, "scope_deployed": scoped, "scope": post["scope"],
            "route_counts_including_default_global": route_matrix,
            "default_global_inclusive_error": errors/sum(len(rows) for rows in queries.values()),
            "scoped_error": errors/sum(len(rows) for rows in queries.values()) if scoped else None,
            "scores": {group: score(pre, post, rows) for group, rows in queries.items()},
            "resource": {**usage, **workload(arm, trace), "fit_calls": trace["fit_calls"],
                         "scope_fit_rows": trace.get("split_rows", 0),
                         "scope_split_trials": trace.get("scope_split_trials", 0),
                         "fit_rows_by_target": len(trace["fit_ids"]) if "fit_ids" in trace else None,
                         "post_packed_coefficient_bytes": 8*(9+9*scoped),
                         "post_packed_parent_bytes": 1+scoped,
                         "post_packed_routing_bytes": 9*scoped,
                         "post_packed_model_bytes": len(payload(post)),
                         "post_model_JSON_bytes": len(json.dumps(post, separators=(",", ":")).encode())}}


def comparisons(worlds):
    result = {}
    for left, right in PAIRS:
        per_world = {}
        for world, record in worlds.items():
            arms = record["arms"]
            if left not in arms or right not in arms:
                continue
            first, second = arms[left]["scores"], arms[right]["scores"]
            per_world[world] = {group: {key: difference(first[group][key]["post"], second[group][key]["post"])
                                      for key in KEYS} for group in first}
        if not per_world:
            continue
        summaries = {}
        for family in ("all", *sorted({record["family"] for record in worlds.values()})):
            paired = [value for world, value in per_world.items() if family in ("all", worlds[world]["family"])]
            summaries[family] = {group: {key: {metric: {
                "n": len(values), "mean": mean(values), "sample_variance": variance(values),
                "min": min(values), "max": max(values), "positive": sum(v > 0 for v in values),
                "negative": sum(v < 0 for v in values), "zero": sum(v == 0 for v in values)}
                for metric in ("SSE", "MSE", "R2")
                for values in [[p[group][key][metric] for p in paired]]} for key in KEYS}
                for group in ("prior", "current")}
        result[f"{left}_minus_{right}"] = {"worlds": per_world, "summary": summaries}
    return result


def original():
    root = SOURCE / "development"
    results = load(root / "RESULTS.json")
    audit = load(SOURCE / "NUMERICAL_AUDIT.json")
    records = {}
    checks = 0
    for world, result in results["worlds"].items():
        folder = root / world.replace("/", "_")
        queries = load(folder / "queries.json")
        checkpts = {arm: load(folder/f"{arm}.json") for arm in result["arms"]}
        arms = {}
        for arm, observed in result["arms"].items():
            checkpoint = checkpts[arm]
            if (checkpoint["world"], checkpoint["arm"]) != (world, arm):
                raise ValueError("checkpoint binding mismatch")
            pre, post = checkpoint["pre"], checkpoint["post"]
            recomputed = decompose(arm, pre, post, observed["trace"], queries, observed["resource"])
            for group, scores in recomputed["scores"].items():
                for phase in ("pre", "post"):
                    require_close({key: d[phase]["R2"] for key, d in scores.items()}, observed[group][phase])
                    checks += len(KEYS)
                require_close({key: d["delta_post_minus_pre"]["R2"] for key, d in scores.items()}, observed[group]["delta"])
                checks += len(KEYS)
            require_close({"error": recomputed["default_global_inclusive_error"]}, {"error": observed["scope_error"]})
            if observed["C_preserved"] == recomputed["coefficients_changed"]["C"]:
                raise ValueError("recorded C mismatch")
            checks += 2
            arms[arm] = recomputed
        records[world] = {"family": result["family"], "common_prefit_cpu_seconds": result["common_prefit_cpu_seconds"],
                          "scope_joint_post_checkpoint_identical": checkpts["scope"]["post"] == checkpts["joint"]["post"],
                          "arms": arms}
    if audit["worlds"] != len(records):
        raise ValueError("numerical audit roster mismatch")
    for world, record in records.items():
        for pair, values in audit["paired_world_deltas"][world].items():
            for group in ("prior", "current"):
                for node in KEYS:
                    def r2(arm):
                        return record["arms"][arm]["scores"][group][node]["post"]["R2"]
                    if pair == "interaction":
                        actual = r2("joint")-r2("scope")-r2("compose")+r2("full")
                    else:
                        left, right = pair.split("-")
                        actual = r2(left)-r2(right)
                    require_close({"R2": actual}, {"R2": values[f"{group}_{node}"]})
                    checks += 1
    hashes = {p.relative_to(SOURCE).as_posix(): sha256(p.read_bytes()).hexdigest()
              for p in sorted([*root.rglob("*.json"), SOURCE/"NUMERICAL_AUDIT.json"])}
    return {"scope": "FROZEN_FORMATIVE_WORLDS_ONLY", "arithmetic_checks": checks, "input_sha256": hashes,
            "worlds": records, "paired_contrasts": comparisons(records)}


def write(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(data, out, allow_nan=False, separators=(",", ":"))
        out.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    write(parser.parse_args().output, original())
