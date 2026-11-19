"""Audit the E0 pilot's allowed channels and calculate evidence from matched traces."""
import ast
from collections import Counter
from pathlib import Path
from statistics import mean

from .e0_inquiry_core import GAP, MARGIN, SOURCE, digest, prediction, side
from .e0_inquiry_runtime import ARMS, CONTRACT, WORKER, WORLD_SOURCE, load, pilot_seeds, sha_file, write_once
from .p18_contract import INFORMATION_FLOW_CHANNELS, audit_source_information_flow

CHANNELS = {
    "data": "Numeric pre/post observations and action IDs from frozen Origin E0. Checkpoints contain only local samples.",
    "prompts": "Core worker receives structured commands; D alone receives an external fixed control descriptor.",
    "teacher_signals": "Core sees no expected answer, labels, world handle, seed, variant, or evaluator audit categories.",
    "rewards": "No reward channel. A/F use statistics from prior numerical transitions.",
    "model_initialization": "Empty empirical models and receipts. All arms restore the same warmup checkpoint.",
    "memory": "No research memory, frozen tensors, external examples, or cross-seed state inside the Core.",
    "training_loss": "Measured squared sensor error and candidate-vs-pooled residuals, shared across arms.",
    "evaluation_path": "Supervisor owns simulator and replays a common held-out trajectory via predict-only calls.",
}


def audit_source():
    source = WORKER.read_text(encoding="utf-8")
    audit_source_information_flow(source, {"independent_core_discovery_claim": True, "initialization_regime": "COLD_START"})
    allowed = {"hashlib", "itertools", "json", "math", "sys", "time"}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules = [item.name for item in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module]
        else:
            modules = []
        if set(modules) - allowed:
            raise ValueError(f"Core import outside approved closure: {modules}")
        if isinstance(node, ast.Name) and node.id in {"open", "exec", "eval", "__import__"}:
            raise ValueError("Core contains an external read or dynamic execution primitive")
        if isinstance(node, ast.Attribute) and node.attr in {"environ", "argv", "__dict__"}:
            raise ValueError("Core contains an ambient input primitive")
    if set(CHANNELS) != set(INFORMATION_FLOW_CHANNELS):
        raise ValueError("P18 channel coverage")
    return CHANNELS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def arm_summary(records, arm, common, final):
    active = None
    expected_state = digest(common)
    questions, executed, changed_b, changed_c, discriminated, selected_updates = 0, 0, 0, 0, 0, 0
    generated_hypotheses = set()
    updates = []
    heldout = []
    for kind, row in records:
        if kind == "decision":
            require(active is None and row["policy"] == arm and row["state_sha256"] == expected_state,
                    "decision lineage")
            active = row
            for question in row["questions"]:
                q = question
                require(arm in ("A", "C") and q["source"] == SOURCE and q["generated_at"] == row["step"]
                        and q["state_sha256"] == expected_state and q["revision"] == row["revision"]
                        and q["observation"] == row["input"] and q["status"] == "generated"
                        and all(0 <= i < row["step"] for i in q["evidence"]["support_indices"])
                        and all(i in q["evidence"]["support_indices"] for i in q["evidence"]["anchor_indices"])
                        and q["interventions"] == [q["rule"]["action"]]
                        and q["predictions"] == [row["predictions"]["baseline"][q["rule"]["action"]][q["rule"]["target"]],
                                                prediction(q["rule"], row["input"])]
                        and abs(q["predictions"][1] - q["predictions"][0]) >= GAP,
                        "question provenance")
                generated_hypotheses.add(digest(q["rule"]))
            questions += len(row["questions"])
            selected = max(row["questions"], key=lambda q: q["score"], default=None)
            require(row["selected_id"] == (selected["id"] if selected else None), "question ranking")
            if arm == "A" and selected:
                require(row["effective"] == selected and row["action"] in selected["interventions"],
                        "question did not route the action")
                baseline_action = max(range(len(row["predictions"]["routed"])), key=lambda a: (
                    sum((v - x)**2 for v, x in zip(row["predictions"]["routed"][a], row["input"])), -a))
                changed_b += row["action"] != baseline_action
                changed_c += row["action"] != (selected["rule"]["action"] + 1) % common["actions"]
            if arm == "C" and selected:
                require(row["effective"]["source"] == "SUBSTITUTED_CONTROL"
                        and row["effective"]["parent_id"] == selected["id"]
                        and row["action"] == (selected["rule"]["action"] + 1) % common["actions"]
                        and row["effective"]["target"] == (selected["rule"]["target"] + 1) % common["width"],
                        "invalid C substitution")
            if arm == "D":
                require(row["effective"]["source"] == "EXTERNAL_FIXED_CONTROL" and row["action"] == 0,
                        "fixed external question drift")
        elif kind == "outcome":
            require(active is not None and active["step"] == row["step"], "outcome without an earlier decision")
            expected_state = row["post_state_sha256"]
            updates.extend(row["updates"])
            if row["executed_question_id"] is not None:
                require(arm == "A" and row["executed_question_id"] == active["selected_id"], "executed question binding")
                q = active["effective"]
                observed = row["observation"][q["rule"]["target"]]
                base, alternative = q["predictions"]
                effect = (observed - base)**2 - (observed - alternative)**2
                require(any(c["key"] == q["key"] and c["effect"] == effect for c in row["comparisons"]),
                        "missing comparison for executed question")
                executed += 1
                discriminated += abs(effect) >= MARGIN
                selected_updates += sum(u["candidate_key"] == q["key"] for u in row["updates"])
            active = None
        elif kind == "evaluation_prediction":
            require(active is None, "missing evaluation outcome")
            require(row["applied_rules"] == sorted(final["knowledge"]), "evaluation routing drift")
            active = row
        elif kind == "evaluation_outcome":
            require(active is not None and active["index"] == row["index"], "evaluation order")
            heldout.append((active, row["observation"]))
            active = None
    require(active is None and expected_state == digest(final), "final checkpoint lineage")
    require(len(updates) == final["revision"] - common["revision"], "knowledge revision count")
    all_losses = [((r["baseline"][r["action"]][i] - y)**2, (r["routed"][r["action"]][i] - y)**2)
                  for r, obs in heldout for i, y in enumerate(obs)]
    verified, reused = [], []
    for key in sorted(set(final["knowledge"]) - set(common["knowledge"])):
        rule = final["knowledge"][key]
        hits = []
        for row, obs in heldout:
            if row["action"] == rule["action"]:
                target = rule["target"]
                applied = row["routed"][rule["action"]][target]
                require(applied == prediction(rule, row["input"]), "learned prediction was not used")
                deltab = (row["baseline"][rule["action"]][target] - obs[target])**2 - (applied - obs[target])**2
                hits.append((side(row["input"], rule["sensor"], rule["cut"]), deltab))
        if hits:
            reused.append(key)
        if {s for s, _ in hits} == {0, 1} and mean(g for _, g in hits) > MARGIN:
            verified.append(key)
    return {
        "questions": questions, "distinct_hypothesis_candidates": len(generated_hypotheses),
        "executed_questions": executed, "discriminated_questions": discriminated,
        "changed_action_vs_matched_B": changed_b, "changed_action_vs_matched_C": changed_c,
        "selected_question_linked_updates": selected_updates,
        "promoted_rules": len(updates), "reused_new_rules": reused, "verified_new_rules": verified,
        "baseline_mse": mean(a for a, _ in all_losses), "routed_mse": mean(b for _, b in all_losses),
    }


def read_trace(path):
    import json
    head, records = "0" * 64, []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            actual = record.pop("sha256")
            require(record["previous"] == head and digest(record) == actual, "trace chain")
            head = actual
            records.append((record["kind"], record["payload"]))
    return head, records


def summarize(records, spec):
    def kind(tag):
        return [i for i, (name, _) in enumerate(records) if name == tag]

    common_index, = kind("common_checkpoint")
    common = records[common_index][1]
    starts = kind("restore")
    ends = kind("final_checkpoint")
    require(len(starts) == len(ends) == len(ARMS), "arm count")
    require(len(common["samples"]) == spec["warm_steps"], "warmup checkpoint length")
    summaries, eval_signatures = {}, []
    for arm, start, end, stop in zip(ARMS, starts, ends, starts[1:] + [len(records)]):
        require(records[start][1] == {"arm": arm, "state_sha256": digest(common), "revision": common["revision"]},
                "unmatched pre-intervention state")
        final = records[end][1]["checkpoint"]
        require(records[end][1]["arm"] == arm and len(final["samples"]) == spec["warm_steps"] + spec["intervention_steps"],
                "intervention checkpoint length")
        segment = records[start + 1:stop]
        counts = Counter(k for k, _ in segment)
        require(counts["decision"] == counts["outcome"] == spec["intervention_steps"]
                and counts["evaluation_prediction"] == counts["evaluation_outcome"] == spec["evaluation_steps"],
                "unequal interaction budget")
        signatures = [(k, v if k.endswith("outcome") else [v["index"], v["action"], v["input"]])
                      for k, v in segment if k.startswith("evaluation_")]
        eval_signatures.append(signatures)
        calls = 1 + sum(k in ("decision", "reset") for k, _ in records[:common_index])
        calls += counts["reset"] + counts["decision"] + counts["evaluation_prediction"]
        require(calls <= spec["max_environment_calls_per_arm"], "environment interaction ceiling")
        summaries[arm] = {"environment_calls": calls, **arm_summary(segment, arm, common, final)}
    require(all(rows == eval_signatures[0] for rows in eval_signatures), "held-out environment mismatch")
    return summaries


def compare(root):
    spec = load(CONTRACT)
    seeds = pilot_seeds(spec)
    result = {"registration": spec["registration"], "channels": audit_source(), "seeds": seeds, "rows": []}
    executor, reviewer = root / "executor", root / "reviewer"
    costs = {}
    for role in (executor, reviewer):
        intent = load(role / "INTENT.json")
        require(intent == {"role": role.name, "seeds": seeds, "official": False,
                           "spec_sha256": sha_file(CONTRACT), "core_sha256": sha_file(WORKER),
                           "world_sha256": sha_file(WORLD_SOURCE)}, "role contract binding")
        rows = load(role / "RESULT.json")
        require([r["seed"] for r in rows] == seeds, "role seed order")
        costs[role.name] = {r["seed"]: r for r in rows}
    for seed in seeds:
        lhs, records = read_trace(executor / f"{seed}.jsonl")
        rhs, _ = read_trace(reviewer / f"{seed}.jsonl")
        timing = {role: samples[seed]["cpu_seconds"] for role, samples in costs.items()}
        require(lhs == rhs == costs["executor"][seed]["trace_head"] == costs["reviewer"][seed]["trace_head"],
                "blind replay trace mismatch")
        require(all(0 <= t <= spec["seed_cpu_seconds"] for t in timing.values()), "invalid role timing")
        arms = summarize(records, spec)
        effects = {arm: arms[arm]["routed_mse"] - arms["A"]["routed_mse"] for arm in ARMS[1:]}
        result["rows"].append({"seed": seed, "trace_head": lhs, "cpu_seconds": timing, "arms": arms, "effects": effects})
    result["mean_effects"] = {arm: mean(r["effects"][arm] for r in result["rows"]) for arm in ARMS[1:]}
    result["primary_wins"] = sum(r["effects"]["B"] > spec["minimum_effect"] for r in result["rows"])
    a = [r["arms"]["A"] for r in result["rows"]]
    result["pilot_success"] = bool(sum(r["executed_questions"] for r in a) and
                                   sum(r["changed_action_vs_matched_B"] for r in a))
    write_once(root / "COMPARISON.json", result)


if __name__ == "__main__":
    import sys
    compare(Path(sys.argv[1]))
