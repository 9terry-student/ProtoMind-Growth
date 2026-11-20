"""Read frozen E0 pilot traces without issuing inputs or running a world."""

from collections import Counter
from hashlib import sha256
import argparse
import json
from pathlib import Path
from statistics import mean


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_trace(path):
    head, records = "0" * 64, []
    for line in path.read_bytes().splitlines():
        record = json.loads(line)
        claimed = record.pop("sha256")
        if record["previous"] != head or digest(record) != claimed:
            raise ValueError(f"Broken trace chain: {path.name}, row {len(records) + 1}")
        head = claimed
        records.append((record["kind"], record["payload"]))
    return head, records


def linked_selection(decision, outcome, sample, observation):
    """Identify links supported by separately ordered records, before checking promotion."""
    selected_id = decision.get("selected_id")
    matches = [q for q in decision.get("questions", []) if q.get("id") == selected_id]
    question = matches[0] if selected_id and len(matches) == 1 else None
    outcome = outcome or {}
    stages = {
        "observation": observation is not None and observation == decision.get("input"),
        "core_question_record": bool(question and question.get("source") == "PROTOMIND_CORE_GENERATED"
                                     and question.get("observation") == decision.get("input")
                                     and question.get("state_sha256") == decision.get("state_sha256")
                                     and question.get("generated_at") == decision.get("step")),
        "effective_question_field": bool(question and question == decision.get("effective")
                                         and decision.get("action") in question.get("interventions", [])),
        "action_response": bool(selected_id and outcome.get("executed_question_id") == selected_id
                                and outcome.get("step") == decision.get("step")
                                and "action" in decision and "observation" in outcome
                                and sample == [decision.get("input"), decision["action"], outcome["observation"]]),
    }
    return question, stages


def audit_seed(records):
    arms = {}
    arm = None
    for kind, row in records:
        if kind == "restore":
            arm = row["arm"]
            arms[arm] = []
        if arm is not None:
            arms[arm].append((kind, row))
    a = arms["A"]
    final = next(row["checkpoint"] for kind, row in a if kind == "final_checkpoint")
    common = next(row for kind, row in records if kind == "common_checkpoint")
    a_decisions = [row for kind, row in a if kind == "decision"]
    c_decisions = {row["step"]: row for kind, row in arms["C"] if kind == "decision"}
    counts = Counter()
    selected = []
    seen_candidates = set()
    latest_observation = None
    for index, (kind, decision) in enumerate(a):
        if kind in {"reset", "outcome"}:
            latest_observation = decision["observation"]
        if kind != "decision":
            continue
        if decision.get("selection_status") != "selected" and decision.get("selected_id") is None:
            counts["no_selected_question"] += 1
            continue
        counts["selected"] += 1
        following_kind, following = a[index + 1] if index + 1 < len(a) else (None, None)
        outcome = following if following_kind == "outcome" else None
        step = decision["step"]
        sample = final["samples"][step] if step < len(final["samples"]) else None
        question, links = linked_selection(decision, outcome, sample, latest_observation)
        counts.update({key: int(value) for key, value in links.items()})
        if not all(links.values()):
            continue
        fallback = max(enumerate(decision["predictions"]["routed"]), key=lambda pair: (
            sum((pred - obs) ** 2 for pred, obs in zip(pair[1], decision["input"])), -pair[0],
        ))[0]
        counts["action_changed_vs_same_decision_fallback"] += decision["action"] != fallback
        counts["action_unchanged_vs_same_decision_fallback"] += decision["action"] == fallback
        candidate = digest(question["rule"])
        counts["repeated_exact_rule_candidate"] += candidate in seen_candidates
        seen_candidates.add(candidate)
        control = c_decisions.get(step, {})
        counts["same_logged_state_diagnosis_and_draw_as_c"] += all(
            decision.get(key) == control.get(key) for key in ("state_sha256", "input", "predictions", "draw")
        )
        target = question["rule"]["target"]
        observed = outcome["observation"][target]
        base, alternate = question["predictions"]
        effect = (observed - base) ** 2 - (observed - alternate) ** 2
        counts["recomputed_question_outcome"] += any(
            x["key"] == question["key"] and x["effect"] == effect for x in outcome.get("comparisons", [])
        )
        selected.append((step, question))

    promotions = [(row["step"], update) for kind, row in a if kind == "outcome" for update in row.get("updates", [])]
    evaluation = []
    for (kind, prediction), (next_kind, observation) in zip(a, a[1:]):
        if kind == "evaluation_prediction" and next_kind == "evaluation_outcome" and (
            prediction["index"] == observation["index"]
        ):
            evaluation.append((prediction, observation["observation"]))

    applied, met_pilot_verification = set(), set()
    for claim, rule in final["knowledge"].items():
        if claim in common["knowledge"]:
            continue
        action, target = rule["action"], rule["target"]
        hits = []
        for row, outcome in evaluation:
            if row["action"] != action or claim not in row.get("applied_rules", []):
                continue
            side = int(row["input"][rule["sensor"]] >= rule["cut"])
            baseline, routed = row["baseline"][action][target], row["routed"][action][target]
            if routed == row["input"][target] + rule["delta"][side]:
                hits.append((side, (baseline - outcome[target]) ** 2 - (routed - outcome[target]) ** 2))
        if hits:
            applied.add(claim)
        promoted = any(u["claim"] == claim and u["rule"] == rule for _, u in promotions)
        if promoted and {side for side, _ in hits} == {0, 1} and mean(delta for _, delta in hits) > 0.0025:
            met_pilot_verification.add(claim)

    counts["intervention_decisions"] = len(a_decisions)
    counts["promoted"] = len(promotions)
    counts["promoted_on_selected_step"] = sum(
        any(step == at and q["key"] == update["candidate_key"] and q["rule"] == update["rule"]
            for at, q in selected) for step, update in promotions
    )
    counts["selected_with_linked_promotion"] = sum(
        any(step <= at and q["key"] == u["candidate_key"] and q["rule"] == u["rule"] for at, u in promotions)
        for step, q in selected
    )
    counts["new_rules_applied_in_heldout"] = len(applied)
    counts["new_rules_meeting_heldout_pilot_criterion"] = len(met_pilot_verification)
    counts["external_fixed_questions"] = sum(
        (row.get("effective") or {}).get("source") == "EXTERNAL_FIXED_CONTROL"
        for kind, row in arms["D"] if kind == "decision"
    )
    counts["substituted_questions"] = sum(
        (row.get("effective") or {}).get("source") == "SUBSTITUTED_CONTROL" for row in c_decisions.values()
    )
    counts["removal_arm_decisions"] = sum(kind == "decision" for kind, _ in arms["B"])
    return counts


def audit_pilot(root, frozen_comparison):
    registration = json.loads(frozen_comparison.read_bytes())
    totals = Counter()
    heads = {}
    if registration["seeds"] != [row["seed"] for row in registration["rows"]]:
        raise ValueError("Frozen pilot denominator does not match trace registrations")
    for row in registration["rows"]:
        seed, expected = row["seed"], row["trace_head"]
        actual, records = read_trace(root / "executor" / f"{seed}.jsonl")
        reviewer, _ = read_trace(root / "reviewer" / f"{seed}.jsonl")
        if actual != expected or reviewer != actual:
            raise ValueError(f"Trace head or replay mismatch: {seed}")
        heads[str(seed)] = actual
        totals.update(audit_seed(records))
    return {
        "contract": "pm_e0_self_inquiry_v1",
        "verdict": "NEEDS_MORE_EVIDENCE",
        "execution_authorized": False,
        "trace_heads": heads,
        "counts": dict(totals),
        "missing": [
            "Independently logged diagnostic and question delivery event before action selection.",
            "Matched original, substitute and removal at each decision with frozen diagnosis and RNG state.",
            "Independent verification receipt followed by a separate rule-access-only reuse intervention.",
            "Invariant diagnosis, unstable noise and explicit Core abstention controls.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("frozen_comparison", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit_pilot(args.pilot, args.frozen_comparison), indent=2))


if __name__ == "__main__":
    main()
