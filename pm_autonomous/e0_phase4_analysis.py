"""Recount the fixed Phase 4 events and verify the candidate power calculation."""
from collections import Counter, defaultdict
from contextlib import closing
from fractions import Fraction
from itertools import product
from math import comb, fsum
from pathlib import Path
import json
import sqlite3
import sys

from .core import digest, load_json
from .e0_development_fixture import require
from .e0_phase4_candidate import LEASE_AGENT, isolated_protocol, verified_bytes, verify_bundle


def exact_power(planning, *, favorable=None, unfavorable=None):
    n = planning["pairs"]
    win = Fraction(favorable or planning["favorable"])
    loss = Fraction(unfavorable or planning["unfavorable"])
    alpha = Fraction(planning["family_alpha"]) / planning["comparisons"]
    threshold = Fraction(planning["minimum_observed_risk_difference"])
    odds = float(win / (win + loss))
    discordance = float(win + loss)
    significance, joint = [], []
    for d in range(1, n + 1):
        null_tail = 0
        weight = comb(n, d) * discordance**d * (1 - discordance)**(n - d)
        for k in range(d, -1, -1):
            count = comb(d, k)
            null_tail += count
            if Fraction(null_tail, 2**d) > alpha:
                break
            mass = weight * count * odds**k * (1 - odds)**(d - k)
            significance.append(mass)
            if (2 * k - d) >= n * threshold:
                joint.append(mass)
    count = planning["comparisons"]
    return {"significance": fsum(significance), "joint": fsum(joint),
            "family_significance_lower_bound": max(0, 1 - count * (1 - fsum(significance))),
            "family_joint_lower_bound": max(0, 1 - count * (1 - fsum(joint)))}


def indexed(rows, fields, expected):
    keys = [tuple(row[field] for field in fields) for row in rows]
    require(len(keys) == len(set(keys)) and set(keys) == set(expected),
            "missing, duplicate, or unexpected raw events for " + "/".join(fields))
    return dict(zip(keys, rows))


def rule_status(candidate, samples, margin):
    rule = candidate["rule"]
    sides, gains = [], []
    for row in samples:
        side = int(row["sensor_value"] >= rule["cut"])
        predicted = row["target_value"] + rule["delta"][side]
        value = row["truth"]
        sides.append(side)
        gains.append((value - row["baseline"])**2 - (value - predicted)**2)
    return candidate["formation_gain"] > margin and set(sides) == {0, 1} and fsum(gains) / len(gains) > margin


def classify_reuse(retrieved, used, truth, baseline, prediction, margin):
    if not retrieved:
        require(not used, "unretrieved rule was used")
        return "not_retrieved"
    if not used:
        return "retrieved_not_used"
    gain = (truth - baseline)**2 - (truth - prediction)**2
    return "used_with_gain" if gain > margin else "used_no_gain"


def recount(events, plan):
    grouped = defaultdict(list)
    positions = {}
    allowed = {"question", "policy", "action", "outcome", "formation", "verification_case",
               "verification", "storage", "retrieval", "reuse_action", "reuse_outcome", "forbidden_field"}
    for index, event in enumerate(events):
        require(event["event"] in allowed, "unexpected raw event")
        grouped[event["event"]].append(event)
        positions[id(event)] = index
    require(len(grouped["forbidden_field"]) == 1 and events[-1]["event"] == "forbidden_field"
            and events[-1]["exit_code"] == 1 and "evaluation_truth" in events[-1]["stderr"],
            "evaluation isolation probe missing")
    worlds, arms = plan["formation_seeds"], plan["mechanism_arms"]
    seeds, holds = plan["reuse_seeds"], plan["verification_seeds"]
    require(len(set(worlds + holds + seeds)) == len(worlds + holds + seeds), "fixture seed clusters overlap")
    margin = plan["minimum_prediction_gain"]
    pairs = list(product(worlds, arms))
    kinds = ("question", "policy", "action", "outcome")
    staged = {kind: indexed(grouped[kind], ("world", "arm"), pairs) for kind in kinds}
    differences, accepted = Counter(), Counter()
    for world, arm in pairs:
        base = (world, "A")
        key = (world, arm)
        sequence = [positions[id(staged[kind][key])] for kind in kinds]
        require(sequence == sorted(sequence), "policy/act/outcome chronology")
        question = staged["question"][key]
        original = staged["question"][base]
        require(question == {**original, "arm": arm}, "question, state, observation or RNG drift")
        decision = staged["policy"][key]
        offer, q = decision["offered"], question["selected"]
        expected = q
        if arm == "FORM" and q is not None:
            original_wire = staged["policy"][base]["wire_order"]
            require(decision["wire_order"] == ["wording", *reversed(original_wire)]
                    and set(original_wire) == set(q), "form intervention wire receipt")
            wording = offer.get("wording")
            require(isinstance(wording, str) and wording, "missing form perturbation")
            expected = {**q, "wording": wording}
        if arm == "FORECAST" and q is not None:
            low, high = q["predictions"]
            expected = {**q, "predictions": [low, 2 * low - high]}
        if arm == "DIRECTION" and q is not None:
            expected = {**q, "interventions": [(q["interventions"][0] + 1) % 5]}
        if arm in ("REMOVED", "F"):
            expected = None
        require(offer == decision["accepted"] == expected
                and decision["policy"] == ("F" if arm == "F" else "A")
                and decision["draw"] == plan["draws"][worlds.index(world)]
                and decision["input_sha256"] == digest({"policy": decision["policy"],
                                                        "draw": decision["draw"], "effective": offer}),
                "intervention missing at policy boundary")
        observed = staged["action"][key]["action"]
        require(decision["routed"] == observed and (not offer or offer["interventions"] == [observed]),
                "executed and routed interventions differ")
        differences[arm] += observed != staged["action"][base]["action"]
        accepted[arm] += arm == "F" or (arm == "REMOVED" and q is not None) or offer != q or (arm == "A" and q is not None)

    candidates = [(row["world"], row["rule_id"]) for row in grouped["formation"]]
    formed = indexed(grouped["formation"], ("world", "rule_id"), candidates)
    cases = indexed(grouped["verification_case"], ("world", "rule_id", "seed"),
                    [(*key, seed) for key in formed for seed in holds])
    verified = indexed(grouped["verification"], ("world", "rule_id"), formed)
    stored = indexed(grouped["storage"], ("world",), [(world,) for world in worlds])
    statuses = defaultdict(set)
    for (world, rule_id), row in formed.items():
        require(world in worlds and row["arm"] == "A" and digest(row["rule"]) == rule_id,
                "candidate identity or formation source drift")
        require(row["rule"]["action"] == staged["action"][world, "A"]["action"], "formation action mismatch")
        samples = [cases[world, rule_id, seed] for seed in holds]
        order = [staged["outcome"][world, "A"], row, *samples, verified[world, rule_id], stored[world,]]
        sequence = [positions[id(event)] for event in order]
        require(sequence == sorted(sequence), "formation and verification chronology")
        passed = rule_status(row, samples, margin)
        require(verified[world, rule_id]["passed"] is passed, "verification verdict disagreement")
        if passed:
            statuses[world].add(rule_id)
    for world in worlds:
        require(stored[world,]["rule_ids"] == sorted(statuses[world]), "candidate memory admission drift")

    modes = ("natural", "forced", "blocked")
    reuse_cases = list(product(worlds, seeds, modes))
    lookups = {kind: indexed(grouped[kind], ("world", "seed", "mode"), reuse_cases)
               for kind in ("retrieval", "reuse_action", "reuse_outcome")}
    counts = {mode: Counter() for mode in modes}
    rules = {row["rule_id"]: row["rule"] for row in formed.values()}
    positives = defaultdict(set)
    positive_reuse_seeds = set()
    use_and_change = Counter()
    changes = Counter()
    scored_outcomes = {}
    for world, seed, mode in reuse_cases:
        key = world, seed, mode
        trace = lookups["retrieval"][key]
        action = lookups["reuse_action"][key]
        after = lookups["reuse_outcome"][key]["observation"]
        sequence = [positions[id(event)] for event in (stored[world,], trace, action, lookups["reuse_outcome"][key])]
        require(sequence == sorted(sequence), "storage/retrieval/act/outcome chronology")
        mechanical = (seed, action["action"])
        require(scored_outcomes.setdefault(mechanical, after) == after, "paired environment result differs")
        blocked = lookups["retrieval"][world, seed, "blocked"]
        obs = trace["observation"]
        require(obs == blocked["observation"] and trace["baseline_action"] == blocked["action"]
                and action["action"] == trace["action"] and action["rule_id"] == trace["used_rule"],
                "unpaired reuse inputs or inconsistent executed action")
        require(len(trace["rules"]) == len(statuses[world])
                and {row["rule_id"] for row in trace["rules"]} == statuses[world],
                "wrong rule availability at retrieval")
        used = action["rule_id"]
        require(mode != "blocked" or (used is None and trace["action"] == trace["baseline_action"]),
                "blocked control applied a rule or changed action")
        require(used is None or used in statuses[world], "unverified rule in action")
        changes[mode] += action["action"] != blocked["action"]
        for row in trace["rules"]:
            rule_id = row["rule_id"]
            rule = rules[rule_id]
            target = rule["target"]
            expected = mode == "forced" or (mode == "natural" and
                        abs(row["baseline"] - row["prediction"]) >= plan["minimum_retrieval_gap"])
            require(row["retrieved"] is expected and row["target"] == target and row["action"] == rule["action"],
                    "spontaneous and forced retrieval confused")
            predicted = obs[target] + rule["delta"][int(obs[rule["sensor"]] >= rule["cut"])]
            require(row["prediction"] == predicted, "rule-specific prediction mismatch")
            applied = used == rule_id
            if applied:
                require(row["used"] is True and action["action"] == row["action"], "rule not used in executed action")
            result = classify_reuse(expected, applied, after[target], row["baseline"], predicted, margin)
            counts[mode][result] += 1
            if result == "used_with_gain":
                use_and_change[mode] += action["action"] != blocked["action"]
                if mode == "natural":
                    positives[world].add(rule_id)
                    positive_reuse_seeds.add(seed)
    categories = ("not_retrieved", "retrieved_not_used", "used_with_gain", "used_no_gain")
    admitted = set().union(*statuses.values())
    return {"mechanism_action_differences": dict(differences), "mechanism_delivered": dict(accepted),
            "candidate_occurrences": len(formed), "candidate_distinct_rules": len(rules),
            "verification_pass_occurrences": sum(map(len, statuses.values())),
            "verification_fail_occurrences": len(formed) - sum(map(len, statuses.values())),
            "admitted_distinct_rules": len(admitted),
            "reuse_by_mode": {mode: {key: counts[mode][key] for key in categories} for mode in modes},
            "action_changes_against_blocked": dict(changes),
            "natural_positive_formation_clusters": len(positives),
            "natural_positive_distinct_rules": len(set().union(*positives.values())),
            "natural_positive_reuse_seeds": sorted(positive_reuse_seeds),
            "used_with_gain_and_changed_action_by_mode": {mode: use_and_change[mode] for mode in modes},
            "fixed_formation_worlds": len(worlds), "formal_independent_pairs": 0}


def load_evidence(point):
    receipt = load_json(point / "RECEIPT.json")
    intent = json.loads(verified_bytes(point / "INTENT.json", receipt["intent_sha256"]))
    require(receipt["execution_authorized"] is intent["execution_authorized"] is False,
            "unbound Phase 4 measurement authority")
    hashes = verify_bundle(point, intent["bundle_sha256"])
    source = "pm_autonomous/e0_phase4_protocol.json"
    require(hashes[source] == intent["protocol_sha256"], "unbound Phase 4 protocol")
    plan = isolated_protocol(verified_bytes(point / "bundle" / source, hashes[source]))
    result = json.loads(verified_bytes(point / "EVENTS.json", receipt["events_sha256"]))
    require(digest(result) == receipt["result_digest"], "Phase 4 event object digest mismatch")
    with closing(sqlite3.connect((point.resolve() / "leases.sqlite").as_uri() + "?mode=ro", uri=True)) as lease:
        row = lease.execute("SELECT state,actual,telemetry_mode FROM leases WHERE id=? AND agent_id=? AND resource='cpu'",
                            (receipt["lease_id"], LEASE_AGENT)).fetchone()
    require(row == ("RELEASED", receipt["cpu_seconds"], "OBSERVED"), "Phase 4 CPU lease drift")
    return result["events"], plan


def compare_review(recounted, findings):
    natural = recounted["reuse_by_mode"]["natural"]
    expected = {
        "passed": recounted["verification_pass_occurrences"],
        "failed": recounted["verification_fail_occurrences"],
        "distinct_admitted": recounted["admitted_distinct_rules"],
        "natural_not_retrieved": natural["not_retrieved"],
        "natural_retrieved_not_used": natural["retrieved_not_used"],
        "natural_used_with_gain": natural["used_with_gain"],
        "natural_used_no_gain": natural["used_no_gain"],
        "natural_distinct_positive_rules": recounted["natural_positive_distinct_rules"],
        "action_differences": {arm: count for arm, count in recounted["mechanism_action_differences"].items()
                               if arm != "A"},
    }
    require(digest(findings) == digest(expected), "INDEPENDENT_REVIEW_MISMATCH")


if __name__ == "__main__":
    events, plan = load_evidence(Path(sys.argv[1]))
    result = recount(events, plan)
    result["power"] = exact_power(plan["planning"])
    result["power_at_effect_floor"] = exact_power(plan["planning"], favorable="0.225", unfavorable="0.075")
    print(json.dumps(result, indent=2, sort_keys=True))
