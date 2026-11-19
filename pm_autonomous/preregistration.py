"""Deterministic, pre-seed facts and failure routes for partition preregistration."""

from collections import Counter
from fractions import Fraction
from itertools import accumulate, pairwise
from math import comb

from .core import canonical, digest


ADJUDICATION_FILE = "PARTITION_PREREG_ADJUDICATION.json"
FACTS_FILE = "PARTITION_PREREG_FACTS.json"
HOLD_FILE = "PARTITION_PREREG_REJECTION_HOLD.json"
REJECTION = "WAIT_PROTOCOL:p18_independent_empirical:independent_preregistration_review_rejected"

CONTRACT = "CONTRACT_MATH_STATISTICS"
INDEPENDENCE = "INFORMATION_FLOW_INDEPENDENCE"
UNSUPPORTED = "UNSUPPORTED_PROTOCOL"
MISREAD = "OBJECTIVE_REVIEWER_MISREAD"
INSUFFICIENT = "INSUFFICIENT_EVIDENCE"
INTEGRITY = "LEDGER_SLOT_INPUT_INTEGRITY"
UNKNOWN = "UNKNOWN_EXECUTION_OUTCOME"

ROUTES = {
    CONTRACT: "HOLD_FOR_DISTINCT_PREREGISTRATION",
    INDEPENDENCE: "QUARANTINE_FOR_INDEPENDENCE_AUDIT",
    UNSUPPORTED: "HOLD_FOR_SUPPORTED_PROTOCOL",
    MISREAD: "ONE_EXPLICIT_FRESH_CYCLE_SUCCESSION",
    INSUFFICIENT: "HOLD_FOR_INDEPENDENT_EVIDENCE",
    INTEGRITY: "HALT_AND_VERIFY_EVIDENCE_CHAIN",
    UNKNOWN: "HALT_AND_RECONCILE_EXECUTION",
}
OBJECTION_TYPES = ("FACT", CONTRACT, INDEPENDENCE, UNSUPPORTED, INSUFFICIENT, INTEGRITY, UNKNOWN)


def partition_facts(proposal, lock, protocol):
    """Enumerate the registered candidate domain without an issued seed or role implementation."""
    world = lock["partition_plan"]["replay"]["world_mapping"]
    count, actions, target = (world[key] for key in ("candidates", "actions", "survivor_target"))
    facts = {"candidates": count, "actions": actions, "survivor_target": target}
    fixture_sizes = {}
    for name, partitions in world["partitions"].items():
        fixture_sizes[name] = []
        for action, buckets in enumerate(partitions):
            intervals = list(pairwise(accumulate(buckets, initial=0)))
            members = [candidate for start, end in intervals for candidate in range(start, end)]
            prefix = f"{name}.action.{action}"
            histogram = Counter(buckets)
            facts.update({
                f"{prefix}.bucket_count": len(intervals),
                f"{prefix}.candidate_total": len(members),
                f"{prefix}.covers_all_candidates": members == list(range(count)),
                f"{prefix}.bucket_size_histogram": ", ".join(
                    f"{size}:{histogram[size]}" for size in sorted(histogram)
                ),
                f"{prefix}.max_bucket_size": max(buckets),
                f"{prefix}.target_mass": sum(size for size in buckets if size <= target),
            })
            fixture_sizes[name].append([end - start for start, end in intervals for _ in range(start, end)])

    wins = 0
    for name, vectors in world["partitions"].items():
        for shift in range(actions):
            logical = [(physical - shift) % actions for physical in range(actions)]
            scores = {
                "minimax": [max(vectors[index]) for index in logical],
                "outcome_count": [-len(vectors[index]) for index in logical],
                "threshold_mass": [-sum(size <= target for size in fixture_sizes[name][index]) for index in logical],
            }
            first, second = [min(range(actions), key=scores[rule].__getitem__) for rule in world["rankings"]]
            first_sizes, second_sizes = [fixture_sizes[name][logical[action]] for action in (first, second)]
            prefix = f"{name}.shift.{shift}"
            facts.update({
                f"{prefix}.first_physical_action": first,
                f"{prefix}.second_physical_action": second,
                f"{prefix}.same_action": first == second,
                f"{prefix}.first_all_pass": max(first_sizes) <= target,
                f"{prefix}.second_all_pass": max(second_sizes) <= target,
            })
            if name == "primary":
                wins += sum(a <= target < b for a, b in zip(first_sizes, second_sizes, strict=True))

    n = proposal["dev_seed_count"]
    plan = proposal["statistical_plan"]
    alternative = Fraction(str(plan["alternative_win_probability"]))
    required = plan["minimum_wins"]
    size = Fraction(sum(comb(n, k) for k in range(required, n + 1)), 2 ** n)
    power = sum(comb(n, k) * alternative ** k * (1 - alternative) ** (n - k) for k in range(required, n + 1))
    fixture = Fraction(wins, count * actions)
    facts.update({
        "control.changed_actions": sum(a != b for a, b in zip(
            world["partitions"]["primary"], world["partitions"]["control"], strict=True,
        )),
        "primary.strict_win_fraction": str(fixture),
        "statistics.dev_seed_count": n,
        "statistics.minimum_wins": required,
        "statistics.min_effect": str(Fraction(str(plan["min_effect"]))),
        "statistics.null_tail": str(size),
        "statistics.alternative": str(alternative),
        "statistics.alternative_power": str(power),
        "statistics.alpha": str(Fraction(str(plan["alpha"]))),
        "statistics.minimum_power": str(Fraction(str(plan["minimum_power"]))),
        "workload.prediction_cells": 2 * count * actions * n,
        "workload.projected_seconds": str(Fraction(str(proposal["development_budget"]["setup_seconds"])) + n * sum(
            Fraction(str(proposal["development_budget"][key]))
            for key in ("executor_seconds_per_seed", "reviewer_seconds_per_seed")
        )),
        "workload.wall_seconds": str(Fraction(str(protocol["wall_seconds"]))),
    })
    if (
        any(not value for key, value in facts.items() if key.endswith(".covers_all_candidates"))
        or any(not value for key, value in facts.items()
               if key.startswith("control.shift.") and key.endswith((".same_action", "_all_pass")))
        or facts["control.changed_actions"] != 1 or not 0 <= plan["min_effect"] < 1
        or fixture != Fraction(lock["partition_plan"]["fixture_win_fraction"]) or alternative > fixture
        or size > Fraction(str(plan["alpha"])) or power < Fraction(str(plan["minimum_power"]))
        or facts["workload.prediction_cells"] != lock["partition_plan"]["prediction_cells"]
        or Fraction(facts["workload.projected_seconds"]) > Fraction(facts["workload.wall_seconds"]) * Fraction(4, 5)
    ):
        raise RuntimeError("INTEGRITY_FAILURE:independent preregistration facts disagree with the validated contract")
    return {"schema": "pm_partition_prereg_facts_v1", "lock_digest": digest(lock), "facts": facts}


# The archived v1 response used prose. Pin the whole original response before
# transcribing its only objection, so an additional objection can never be ignored.
C22_LEGACY_RESPONSE_DIGEST = "44a20d15b285eeef48f2c310a735d5e979485a4932ca3822d4d52f20a2b1f427"


def rejection_decision(review, facts):
    """Compare the original objections. Preserve every rejection and its full findings."""
    if review["verdict"] != "REJECTED":
        raise RuntimeError("INTEGRITY_FAILURE:rejection decision requires an original rejection")
    objections = review.get("objections")
    if objections is None and digest(review) == C22_LEGACY_RESPONSE_DIGEST:
        evidence = "The control fixture is invalid: its second action lists only 24 groups of four, covering 96 of 120 candidates and preventing verification of the all-pass control."
        if evidence not in review["findings"]:
            raise RuntimeError("INTEGRITY_FAILURE:legacy objection transcription drift")
        objections = [
            {"kind": "FACT", "fact": key, "observed": value, "evidence": evidence}
            for key, value in (("control.action.1.bucket_count", 24), ("control.action.1.candidate_total", 96))
        ]
    comparisons = []
    categories = set()
    for objection in objections or []:
        kind = objection["kind"]
        if kind != "FACT":
            categories.add(kind)
            continue
        key = objection["fact"]
        if key not in facts:
            categories.add(INSUFFICIENT)
            continue
        verified = facts[key]
        mismatch = canonical(verified) != canonical(objection["observed"])
        comparisons.append({**objection, "verified": verified, "contradicted": mismatch})
        if not mismatch:
            categories.add(CONTRACT)
    if not objections:
        categories.add(INSUFFICIENT)
    if not categories:
        categories.add(MISREAD)
    return {
        "verdict": "REJECTED",
        "findings": review["findings"],
        "objections": objections,
        "fact_comparisons": comparisons,
        "categories": sorted(categories),
        "routes": sorted(ROUTES[category] for category in categories),
        "same_cycle_reviewer_rechecks": 0,
        "execution_authorized": False,
    }

