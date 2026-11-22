"""Select an eligible synthetic research branch at the start of a new cycle."""

from __future__ import annotations
from collections import Counter
import re


# Scores describe scoped assays that can be tested with independent CPU development
# roots. The order is falsifiability, expected information, P18, controls, cost,
# and follow-up potential (0–2, higher is better). Novelty comes from lane history.
TOPICS = {
    "A": ("Core self-questioning and knowledge acquisition",
          "Observation-only Core question removal/replacement; hold action/observation budgets fixed.",
          (2, 2, 2, 2, 1, 2)),
    "B": ("Blind relation discovery and compositional generalization",
          "Hide rule labels and hold out entire combinations; compare with a matched lookup or decoder.",
          (2, 2, 2, 2, 2, 2)),
    "C": ("Active causal interventions and experiment selection",
          "Equal intervention budgets on matched graphs with observationally equivalent rival mechanisms.",
          (2, 2, 2, 2, 2, 2)),
    "D": ("Nonlinguistic concept and representation formation",
          "Evaluate transfer of a representation to new observations without supplying concept labels.",
          (2, 1, 2, 2, 2, 2)),
    "E": ("Memory formation, revision, retrieval and routing",
          "Ablate routing or revision under a matched storage and experience budget.",
          (2, 2, 1, 2, 2, 2)),
    "F": ("Persistent world-model learning and nonlinear relations",
          "Hold out nonlinear regimes and test adaptation and retention with equal experience.",
          (2, 2, 1, 2, 1, 2)),
    "G": ("Competing hypotheses and counterexample-driven revision",
          "Compare rival-hypothesis revision with an equal-budget single-hypothesis learner.",
          (2, 2, 2, 2, 2, 2)),
}
CRITERIA = ("falsifiability", "expected_information", "p18", "controls", "cost", "follow_up")
LEGACY_TOPIC = "legacy_covariance_scorer"
CORE_TRACK = "core_functional"
METHOD_TRACK = "independent_method"
CORE_CASES = ("noisy_threshold", "shifted_observations", "distractor_competition")


def family(entry: dict) -> str | None:
    """A coarse lineage key, used as a coverage signal rather than a validity test."""
    match = re.match(r"H-PM-CODEX-([A-G])-([A-Z]+)", str(entry.get("hypothesis_id", "")))
    if match:
        return "-".join(match.groups()).lower()
    return None


def assess_information(record: dict, result: dict, prior: list[dict]) -> dict:
    values = [row.get("delta") for row in result["per_seed"] if isinstance(row, dict)]
    repeated = family(record)
    overlaps = sum(repeated is not None and family(e) == repeated for e in prior[-12:])
    distinct = len(set(values))
    if not result["controls_passed"] or record["assessment"] == "INCONCLUSIVE":
        level, reason = "low", "unadjudicated_or_invalid_controls"
    elif record.get("core_intervention") and any(
            (e.get("core_intervention") or {}).get("case") == record["core_intervention"]["case"] for e in prior):
        level, reason = "replication", "same_pinned_core_assay_on_new_development_roots"
    elif repeated and overlaps >= 2 and distinct <= 1:
        level, reason = "low", "repeated_lineage_with_invariant_root_contrast"
    elif record.get("information_value") == "low":
        level, reason = "low", "critic_flagged_low_information"
    else:
        level, reason = "candidate", "requires_scientific_interpretation"
    return {"level": level, "reason": reason, "distinct_root_deltas": distinct,
            "recent_family_matches": overlaps}


def history_event(entry: dict) -> dict:
    return {
        "topic": entry.get("research_topic", LEGACY_TOPIC),
        "assessment": entry.get("assessment", "TECHNICAL_INVALID"),
        "information": entry.get("information_audit", {}).get(
            "level", entry.get("information_value", "low" if entry.get("assessment") == "INCONCLUSIVE" else None)),
    }


def select_topic(completed: list[dict], failures: list[dict]) -> dict:
    events = sorted([*completed, *failures], key=lambda row: row.get("completed_at", ""))
    recent = [history_event(row) for row in events]
    previous = recent[-1]["topic"] if recent else None
    counts = Counter(row["topic"] for row in recent)
    allocated = [row for row in events if row.get("allocation_track") in {CORE_TRACK, METHOD_TRACK}]
    opportunity = len(allocated)
    core_count = sum(row["allocation_track"] == CORE_TRACK for row in allocated)
    reserved_core_slot = opportunity % 3 == 0
    # The same protocol cannot be presented as a fresh hypothesis after all pinned cases are used.
    core_slot = reserved_core_slot and core_count < len(CORE_CASES)
    methods = [row for row in recent if row["topic"] in TOPICS and row["topic"] != "A"]
    previous_method = methods[-1]["topic"] if methods else None
    streak = 0
    for row in reversed(methods):
        if row["topic"] != previous_method:
            break
        streak += 1
    prior_method = [row for row in methods if row["topic"] == previous_method][-4:]
    low_quality = sum(row["information"] == "low" or row["assessment"] in {"INCONCLUSIVE", "TECHNICAL_INVALID"}
                      for row in prior_method)
    avoid_previous = streak >= 3 or low_quality >= 2
    candidates = {}
    for topic, (title, assay, scores) in TOPICS.items():
        matching = [row for row in recent if row["topic"] == topic][-12:]
        age = next((i for i, row in enumerate(reversed(recent)) if row["topic"] == topic), len(recent) + 1)
        yield_score = sum(
            -2 if row["information"] == "low" or row["assessment"] in {"INCONCLUSIVE", "TECHNICAL_INVALID"}
            else 1 for row in matching
        ) / max(1, len(matching))
        novelty = min(age, 24) + (32 if not counts[topic] else 0)
        eligible = topic == "A" if core_slot else topic != "A" and not (
            avoid_previous and topic == previous_method)
        candidates[topic] = {
            "title": title, "assay": assay, "scores": dict(zip(CRITERIA, scores)) |
            {"coverage": novelty, "recent_evidence_yield": yield_score},
            "eligible": eligible, "total": sum(scores) + novelty + 3 * yield_score,
            "prior_opportunities": counts[topic], "opportunities_since_last": age,
        }
    selected = max((topic for topic in candidates if candidates[topic]["eligible"]),
                   key=lambda topic: (candidates[topic]["total"], candidates[topic]["opportunities_since_last"], topic))
    reason = ("reserved_core_one_in_three" if core_slot else
              "reserved_core_no_unused_contract" if reserved_core_slot else
              "method_recent_low_yield" if low_quality >= 2 else
              "method_streak_cap" if streak >= 3 else "method_coverage_and_evidence_yield")
    parent = next((row["hypothesis_id"] for row in reversed(completed)
                   if row.get("research_topic", LEGACY_TOPIC) == selected), "BASE-MEM-REV23")
    return {
        "schema": "pm_continuous_portfolio_v2", "selected_topic": selected, "previous_topic": previous,
        "reason": reason, "parent_hypothesis_id": parent,
        "allocation_track": CORE_TRACK if core_slot else METHOD_TRACK,
        "allocation_opportunity": opportunity + 1, "core_share": {"numerator": 1, "denominator": 3},
        "core_case": CORE_CASES[core_count] if core_slot else None,
        "reserved_core_slot": reserved_core_slot,
        "unused_core_contracts": max(0, len(CORE_CASES) - core_count),
        "previous_global_hypothesis_id": completed[-1]["hypothesis_id"] if completed else None,
        "candidates": candidates, "recent_outcomes": recent[-8:],
    }
