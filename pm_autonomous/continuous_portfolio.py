"""Select an eligible synthetic research branch at the start of a new cycle."""

from __future__ import annotations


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


def history_event(entry: dict) -> dict:
    return {
        "topic": entry.get("research_topic", LEGACY_TOPIC),
        "assessment": entry.get("assessment", "TECHNICAL_INVALID"),
        "information": entry.get("information_value", "low" if entry.get("assessment") == "INCONCLUSIVE" else None),
    }


def select_topic(completed: list[dict], failures: list[dict]) -> dict:
    # Technical outcomes drive switching without becoming scientific assessments.
    events = sorted([*completed, *failures], key=lambda row: row.get("completed_at", ""))
    recent = [history_event(row) for row in events]
    previous = recent[-1]["topic"] if recent else None
    four_unresolved = len(recent) >= 4 and all(
        item["topic"] == previous and item["assessment"] in {"INCONCLUSIVE", "TECHNICAL_INVALID"}
        for item in recent[-4:]
    )
    low_information = len(recent) >= 8 and all(item["information"] == "low" for item in recent[-8:])
    failed_last = bool(recent and recent[-1]["assessment"] == "TECHNICAL_INVALID")
    if four_unresolved:
        reason = "four_consecutive_unresolved"
    elif low_information:
        reason = "eight_consecutive_low_information"
    elif failed_last:
        reason = "prior_protocol_technical_failure"
    elif previous == LEGACY_TOPIC:
        reason = "open_portfolio_beyond_legacy_lineage"
    elif previous is None:
        reason = "initial_portfolio_selection"
    else:
        reason = "continue_latest_eligible_lineage"

    candidates = {}
    for topic, (title, assay, scores) in TOPICS.items():
        # Penalize repeated exposure; switching excludes the previous branch.
        novelty = 2 - min(2, sum(item["topic"] == topic for item in recent[-8:]))
        eligible = topic != previous or reason == "continue_latest_eligible_lineage"
        candidates[topic] = {
            "title": title, "assay": assay, "scores": dict(zip(CRITERIA, scores)) | {"novelty": novelty},
            "eligible": eligible, "total": sum(scores) + novelty,
        }
    if reason == "continue_latest_eligible_lineage":
        selected = previous
    else:
        selected = max((topic for topic in candidates if candidates[topic]["eligible"]),
                       key=lambda topic: candidates[topic]["total"])
    parent = next((row["hypothesis_id"] for row in reversed(completed)
                   if row.get("research_topic", LEGACY_TOPIC) == selected), "BASE-MEM-REV23")
    return {
        "schema": "pm_continuous_portfolio_v1", "selected_topic": selected, "previous_topic": previous,
        "reason": reason, "parent_hypothesis_id": parent,
        "previous_global_hypothesis_id": completed[-1]["hypothesis_id"] if completed else None,
        "candidates": candidates, "recent_outcomes": recent[-8:],
    }
