"""Recalculate the frozen outcomes from complete per-root evaluation blocks."""

from math import fsum, isfinite


ARMS = ("retain", "revise", "withdraw", "dormant")
REGIMES = ("stable", "persistent", "temporary")


def metric(cells, regime, arm):
    blocks = cells[regime][arm]["errors"]
    if regime != "stable":
        blocks = blocks[4:]
    return fsum(block["sse"] for block in blocks) / sum(block["n"] for block in blocks)


def custody_valid(cells):
    if set(cells) != set(REGIMES) or any(set(group) != set(ARMS) for group in cells.values()):
        return False
    all_arms = [cell for group in cells.values() for cell in group.values()]
    return (
        len({cell["initial_sha256"] for cell in all_arms}) == 1
        and all(len({cell["unselected_trajectory_sha256"] for cell in group.values()}) == 1 for group in cells.values())
        and all(cell["observations"] == cell["matched_actions"] == 96 and len(cell["errors"]) == 8 and all(
            block["n"] == 108 and isfinite(block["sse"]) and block["sse"] >= 0 for block in cell["errors"]
        ) for cell in all_arms)
    )


def assess(roots, primary, replay, expected_input_sha256):
    def invalid(reason):
        return {"status": "INCONCLUSIVE", "reason": reason, "A": {"assessment": "INCONCLUSIVE"},
                "B": {"assessment": "INCONCLUSIVE"}}

    if replay != primary:
        return invalid("independent replay mismatch")
    rows = primary.get("roots", [])
    if (len(set(roots)) != 12 or [row.get("root") for row in rows] != roots
            or primary.get("input_sha256") != expected_input_sha256 or primary.get("mode") != "DEVELOPMENT"):
        return invalid("issued roots or input binding mismatch")
    try:
        if any(row["distinct_observations"] is not True or not custody_valid(row["cells"]) for row in rows):
            return invalid("same-start, budget or evaluation isolation check failed")
    except (KeyError, TypeError, ValueError):
        return invalid("incomplete or malformed evaluation")
    eligible = sum(row.get("selected_rule") is True for row in rows)
    if eligible < 10:
        return invalid("too few roots formed a rule during warm-up")

    stable = {}
    for arm in ARMS[1:]:
        gaps = [metric(row["cells"], "stable", arm) - metric(row["cells"], "stable", "retain") for row in rows]
        disabled = sum(row.get("selected_rule") is True
                       and "deactivated" in row["cells"]["stable"][arm]["events"] for row in rows)
        stable[arm] = {"mean_mse_worsening": fsum(gaps) / 12, "deactivated_roots": disabled,
                       "eligible_roots": eligible, "passes": fsum(gaps) / 12 <= 0.010 and disabled * 10 <= eligible}

    def contrast(regime, control, treatment, threshold):
        deltas = [metric(row["cells"], regime, control) - metric(row["cells"], regime, treatment) for row in rows]
        paired = sum(delta > 0 for delta in deltas)
        mean = fsum(deltas) / 12
        supported = (mean >= threshold and paired >= 9 and stable[treatment]["passes"]
                     and (control == "retain" or stable[control]["passes"]))
        return {"assessment": "SUPPORTED" if supported else "FALSIFIED", "mean_paired_mse_improvement": mean,
                "positive_roots": paired, "root_differences": deltas, "required_improvement": threshold}

    return {"status": "ADJUDICATED", "selected_rule_roots": eligible, "stable": stable,
            "A": contrast("persistent", "retain", "revise", 0.020),
            "B": contrast("temporary", "withdraw", "dormant", 0.015)}
