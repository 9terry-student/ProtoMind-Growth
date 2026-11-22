"""Preregistered scoring on paired roots, independent of the alarm implementation."""

from math import fsum, isfinite

from .selective_alarm_assay import ARMS, REGIMES


def validate_rows(rows):
    if len(rows) != 24:
        return False
    for row in rows:
        cells = row["regimes"]
        if set(cells) != set(REGIMES) or len({r["initial_sha256"] for r in cells.values()}) != 1:
            return False
        for cell in cells.values():
            if not cell["distinct_observations"] or cell["feedback_count"] != 96 or set(cell["arms"]) != set(ARMS):
                return False
            for arm, record in cell["arms"].items():
                if record["alarm"] not in (None, 8, 12, 16, 20, 24, 28, 32):
                    return False
                if arm == "no_alarm" and record["alarm"] is not None:
                    return False
                if len(record["errors"]) != 8 or not all(
                    block["n"] == 108 and isfinite(block["sse"]) and block["sse"] >= 0 for block in record["errors"]
                ):
                    return False
                if not 0 <= record["access_checkpoints"] <= record["stored_checkpoints"] <= 8:
                    return False
                access, stored = record["access_by_checkpoint"], record["stored_by_checkpoint"]
                if (len(access) != 8 or len(stored) != 8 or any(type(value) is not bool for value in access + stored)
                        or any(a and not s for a, s in zip(access, stored, strict=True))
                        or sum(access) != record["access_checkpoints"] or sum(stored) != record["stored_checkpoints"]):
                    return False
    return sum(row["selected_rule"] is True for row in rows) >= 20


def summarize(rows, regime, arm):
    outcomes = [row["regimes"][regime]["arms"][arm] for row in rows]
    alarms = [r["alarm"] for r in outcomes]
    early = [a for a in alarms if a is not None and a <= 16]
    later = [a for a in alarms if a is not None and a > 16]
    stored = sum(r["stored_checkpoints"] for r in outcomes)
    stored_by_step = [sum(r["stored_by_checkpoint"][i] for r in outcomes) for i in range(8)]
    return {
        "alarm_rate": sum(a is not None for a in alarms) / 24,
        "first_segment_rate": len(early) / 24,
        "first_segment_count": len(early),
        "late_first_alarm_rate": len(later) / 24,
        "early_restricted_mean_delay": (sum(early) + 17 * (24 - len(early))) / 24,
        "early_restricted_delay_total": sum(early) + 17 * (24 - len(early)),
        "final_mse": fsum(r["errors"][-1]["sse"] / r["errors"][-1]["n"] for r in outcomes) / 24,
        "stored_rule_checkpoint_rate": stored / (24 * 8),
        "matched_routing_preservation": sum(r["access_checkpoints"] for r in outcomes) / stored if stored else None,
        "routing_preservation_by_checkpoint": [
            sum(r["access_by_checkpoint"][i] for r in outcomes) / eligible if eligible else None
            for i, eligible in enumerate(stored_by_step)
        ],
        "mean_evidence_checks": sum(r["evidence_checks"] for r in outcomes) / 24,
    }


def assess(roots, first, replay, digest):
    inconclusive = {"assessment": "INCONCLUSIVE", "reason": "paired roots, validity, or deterministic replay failed"}
    if first != replay or first.get("input_sha256") != digest or first.get("mode") != "DEVELOPMENT":
        return inconclusive
    rows = first.get("roots", [])
    try:
        if [r["root"] for r in rows] != roots or not validate_rows(rows):
            return inconclusive
    except (KeyError, TypeError, ValueError):
        return inconclusive
    summaries = {regime: {arm: summarize(rows, regime, arm) for arm in ARMS} for regime in REGIMES}
    candidate, original = "supported_signed", "original"
    false_advantages = {r: summaries[r][original]["alarm_rate"] - summaries[r][candidate]["alarm_rate"]
                        for r in ("stable", "covariate")}
    a, b = summaries["persistent"][candidate], summaries["persistent"][original]
    false_reduction = fsum(false_advantages.values()) / 2
    delay_increase = a["early_restricted_mean_delay"] - b["early_restricted_mean_delay"]
    gates = {"false_alarm": false_reduction >= .08 and min(false_advantages.values()) >= 0,
             "persistent_sensitivity": a["first_segment_count"] >= 18
                                       and b["first_segment_count"] - a["first_segment_count"] <= 3,
             "delay": a["early_restricted_delay_total"] - b["early_restricted_delay_total"] <= 96}
    return {"assessment": "SUPPORTED" if all(gates.values()) else "FALSIFIED", "gates": gates,
            "selected_rule_roots": sum(r["selected_rule"] for r in rows), "summaries": summaries,
            "average_false_alarm_reduction": false_reduction, "extra_restricted_mean_delay": delay_increase}
