"""Read-only successor diagnostics for Candidate 3's frozen decision contract."""
from dataclasses import dataclass
from math import fsum, isfinite

from pm_autonomous.c15_lock import PRIMARY, STATUSES
from pm_autonomous.c15_spec import SPEC

THRESHOLDS = SPEC["track1"]["thresholds"] | SPEC["track2"]["thresholds"]
PAIRINGS = (("10", "00"), ("11", "01"), ("01", "00"), ("11", "10"), ("00", "01", "10", "11"))
SECONDARY = {
    **{name: PAIRINGS for name in (
        "r4", "post_A", "post_B", "post_C", "post_A_B_mean", "B_revalidation", "C_preservation")},
    "full_minus_fixed": (("11", "fixed"),),
}


@dataclass(frozen=True)
class Dependency:
    track: str
    arms: tuple
    inputs: frozenset
    threshold: float | None = None


def primary_inputs(name):
    if name in ("full_r4", "reuse_at_I1"):
        return {"r4"}
    if name == "M_at_S1":
        return {"post_A", "post_B"}
    if name == "S_at_M1":
        return {"B_revalidation"}
    if name.startswith("full_change_"):
        node = name[-1]
        return {f"pre_{node}", f"post_{node}"}
    return {name.removeprefix("full_")}


def dependencies():
    result = {}
    for name, arms in PRIMARY.items():
        inputs = primary_inputs(name)
        track = "one" if inputs == {"r4"} else "two"
        result[name] = Dependency(track, arms, frozenset(inputs), THRESHOLDS[name])
    for name, pairings in SECONDARY.items():
        inputs = {"post_A", "post_B"} if name == "post_A_B_mean" else {name}
        if name == "full_minus_fixed":
            inputs = {"r4"}
        track = "one" if inputs == {"r4"} else "two"
        for arms in pairings:
            result[f"{name}:{'/'.join(arms)}"] = Dependency(track, arms, frozenset(inputs))
    return result


# Run-wide integrity, budget and outcome incidents always taint the bundle,
# including incidents discovered in optional diagnostics. Local metrics keep their scope.
RULES = {
    "oracle_leak": ("INTEGRITY_FAILURE", True),
    "checkpoint_tamper": ("INTEGRITY_FAILURE", True),
    "archive_after_cutoff": ("INTEGRITY_FAILURE", True),
    "archive_receipt_mismatch": ("INTEGRITY_FAILURE", True),
    "missing_internal": ("INTEGRITY_FAILURE", True),
    "cpu_timeout": ("BUDGET_FAILURE", True),
    "wall_timeout": ("BUDGET_FAILURE", True),
    "unreceipted_restart": ("UNKNOWN_OUTCOME", True),
    "meter_failure": ("INDETERMINATE_MEASUREMENT", False),
    "missing_external": ("INDETERMINATE_MEASUREMENT", False),
    "zero_sst": ("INDETERMINATE_ELIGIBILITY", False),
    "true_support_collapse": ("INDETERMINATE_ELIGIBILITY", False),
    "archive_shortage": ("INDETERMINATE_ELIGIBILITY", False),
    "event_not_detected": ("INDETERMINATE_ELIGIBILITY", False),
    "representation_collapse": ("VALID_REJECT", False),
}


@dataclass(frozen=True)
class Incident:
    code: str
    world: str | None = None
    track: str | None = None
    arms: tuple = ()
    inputs: tuple = ()

    def affects(self, world, dependency):
        return (self.world in (None, world) and self.track in (None, dependency.track)
                and (not self.arms or bool(set(self.arms).intersection(dependency.arms)))
                and (not self.inputs or bool(set(self.inputs).intersection(dependency.inputs))))


def archive_incidents(records, claimed_ids, cutoff, world, quota=8):
    """Records come from the complete, evaluator-owned chronological source log."""
    if (len({r[0] for r in records}) != len(records)
            or sorted({r[1] for r in records}) != [r[1] for r in records]):
        return [Incident("archive_receipt_mismatch", world, "two")]
    by_id = {key: sequence for key, sequence, _ in records}
    eligible = [key for key, sequence, qualifies in records if sequence < cutoff and qualifies]
    issues = []
    if len(eligible) < quota:
        issues.append(Incident("archive_shortage", world, "two", ("10", "11")))
    if any(key in by_id and by_id[key] >= cutoff for key in claimed_ids):
        issues.append(Incident("archive_after_cutoff", world, "two"))
    # This interface describes the replay selection, not the complete archive.
    if claimed_ids != eligible[-quota:]:
        issues.append(Incident("archive_receipt_mismatch", world, "two"))
    return issues


def decide(world_values, incidents=()):
    """Derive diagnostics without changing Candidate 3's schema or prior receipts."""
    if not world_values or len(set(world_values)) != len(world_values):
        raise ValueError("a fixed nonempty world roster is required")
    results = {}
    for name, dependency in dependencies().items():
        worlds = {}
        for world, values in world_values.items():
            value = values.get(name)
            applicable = [item for item in incidents if item.affects(world, dependency)]
            statuses = [RULES[item.code][0] for item in applicable]
            computable = type(value) in (float, int) and isfinite(value)
            if not computable and not statuses:
                statuses.append("INDETERMINATE_MEASUREMENT")
            invalid = "INDETERMINATE_ELIGIBILITY" in statuses
            unknown = any(s in statuses for s in (
                "INTEGRITY_FAILURE", "UNKNOWN_OUTCOME", "INDETERMINATE_MEASUREMENT"))
            worlds[world] = {
                "eligibility": "INELIGIBLE" if invalid else "UNVERIFIED" if unknown else "ELIGIBLE",
                "calculation": "COMPUTABLE" if computable else "UNCOMPUTABLE",
                "evidence_status": min(statuses, key=STATUSES.index, default="VALID_PASS"),
                "raw_value": value if computable else None,
                "incident_codes": [item.code for item in applicable],
            }
        state = min((row["evidence_status"] for row in worlds.values()), key=STATUSES.index)
        raw_mean = (fsum(row["raw_value"] for row in worlds.values()) / len(worlds)
                    if all(row["calculation"] == "COMPUTABLE" for row in worlds.values()) else None)
        gate = "NOT_APPLICABLE"
        if dependency.threshold is not None:
            gate = "UNASSESSED"
            if state == "VALID_PASS":
                gate = "MET" if raw_mean >= dependency.threshold else "MISSED"
                if gate == "MISSED":
                    state = "VALID_REJECT"
        results[name] = {"worlds": worlds, "raw_mean": raw_mean,
                         "admissible_mean": raw_mean if gate in ("MET", "MISSED") or state == "VALID_PASS" else None,
                         "threshold": dependency.threshold, "primary_gate": gate, "status": state}
    status = min([results[name]["status"] for name in PRIMARY] +
                 [RULES[item.code][0] for item in incidents if RULES[item.code][1]], key=STATUSES.index)
    return {"status": status, "estimands": results}
