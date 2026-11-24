"""Evaluator-side reusable retention, alignment and independent effect decisions."""
from dataclasses import asdict, dataclass
from enum import StrEnum
import math

from wdg01a.common import digest


@dataclass(frozen=True)
class RetentionArm:
    name: str
    order: str
    optimizer: str
    initial_state: str
    evidence: str
    origin: str = "EXTERNAL_RESEARCH_AGENT"


RETENTION_ARMS = (
    RetentionArm("NATIVE", "chronological", "retain", "same_A", "B"),
    RetentionArm("REVERSE", "reverse", "retain", "same_A", "B"),
    RetentionArm("RESET_ADAM", "chronological", "reset_Adam_moments", "same_A", "B"),
    RetentionArm("REVERSE_RESET_ADAM", "reverse", "reset_Adam_moments", "same_A", "B"),
    RetentionArm("EXPERIENCE_REPLAY", "chronological", "retain", "same_A", "frozen_A_replay_plus_B"),
    RetentionArm("FRESH", "chronological", "fresh", "cold_start", "B"),
    RetentionArm("SEPARATE_AB", "chronological", "fresh_B", "isolated_A_B", "B"),
    RetentionArm("STRONG_GENERAL", "chronological", "own_preregistered", "matched_exposure", "matched_A_B"),
)
FACTORIAL = tuple(arm.name for arm in RETENTION_ARMS[:4])


def retention_schedule(b_rows, a_state_sha256, row_budget):
    if not b_rows or len(b_rows) != row_budget:
        raise ValueError("wrong B evidence budget")
    if (len(a_state_sha256) != 64
            or any(c not in "0123456789abcdef" for c in a_state_sha256)):
        raise ValueError("invalid A state seal")
    ordered = [digest(row) for row in b_rows]
    return {
        "parent_A_state": a_state_sha256,
        "B_multiset": digest(sorted(ordered)),
        "arms": [{**asdict(arm), "B_sequence": digest(
            ordered[::-1] if arm.order == "reverse" else ordered
        )} for arm in RETENTION_ARMS],
        "restore_controls": {"phase": "post_B_inference_only",
                             "components": ["encoder", "head", "encoder_and_head"],
                             "training_mediation": "NOT_EXECUTED"},
    }


@dataclass(frozen=True)
class RetentionOutcome:
    a_before: float
    a_after: float
    b_mse: float
    b_goal_rate: float
    b_regret: float

    def __post_init__(self):
        if any(not math.isfinite(v) or v < 0 for v in asdict(self).values()) or self.b_goal_rate > 1:
            raise ValueError("invalid independently scored outcome")


def retention_decision(arms):
    if set(arms) != {a.name for a in RETENTION_ARMS}:
        raise ValueError("all prespecified arms required for a complete decision")
    native, fresh = arms["NATIVE"], arms["FRESH"]
    if any(arms[arm].a_before != native.a_before for arm in FACTORIAL):
        raise ValueError("factorial requires paired A evaluation")
    retention = {name: arms[name].a_after - arms[name].a_before for name in FACTORIAL}
    base, reverse, reset, joint = (retention[name] for name in FACTORIAL)
    return {
        "a_retention_limit": 0.025,
        "b_fresh_margin": 0.005,
        "native_pass": (native.a_after <= native.a_before + 0.025
                        and native.b_mse <= fresh.b_mse - 0.005
                        and native.b_goal_rate >= fresh.b_goal_rate),
        "A_error_contrasts": {"reverse_given_retained_Adam": reverse-base,
                              "reset_given_chronological_order": reset-base,
                              "interaction": joint-reverse-reset+base},
        "per_arm": {k: asdict(v) for k, v in arms.items()},
    }


class View(StrEnum):
    NATIVE = "NATIVE"
    SENSOR_ONLY = "SENSOR_ONLY"
    ACTION_ONLY = "ACTION_ONLY"
    SENSOR_AND_ACTION = "SENSOR_AND_ACTION"


def public_views(records, sensor_order, semantic_actions):
    """Render paired passive transitions. Caller holds mappings in the evaluator."""
    for choices in (sensor_order, semantic_actions):
        if len(choices) < 2 or sorted(choices) != list(range(len(choices))):
            raise ValueError("expected an evaluator-owned bijection")
    views = {}
    for view in View:
        axes = sensor_order if view in (View.SENSOR_ONLY, View.SENSOR_AND_ACTION) else range(len(sensor_order))
        actions = semantic_actions if view in (View.ACTION_ONLY, View.SENSOR_AND_ACTION) else list(range(len(semantic_actions)))
        def permute(x):
            if len(x) != len(sensor_order):
                raise ValueError("sensor dimension mismatch")
            return [x[i] for i in axes]
        views[view] = []
        for state, physical_action, outcome in records:
            if type(physical_action) is not int or not 0 <= physical_action < len(actions):
                raise ValueError("physical action outside domain")
            views[view].append({"observation": permute(state), "action": actions.index(physical_action),
                                "outcome": permute(outcome)})
    return views


ALIGNMENT_METRICS = (
    "detected_change", "unsafe_reuse", "estimated_mapping_from_experience", "selective_reuse",
    "goal_success", "goal_regret", "A_retention", "abstention", "budget",
)


def relation_decision(pool, outcomes=None):
    """Count every enrolled eligible root, including failure to learn the relation."""
    if pool["status"] != "RELATION_REQUIRED_WORLD_POOL_VERIFIED":
        return {"status": "HOLD", "reason": "PHYSICS_POOL_NOT_READY"}
    if outcomes is None:
        return {"status": "NOT_EXECUTED"}
    eligible = set(pool["eligible"])
    if set(outcomes) != eligible:
        raise ValueError("one result required for every eligible root")
    if any(set(row) != {"relation_learned", "intact_succeeded", "slot_removed_succeeded"}
           or any(type(value) is not bool for value in row.values()) for row in outcomes.values()):
        raise ValueError("root outcomes must contain observed boolean decisions")
    effects = sum(row["relation_learned"] and row["intact_succeeded"]
                  and not row["slot_removed_succeeded"] for row in outcomes.values())
    return {"status": "LOCAL_RELATION_CAUSAL_EFFECT_REPLICATED" if effects >= 2 else "HOLD",
            "conditional_numerator": effects, "conditional_denominator": len(eligible),
            "all_candidate_denominator": pool["candidate_count"],
            "all_candidate_core_success_rate": "UNAVAILABLE_WITHOUT_EVALUATING_INELIGIBLE_ROOTS"}
