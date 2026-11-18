"""Validate a prospective local CPU development batch before issuing any seeds."""

import math
import re

SEED_POLICY = "SUPERVISOR_FRESH_DISJOINT_DEVELOPMENT"
DIRECTOR_FIELDS = ("dev_seed_count", "seed_issuance", "development_budget", "statistical_plan")
DIRECTOR_INSTRUCTIONS = (
    'Use dev_seed_count (integer 1–128) and seed_issuance="SUPERVISOR_FRESH_DISJOINT_DEVELOPMENT". '
    'Begin data_split with exactly "Development seeds: N." using the same integer. Do not give alternative seed counts. '
    'Only the Supervisor samples seeds uniformly from its fresh pool. Set min_eligible_plans to 0 or omit it. '
    'Use a strictly local tiny synthetic experiment, one paired primary contrast per independent seed, and no subprocesses. '
    'Set development_budget to {setup_seconds, executor_seconds_per_seed, reviewer_seconds_per_seed, rationale}; '
    'all three seconds are positive numbers, with a concrete bounded workload estimate for both implementations. '
    'The projected total must fit within 80% of budget_ceiling.preregistered_budget_seconds. '
    'Set statistical_plan to {minimum_wins, alpha, min_effect, alternative_win_probability, minimum_power, estimand}. '
    'Use a one-sided exact binomial sign test against 0.5. Count only effects strictly greater than min_effect as wins '
    '(ties and other values are non-wins). Define the preregistered comparator and signed per-seed effect in estimand. '
    'Use alpha <= 0.05 and minimum_power >= 0.80 under a justified prespecified alternative. '
    'For example, 8 independent paired seeds, 7 wins required, alpha 0.05, alternative probability 0.9, '
    'and minimum power 0.8 are compatible; substantiate your own effect size and alternative. '
    'For the held predecessor, preregister a distinct, bounded follow-up question and document how the reduced workload '
    'changes the claim. Fix sample size, decision thresholds, and both cost estimates before seed issuance. '
    'Use no formal confirmation seeds or paid resources.'
)
RUNNER_INSTRUCTIONS = (
    "Run exactly INPUT.dev_seeds in order. Independently return every signed primary contrast in "
    "metrics.paired_effects, including non-wins and ties. Use the exact registered estimand and controls. "
    "Use only allowlisted imports (for example sys, json, pathlib, random, math, hashlib, itertools or numpy). "
    "No subprocess, multiprocessing, inspect, os, tempfile, external data, or generated code. Keep all work inside the runner. "
    "Read INPUT through sys.argv[1] and use sys.argv[3] as the artifact directory. INPUT has no artifacts_dir field. "
    "Use the Supervisor's baseline_commit value without probing the baseline filesystem or .git. "
    "Start with a small bounded workload. Emit real semantic progress using pm_autonomous.research_runner if needed. "
    "Supply the registered ownership audit and the eight P18 information flow channels when required."
)


def _reject(reason: str) -> None:
    raise RuntimeError(f"WAIT_PROTOCOL:seed_contract:{reason}")


def development_count(proposal: dict) -> int:
    count = proposal.get("dev_seed_count")
    if type(count) is not int or not 1 <= count <= 128:
        _reject("dev_seed_count must be an explicit integer from 1 to 128")
    return count


def _number(raw, field: str, low: float, high: float, *, inclusive_low: bool = False) -> float:
    if type(raw) not in (int, float) or not low <= raw <= high or (not inclusive_low and raw == low):
        _reject(f"{field} outside the allowed numeric range")
    return float(raw)


def _tail(count: int, wins: int, p: float) -> float:
    return math.fsum(math.comb(count, k) * p**k * (1 - p)**(count - k) for k in range(wins, count + 1))


def validate_development_protocol(proposal: dict) -> dict:
    count = development_count(proposal)
    if proposal.get("seed_issuance") != SEED_POLICY or proposal.get("min_eligible_plans", 0) != 0 or proposal.get("require_eligible_plans"):
        _reject("require fresh, unfiltered Supervisor-issued development seeds")
    split = proposal.get("data_split", "")
    prefix = f"Development seeds: {count}."
    if not isinstance(split, str) or not split.startswith(prefix):
        _reject("data_split must start with the declared development seed count")
    # Detect common conflicting numerical declarations as well as the mandatory exact prefix.
    other_counts = re.findall(r"\b(\d+)\s+(?:(?:fresh|new|independent|paired|development|dev|distinct|random)\s+)*seeds?\b",
                              split[len(prefix):], flags=re.IGNORECASE)
    if any(int(value) != count for value in other_counts):
        _reject("conflicting development seed count in data_split")
    if proposal.get("gpu") is not False or proposal.get("external_data") is not False:
        _reject("development protocol requires local CPU")
    budget = proposal.get("development_budget")
    ceiling = proposal.get("budget_ceiling")
    if not isinstance(budget, dict) or not isinstance(ceiling, dict):
        _reject("missing structured CPU budget")
    wall = _number(ceiling.get("preregistered_budget_seconds"), "wall budget", 0, 3600)
    setup = _number(budget.get("setup_seconds"), "setup_seconds", 0, wall)
    executor = _number(budget.get("executor_seconds_per_seed"), "executor_seconds_per_seed", 0, wall)
    reviewer = _number(budget.get("reviewer_seconds_per_seed"), "reviewer_seconds_per_seed", 0, wall)
    projected = setup + count * (executor + reviewer)
    if projected > 0.8 * wall:
        _reject("paired Executor and Reviewer work plus setup exceeds 80% of the wall budget")
    if not isinstance(budget.get("rationale"), str) or not budget["rationale"].strip():
        _reject("budget workload rationale required")
    plan = proposal.get("statistical_plan")
    if not isinstance(plan, dict) or not isinstance(plan.get("estimand"), str) or not plan["estimand"].strip():
        _reject("a prespecified per-seed estimand is required")
    wins = plan.get("minimum_wins")
    if type(wins) is not int or not 1 <= wins <= count:
        _reject("minimum_wins must fit the declared sample")
    alpha = _number(plan.get("alpha"), "alpha", 0, 0.05)
    effect = _number(plan.get("min_effect"), "min_effect", 0, 1e12, inclusive_low=True)
    alternative = _number(plan.get("alternative_win_probability"), "alternative_win_probability", 0.5, 0.999)
    min_power = _number(plan.get("minimum_power"), "minimum_power", 0.8, 1, inclusive_low=True)
    size, power = _tail(count, wins, 0.5), _tail(count, wins, alternative)
    if size > alpha or power < min_power:
        _reject("sample size and wins threshold cannot meet preregistered size and power")
    return {
        "schema": "pm_development_seed_protocol_v1", "dev_seed_count": count, "seed_issuance": SEED_POLICY,
        "development_budget": budget, "wall_seconds": wall, "projected_wall_seconds": projected,
        "statistical_plan": plan, "min_effect": effect, "exact_null_tail": size, "alternative_power": power,
    }


def score_development_protocol(contract: dict, actual: dict, independent: dict) -> dict:
    count = contract["dev_seed_count"]
    threshold = contract["min_effect"]

    def scores(result: dict) -> list:
        values = result.get("metrics", {}).get("paired_effects")
        if not isinstance(values, list) or len(values) != count or any(
            type(v) not in (int, float) or not -1e12 <= v <= 1e12 for v in values
        ):
            raise RuntimeError("INTEGRITY_FAILURE:missing or invalid preregistered paired effects")
        return [v > threshold for v in values]

    observed = scores(actual)
    if observed != scores(independent):
        raise RuntimeError("INTEGRITY_FAILURE:reviewer disagrees on prespecified per-seed wins")
    wins = sum(observed)
    required = contract["statistical_plan"]["minimum_wins"]
    return {"wins": wins, "minimum_wins": required, "count": count,
            "passes": wins >= required, "one_sided_p": _tail(count, wins, 0.5)}
