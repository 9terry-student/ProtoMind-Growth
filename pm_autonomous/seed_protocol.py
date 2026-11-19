"""Validate a prospective local CPU development batch before issuing any seeds."""

from fractions import Fraction
from hashlib import sha256
import math
import re

from .partition_contract import (
    C18_REPLAY_SHA256, DIRECTOR_PARTITION_INSTRUCTIONS, unsupported, validate_partition_replay,
)

# SHA-256 of the complete frozen one-probe replay contract.
SINGLE_PROBE_MAPPING = C18_REPLAY_SHA256
SINGLE_PROBE_OUTPUT = (
    "For the registered single-probe development contract use these evidence formats. Emit the raw observation "
    "rows as a JSON list in INPUT.dev_seeds order, advertised in raw_artifacts.per_seed_results. "
    "Use two worlds primary/control and two rule labels minimax/outcome_count. Return SHA-256 of raw file bytes "
    "in checkpoint_manifest. Return common metrics paired_effects, wins, ties, losses, minimum_wins. "
    "For both roles, gradient_ownership_audit.modules must bind each frozen module's pre/post hashes to "
    "the canonical JSON reference {module, baseline_commit}. Reviewer references additionally have "
    "reference_kind=unloaded_logical_baseline_reference. This test uses no tensor weights. "
)
SINGLE_PROBE_EXECUTOR_OUTPUT = (
    "Executor JSON rows have {seed, draws, worlds:{primary:{minimax:trace,outcome_count:trace},control:same}, "
    "paired_effect}. A trace uses {physical_action, abstract_action:0 for balanced/1 for diverse, bucket_counts, "
    "ranking_statistics:[[largest_bucket,nonempty_count] per physical action],reset_observation,observation,survivors,score}. "
    "For each ordered row additionally write a raw unit named NN-world-arm.json with JSON "
    "{payload:{binding:{arm,code_sha256,draws,input_sha256,position,seed,world},trace},payload_sha256}; "
    "payload_sha256 is SHA-256 of compact sorted UTF-8 JSON. Register all unit IDs NN-world-arm in "
    "raw_artifacts and checkpoint_manifest, and register progress in raw_artifacts. "
    "Return metrics.primary_scores keyed by arm, seed_count, run_valid, and one_sided_exact_binomial_p. "
    "Return ablations.deterministic_control with scores keyed by arm and all_passed. "
    "Use gradient_ownership_audit.fixed_experiment_code={pre_sha256,post_sha256} measured from this script. "
)
SINGLE_PROBE_REVIEWER_OUTPUT = (
    "Reviewer JSON rows have {seed,draws,primary:{minimax:trace,outcome_count:trace},control:same}. "
    "A trace uses {action,abstract_action:'balanced'/'diverse',counts,largest_bucket,nonempty_count,rule,"
    "reset_observation,observation,survivors,score}. The counts and both ranking vectors are in physical action order. "
    "Write reviewer_pre_reference_checkpoint.json and reviewer_post_reference_checkpoint.json as objects "
    "keyed by frozen module name with the canonical logical references. Register the actual file paths as "
    "raw_artifacts.pre_reference_checkpoint and post_reference_checkpoint and their SHA-256 keyed by filename. "
    "Return metrics.arm_scores keyed by arm, n, seed_order, one_sided_exact_p and "
    "control_contributes_statistical_observations=false. Return ablations.deterministic_control with arm_scores and passed. "
    "Use gradient_ownership_audit.experiment_code_pre_sha256 and experiment_code_post_sha256 measured from this script. "
)

SEED_POLICY = "SUPERVISOR_FRESH_DISJOINT_DEVELOPMENT"
DIRECTOR_FIELDS = ("dev_seed_count", "seed_issuance", "development_budget", "statistical_plan", "replay_contract")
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
    'Preregister replay_contract with keys algorithm="PM_SHA256_DRAW_V1", draws (a JSON object from ASCII labels to '
    'integer moduli 2–65536), and a versioned world_mapping object. '
    'Use JSON booleans for external_knowledge_transfer and independent_core_discovery_claim. '
    'Use no formal confirmation seeds or paid resources. '
    + DIRECTOR_PARTITION_INSTRUCTIONS
)
RUNNER_INSTRUCTIONS = (
    "Run exactly INPUT.dev_seeds in order. Independently return every signed primary contrast in "
    "metrics.paired_effects, including non-wins and ties. Use the exact registered estimand and controls. "
    "Use only allowlisted imports (for example sys, json, pathlib, random, math, hashlib, itertools or numpy). "
    "No subprocess, multiprocessing, inspect, os, tempfile, external data, or generated code. Keep all work inside the runner. "
    "Read INPUT through sys.argv[1] and use sys.argv[3] as the artifact directory. INPUT has no artifacts_dir field. "
    "Use the Supervisor's baseline_commit value without probing the baseline filesystem or .git. "
    "For each seed use from pm_autonomous.seed_protocol import replay_values; call replay_values(seed, draws), "
    "with the literal draws map from replay_contract. Apply world_mapping exactly with no extra random draws. "
    "Reviewers must generate their own code from this common preregistered mapping and may not request "
    "Executor source or numerical outputs. Use VERIFIED_RESEARCH only if your own implementation is eligible "
    "for the Supervisor's subsequent independent comparison. "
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


def replay_values(seed: int, draws: dict[str, int]) -> dict[str, int]:
    """Derive stable labeled draws without runtime-dependent RNG ordering."""
    return {label: int.from_bytes(sha256(f"PM_SHA256_DRAW_V1:{seed}:{label}".encode("ascii")).digest(), "big") % modulus
            for label, modulus in draws.items()}


def validate_development_protocol(proposal: dict, *, partition_required: bool = False) -> dict:
    count = development_count(proposal)
    if proposal.get("seed_issuance") != SEED_POLICY or proposal.get("min_eligible_plans", 0) != 0 or proposal.get("require_eligible_plans"):
        _reject("require fresh, unfiltered Supervisor-issued development seeds")
    split = proposal.get("data_split", "")
    prefix = f"Development seeds: {count}."
    if not isinstance(split, str) or not split.startswith(prefix):
        _reject("data_split must start with the declared development seed count")
    # Detect conflicting numerical declarations without treating a version suffix as a seed count.
    other_counts = re.findall(r"(?<![\w.])(\d+)\s+(?:(?:fresh|new|independent|paired|development|dev|distinct|random)\s+)*seeds?\b",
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
    replay = proposal.get("replay_contract")
    if not isinstance(replay, dict) or replay.get("algorithm") != "PM_SHA256_DRAW_V1":
        _reject("missing canonical replay contract")
    draws = replay.get("draws")
    mapping = replay.get("world_mapping")
    if (not isinstance(draws, dict) or not 1 <= len(draws) <= 32
            or any(not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", key)
                   or type(modulus) is not int or not 2 <= modulus <= 65536 for key, modulus in draws.items())
            or not (isinstance(mapping, dict) or (isinstance(mapping, str) and mapping.strip()))):
        _reject("invalid canonical replay draw table or world mapping")
    partition = None
    if partition_required or isinstance(mapping, dict):
        if any(proposal.get(key) is not False for key in (
            "training", "new_gradient", "oracle_to_model", "external_knowledge_transfer", "independent_core_discovery_claim",
        )) or any(proposal.get(key) != value for key, value in {
            "verification_domain": "EMPIRICAL", "initialization_regime": "EXTERNALLY_INITIALIZED",
            "hypothesis_origin": "EXTERNAL_RESEARCH_AGENT",
        }.items()) or not isinstance(proposal.get("gradient_ownership_contract"), dict) or proposal["gradient_ownership_contract"].get("trainable_modules") != []:
            unsupported("unsupported_partition_execution_scope")
        partition = validate_partition_replay(replay, count, effect)
        if Fraction(str(alternative)) > Fraction(partition["fixture_win_fraction"]):
            unsupported("alternative_exceeds_fixture_win_probability")
    inference = proposal.get("seed_inference")
    additional = {}
    if "seed_inference" in proposal:
        from .seed_audit import INFERENCE, inference_bounds

        if inference != INFERENCE or partition is None or any(m & (m - 1) for m in draws.values()):
            _reject("audited seed inference requires a partition with power-of-two moduli")
        upper, lower = inference_bounds(count, wins, Fraction(str(plan["alternative_win_probability"])))
        if upper > Fraction(str(plan["alpha"])) or lower < Fraction(str(plan["minimum_power"])):
            _reject("finite-population bounds do not meet the preregistered size and power")
        additional = {"seed_inference": INFERENCE, "null_tail_upper": str(upper),
                      "alternative_power_lower": str(lower)}
    return {
        **additional,
        **({"partition_plan": partition} if partition is not None else {}),
        "schema": "pm_development_seed_protocol_v2", "replay_contract": replay, "dev_seed_count": count, "seed_issuance": SEED_POLICY,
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
    if contract.get("seed_inference"):
        from .seed_audit import inference_bounds

        upper, _ = inference_bounds(count, wins, Fraction(1, 2))
        return {"wins": wins, "minimum_wins": required, "count": count, "passes": wins >= required,
                "one_sided_p": float(upper), "one_sided_p_upper_exact": str(upper)}
    return {"wins": wins, "minimum_wins": required, "count": count,
            "passes": wins >= required, "one_sided_p": _tail(count, wins, 0.5)}
