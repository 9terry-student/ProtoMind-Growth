"""Strict data-only contracts for finite one-probe partition experiments."""

from fractions import Fraction
import re

from .core import digest

# Byte-locked historical prose requires an exact migration. Versioned contracts use schema validation.
C18_REPLAY_SHA256 = "bdea6f7337b851524667966720ca1b7f58c15bfff0099bc80aaa961e49c2a2cf"

SCHEMA = "pm_partition_replay_v1"
ALGORITHM = "PM_SHA256_DRAW_V1"
CONTROL = "same_logical_action_all_pass"
RANKINGS = ("minimax", "outcome_count", "threshold_mass")
MAX_PREDICTION_CELLS = 131_072

# Migration grammar for the unversioned consecutive-partition preregistration.
# Match every clause. Prose outside this grammar requires a reviewed new contract.
_LEGACY_GRAMMAR = re.compile(
    r"Use candidate IDs 0 through (?P<last>[0-9]{1,3})\. For both fixtures, the generating candidate ID is the truth draw "
    r"and the legal physical action IDs are 0 and 1\. Map logical action r to physical ID \(r \+ swap\) mod 2\. "
    r"The reset observation is (?P<reset>[0-9]{1,3})\. For each action, partition the ordered candidate IDs into "
    r"consecutive buckets using the listed sizes, with the first bucket indexed 0\. The primary fixture uses logical "
    r"action 0 with sizes \[(?P<base>[0-9,]{1,256})\] and logical action 1 with sizes \[(?P<primary>[0-9,]{1,256})\]\. "
    r"The agreement fixture uses the same logical action 0 and replaces logical action 1 with sizes "
    r"\[(?P<control>[0-9,]{1,256})\]\. For every candidate and action, encode raw bucket index b as "
    r"\(b \+ offset\) mod (?P<symbols>[0-9]{1,3})\. Present only rows in ascending candidate ID and columns in "
    r"ascending physical action ID, with the encoded predictions and no role labels or rankings\. Threshold mass ranks "
    r"actions by descending sum of the sizes of buckets whose size is at most five\. Minimax ranks them by "
    r"ascending maximum bucket size\. For either ranking, choose the smaller physical ID on a tie\. In fixture order "
    r"primary then agreement, run threshold mass then minimax from separate resets\. The simulator returns the encoded "
    r"prediction at the generating row for the selected physical action\. Filter to exactly the candidate IDs whose "
    r"predictions in that action column match the reply, in increasing order\. Score 1 for a survivor count from 1 "
    r"through 5 and 0 otherwise\. Log all draws, action IDs and both ascending raw-index bucket-size vectors, reset "
    r"observation, selected IDs, raw and encoded replies, ordered survivor IDs, binary scores, and the signed primary "
    r"effect\. Use no additional randomization\. The policy receives no seed or draw values\."
)


def unsupported(reason="unsupported_replay_mapping"):
    raise RuntimeError(f"WAIT_PROTOCOL:p18_independent_empirical:{reason}")


def legacy_partition(mapping):
    match = _LEGACY_GRAMMAR.fullmatch(mapping) if isinstance(mapping, str) and len(mapping) <= 4096 else None
    if match is None:
        return None

    def sizes(name):
        raw = match[name].split(",")
        if any(not item or len(item) > 3 for item in raw):
            unsupported("invalid_legacy_partition")
        return [int(item) for item in raw]

    return {
        "schema": SCHEMA,
        "candidates": int(match["last"]) + 1,
        "actions": 2,
        "observation_modulus": int(match["symbols"]),
        "reset_observation": int(match["reset"]),
        "streams": {"truth": "truth", "action_shift": "swap", "symbol_shift": "offset"},
        "partitions": {
            "primary": [sizes("base"), sizes("primary")],
            "control": [sizes("base"), sizes("control")],
        },
        "rankings": ["threshold_mass", "minimax"],
        "survivor_target": 5,
        "tie_break": "lowest_physical_id",
        "control": CONTROL,
    }


def _historical_partition(replay):
    if digest(replay) != C18_REPLAY_SHA256:
        return None
    return {
        "schema": SCHEMA, "candidates": 10, "actions": 2, "observation_modulus": 3, "reset_observation": 3,
        "streams": {"truth": "truth", "action_shift": "action_swap", "symbol_shift": "symbol_shift"},
        "partitions": {"primary": [[5, 5], [8, 1, 1]], "control": [[5, 5], [4, 3, 3]]},
        "rankings": ["minimax", "outcome_count"], "survivor_target": 5,
        "tie_break": "lowest_physical_id", "control": CONTROL,
    }


def _keys(value, names, label):
    expected = set(names.split())
    if type(value) is not dict or set(value) != expected:
        unsupported(f"invalid_{label}:expected exactly {', '.join(sorted(expected))}")


def _integer(value, low, high, label):
    if type(value) is not int or not low <= value <= high:
        unsupported(f"invalid_{label}")
    return value


def _winning_actions(partition, rankings, target, shift):
    physical = [partition[(action - shift) % len(partition)] for action in range(len(partition))]
    statistics = {
        "minimax": max,
        "outcome_count": lambda vector: -len(vector),
        "threshold_mass": lambda vector: -sum(size for size in vector if size <= target),
    }
    return [min(range(len(physical)), key=lambda action: statistics[rule](physical[action])) for rule in rankings]


def validate_partition_replay(replay, count, minimum_effect):
    """Return a canonical executable plan only for supported, fully specified data."""
    _keys(replay, "algorithm draws world_mapping", "replay")
    if replay["algorithm"] != ALGORITHM:
        unsupported("unsupported_draw_algorithm")
    mapping = replay["world_mapping"]
    world = (legacy_partition(mapping) or _historical_partition(replay)) if isinstance(mapping, str) else mapping
    if not isinstance(world, dict) or world.get("schema") != SCHEMA:
        unsupported()
    _keys(world, "schema candidates actions observation_modulus reset_observation streams partitions rankings "
                 "survivor_target tie_break control", "world_mapping")
    candidates = _integer(world["candidates"], 2, 256, "candidates")
    actions = _integer(world["actions"], 2, 8, "actions")
    symbols = _integer(world["observation_modulus"], 2, 64, "observation_modulus")
    _integer(world["reset_observation"], symbols, 65536, "reset_observation")
    target = _integer(world["survivor_target"], 1, candidates - 1, "survivor_target")
    _integer(count, 1, 128, "seed_count")
    if 2 * candidates * actions * count > MAX_PREDICTION_CELLS:
        unsupported("prediction_cell_budget")
    streams = world["streams"]
    _keys(streams, "truth action_shift symbol_shift", "streams")
    if any(not isinstance(label, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", label)
           for label in streams.values()) or len(set(streams.values())) != 3:
        unsupported("invalid_stream_labels")
    expected_draws = {streams["truth"]: candidates, streams["action_shift"]: actions, streams["symbol_shift"]: symbols}
    if (type(replay["draws"]) is not dict or replay["draws"] != expected_draws
            or any(type(modulus) is not int for modulus in replay["draws"].values())):
        unsupported("invalid_stream_moduli")
    rankings = world["rankings"]
    if (type(rankings) is not list or len(rankings) != 2 or any(rule not in RANKINGS for rule in rankings)
            or rankings[0] == rankings[1] or world["tie_break"] != "lowest_physical_id"
            or world["control"] != CONTROL):
        unsupported("unsupported_ranking_or_control")
    partitions = world["partitions"]
    _keys(partitions, "primary control", "partitions")
    for fixture in partitions.values():
        if type(fixture) is not list or len(fixture) != actions:
            unsupported("invalid_fixture_actions")
        for buckets in fixture:
            if (type(buckets) is not list or not 1 <= len(buckets) <= symbols
                    or any(type(size) is not int or not 1 <= size <= candidates for size in buckets)
                    or sum(buckets) != candidates):
                unsupported("invalid_bucket_partition")
    if sum(primary != control for primary, control in zip(partitions["primary"], partitions["control"])) != 1:
        unsupported("control_must_change_one_logical_action")
    if not 0 <= minimum_effect < 1:
        unsupported("unattainable_binary_effect")
    possible_wins = 0
    for shift in range(actions):
        first, second = _winning_actions(partitions["control"], rankings, target, shift)
        if first != second or max(partitions["control"][(first - shift) % actions]) > target:
            unsupported("control_does_not_agree_and_pass")
        first, second = _winning_actions(partitions["primary"], rankings, target, shift)
        outcomes = [
            [size <= target for size in partitions["primary"][(action - shift) % actions] for _ in range(size)]
            for action in (first, second)
        ]
        possible_wins += sum(a and not b for a, b in zip(*outcomes))
    if not possible_wins:
        unsupported("no_possible_strict_primary_win")
    return {
        "replay": {"algorithm": ALGORITHM, "draws": expected_draws, "world_mapping": world},
        "prediction_cells": 2 * candidates * actions * count,
        "fixture_win_fraction": str(Fraction(possible_wins, candidates * actions)),
        "original_replay_sha256": digest(replay),
    }



DIRECTOR_PARTITION_INSTRUCTIONS = (
    'The replay_contract object must contain exactly algorithm, draws and world_mapping. Put explanatory '
    'notes in the existing proposal text fields. For a new empirical replay, world_mapping must be a JSON object '
    'with exactly these fields: schema="pm_partition_replay_v1", '
    'candidates (2–256), actions (2–8), observation_modulus (2–64), reset_observation (at least the modulus), '
    'streams={truth,action_shift,symbol_shift} naming three distinct draw labels whose moduli match candidates, '
    'actions and observation_modulus, respectively. partitions={primary,control} contains one list of positive '
    'consecutive bucket sizes per logical action, summing to candidates. Each list has at most observation_modulus '
    'buckets. Control changes exactly one logical action. rankings is an ordered pair of distinct strings from '
    'minimax, outcome_count and threshold_mass. Use survivor_target (1 through candidates-1), '
    'tie_break="lowest_physical_id", and control="same_logical_action_all_pass". In every control world both rules '
    'must choose the same action and all its buckets must meet the target. At least one primary truth/action shift '
    'must yield a strict win for the first ranking. Draws rotate action IDs and observation symbols by addition '
    'modulo their domains. Each reset runs one action; matching candidate IDs survive; scores are binary. '
    'The primary effect is first ranking score minus second ranking score. The total number of prediction cells '
    'across both fixtures and all seeds cannot exceed 131072. Use externally initialized empirical verification, '
    'no training, no independent Core discovery claim, and no executable code in the contract.'
)
