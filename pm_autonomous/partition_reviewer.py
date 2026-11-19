"""Independent interval-based reimplementation of the partition replay interface."""

from bisect import bisect_right
from hashlib import sha256
from itertools import accumulate


def _select(table, actions, reset, rule, target):
    scores = []
    for physical in actions:
        groups = {}
        for candidate, row in enumerate(table):
            groups.setdefault(row[physical], []).append(candidate)
        sizes = [len(group) for group in groups.values()]
        preferences = {
            "minimax": -max(sizes),
            "outcome_count": len(sizes),
            "threshold_mass": sum(size for size in sizes if size <= target),
        }
        scores.append(preferences[rule])
    return scores.index(max(scores))


def reproduce(replay, seed):
    values = {}
    for key, bound in replay["draws"].items():
        material = ":".join(("PM_SHA256_DRAW_V1", str(seed), key))
        values[key] = int.from_bytes(sha256(material.encode("ascii")).digest(), "big") % bound

    spec = replay["world_mapping"]
    aliases = spec["streams"]
    symbols = range(spec["observation_modulus"])
    physical = list(range(spec["actions"]))
    shift = values[aliases["action_shift"]]
    rotation = values[aliases["symbol_shift"]]
    generator = values[aliases["truth"]]
    reset = spec["reset_observation"]
    maximum = spec["survivor_target"]
    worlds = {}
    for name in ("primary", "control"):
        logical_by_physical = {(logical + shift) % len(physical): logical for logical in physical }
        partition = spec["partitions"][name]
        boundaries = [list(accumulate(partition[logical_by_physical[a]])) for a in physical]
        table = [
            [(bisect_right(boundaries[a], candidate) + rotation) % len(symbols) for a in physical]
            for candidate in range(spec["candidates"])
        ]
        traces = []
        for rule in spec["rankings"]:
            action = _select(table, physical, reset, rule, maximum)
            bucket = bisect_right(boundaries[action], generator)
            ends = [0, *boundaries[action]]
            survivors = list(range(ends[bucket], ends[bucket + 1]))
            traces.append(dict(
                rule=rule, action=action, logical_action=logical_by_physical[action],
                raw_reply=bucket, reply=(bucket + rotation) % len(symbols), survivors=survivors,
                score=int(len(survivors) in range(1, maximum + 1)), reset_observation=reset,
                action_ids=physical, raw_bucket_sizes=[partition[logical_by_physical[a]] for a in physical],
            ))
        worlds[name] = traces
    leading, comparator = worlds["primary"]
    return dict(seed=seed, draws=values, worlds=worlds, paired_effect=leading["score"] - comparator["score"])
