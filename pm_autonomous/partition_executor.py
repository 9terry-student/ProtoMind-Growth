"""Executor implementation of the frozen partition replay data interface."""

from collections import Counter
from hashlib import sha256


def _priority(counts, rule, target):
    if rule == "minimax":
        return max(counts.values())
    if rule == "outcome_count":
        return -len(counts)
    return -sum(n for n in counts.values() if n <= target)


def _probe(predictions, legal_actions, reset_observation, rule, target):
    # The reset observation carries no decision information in this protocol.
    counts = [Counter(row[action] for row in predictions) for action in legal_actions]
    return min(legal_actions, key=lambda action: (_priority(counts[action], rule, target), action))


def execute(replay, seed):
    draws = {
        label: int(sha256(f"PM_SHA256_DRAW_V1:{seed}:{label}".encode("ascii")).hexdigest(), 16) % modulus
        for label, modulus in replay["draws"].items()
    }
    world = replay["world_mapping"]
    streams = world["streams"]
    truth, swap, offset = (draws[streams[name]] for name in ("truth", "action_shift", "symbol_shift"))
    actions = list(range(world["actions"]))
    modulus = world["observation_modulus"]
    target = world["survivor_target"]
    reset = world["reset_observation"]
    results = {}
    for fixture in ("primary", "control"):
        partitions = world["partitions"][fixture]
        counts = [partitions[(action - swap) % len(actions)] for action in actions]
        raw = [[bucket for bucket, size in enumerate(vector) for _ in range(size)] for vector in counts]
        table = tuple(zip(*(tuple((bucket + offset) % modulus for bucket in column) for column in raw)))
        results[fixture] = []
        for rule in world["rankings"]:
            action = _probe(table, actions, reset, rule, target)
            reply = table[truth][action]
            survivors = [candidate for candidate, row in enumerate(table) if row[action] == reply]
            results[fixture].append({
                "rule": rule, "action": action, "logical_action": (action - swap) % len(actions),
                "raw_reply": raw[action][truth], "reply": reply, "survivors": survivors,
                "score": int(1 <= len(survivors) <= target), "reset_observation": reset,
                "action_ids": actions, "raw_bucket_sizes": counts,
            })
    return {"seed": seed, "draws": draws, "worlds": results,
            "paired_effect": results["primary"][0]["score"] - results["primary"][1]["score"]}
