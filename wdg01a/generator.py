"""Externally authored finite worlds. Keep this module outside the learner mount."""
from itertools import product
from pathlib import Path
from random import Random

from hashlib import sha256

STATES = list(product(range(2), repeat=2))
ACTIONS = [0, 1]
GENERATOR_SHA = sha256(Path(__file__).read_bytes()).hexdigest()


def split(x, y, action):
    return x ^ action, y ^ action


def chain(x, y, action):
    return x ^ action, y ^ x ^ action


def lagged(x, y, action):
    return x ^ y, y ^ action


def trap(x, y, action):
    return x, y ^ action


def world(name, seed, first, *, after=None, sensors=((0, 0), (1, 0)), parent=None):
    if not isinstance(seed, str) or not seed.startswith("WDG01a/dev/"):
        raise ValueError("development seed namespace required")
    rules = (first,) if after is None else (first, after)
    resets = list(range(len(STATES)))
    Random(seed).shuffle(resets)
    return {
        "world_id": name, "environment_id": f"wdg-dev/{name}", "parent": parent,
        "seed": seed, "reset_order": resets,
        "author": "EXTERNAL_RESEARCH_AGENT", "generator_sha256": GENERATOR_SHA,
        "priors": ["deterministic binary state", "two discrete actions", "fixed reset support",
                   "author-selected transition templates and sensor maps"],
        "actions": ACTIONS,
        "sensors": [list(sensor) for sensor in sensors],
        "observations": [[s[index] ^ flip for index, flip in sensors] for s in STATES],
        "switch_at": None if after is None else 2,
        "tables": [[[STATES.index(rule(*s, action)) for action in ACTIONS]
                    for s in STATES] for rule in rules],
    }


def suite():
    seed = "WDG01a/dev/"
    entries = (
        world("split", seed + "parent", split),
        world("split_seed", seed + "duplicate", split, parent="split"),
        world("chain", seed + "chain", chain),
        world("rival_toggle", seed + "rival", split, sensors=((0, 0),), parent="split"),
        world("rival_trap", seed + "rival", lagged, sensors=((0, 0),)),
        world("switch", seed + "switch", split, after=trap),
        world("sensor_swap", seed + "render", split, sensors=((1, 1), (0, 0)), parent="split"),
        world("negative", seed + "negative", trap),
    )
    return {entry["world_id"]: entry for entry in entries}
