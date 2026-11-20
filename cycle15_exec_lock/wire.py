"""Strict cooperative wire contract shared by the staged roles."""
import json
from math import isfinite
import struct

SEGMENTS = {"reference": 48, "graph-gate": 24, "recent": 24,
            "current": 8, "archive": 12, "validation": 12}
ARMS = ("full", "compose", "scope", "joint", "retirement", "purge",
        "frozen", "compute_placebo", "fixed_capacity")
REFERENCE = ("retirement", "purge")


def require_keys(value, keys):
    if type(value) is not dict or set(value) != set(keys):
        raise ValueError("unexpected object keys")


def vector(value, width):
    if type(value) is not list or len(value) != width or any(
        type(x) not in (int, float) or not isfinite(x) for x in value
    ):
        raise ValueError("invalid numeric vector")
    return value


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("ascii")


def decode(raw):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON key")
        return result

    return json.loads(raw, object_pairs_hook=unique)


def rows(public):
    require_keys(public, SEGMENTS)
    for segment, count in SEGMENTS.items():
        roster = public[segment]
        if type(roster) is not list or len(roster) != count:
            raise ValueError(f"invalid {segment} count")
        for i, row in enumerate(roster):
            require_keys(row, ("id", "X", "observed"))
            if row["id"] != f"{segment}/{i:03d}":
                raise ValueError("unexpected or reordered observation ID")
            vector(row["X"], 4)
            vector(row["observed"], 3)
    return {segment: [[r["id"], r["X"], r["observed"]] for r in items]
            for segment, items in public.items()}


def state_bytes(state):
    require_keys(state, ("parent", "weights"))
    parent, weights = state["parent"], state["weights"]
    if type(parent) is not int or parent not in (-1, 0, 2):
        raise ValueError("invalid graph parent")
    if type(weights) is not list or len(weights) != 3:
        raise ValueError("invalid model weights")
    return struct.pack("<9db", *(x for w in weights for x in vector(w, 3)), parent)


def checkpoint_bytes(model):
    require_keys(model, ("state", "scope", "fallback"))
    active = state_bytes(model["state"])
    scope, fallback = model["scope"], model["fallback"]
    if scope is None and fallback is None:
        return active
    require_keys(scope, ("boundary", "upper"))
    if type(scope["upper"]) is not bool:
        raise ValueError("invalid route direction")
    vector([scope["boundary"]], 1)
    return active + state_bytes(fallback) + struct.pack("<d?", scope["boundary"], scope["upper"])


def pack(values):
    return struct.pack(f"<{len(values)}d", *values)
