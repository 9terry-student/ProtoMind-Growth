"""Candidate generator for reviewer inspection and fixed-input tests."""
from hashlib import sha256
from math import nextafter
import random

from release_gate import require_fresh_admission
from wire import SEGMENTS

FAMILIES = ("A", "B", "C", "D")
WORLD_COUNT = 48
QUERY_REGIME_COUNT = 128
STREAMS = ("mechanism", "fixed-route", *SEGMENTS, "query-X", "query-schedule")
FRESH_PREFIX = "t2-causal-expl-eval-01"


def prng(tag):
    return random.Random(int.from_bytes(sha256(tag.encode("ascii")).digest(), "big"))


def evaluation_roster():
    """Declarative dimensions. No IDs, seeds or streams are materialized."""
    return dict.fromkeys(FAMILIES, WORLD_COUNT)


def fresh_world(family, index):
    require_fresh_admission()
    if family not in FAMILIES or type(index) is not int or not 0 <= index < WORLD_COUNT:
        raise ValueError("invalid family or world index")
    prefix = f"{FRESH_PREFIX}/{family}/{index}"
    return construct(family, {purpose: prng(f"{prefix}/{purpose}") for purpose in STREAMS})


def balanced(rng):
    schedule = [False] * QUERY_REGIME_COUNT + [True] * QUERY_REGIME_COUNT
    rng.shuffle(schedule)
    return schedule


def mechanism(rng):
    polarity = rng.getrandbits(1)
    a0 = rng.uniform(.8, 1.6)
    a_sign = 1 if rng.getrandbits(1) else -1
    a1 = a0 + a_sign * rng.uniform(.3, 1.8)
    b0 = rng.uniform(.4, 1.0)
    b_sign = 1 if rng.getrandbits(1) else -1
    b1 = b0 + b_sign * rng.uniform(.2, 1.1)
    return polarity, (a0, a1), (b0, b1)


def features(rng, regime, polarity, probability, *, reversed_signal=False):
    mismatch = rng.random() >= probability
    magnitude = rng.random()
    if magnitude == 0.0:
        magnitude = nextafter(0.0, 1.0)
    upper = bool(regime ^ polarity ^ mismatch ^ reversed_signal)
    return [rng.uniform(-1, 1), rng.uniform(-1, 1), magnitude if upper else -magnitude,
            rng.uniform(-1, 1)]


def truth(x, regime, slopes_a, slopes_b):
    a = slopes_a[regime] * x[0] + .25 * x[3]
    return [a, .5 * x[1] + slopes_b[regime] * a, x[2] + .2 * x[3]]


def construct(family, streams):
    """Draw using explicit per-domain inputs. Tests pass only fixed tapes."""
    if family not in FAMILIES or set(streams) != set(STREAMS):
        raise ValueError("invalid generator construction domains")
    if len({id(rng) for rng in streams.values()}) != len(STREAMS):
        raise ValueError("random streams must have separate state")
    polarity, slopes_a, slopes_b = mechanism(streams["mechanism"])
    fixed_upper = bool(streams["fixed-route"].getrandbits(1))
    probability = {"A": .95, "B": .55, "C": .95, "D": .50}[family]
    public = {}
    for segment, size in SEGMENTS.items():
        rng = streams[segment]
        regime = segment in ("current", "archive", "validation")
        public[segment] = []
        for i in range(size):
            x = features(rng, regime, polarity, probability)
            y = truth(x, regime, slopes_a, slopes_b)
            public[segment].append({"id": f"{segment}/{i:03d}", "X": x,
                                    "observed": [value + rng.gauss(0, .04) for value in y]})

    query_rng = streams["query-X"]
    if family == "D":
        query = [features(query_rng, False, False, .5) for _ in range(2 * QUERY_REGIME_COUNT)]
        schedule = balanced(streams["query-schedule"])
    else:
        schedule = balanced(streams["query-schedule"])
        query = [features(query_rng, regime, polarity, probability, reversed_signal=family == "C")
                 for regime in schedule]

    def private(schedule):
        return [{"id": f"query/{i:03d}", "X": x[:], "regime": regime,
                 "truth": truth(x, regime, slopes_a, slopes_b),
                 "counterfactual": truth(x, not regime, slopes_a, slopes_b)}
                for i, (x, regime) in enumerate(zip(query, schedule, strict=True))]

    schedules = {"primary": private(schedule)}
    if family == "D":
        schedules["complement"] = private([not regime for regime in schedule])
    return {"observations": public, "fixed_upper": fixed_upper}, schedules


def c_stable_coupling(query_rng, stable_rng, reversal_schedule, polarity):
    paired = [features(query_rng, regime, polarity, .95, reversed_signal=True)
              for regime in reversal_schedule]
    stable = [features(stable_rng, not regime, polarity, .95) for regime in reversal_schedule]
    return paired, stable
