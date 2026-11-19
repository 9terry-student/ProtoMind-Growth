"""Evaluator-side, synthetic-only fixture generator for Cycle 15 V2."""
import hashlib
import math
import random

from .c15_spec import SPEC


WORLD_IDS = tuple(f"c15-v2-fixture-{i:02}" for i in range(SPEC["worlds"]))


def stream(world, domain):
    key = f'{SPEC["rng_domain"]}/{world}/{domain}'.encode("ascii")
    return random.Random(int.from_bytes(hashlib.sha256(key).digest(), "big"))


def track_one(world):
    cfg = SPEC["track1"]
    rng = stream(world, "one/coefficients")
    w = [rng.uniform(*cfg["axis_magnitudes"]) * rng.choice((-1, 1)) for _ in range(cfg["width"])]
    scale = math.sqrt(sum(v*v for v in w))
    w = [v/scale for v in w]
    coefficients = [(rng.uniform(*cfg["intercept"]), rng.uniform(*cfg["linear"]), 0) for _ in range(4)]
    coefficients.append((rng.uniform(*cfg["intercept"]), rng.uniform(*cfg["linear"]),
                         rng.uniform(*cfg["r4_quadratic"])))

    def sample(domain, n, task, *, ood=False, noise=0):
        gen = stream(world, "one/" + domain)
        rows = []
        for i in range(n):
            x = [gen.uniform(*cfg["input_bounds"]) for _ in w]
            if ood:
                x[i % len(w)] = gen.uniform(*cfg["ood_magnitude"]) * (-1 if i % 2 else 1)
            z = math.fsum(a*b for a, b in zip(w, x))
            a, b, c = coefficients[task]
            rows.append([x, a + b*z + c*z*z + (gen.uniform(-noise, noise) if noise else 0)])
        return rows

    shuffle = list(range(cfg["query_rows"]))
    stream(world, "one/intervention").shuffle(shuffle)
    public = {
        "phase1": sample("phase1", cfg["phase1_rows"], 0, noise=cfg["training_noise"]),
        "phase2": [sample(f"phase2/{i}", cfg["phase2_rows_per_task"], i+1,
                          noise=cfg["training_noise"]) for i in range(3)],
        "validation": [sample(f"validation/{i}", cfg["validation_rows_per_task"], i+1) for i in range(3)],
        "support": sample("support", cfg["support_rows"], 4),
        "query": sample("ood", cfg["query_rows"], 4, ood=True),
        "shuffle": shuffle,
    }
    return public, {"axis": w, "coefficients": coefficients}


def track_two(world):
    cfg = SPEC["track2"]
    rng = stream(world, "two/coefficients")
    a0, a1, b0, b1, gain_u, b_direct, c_x, c_u = [
        rng.uniform(*cfg[key]) for key in
        ("A_old", "A_new", "B_old", "B_new", "A_action", "B_direct", "C_state", "C_action")
    ]
    stratum_size = cfg["query_rows"] // cfg["query_strata"]

    def sample(domain, n, new=False, *, event=False, stratified=False, noise=cfg["training_noise"]):
        gen = stream(world, "two/" + domain)
        rows = []
        for i in range(n):
            x = [gen.uniform(*cfg["input_bounds"]) for _ in range(4)]
            if (event and i == 0) or domain == "archive-candidates":
                x[0] = gen.uniform(*cfg["event_magnitude"]) * (-1 if i % 2 else 1)
            if stratified:
                x[0] = gen.uniform(*cfg["query_magnitude"]) * (-1 if i // stratum_size % 2 else 1)
                x[3] = gen.uniform(*cfg["query_magnitude"]) * (-1 if i // (stratum_size * 2) else 1)
            eps = [gen.uniform(-noise, noise) if noise else 0 for _ in range(3)]
            a = (a1 if new else a0)*x[0] + gain_u*x[3] + eps[0]
            b = (b1 if new else b0)*a + b_direct*x[1] + eps[1]
            c = c_x*x[2] + c_u*x[3] + eps[2]
            rows.append([f"{domain}/{i:03}", x, [a, b, c]])
        return rows

    return {
        "pre": sample("pre", cfg["pre_rows"]),
        "graph_validation": sample("graph-validation", cfg["graph_validation_rows"]),
        "old": sample("recent-old", cfg["recent_old_rows"]),
        "archive_candidates": sample("archive-candidates", cfg["archive_candidate_rows"], True),
        "current": sample("current", cfg["current_rows"], True, event=True),
        "validation": sample("validation", cfg["validation_rows"], True),
        "query": sample("query", cfg["query_rows"], True, stratified=True, noise=0),
        "c_query": sample("c-query", cfg["independent_c_rows"], True, noise=0),
        "priority": stream(world, "two/priority").sample([1, 2], 2),
    }


def make_world(world):
    if world not in WORLD_IDS:
        raise ValueError("Only fixed synthetic fixtures are available")
    one, truth = track_one(world)
    return {"id": world, "one": one, "two": track_two(world)}, truth
