"""Evaluator-side, synthetic-only fixture generator for Cycle 15 V2."""
import hashlib
import math
import random


WORLD_IDS = tuple(f"c15-v2-fixture-{i:02}" for i in range(5))


def stream(world, domain):
    key = f"pm/c15/v2/synthetic/v1/{world}/{domain}".encode("ascii")
    return random.Random(int.from_bytes(hashlib.sha256(key).digest(), "big"))


def track_one(world):
    rng = stream(world, "one/coefficients")
    w = [rng.uniform(0.3, 1) * rng.choice((-1, 1)) for _ in range(6)]
    scale = math.sqrt(sum(v*v for v in w))
    w = [v/scale for v in w]
    coefficients = [(rng.uniform(-.5, .5), rng.uniform(.65, 1.5), 0) for _ in range(4)]
    coefficients.append((rng.uniform(-.5, .5), rng.uniform(.65, 1.5), rng.uniform(.25, .75)))

    def sample(domain, n, task, *, ood=False, noise=0):
        gen = stream(world, "one/" + domain)
        rows = []
        for i in range(n):
            x = [gen.uniform(-1, 1) for _ in w]
            if ood:
                x[i % len(w)] = gen.uniform(1.25, 2) * (-1 if i % 2 else 1)
            z = math.fsum(a*b for a, b in zip(w, x))
            a, b, c = coefficients[task]
            rows.append([x, a + b*z + c*z*z + (gen.uniform(-noise, noise) if noise else 0)])
        return rows

    shuffle = list(range(120))
    stream(world, "one/intervention").shuffle(shuffle)
    public = {
        "phase1": sample("phase1", 48, 0, noise=.04),
        "phase2": [sample(f"phase2/{i}", 4, i+1, noise=.04) for i in range(3)],
        "validation": [sample(f"validation/{i}", 40, i+1) for i in range(3)],
        "support": sample("support", 24, 4),
        "query": sample("ood", 120, 4, ood=True),
        "shuffle": shuffle,
    }
    return public, {"axis": w, "coefficients": coefficients}


def track_two(world):
    rng = stream(world, "two/coefficients")
    a0 = rng.uniform(1.15, 1.55)
    a1 = rng.uniform(-1.55, -1.15)
    b0 = rng.uniform(.65, .9)
    b1 = rng.uniform(-1, -.65)
    gain_u, b_direct, c_x, c_u = [rng.uniform(low, high) for low, high in (
        (.1, .25), (.3, .55), (.9, 1.4), (.1, .3)
    )]

    def sample(domain, n, new=False, *, event=False, stratified=False, noise=.025):
        gen = stream(world, "two/" + domain)
        rows = []
        for i in range(n):
            x = [gen.uniform(-1, 1) for _ in range(4)]
            if (event and i == 0) or domain == "archive-candidates":
                x[0] = gen.uniform(.6, 1) * (-1 if i % 2 else 1)
            if stratified:
                x[0] = gen.uniform(.2, 1) * (-1 if i // 30 % 2 else 1)
                x[3] = gen.uniform(.2, 1) * (-1 if i // 60 else 1)
            eps = [gen.uniform(-noise, noise) if noise else 0 for _ in range(3)]
            a = (a1 if new else a0)*x[0] + gain_u*x[3] + eps[0]
            b = (b1 if new else b0)*a + b_direct*x[1] + eps[1]
            c = c_x*x[2] + c_u*x[3] + eps[2]
            rows.append([f"{domain}/{i:03}", x, [a, b, c]])
        return rows

    return {
        "pre": sample("pre", 48),
        "graph_validation": sample("graph-validation", 24),
        "old": sample("recent-old", 24),
        "archive_candidates": sample("archive-candidates", 12, True),
        "current": sample("current", 8, True, event=True),
        "validation": sample("validation", 12, True),
        "query": sample("query", 120, True, stratified=True, noise=0),
        "c_query": sample("c-query", 60, True, noise=0),
        "priority": stream(world, "two/priority").sample([1, 2], 2),
    }


def make_world(world):
    if world not in WORLD_IDS:
        raise ValueError("Only fixed synthetic fixtures are available")
    one, truth = track_one(world)
    return {"id": world, "one": one, "two": track_two(world)}, truth
