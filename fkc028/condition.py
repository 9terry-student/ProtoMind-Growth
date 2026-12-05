"""Interpret a failed open equation as an exact admissibility condition."""
from itertools import product
from random import Random

from .source import SPEC


def permit(exact, role):
    lhs, rhs = map(exact.evaluate, role["proposal"])
    equal = sum(x & y for x, y in zip(lhs, rhs, strict=True))
    hole = role["hole"]
    stride = exact.k ** (SPEC["rank"] - 1 - hole)
    current = [(i // stride) % exact.k for i in range(exact.width)]
    return tuple(sum(((equal >> (i + (value - current[i]) * stride)) & 1) << i
                     for i in range(exact.width)) for value in range(exact.k))


def accepts(condition, value):
    return all((mask & allowed) == mask for mask, allowed in zip(value, condition, strict=True))


def inductive(condition, table):
    failures = []
    for a, b in product(range(len(condition)), repeat=2):
        wrong = condition[a] & condition[b] & ~condition[table[a][b]]
        if wrong:
            first = (wrong & -wrong).bit_length() - 1
            failures.append([first, a, b, table[a][b]])
    return failures


def construct(exact, condition, literal, seed, use_certificate):
    pool = [value for value in literal if accepts(condition, value)]
    init = len(pool)
    seen = set(pool)
    rng = Random(seed)
    frontier = list(range(init))
    trace = []
    stats = {"initial_checks": len(literal), "seed_count": init, "products": 0,
             "checks": 0, "entailed_new": 0, "seen_again": 0, "invalid": 0, "produced": 0}
    for _ in range(SPEC["generation_count"]):
        if not frontier:
            break
        size = len(pool)
        branch = []
        for _ in range(SPEC["pair_attempts"]):
            a, b = rng.choice(frontier), rng.randrange(size)
            if rng.getrandbits(1):
                a, b = b, a
            child = exact.combine(pool[a], pool[b])
            stats["products"] += 1
            state = "repeated"
            if child in seen:
                stats["seen_again"] += 1
            else:
                seen.add(child)
                if use_certificate:
                    stats["entailed_new"] += 1
                    valid = True
                else:
                    stats["checks"] += 1
                    valid = accepts(condition, child)
                if valid:
                    pool.append(child)
                    state = "admitted"
                    stats["produced"] += 1
                else:
                    state = "excluded"
                    stats["invalid"] += 1
            branch.append([a, b, child, state])
        trace.append(branch)
        frontier = list(range(size, len(pool)))
    return {"seeds": pool[:init], "new": pool[init:], "trace": trace, "stats": stats}
