"""Finite clause construction, primitive induction and shared source support."""
from itertools import combinations, permutations, product

import numpy as np


def points(k, width):
    return list(product(range(k), repeat=width))


def radix(k, width):
    return np.array([k**i for i in reversed(range(width))])


def mask(ids):
    return sum(1 << int(i) for i in set(ids))


def members(bits):
    while bits:
        first = bits & -bits
        yield first.bit_length() - 1
        bits ^= first


def atoms(k, width):
    return ([("value", i, a) for i in range(width) for a in range(k)] +
            [("equal", i, j) for i, j in combinations(range(width), 2)])


def point_permutations(k, width):
    grid = np.array(points(k, width))
    return [(grid[:, p] @ radix(k, width)).tolist() for p in permutations(range(width))]


def source_types(k, width, raw):
    remaps = point_permutations(k, width)
    catalog = {}
    for bits in sorted({int(r["observations"], 16) for r in raw["rules"]}):
        observed = list(members(bits))
        images = {mask(rename[i] for i in observed) for rename in remaps}
        catalog[min(images)] = sorted(images)
    return dict(sorted(catalog.items()))


def grammar(k, width, max_literals):
    grid = points(k, width)
    full = (1 << len(grid)) - 1
    literal_masks = []
    for kind, i, argument in atoms(k, width):
        truth = mask(idx for idx, row in enumerate(grid) if
                     row[i] == (argument if kind == "value" else row[argument]))
        literal_masks.extend((truth, full ^ truth))
    results = {}
    for size in range(1, max_literals+1):
        for clause in combinations(range(len(literal_masks)), size):
            pred = 0
            for literal in clause:
                pred |= literal_masks[literal]
            if pred != full and pred:
                results.setdefault(pred, clause)
    return [{"literals": clause, "mask": pred} for pred, clause in results.items()]


def supports(clauses, catalogue):
    groups = list(catalogue.values())
    return [[i for i, orientations in enumerate(groups) if any(r & ~clause["mask"] == 0 for r in orientations)]
            for clause in clauses]


def operation_table(k, width, primitive):
    grid = np.array(points(k, width))
    return primitive[k*grid[:, None, :] + grid[None, :, :]] @ radix(k, width)


def certify(grammar, ids, operation):
    certificates = {}
    for idx in ids:
        rows = list(members(grammar[idx]["mask"]))
        inside = np.zeros(len(operation), dtype=bool)
        inside[rows] = True
        result = operation[np.ix_(rows, rows)]
        safe = bool(inside[result].all())
        if safe:
            certificates[idx] = {"models": len(rows), "checked_pairs": len(rows)**2}
    return certificates


def compact_bound(clauses, ids, anchor, full):
    applicable = [i for i in ids if not (anchor & ~clauses[i]["mask"])]
    remaining = full
    chosen = []
    while applicable:
        idx = max(applicable, key=lambda i: (remaining & ~clauses[i]["mask"]).bit_count())
        reduced = remaining & clauses[idx]["mask"]
        if reduced == remaining:
            break
        remaining = reduced
        chosen.append(idx)
        applicable.remove(idx)
    return {"mask": format(remaining, "x"), "rules": chosen,
            "excess": (remaining & ~anchor).bit_count()}
