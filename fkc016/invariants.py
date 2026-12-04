"""Construct and test algebra-specific preservation laws from the old certificate."""
from itertools import combinations_with_replacement, permutations, product

import numpy as np


def products(k, width):
    return list(product(range(k), repeat=width))


def seeds(k, width, generators):
    return combinations_with_replacement(products(k, width), generators)


def coordinate_image(rows, perm):
    return tuple(sorted(tuple(row[i] for i in perm) for row in rows))


def relation_record(image, basis, width):
    orders = permutations(range(width))
    relation, perm = min((coordinate_image(image, p), p) for p in orders)
    return relation, tuple(tuple(row[i] for i in perm) for row in basis)


def catalogue(k, widths, generators, close):
    """Keep one construction witness per relation modulo coordinate permutation."""
    records = {}
    for width in widths:
        for basis in seeds(k, width, generators):
            image = close(basis)
            if len(image) != k**width:
                relation, witness = relation_record(image, basis, width)
                records.setdefault(relation, witness)
    order = sorted(records, key=lambda r: (len(r[0]), len(r), r))
    return [{"relation": relation, "basis": records[relation]} for relation in order]


def from_knowledge(k, widths, tables, generators):
    inherited = np.array(tables, dtype=np.uint8)

    def close(basis):
        index = np.zeros(len(basis[0]), dtype=np.intp)
        for col in basis:
            index = index * k + np.asarray(col, dtype=np.intp)
        return {tuple(row) for row in inherited[:, index].tolist()}

    return catalogue(k, widths, generators, close)


def from_primitives(k, widths, operations, generators):
    def close(basis):
        reached = set(basis)
        while True:
            more = set(reached)
            for arity, primitive in operations:
                for operands in product(reached, repeat=arity):
                    result = []
                    for coordinate in range(len(basis[0])):
                        index = 0
                        for point in operands:
                            index = index * k + point[coordinate]
                        result.append(primitive[index])
                    more.add(tuple(result))
            if more == reached:
                return reached
            reached = more

    return catalogue(k, widths, generators, close)


def assess(k, rules, tables, arity):
    """Return the first exact preservation failure of each rule on each table."""
    tests = np.asarray(tables, dtype=np.uint8).reshape(-1, k**arity)
    failures = []
    for rule in rules:
        points = np.asarray(rule["relation"], dtype=np.intp)
        width = points.shape[1]
        choices = np.indices((len(points),) * arity, dtype=np.intp).reshape(arity, -1)
        coordinates = np.zeros((width, choices.shape[1]), dtype=np.intp)
        for column in choices:
            coordinates = coordinates * k + points[column].T
        inside = np.zeros((k,) * width, dtype=bool)
        inside[tuple(points.T)] = True

        witnesses = {}
        for start in range(0, len(tests), 16):
            out = tests[start:start + 16, coordinates]
            bad = ~inside[tuple(out[:, coordinate] for coordinate in range(width))]
            for i in np.flatnonzero(bad.any(axis=1)):
                j = int(bad[i].argmax())
                witnesses[start + int(i)] = {
                    "inputs": points[choices[:, j]].tolist(),
                    "output": out[i, :, j].tolist(),
                }
        failures.append(witnesses)
    return failures


def portfolios(failures, limit):
    active = [i for i, failed in enumerate(failures) if failed]
    ruled_out = set()
    greedy = []
    while len(greedy) < limit and active:
        best = max(active, key=lambda i: len(failures[i].keys() - ruled_out))
        additions = failures[best].keys() - ruled_out
        if not additions:
            break
        ruled_out.update(additions)
        greedy.append(best)
        active.remove(best)
    return {"greedy": greedy,
            "fixed": [i for i, failed in enumerate(failures) if failed][:len(greedy)]}
