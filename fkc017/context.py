"""Select observations and construct the algebra they jointly realize."""
from random import Random

import numpy as np


def refine(labels, values, k):
    _, labels, counts = np.unique(k*labels + values, return_inverse=True, return_counts=True)
    return labels, counts


def context(tables, k, seed=None):
    labels = np.zeros(len(tables), dtype=np.intp)
    positions = list(range(tables.shape[1]))
    if seed is not None:
        Random(seed).shuffle(positions)
    chosen, profile = [], []
    for _ in range(tables.shape[1]):
        if seed is None:
            def collisions(position):
                count = np.bincount(k*labels + tables[:, position])
                return int(count @ (count-1)//2)
            position = min(positions, key=collisions)
        else:
            position = positions[0]
        positions.remove(position)
        chosen.append(position)
        labels, count = refine(labels, tables[:, position], k)
        profile.append({"distinct": len(count), "colliding_pairs": int(count @ (count-1)//2)})
        if len(count) == len(tables):
            return {"coordinates": chosen, "selection_profile": profile}
    raise ValueError("Candidate tables are not distinct")


def subpower(k, primitive, grid, coordinates, limit):
    """Close only chosen coordinates, retaining a DAG of term derivations."""
    seeds = grid[coordinates].T
    states, proofs, known = [], [], set()

    def insert(row, proof):
        key = row.tobytes()
        if key not in known:
            known.add(key)
            states.append(row.copy())
            proofs.append(proof)
            if len(states) > limit:
                raise ValueError("Registered subpower state cap exceeded")

    for i, projection in enumerate(seeds):
        insert(projection, i)

    counts = [len(states)]
    tested = 0
    earlier = 0
    while True:
        stock = np.stack(states)
        size = len(stock)
        for a, left in enumerate(stock):
            start = earlier if a < earlier else 0
            out = primitive[k*left + stock[start:]]
            for b, row in enumerate(out, start):
                insert(row, [a, b])
            tested += size - start
        counts.append(len(states))
        if len(states) == size:
            break
        earlier = size
    return {"states": np.stack(states).tolist(), "proofs": proofs, "layers": counts, "compositions": tested}


def match(tables, relation, positions):
    """Certify only empty fibers and realizable singleton fibers."""
    keys = [bytes(row) for row in tables[:, positions]]
    fibers = {}
    for i, key in enumerate(keys):
        fibers.setdefault(key, []).append(i)
    outputs = {}
    for state, row in enumerate(relation):
        outputs.setdefault(bytes(row), state)
    yes, no, unresolved = [], [], []
    for key, ids in fibers.items():
        if key not in outputs:
            no.extend(ids)
        elif len(ids) == 1:
            yes.append([ids[0], outputs[key]])
        else:
            unresolved.extend(ids)
    return {"accepted": sorted(yes), "rejected": sorted(no), "unresolved": sorted(unresolved)}


def prefix_profile(tables, relation, observed):
    realized = np.asarray(relation, dtype=np.uint8)
    profile = []
    for width in range(len(observed)+1):
        row = match(tables, realized[:, :width], observed[:width])
        profile.append({**{k: len(v) for k, v in row.items()}, "width": width})
    return profile
