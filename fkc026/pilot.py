"""Primitive-only opportunity pilot on disjoint observation fields."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
from random import Random

from fkc001.core.instances import make_prims
from fkc022.verify import WORLD
from fkc004.lineage import dump

PHASE = Path(__file__).parent
CONFIG = json.loads((PHASE/"registry/P0_OPPORTUNITY.json").read_bytes())


def primitive():
    size, operations = make_prims(WORLD)
    name, arity, table = operations[0]
    if len(operations) != 1 or arity != 2:
        raise ValueError("Expected the registered binary algebra")
    return size, table


def field(size, rank, width, seed):
    grid = list(product(range(size), repeat=rank))
    return tuple(grid[i] for i in sorted(Random(seed).sample(range(len(grid)), width)))


def direct(table, observations):
    columns = tuple(zip(*observations, strict=True))

    def step(state, letter):
        column = columns[letter // 2]
        if letter % 2:
            return tuple(tuple(table[b][a] for a in mapping) for mapping, b in zip(state, column, strict=True))
        return tuple(tuple(table[a][b] for a in mapping) for mapping, b in zip(state, column, strict=True))

    return step


def kernel(state):
    return tuple(tuple(mapping.index(value) for value in mapping) for mapping in state)


def pilot(seed):
    size, table = primitive()
    rank, width = (CONFIG[key] for key in ("rank", "width"))
    step = direct(table, field(size, rank, width, seed))
    initial = (tuple(range(size)),) * width
    states = [initial]
    found = {initial}
    successors = {}
    outgoing = 0
    for state in states:
        row = tuple(step(state, letter) for letter in range(2 * rank))
        outgoing += len(row)
        successors[state] = tuple(map(kernel, row))
        for child in row:
            if child not in found:
                found.add(child)
                states.append(child)
        if len(states) > CONFIG["state_cap"]:
            return {"seed": seed, "complete": False, "states_seen": len(states), "transitions": outgoing}
    profiles = {}
    for state in states:
        profiles.setdefault(kernel(state), set()).add(successors[state])
    return {"seed": seed, "complete": True, "states_seen": len(states), "transitions": outgoing,
            "profiles": len(profiles), "one_step_conflicting_profiles": sum(len(q) > 1 for q in profiles.values())}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    dump(args.out, [pilot(seed) for seed in CONFIG["seeds"]])
