"""Fresh native contexts and an exact two-sided certification procedure."""
from itertools import permutations
from random import Random

import numpy as np

from .source import E2
from .theory import mask, points, radix


def basis_key(basis):
    return min(tuple(sorted(tuple(row[i] for i in p) for row in basis))
               for p in permutations(range(len(basis[0]))))


def generators(grid, indices):
    return tuple(zip(*(grid[i] for i in indices), strict=True))


def sample(k, width, key, source_rules, registered=None, excluded=()):
    if registered is None:
        registered = E2["parameters"]
    four_grid = points(k, 4)
    old_bases = {basis_key(generators(four_grid, [key[i] for i in rule["columns"]]))
                 for rule in source_rules}
    result = []
    for rank_text, seed in registered["seeds"].items():
        rank = int(rank_text)
        rng = Random(seed)
        grid = points(k, rank)
        seen = {basis_key(row["basis"]) for row in excluded if row["rank"] == rank}
        if rank == 4:
            seen.update(old_bases)
        for _ in range(registered["sample_attempt_cap"]):
            positions = sorted(rng.sample(range(len(grid)), width))
            basis = generators(grid, positions)
            signature = basis_key(basis)
            if signature not in seen:
                seen.add(signature)
                result.append({"rank": rank, "positions": positions, "basis": basis})
            if sum(row["rank"] == rank for row in result) == registered["contexts_per_rank"]:
                break
        else:
            raise ValueError(f"Sampling cap exhausted for rank {rank}")
    return result


def seed_mask(basis, k, width):
    return mask(np.asarray(basis) @ radix(k, width))


def apply_theory(cases, formulas, rule_ids, k, width):
    full = (1 << k**width) - 1
    rules = [(i, formulas[i]["mask"]) for i in rule_ids]
    upper = []
    for case in cases:
        seeds = seed_mask(case["basis"], k, width)
        candidate = full
        proof = []
        for idx, pred in rules:
            if not (seeds & ~pred) and candidate & ~pred:
                proof.append(idx)
                candidate &= pred
        upper.append({"mask": format(candidate, "x"), "explaining_rules": proof})
    return upper


def apply_extensional(cases, catalogue, k, width):
    full = (1 << k**width) - 1
    source = sorted({r for variants in catalogue.values() for r in variants})
    answers = []
    for case in cases:
        seeds = seed_mask(case["basis"], k, width)
        upper = full
        for rel in source:
            if seeds & ~rel == 0:
                upper &= rel
        answers.append(format(upper, "x"))
    return answers


def replay_recipes(cases, proofs, k, width, primitive):
    recipes = proofs[:E2["parameters"]["recipe_nodes"]]
    codec = radix(k, width)
    lower = []
    for case in cases:
        generators = np.asarray(case["basis"], dtype=np.intp)
        derived = []
        witnesses = {}
        for i, recipe in enumerate(recipes):
            if isinstance(recipe, int):
                value = generators[recipe % case["rank"]]
            else:
                a, b = recipe
                value = primitive[derived[a]*k + derived[b]]
            derived.append(value)
            witnesses.setdefault(int(value @ codec), i)
        lower.append({"mask": format(mask(witnesses), "x"), "witnesses": sorted(witnesses.items())})
    return lower


def certificate_status(upper, lower):
    verdict = []
    for bound, found in zip(upper, lower, strict=True):
        allowed, proven = int(bound["mask"], 16), int(found["mask"], 16)
        if proven & ~allowed:
            raise ValueError("A term witness violates the putative theory")
        verdict.append({"exact": allowed == proven, "unresolved": (allowed & ~proven).bit_count()})
    return verdict
